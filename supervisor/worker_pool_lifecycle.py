"""Keeping the pool populated: readiness gate, pid records, reaping, respawn.

A spawned or respawned slot is installed unassignable (``reaping=True``) and opens
only when the child's own ``worker_ready`` row is observed, which is also where the
checkout SHA sampled after initialization is compared with the managed baseline;
a child alive but silent past the readiness window is
torn down and replaced through the same respawn path, a bounded number of times;
a stop it cannot confirm keeps the slot charged with that attempt until the reaper
observes the death. Its own entry-progress row permits one extension, still bounded
from its birth. Each worker's pid is recorded durably once, so an orphan surviving
a restart can be reaped; a replaced worker's queue is closed under the lock before
the new one takes its slot.

Assignment and free counts need a live current PID/birth-bound ``worker_ready``:
``_births_agree`` compares births only when both sides measured one, else the PID
(``_record_worker_processes``). SHA equality proves neither loaded code nor review.
``worker_starting`` grants one bounded extension (``runtime_limits``); watcher
errors use bounded replace/park. Readiness finiteness is ``pool_admission``'s rule.

The lifecycle serializer lives here too: it is a decorator, so it is applied at
import time and cannot be reached through a call-time handle. It is a primitive,
not pool state — nothing rebinds it — so the parent imports it back directly.
It guards pool membership, never a native wait: a reserved slot's kill and join
run outside it and the membership step re-validates identity under it, so the
loop's try-lock misses only a real generation stop, which holds it across joins.
"""

from __future__ import annotations

import logging
import json
import os
import subprocess
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple
from ouroboros.config import WORKER_READY_CEILING_SEC, WORKER_READY_MAX_ATTEMPTS, WORKER_READY_WINDOW_SEC
from ouroboros.process_identity import same_birth
from ouroboros.review_owner_custody import reconcile_confirmed_dead_review_owners
from supervisor.state import append_jsonl
from ouroboros.outcomes import EXECUTION_INFRA_FAILED, terminal_outcome_axes
from ouroboros.task_carrier import EXECUTOR_WORKER, INLINE_EXECUTORS, LANE_CONVERSATION, LANE_PROJECT
from ouroboros.utils import utc_now_iso
from supervisor import pool_admission
from supervisor.queue import _queue_lock


log = logging.getLogger(__name__)


def is_project_slot(slot: Any) -> bool:
    """A slot the project pool counts, fences and assigns queued work to (every slot not on the lane)."""
    return getattr(slot, "lane", LANE_PROJECT) != LANE_CONVERSATION


def is_lane_slot(slot: Any) -> bool:
    """A conversation-lane carrier: outside the owner's cap, memory admission and the exhaustion fence."""
    return getattr(slot, "lane", LANE_PROJECT) == LANE_CONVERSATION


def is_worker_slot(slot: Any) -> bool:
    """A custodied child process (not an inline executor's thread-backed pseudo-slot)."""
    return getattr(slot, "executor", EXECUTOR_WORKER) not in INLINE_EXECUTORS


def provides_pool(wid: int) -> bool:
    """Whether the slot at this address is pool capacity: boot owns the nonnegative ones; a Host
    thread's negative pseudo-slot (``inline_carrier._HOST_SLOT_IDS``, #3149) runs its own turn
    and is none. Availability, membership and census share it."""
    return wid >= 0


def _table_items(pool: Any = None) -> list:
    """A lock-consistent ``(wid, slot)`` snapshot for live ``WORKERS``; a passed snapshot as-is."""
    live = _pool().WORKERS
    if pool is None or pool is live:
        with _queue_lock:
            return list((live if pool is None else pool).items())
    return list(pool.items())


def stop_held(slot: Any) -> bool:
    """A pool stop holds this gated slot (``Worker.stop_claimed``): nothing assigns, recovers, retires or replaces
    it, and it is no capacity; only a stop of its lane releases it, once its exact Job is confirmed."""
    return getattr(slot, "stop_claimed", False) is True


def settling(slot: Any) -> bool:
    """A door owns this gated slot's end, unproven (``worker_exited``): a stop holds it, or, while its exact Job runs
    on, its root died or a Stop's custody or a timeout marks it ``reaping`` naming its task. Its row, or a timeout's
    slot, keeps that owner until the door proving the end moves it; nothing else settles here."""
    if slot is None or stop_held(slot):
        return slot is not None
    proc = getattr(slot, "proc", None)
    job = vars(proc).get("_ouroboros_worker_job") if hasattr(proc, "__dict__") else None
    if job is None or job.settled:
        return False
    ending = getattr(slot, "reaping", False) is True and bool(getattr(slot, "busy_task_id", None))
    return ending or not proc.is_alive()


def carrier_ending_in_tree(root_task_id: str) -> bool:
    """Whether a door still ends, unproven, the carrier of ``root_task_id`` or of a task in its tree: a gated carrier
    that settles, or a timeout's slot carrying the row it detached (``Worker.detached_row``, any platform) until its
    reaper proves the end. That tree is live whatever its saved terminals say; a healthy carrier of a settled task is
    winding down and never counts here."""
    from supervisor.queue_timeouts import _is_descendant_of

    with _queue_lock:
        for slot in _pool().WORKERS.values():
            task_id, detached = getattr(slot, "busy_task_id", None), getattr(slot, "detached_row", None)
            if not task_id or not (isinstance(detached, dict) or settling(slot)):
                continue
            row = _pool().RUNNING.get(task_id) or detached
            if task_id == root_task_id or isinstance(row, dict) and _is_descendant_of(row.get("task"), root_task_id):
                return True
    return False


def ending_rows() -> list:
    """Under Q: each row a timeout took out of RUNNING that its slot still carries (``Worker.detached_row``) until
    its reaper proves the end. One physical fact in memory: no restore, resume, count or terminal reads it as a row."""
    return [row for slot in _pool().WORKERS.values() if isinstance(row := getattr(slot, "detached_row", None), dict)]


def occupied_rows(running: Any) -> dict:
    """Under Q: each task a process still holds, by id: the caller's RUNNING rows and the ``ending_rows``, an ending
    row over a RUNNING attempt of its id (only ``running[id] is row`` reads as that attempt). The one in-memory view
    occupancy, ancestry and quiescence read: an ending row keeps its tree linked and occupied until its reaper proves
    the end, and is never woken, counted against a cap, resumed, restored or stopped a second time."""
    rows = dict(running)
    for row in ending_rows():
        if isinstance(row.get("task"), dict) and (task_id := str(row["task"].get("id") or "")):
            rows[task_id] = row
    return rows


def occupied_row(task_id: str, running: Any) -> Optional[dict]:
    """Under Q: ``task_id``'s row in ``occupied_rows(running)`` for its links; a RUNNING hit reads no slot (an attempt
    and its earlier one still ending share one id's links)."""
    row = running.get(task_id)
    return row if row is not None else occupied_rows({}).get(task_id)


def pool_member_count(pool: Any = None) -> int:
    """How many ``WORKERS`` entries belong to the pool (``provides_pool``): negative Host slots are none,
    nor is a slot a stop holds."""
    return sum(1 for wid, slot in _table_items(pool) if provides_pool(wid) and not stop_held(slot))


def project_slots(pool: Any = None) -> list:
    """The project pool's members: a slot a stop holds is none (``stop_held``)."""
    return [slot for _, slot in _table_items(pool) if is_project_slot(slot) and not stop_held(slot)]


def lane_slots(pool: Any = None) -> list:
    """The conversation lane's carriers: a slot a stop holds is none (``stop_held``)."""
    return [slot for _, slot in _table_items(pool) if is_lane_slot(slot) and not stop_held(slot)]


def idle_project_slots(pool: Any = None) -> list:
    """Ready project slots holding no task and not parked for a wait (``active_capacity``), in slot order."""
    return [slot for slot in project_slots(pool) if getattr(slot, "busy_task_id", None) is None
            and worker_ready(slot) and getattr(slot, "active_capacity", True)]


def usable_booting() -> int:
    """Booting project slots that will carry work once ready: no task yet, not retiring, readiness not exhausted."""
    return sum(1 for slot in project_slots() if getattr(slot, "busy_task_id", None) is None
               and getattr(slot, "booting", False) and not getattr(slot, "retiring", False)
               and not getattr(slot, "readiness_exhausted", False))


def pool_slot_counts(pool: Any = None, running: Any = None) -> Dict[str, Any]:
    """The one count of the pool's slots, published by ``queue_publication._pool_counts`` and read by admission.

    ``max_workers`` is the owner's optional cap on acting project tasks (None: no number, the machine's
    memory is the limit, ``pool_admission``); ``worker_total`` counts the project processes that exist.
    ``busy_worker_count`` counts slots holding a task: ``acting_worker_count`` of them act (a launch claim
    included) and ``parked_worker_count`` wait on their own process (a park on the slot, an accepted owner
    wait or warm sleep, a live in-slot wait: ``pool_admission.waits_on_its_process``). The booting/reaping/
    retiring flags overlap (a fresh slot is booting and reaping until its readiness row);
    ``assignable_idle_workers`` is what dispatch could use this instant. Conversation carriers are another
    lane, outside the cap, counted apart; a Host thread's negative pseudo-slot is no carrier
    (``provides_pool``, #3149). No queue, filesystem or admission work; ``worker_ready`` asks
    each slot's ``Process`` whether it is alive.
    """
    from ouroboros.runtime_limits import get_max_workers

    live = _pool()
    if pool is None or pool is live.WORKERS or running is None or running is live.RUNNING:
        with _queue_lock:
            slots = dict(_table_items(pool))
            running = dict(live.RUNNING if running is None else running)
    else:
        slots = dict(pool)
    projects, now = project_slots(slots), time.time()
    carriers = [slot for wid, slot in slots.items() if is_lane_slot(slot) and provides_pool(wid) and not stop_held(slot)]
    busy = [slot for slot in projects if getattr(slot, "busy_task_id", None) is not None]
    waiting = sum(not pool_admission.acting(slot, running.get(slot.busy_task_id), now) for slot in busy)
    return {
        "max_workers": get_max_workers(),
        "worker_total": len(projects),
        "busy_worker_count": len(busy),
        "acting_worker_count": len(busy) - waiting,
        "parked_worker_count": waiting,
        "booting_count": sum(1 for slot in projects if getattr(slot, "booting", False)),
        "reaping_count": sum(1 for slot in projects if getattr(slot, "reaping", False)),
        "retiring_count": sum(1 for slot in projects if getattr(slot, "retiring", False)),
        "assignable_idle_workers": len(idle_project_slots(slots)),
        "lane_carrier_total": len(carriers),
    }


def admissible_starts(reading: Any = None) -> int:
    """How many new project processes this pass may start, under Q: the one answer the assignment pass
    sizes its choice with (``dispatch_choice.run_pass``) and growth starts (``reconcile_worker_capacity``),
    from the pass's reading of the machine (``pool_admission``: None, not read, starts nothing) and the
    pool's own counts. Reusing an idle process, a warm return and a crash replacement never ask it."""
    slots = list(_pool().WORKERS.values())
    return pool_admission.admit(reading, pool_slot_counts(), slots, parked_now=pool_admission.parked(project_slots()))


def acting_room(pool: Any = None, running: Any = None) -> Optional[int]:
    """Under Q: what the owner's cap leaves for acting project tasks (claims count as acting); None: no cap."""
    counts = pool_slot_counts(pool, running)
    return None if counts["max_workers"] is None else max(0, counts["max_workers"] - counts["acting_worker_count"])


def project_fenced(slot: Any) -> bool:
    """Whether a pool stop owns this slot's membership: the project pool's stop fence (never a lane slot), or
    a stop that holds it (``stop_held``, any lane)."""
    return stop_held(slot) or (bool(_pool()._WORKER_POOL_DISABLED_REASON) and is_project_slot(slot))


def _pool():
    """The parent module, read at call time.

    The parent owns the rebindable module state and the members tests
    monkeypatch there; reading them through the module at each call keeps
    one binding, where a from-import would freeze the value this leaf saw
    at import time (the owner-approved D18/D33 mechanical exception).
    """
    from supervisor import workers

    return workers


_WORKER_LIFECYCLE_LOCK = threading.RLock()


class SpawnRefusedInMarkerWindow(RuntimeError):
    """No child starts inside an assisted update's conflict-marker window: a worker spawned now would import the
    tree's markers. The dead slot keeps its place and the reaper's refusal episode retries it each tick until the
    window ends (``task_reaper._respawn_refused``); the degraded executor covers the lane's turns meanwhile."""
_WORKER_SHA_LOOKUP_TIMEOUT_SEC = 2.0  # Local diagnostic I/O, like utils.get_git_info.


def _serialized_worker_lifecycle(fn):
    def wrapped(*args, **kwargs):
        with _WORKER_LIFECYCLE_LOCK:
            return fn(*args, **kwargs)

    return wrapped


def _recorded_cancel_fields(task_id: str, *, stop_source: str = "", reason: str = "") -> dict:
    """Keep the recorded intent's cause; only an absent intent permits a door fallback.

    An unreadable authority supplies neither a recorded cause nor proof of absence.
    """
    try:
        from ouroboros.cancel_intents import active_intent
        from supervisor.cancel_publication import _intent_outcome_fields

        intent = active_intent(_pool().DRIVE_ROOT, task_id, strict=True)
        if intent:
            return _intent_outcome_fields(intent)
        return {"cancel_origin": {"source": stop_source, "reason": reason}} if stop_source else {}
    except Exception:
        log.warning("Stop cause of %s is unreadable; none recorded", task_id, exc_info=True)
        return {}


def _write_failure_result(
    task_id: str,
    reason: str = "Worker process was stopped before this task finished. Task was not completed.",
    status: str = "",
    stop_source: str = "",
    task: Optional[Dict[str, Any]] = None,
) -> str:
    """Write failure result for a crashed/orphaned task.

    Returns the FINAL persisted status: a task that already reached a terminal state keeps its whole
    row, and that status is returned (so the UI event matches disk); otherwise the written failure
    status. The read below only spares work: the reducer lets a rewrite with the SAME terminal status
    through, so a writer that settles the task before this write's transaction wins there, in the
    projector, which leaves its row untouched.

    ``stop_source`` is the typed cause a known stop door passes (the owner's Restart, a graceful
    server shutdown). It lands as ``cancel_origin`` — the field a settled cancel intent records —
    and never outranks an earlier stop: an active intent for the task is the cause as recorded (an
    owner Stop stays a Stop), only a task no intent names takes the door's own cause, and an
    unreadable intent store records none. A cancelled result without a door source still retains its
    recorded intent (including Panic). ``task``, the admitted task its caller holds, lets my human's direct
    turn its worker never placed keep its admitting row's ref (``task_carrier.admitted_opening``).
    """
    if not task_id:
        return ""
    try:
        from ouroboros.task_results import (
            STATUS_FAILED, STATUS_COMPLETED, STATUS_REJECTED_DUPLICATE,
            STATUS_CANCELLED, load_task_result, observed_cancel_axes, write_task_result,
        )
        # STATUS_INTERRUPTED is not final; it is written before requeue.
        _FINAL_STATUSES = {STATUS_COMPLETED, STATUS_FAILED, STATUS_REJECTED_DUPLICATE, STATUS_CANCELLED}
        existing = load_task_result(_pool().DRIVE_ROOT, task_id, strict=True)
        if existing and existing.get("status") in _FINAL_STATUSES:
            return str(existing.get("status") or "")
        final_status = status or STATUS_FAILED
        # Reconstruct from durable llm_usage so an abnormally-finalized task does
        # not record zero cost/rounds (understating per-task + campaign metrics).
        f_cost_fields = _pool().reconstruct_task_cost(str(task_id), fields=True)
        cause = (_recorded_cancel_fields(task_id, stop_source=stop_source, reason=reason)
                 if stop_source or final_status == STATUS_CANCELLED else {})
        def keep_settled_row(current, fields):
            # The read above leaves a gap before this transaction, and the reducer lets a rewrite with the SAME
            # terminal status through: a writer that settled the row meanwhile keeps its whole row (result, cause,
            # author, stop origin). A live row's leftover code is no cause here: the cancel states its own.
            if current.get("status") in _FINAL_STATUSES:
                return None
            if task:
                from ouroboros.task_carrier import admitted_opening

                fields = admitted_opening(task, current, fields)
            pause = current.get("resource_limit")
            pause = pause if isinstance(pause, dict) else {}
            standing = current.get("reason_code") == "budget_exhausted" and pause.get("status") == "paused_before_dispatch"
            lifted = pause.get("status") == "resumed" and pause.get("scope") == "global"  # what the explicit Resume leaves
            if final_status != STATUS_CANCELLED or not (standing or lifted) or not pause.get("paused_at"):
                return fields  # no dated record of a global budget pause, standing or kept by a Resume: nothing is guessed
            # An observation only, never the cause and never read by Continue: the budget pause this work recorded, standing
            # or lifted since (explicit Resume and global selection keep its dated record, set ``resumed`` and clear the code;
            # other held selections write identities only, so nothing is claimed). No attempt is named: the record carries none.
            return {**fields, "outcome_axes": observed_cancel_axes(fields["outcome_axes"], earlier_stop="budget_exhausted")}

        stored = write_task_result(
            _pool().DRIVE_ROOT,
            task_id,
            final_status,
            strict_existing_dict=True,
            _field_projector=keep_settled_row,
            result=reason,
            reason_code="worker_terminal_failure" if final_status == STATUS_FAILED else str(final_status or ""),
            outcome_axes=terminal_outcome_axes(
                lifecycle=final_status,
                execution=EXECUTION_INFRA_FAILED if final_status == STATUS_FAILED else str(final_status or ""),
                reason_code="worker_terminal_failure" if final_status == STATUS_FAILED else str(final_status or ""),
                review_trigger="worker_terminal",
            ),
            **f_cost_fields,
            **cause,
        )
        persisted_status = str((stored or {}).get("status") or "").strip()
        if (
            not isinstance(stored, dict)
            or str(stored.get("task_id") or "") != str(task_id)
            or not persisted_status
        ):
            raise ValueError(
                f"failure result writer returned invalid durable identity for {task_id}"
            )
        return persisted_status
    except Exception:
        log.warning("Failed to write failure result for task %s", task_id, exc_info=True)
        raise


def events_log_cursor() -> Tuple[int, int, int]:
    """The live event log's ``(size, device, inode)`` — a cursor, not an offset.

    A byte offset alone cannot tell "the file I measured" from "a different
    file at the same path": ``_first_worker_event_since`` must know WHICH file
    the offset belongs to (audit #14-6c). Missing log = a zeroed cursor that
    reads from the start.
    """
    path = _pool().DRIVE_ROOT / "logs" / "events.jsonl"
    try:
        stat = path.stat()
        return int(stat.st_size), int(stat.st_dev), int(stat.st_ino)
    except Exception:
        return 0, 0, 0  # cannot measure = zeroed cursor; the reader reads from the start


def _worker_events_since(cursor: Tuple[int, int, int], event_type: str) -> List[Dict[str, Any]]:
    """Every event of one worker lifecycle type after a cursor, in log order.

    The event log rotates (CPL4-C1), so the file the cursor was taken from may now BE an archive
    segment. Rotation is detected by IDENTITY, not by size: the previous test ("the live file is
    smaller than my offset") missed every rotation where the new live file had already grown past
    the old offset — exactly what happens under a busy supervisor — and then read the wrong file's
    bytes from a meaningless offset. When the identity moved, the matching segment is read from the
    SAME offset (the continuation is exact); a cursor whose file is gone entirely falls back to the
    newest segment whole.

    A missing live file is an EMPTY read, never an error: the log may not have been written yet (a
    zeroed cursor), a poll may land in the instant between the rotator's ``os.replace`` and its
    ``touch``, or the file may have been removed by hand. Nothing durable is lost to that read — a
    row appended before the rename sits in the segment the cursor's identity finds, one appended
    after the touch sits in the new live file, and the next poll sees both.
    """
    offset_bytes, dev, ino = cursor
    path = _pool().DRIVE_ROOT / "logs" / "events.jsonl"
    chunks: list[str] = []
    try:
        with path.open("rb") as f:
            stat = os.fstat(f.fileno())
            rotated = (dev, ino) != (0, 0) and (int(stat.st_dev), int(stat.st_ino)) != (dev, ino)
            if not rotated and not 0 <= offset_bytes <= stat.st_size:
                rotated = True  # same file, truncated under the cursor
            f.seek(0 if rotated else offset_bytes)
            chunks.append(f.read().decode("utf-8", errors="replace"))
        if rotated:
            from ouroboros.utils import jsonl_archive_segments

            segments = jsonl_archive_segments(path)
            carried = None
            for segment in reversed(segments):
                try:
                    seg_stat = segment.stat()
                except OSError:
                    continue
                if (int(seg_stat.st_dev), int(seg_stat.st_ino)) == (dev, ino):
                    carried = segment
                    break
            if carried is not None:
                with carried.open("rb") as sf:
                    sf.seek(min(offset_bytes, carried.stat().st_size))
                    chunks.insert(0, sf.read().decode("utf-8", errors="replace"))
            elif segments:
                chunks.insert(0, segments[-1].read_bytes().decode("utf-8", errors="replace"))
    except FileNotFoundError:
        return []  # not written yet, the rotation gap, or removed by hand: an empty read
    except Exception:
        log.debug("Suppressed exception", exc_info=True)
        return []

    found: List[Dict[str, Any]] = []
    for line in "".join(chunks).splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            evt = json.loads(raw)
        except Exception:
            log.debug("Suppressed exception in loop", exc_info=True)
            continue
        if isinstance(evt, dict) and str(evt.get("type") or "") == event_type:
            found.append(evt)
    return found


def _first_worker_event_since(
    cursor: Tuple[int, int, int], event_type: str = "worker_boot"
) -> Optional[Dict[str, Any]]:
    """The first event of one worker lifecycle type after a cursor, or None."""
    rows = _worker_events_since(cursor, event_type)
    return rows[0] if rows else None


def _slot_pid(slot: Any) -> int:
    try:  # a slot without a process (a placeholder) has no pid, never an accounting error
        return int(getattr(getattr(slot, "proc", None), "pid", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _births_agree(slot: Any, reported: Dict[str, Any]) -> bool:
    """Births are compared only when both sides measured one; otherwise the slot's own pid decides.

    The owner's rule (14 Oct): bind readiness to the process birth, falling back to the pid.
    Kernel births of one validated kind decide first (``process_identity.same_birth``): the
    parent and the child may spell one ``ps`` birth in different zones or locales.
    """
    same = same_birth(getattr(slot, "kernel_birth", ""), reported.get("kernel_birth"))
    if same is not None:
        return same
    ours, theirs = str(getattr(slot, "process_birth", "") or ""), str(reported.get("process_birth") or "")
    return not (ours and theirs) or ours == theirs


def worker_ready(slot: Any) -> bool:
    """Affirmative readiness belongs to the identity its own row opened, and requires liveness.

    That identity is ``(pid, birth)``; its birth is empty only when neither the parent nor
    the child could measure one, and the slot's own live ``Process`` then carries it.
    """
    pid, birth = _slot_pid(slot), str(getattr(slot, "process_birth", "") or "")
    return bool(pid > 0 and getattr(slot, "ready_identity", None) == (pid, birth)
                and not slot.reaping and not stop_held(slot) and not getattr(slot, "readiness_exhausted", False)
                and slot.proc.is_alive())


def _supervisor_row(row: Dict[str, Any]) -> None:
    append_jsonl(_pool().DRIVE_ROOT / "logs" / "supervisor.jsonl", {"ts": utc_now_iso(), **row})


def _verify_worker_sha_after_spawn(
    slots: Dict[int, Any], events_cursor: Tuple[int, int, int], attempt: int = 1,
    spawned_at: float = 0.0,
) -> None:
    """Hold freshly spawned slots unassignable until each child confirms ready.

    The ONE readiness seam for both spawn paths: ``spawn_workers`` and ``respawn_worker`` install a
    slot with ``reaping=True`` (the marker the assignment path, the crash detector and the reaper
    already honour) and hand it here. A slot opens only when the child's own ``worker_ready`` row
    (supervisor/worker_process.py) names its pid. That row samples the checkout after
    initialization; comparison with ``current_sha`` is diagnostic only, not loaded-code attestation,
    authorship or review evidence. A child that is alive but silent past ``WORKER_READY_WINDOW_SEC``
    is torn down and replaced; its own ``worker_starting`` row permits one extension to
    ``WORKER_READY_CEILING_SEC`` from birth. Replacement still runs through ``respawn_worker`` — at
    most ``WORKER_READY_MAX_ATTEMPTS`` consecutive times for one slot, then the slot is parked and
    reported. A child that DIED during boot is released to the crash detector, which already owns
    process death (``worker_dead_detected``, the one retry). This is a contract
    distinct from process liveness and from the task idle rail: a deadlocked child is alive and
    holds no task. ``spawned_at`` is the instant before ``proc.start()``: the window and the
    reported wait count from the child's birth, not from this thread's start.

    Watcher errors use the same bounded replace/park owner, never an alive-but-unready assignment
    escape. Unknown teardown keeps its charged reservation and its attempt count for the reaper
    (``finish_unready_teardown``).
    """
    pending = dict(slots)
    started = float(spawned_at or 0.0) or time.time()
    # This spawn's own thread pays the custody ledger (three ``ps`` per child on macOS),
    # never the supervisor loop; its slots stay unassignable until this thread opens them.
    _record_worker_processes(slots)
    try:
        _watch_booting_slots(pending, events_cursor, attempt, started)
    except Exception as exc:
        log.exception(
            "Worker readiness watcher failed (attempt %d); recovering %d booting slot(s) within the readiness bound",
            attempt, len(pending),
        )
        for wid, slot in list(pending.items()):
            try:
                _supervisor_row({"type": "worker_ready_watcher_error", "worker_id": wid,
                                 "attempt": attempt, "error": str(exc)[:400]})
                _replace_unready_slot(wid, slot, 0, started, attempt)
            except Exception:
                # Unknown teardown cannot lend the reservation or open an unready actor.
                _defer_unready_teardown(wid, slot, 0, started, attempt)
                log.exception("Recovery of booting worker slot %d failed", wid)


def _watch_booting_slots(
    pending: Dict[int, Any], events_cursor: Tuple[int, int, int], attempt: int, started: float,
) -> None:
    """Poll for each pending slot's ``worker_ready`` row; ``pending`` keeps only the unresolved slots."""
    st = _pool().load_state()
    expected_sha = str(st.get("current_sha") or "").strip()
    expected_branch = str(st.get("current_branch") or "").strip()
    owner_chat_id = int(st.get("owner_chat_id") or 0)
    if not expected_sha:
        _supervisor_row({"type": "worker_sha_verify_skipped", "reason": "missing_current_sha"})
    deadline = started + max(float(WORKER_READY_WINDOW_SEC), 1.0)
    ceiling = started + max(float(WORKER_READY_CEILING_SEC), float(WORKER_READY_WINDOW_SEC), 1.0)
    extended = False
    while pending:
        rows_by_pid: Dict[int, List[Dict[str, Any]]] = {}
        for row in _worker_events_since(events_cursor, "worker_ready"):
            try:
                rows_by_pid.setdefault(int(row.get("pid") or 0), []).append(row)
            except (TypeError, ValueError):
                continue
        for wid, slot in list(pending.items()):
            row = _own_ready_row(slot, rows_by_pid.get(_slot_pid(slot), ()))
            if row is not None and _open_ready_slot(
                    wid, slot, row, expected_sha, owner_chat_id, started, attempt,
                    expected_branch=expected_branch):
                pending.pop(wid)
            elif not slot.proc.is_alive():
                _release_booting_slot(
                    wid, slot, started, attempt, "died_during_boot",
                    exitcode=getattr(slot.proc, "exitcode", None),
                )
                pending.pop(wid)
        if not pending:
            break
        if time.time() >= deadline:
            if extended or time.time() >= ceiling:
                break
            # The cursor belongs to this spawn attempt; foreign or older progress
            # cannot buy capacity for a silent slot in the same wave.
            starting_pids = {str(row.get("pid") or "")
                             for row in _worker_events_since(events_cursor, "worker_starting")}
            for wid, slot in list(pending.items()):
                if str(_slot_pid(slot)) not in starting_pids:
                    _replace_unready_slot(wid, slot, owner_chat_id, started, attempt)
                    pending.pop(wid)
            if not pending:
                break
            extended = True
            deadline = ceiling
            _supervisor_row({
                "type": "worker_ready_window_extended", "attempt": attempt,
                "worker_ids": sorted(pending), "window_sec": float(WORKER_READY_WINDOW_SEC),
                "ceiling_sec": float(WORKER_READY_CEILING_SEC),
            })
        time.sleep(0.25)
    for wid, slot in list(pending.items()):
        _replace_unready_slot(wid, slot, owner_chat_id, started, attempt,
                              window_sec=float(WORKER_READY_CEILING_SEC if extended else WORKER_READY_WINDOW_SEC))
        pending.pop(wid)


def _own_ready_row(slot: Any, rows: Any) -> Optional[Dict[str, Any]]:
    """The child's own ``worker_ready`` row among the rows naming its pid, or None.

    A row whose measured birth differs from the slot's belongs to another process that held
    the pid (a stale or reused pid): never this child's. An equal kernel birth wins over an
    exact spelling, which wins over a row without one. Without a slot birth the newest row is
    taken: an earlier holder of a reused pid died, and so wrote its row, before this child
    received the pid.
    """
    birth, kernel = str(getattr(slot, "process_birth", "") or ""), getattr(slot, "kernel_birth", "")
    agreeing = [row for row in rows if _births_agree(slot, row)]
    same = [row for row in agreeing if same_birth(kernel, row.get("kernel_birth")) is True]
    exact = [row for row in agreeing if birth and str(row.get("process_birth") or "") == birth]
    return (same or exact or agreeing or [None])[-1]


_DRIFT_NOTICE_LOCK = threading.Lock()
_ACTIVE_DRIFT_NOTICES: Dict[Tuple[str, str, int], set[Tuple[str, str, str]]] = {}
_DRIFT_NOTICE_RECEIPTS: Dict[Tuple[Tuple[str, str, int], Tuple[str, str, str]], Tuple[str, str, str, str]] = {}


def _drift_notice_scope(owner_chat_id: int) -> Tuple[str, str, int]:
    return (str(_pool().DRIVE_ROOT), str(_pool().REPO_DIR), int(owner_chat_id))


def _worker_sha_relation(expected_sha: str, observed_sha: str) -> Dict[str, Any]:
    """Read ancestry without fetching or the mutating git index-repair path.

    Only a negative answer needs a second read: shallow history cannot prove
    non-ancestry, even when both commit objects are present locally.
    """
    if not expected_sha:
        return {"relation": "not_applicable"}
    if not observed_sha:
        return {"relation": "unavailable", "relation_error": "missing_observed_sha"}
    if observed_sha == expected_sha:
        return {"relation": "equal"}
    options = dict(cwd=_pool().REPO_DIR, capture_output=True, text=True,
                   timeout=_WORKER_SHA_LOOKUP_TIMEOUT_SEC,
                   env={**os.environ, "GIT_NO_LAZY_FETCH": "1"})
    try:
        result = subprocess.run(
            ["git", "merge-base", "--is-ancestor", expected_sha, observed_sha],
            **options,
        )
        if result.returncode == 0:
            return {"relation": "descendant"}
        if result.returncode == 1:
            shallow = subprocess.run(["git", "rev-parse", "--is-shallow-repository"], **options)
            if shallow.returncode == 0 and shallow.stdout.strip() == "false":
                # An older ancestor and a different branch both belong here.
                return {"relation": "non_descendant"}
            return {"relation": "unavailable", "relation_returncode": shallow.returncode,
                    "relation_error": ("shallow_history" if shallow.stdout.strip() == "true"
                                       else "history_completeness_unavailable")}
    except Exception as exc:
        return {"relation": "unavailable", "relation_error": str(exc),
                "relation_error_type": type(exc).__name__}
    return {"relation": "unavailable", "relation_returncode": result.returncode,
            "relation_error": result.stderr.strip()}


def _open_ready_slot(
    wid: int, slot: Any, row: Dict[str, Any], expected_sha: str, owner_chat_id: int,
    started: float, attempt: int, *, expected_branch: str = "",
) -> bool:
    """Open the ready slot before the diagnostic checkout comparison.

    Ancestry of the observed checkout against the baseline is diagnostic only:
    a descendant stays in the supervisor log; a non-descendant or an unavailable
    check warns the owner chat once per distinct condition; no baseline skips.
    """
    with _queue_lock:
        pid = _slot_pid(slot)
        owned = (_pool().WORKERS.get(wid) is slot
                 and slot.booting and not slot.retiring
                 and not getattr(slot, "readiness_exhausted", False)
                 and pid > 0 and row.get("pid") == pid
                 and _births_agree(slot, row)
                 and slot.proc.is_alive())
        if owned:
            # A birth the parent could not measure is adopted from the child, which measured it alive.
            slot.process_birth = str(slot.process_birth or row.get("process_birth") or "")
            slot.ready_identity = (pid, slot.process_birth)
            slot.booting = False
            slot.reaping = False
            pool_admission.note_ready(row)  # growth after a readiness park resumes; this generation's fresh size
    if not owned:
        return False
    observed_sha = str(row.get("git_sha") or "").strip()
    ok = (bool(observed_sha) and observed_sha == expected_sha) if expected_sha else None
    wait_sec = round(time.time() - started, 2)
    relation = _worker_sha_relation(expected_sha, observed_sha)
    rel_kind = str(relation.get("relation") or "")
    server_head = ""
    if rel_kind in {"non_descendant", "unavailable"}:
        from ouroboros.server_process import server_source_baseline

        server_head = str(server_source_baseline() or "").strip()
    _supervisor_row({
        "type": "worker_sha_verify",
        "ok": ok,
        "expected_sha": expected_sha,
        "observed_sha": observed_sha,
        **({"server_head_sha": server_head} if server_head else {}),
        "worker_pid": row.get("pid"),
        "worker_id": wid,
        "wait_sec": wait_sec,
        "attempt": attempt,
        "slot_opened": owned,
        **relation,
    })
    if owner_chat_id and rel_kind in {"equal", "descendant"}:
        scope = _drift_notice_scope(owner_chat_id)
        with _DRIFT_NOTICE_LOCK:
            _ACTIVE_DRIFT_NOTICES.pop(scope, None)
            for key in [k for k in _DRIFT_NOTICE_RECEIPTS if k[0] == scope]:
                _DRIFT_NOTICE_RECEIPTS.pop(key, None)
    elif owner_chat_id and rel_kind in {"non_descendant", "unavailable"}:
        scope = _drift_notice_scope(owner_chat_id)
        episode = (rel_kind, expected_sha, observed_sha)
        matches_server = bool(server_head and observed_sha and server_head == observed_sha)
        if rel_kind == "non_descendant":
            phrase = (
                "The running checkout is not a descendant of the commit recorded in state, though the worker matches the server and continues working."
                if matches_server else
                "A worker's checkout, read after it started, is not a descendant of the commit recorded in state; work continues."
            )
        else:
            phrase = (
                "The checkout commit recorded in state could not be compared with the running checkout, though the worker matches the server and continues working."
                if matches_server else
                "A worker's checkout, read after it started, could not be compared with the commit recorded in state; work continues."
            )
        reason_raw = str(relation.get("relation_error") or relation.get("relation_error_type") or "").strip()
        parts = [
            f"state baseline {expected_sha}" + (f" ({expected_branch})" if expected_branch else ""),
            f"observed {observed_sha or 'unknown'}",
            f"server baseline {server_head or 'unknown'}",
        ]
        details_text = ", ".join(parts) + (f"; {reason_raw}" if reason_raw else "")
        with _DRIFT_NOTICE_LOCK:
            claimed = _ACTIVE_DRIFT_NOTICES.setdefault(scope, set())
            should_send = episode not in claimed
            if should_send:
                claimed.add(episode)
                delivery_id, first_ts, frozen_phrase, frozen_details = _DRIFT_NOTICE_RECEIPTS.setdefault(
                    (scope, episode),
                    (f"worker_drift:{uuid.uuid4().hex[:12]}", utc_now_iso(), phrase, details_text),
                )
        if should_send:
            from ouroboros.host_notice import notice

            meta = {"notice": notice("worker_checkout_drift", step="restart", details=frozen_details),
                    "delivery_id": delivery_id}
            try:
                sent = _pool().send_with_budget(  # static translatable phrase + step; full operands/Git reason in Details (DESIGN principle 7)
                    owner_chat_id, frozen_phrase,
                    progress_meta=meta, ts=first_ts, require_write=True,
                    role="system", system_type="worker_readiness_notice",
                )
            except Exception:
                sent = False
                log.warning("worker_checkout_drift notice delivery failed", exc_info=True)
            if sent is False:
                with _DRIFT_NOTICE_LOCK:
                    current = _DRIFT_NOTICE_RECEIPTS.get((scope, episode))
                    if current is not None and current[0] == delivery_id:
                        (_ACTIVE_DRIFT_NOTICES.get(scope) or set()).discard(episode)
    return True


def _release_booting_slot(
    wid: int, slot: Any, started: float, attempt: int, reason: str, **detail: Any,
) -> None:
    """Hand a booting slot to the crash detector: ``reaping`` cleared if it is still ours, one typed row.

    "Ours" means still registered in the pool and not readiness-exhausted; any other
    slot is left untouched and the row records ``slot_released=False``.

    ``died_during_boot`` carries the exit code.
    """
    with _queue_lock:
        owned = (_pool().WORKERS.get(wid) is slot
                 and slot.booting and not slot.retiring
                 and not getattr(slot, "readiness_exhausted", False))
        if owned:
            slot.booting = False
            slot.reaping = False
    _supervisor_row({
        "type": "worker_ready_released",
        "reason": reason,
        "worker_id": wid,
        "pid": _slot_pid(slot),
        "waited_sec": round(time.time() - started, 2),
        "attempt": attempt,
        "slot_released": owned,
        **detail,
    })


def kill_worker_tree(pid: int, *, keep_services: bool = False, kept: Any = None, panic_process=None):
    """The ONE worker process-tree kill, for every teardown and backstop.

    A worker's tree is not the worker's property: the installation's daemon roots (``daemon``-scope
    custody rows — the shared Claudexor daemon when a task worker was the first to need it) outlive
    every worker and server generation, so they and their descendants are spared. ``keep_services``
    additionally spares the deliberately kept session services a verifier still needs when ONE task
    is cancelled or timed out, or an idle worker retires (``kept``: the leaders its caller already
    read); a generation change ends those services with the generation, so the pool paths leave it
    off. The platform helper applies the same retained-subtree contract on every OS.
    """
    from ouroboros.platform_layer import kill_pid_tree, request_process_tree_kill
    if panic_process is not None:
        # Explicit Panic has already requested installation-owned daemon stops.
        # The supplied multiprocessing handle proves ownership without reading
        # custody under the pool/queue locks. Ordinary teardown is unchanged.
        if panic_process.pid != pid:
            raise ValueError("Panic worker identity mismatch")
        return request_process_tree_kill(panic_process)
    from supervisor import queue as _q

    spared = _q._retained_daemon_pids()
    if keep_services:
        spared |= _q._kept_service_pids() if kept is None else set(kept)
    kill_pid_tree(pid, exclude_pids=spared)


def stop_worker_job(proc: Any) -> bool:
    """The worker ownership seam (with ``join_worker`` and ``worker_exited``): True, never by PID, for a gated Windows
    worker's exact Job (``WorkerJob``), asked to end (an ``unknowable`` one once, then told once), or a failed start's
    child in no Job (``_ouroboros_gate_only``: its spawn asked its own handle). False leaves ``kill_worker_tree``."""
    if (job := vars(proc).get("_ouroboros_worker_job")) is None:
        return bool(vars(proc).get("_ouroboros_gate_only"))
    if not vars(proc).get("_ouroboros_job_told"):  # its holders keep it; Panic asks every unsettled Job on its own
        if (problem := "" if job.unknowable and job.ending else job.request()) or job.unknowable:
            proc._ouroboros_job_told = job.unknowable
            log.warning("Worker %s Job stop unconfirmed: %s%s", proc.pid, problem or "its end is unknowable",
                        "; asked no more, it stays held until a Restart" if job.unknowable else "")
    return True


def join_worker(proc: Any, timeout: float) -> None:
    """Off the queue lock, wait inside ``timeout`` for the root and, for a gated worker, for its whole Job
    (``WorkerJob.settle``: native reads, the only ones that can settle it)."""
    deadline = time.monotonic() + timeout
    proc.join(timeout=timeout)
    if (job := vars(proc).get("_ouroboros_worker_job")) is not None and not proc.is_alive():
        job.settle(max(0.0, deadline - time.monotonic()))


def worker_exited(proc: Any) -> bool:
    """The root has exited and, for a gated worker, its Job has settled (``WorkerJob.settled``, no native call, so
    it answers under the queue lock). Root death alone is the intake trigger: a Job member may still run, so
    nothing retries, recovers, releases or replaces before a ``join_worker`` settles it."""
    job = vars(proc).get("_ouroboros_worker_job")
    return not proc.is_alive() and (job is None or job.settled)


def carry_unconfirmed_start(proc: Any, wid: int, lane: str = LANE_PROJECT) -> None:
    """Before any IPC close: a failed start's gated child holds no slot, so until a stop confirms its Job, or its own
    end when no Job held it, the stop and Update census carry it (``workers._UNCONFIRMED_EXITS``)."""
    try:
        ended = worker_exited(proc)
    except Exception:
        ended = False  # unknown is unconfirmed
    if not ended and any(vars(proc).get(key) for key in ("_ouroboros_worker_job", "_ouroboros_gate_only")):
        _pool()._UNCONFIRMED_EXITS.append(_pool().Worker(wid=wid, proc=proc, in_q=None, lane=lane))


def rollback_worker_start(slots: Any) -> None:
    """Off Q: end children never installed in a pool, by their exact Job if gated. The next stop asks again
    and counts any whose exit is unconfirmed (``_UNCONFIRMED_EXITS``). One child's error never skips the others."""
    from supervisor.worker_process import close_worker_stop_channel

    for w in slots:
        try:
            if not stop_worker_job(w.proc):
                w.proc.terminate()
            join_worker(w.proc, 2)
        except Exception:
            log.debug("Rollback of worker %s failed", w.wid, exc_info=True)
        carry_unconfirmed_start(w.proc, w.wid, w.lane)
        try:
            close_worker_stop_channel(w.proc)
        except Exception:
            log.debug("Rollback of worker %s kept its stop channel", w.wid, exc_info=True)


def _booting_slot_current(wid: int, slot: Any) -> bool:
    """This watcher's booting slot is still the pool's own at ``wid``; a pool restart replaces or clears it."""
    with _queue_lock:
        return _pool().WORKERS.get(wid) is slot and slot.booting and not slot.retiring


def _replace_unready_slot(wid: int, slot: Any, owner_chat_id: int, started: float, attempt: int,
                         window_sec: float = 0.0) -> None:
    """No worker_ready inside the window: tear the child down and replace the slot, bounded.

    The lifecycle serializer guards pool membership, never a native wait: the kill and join run
    without it, since the booting slot is unassignable and only this watcher acts on it. The
    replace/park step takes it (lifecycle -> queue lock order, like every pool start/kill/respawn)
    and re-validates the identity first, so a generation change (``kill_workers`` ->
    ``spawn_workers``) that installed a fresh live slot at ``wid`` meanwhile is never evicted by
    this stale watcher's respawn. A stop it cannot confirm (the child outlives the kill, or the
    kill raised) stays charged with this attempt until the reaper observes the death.
    """
    if not _booting_slot_current(wid, slot):
        return
    pid = _slot_pid(slot)
    action = "respawn" if attempt < WORKER_READY_MAX_ATTEMPTS else "parked"
    _supervisor_row({
        "type": "worker_ready_timeout",
        "reason": "no_worker_ready",
        "worker_id": wid,
        "pid": pid,
        "waited_sec": round(time.time() - started, 2),
        "window_sec": float(window_sec or WORKER_READY_WINDOW_SEC),
        "attempt": attempt,
        "max_attempts": int(WORKER_READY_MAX_ATTEMPTS),
        "action": action,
    })
    try:
        if pid:
            stop_worker_job(slot.proc) or kill_worker_tree(pid)
        join_worker(slot.proc, 2)
    except Exception:
        log.warning("Teardown of unready worker %d is unconfirmed", wid, exc_info=True)
    if not worker_exited(slot.proc):
        _defer_unready_teardown(wid, slot, owner_chat_id, started, attempt)
        return  # stop unconfirmed: never spawn beside it
    if _booting_slot_current(wid, slot):
        _replace_or_park_unready_slot(wid, slot, owner_chat_id, started, attempt)


def _defer_unready_teardown(wid: int, slot: Any, owner_chat_id: int, started: float, attempt: int) -> None:
    """Hand a booting slot whose stop is unknown to the reaper, charged and unassignable.

    It is no longer future capacity, and its attempt count travels with the job.
    """
    from supervisor import queue

    with _queue_lock:
        if (_pool().WORKERS.get(wid) is not slot or not slot.booting or slot.retiring
                or getattr(slot, "readiness_exhausted", False)):
            return
        queue._ensure_reaper_started()
        slot.booting, slot.reaping = False, True
        queue._reap_queue.put({"kind": "unready_worker_teardown", "worker_id": wid, "worker": slot,
                               "owner_chat_id": owner_chat_id, "started": started, "attempt": attempt,
                               "drive_root": str(_pool().DRIVE_ROOT), "first_stop": True})


def _unready_teardown_current(job: dict, slot: Any) -> bool:
    """The reaper's unready slot is still this pool's own, charged, held by no stop, neither booting nor parked."""
    with _queue_lock:
        return (str(_pool().DRIVE_ROOT) == job["drive_root"] and _pool().WORKERS.get(job["worker_id"]) is slot
                and not stop_held(slot) and not slot.booting and not slot.retiring
                and not getattr(slot, "readiness_exhausted", False))


def finish_unready_teardown(job: dict) -> None:
    """The reaper's half: confirmed death continues the SAME bounded replace/park step.

    Unconfirmed death raises ``TerminalFileRecoveryPending`` (``unsettled_end``); the reaper retains the job for the
    next health tick, whose re-drive repeats one bounded tree kill and then joins without waiting.
    It is never a crash, and the count never resets. The kill and join hold no lifecycle
    serializer (the slot stays reserved under Q); the replace/park step takes it and re-validates.
    """
    from supervisor.task_reaper import unsettled_end

    slot, wid = job["worker"], job["worker_id"]
    if not _unready_teardown_current(job, slot):
        return
    if not worker_exited(slot.proc) and _slot_pid(slot):
        stop_worker_job(slot.proc) or kill_worker_tree(_slot_pid(slot))
        join_worker(slot.proc, 2 if job.pop("first_stop", False) else 0)  # the first stop sees an ordinary exit now
    if not worker_exited(slot.proc):
        raise unsettled_end(job, slot.proc, "was stopped unready but has not ended",
                           "unready worker stop is not yet confirmed")
    if _unready_teardown_current(job, slot):
        _replace_or_park_unready_slot(wid, slot, job["owner_chat_id"], job["started"], job["attempt"])


def _replace_or_park_unready_slot(wid: int, slot: Any, owner_chat_id: int, started: float, attempt: int) -> None:
    """After a confirmed stop: retry or park; only the first park since a ready notifies the owner."""
    if attempt < WORKER_READY_MAX_ATTEMPTS:
        try:
            respawn_worker(wid, ready_attempt=attempt + 1, expected_worker=slot)
        except Exception:
            log.warning("Respawn of unready worker %d failed; clearing reaping for recovery", wid, exc_info=True)
            with _queue_lock:
                if _pool().WORKERS.get(wid) is slot:
                    slot.booting = False
                    slot.reaping = False  # the crash detector recovers the dead slot
        return
    log.error("Worker %d never confirmed ready in %d attempts; slot parked until restart", wid, attempt)
    with _WORKER_LIFECYCLE_LOCK, _queue_lock:
        if (_pool().WORKERS.get(wid) is not slot or project_fenced(slot)
                or not worker_exited(slot.proc)):
            return
        slot.readiness_exhausted = slot.reaping = True
        slot.booting = False
        pool_admission.note_park(slot)  # count this park until the next successful worker_ready
        first_park = pool_admission.parked(_pool().WORKERS.values()) == 1
    if owner_chat_id and first_park:
        from ouroboros.host_notice import fields

        _pool().send_with_budget(  # the slot, its attempts and its wait are the notice's details
            owner_chat_id, "A worker never confirmed it was ready, so its slot is set aside.",
            progress_meta=fields("worker_slot_parked", step="restart", details=(
                f"worker slot {wid}: {attempt} attempts, {time.time() - started:.0f} s on the last one")),
            role="system", system_type="worker_readiness_notice")
    if is_project_slot(slot):
        _pool().disable_exhausted_worker_pool()


def _record_worker_processes(slots: Optional[Dict[int, Any]] = None) -> None:
    """Record worker identity in the process ledger for restart custody.

    A captured birth means the row exists: a spawn records only its fresh child,
    never every survivor again (linear in spawns, not pool size times churn).
    A spawn's readiness thread passes its own ``slots``; without them the whole
    pool is visited. The birth is written under Q, beside the readiness owner.
    """
    try:
        from ouroboros.process_custody import record_process

        for w in list((_pool().WORKERS if slots is None else slots).values()):
            if w.proc.pid and is_worker_slot(w) and not getattr(w, "process_birth", ""):
                was_alive = w.proc.is_alive()
                record = record_process(
                    _pool().DRIVE_ROOT,
                    pid=int(w.proc.pid),
                    cmd=f"ouroboros-worker-{w.wid}",
                    purpose=f"worker:{w.wid}",
                    scope="session",
                )
                if was_alive and w.proc.is_alive():
                    from ouroboros.process_identity import process_kernel_birth

                    fingerprint = record["fingerprint"]
                    kernel = process_kernel_birth(int(w.proc.pid)) or ""
                    with _queue_lock:
                        w.process_birth = (w.process_birth or fingerprint.get("start_time_boot")
                                           or fingerprint.get("start_time") or "")
                        # beside the legacy birth: kernel evidence for _births_agree and the exit door (worker_health)
                        w.kernel_birth = getattr(w, "kernel_birth", "") or (kernel if w.proc.is_alive() else "")
    except Exception:
        log.warning("Failed to ledger worker pids; readiness falls back to the child's birth or pid", exc_info=True)


@_serialized_worker_lifecycle
def kill_workers_for_update(
    *, result_reason: str, terminal_status: str = "interrupted",
    preserve_running_task_ids: Optional[set[str]] = None,
) -> List[str]:
    """Stop the current pool and return anything whose death could not be proven."""
    with _queue_lock:
        fenced = list(_pool().WORKERS.values())
    teardown_error = ""
    try:
        kill_ok = _pool().kill_workers(
            result_reason=result_reason, terminal_status=terminal_status, disable_reason="managed_update",
            preserve_pending=True, preserve_running_task_ids=set(preserve_running_task_ids or ()),
            retain_saved_work=True,  # the update's restart returns what was saved (#1563)
            reconcile_review_custody=False,  # Final death proof below owns this batch.
        )
        if kill_ok is False:
            teardown_error = "teardown:queue_snapshot_persist_failed"
    except Exception as exc:
        teardown_error = f"teardown:{type(exc).__name__}: {exc}"
    survivors: List[str] = []
    dead_review_pids: set[int] = set()
    for worker in fenced:
        try:
            if worker.proc.pid and not worker_exited(worker.proc):
                stop_worker_job(worker.proc) or kill_worker_tree(worker.proc.pid)
                join_worker(worker.proc, 3)
            elif worker.proc.is_alive():  # an inline executor's thread: cooperative, at its next control boundary
                worker.proc.terminate()
                worker.proc.join(timeout=3)
            if not worker_exited(worker.proc):
                survivors.append(f"worker:{worker.proc.pid or worker.wid}")
            else:
                dead_review_pids.add(int(getattr(worker.proc, "pid", 0) or 0))
                if stop_held(worker) and _pool().WORKERS.get(worker.wid) is worker:
                    # Its Job settled only after the stop's settlement held its rows: not a quiesced writer.
                    survivors.append(f"worker:{worker.proc.pid}:held")
        except Exception as exc:
            survivors.append(f"worker:{worker.wid}:{type(exc).__name__}")
    reconcile_confirmed_dead_review_owners(_pool().DRIVE_ROOT, dead_review_pids)
    survivors.extend(f"worker:{w.proc.pid}:failed_start" for w in _pool()._UNCONFIRMED_EXITS)
    if teardown_error:
        survivors.append(teardown_error)
    return survivors


def _kill_survivors(slots: Any = None) -> None:
    """Force-kill the given workers (default: every slot) and their descendant trees (daemon roots spared)."""
    for w in list(_pool().WORKERS.values() if slots is None else slots):  # read outside the queue lock while a dead slot may retire
        pid = w.proc.pid
        if pid is None:
            continue
        if not worker_exited(w.proc):
            stop_worker_job(w.proc) or kill_worker_tree(pid)
            join_worker(w.proc, 2)


def respawn_worker(wid: int, *, ready_attempt: int = 1, expected_worker: Any = None) -> bool:
    """Read admission off both locks, then replace only the captured dead slot.

    A slow native probe must not hold Stop, conversation dispatch or a warm return.
    Membership, liveness and the generation's fence are rechecked after it returns.
    """
    from supervisor.worker_process import job_refused

    with _queue_lock:
        old = _pool().WORKERS.get(wid)
        if (old is None or project_fenced(old) or not worker_exited(old.proc)
                or (expected_worker is not None and old is not expected_worker)):
            return False
    reading = pool_admission.read() if is_project_slot(old) and is_worker_slot(old) and not job_refused() else None
    with _WORKER_LIFECYCLE_LOCK:
        with _queue_lock:
            if _pool().WORKERS.get(wid) is not old or project_fenced(old) or not worker_exited(old.proc):
                return False
        if not is_worker_slot(old) or job_refused():
            return retire_worker(wid, old)
        if not getattr(old, "active_capacity", True):
            return bool(retire_or_replace_worker(wid, old, reading=reading))
        ready_attempt = max(ready_attempt, getattr(old, "replacement_ready_attempt", 1))
        if _replacement_waits(wid, old, reading, ready_attempt):
            old.replacement_ready_attempt = ready_attempt
            return False
        return _spawn_worker_slot(wid, old, ready_attempt=ready_attempt, lane=getattr(old, "lane", LANE_PROJECT))


def _replacement_waits(wid: int, slot: Any, reading: Any, ready_attempt: int = 1) -> bool:
    """Apply a pre-lock reading to a dead project replacement, under the serializer.

    No reading means the caller cannot start a project process now. Maintenance
    uses that case to leave its last dead member for the off-loop crash reaper.
    A critical hold keeps that member, and a slot past its first readiness attempt, whose
    count would die with it, for the crash reaper's next replacement; it retires any other.
    A slot-local mark deduplicates the critical hold; retiring the slot releases it.
    """
    if not is_project_slot(slot):
        return False
    critical = reading is not None and reading.memory is not None and reading.memory.pressure is True
    if reading is not None and not critical:
        return False
    with _queue_lock:
        if _pool().WORKERS.get(wid) is not slot or project_fenced(slot) or not worker_exited(slot.proc):
            return True
        last = provides_pool(wid) and pool_member_count() == 1
        kept = last or (critical and ready_attempt > 1)
        if kept:
            slot.booting = slot.reaping = slot.retiring = False
            # Kept as its replacement would start: without the settled task, whose retry may run
            # elsewhere. A RUNNING row that still names this slot keeps it for the crash detector.
            running = _pool().RUNNING.get(slot.busy_task_id) if slot.busy_task_id else None
            if not (isinstance(running, dict) and running.get("worker_id") == wid):
                slot.busy_task_id = None
    if not critical:
        return True
    if kept and getattr(slot, "replacement_pressure_held", False):
        return True
    outcome = ("kept_last_member" if last else "kept_readiness_attempt" if kept
               else "retired" if retire_worker(wid, slot) else "fence_owns_it")
    if kept:
        slot.replacement_pressure_held = True
    _supervisor_row({"type": "worker_replacement_held", "worker_id": wid, "reason": "memory_pressure_critical",
                     "read_at": reading.at, "outcome": outcome})
    return True


def retire_worker(wid: int, slot: Any) -> bool:
    """Forget only a confirmed-dead slot; parked tasks never mint replacements.

    A fenced pool forgets nothing: its stop owns the captured membership. Survivors' rows are not re-ledgered.
    """
    with _queue_lock:
        if project_fenced(slot) or _pool().WORKERS.get(wid) is not slot or not worker_exited(slot.proc):
            return False
        _pool().WORKERS.pop(wid)
    from supervisor.worker_health import owe_worker_exit
    from supervisor.worker_process import close_worker_stop_channel
    owe_worker_exit(slot)  # an idle retirement also ends this process's earlier tasks' claims
    close_worker_stop_channel(slot.proc)
    try:
        slot.in_q.close()
        slot.in_q.cancel_join_thread()
    except Exception:
        log.debug("Failed to close retired worker queue", exc_info=True)
    return True


def retire_or_replace_worker(wid: int, slot: Any, *, reading: Any = None) -> str:
    """Forget a confirmed-dead slot, but replace an enabled pool's last member in place.

    Growth needs a member except when a refused Job forbids all starts until Restart. A fence forgets and starts
    nothing. Serializer held, not Q."""
    from supervisor.worker_process import job_refused

    with _queue_lock:
        last = (provides_pool(wid) and pool_member_count() == 1
                and _pool().WORKERS.get(wid) is slot and worker_exited(slot.proc))
        fenced = project_fenced(slot)
    if not last or job_refused():
        return "retired" if retire_worker(wid, slot) else ""
    if not fenced and is_worker_slot(slot) and _replacement_waits(wid, slot, reading):
        return ""  # a critical verdict holds the start; the dead last member stays for the tick after it
    try:
        return ("replaced" if not fenced and is_worker_slot(slot)
                and _spawn_worker_slot(wid, slot, lane=getattr(slot, "lane", LANE_PROJECT)) else "")
    except SpawnRefusedInMarkerWindow:
        return ""  # the window forbids the child; the dead last member stays for the tick after it


def request_worker_quiescence(slot: Any) -> None:
    """One probe per idle spell; late work can finish while the slot stays assignable.

    Called under Q. A real assignment revokes the token before its queue put.
    The child answers only once its local reviews, tool futures (late callbacks
    included) and abandoned senders settle (``worker_process.worker_main``).
    """
    if not slot.quiescence_token:
        token = uuid.uuid4().hex
        slot.in_q.put({"type": "worker_quiescence", "token": token})
        slot.quiescence_token = token
        slot.quiescence_confirmed = False


def handle_worker_quiescent(event: dict, ctx: Any) -> None:
    with _queue_lock:
        slot = ctx.WORKERS.get(event.get("worker_id"))
        if (slot is not None and slot.busy_task_id is None and worker_ready(slot)
                and event.get("pid") == _slot_pid(slot)
                and _births_agree(slot, event)
                and event.get("token") == slot.quiescence_token and slot.quiescence_token):
            slot.quiescence_confirmed = True
            # Best-effort dialogue rows it still holds: counted lost only if this slot is retired.
            slot.quiescence_retained_rows = max(0, int(event.get("retained_rows") or 0))


def retire_quiescent_worker(slot: Any) -> bool:
    """Reserve an acknowledged idle worker for the existing off-loop reaper.

    Lifecycle -> Q caller owns the demand/resume decision. Its reservation stays
    charged through a failed kill or unconfirmed death; no task terminal is made.
    """
    from supervisor import queue

    with _queue_lock:
        if (project_fenced(slot) or _pool().WORKERS.get(slot.wid) is not slot
                or slot.busy_task_id is not None or not worker_ready(slot)):
            return False
        request_worker_quiescence(slot)
        if not slot.quiescence_confirmed:
            return False
        queue._ensure_reaper_started()
        slot.retiring = slot.reaping = True
        try:
            queue._reap_queue.put({"kind": "idle_worker_retirement", "worker_id": slot.wid,
                                   "worker": slot, "token": slot.quiescence_token,
                                   "drive_root": str(_pool().DRIVE_ROOT), "first_stop": True})
        except Exception:
            slot.retiring = slot.reaping = False
            raise
        return True


def _idle_retirement_current(job: dict, slot: Any) -> bool:
    """The reserved acknowledged actor is still this pool's own, and no stop fence owns membership."""
    with _queue_lock:
        return (str(_pool().DRIVE_ROOT) == job["drive_root"]
                and _pool().WORKERS.get(slot.wid) is slot and slot.retiring
                and slot.busy_task_id is None and job["token"] == slot.quiescence_token
                # A captured fence stop keeps membership stable; its owner tears down.
                and not project_fenced(slot))


def _return_idle_worker(job: dict, slot: Any, why: str) -> None:
    """Withdraw a retirement no signal began: the slot is assignable again and must confirm quiescence anew."""
    with _queue_lock:
        if _idle_retirement_current(job, slot):
            slot.retiring = slot.reaping = False
            slot.quiescence_token, slot.quiescence_confirmed = "", False
    log.warning("Idle worker %s stays in the pool: %s", slot.wid, why)


def reap_idle_worker(job: dict) -> None:
    """Kill only the reserved acknowledged actor, sparing its kept services, then forget only confirmed
    death (an enabled pool's last member is replaced). The first stop's bounded join sees an ordinary exit
    now; one row records it. Retirement is discretionary: when custody cannot name every kept service
    before the first signal (``launch_custody.kept_service_spare``), the worker returns to the pool
    instead, until a later retirement reads it whole; a begun stop keeps its spare.

    The lifecycle serializer guards membership, never a native wait: the slot is reserved under Q
    (``retiring``), so the kill and join run without it and assignment keeps its turn; the
    membership step takes it after re-validating the identity. An unconfirmed stop is ``unsettled_end``.
    """
    from supervisor.task_reaper import unsettled_end

    slot = job["worker"]
    if not _idle_retirement_current(job, slot):
        return
    if not worker_exited(slot.proc):
        if not stop_worker_job(slot.proc):  # a gated worker's kept services were never in its Job
            if "kept" not in job:  # decided once, before the first signal; a cancel/timeout kill never waits on it
                from ouroboros.launch_custody import kept_service_spare

                kept = kept_service_spare(job["drive_root"])
                if kept.blind:
                    _return_idle_worker(job, slot, kept.blind)
                    return
                job["kept"] = kept.pids
            kill_worker_tree(_slot_pid(slot), keep_services=True, kept=job["kept"])
        # Each health-tick re-drive repeats one bounded stop, then joins without waiting.
        join_worker(slot.proc, 2 if job.pop("first_stop", False) else 0)
    if not worker_exited(slot.proc):
        raise unsettled_end(job, slot.proc, "was stopped for idle retirement but has not ended",
                           "idle worker stop is not yet confirmed")
    reading = pool_admission.read() if is_project_slot(slot) else None
    with _WORKER_LIFECYCLE_LOCK:
        outcome = _idle_retirement_current(job, slot) and retire_or_replace_worker(slot.wid, slot, reading=reading)
    if outcome:
        lost = int(getattr(slot, "quiescence_retained_rows", 0) or 0)
        _supervisor_row({"type": "worker_retired", "worker_id": slot.wid, "pid": _slot_pid(slot), "token": job["token"],
                         "process_birth": slot.process_birth, "replaced": outcome == "replaced",
                         **({"dialogue_rows_lost": lost} if lost else {})})


@_serialized_worker_lifecycle
def reconcile_worker_capacity(residual_demand, reading: Any = None) -> None:
    """Demand-sized growth; one stable ready spare at quiescence, with no idle timer.

    ``residual_demand()`` answers, under Q, how many rows the assignment pass chose that no idle
    worker took (``dispatch_choice.run_pass``; None: the pass was blocked); it reads no store and
    runs no chooser. Booting slots can satisfy that demand; exhausted or retiring slots cannot.
    New processes start only as ``admissible_starts`` admits them from the pass's ``reading``
    (None: the pass did not read the machine, so nothing starts).

    Growth and retirement take the lifecycle serializer, then Q; a spawn starts outside
    Q. Surplus is retired through the quiescence probe; retirement kills with kept services
    and frees a process only on confirmed death; it is intentional, never a crash, and
    there is no idle timer, rotation or setting.
    """
    from supervisor.conversation_lane import reconcile_conversation_lane

    # The conversation lane first (owner decision 4A): its one reserved spare is
    # replenished and its awaiting turns dispatched whatever the project fence says.
    reconcile_conversation_lane()
    with _queue_lock:
        members = pool_member_count()
        if not members or _pool()._WORKER_POOL_DISABLED_REASON:
            return
        demand = residual_demand()
        if demand is None or (_pool().repo_writer_admission_closed() and not demand):
            return
        # The pool's one quiescent spare is the conversation lane's (4A): project
        # growth buys only demand, and a pooled task after idle cold-starts.
        wanted = demand
        idle = idle_project_slots()
        missing = min(max(0, wanted - len(idle) - usable_booting()), admissible_starts(reading))
        # An empty table stops growth: a pool whose lane spare is absent keeps its last
        # idle slot, as it did before the lane existed.
        keep = wanted if members > len(idle) else max(1, wanted)
        # Ask all surplus candidates: a resident with late duties is not the spare.
        if len(idle) > keep:
            for slot in idle:
                request_worker_quiescence(slot)
            quiet = [w for w in idle if w.quiescence_confirmed]
            # Retire only acknowledged surplus; growth never creates a project spare during work.
            for slot in quiet[keep:]:
                retire_quiescent_worker(slot)
        next_id = max(0, max(_pool().WORKERS, default=-1) + 1)  # a Host pseudo-slot's negative wid is no pool address (#3149)
    for wid in range(next_id, next_id + missing):
        # Starts run without Q. The serializer excludes Stop/update/exhaustion teardown;
        # the readiness owner can still fence the pool while this start is in flight.
        from supervisor.worker_chat_lane import marker_window_closed
        from supervisor.worker_process import job_refused

        with _queue_lock:
            if (_pool()._WORKER_POOL_DISABLED_REASON or marker_window_closed() or job_refused()
                    or (_pool().repo_writer_admission_closed() and not residual_demand())):
                break
        try:
            _spawn_worker_slot(wid)
        except Exception:
            log.warning("Failed to create demanded worker", exc_info=True)
            break


def _spawn_worker_slot(wid: int, old: Any = None, *, ready_attempt: int = 1, lane: str = LANE_PROJECT) -> bool:
    """Create or replace a slot under the lifecycle serializer, outside queue lock.

    ``lane`` names the slot's lane; a conversation carrier ignores the project
    pool's stop fence (its membership is not that fence's)."""
    from supervisor.worker_chat_lane import marker_window_closed

    if marker_window_closed():  # respawn, replacement and growth alike: the window forbids every child
        raise SpawnRefusedInMarkerWindow(
            f"worker {wid} not started: a child started now would import the tree's conflict markers")
    # #2988: the replacement of a child of an update-owned start that never reported ready keeps that start's
    # request (each child still checks its base in Git); a slot once ready, growth and a new generation start untold.
    told = ({"preload_base": old.preload_base} if old is not None and getattr(old, "preload_base", "")
            and getattr(old, "ready_identity", None) is None else {})
    ctx = _pool()._get_ctx()
    in_q = ctx.Queue()
    events_cursor, spawned_at = events_log_cursor(), time.time()
    from supervisor.worker_process import close_worker_stop_channel, spawn_worker_process

    try:
        proc = spawn_worker_process(ctx, wid, in_q, _pool().get_event_q(), _pool().REPO_DIR, _pool().DRIVE_ROOT,
                                    **told)
    except Exception:
        in_q.close()
        in_q.cancel_join_thread()
        raise
    installed = False
    with _queue_lock:
        # Callers refuse a fenced start before it begins, and every fence or slot writer
        # holds this serializer (health only tries it), so this refusal is a backstop.
        if (_pool().WORKERS.get(wid) is old
                and not (_pool()._WORKER_POOL_DISABLED_REASON and lane == LANE_PROJECT)):
            fresh = _pool().Worker(wid=wid, proc=proc, in_q=in_q, busy_task_id=None, reaping=True, booting=True,
                                   lane=lane, **told)
            _pool().WORKERS[wid] = fresh
            installed = True
    if not installed:
        try:
            if proc.pid:
                stop_worker_job(proc) or kill_worker_tree(proc.pid)
            elif proc.is_alive():
                proc.terminate()
            join_worker(proc, 2)
        finally:
            carry_unconfirmed_start(proc, wid, lane)
            for close in (lambda: close_worker_stop_channel(proc), in_q.close, in_q.cancel_join_thread):
                try:  # each alone: a failing close never keeps the next one open
                    close()
                except Exception:
                    log.debug("Uninstalled worker %s kept a channel", wid, exc_info=True)
        return False
    # Close the crashed worker's old queue now that nothing can route to it,
    # otherwise its file descriptors / semaphores leak on every respawn.
    if old is not None:
        from supervisor.worker_health import owe_worker_exit

        owe_worker_exit(old)  # every replacement door: a confirmed-ended member's claims retire too
        close_worker_stop_channel(old.proc)
    if old is not None and getattr(old, "in_q", None) is not None:
        try:
            old.in_q.close()
            old.in_q.cancel_join_thread()
        except Exception:
            log.debug("Failed to close old worker queue on respawn", exc_info=True)
    # The readiness thread ledgers the child first (``_verify_worker_sha_after_spawn``).
    threading.Thread(
        target=_pool()._verify_worker_sha_after_spawn,
        args=({wid: fresh}, events_cursor, int(ready_attempt), spawned_at), daemon=True,
    ).start()
    # Do not reset _LAST_SPAWN_TIME here; respawn grace would hide a dying pool's deaths.
    return True


def _worker_pool_execution_state(pool: Any = None) -> Dict[str, Any]:
    """Queue capacity without the separate repository-writer admission policy.

    Project slots alone count: the conversation lane's carriers are outside the owner's cap
    and the exhaustion fence. A table that holds only the lane's spare is a STARTED pool with
    zero project members (growth buys them on demand). Exhaustion is counted on healthy slots:
    readiness parks since the last successful ``worker_ready`` stop growth when they outnumber
    live ready project processes (``pool_admission``); with no healthy slot left nothing can run.
    """
    from supervisor.worker_process import job_refused

    with _queue_lock:
        table = _pool().WORKERS if pool is None else pool
        projects = project_slots(table)
        has_pool = pool_member_count(table) > 0  # a lone Host thread surviving a failed spawn is no pool (#3149)
        disabled_reason = str(_pool()._WORKER_POOL_DISABLED_REASON or "")
        healthy = any(not getattr(w, "readiness_exhausted", False) for w in projects)
        if not disabled_reason and not healthy and pool_admission.parked(projects):
            disabled_reason = "worker_readiness_exhausted"
        if not disabled_reason and job_refused() and not any(  # no start before a Restart: only a live member runs
                w.proc.is_alive() and not getattr(w, "readiness_exhausted", False) for w in projects):
            disabled_reason = "worker_job_refused"
    available = has_pool and not disabled_reason
    return {
        "available": available,
        "reason_code": "" if available else "worker_pool_unavailable",
        "disabled_reason": disabled_reason or ("no_workers" if not has_pool else ""),
        "worker_count": len(projects),
    }


_DISABLED_RESULTS = {  # the pending project tasks' result when nothing recoverable can start a project worker
    "worker_readiness_exhausted": ("Worker startup attempts were exhausted before this task could run. "
                                   "Use /restart to restore the worker pool, then submit the task again."),
    "worker_job_refused": ("Windows would not let this server start a project worker safely, so this task could "
                           "not run. Use /restart to restore the worker pool, then submit the task again."),
}


def disable_exhausted_worker_pool() -> bool:
    """Use the existing terminalization owner only after all recoverable capacity is gone."""
    # Health checks must not delay event intake behind another lifecycle operation.
    # Admission already reads exhaustion independently; cleanup retries on the next tick.
    if not _WORKER_LIFECYCLE_LOCK.acquire(blocking=False):
        return False
    try:
        with _queue_lock:
            # A dead/finishing task may still own a saved child result. Its existing
            # completion/reaper must settle that result before pending-only disablement.
            # The conversation lane's rows are not the project pool's to settle.
            project_running = any(not conversation_row(meta) for meta in _pool().RUNNING.values())
            reason = _pool()._worker_pool_execution_state()["disabled_reason"]
            if project_running or reason not in _DISABLED_RESULTS or (  # once: a recorded disable is settled
                    reason == _pool()._WORKER_POOL_DISABLED_REASON and not project_slots()):
                return False
        return _pool().kill_workers(disable_reason=reason, terminal_status="failed",
                                    result_reason=_DISABLED_RESULTS[reason], lanes=frozenset({LANE_PROJECT}))
    finally:
        _WORKER_LIFECYCLE_LOCK.release()


def conversation_row(meta: Any) -> bool:
    """A RUNNING row the conversation lane admitted (its carrier may be awaited, a worker or inline)."""
    return isinstance(meta, dict) and meta.get("lane") == LANE_CONVERSATION
