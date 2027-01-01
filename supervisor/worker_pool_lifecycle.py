"""Keeping the pool populated: readiness gate, measured births, reaping, respawn.

Each worker records itself at start (``worker_process``) for orphan recovery.
Assignment and free counts need a live current ``worker_ready`` row. Both spawn
paths use ``_verify_worker_sha_after_spawn`` below. ``_births_agree`` compares
births when both sides measured one, else the PID. A replacement closes the
old queue once nothing can route to it.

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
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Tuple
from ouroboros.config import WORKER_READY_CEILING_SEC, WORKER_READY_MAX_ATTEMPTS, WORKER_READY_WINDOW_SEC
from ouroboros.launch_roots import package_git_answer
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


def pool_member_count(pool: Any = None, *, physical_only: bool = False) -> int:
    """Inline turns can own a pool address but end with their thread, so retirement counts only processes."""
    return sum(1 for wid, slot in _table_items(pool)
               if provides_pool(wid) and (not physical_only or is_worker_slot(slot)))


def project_slots(pool: Any = None) -> list:
    return [slot for _, slot in _table_items(pool) if is_project_slot(slot)]


def lane_slots(pool: Any = None) -> list:
    return [slot for _, slot in _table_items(pool) if is_lane_slot(slot)]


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
    carriers = [slot for wid, slot in slots.items() if is_lane_slot(slot) and provides_pool(wid)]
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
    """Whether the project pool's stop fence owns this slot's membership (a lane slot is never fenced by it)."""
    return bool(_pool()._WORKER_POOL_DISABLED_REASON) and is_project_slot(slot)


def _pool():
    """Read the parent's rebindable state and test substitutions at call time (D18/D33)."""
    from supervisor import workers

    return workers


_WORKER_LIFECYCLE_LOCK = threading.RLock()
# Stopped slots whose end no update has proven yet, out of the pool; the held Process keeps a Windows number theirs.
_UNENDED_SLOTS: List[Any] = []
# POSIX, by the worker's number: whom of its tree nobody has seen end since its stop, with the birth last read. Its own
# number there: the process table could not be read (``kill_measured_tree``) or, without a birth, nothing proved the
# worker (``kill_worker_tree``), so others may be missing (``_left_running``).
_LEFT_RUNNING: Dict[int, Dict[int, str]] = {}
_LEFT_SETTLE_SEC = 2.0  # how long an update looks for the end of whom it asked, as ``windows_end_tree`` does


class SpawnDeferred(RuntimeError):
    """The launch door closed before a start was tried. Keep the attempt for reopening."""


class SpawnRefusedInMarkerWindow(SpawnDeferred):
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
    SAME offset (the continuation is exact), every segment that rotated AFTER it is walked in order,
    and only then is the live file appended — so a row that landed in a middle segment is never
    skipped (#6866); a cursor whose file is gone entirely falls back to the newest segment whole.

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
            carried_at = None
            for index, segment in enumerate(segments):
                try:
                    seg_stat = segment.stat()
                except OSError:
                    continue
                if (int(seg_stat.st_dev), int(seg_stat.st_ino)) == (dev, ino):
                    carried_at = index
                    break
            if carried_at is not None:
                # The cursor's file is one segment of a chain that may have rotated more than once
                # since the cursor was taken. Read its tail from the SAME offset (the continuation
                # is exact), then EVERY segment that rotated after it, in log order, then the live
                # file already read above. Joining the carried tail straight to the live file — the
                # old behaviour — skipped the middle segments, so a ``worker_ready`` that landed in
                # one of them was never seen and a ready worker timed out (#6866).
                carried = segments[carried_at]
                with carried.open("rb") as sf:
                    sf.seek(min(offset_bytes, carried.stat().st_size))
                    tail = sf.read().decode("utf-8", errors="replace")
                later: list[str] = []
                for segment in segments[carried_at + 1:]:
                    try:
                        later.append(segment.read_bytes().decode("utf-8", errors="replace"))
                    except OSError:
                        continue
                chunks[0:0] = [tail, *later]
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
                and not slot.reaping and not getattr(slot, "readiness_exhausted", False)
                and slot.proc.is_alive())


def _supervisor_row(row: Dict[str, Any]) -> None:
    append_jsonl(_pool().DRIVE_ROOT / "logs" / "supervisor.jsonl", {"ts": utc_now_iso(), **row})


def _verify_worker_sha_after_spawn(
    slots: Dict[int, Any], events_cursor: Tuple[int, int, int], attempt: int = 1,
    spawned_at: float = 0.0,
) -> None:
    """Hold freshly spawned slots unassignable until each child confirms ready.

    Both spawn paths set ``reaping=True`` until the child's own ``worker_ready`` names its PID.
    Its checkout SHA after initialization is diagnostic only. Equality with ``current_sha``
    proves neither loaded code, authorship nor review. A child silent past ``WORKER_READY_WINDOW_SEC``
    is torn down and replaced; its own ``worker_starting`` row permits one extension to
    ``WORKER_READY_CEILING_SEC`` from birth. Replacement still runs through ``respawn_worker`` — at
    most ``WORKER_READY_MAX_ATTEMPTS`` consecutive times for one slot, then the slot is parked and
    reported. Registration failures and all conversation boot deaths count. Other project boot
    deaths go to the crash detector (``worker_dead_detected``, the one retry). This is a contract
    distinct from process liveness and from the task idle rail: a deadlocked child is alive and
    holds no task. ``spawned_at`` is the instant before ``proc.start()``: the window and the
    reported wait count from the child's birth, not from this thread's start.

    Watcher errors use the same bounded replace/park owner, never an alive-but-unready assignment
    escape. Unknown teardown keeps its charged reservation and its attempt count for the reaper
    (``finish_unready_teardown``).
    """
    pending = dict(slots)
    started = float(spawned_at or 0.0) or time.time()
    # This spawn's own thread measures its children, never the supervisor loop; their slots
    # stay unassignable until this thread opens them.
    _measure_worker_births(slots)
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
                from supervisor.worker_process import WORKER_CUSTODY_FAILED

                code = getattr(slot.proc, "exitcode", None)
                if (code == WORKER_CUSTODY_FAILED or is_lane_slot(slot)) and _booting_slot_current(wid, slot):
                    # A failed carrier (including a probe) cannot restart its series through the crash detector.
                    _supervisor_row({"type": "worker_ready_exit", "reason": "died_during_boot", "worker_id": wid,
                                     "pid": _slot_pid(slot), "attempt": attempt, "exitcode": code,
                                     "waited_sec": round(time.time() - started, 2)})
                    _replace_or_park_unready_slot(wid, slot, owner_chat_id, started, attempt)
                else:
                    _release_booting_slot(wid, slot, started, attempt, "died_during_boot", exitcode=code)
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
    agreeing = [row for row in rows if row.get("worker_id", slot.wid) == slot.wid and _births_agree(slot, row)]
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
    if said := package_git_answer(("git",), _pool().REPO_DIR):  # a package upgraded under its running server
        return {"relation": "unavailable", "relation_error": said.strip()}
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


def _accept_ready(wid: int, slot: Any, row: dict) -> bool:
    with _queue_lock:
        pid = _slot_pid(slot)
        owned = (_pool().WORKERS.get(wid) is slot
                 and slot.booting and not slot.retiring
                 and not getattr(slot, "readiness_exhausted", False)
                 and pid > 0 and row.get("pid") == pid and row.get("worker_id", wid) == wid
                 and _births_agree(slot, row)
                 and slot.proc.is_alive())
        if owned:
            # A birth the parent has no proof of is adopted from the child, which measured its own.
            slot.process_birth = str(slot.process_birth or row.get("process_birth") or "")
            slot.kernel_birth = str(getattr(slot, "kernel_birth", "") or row.get("kernel_birth") or "")
            slot.ready_identity = (pid, slot.process_birth)
            slot.booting = False
            slot.reaping = False
            pool_admission.note_ready(row)  # growth after a readiness park resumes; this generation's fresh size
        return owned


def _open_ready_slot(
    wid: int, slot: Any, row: Dict[str, Any], expected_sha: str, owner_chat_id: int,
    started: float, attempt: int, *, expected_branch: str = "",
) -> bool:
    """Open the ready slot before the diagnostic checkout comparison.

    Only a successful probe retires the other dead conversation slots. Serialize
    membership across that opening and cleanup, without holding Q across IPC cleanup.
    """
    probe = getattr(slot, "readiness_probe", False)
    with _WORKER_LIFECYCLE_LOCK if probe else nullcontext():
        if not _accept_ready(wid, slot, row):
            return False
        if probe:
            from supervisor.conversation_lane import lane_carriers

            for old in lane_carriers():
                if old.readiness_exhausted and old.busy_task_id is None:
                    retire_worker(old.wid, old)
            slot.readiness_probe = False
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
        "slot_opened": True,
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
        from ouroboros.host_notice import fixed_source

        phrase = fixed_source("worker_checkout_drift", 2 * (rel_kind == "unavailable") + matches_server)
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


def kill_worker_tree(pid: int, *, proc: Any = None, keep_services: bool = False, kept: Any = None,
                     force: Optional[bool] = None) -> Optional[bool]:
    """The ONE worker process-tree kill, for every teardown and backstop but Panic, which asks each child it holds.

    A worker's tree is not the worker's property: the installation's daemon roots (``daemon``-scope
    custody rows — the shared Claudexor daemon when a task worker was the first to need it) outlive
    every worker and server generation, so they and their descendants are spared. ``keep_services``
    additionally spares the deliberately kept session services a verifier still needs when ONE task
    is cancelled or timed out, or an idle worker retires (``kept``: the leaders its caller already
    read); a generation change ends those services with the generation, so the pool paths leave it
    off. The platform helper applies the same retained-subtree contract on every OS.

    False: something of the tree is not seen to end; it stays on record here for the next update. On POSIX it may only
    need a moment: nobody but an update waits. ``force`` ends the worker whatever is in doubt; without it, a managed
    update's default, a worker with anything in doubt keeps running and is named a survivor, since unseen children would
    run beside the new files.

    Windows ends each process there through the handle that proved it (``windows_end_tree``), the worker through its
    ``proc``'s own: a number alone ends nobody. True: the tree ended whole.

    POSIX signals only while the worker itself runs (``child_runs``; a forkserver tells ``is_alive`` of an end late),
    and each process of its tree by that process's own birth (``kill_measured_tree``): a child can exit and its number
    pass on while the tree is being asked. Where the worker's birth cannot be read, or its signal was refused, its
    ``proc`` alone is ended. On Linux the worker is held since its launch (``held_child``) and its tree is asked through
    descriptors alone: where the system gives none, its ``proc`` alone is ended too. A worker that its launch could not
    prove gets no signal, only the word over its channel to end itself; its tree was never seen, so it stays on record
    for as long as this server runs, whoever has that number later. An ended worker's number may be a stranger's by now:
    nobody is asked, and whom an earlier stop left is looked at again. An ``is_alive`` that raises goes to the caller
    with nobody signalled. None: nobody is known to be left, and the caller reads the exit.
    """
    from ouroboros import platform_layer
    from supervisor import queue as _q

    spared = _q._retained_daemon_pids()
    if keep_services:
        spared |= _q._kept_service_pids() if kept is None else set(kept)
    if force is None:
        force = _pool()._WORKER_POOL_DISABLED_REASON != "managed_update"
    if not platform_layer.IS_WINDOWS:
        if (child := platform_layer.held_child(proc)) is not None:
            birth = platform_layer.child_births(proc)[0]  # its launch's; nobody looks at its number for that
        else:  # read first: alive after it, it is its own
            birth = "" if proc is None else platform_layer.process_start_time(pid)
        runs, sent = proc is not None and platform_layer.child_runs(proc), None
        if runs is None:
            _LEFT_RUNNING.setdefault(pid, {})[pid] = ""  # an empty birth is nobody's: no later look clears it
            if not force:
                log.warning("Nothing proves that process %s is the worker launched under it: it is not asked", pid)
                return False
        if runs and pid not in spared:
            left = _LEFT_RUNNING.get(pid, {})
            try:
                sent = platform_layer.kill_pid_tree(pid, exclude_pids=spared, birth=birth, left=left, force=force,
                                                    child=child)
            finally:
                if left:
                    _LEFT_RUNNING.setdefault(pid, left).update(left)
            if sent is False and not force and _left_running(pid, spared):
                log.warning("Worker process %s runs on, the last proof of what it started: %s", pid, sorted(left))
                return False
        if runs is None or sent is False:
            try:
                proc.kill()
            except OSError:
                log.warning("Worker process %s took no signal", pid, exc_info=True)
        return False if _left_running(pid, spared) else None
    return platform_layer.windows_end_tree(pid, "", spared, force=force, own=proc)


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
            kill_worker_tree(pid, proc=slot.proc)
        slot.proc.join(timeout=2)
    except Exception:
        log.warning("Teardown of unready worker %d is unconfirmed", wid, exc_info=True)
    if slot.proc.is_alive():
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
    """The reaper's unready slot is still this pool's own, charged and neither booting nor parked."""
    with _queue_lock:
        return (str(_pool().DRIVE_ROOT) == job["drive_root"] and _pool().WORKERS.get(job["worker_id"]) is slot
                and not slot.booting and not slot.retiring and not getattr(slot, "readiness_exhausted", False))


def finish_unready_teardown(job: dict) -> None:
    """The reaper's half: confirmed death continues the SAME bounded replace/park step.

    Unconfirmed death raises ``TerminalFileRecoveryPending``; the reaper retains the job for the
    next health tick, whose re-drive repeats one bounded tree kill and then joins without waiting.
    It is never a crash, and the count never resets. The kill and join hold no lifecycle
    serializer (the slot stays reserved under Q); the replace/park step takes it and re-validates.
    """
    from supervisor.task_reaper import TerminalFileRecoveryPending

    slot, wid = job["worker"], job["worker_id"]
    if not _unready_teardown_current(job, slot):
        return
    if slot.proc.is_alive() and _slot_pid(slot):
        kill_worker_tree(_slot_pid(slot), proc=slot.proc)
        slot.proc.join(timeout=2 if job.pop("first_stop", False) else 0)  # the first stop sees an ordinary exit now
    if slot.proc.is_alive():
        raise TerminalFileRecoveryPending("unready worker stop is not yet confirmed")
    if _unready_teardown_current(job, slot):
        _replace_or_park_unready_slot(wid, slot, job["owner_chat_id"], job["started"], job["attempt"])


def _replace_or_park_unready_slot(wid: int, slot: Any, owner_chat_id: int, started: float, attempt: int) -> None:
    """After a confirmed stop: retry or park. Each lane reports its own first park."""
    while attempt < WORKER_READY_MAX_ATTEMPTS:
        try:
            respawn_worker(wid, ready_attempt=attempt + 1, expected_worker=slot)
            return
        except Exception as exc:
            if not isinstance(exc, SpawnDeferred):
                log.warning("Respawn of unready worker %d failed", wid, exc_info=True)
                if is_lane_slot(slot):
                    attempt += 1  # a physical refusal spends just this start
                    continue
            with _queue_lock:
                if _pool().WORKERS.get(wid) is slot:
                    slot.replacement_ready_attempt = attempt + 1
                    slot.booting = slot.reaping = False  # retry the same replacement after reopening
            return
    with _WORKER_LIFECYCLE_LOCK, _queue_lock:
        if (_pool().WORKERS.get(wid) is not slot or project_fenced(slot)
                or slot.readiness_exhausted or slot.proc.is_alive()):
            return
        slot.readiness_exhausted = slot.reaping = True
        slot.booting = False
        if is_lane_slot(slot):
            from supervisor.conversation_lane import park_carrier

            first_park = park_carrier(slot)
        else:
            pool_admission.note_park(slot)
            first_park = pool_admission.parked(project_slots()) == 1
    log.error("Worker %d never confirmed ready in %d attempts; slot parked", wid, attempt)
    if first_park and not owner_chat_id:  # the watcher may have failed before it could read the owner
        try:
            owner_chat_id = int(_pool().load_state().get("owner_chat_id") or 0)
        except Exception:
            log.warning("Could not address the worker readiness notice", exc_info=True)
    if owner_chat_id and first_park:
        from ouroboros.host_notice import fields, fixed_source

        _pool().send_with_budget(  # the slot, its attempts and its wait are the notice's details
            owner_chat_id, fixed_source("worker_slot_parked"),
            progress_meta=fields("worker_slot_parked", step="retry_self" if is_lane_slot(slot) else "restart", details=(
                f"worker slot {wid}: {attempt} attempts, {time.time() - started:.0f} s on the last one")),
            role="system", system_type="worker_readiness_notice")
    if is_project_slot(slot):
        _pool().disable_exhausted_worker_pool()


def _measure_worker_births(slots: Dict[int, Any]) -> None:
    """Give each fresh slot the births that are surely its child's (``child_births``), for ``_births_agree`` and the
    exit door (``worker_health``). They admit or refuse a row and never allow a signal: the ledger row that does is the
    child's own (``worker_process._register_own_process``). Without them the child's ``worker_ready`` row tells them."""
    try:
        from ouroboros.platform_layer import child_births

        for slot in slots.values():
            if _slot_pid(slot) <= 0 or getattr(slot, "process_birth", ""):
                continue
            birth, kernel = child_births(slot.proc)
            with _queue_lock:
                slot.process_birth = getattr(slot, "process_birth", "") or birth
                slot.kernel_birth = getattr(slot, "kernel_birth", "") or kernel
    except Exception:
        log.warning("Failed to measure worker births; readiness falls back to the child's birth or pid", exc_info=True)


def remember_launch_groups(doomed: Any, *, startup: bool = False) -> str:
    """Before a stop ends DOOMED: what their services started goes into custody (``remember_launch_members``), and
    what could not be named is told while those workers still prove it. Not for the boot's sweep, whose old workers are
    gone, and never once Panic owns the process: it waits for no table. Answers what failed: an ordinary update then
    ends no worker, any other stop goes on."""
    from ouroboros.server_control import panic_termination_requested

    if startup or not doomed or panic_termination_requested():
        return ""
    try:
        from ouroboros.held_launches import remember_launch_members

        failed, unproven = remember_launch_members(_pool().DRIVE_ROOT)
    except Exception as exc:
        log.warning("The processes of the workers' services could not be named before their end", exc_info=True)
        failed, unproven = type(exc).__name__, ""
    if unnamed := "; ".join(filter(None, [failed, unproven and f"nothing proves the group of {unproven}"])):
        log.warning("Before %d worker(s) end, their services' processes stay unproven: %s", len(doomed), unnamed)
        try:
            _supervisor_row({"type": "service_groups_unnamed", "reason": unnamed})
        except Exception:
            log.debug("That fact could not be written", exc_info=True)  # the stop goes on
    return failed


@_serialized_worker_lifecycle
def kill_workers_for_update(
    *, result_reason: str, terminal_status: str = "interrupted",
    preserve_running_task_ids: Optional[set[str]] = None, goes_on: bool = False, update_return_id: str = "",
) -> Optional[List[str]]:
    """Stop the current pool and return anything whose death could not be proven.

    The stopped pool forgets its slots, so what an earlier call named is held here, tried and named again by each
    next one until it ends, and so is what an ordinary stop of a worker left owed. Nobody who runs is asked to
    end while what the services started cannot be named (one table read, the last step before the first signal): the
    workers are its last proof. A first line ``services: …`` then says no work was touched; what an earlier stop left is
    named after it. ``goes_on``: this door only discloses the names and returns the files beside them, so what doubt spared
    above is ended by force first."""
    from supervisor.worker_health import retire_confirmed_worker_consumers

    with _queue_lock:
        fenced = list(_pool().WORKERS.values())
        for worker in fenced:  # the stop below forgets its row, and an end seen later is owed to that task's store too
            worker.last_row = _pool().RUNNING.get(getattr(worker, "busy_task_id", None))
    left = [slot for slot in _UNENDED_SLOTS if all(slot is not pooled for pooled in fenced)]
    unnamed = remember_launch_groups([*fenced, *left])
    refused = bool(unnamed) and not goes_on
    fenced = left if refused else [*fenced, *left]
    teardown: List[str] = []
    try:
        kill_ok = refused or _pool().kill_workers(
            result_reason=result_reason,
            terminal_status=terminal_status,
            disable_reason="managed_update",
            preserve_pending=True,
            preserve_running_task_ids=set(preserve_running_task_ids or ()),
            retain_saved_work=True,  # the update's restart returns what was saved (#1563)
            reconcile_review_custody=False,  # Final death proof below owns this batch.
            launches_named=True, update_return_id=update_return_id,
        )
        if kill_ok is None:  # a helper's wait is being saved: nobody was asked to end (``after_park_writes``)
            return None
        if kill_ok is False:
            teardown = ["teardown:queue_snapshot_persist_failed"]
    except Exception as exc:
        teardown = [f"teardown:{type(exc).__name__}: {exc}"]
    survivors: List[str] = [f"services: {unnamed}"] if refused else []
    unended: List[Any] = []
    dead_review_pids: set[int] = set()
    for worker in fenced:
        named = ""
        try:
            if refused and worker.proc.is_alive():
                pass  # it too may be the last proof: only named
            elif worker.proc.pid and (worker.proc.is_alive() or getattr(worker, "tree_unproven", False)):
                whole = kill_worker_tree(worker.proc.pid, proc=worker.proc)
                if whole is False and goes_on:
                    whole = kill_worker_tree(worker.proc.pid, proc=worker.proc, force=True)
                worker.tree_unproven = whole is False
                worker.proc.join(timeout=3)
                if whole is False and worker.proc.pid in _LEFT_RUNNING and not worker.proc.is_alive():
                    worker.tree_unproven = _left_running(worker.proc.pid, until=time.monotonic() + _LEFT_SETTLE_SEC)
            elif worker.proc.is_alive():  # an inline executor's thread: cooperative, at its next control boundary
                worker.proc.terminate()
                worker.proc.join(timeout=3)
            if worker.proc.is_alive():
                named = f"worker:{worker.proc.pid or worker.wid}"
            else:
                dead_review_pids.add(int(getattr(worker.proc, "pid", 0) or 0))
                # it may have outlived the stop above, which settled only whom it saw dead
                retire_confirmed_worker_consumers(worker, getattr(worker, "last_row", None))
                if getattr(worker, "tree_unproven", False):
                    named = f"worker:{worker.proc.pid}: ended, but what it started is not proven ended"
        except Exception as exc:
            named = f"worker:{worker.wid}:{type(exc).__name__}"
        if named:
            survivors.append(named)
            unended.append(worker)
    _UNENDED_SLOTS[:] = unended
    survivors += _owed_trees({worker.proc.pid for worker in unended}, force=goes_on)
    reconcile_confirmed_dead_review_owners(_pool().DRIVE_ROOT, dead_review_pids)
    if goes_on:
        from supervisor.worker_process import close_worker_stop_channel

        for worker in unended:
            close_worker_stop_channel(worker.proc)
    return survivors + teardown


def _owed_trees(named: set, *, force: bool) -> List[str]:
    """What earlier stops (a cancel, a timeout, an idle retirement) could not prove ended: tried once more on Windows,
    whose handles still prove it, looked at again on POSIX."""
    from ouroboros import platform_layer
    from supervisor import queue as _q

    if platform_layer.IS_WINDOWS:
        owed = platform_layer.windows_end_owed(_q._retained_daemon_pids(), force=force)
    else:
        until = time.monotonic() + _LEFT_SETTLE_SEC
        owed = [pid for pid in list(_LEFT_RUNNING) if pid not in named and _left_running(pid, until=until)]
    return [f"process:{pid}: what it started is not proven ended" for pid in owed if pid not in named]


def _left_running(root: int, spared: Any = None, *, until: float = 0.0) -> bool:
    """Whether somebody whom the stops of this POSIX worker left may still run, outside the branches of the ``spared``
    roots (by default the daemons'); ``until`` then it looks again. Once the worker is gone nothing proves them its own,
    so nobody is asked: each is forgotten when seen to end, and so is a worker of any earlier stop with nobody left. Its
    own number there is no process to wait for, whoever has it now: its tree was not seen whole, and only a whole look at
    that very worker clears it (``kill_measured_tree``)."""
    from ouroboros import platform_layer
    from supervisor import queue as _q

    if spared is None:
        spared = _q._retained_daemon_pids()
    while True:
        for owner, people in list(_LEFT_RUNNING.items()):
            for pid, birth in list(people.items()):
                if pid != owner and platform_layer.seen_ended(pid, birth):
                    people.pop(pid, None)
            if not people:
                _LEFT_RUNNING.pop(owner, None)
        left = set(_LEFT_RUNNING.get(root, ()))
        if root in left:
            return True
        if left:
            left -= {*spared, *(pid for kept in spared for pid in platform_layer.collect_descendant_pids(kept))}
        if not left or time.monotonic() >= until:
            return bool(left)
        time.sleep(0.05)


def _kill_survivors(slots: Any = None) -> None:
    """Force-kill the given workers (default: every slot) and their descendant trees (daemon roots spared)."""
    for w in list(_pool().WORKERS.values() if slots is None else slots):  # read outside the queue lock while a dead slot may retire
        pid = w.proc.pid
        if pid is None:
            continue
        if w.proc.is_alive():
            kill_worker_tree(pid, proc=w.proc)
            w.proc.join(timeout=2)


def respawn_worker(wid: int, *, ready_attempt: int = 1, expected_worker: Any = None) -> bool:
    """Read admission off both locks, then replace only the captured dead slot.

    A slow native probe must not hold Stop, conversation dispatch or a warm return.
    Membership, liveness and the generation's fence are rechecked after it returns.
    """
    with _queue_lock:
        old = _pool().WORKERS.get(wid)
        if (old is None or project_fenced(old) or old.proc.is_alive()
                or (expected_worker is not None and old is not expected_worker)):
            return False
    reading = pool_admission.read() if is_project_slot(old) and is_worker_slot(old) else None
    with _WORKER_LIFECYCLE_LOCK:
        with _queue_lock:
            if _pool().WORKERS.get(wid) is not old or project_fenced(old) or old.proc.is_alive():
                return False
        if not is_worker_slot(old):
            return retire_worker(wid, old)
        if is_lane_slot(old):
            from supervisor.conversation_lane import carrier_start

            with _queue_lock:
                refusal, probe = carrier_start()
            if getattr(old, "readiness_probe", False):
                return False  # its readiness owner must confirm exit and park it first
            if getattr(old, "readiness_exhausted", False):
                if probe is not old or ready_attempt != WORKER_READY_MAX_ATTEMPTS:
                    return False
            elif probe is not None or refusal == "carrier_readiness_exhausted":
                # Another dead slot already owns recovery. Do not start a second series beside it.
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
        if _pool().WORKERS.get(wid) is not slot or project_fenced(slot) or slot.proc.is_alive():
            return True
        last = provides_pool(wid) and pool_member_count(physical_only=True) == 1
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

    A fenced pool forgets nothing: its stop owns the captured membership.
    """
    with _queue_lock:
        if project_fenced(slot) or _pool().WORKERS.get(wid) is not slot or slot.proc.is_alive():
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
    """Keep a last physical address for dispatch. Caller holds the lifecycle serializer, outside Q.
    An armed lane needs its own address because a project stop can remove every project worker."""
    from supervisor.conversation_lane import armed, lane_carriers

    with _queue_lock:
        count = len(lane_carriers()) if is_lane_slot(slot) and armed() else pool_member_count(physical_only=True)
        last = (provides_pool(wid) and is_worker_slot(slot) and count == 1
                and _pool().WORKERS.get(wid) is slot and not slot.proc.is_alive())
        fenced = project_fenced(slot)
    if not last:
        return "retired" if retire_worker(wid, slot) else ""
    if fenced or _replacement_waits(wid, slot, reading):
        return ""  # a critical verdict holds the start; the dead last member stays for the tick after it
    try:
        replaced = _spawn_worker_slot(wid, slot, lane=getattr(slot, "lane", LANE_PROJECT),
                                      ready_attempt=getattr(slot, "replacement_ready_attempt", 1))
        return "replaced" if replaced else ""
    except SpawnDeferred:
        with _queue_lock:
            if _pool().WORKERS.get(wid) is slot and not slot.readiness_exhausted:
                slot.retiring = slot.reaping = False  # the health tick must be able to take it back
        return ""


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
    membership step takes it after re-validating the identity.
    """
    from supervisor.task_reaper import TerminalFileRecoveryPending

    slot = job["worker"]
    if not _idle_retirement_current(job, slot):
        return
    if slot.proc.is_alive():
        if "kept" not in job:  # decided once, before the first signal; a cancel/timeout kill never waits on it
            from ouroboros.launch_custody import kept_service_spare

            kept = kept_service_spare(job["drive_root"])
            if kept.blind:
                _return_idle_worker(job, slot, kept.blind)
                return
            job["kept"] = kept.pids
            remember_launch_groups([slot])  # a kept service whose leader has exited: this worker is its last witness
        kill_worker_tree(_slot_pid(slot), proc=slot.proc, keep_services=True, kept=job["kept"])
        # Each health-tick re-drive repeats one bounded tree kill, then joins without waiting.
        slot.proc.join(timeout=2 if job.pop("first_stop", False) else 0)
    if slot.proc.is_alive():
        raise TerminalFileRecoveryPending("idle worker stop is not yet confirmed")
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
        if _pool()._WORKER_POOL_DISABLED_REASON or not pool_member_count():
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
        keep = wanted
        if not wanted and idle and pool_member_count(physical_only=True) == len(idle):
            keep = 1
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

        with _queue_lock:
            if (_pool()._WORKER_POOL_DISABLED_REASON or marker_window_closed()
                    or (_pool().repo_writer_admission_closed() and not residual_demand())):
                break
        try:
            _spawn_worker_slot(wid)
        except Exception:
            log.warning("Failed to create demanded worker", exc_info=True)
            break


def _completed_boot_rollback(reason: str) -> bool:
    """Only restart custody remains. A spare can be replaced, but the writer gate stays closed."""
    from supervisor.update_merge import MARKER_CLEANUP_RETRY_PHASE, read_update_tx_strict

    if reason not in ("managed_update:rollback", f"managed_update_tx:{MARKER_CLEANUP_RETRY_PHASE}"):
        return False
    status, tx = read_update_tx_strict()
    return (status == "valid" and tx.get("phase") == MARKER_CLEANUP_RETRY_PHASE
            and tx.get("gate_blocked_reason") == "rollback_restart_pending")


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
    if lane == LANE_CONVERSATION:
        from supervisor.conversation_lane import stopping

        # Only the assisted start's own replacement may boot on its attested clean base before staging.
        closed = _pool().repo_writer_admission_closed()
        allowed = (not closed or (told and closed.startswith("managed_update:assisted:"))
                   or (old is not None and _completed_boot_rollback(closed)))
        if not allowed or stopping():
            raise SpawnDeferred("Conversation worker start deferred during update or shutdown")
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
            if lane == LANE_CONVERSATION and getattr(old, "readiness_exhausted", False):
                fresh.readiness_probe = True
            _pool().WORKERS[wid] = fresh
            installed = True
    if not installed:
        try:
            if proc.pid:
                kill_worker_tree(proc.pid, proc=proc)
            elif proc.is_alive():
                proc.terminate()
            proc.join(timeout=2)
        finally:
            close_worker_stop_channel(proc)
            try:
                in_q.close()
                in_q.cancel_join_thread()
            except Exception:
                pass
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
    # The readiness thread measures the child first (``_verify_worker_sha_after_spawn``).
    try:
        threading.Thread(
            target=_pool()._verify_worker_sha_after_spawn,
            args=({wid: fresh}, events_cursor, int(ready_attempt), spawned_at), daemon=True,
        ).start()
    except Exception:
        _defer_unready_teardown(wid, fresh, 0, spawned_at, ready_attempt)
        raise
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
    with _queue_lock:
        table = _pool().WORKERS if pool is None else pool
        projects = project_slots(table)
        has_pool = pool_member_count(table) > 0  # a lone Host thread surviving a failed spawn is no pool (#3149)
        disabled_reason = str(_pool()._WORKER_POOL_DISABLED_REASON or "")
        healthy = any(not getattr(w, "readiness_exhausted", False) for w in projects)
        if not disabled_reason and not healthy and pool_admission.parked(projects):
            disabled_reason = "worker_readiness_exhausted"
    available = has_pool and not disabled_reason
    return {
        "available": available,
        "reason_code": "" if available else "worker_pool_unavailable",
        "disabled_reason": disabled_reason or ("no_workers" if not has_pool else ""),
        "worker_count": len(projects),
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
            if (not project_slots() or project_running or _pool()._worker_pool_execution_state()["disabled_reason"]
                    != "worker_readiness_exhausted"):
                return False
        return _pool().kill_workers(
            disable_reason="worker_readiness_exhausted", terminal_status="failed",
            result_reason=("Worker startup attempts were exhausted before this task could run. "
                           "Use /restart to restore the worker pool, then submit the task again."),
            lanes=frozenset({LANE_PROJECT}),
        )
    finally:
        _WORKER_LIFECYCLE_LOCK.release()


def conversation_row(meta: Any) -> bool:
    """A RUNNING row the conversation lane admitted (its carrier may be awaited, a worker or inline)."""
    return isinstance(meta, dict) and meta.get("lane") == LANE_CONVERSATION
