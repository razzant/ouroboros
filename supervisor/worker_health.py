"""Crash detection and the terminal a host-side teardown publishes.

Distinguishes a worker that died from one that is merely slow, respects the spawn
grace window so a booting pool is not read as dead, and publishes the task_done
the dying task can no longer publish for itself. Only a recorded stop terminalizes
a task; any unrecorded death, a signal's included, takes the one bounded retry from
saved state (``QUEUE_MAX_RETRIES``), then ``worker_crash_retry_exhausted``. There is
no crash-storm fence: a pool dying repeatedly costs each task its retry and nothing
else, readiness exhaustion bounds only live-but-unready replacements, and a lost event
bus ends the generation (``workers.EventBusLost``). Direct chat keeps its own lane.
"""

from __future__ import annotations

import functools
import logging
import pathlib
import time
import uuid
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ouroboros.host_notice import notice
from ouroboros.model_wait import execution_close
from ouroboros.outcomes import (
    EXECUTION_FAILED,
    EXECUTION_INFRA_FAILED,
    terminal_outcome_axes,
)
from supervisor.log_addressing import resolve_project_chat
from supervisor.queue import _queue_lock
from supervisor.state import control_is


def _pool():
    """The parent module, read at call time.

    The pool owns the repo/drive roots, its size, the worker table and the shared
    PENDING/RUNNING refs, and ``init`` REBINDS them.
    Reading them through the module is what keeps one binding: a from-import
    here would freeze the value this module saw at import time (the
    owner-approved D18/D33 mechanical exception).
    """
    from supervisor import workers

    return workers


log = logging.getLogger(__name__)


def terminal_task_metadata(task_metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Project ONLY lifecycle-relevant metadata onto a terminal task_done event.

    Terminal events reach chat logs and the UI, so arbitrary task metadata
    (workspace paths, secret-bearing fields) must not ride along. Exactly two
    consumers need fields here: the evolution campaign tally reads
    ``evolution_transaction``, and the assisted-merge watchdog / writer-gate
    release in events._handle_task_done reads ``managed_update`` (its
    authority_fingerprint) — a reaped resolver task would otherwise leave the
    update tx orphaned and the writer gate latched until restart."""
    meta = task_metadata if isinstance(task_metadata, dict) else {}
    out: Dict[str, Any] = {}
    for key in ("evolution_transaction", "managed_update"):
        value = meta.get(key)
        if isinstance(value, dict):
            out[key] = dict(value)
    return out


def _emit_task_done_terminal(
    task: Optional[Dict[str, Any]],
    task_id: str,
    status: str = "failed",
    *,
    reason_code: str = "",
    cost_fields: Optional[Dict[str, Any]] = None,
) -> bool:
    """Emit a task_done event so the UI resolves the live card when a task is
    torn down outside the normal completion path (an exhausted crash retry, a
    kill, a hard timeout). Without this the spinner spins forever on these paths.

    ``cost_fields`` is one whole ``reconstruct_task_cost(fields=True)`` projection,
    taken opaquely (as ``queue._emit_cancel_task_done`` already takes it) rather
    than re-declared field by field. Three times a key was added to that
    projection and a hand-maintained mirror here was missed; a signature that
    names no cost field cannot be missed again. Callers with no reconstructed
    cost pass nothing and the event says so instead of reporting zeros as fact."""
    if not task_id:
        return False
    try:
        chat_id = int((task or {}).get("chat_id") or 0)
    except (TypeError, ValueError):
        chat_id = 0
    status = status or "failed"
    # Caller reason_code wins; budget_exhausted -> EXECUTION_FAILED below, not infra-failure.
    reason_code = reason_code or ("worker_terminal_failure" if status == "failed" else status)
    task_metadata = (task or {}).get("metadata")
    task_metadata = task_metadata if isinstance(task_metadata, dict) else {}
    terminal_metadata = _pool().terminal_task_metadata(task_metadata)
    try:
        # Only the four keys whose EMISSION RULE differs are read by name: the
        # accounting verdict always rides, the two disclosure flags ride only
        # when they have something to disclose, and everything else rides only
        # when the accounting is available -- so an unavailable projection never
        # publishes its `None` placeholders as if they were measurements.
        projection: Dict[str, Any] = dict(cost_fields or {})
        emitted: Dict[str, Any] = {
            "cost_accounting_status": str(projection.pop("cost_accounting_status", "") or "unavailable"),
            "cost_final": bool(projection.pop("cost_final", False)),
        }
        accounting_error = projection.pop("cost_accounting_error", "")
        if accounting_error:
            emitted["cost_accounting_error"] = accounting_error
        if projection.pop("ledger_integrity_degraded", False):
            emitted["ledger_integrity_degraded"] = True
        if emitted["cost_accounting_status"] == "available":
            # Verbatim, unenumerated: cost_final's disclosed cause (non_final_rows)
            # rides here today for free, and so will the next field added upstream.
            emitted.update(projection)
        _pool().get_event_q().put({
            "type": "task_done",
            "task_id": str(task_id),
            "task_type": str((task or {}).get("type") or ""),
            "chat_id": chat_id,
            "status": status,
            "outcome_axes": terminal_outcome_axes(
                lifecycle=status,
                execution=(EXECUTION_FAILED if reason_code == "budget_exhausted" else EXECUTION_INFRA_FAILED) if status == "failed" else status,
                reason_code=reason_code,
                review_trigger="worker_terminal",
            ),
            "reason_code": reason_code,
            **({"metadata": terminal_metadata} if terminal_metadata else {}),
            **emitted,
        })
        return True
    except Exception:
        log.warning("Failed to emit terminal task_done for %s", task_id, exc_info=True)
        return False


HELD_WORDS = "_held_words"  # process-local custody on the exact RUNNING row
HELD_WORD_TICKET = "_held_worker_word"  # transport hint, not a second copy of the word
RELEASE_OWED = "_release_owed"  # a terminal's side effects already ran; only row release remains


@dataclass
class _HeldWords:
    carrier: Any
    attempt: int
    words: deque = field(default_factory=deque)
    ticket: str = ""
    receiving: dict | None = None
    inline_presence: bool = False


class _ReceivedWord(dict):
    """Process-local delivery: losing the owning row must not turn it into a fresh worker event."""


class WordUnread(RuntimeError):
    """A word's receiver could not read what it acts on and took no effect: a held word waits for its next ticket."""

    def __init__(self, message: str, *, running: dict | None = None):
        super().__init__(message)
        self.running = running  # process-local identity, never part of the event or log


@contextmanager
def pause_word_read(message: str, *, running: dict | None = None):
    """An unavailable read before a Pause word takes effect leaves that exact word owed."""
    import sqlite3

    from ouroboros.store import StoreBusy, StoreError, StoreOpenUnavailable

    try:
        yield
    except (OSError, StoreError) as exc:
        if not isinstance(exc, (OSError, StoreBusy)):
            cause = exc.__cause__
            if (type(exc) is not StoreError
                    or type(cause) not in (sqlite3.OperationalError, StoreOpenUnavailable)):
                raise
            if type(cause) is sqlite3.OperationalError:
                code = getattr(cause, "sqlite_errorcode", None)
                if code is None:  # Python 3.10 has only the primary SQLite message.
                    unread = str(cause) in ("disk I/O error", "unable to open database file")
                else:
                    # A VFS failure, including Windows recovery's TRUNCATE, not DATA or CORRUPTFS.
                    unread = (code == sqlite3.SQLITE_CANTOPEN or
                              (code & 0xff) == sqlite3.SQLITE_IOERR and code >> 8 not in (32, 33))
                if not unread:
                    raise
        raise WordUnread(message, running=running) from exc


class WordStopped(RuntimeError):
    """Stop or a terminal arrived during park preparation, before park effects."""


def _row_attempt(meta: dict) -> int:
    return int(meta.get("attempt") or (meta.get("task") or {}).get("_attempt") or 1)


def held_word_carrier(meta: Any, evt: dict) -> Any:
    """Under Q: the issuing carrier of the frame now being handled, even after slot reuse."""
    held = meta.get(HELD_WORDS) if isinstance(meta, dict) else None
    if not held or held.attempt != _row_attempt(meta) or held.receiving is not evt:
        return None
    if held.inline_presence and (evt.get("phase_generation") != meta.get("phase_generation")
            or evt.get("type") == "budget_pause"
            and _pool().WORKERS.get(meta.get("worker_id"), held.carrier) is not held.carrier):
        return None
    return held.carrier


def retain_unread_inline_pause(ctx: Any, evt: dict, running: dict | None) -> bool:
    """Keep an effect-free read failure on its queued inline Presence handoff, not at the front of the bus.

    The read ran outside Q: the body either still holds its slot or already handed its return to the row.
    Neither a missing slot nor the frame alone proves which. A newer handoff takes no word.
    """
    from ouroboros.task_carrier import INLINE_EXECUTORS

    task_id = str(evt.get("task_id") or "")
    phase = evt.get("phase_generation")
    point = (evt.get("resource_limit") or {}).get("checkpoint") or {}
    with _queue_lock:
        meta = ctx.RUNNING.get(task_id)
        if (meta is None or meta is not running or not phase or meta.get("phase_generation") != phase
                or not (meta.get("task") or {}).get("_presence_turn") or meta.get("executor") not in INLINE_EXECUTORS
                or point.get("task_attempt") != _row_attempt(meta) or not point.get("pause_id")):
            return False
        wid = meta.get("worker_id")
        carrier = ctx.WORKERS.get(wid) or meta.get("_returned_inline_presence")
        if (carrier is None or carrier.wid != wid or carrier.busy_task_id != task_id
                or evt.get("worker_id") not in (None, wid)):
            return False
        if HELD_WORDS in meta:
            return True
        meta[HELD_WORDS] = _HeldWords(carrier, _row_attempt(meta), deque([dict(evt)]), inline_presence=True)
    log.warning("Inline Presence Pause of %s could not be read; held for the next ticket", task_id)
    return True


def held_zero_dispatch_pause(meta: Any) -> Optional[dict]:
    """Under Q: a held head's proven zero-dispatch pause. Presence needs its own saved record."""
    from supervisor.park_confirmation import zero_dispatch_evidence

    held = meta.get(HELD_WORDS) if isinstance(meta, dict) else None
    if not held or not held.words or held.attempt != _row_attempt(meta):
        return None
    task, word = meta.get("task") or {}, held.words[0]
    limit = word.get("resource_limit") if word.get("type") == "budget_pause" else None
    if task.get("_presence_turn") or not isinstance(limit, dict):
        return None
    limit = {"task_attempt": held.attempt, **limit}
    return limit if zero_dispatch_evidence(task, limit, held.attempt) else None


def zero_dispatch_ids(running: dict, pending: list) -> set:
    """One Q census: a receiver that just parked the row still excludes it from Restart's own Stop."""
    from supervisor.park_confirmation import zero_dispatch_evidence

    with _queue_lock:
        kept = {task_id for task_id, meta in running.items() if held_zero_dispatch_pause(meta)}
        for task in pending:
            attempt, pause = int(task.get("_attempt") or 1), task.get("_budget_pause")
            if isinstance(pause, dict) and zero_dispatch_evidence(task, {"task_attempt": attempt, **pause}, attempt):
                kept.add(str(task.get("id") or ""))
        return kept


def snapshot_acceptance_owner(fence: dict, running: dict) -> dict:
    """Preserve a held exact park's old owner on the snapshot copy only. Boot still needs the saved pause itself."""
    from supervisor.events_budget import acceptance_park_owner, bind_paused_continuation

    task_id = fence.get("task_id")
    meta = running.get(task_id) or {}
    held = meta.get(HELD_WORDS)
    if not held or held.inline_presence or not held.words or held.attempt != _row_attempt(meta):
        return fence
    limit = held.words[0].get("resource_limit") or {}
    checkpoint = limit.get("checkpoint") or {}
    if (not limit.get("exact_continuation") or limit.get("root_task_id") != fence.get("root_task_id")
            or checkpoint.get("task_attempt") != held.attempt or checkpoint.get("pause_generation") is None
            or not checkpoint.get("pause_id") or not checkpoint.get("source_ref")):
        return fence
    owner = acceptance_park_owner(fence, None, task_id, held.attempt, ended_carrier=held.carrier)
    saved = dict(fence)
    bind_paused_continuation(saved, task_id, owner, checkpoint)
    return saved


def hold_late_words(ctx: Any, evt: dict, *, owed: Optional[dict] = None) -> bool:
    """Under Q: park a settling carrier's word on its own row, or take one no row receives: an earlier physical
    handoff's (``phase_generation``), or one whose row a timeout detached while the slot still ending it carries that
    end. A delivered word has its receiver unless a door ends its carrier again, unproven (``_end_unproven``): before
    any effect it waits for its next ticket (``WordUnread``); at its final release (``owed``) only that release
    waits, owed (``RELEASE_OWED``), right behind it."""
    from supervisor.worker_pool_lifecycle import settling

    task_id = str(evt.get("task_id") or "")
    meta = ctx.RUNNING.get(task_id)
    if isinstance(evt, _ReceivedWord):
        if held_word_carrier(meta, evt) is None:
            return True  # already receiving, or superseded while off Q
        held = meta[HELD_WORDS]
        if not _end_unproven(held, meta, task_id):
            return False
        if owed is None or evt.get(RELEASE_OWED):
            raise WordUnread(f"the carrier of {task_id} is ended again, unproven")
        held.words.insert(1, {**evt, RELEASE_OWED: owed})
        return True
    generation = evt.get("phase_generation")
    if generation and (not isinstance(meta, dict) or generation != meta.get("phase_generation")):
        return True  # a physical word never falls through to a standalone or newer row
    if not isinstance(meta, dict):  # its saved terminal wins once that slot's reaper proves the end
        slot = getattr(ctx, "WORKERS", {}).get(evt.get("worker_id"))
        return bool(task_id) and not evt.get(RELEASE_OWED) and slot is not None \
            and slot.busy_task_id == task_id and settling(slot)
    wid = meta.get("worker_id")
    slot = getattr(ctx, "WORKERS", {}).get(wid)
    held = meta.get(HELD_WORDS)
    if held is None and (slot is None or slot.busy_task_id != task_id or not (
            settling(slot) or generation and slot.reaping and not slot.proc.is_alive())):
        return False
    attempt = _row_attempt(meta)
    stamp = evt.get("task_attempt", evt.get("_files_prepared_attempt"))
    if (evt.get("worker_id") not in (None, wid) or stamp not in (None, attempt)
            or held is not None and held.inline_presence and not generation):
        return True  # the current slot must not take a different attempt's word
    if held is None:
        meta[HELD_WORDS] = held = _HeldWords(slot, attempt)
    if held.attempt == attempt:
        failure = (meta.get("_terminal_file_recovery") or {}).get("failed_held_word")
        if not failure or (failure == "budget_pause" and evt["type"] == "task_done") or evt.get(RELEASE_OWED):
            held.words.append(dict(evt))  # after failure only a still-unhandled end or its owed release may follow
    return True


def returned_inline_slot(meta: dict, task_id: str) -> Any:
    """Under Q: the inline finally gave this exact handoff back, even before its Pause was read."""
    slot = meta.get("_returned_inline_presence")
    if (slot is not None and meta.get("phase_generation") and slot.wid == meta.get("worker_id")
            and slot.busy_task_id == task_id and slot.wid not in _pool().WORKERS):
        return slot
    return None


def detached_held_row(running: dict, task_id: str) -> dict | None:
    """Under Q: the returned row carrying words, or an exact inline return awaiting its first receiver."""
    meta = running.get(task_id)
    if not isinstance(meta, dict):
        return None
    held = meta.get(HELD_WORDS)
    if ((held and held.attempt == _row_attempt(meta) and not _carrier_keeps_word(held, meta, task_id))
            or (held is None and returned_inline_slot(meta, task_id) is not None)):
        return meta
    return None


def retain_committed_inline_stop(meta: dict, task_id: str) -> bool:
    """Under Q after this Stop's write: invalidate the Pause, not the row that owes terminal release."""
    if (slot := returned_inline_slot(meta, task_id)) is None:
        return False
    # Any in-flight or queued Pause ticket loses authority. Stop offers its terminal only after owing delivery.
    meta[HELD_WORDS] = _HeldWords(slot, _row_attempt(meta), inline_presence=True)
    meta.pop("_terminal_file_recovery", None)  # any recovery of the superseded Pause yields to this Stop
    return True


def offer_detached_terminal(running: dict, task_id: str, status: str, *, expected_row: dict, frame=None) -> None:
    """A Stop or skipped park found the actual terminal. Offer only the detached row's owed publication."""
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES

    if status not in _TRULY_TERMINAL_STATUSES:
        return
    with _queue_lock:
        meta = detached_held_row(running, task_id)
        if meta is not expected_row or meta.get("_terminal_file_recovery"):
            return
        if (held := meta.get(HELD_WORDS)) is None:
            meta[HELD_WORDS] = held = _HeldWords(returned_inline_slot(meta, task_id), _row_attempt(meta),
                                                inline_presence=True)
        if not any(word.get("type") == "task_done" for word in held.words):
            held.words.append({**(frame or {}), "type": "task_done", "task_id": task_id, "status": status,
                               "worker_id": meta.get("worker_id"),
                               "phase_generation": meta.get("phase_generation")})


def _carrier_keeps_word(held: _HeldWords, meta: dict, task_id: str) -> bool:
    slot = _pool().WORKERS.get(meta.get("worker_id"))
    return slot is held.carrier and slot.busy_task_id == task_id


def _end_unproven(held: _HeldWords, meta: dict, task_id: str) -> bool:
    """Under Q: a ticket proves no end. Retrying an inline Pause can use the live park seam: the carrier may
    need that park before it can leave. A terminal still waits for the original inline body to leave."""
    from supervisor.worker_pool_lifecycle import settling

    own_slot = _carrier_keeps_word(held, meta, task_id)
    if held.inline_presence:
        if own_slot and held.words and held.words[0]["type"] == "budget_pause":
            return held.carrier.reaping or settling(held.carrier) or not held.carrier.proc.is_alive()
        return own_slot or held.carrier.proc.is_alive()
    return own_slot and (settling(held.carrier) or not held.carrier.proc.is_alive())


def held_pause_stopped(canonical: pathlib.Path, root: pathlib.Path, task_id: str) -> bool:
    """Boot parks only if a held Pause has neither Stop nor terminal authority above it."""
    stopped, terminal = _held_pause_authority(canonical, root, task_id)
    return stopped or bool(terminal)


def _held_pause_authority(canonical: pathlib.Path, root: pathlib.Path, task_id: str) -> tuple[bool, str]:
    """Strict, read-only authority: an open Stop is not the task's end."""
    from ouroboros.cancel_intents import has_active_intent
    from ouroboros.task_results import STATUS_CANCEL_REQUESTED, _TRULY_TERMINAL_STATUSES, load_task_result

    stopped = has_active_intent(canonical, task_id, strict=True) or (
        root != canonical and has_active_intent(root, task_id, strict=True))
    status = str((load_task_result(canonical, task_id, strict=True) or {}).get("status") or "")
    return stopped or status == STATUS_CANCEL_REQUESTED, status if status in _TRULY_TERMINAL_STATUSES else ""


def check_held_pause(drive_root: Any, task: dict, task_id: str) -> None:
    """Outside Q: the Stop/terminal read can defer a held word only before its first effect."""
    from ouroboros.cancel_intents import CancelIntentProjectionCorrupt
    from ouroboros.store import acquisition_budget

    canonical = pathlib.Path(drive_root)
    root = pathlib.Path(task.get("budget_drive_root") or canonical)
    message = f"held pause authority of {task_id} unread"
    try:
        with pause_word_read(message), acquisition_budget(0):
            stopped, terminal = _held_pause_authority(canonical, root, task_id)
    except CancelIntentProjectionCorrupt as exc:
        raise WordUnread(message) from exc
    if stopped or terminal:
        raise WordStopped(terminal)


def _recover_failed_word(task_id: str, meta: dict, held: _HeldWords, word: dict) -> None:
    """Under Q: keep an explicit end behind a failed Pause, or give recovery the exact row, not the failed word."""
    terminal = word["type"] == "task_done"
    held.words = deque(item for item in held.words if item.get("type") == "task_done"
                       and (not terminal or item.get(RELEASE_OWED)))
    if held.words:
        return
    meta["_terminal_file_recovery"] = {
        "attempt": held.attempt, "task": dict(meta["task"]), "ended_carrier": held.carrier,
        "event": {"type": "task_done", "task_id": task_id, "worker_id": meta.get("worker_id")},
        "in_flight": False, "event_sent": False, "failed_held_word": word["type"],
    }


@contextmanager
def receive_held_word(ctx: Any, event: dict):
    """Resolve a one-use ticket to its current row before any handler effects, retaining the word through the call.
    A word its receiver could not read before any effect (``WordUnread``) waits for the next ticket; a Pause a Stop
    owns is discarded, not its row. Stop's write or the actual terminal retires the detached row."""
    task_id, ticket = str(event.get("task_id") or ""), event[HELD_WORD_TICKET]
    word = None
    with _queue_lock:
        meta = ctx.RUNNING.get(task_id) if task_id else None
        held = meta.get(HELD_WORDS) if isinstance(meta, dict) else None
        if (ticket and held and held.words and held.ticket == ticket and held.receiving is None
                and held.attempt == _row_attempt(meta) and held.words[0].get("type") == event.get("type")):
            if _end_unproven(held, meta, task_id):
                held.ticket = ""  # ended again since its ticket: the word waits for that end's proof
            else:
                held.receiving = word = _ReceivedWord(held.words[0])
    stopped, terminal, unread, failed = False, "", False, False
    try:
        try:
            if word is not None and word["type"] == "budget_pause":
                check_held_pause(ctx.DRIVE_ROOT, meta.get("task") or {}, task_id)
        except WordStopped as exc:
            stopped, terminal = True, str(exc)
        except WordUnread:
            unread = True
        yield None if unread or stopped else word
    except WordStopped as exc:
        stopped, terminal = True, str(exc)
    except WordUnread:  # raised before its receiver's first effect: never a replay after one
        unread = True
    except Exception:
        failed = True
        raise  # dispatch records the handler error; only the ordinary recovery owner may take this row
    finally:
        if word is not None:
            with _queue_lock:
                held.ticket, held.receiving = "", None
                if not unread:
                    held.words.popleft()
                    _release_received_word(ctx, task_id, meta, held, word, stopped, terminal, failed)
        if unread:
            log.debug("Held word of %s unread by its receiver; will observe again", task_id)


def _release_received_word(ctx, task_id, meta, held, word, stopped, terminal, failed):
    if ctx.RUNNING.get(task_id) is not meta or meta.get(HELD_WORDS) is not held:
        return  # the park, Stop or terminal already moved the exact row
    if failed:
        _recover_failed_word(task_id, meta, held, word)
        return
    detached = not _carrier_keeps_word(held, meta, task_id)
    if terminal and detached:
        offer_detached_terminal(ctx.RUNNING, task_id, terminal, expected_row=meta)
    if not held.words:
        recovery = meta.get("_terminal_file_recovery") or {}
        if detached and recovery:
            recovery["ended_carrier"] = held.carrier  # its terminal owner can proceed
        if not (detached and (stopped or recovery.get("failed_held_word"))):
            meta.pop(HELD_WORDS)  # a detached Stop or failed-word recovery still needs its carrier witness


def _resend_settled_words() -> None:
    """Only a head ticket crosses the bounded event bus; the row keeps its evidence until the receiver acts."""
    due = []
    with _queue_lock:
        for task_id, meta in _pool().RUNNING.items():
            held = meta.get(HELD_WORDS) if isinstance(meta, dict) else None
            if not held or not held.words or held.ticket or held.attempt != _row_attempt(meta):
                continue
            if _end_unproven(held, meta, task_id):
                continue  # still ended by a door that has not proven it
            held.ticket = uuid.uuid4().hex
            due.append((held, {"type": held.words[0]["type"], "task_id": task_id, HELD_WORD_TICKET: held.ticket}))
    for held, event in due:
        try:
            _pool().get_event_q().put(event)
        except Exception:
            with _queue_lock:
                if held.ticket == event[HELD_WORD_TICKET] and held.receiving is None:
                    held.ticket = ""  # any copy of this failed put is now stale
            log.warning("A settled worker's held word stays for the next tick", exc_info=True)


def ensure_workers_healthy() -> None:
    """Reserve dead slots; the existing reaper owns file work and recovery."""
    from supervisor import queue
    from supervisor.task_reaper import retry_terminal_file_recoveries

    retry_terminal_file_recoveries()
    _resend_settled_words()
    if _pool().disable_exhausted_worker_pool():
        return
    if (time.time() - _pool()._LAST_SPAWN_TIME) < _pool()._SPAWN_GRACE_SEC:
        return
    queue._ensure_reaper_started()
    # Do not read the membership halfway through a serialized spawn/retire.
    # Health intake retries next tick rather than waiting behind native teardown.
    from supervisor.worker_pool_lifecycle import _WORKER_LIFECYCLE_LOCK
    if not _WORKER_LIFECYCLE_LOCK.acquire(blocking=False):
        return
    try:
        with _queue_lock:
            _pool()._ensure_workers_healthy_locked(queue)
    finally:
        _WORKER_LIFECYCLE_LOCK.release()


# Per slot id: the dead process whose death this process journaled. While its replacement's spawn stays refused the
# reaper hands that slot back to every tick (``reaping`` cleared for recovery): one death is one row, not one a tick.
_DEATHS_RECORDED: Dict[int, Any] = {}


def _ensure_workers_healthy_locked(queue: Any) -> tuple[List[int], bool]:
    """Capture exact task/slot ownership before handing off any dead worker.

    Every slot's death is recovered alike, project and conversation lane (owner
    decision 1A: the lane is outside every project fence). The second value is the
    retired pool-disable verdict, always False: no death fences the pool."""
    from supervisor.worker_pool_lifecycle import is_project_slot

    jobs = []
    for wid, w in list(_pool().WORKERS.items()):
        if getattr(w, "reaping", False) or w.proc.is_alive():
            continue
        # Captured before this tick's drain: a row its own word moves meanwhile (a Pause, a task_done, file
        # recovery) still leaves this dead slot, and its Job, to the death door (``_dead_job_is_current``).
        meta = _pool().RUNNING.get(w.busy_task_id) if w.busy_task_id else None
        finished = isinstance(meta, dict) and isinstance(meta.get("_terminal_file_recovery"), dict)
        w.reaping = True
        task = dict(meta.get("task") or {}) if isinstance(meta, dict) else {}
        attempt = int((meta or {}).get("attempt") or task.get("_attempt") or 1)
        exitcode = w.proc.exitcode
        project = is_project_slot(w)
        recorded, _DEATHS_RECORDED[wid] = _DEATHS_RECORDED.get(wid) is w.proc, w.proc
        if not recorded:
            _pool().append_jsonl(_pool().DRIVE_ROOT / "logs" / "supervisor.jsonl", {
                "ts": _pool().utc_now_iso(), "type": "worker_dead_detected", "worker_id": wid,
                "exitcode": exitcode, "busy_task_id": w.busy_task_id,
                "task_type": task.get("type"), "task_description": str(task.get("description") or "")[:200],
                "uptime_sec": round(time.time() - meta["started_at"]) if meta and meta.get("started_at") else None,
                "attempt": (meta or {}).get("attempt"),
                "signal": -exitcode if isinstance(exitcode, int) and exitcode < 0 else None,
            })
        if task and project and not recorded and not finished:
            _pool().append_jsonl(_pool().DRIVE_ROOT / "logs" / "supervisor.jsonl", {
                "ts": _pool().utc_now_iso(), "type": "worker_crash_task_dump", "worker_id": wid,
                "task": task, "started_at": meta.get("started_at"),
                "last_heartbeat_at": meta.get("last_heartbeat_at"), "attempt": meta.get("attempt"),
            })
        jobs.append({
            "kind": "confirmed_dead_worker", "worker_id": wid, "worker": w,
            "task_id": str(w.busy_task_id or ""), "meta": meta, "task": task,
            "attempt": attempt, "exitcode": exitcode, "drive_root": str(_pool().DRIVE_ROOT),
            "phase_generation": (meta or {}).get("phase_generation"),
            "observed_dead_at": time.time(),
        })
    for index, job in enumerate(jobs):
        try:
            queue._reap_queue.put(job)
        except Exception:
            # No handoff happened. Keep RUNNING intact for the next health tick.
            for unsent in jobs[index:]:
                worker = unsent.get("worker")
                if worker is not None and _pool().WORKERS.get(unsent["worker_id"]) is worker:
                    worker.reaping = False
            raise
    # Kept for private callers; every replacement is queued now.
    return [], False


def _dead_job_is_current(job: dict) -> bool | None:
    """Called under queue lock; a slot id alone never identifies a generation. False: the slot is no longer this
    dead process's (replaced, alive, held by a pool stop's ``stop_held``, busy with another task), and nothing here
    acts. None: the slot is, the captured row is not (its own word moved it, file recovery holds it, another
    attempt has the id): only the slot is left, its Job still ended before it is replaced, so ``reaping`` never
    strands it. True: both are."""
    from supervisor.worker_pool_lifecycle import stop_held

    w, task_id, meta = job["worker"], job["task_id"], job["meta"]
    busy = str(w.busy_task_id or "")
    if (str(_pool().DRIVE_ROOT) != job["drive_root"]
            or _pool().WORKERS.get(job["worker_id"]) is not w or stop_held(w)
            or busy not in ("", task_id) or w.proc.is_alive()):
        return False
    current = _pool().RUNNING.get(task_id) if task_id else None
    if busy != task_id or current is not meta:
        return None
    if isinstance(meta, dict):
        task = meta.get("task") or {}
        return True if (not isinstance(meta.get("_terminal_file_recovery"), dict)
                        and meta.get("worker_id", job["worker_id"]) == job["worker_id"]
                        and meta.get("phase_generation") == job.get("phase_generation")
                        and int(meta.get("attempt") or task.get("_attempt") or 1) == job["attempt"]
                        and int(task.get("_attempt") or 1) == int(job["task"].get("_attempt") or 1)) else None
    return True


def _await_dead_job(job: dict) -> None:
    """Root death only opens the death door: the dead worker's whole Job ends before its slot or row moves. Each
    health replay reads the Job once (``join_worker``); it is asked to end on the 1st, 2nd, 4th, 8th... replay, a
    member nothing can read keeps it open for good, so that hold is ``unsettled_end``: disclosed once after ~30s,
    later replays quiet. The slot stays this door's, ``reaping``, and Panic keeps its own claim on the Job."""
    from supervisor.task_reaper import unsettled_end
    from supervisor.worker_pool_lifecycle import join_worker, stop_worker_job, worker_exited

    proc = job["worker"].proc
    if vars(proc).get("_ouroboros_worker_job") is None or worker_exited(proc):  # no Job: the root's end is the end
        return
    replay = int(job.get("_settle_replays") or 0) + 1  # the replay ``unsettled_end`` counts
    if replay & (replay - 1) == 0:
        stop_worker_job(proc)
    join_worker(proc, 0)
    if worker_exited(proc):
        return
    raise unsettled_end(job, proc, "died but its Job has not settled", "the dead worker's Job has not settled yet")


def recover_confirmed_dead_worker(job: dict) -> None:
    """Recover exact saved terminal bytes before applying the old crash policy.

    Saved terminal bytes, including the ``task_exception`` terminal a worker writes after
    ``handle_task`` failed, win over any death; a live exact pause re-parks. Unknown or
    incomplete publication raises ``TerminalFileRecoveryPending`` and the reaper keeps the
    job. Only confirmed absence reaches crash policy: an eligible death, a signal's included,
    retries within ``QUEUE_MAX_RETRIES`` keeping its cost and wait restrictions (a signal
    death releases its delegated runs instead of handing them off); an unconsumed budget
    continuation stays on its exact pause.
    """
    from ouroboros.headless import prepare_terminal_task_files, terminal_task_files_ready
    from ouroboros.presence_carrier import settle_ended_turn, take_parked_turn_exit
    from ouroboros.task_results import load_task_result, _TRULY_TERMINAL_STATUSES
    from supervisor import queue
    from supervisor.task_reaper import (
        _finish_self_finalized_task, _respawn_after_reap, TerminalFileRecoveryPending,
    )
    with _queue_lock:
        if (captured := _dead_job_is_current(job)) is False:
            return
    _await_dead_job(job)
    w = job["worker"]
    word_outstanding = False
    if captured and job.get("task_id") and job.get("phase_generation"):
        from supervisor.event_observation import delivery_outstanding

        try:  # native teardown is already over; no IPC or wait under Q
            bus = _pool().get_event_q(create=False)
        except Exception as exc:
            raise TerminalFileRecoveryPending("dead worker's event bus is unavailable") from exc
        word_outstanding = delivery_outstanding(bus, (job["task_id"], job["phase_generation"]))
    with _queue_lock:  # the end is proven: words its carrier sent meanwhile decide its row (health re-sends them)
        if (exact := _dead_job_is_current(job)) is False:
            return
        if exact and word_outstanding is not False:
            pending = TerminalFileRecoveryPending("dead worker's park/end delivery is outstanding or unobservable")
            pending.quiet = word_outstanding is True
            raise pending
        row = _pool().RUNNING.get(str(w.busy_task_id or "")) if w.busy_task_id else None
        words = isinstance(row, dict) and bool(row.get(HELD_WORDS))
        if words and row[HELD_WORDS].carrier is w and row[HELD_WORDS].attempt == _row_attempt(row):
            _retire_dead_model_consumers(job)
            w.busy_task_id = None  # free the ended slot, not the row that still owns its word
        park_exit = take_parked_turn_exit(w, job["task_id"]) if row is None else None
    task_id, task = (job["task_id"], job["task"]) if exact and not words else ("", {})
    root = pathlib.Path(job["drive_root"])
    retry_prepared = "_prepared_scheduled_crash_retry" in job
    if not retry_prepared:
        _pool()._reconcile_confirmed_dead_review_owner(int(getattr(w.proc, "pid", 0) or 0))
    if park_exit is not None:
        park_exit(ended=True)  # this reservation, after its park's barrier, never an earlier reply by id
    elif task_id and not task:  # a carrier without a row or a bound park (legacy)
        settle_ended_turn(task_id)
    from ouroboros.conversation_lease import owner_conversation_key

    if not retry_prepared and task_id and isinstance(task, dict) and (task.get("_presence_turn") or owner_conversation_key(task)):
        try:  # the dead carrier was a Presence author or an owner turn's reader: its intake fact dies with it
            from ouroboros.conversation_lease import close_author_intake

            close_author_intake(root, task_id)
        except Exception:
            log.debug("author intake of %s not closed after its carrier died", task_id, exc_info=True)
    if task_id and task:
        if not retry_prepared:
            try:
                from ouroboros.tools.services import archive_task_service_logs
                archive_task_service_logs(root, task_id, task)
            except Exception:
                log.debug("Failed to archive service logs for task %s", task_id, exc_info=True)
        prepared = prepare_terminal_task_files(root, task)
        try:
            current = load_task_result(root, task_id, strict=True)
        except (OSError, ValueError, RuntimeError) as exc:
            raise TerminalFileRecoveryPending("CURRENT terminal result is unreadable") from exc
        ready = (isinstance(current, dict)
                 and str(current.get("status") or "") in _TRULY_TERMINAL_STATUSES
                 and terminal_task_files_ready(root, task, current))
        with _queue_lock:
            if (exact := _dead_job_is_current(job)) is False:
                return
            if exact and not retry_prepared:
                _retire_dead_model_consumers(job)
        if exact is None:
            pass  # its own task_done withdrew the row meanwhile: only the slot is left
        elif ready:
            _finish_self_finalized_task(
                queue, _pool(), task, task_id, str(task.get("type") or ""),
                str(current["status"]), current, terminal_task_metadata(task.get("metadata")),
                worker_id=job["worker_id"], files_prepared_attempt=job["attempt"],
            )
        elif prepared.get("terminal_source_present") is not False:
            # Actual source may exist only on child, or its read was unknown.
            # Retain this exact job/reservation for the ordinary health retry.
            raise TerminalFileRecoveryPending("terminal files are not yet publishable")
        else:
            from contextlib import nullcontext

            from ouroboros.working_checkpoint import defer_packed_parts
            from supervisor.conversation_lane import conversation_row

            with nullcontext() if conversation_row(job["meta"]) else defer_packed_parts():
                _recover_crashed_task_without_terminal(job, queue)
    if not job.get("skip_respawn"):
        with _queue_lock:
            owned = (_pool().WORKERS.get(job["worker_id"]) is w
                     and str(_pool().DRIVE_ROOT) == job["drive_root"])
        if owned:
            _respawn_after_reap(queue, _pool(), job["worker_id"], expected_worker=w)


def owe_worker_exit(worker: Any, root: Any = None) -> None:
    """Every confirmed exit door: the ended member's open claims and receivers retire, task or no task.

    The positive evidence is the joined retained Process (exit code read, not
    alive). The write is owed in memory and applied off the queue lock
    (``local_custody_repair.retire_exited_process``), across every task and
    attempt the process served, so an idle retirement leaves nothing behind.
    ``root`` names a task's own budget store when it is not the pool's.
    """
    from supervisor.worker_pool_lifecycle import worker_exited

    proc = getattr(worker, "proc", None)
    pid = int(getattr(proc, "pid", 0) or 0)
    try:
        if not pid or proc.exitcode is None or not worker_exited(proc):  # a gated worker's Job settled too
            return
    except Exception:
        return  # an unreadable Process proves nothing
    from ouroboros.local_custody_repair import retire_exited_process

    retire_exited_process(root or _pool().DRIVE_ROOT, pid=pid,
                          process_birth=str(getattr(worker, "process_birth", "") or ""),
                          kernel_birth=str(getattr(worker, "kernel_birth", "") or ""))


def retire_confirmed_worker_consumers(worker: Any, meta: dict | None) -> None:
    """Every confirmed kill/join door: owe the ended process's retirement, its task's store included.

    Call under the queue lock before removing the captured RUNNING/worker row.
    """
    task = meta.get("task") if isinstance(meta, dict) and isinstance(meta.get("task"), dict) else {}
    _retire_dead_model_consumers({"worker": worker, "task": task})


def _retire_dead_model_consumers(job: dict) -> None:
    """A queue-locked death door: owe the ended process's retirement, never write the store here.

    The joined retained Process is the proof (``owe_worker_exit``); the owed
    write retires every claim and receiver of that process off the queue lock,
    on the task's own budget store too when it is not the pool's. Unreadable
    or live evidence owes nothing; money and other custody are untouched.
    """
    owe_worker_exit(job["worker"])
    budget_root = (job.get("task") or {}).get("budget_drive_root")
    if budget_root and str(budget_root) != str(_pool().DRIVE_ROOT):
        owe_worker_exit(job["worker"], root=budget_root)


def _complete_exact_budget_pause_after_death(job: dict, root: pathlib.Path, task: dict, task_id: str,
                                             attempt: int) -> tuple[bool, bool]:
    """Worker death DURING durable budget pausing: finish the park, retry nothing.

    Returns ``(parked, fenced)`` from ONE read of the durable pause row:
    ``parked`` when the SAME task id was returned to its exact pause here, and
    ``fenced`` when pause/consumption evidence for THIS attempt (a live pause,
    a resumed row, a consumed grant — a ``pausing`` row without a source yet
    included) forbids the ordinary crash retry. Fail-closed: an UNREADABLE
    record cannot authorize a retry either.

    The pause row and its source were written before the worker unwound; the
    dead process took every local producer with it, so the durable rows are
    the complete view and the SAME task id returns to PENDING under its exact
    continuation (#1196). This is non-admission of the crash-retry path for
    exactly this window — a checkpointed task must never be replayed — not a
    general crash recovery: any other crash keeps its ordinary custody path.

    A worker that died holding an UNCONSUMED Resume grant belongs to the same
    window (#1196, F4): the grant was minted but nothing consumed it — the loop
    writes ``consumed_at`` before any new effect, and a refused continuation
    load (a source that went unreadable, a grant a newer writer superseded)
    kills the worker exactly here. The saved pause is not lost to a terminal
    crash: the grant this dead process can no longer consume is revoked under
    its own identity and the SAME task id is parked back on its exact pause for
    the owner to Resume again. A CONSUMED grant is never reopened — that task
    ran on, and ordinary crash custody may continue its NEW working source.
    ``budget_pause.death_returns_to_pause`` names this window for the worker,
    which leaves a ``handle_task`` exception inside it to this recovery.

    An unreadable current owner fence defers the park (``OwnerFenceUnknown``):
    the retained job replays it from a fresh read.
    """
    from ouroboros.budget_pause import (
        LIVE_PAUSE_STATES, STATE_RESUME_GRANTED, STATE_RESUMED, budget_pause_row,
    )
    from supervisor.events_budget import install_exact_budget_pause
    from supervisor.task_reaper import TerminalFileRecoveryPending

    result_root = pathlib.Path(task.get("budget_drive_root") or root)
    try:
        row = budget_pause_row(result_root, task_id)
    except Exception:
        return False, True
    state = str(row.get("state") or "") if row else ""
    grant = row.get("grant") if isinstance(row.get("grant"), dict) else {}
    fenced = bool(row and (state in LIVE_PAUSE_STATES or state == STATE_RESUMED or grant.get("consumed_at"))
                  and int(row.get("task_attempt") or 0) == int(attempt))
    if fenced and state in LIVE_PAUSE_STATES and not row.get("source_ref"):
        # Died while still settling, before its source existed: the same attempt's
        # working state completes the exact pause instead of a terminal (#1543).
        from ouroboros.store import StoreBusy
        from ouroboros.working_checkpoint import complete_pause_from_working
        stops: dict = {}  # the pause's stops are issued before its archive is read, and carried if it waits
        try:
            row = complete_pause_from_working(result_root, task_id, row, attempt,
                                              paused_at=job.get("observed_dead_at"), stops=stops) or row
        except (OSError, StoreBusy):
            # Its archive cannot answer now: this known attempt waits in PENDING as a settling pause, and the
            # archive recovery duty completes it under the observed clock (``restart_retention.settle_pause_sources``).
            return _settle_later(job, task, task_id, attempt, row, stops.get("external_runs")), fenced
        except Exception:
            log.warning("Source-less pause of %s could not be completed from its working state",
                        task_id, exc_info=True)
    if not (fenced and state in LIVE_PAUSE_STATES and row.get("source_ref")):
        return False, fenced
    source = "worker_death_during_pausing"
    with _queue_lock:
        if not _dead_job_is_current(job):
            return False, fenced
        if state == STATE_RESUME_GRANTED:
            if grant.get("consumed_at"):
                return False, fenced  # the loop consumed it and ran on: ordinary custody
            from supervisor.budget_resume import revoke_exact_budget_resume
            from ouroboros.work_stop import continuation_refusal
            from ouroboros.budget_pause import exact_pause_marker

            task.setdefault("_budget_pause_resume", {
                "pause_id": row.get("pause_id"), "grant_id": grant.get("grant_id"),
                "pause": exact_pause_marker(row, default_root=str(task.get("root_task_id") or task_id)),
            })
            if not revoke_exact_budget_resume(task, "worker_death_before_consumption"):
                if continuation_refusal(task).get("grant_state") == "consumed":
                    return False, fenced  # a concurrent consumption keeps crash custody, never re-arms
                # Revocation failure is a nonterminal hold, never a crash retry
                # or terminal. Preserve exact source and grant identity even if
                # neither the result store nor the snapshot is writable.
                held = dict(task)
                held.setdefault("_budget_pause", exact_pause_marker(row, default_root=task_id))
                hold = continuation_refusal(held)
                if not hold:
                    from supervisor.events_budget import HOLD_REVOCATION_UNWRITTEN, hold_budget_row

                    hold = hold_budget_row(held, reason=HOLD_REVOCATION_UNWRITTEN,
                                          extra={"pause_id": row.get("pause_id"), "grant_id": grant.get("grant_id")})
                _pool().RUNNING.pop(task_id, None)
                if not any(item.get("id") == task_id for item in _pool().PENDING):
                    _pool().PENDING.append(held)
                from supervisor import queue

                queue.sort_pending()
                hold["snapshot_persisted"] = False
                try:
                    hold["snapshot_persisted"] = queue.publish_queue_snapshot(reason="dead_worker_budget_hold") is True  # barrier (LB)
                except Exception:
                    log.error("Budget hold snapshot failed for %s", task_id, exc_info=True)
                log.warning("Dead worker %s retained in nonterminal hold; snapshot persisted=%s",
                            task_id, hold["snapshot_persisted"])
                return True, fenced
            running = _pool().RUNNING.get(task_id)
            if isinstance(running, dict) and isinstance(running.get("task"), dict):
                running["task"].pop("_budget_pause_resume", None)
            source = "worker_death_before_grant_consumed"
    try:
        install_exact_budget_pause(_pool(), task_id, {"pause_id": row.get("pause_id")},
                                   source=source, defer_unknown_owner_fence=True)
    except Exception:
        log.error("Exact budget pause of %s could not be completed after worker death; "
                  "leaving the row for the next reconciliation", task_id, exc_info=True)
        raise TerminalFileRecoveryPending("exact budget pause parking remains pending")
    return True, fenced


def _settle_later(job: dict, task: dict, task_id: str, attempt: int, pause: dict, external_runs: Any = None) -> bool:
    """Move a dead attempt's identity from RUNNING to an ordinary PENDING row under its request-only pause
    (``settling_row``): the process is gone, the pause is still being saved. Its record keeps the stops already
    issued and the acceptance fence's physical owner, read before the slot is released, as an exact park binds
    them, and the death's exit code and execution clock closed at it, with which a working state later proven lost
    ends as this reaper ends it (``crash_terminal``). False when this job no longer owns it."""
    from supervisor import queue
    from supervisor.events_budget import _parking_lock, acceptance_park_owner
    from supervisor.queue_publication import mark_dirty_locked
    from supervisor.queue_snapshot import _append_held_pending_row
    from supervisor.restart_retention import _latch_unseen_pause, pause_ids, settling_row, unseen_pause

    observed = float(job.get("observed_dead_at") or time.time())
    crash = {"exitcode": job.get("exitcode"), "closed": execution_close(task, job["meta"], now=observed)}
    with _parking_lock() as revoked:
        if not _dead_job_is_current(job):
            return False
        fence = queue.ACCEPTANCE_FENCES.get(str(pause.get("root_task_id") or task.get("root_task_id") or task_id))
        settling = settling_row(task, attempt, pause, pause_source="worker_death_during_pausing", observed_at=observed,
                                external_runs=external_runs, crash=crash,
                                acceptance_owner=acceptance_park_owner(fence or {}, job["worker"], task_id, attempt))
        if unseen_pause(settling, pause_ids(task)):
            _latch_unseen_pause(settling, revoked)  # its tree's latch, as a stop that pre-empts the park raises it
        _pool().RUNNING.pop(task_id, None)
        if getattr(job["worker"], "busy_task_id", None) == task_id:
            job["worker"].busy_task_id = None
        _append_held_pending_row(settling)
        mark_dirty_locked("archive_recovery")
    try:
        queue.publish_queue_snapshot(reason="archive_recovery")  # durable before this reaper moves on
    except Exception:
        log.warning("Settling pause of %s stays marked for the next publication", task_id, exc_info=True)
    return True


def _working_after_consumed_resume(root: Any, task_id: str, attempt: int, *,
                                   retain_unavailable: bool) -> tuple[dict, dict]:
    """Return the working locator and its spent pause together, or leave the pause fence in place.

    Consumption ends the pause's custody. Only the working state saved before consumption and
    at subsequent effect boundaries can take over; the old grant is never a retry source.
    """
    from ouroboros.budget_pause import STATE_RESUMED, budget_pause_row
    from ouroboros.evidence_packs import EvidenceUnavailable
    from ouroboros.working_checkpoint import InvalidWorkingCheckpoint, prepare_recovery
    from supervisor.task_reaper import TerminalFileRecoveryPending

    try:
        result_root = pathlib.Path(root)
        pause = budget_pause_row(result_root, task_id)
        if (pause.get("state") == STATE_RESUMED and (pause.get("grant") or {}).get("consumed_at")
                and int(pause.get("task_attempt") or 0) == attempt):
            working = prepare_recovery(result_root, task_id, from_attempt=attempt, cause="worker_crash",
                                       retain_unavailable=retain_unavailable)
            if working:
                return working, pause
    except EvidenceUnavailable as exc:  # held or awaiting the index rebuild: never a proven loss
        raise TerminalFileRecoveryPending(f"consumed Resume source cannot be located now ({exc.reason})") from exc
    except InvalidWorkingCheckpoint:
        log.warning("Consumed Resume checkpoint of %s is missing a part or is damaged", task_id, exc_info=True)
    except Exception as exc:
        raise TerminalFileRecoveryPending("consumed Resume working source could not be frozen") from exc
    return {}, {}


def crash_terminal(root: pathlib.Path, task: dict, task_id: str, attempt: int, *, budget_pausing: bool,
                   replay_unsafe: bool, exitcode: Any, cost_fields: dict, closed: dict, still: Any = None,
                   commit: Any = None) -> str:
    """The crash policy's terminal of an attempt nothing may retry: the reason and words its case names, one result,
    the toast and the delegated-run reconciliation; ``task_done`` stays with the caller, after its own withdrawal.
    This reaper decides it at the death; the archive recovery pass decides it later, for the pause such a death left
    settling, once it proves that working state lost (``restart_retention._end_lost_pause``). ``closed``
    (``execution_close`` at the observed death) keeps one clock; ``still(current)``, asked in the result transaction
    under ``commit`` (``write_task_result._publication``), lets the later one yield: ``""``, else the reason code."""
    from ouroboros.task_results import STATUS_FAILED, STATUS_RUNNING, write_task_result
    from supervisor.task_reaper import TerminalFileRecoveryPending

    if budget_pausing:
        reason_code, result_text = "worker_crash_budget_pausing", (
            "Worker process died with budget-continuation evidence. The checkpoint was "
            "incomplete, unreadable, or already consumed. Completed actions were not retried; "
            "no exact continuation is available for this attempt.")
    elif replay_unsafe:
        reason_code, result_text = "worker_crash_owner_wait", (
            "Worker process died after an owner-wait checkpoint. Completed actions were not "
            "retried; Continue starts a new work from this one's notes, and the saved state "
            "goes after the days set in Keep finished work for.")
    else:
        log.warning("Task %s exceeded crash retry limit (%d/%d) — marking failed",
                    task_id, attempt, _pool().QUEUE_MAX_RETRIES)
        reason_code, result_text = "worker_crash_retry_exhausted", (
            f"❌ Task failed after {attempt} crash(es) (exit {exitcode}). "
            "Worker process died repeatedly — likely a platform-level issue. "
            "Please try again or use a different approach.")
    from ouroboros.task_carrier import admitted_opening

    landed = [still is None]

    def admitted(current: dict, incoming: dict) -> Optional[dict]:
        if still is not None:
            landed[0] = bool(still(current))
        # A direct owner turn its worker never ran in keeps its admitting row's ref: reading evidence, no Continue field.
        return admitted_opening(task, current, incoming) if landed[0] else None

    try:
        write_task_result(
            root, task_id, STATUS_FAILED, result=result_text, reason_code=reason_code,
            outcome_axes=terminal_outcome_axes(lifecycle=STATUS_FAILED, execution=EXECUTION_INFRA_FAILED,
                                               reason_code=reason_code, review_trigger="worker_terminal"),
            crash_signal=-exitcode if isinstance(exitcode, int) and exitcode < 0 else None,
            crash_exitcode=exitcode if isinstance(exitcode, int) else None,
            # The host reconciled a running attempt whose executor ended without its own terminal: a
            # Presence turn reads this as a settled loss (unknown outcome, retained), never a recorded answer.
            status_reconciled_from=STATUS_RUNNING, _field_projector=admitted,
            _publication=commit, **cost_fields, **closed)
    except Exception as exc:
        raise TerminalFileRecoveryPending("crash terminal result could not be stored") from exc
    if not landed[0]:
        return ""
    # The crash toast is a DIRECT send - nothing re-addresses it downstream - so
    # the task's durable project binding has to win here, or a task converted
    # into a project mid-run is told about its crash in the chat it was born in.
    chat_id = _pool().coerce_chat_identity(resolve_project_chat(
        _pool().DRIVE_ROOT, task_id, task.get("parent_task_id"), task.get("root_task_id")) or task.get("chat_id"), 0)
    # Message before task_done: otherwise the UI may close the card first.
    try:
        # A crash that exhausted its retries says so in words; its ids and exit code are the notice's details. Only that
        # ordinary crash offers a new try: past an owner-wait or budget checkpoint a repeat could redo completed actions.
        user_msg = result_text if replay_unsafe else "The task failed because its worker process kept crashing."
        incident_task_id = str(task_id or "")
        _pool().send_with_budget(chat_id, user_msg, is_progress=True, task_id=incident_task_id, progress_meta={
            "task_incident": reason_code, "toast_once": f"{incident_task_id}:{reason_code}:{attempt}",
            "notice": notice(reason_code, step="" if replay_unsafe else "try_again",
                             details=f"task {task_id}, {attempt} attempts, last exit code {exitcode}"),
        }, role="system", system_type="worker_failure")
    except Exception:
        log.debug("Failed to send failure message for %s", task_id, exc_info=True)
    from ouroboros.delegate_recovery import reconcile_unrecoverable_task
    reconcile_unrecoverable_task(root, task_id)
    return reason_code


def _recover_crashed_task_without_terminal(job: dict, queue: Any) -> None:
    """The previous crash outcome/retry policy, running on the existing reaper."""
    from supervisor.worker_owner_wait import has_owner_wait_checkpoint
    from supervisor.task_reaper import TerminalFileRecoveryPending

    w, task_id, task, meta = job["worker"], job["task_id"], job["task"], job["meta"]
    wid, exitcode = job["worker_id"], job["exitcode"]
    root = pathlib.Path(job["drive_root"])
    task_type = str(task.get("type") or "")
    # A signal death is an unrecorded death like any other: the same one retry from saved state
    # (D24: its delegated leaf settles as on abrupt loss, no handoff is reserved); only the retry
    # bound and replay-unsafe states are terminal. ``worker_crash_signal`` stays readable for old rows.
    crash_signal = -exitcode if isinstance(exitcode, int) and exitcode < 0 else None
    attempt = int(task.get("_attempt") or 1)
    # A `pausing` row without a checkpoint yet (death during the drain), or an
    # UNREADABLE pause record, fences the ordinary retry exactly like an
    # owner-wait checkpoint: completed work is never replayed (#1196).
    from supervisor.conversation_lane import conversation_row
    pooled = not conversation_row(meta)
    parked, budget_pausing = _complete_exact_budget_pause_after_death(job, root, task, task_id, attempt)
    if parked:
        return
    # An answer the host already holds (owed, delivered, or unreadable evidence) is
    # never generated again: the dead attempt is finalized from the outbox's bytes
    # and published like a saved terminal, with the answer still replayed by the
    # outbox. Only a confirmed absence of any registered answer reaches crash policy.
    from ouroboros.terminal_time import captured_task_attempt
    from ouroboros.working_checkpoint import adopt_registered_answer

    # Label the already-selected answer; the retry and checkpoint rails keep their queue ordinal.
    physical_attempt = captured_task_attempt(task, meta.get("attempt"))
    try:
        adopted = adopt_registered_answer(
            root, task, task_id, attempt=attempt if physical_attempt is None else physical_attempt, cause="worker_crash",
            registry_root=pathlib.Path(task.get("budget_drive_root") or root),
        )
    except Exception as exc:
        raise TerminalFileRecoveryPending("registered-answer finalization could not be stored") from exc
    if adopted:
        with _queue_lock:
            if not _dead_job_is_current(job):
                return
        from supervisor.task_reaper import _finish_self_finalized_task

        _finish_self_finalized_task(
            queue, _pool(), task, task_id, task_type, str(adopted.get("status") or ""), adopted,
            terminal_task_metadata(task.get("metadata")), worker_id=wid,
        )
        return
    working, spent_pause = {}, {}
    if budget_pausing:
        working, spent_pause = _working_after_consumed_resume(
            task.get("budget_drive_root") or root, task_id, attempt, retain_unavailable=pooled)
        budget_pausing = not working
    replay_unsafe = (not getattr(w, "active_capacity", True)
                     or has_owner_wait_checkpoint(meta, attempt) or budget_pausing)
    # Reconstruct cost/rounds from the usage ledger once, only for a rollup or interruption written below (the
    # worker died pre-finalize, so the event would otherwise carry zeros): a prepared retry's passes write neither.
    r_cost_fields = functools.cache(lambda: _pool().reconstruct_task_cost(task_id, fields=True))
    with _queue_lock:
        if not _dead_job_is_current(job):
            return

    terminal_event = None
    if attempt > _pool().QUEUE_MAX_RETRIES or replay_unsafe:
        closed = execution_close(task, meta, now=job.get("observed_dead_at"))
        terminal_event = ("failed", crash_terminal(root, task, task_id, attempt, budget_pausing=budget_pausing,
                                                   replay_unsafe=replay_unsafe, exitcode=exitcode,
                                                   cost_fields=r_cost_fields(), closed=closed))
    elif task_type == "evolution" and not control_is(_pool().load_state(), "evolution_mode_enabled", True):
        # Evolution was stopped (or its control is unknown, #1307): do not resurrect
        # a dead evolution worker into another cycle (mirrors the hard-timeout gate
        # in queue.enforce_task_timeouts). A running task is never killed for this.
        try:
            from ouroboros.task_results import STATUS_CANCELLED, write_task_result
            write_task_result(
                root, task_id, STATUS_CANCELLED,
                result="Evolution worker died after the campaign was stopped; not retried.",
                reason_code="evolution_stopped_no_retry",
                outcome_axes=terminal_outcome_axes(lifecycle=STATUS_CANCELLED, execution="cancelled", reason_code="evolution_stopped_no_retry", review_trigger="worker_terminal"),
                **r_cost_fields(),
            )
        except Exception as exc:
            raise TerminalFileRecoveryPending("stopped evolution result could not be stored") from exc
        terminal_event = ("cancelled", "")
        from ouroboros.delegate_recovery import reconcile_unrecoverable_task
        reconcile_unrecoverable_task(root, task_id)
    else:
        prepared_retry = job.get("_prepared_scheduled_crash_retry")
        if prepared_retry is None:
            prior_task, task = task, dict(task)
            task["_attempt"] = attempt + 1
            # The existing same-ID retry continues the saved work, not the original prompt.
            from ouroboros.working_checkpoint import attach_recovery
            if working:
                from ouroboros.work_stop import retain_consumed_selection
                retain_consumed_selection(task, spent_pause)
                task.pop("_budget_pause_resume", None)
                task.pop("_budget_pause", None)
                task["_working_recovery"] = working
            else:
                from ouroboros.evidence_packs import EvidenceUnavailable
                from ouroboros.store import StoreBusy

                try:
                    attach_recovery(pathlib.Path(task.get("budget_drive_root") or root), task,
                                    source_task_id=task_id, from_attempt=attempt, cause="worker_crash",
                                    prior_task=prior_task, defer_unavailable=True, retain_unavailable=pooled)
                except EvidenceUnavailable as exc:
                    raise TerminalFileRecoveryPending(f"working checkpoint cannot be located now ({exc.reason})") from exc
                except (OSError, StoreBusy) as exc:
                    raise TerminalFileRecoveryPending("working checkpoint could not be frozen") from exc
            if not task.get("_budget_pause"):
                from supervisor.park_confirmation import retire_park_ticket
                retire_park_ticket(task)
            from ouroboros.model_wait import fold_running_clock, stamp_execution_handoff

            fold_running_clock(task, meta)  # confirmed waits newer than the checkpoint (#939)
            stamp_execution_handoff(task, meta, now=job.get("observed_dead_at"))
            from ouroboros.delegate_recovery import prepare_worker_crash_handoff
            recovery_handoff = prepare_worker_crash_handoff(
                root, task, old_attempt=attempt, new_attempt=attempt + 1,
                worker_id=wid,
                exitcode=exitcode if isinstance(exitcode, int) else None,
            )
            from ouroboros.task_results import STATUS_INTERRUPTED, write_task_result
            if crash_signal is not None:
                # A signal death reserves no handoff: the dead attempt's open delegated runs end as an abrupt loss
                # (their owner attempt is gone), the retried attempt continues through continue_from. The verdict
                # passed is the status this caller writes next; review panels' runs stay theirs (#1006).
                try:
                    from ouroboros.delegate_custody_reconcile import attach_only_gateway, reconcile_task_runs
                    reconcile_task_runs(root, task_id, gateway_factory=attach_only_gateway,
                                        deliberate_terminal=STATUS_INTERRUPTED)
                except Exception:
                    log.warning("Signal death of %s: its delegated runs were not released; the sweep re-judges them",
                                task_id, exc_info=True)
            try:
                from ouroboros.task_carrier import admitted_opening

                write_task_result(  # a direct turn whose worker died before its own rows keeps its opening ref
                    root, task_id, STATUS_INTERRUPTED, _field_projector=lambda *row: admitted_opening(task, *row),
                    result=(f"Worker process died mid-task (attempt {attempt}"
                            f"{f', signal {crash_signal}' if crash_signal else ''}). Retrying."),
                    **r_cost_fields(),
                )
            except Exception:
                log.debug("Failed to write interrupted status for %s", task_id, exc_info=True)
            try:
                from ouroboros.owner_hurry import retry_reset

                retry_reset(
                    queue._task_drive_for_task(task, task_id),
                    root, task_id,
                    reason="worker_crash_requeue",
                )
            except Exception:
                log.debug("Crash-requeue retry reset failed for %s", task_id, exc_info=True)
        else:
            task, recovery_handoff = prepared_retry
        try:
            admitted = _readmit_crash_retry(job, queue, task, attempt)
        except TerminalFileRecoveryPending:
            # The reaper retains this exact job, not a second executor or a dispatch grant.
            job["_prepared_scheduled_crash_retry"] = (task, recovery_handoff)
            raise
        if admitted is None:
            return
        if isinstance(admitted, dict) and admitted.get("lane") == "conversation":
            from supervisor.conversation_lane import dispatch_admitted_turn

            try:
                dispatch_admitted_turn(admitted)  # outside Q: the retry's barrier, then its carrier
            except Exception:
                log.warning("Lane retry of %s admitted; its carrier could not start now (the lane's next pass retries)",
                            task_id, exc_info=True)
        admission_block = (
            str(admitted.get("_admission_blocked") or "")
            if isinstance(admitted, dict) else ""
        )
        if admission_block:
            from ouroboros.delegate_recovery import veto_worker_retry_handoff
            veto_worker_retry_handoff(
                root, task_id, recovery_handoff, admission_block,
            )
            reason_code = "worker_crash_retry_admission_blocked"
            try:
                from ouroboros.task_results import STATUS_FAILED, write_task_result
                write_task_result(
                    root,
                    task_id,
                    STATUS_FAILED,
                    result=(
                        "Worker crashed and its retry was blocked by the active "
                        f"{admission_block} admission fence."
                    ),
                    reason_code=reason_code,
                    outcome_axes=terminal_outcome_axes(
                        lifecycle=STATUS_FAILED,
                        execution=EXECUTION_INFRA_FAILED,
                        reason_code=reason_code,
                        review_trigger="worker_terminal",
                    ),
                    **r_cost_fields(), **execution_close(task, meta, now=job.get("observed_dead_at")),
                )
            except Exception:
                log.debug(
                    "Failed to terminalize admission-blocked retry for %s",
                    task_id,
                    exc_info=True,
                )
            _pool()._emit_task_done_terminal(
                task,
                task_id,
                "failed",
                reason_code=reason_code,
                cost_fields=r_cost_fields(),
            )
    with _queue_lock:
        owned = _dead_job_is_current(job)
        if owned:
            _pool().RUNNING.pop(task_id)
    if terminal_event is not None and owned:
        # Host terminal publication follows withdrawal, as cancellation does.
        # Drain must not mistake it for a worker still preparing its files.
        _pool()._emit_task_done_terminal(
            task, task_id, terminal_event[0],
            reason_code=terminal_event[1], cost_fields=r_cost_fields(),
        )


def _readmit_crash_retry(job: dict, queue: Any, task: dict, attempt: int) -> Optional[dict]:
    """The crash retry's admission, one Q transaction; None when the job is no longer current (nothing touched).

    A conversation-lane turn returns to its lane (``conversation_lane.readmit_after_crash``): its recovery
    never waits on the project pool's capacity or crash fuse. Project work re-enters PENDING at the front,
    its billing binding read before Q.
    """
    from contextlib import nullcontext
    from supervisor.conversation_lane import conversation_row, readmit_after_crash
    from supervisor.queue_schedules import automatic_acquisitions
    from supervisor.queue_transitions import clear_acceptance_fence_for_attempt
    from supervisor.task_reaper import TerminalFileRecoveryPending

    w, task_id, meta = job["worker"], job["task_id"], job["meta"]
    lane_turn = conversation_row(meta)
    metadata = task.get("metadata")
    scheduled = not lane_turn and isinstance(metadata, dict) and bool(metadata.get("schedule_id"))
    # enqueue_task stamps metadata in place; keep the prepared retry intact for a second admission probe.
    candidate = {**task, "metadata": dict(metadata)} if scheduled else task
    with (nullcontext() if lane_turn else queue.prepared_root_billing(candidate)), _queue_lock:
        if not _dead_job_is_current(job):
            return None
        # #1183: the dead attempt's own active fence must not refuse its retry.
        # An unknown pid proves no exact owner, so its fence stays.
        if isinstance(getattr(w.proc, "pid", None), int):
            clear_acceptance_fence_for_attempt(task_id, task_attempt=attempt, pid=w.proc.pid)
        _pool().RUNNING.pop(task_id)
        try:
            if lane_turn:
                return readmit_after_crash(task, meta)
            # The host's own readmission of this same row: its attested absence of a Project stays.
            with (automatic_acquisitions() if scheduled else nullcontext(),
                  queue.host_readmission(task_id, "crash_retry")):
                admitted = queue.enqueue_task(candidate, front=True)
            if (scheduled and isinstance(admitted, dict) and admitted.get("_admission_blocked")
                    and admitted.get("_admission_contention") is True
                    and admitted.get("_admission_never_admitted") is True):
                raise TerminalFileRecoveryPending("scheduled crash retry admission contended")
            return admitted
        except Exception:
            _pool().RUNNING[task_id] = meta
            raise


def _reaper():
    """Keep the pump and its facade patch points late-bound (queue imports it)."""
    from supervisor import task_reaper
    return task_reaper


def _files_wait_for_words(meta: dict, state: dict) -> bool:
    held = meta.get(HELD_WORDS)
    return bool(held and (held.words or not state.get("failed_held_word")
                         or held.inline_presence and held.carrier.proc.is_alive()))


def _submit_terminal_file_recovery(ctx: Any, task_id: str, meta: dict, state: dict) -> None:
    """Submit one attempt through the existing reaper; health retries a failed submission."""
    from supervisor import queue as q

    with q._queue_lock:
        if (ctx.RUNNING.get(task_id) is not meta
                or meta.get("_terminal_file_recovery") is not state
                or _files_wait_for_words(meta, state) or state["in_flight"] or state["event_sent"]):
            return
        state["in_flight"] = True
    try:
        q._ensure_reaper_started()
        q._reap_queue.put({"kind": "terminal_file_recovery", "ctx": ctx,
                           "task_id": task_id, "meta": meta, "state": state})
    except Exception:
        with q._queue_lock:
            state["in_flight"] = False
        log.warning("Terminal file recovery remains pending for %s", task_id, exc_info=True)


def enqueue_terminal_file_recovery(ctx: Any, evt: dict, task: dict) -> bool:
    """Retain a legacy/faulted completion in its existing RUNNING owner, off drain.

    The private in-memory latch is not persisted or a successful-save receipt.
    Child terminal bytes and existing pending refs remain restart authority.
    Repeated fault events only re-arm the existing health cadence, not a hot loop.
    """
    from supervisor import queue as q

    task_id = str(evt.get("task_id") or task.get("id") or "")
    with q._queue_lock:
        meta = ctx.RUNNING.get(task_id)
        if not isinstance(meta, dict):
            return False
        carrier = held_word_carrier(meta, evt)
        if isinstance(evt, _ReceivedWord) and carrier is None:
            return False  # do not lodge its file recovery on a replacement row
        attempt = int(meta.get("attempt") or task.get("_attempt") or 1)
        stamp = evt.get("_files_prepared_attempt")
        if stamp is not None and stamp != attempt:
            return False
        state = meta.get("_terminal_file_recovery")
        if isinstance(state, dict):
            if state["attempt"] != attempt:
                return False
            if carrier is not None:
                state["ended_carrier"] = carrier
            # A returned frame reached drain but its CURRENT publication was
            # unreadable. Leave the next retry to health, not this event loop.
            if stamp is not None:
                state["event_sent"] = False
            return True
        state = {"attempt": attempt, "event": dict(evt), "task": dict(task),
                 "in_flight": False, "event_sent": False}
        if carrier is not None:
            state["ended_carrier"] = carrier
        meta["_terminal_file_recovery"] = state
    _reaper()._submit_terminal_file_recovery(ctx, task_id, meta, state)
    return True


def retry_terminal_file_recoveries() -> None:
    """Revisit only explicitly retained completions on the ordinary health tick."""
    from supervisor import queue as q

    with q._queue_lock:
        pending = [(tid, meta, meta.get("_terminal_file_recovery"))
                   for tid, meta in _pool().RUNNING.items()
                   if isinstance(meta, dict) and isinstance(meta.get("_terminal_file_recovery"), dict)]
    _reaper()._retry_deferred_reap_jobs()
    for task_id, meta, state in pending:
        _reaper()._submit_terminal_file_recovery(_pool(), task_id, meta, state)


def _failed_word_recovery_waits(root, task_id, meta, state):
    """Before declaring a missing terminal a lifecycle fault, yield to Stop or a registered answer as at death."""
    from ouroboros.terminal_time import captured_task_attempt
    from ouroboros.working_checkpoint import adopt_registered_answer

    canonical, task = pathlib.Path(root), state["task"]
    budget_root = pathlib.Path(task.get("budget_drive_root") or canonical)
    stopped, terminal = _held_pause_authority(canonical, budget_root, task_id)
    if stopped or terminal:
        return True  # Stop or the saved terminal owns publication; re-read without replay on later health
    attempt = captured_task_attempt(task, meta.get("attempt"))
    return bool(adopt_registered_answer(canonical, task, task_id,
                                        attempt=state["attempt"] if attempt is None else attempt,
                                        cause="worker_crash", registry_root=budget_root))


def _recover_terminal_files(job: dict) -> None:
    from ouroboros.headless import prepare_terminal_task_files, terminal_task_files_ready
    from ouroboros.task_results import load_task_result
    from supervisor import queue as q
    from supervisor.worker_pool_lifecycle import settling

    ctx, task_id, meta, state = (job[key] for key in ("ctx", "task_id", "meta", "state"))
    worker_id = meta.get("worker_id")
    with q._queue_lock:
        if (ctx.RUNNING.get(task_id) is not meta
                or meta.get("_terminal_file_recovery") is not state):
            return
        worker = ctx.WORKERS.get(worker_id)  # the row's current carrier: a receipt's ``ended_carrier`` proves no end
        if worker is not None and worker.busy_task_id != task_id:
            worker = None  # a settled word can outlive its slot; another task's carrier is not this one's
        if _files_wait_for_words(meta, state) or settling(worker):
            state["in_flight"] = False
            return
    try:
        prepared = prepare_terminal_task_files(ctx.DRIVE_ROOT, state["task"])
        current = load_task_result(ctx.DRIVE_ROOT, task_id) or {}
        terminal = terminal_task_files_ready(ctx.DRIVE_ROOT, state["task"], current)
        source_present = prepared.get("terminal_source_present")
        if not terminal and source_present is not False:
            # Preserve the existing durable-publication requirement. A disk
            # outage is retryable file custody, never a second model attempt.
            log.warning("Cannot publish terminal files for %s: %s", task_id, prepared.get("error") or "publication incomplete")
            return
        failed_word = state.get("failed_held_word")
        if failed_word and not terminal and _failed_word_recovery_waits(ctx.DRIVE_ROOT, task_id, meta, state):
            return
        with q._queue_lock:  # a carrier that began settling meanwhile waits like one found settling above
            if (ctx.RUNNING.get(task_id) is not meta
                    or meta.get("_terminal_file_recovery") is not state or _files_wait_for_words(meta, state)
                    or settling(worker)):
                return
            event = {**state["event"], "_files_prepared_attempt": state["attempt"]}
            if event.get("worker_id") is None and worker_id is not None:
                event["worker_id"] = worker_id
            if terminal:
                event["status"] = current["status"]
                if failed_word == "task_done":  # its handler may already have performed terminal effects
                    task = state["task"]
                    event[RELEASE_OWED] = {"worker_id": worker_id,
                        "parent_id": str(task.get("parent_task_id") or current.get("parent_task_id") or ""),
                        "tree_root": str(task.get("root_task_id") or current.get("root_task_id") or "")}
            # A real invalid terminal uses the existing lifecycle-fault path
            # on drain. An I/O failure above does not fabricate such a result.
            state["event_sent"] = True
            state["terminal_source_present"] = source_present
            if (ended_carrier := state.get("ended_carrier")) is not None:
                # Returning prepared files may not turn a held terminal into an unbound bus frame.
                meta[HELD_WORDS] = _HeldWords(ended_carrier, state["attempt"], deque([event]))
                return  # the same ticket lane returns it to its exact row
        try:
            _pool().get_event_q().put(event)
        except Exception:
            with q._queue_lock:
                state["event_sent"] = False
            raise
        if terminal and worker is not None and not worker.proc.is_alive():
            # Only the captured dead process can be replaced; a newer pool is
            # never touched by completion of an old file job.
            _reaper()._respawn_after_reap(q, _pool(), int(worker_id), expected_worker=worker)
    except Exception:
        log.warning("Terminal file recovery failed for %s", task_id, exc_info=True)
    finally:
        with q._queue_lock:
            state["in_flight"] = False
