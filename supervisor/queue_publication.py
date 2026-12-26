"""Writes the queue of tasks to state/queue_snapshot.json, state/queue_dispatch.json and state/queue.alive.

Every queue transition marks the publication dirty under Q (``persist_queue_snapshot``: one revision bump,
no bytes). ONE publisher, the supervisor tick (``publish_queue_changes``), captures the rows under Q when the
revision moved and serializes and writes them outside Q, one writer at a time, only from a process that
initialized the queue. The capture copies containers only (``_frozen``), so the owner's text is never copied
under the lock. A large value that appears in more than one place is published once, by content address
(``$shared``); ``queue_observation.load_queue_document`` expands it, so every reader still sees whole rows.

Two documents. The snapshot is certified by ``queue.alive``: the old certificate is revoked, the snapshot
lands (fsync, rename), the new certificate names its generation (no fsync). ``queue.alive`` also carries the
heartbeats and the pool's counts and is rewritten only when one of them or the snapshot's generation changed,
or its stamp aged past ``QUEUE_ALIVE_REFRESH_SEC``. The dispatch projection (``queue_dispatch.json``, the
money paths' fence) certifies itself: an atomic replacement under its own generation, so admission to a paid
call never waits for the snapshot. A tightening may land before the snapshot; a relaxation lands only after
the durable snapshot and its stamp; a mixed change first publishes the intersection of old and new
permissions. A failed replacement leaves the preceding fence readable and forces the next capture to rewrite.

Durability before an effect is an explicit barrier (``publish_queue_snapshot``), used only where a caller acts
on the publication, outside Q. The tick's own writes leave the supervisor thread: one publisher thread
(``start_queue_writer`` / ``stop_queue_writer``) holds the newest capture only, so a slow disk never queues a
backlog; the tick reports each completed write failure once, and after ``LOOP_CRASH_LIMIT`` consecutive
failures answers False until a write lands. While the boot still owes its late decision on saved pause
envelopes (their index was unreadable), the tick answers None and a barrier False: no publication replaces
the saved queue before that decision. A saved queue no restore of this process has decided (unreadable, newer,
damaged under an Emergency Stop or not yet copied aside, or failing to apply: #5136) is kept the same way, tick
and barrier answering None. A process with no live tick publisher (startup, shutdown, tests)
publishes synchronously from every mark. A process-ending door (``pre_restart_exit``; the shutdown kill as
``server_shutdown``) publishes embedded rows without the shared table, so an older body restores after a
rollback; an export in another form never counts as that door's publication.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
import uuid
from typing import Any, Dict, Optional, Tuple

from ouroboros.contracts.schema_versions import SCHEMA_VERSION_KEY
from ouroboros.delegate_restart_records import receiver_revoked
from ouroboros.project_admission import carried_basis
from ouroboros.queue_observation import POOL_COUNT_KEYS as _POOL_COUNT_KEYS, QUEUE_ALIVE_FRESH_SEC, SHARED_KEY, shared_value_slots
from ouroboros.shared_values import TOKEN_PATTERN, token, token_digest
from ouroboros.subagents import subagent_intent_fields
from ouroboros.utils import machine_json, read_json_dict, utc_now_iso, write_text_atomic
from supervisor.event_observation import PROGRESS_ANCESTORS_FIELD
from supervisor.queue_snapshot import (QUEUE_SNAPSHOT_SCHEMA_VERSION, RESTORE_PUBLICATION, _PENDING_FIELDS,
                                       _keeps_saved_queue, retry_pausing_envelopes)
from supervisor.restart_returns import spend_queue_return
from supervisor.task_admission import ADMISSION_RECEIPT_HOLD
from supervisor.work_stop_migration import FORMAT_KEY, FORMAT_VERSION


def _queue():
    """The parent module, read at call time (the D18/D33 handle: ``init`` rebinds its names)."""
    from supervisor import queue

    return queue


log = logging.getLogger(__name__)

#: ``queue.alive`` is refreshed inside the readers' freshness bound (``task_status``), without fsync.
QUEUE_ALIVE_REFRESH_SEC = QUEUE_ALIVE_FRESH_SEC / 4
#: A task value at least this long (a string's characters, a container's JSON text) may be shared by its address.
SHARED_MIN_LENGTH = 1024
#: ``shared_values.TOKEN_PATTERN`` as text: a reference as ``machine_json`` spells it in a skeleton's text.
_TOKEN_TEXT = re.compile(TOKEN_PATTERN.pattern.decode("ascii"))
#: Publications that always open a new generation, whatever the bytes.
_FORCED_REASONS = frozenset({"startup", "pre_restart_exit", "server_shutdown"})
#: The process-ending doors: their publication embeds every row whole, without the shared table,
#: so an older body restores it after a rollback (the restart exit; the shutdown kill of every door).
_EXPORT_REASONS = frozenset({"pre_restart_exit", "server_shutdown"})
#: A restored probe's own publication.
_LOCATED_REASON = "legacy_park_receipt_located"
#: Late writers. Once an export was taken while the process is ending (``_supervisor_stop``, set first by the teardown,
#: a signal or a fault; or ``_restart_requested``, set once a restart's preparation succeeded), a late one keeps that
#: export's form: a restored probe's (a writer still open because the loop outlived the teardown's bounded join) and a
#: durable admission's save or withdrawal (published outside Q, so it may land after an export taken meanwhile; it does
#: so from when a returning stop names its returns, ``queue.RETURNS_NAMED``, before that stop's own exports), as does
#: the mark of a host admission's row kept under Q, made after it (``queue.enqueue_with_admission_receipt``'s ``mark``).
#: Ordinary edits never do, nor do that preparation's own exports, taken by the running loop before either flag.
_ADMISSION_REASONS = frozenset({"agent_restart_admission", "agent_restart_admission_unconfirmed",
                                "update_description_requested", "deep_self_review_enqueued", "evolution_task_enqueued"})
_LATE_REASONS = frozenset({_LOCATED_REASON, *_ADMISSION_REASONS})
_ALIVE_NAME = "queue.alive"
_SNAPSHOT_NAME = "queue_snapshot.json"
_DISPATCH_NAME = "queue_dispatch.json"
#: The RUNNING-row facts a publication carries besides the task. The capture writes exactly these and
#: the tick's census watches exactly these, so a fact a worker report changes under Q without a mark
#: (a silence episode, the quota clock, an owner wait) is published by the next tick, and a fact added
#: here later is watched by construction (RV_MAIN M6).
_ROW_FACTS = ("attempt", "worker_id", "owner_wait", "started_at", "model_wait_quota_clock",
              "sleep_parked_at", "budget_paused_sec", "soft_sent")
#: Task facts a worker reports without a queue transition; every other task fact changes with a mark.
_REPORTED_TASK_FACTS = ("model_waits", "focus")

# Captures take sequence numbers under Q. published_seq includes failed barriers: an older capture
# must never resurrect their permissions. published and census describe successful writes only.
# Failed writes require a complete rewrite. The tick accounts for each failure once. admission_gaps: the tokens of
# open durable admissions (``queue.DURABLE_ADMISSIONS``) whose row some capture left out (``admission_saved``).
_STATE: Dict[str, Any] = {"revision": 0, "published": 0, "reason": "", "kept": None, "census": None,
                          "park_confirmations": (0, []), "admission_holds": (), "admission_gaps": set(),
                          "park_activity": {}, "park_activity_captured": set(),
                          "process_export": False, "capture_seq": 0, "published_seq": 0, "write_failed": False,
                          "failed_writes": 0, "failures_answered": 0, "failed_streak": 0,
                          "alive_heartbeats": None, "alive_pool": None, "alive_written_at": 0.0, "waits": {}}
#: Consecutive failed writes after which the tick answers False on every tick until a write lands: the supervisor
#: loop's own ending rule (``server._run_supervisor`` dies after three consecutive crashes), so a disk that fails
#: every write slowly ends the loop as one that fails fast does, instead of resetting the loop's count on each tick
#: a retry spends on the disk.
LOOP_CRASH_LIMIT = 3
_PUBLISHER: Optional[threading.Thread] = None
_PUBLISH_LOCK = threading.Lock()


class _TickWriter:
    """The tick's newest capture or refresh. Drain waits for offered work; reset rejects the old writer."""

    def __init__(self) -> None:
        self.thread: Optional[threading.Thread] = None
        self.wake = threading.Condition()
        self.capture: Optional[Dict[str, Any]] = None  # the newest capture not taken yet
        self.refresh: Optional[tuple] = None  # (pool, measured_after) of the newest quiet tick, to certify
        self.syncs: list = []
        self.closed = False

    def start(self) -> None:
        with self.wake:
            if self.closed or (self.thread is not None and self.thread.is_alive()):
                return
            self.thread = threading.Thread(target=self._run, name="queue-publisher", daemon=True)
            self.thread.start()

    def alive(self) -> bool:
        thread = self.thread
        return thread is not None and thread.is_alive() and not self.closed

    def offer(self, capture: Dict[str, Any]) -> None:
        with self.wake:
            self.capture = capture  # a capture not taken yet is superseded: the newest state is what lands
            self.wake.notify()

    def ask_refresh(self, pool: Dict[str, Any], measured_after: int) -> None:
        with self.wake:
            self.refresh = (pool, measured_after)
            self.wake.notify()

    def drain(self, timeout: float) -> bool:
        if not self.alive():
            return True
        done = threading.Event()
        with self.wake:
            self.syncs.append(done)
            self.wake.notify()
        return done.wait(timeout)

    def stop(self, timeout: float = 5.0) -> None:
        """End the thread once it wrote what it holds (``reset`` rebinds the module's writer first, so an ended
        generation's capture is refused by ``_publish`` instead)."""
        with self.wake:
            self.closed = True
            self.wake.notify_all()
        thread = self.thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)

    def _run(self) -> None:
        journal = None  # retain the scanned live prefix across retries, not across writer generations
        while True:
            with self.wake:
                while not (self.closed or self.capture is not None or self.refresh is not None or self.syncs):
                    self.wake.wait()
                capture, refresh, syncs = self.capture, self.refresh, self.syncs
                self.capture, self.refresh, self.syncs = None, None, []
                if capture is None and refresh is None and self.closed:  # stopped: what it still held was written first
                    for done in syncs:
                        done.set()
                    return
            try:
                if capture is not None:
                    _publish(capture, writer=self)
                elif refresh is not None:
                    _refresh_alive(*refresh)
                if self is _WRITER and not _STATE["write_failed"]:
                    # A barrier may have published ahead of this tick. Retry only
                    # the receipts of the latest certified snapshot, outside Q.
                    from supervisor.park_confirmation import (
                        ParkJournal, finish_exact_park, pending_membership, retry_park_activity,
                    )
                    revision, receipts = _STATE["park_confirmations"]
                    if not (receipts or pending_park_activity()):
                        journal = None  # a quiet tick takes Q once
                    else:
                        journal = journal or ParkJournal()
                        retry_park_activity(_queue(), journal)
                        contains = pending_membership(_queue())
                        remaining = []
                        for entry in receipts:
                            if self is not _WRITER:
                                break
                            try:
                                if finish_exact_park(_queue(), *entry, persisted=True, revision=revision,
                                                     pending_members=contains, journal=journal):
                                    continue
                            except Exception:
                                log.warning("Could not finish the park of %s", entry[0].get("id"), exc_info=True)
                            remaining.append(entry)
                        receipts[:] = remaining
                        if not receipts and not pending_park_activity():
                            journal = None
            except Exception:
                log.warning("queue publisher thread: the write failed", exc_info=True)
            for done in syncs:
                done.set()


_WRITER = _TickWriter()


def reset() -> None:
    """A new queue generation (``queue.init``): nothing marked, nothing published, no tick publisher, no writer."""
    global _PUBLISHER, _WRITER
    _STATE.update(revision=0, published=0, reason="", kept=None, census=None, park_confirmations=(0, []),
                  admission_holds=(), admission_gaps=set(), park_activity={}, park_activity_captured=set(),
                  capture_seq=0, published_seq=0, write_failed=False, failed_writes=0, failures_answered=0, failed_streak=0,
                  process_export=False, alive_heartbeats=None, alive_pool=None, alive_written_at=0.0, waits={})
    _PUBLISHER = None
    ended, _WRITER = _WRITER, _TickWriter()  # rebound first: a capture of the ended generation is refused by identity
    ended.stop()


def start_queue_writer() -> None:
    """The server's loop, after ``tick_publisher_started``: the tick's captures are written on this daemon thread."""
    _WRITER.start()


def stop_queue_writer(timeout: float = 5.0) -> None:
    """The loop's every exit: the writer ends with the tick that fed it (the doors after it publish synchronously)."""
    _WRITER.stop(timeout)


def writer_alive() -> bool:
    return _WRITER.alive()


def drain_writer(timeout: float = 5.0) -> bool:
    """Wait until everything offered to the writer before this call was written (or failed); True when it drained
    in time, True at once without a writer."""
    return _WRITER.drain(timeout)


def tick_publisher_started() -> None:
    """The calling thread (the supervisor loop) publishes marks on its tick while it lives."""
    global _PUBLISHER
    _PUBLISHER = threading.current_thread()


def tick_publisher_alive(publisher: threading.Thread | None = None) -> bool:
    current = _PUBLISHER
    return current is not None and (publisher is None or current is publisher) and current.is_alive()


def queue_revision() -> int:
    return _STATE["revision"]


def mark_dirty_locked(reason: str) -> None:
    """Record a memory transition while Q is held, including at a synchronous publication door."""
    _STATE["revision"] += 1
    _STATE["reason"] = reason


class _ParkActivityReceipt(dict):
    """Process-local attempt state is not part of the JSON carried across Restart."""

    __slots__ = ("attempted", "needs_rollback_check")


def stage_park_activity(event, not_before, *, ticket=None):
    """Under Q: a handoff captures outstanding delivery; a still-live card can restage the same event."""
    pending = _STATE["park_activity"]
    key = event["event_id"]
    if key not in pending:
        previous = ticket.activity if ticket is not None else None
        receipt = _ParkActivityReceipt(event=_frozen(event), not_before=not_before)
        receipt.attempted = previous is not None and previous["event"]["event_id"] == key and previous.attempted
        receipt.needs_rollback_check = False
        pending[key] = receipt
    receipt = pending[key]
    if ticket is not None:
        ticket.activity = receipt
    return receipt


def withdraw_park_activity(receipt):
    """Under Q, in the hold that staged it: an undone grant takes back the supersession it staged; no sender read
    it, and a failed barrier's copy is forgotten with it."""
    key = receipt["event"]["event_id"]
    if _STATE["park_activity"].get(key) is receipt:
        del _STATE["park_activity"][key]
        _STATE["park_activity_captured"].discard(key)


def park_certified(task, ticket):
    """Under Q: a written capture carried this very ticket on this very task. A ParkTicket keeps the fact after it
    leaves its task; a write of a later capture that no longer held it certifies nothing for it."""
    return getattr(ticket, "certified", False) or any(
        item is task and held is ticket for item, _marker, held in _STATE["park_confirmations"][1])


def admission_saved(task, token):
    """Under Q: the capture written last carried this very row under this very admission hold, its own barrier's
    capture or a later one that overtook it; no write failed since (the bundle on disk is unknown then); and no capture
    taken while that admission was open left the row out (``admission_gaps``, recorded by ``_capture``). Invariant for
    a capture still hanging: ``_publish`` never lands a capture older than one already landed, so only a later capture
    can still replace the bundle, and each of those carries the row too. A True barrier proves that a write landed,
    never that this row was in it (``queue.enqueue_with_admission_receipt``)."""
    held = _STATE["admission_holds"]
    return (not _STATE["write_failed"] and token not in _STATE["admission_gaps"]
            and any(item is task and hold == token for item, hold in held))


def current_park_activity(event_id):
    with _queue()._queue_lock:
        return _STATE["park_activity"].get(event_id)


def pending_park_activity():
    with _queue()._queue_lock:
        return list(_STATE["park_activity"].values())


def retain_park_activity(receipt):
    """An actual append failure needs publication even if no handoff occurs."""
    with _queue()._queue_lock:
        key = receipt["event"]["event_id"]
        if _STATE["park_activity"].get(key) is receipt and key not in _STATE["park_activity_captured"]:
            mark_dirty_locked("park_activity_pending")


def complete_park_activity(receipt):
    with _queue()._queue_lock:
        pending = _STATE["park_activity"]
        key = receipt["event"]["event_id"]
        if pending.get(key) is receipt:
            del pending[key]
            captured = _STATE["park_activity_captured"]
            if key in captured:
                captured.remove(key)
                mark_dirty_locked("park_activity_appended")  # forget even a still-in-flight snapshot copy


def restore_park_activity(saved):
    """Restore diagnostic debt even for a settled task. It never becomes a task or a grant. A failed Resume barrier
    can have written its supersession notice before a later write failed. Read off Q: confirmed rollback drops the
    notice; an unreadable row leaves the receipt owed, but not ready to send. True when the debt this process holds
    or must republish changed."""
    if not isinstance(saved, list):
        return False
    from supervisor.park_confirmation import _PARK_TYPES, rolled_back_supersession

    kept, dropped = [], False
    for receipt in saved:
        event = receipt.get("event") if isinstance(receipt, dict) else None
        if (isinstance(event, dict) and isinstance(event.get("type"), str) and event["type"] in _PARK_TYPES
                and all(isinstance(event.get(key), str) and event[key] for key in ("event_id", "task_id", "pause_id"))):
            rolled_back = rolled_back_supersession(_queue().DRIVE_ROOT, event)
            if rolled_back:
                log.info("Saved park notice %s dropped: its Resume was rolled back", event["event_id"])
                dropped = True
                continue
            bound = receipt.get("not_before")
            kept.append((event, bound if isinstance(bound, str) else "", rolled_back is None))
    with _queue()._queue_lock:
        for event, bound, needs_check in kept:
            stage_park_activity(event, bound).needs_rollback_check = needs_check
            _STATE["park_activity_captured"].add(event["event_id"])
    return bool(kept) or dropped


def persist_queue_snapshot(reason: str = "") -> Optional[bool]:
    """Mark a transition. A live tick returns None and publishes later. Without it, publish now.
    True means durable, False means the write failed, None also covers a queue outside our custody.
    Callers needing durability use publish_queue_snapshot."""
    if not _queue().INITIALIZED:  # a boot without a provider: state initialization reads a snapshot as history (#2412)
        log.info("Queue snapshot not published (reason=%s): no supervisor queue in this process", reason)
        return None
    with _queue()._queue_lock:
        mark_dirty_locked(reason)
    if tick_publisher_alive():
        return None
    return _publish_now(reason)


def barrier_of(ctx: Any):
    """The publication barrier a handler reaches through its context: the context's own
    ``publish_queue_snapshot`` (the server's event context), else whatever stands in for its mark
    there (a test context's stub stands in for the barrier too), else None: the caller decides
    what an absent persister means for its effect."""
    return getattr(ctx, "publish_queue_snapshot", None) or getattr(ctx, "persist_queue_snapshot", None)


def publish_queue_snapshot(reason: str = "") -> Optional[bool]:
    """Return True after publication, False on failure, None when the saved queue must be kept.
    Without a tick, the queue's synchronous mark implements this barrier."""
    if not tick_publisher_alive():
        return _queue().persist_queue_snapshot(reason=reason)
    return _publish_now(reason)


def _publish_now(reason: str) -> Optional[bool]:
    if not _queue().INITIALIZED:
        log.info("Queue snapshot not published (reason=%s): no supervisor queue in this process", reason)
        return None
    if not retry_pausing_envelopes(_queue()):
        return False
    while True:
        with _queue()._queue_lock:
            _STATE["revision"] += 1
            capture = _capture(reason)
        if capture is None:
            return None
        result = _publish(capture)
        if not result and capture["receiver_revoked"] != receiver_revoked():
            continue  # Restore changed its grant while this document was materialized; capture the holds
        if result or not capture["forced"] or _STATE["published_seq"] <= capture["seq"]:
            return result


def publish_queue_changes() -> Optional[bool]:
    """Publish a new revision or census, otherwise refresh liveness. A kept queue returns None.
    The async tick reports each completed write failure once. After LOOP_CRASH_LIMIT consecutive
    failures every tick returns False until a write succeeds, even while a retry is on disk."""
    if not _queue().INITIALIZED:
        return None
    if not retry_pausing_envelopes(_queue()):
        return None
    with _queue()._queue_lock:
        if _kept_by_memo():
            return None  # the saved queue is still kept: decided once, not copied or counted again
        waits = note_lane_waits()
        # One pool reading for capture and refresh. Worker-reported facts can move without a revision.
        pool, measured_after = _pool_counts(), _STATE["capture_seq"]
        census = _census(pool)
        moved = (_STATE["revision"] != _STATE["published"] or census != _STATE["census"] or _STATE["write_failed"])
        capture = _capture(_STATE["reason"] or "main_loop", census=census, pool=pool, waits=waits) if moved else None
    if not _WRITER.alive():
        # Written where the tick stands: the outcome answers for this tick's own write, so every failure so
        # far is answered with it.
        outcome = (_refresh_alive(pool, measured_after) if not moved
                   else None if capture is None else _publish(capture))
        _STATE["failures_answered"] = _STATE["failed_writes"]
        return outcome
    if capture is not None:
        _WRITER.offer(capture)
    elif not moved and _queue().QUEUE_PUBLICATION is not None:
        _WRITER.ask_refresh(pool, measured_after)
    else:
        return None  # kept, or nothing of this process certified yet
    failed, answered = _STATE["failed_writes"], _STATE["failures_answered"]
    _STATE["failures_answered"] = failed
    return failed == answered and _STATE["failed_streak"] < LOOP_CRASH_LIMIT


def note_lane_waits() -> Dict[str, Dict[str, Any]]:
    """Under Q: who keeps each queued row's lane now (``dispatch_choice.lane_waits``), for the tick and the status
    census alike. Its holders change without a queue transition (a claim, a moved row's folder read, the chooser's
    own refresh), so when the waits differ from the ones last captured or read the revision moves and both
    publications follow; a pending transition keeps its reason (a forced or export capture stays one),
    ``lane_wait`` names it only when nothing else is pending."""
    from supervisor.dispatch_choice import lane_waits

    waits = lane_waits()
    if waits != _STATE["waits"]:
        if _STATE["revision"] == _STATE["published"]:
            _STATE["reason"] = "lane_wait"
        _STATE["revision"] += 1
        _STATE["waits"] = waits
    return waits


def _saved_ticket(task: Dict[str, Any], ticket: Any) -> Dict[str, Any]:
    """A park ticket as a snapshot keeps it: the source string every reader knows and, beside it, the grant its
    Activity event names, which recovery keeps as that event's identity (an older reader ignores the field)."""
    if isinstance(ticket, dict):
        source, grant = ticket.get("source"), ticket.get("grant_id")
    else:
        source, grant = ticket, task.get("_park_confirmation_grant")
    return {"_park_confirmation": source,
            **({"_park_confirmation_grant": grant} if source and isinstance(grant, str) else {})}


def _frozen(value: Any) -> Any:
    """A copy of the containers; strings, numbers and None are shared (immutable)."""
    if isinstance(value, dict):
        return {key: _frozen(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_frozen(item) for item in value]
    return value


def _row_facts(meta: Dict[str, Any]) -> Dict[str, Any]:
    """The published facts of one RUNNING row besides its task, as the capture writes them.

    A dated silence episode rides the row as a fact for its readers; ordinary progress
    rotates nothing.
    """
    facts = {key: meta.get(key) for key in _ROW_FACTS}
    facts.update(started_at=float(meta.get("started_at") or 0.0),
                 budget_paused_sec=float(meta.get("budget_paused_sec") or 0.0), soft_sent=bool(meta.get("soft_sent")))
    silence = meta.get("silence_attention")
    if silence:
        facts["silence_attention"] = silence
    return facts


def _census(pool: Optional[Dict[str, Any]] = None) -> str:
    """Under Q: one small identity of what the rows publish without a transition, and of the pool facts a reader
    decides on from the document (``_pool_census`` of the tick's measurement, else of one taken here; the counts
    ride the certificate)."""
    rows = []
    for task_id, meta in _queue().RUNNING.items():
        if isinstance(meta, dict):
            task = meta.get("task") if isinstance(meta.get("task"), dict) else {}
            reported = {key: task.get(key) for key in _REPORTED_TASK_FACTS}
            # A resolved wait is history the row keeps for its readers; only a wait that waits is a live fact.
            waits = reported.get("model_waits")
            if isinstance(waits, dict):
                reported["model_waits"] = {wid: row for wid, row in waits.items()
                                           if isinstance(row, dict) and row.get("state") == "waiting"}
            rows.append((task_id, _row_facts(meta), reported))
    return machine_json([rows, _pool_census(_pool_counts() if pool is None else pool)])


def _custody_key() -> tuple:
    """Under Q: what the kept decision depends on (the revision, and whether a restore owns or left the saved queue)."""
    from supervisor.queue_snapshot import _RESTORE_FAILED, _RESTORED, _RESTORING

    key = str(_queue().QUEUE_SNAPSHOT_PATH.absolute())
    return (_STATE["revision"], key in _RESTORED, _RESTORING.get(key), _RESTORE_FAILED.get(key))


def _kept_by_memo() -> bool:
    """Under Q: the saved queue was decided kept at this same custody, so nothing is copied or counted."""
    return _STATE["kept"] is not None and _STATE["kept"] == _custody_key()


def saved_queue_blocks_absence() -> bool:
    """Off Q: the live maps cannot prove absence while saved work can still return."""
    from supervisor.queue_snapshot import saved_queue_decision, saved_return_unconfirmed, snapshot_names_work

    q = _queue()
    if saved_queue_decision() is True or saved_return_unconfirmed(q.DRIVE_ROOT):
        return True
    # Restore decides the live maps before its publication. A failed first write can leave the old rows on disk.
    path, published = q.QUEUE_SNAPSHOT_PATH, q.QUEUE_PUBLICATION
    return (published is None or published[0] != path or _STATE["write_failed"]) and snapshot_names_work(path, require_readable=True)


def _capture(reason: str, *, census: Optional[str] = None, pool: Optional[Dict[str, Any]] = None,
             waits: Optional[Dict[str, Dict[str, Any]]] = None) -> Optional[Dict[str, Any]]:
    """Under Q: the thin rows and queue facts of this revision; None when the saved queue is kept. ``pool``,
    ``census`` and ``waits`` are the tick's (one measurement); a barrier's capture measures them here, once, and
    records the waits it captured so the next tick does not mark them again."""
    if _kept_by_memo():
        return None
    pool = _pool_counts() if pool is None else pool
    census = _census(pool) if census is None else census
    _STATE["capture_seq"] += 1
    pending_items = list(_queue().PENDING)
    running_items = [(task_id, meta if isinstance(meta, dict) else {}) for task_id, meta in _queue().RUNNING.items()]
    acceptance_fences = [_frozen(row) for row in _queue().ACCEPTANCE_FENCES.values()]
    budget_root_fences = [_frozen(row) for row in _queue().BUDGET_ROOT_FENCES.values()]
    if _keeps_saved_queue(_queue().QUEUE_SNAPSHOT_PATH, pending_items, running_items,
                          acceptance_fences, budget_root_fences, receipts=True):
        log.info("Queue snapshot kept (reason=%s): this process has not taken the saved queue into custody", reason)
        _STATE["kept"] = _custody_key()
        return None
    from ouroboros.project_lease import without_folder_observations
    from supervisor.dispatch_choice import lane_waits

    waits = lane_waits() if waits is None else waits  # beside the row (who keeps its lane now), never in its task
    _STATE["waits"] = waits
    pending_rows, park_confirmations = [], []
    admission_holds = tuple((t, t[ADMISSION_RECEIPT_HOLD]) for t in pending_items if t.get(ADMISSION_RECEIPT_HOLD))
    with _queue()._DURABLE_SETTLED:  # Q, then the admissions' own condition, as close_durable_admissions takes them
        open_admissions = set(_queue().DURABLE_ADMISSIONS)
    carried = {hold for t, hold in admission_holds if not t.get("_terminalization_retry")}  # the decision's own row
    _STATE["admission_gaps"] = (_STATE["admission_gaps"] & open_admissions) | (open_admissions - carried)
    for t in pending_items:
        ticket = t.get("_park_confirmation")
        if isinstance(ticket, (str, dict)) and ticket and isinstance(t.get("_budget_pause"), dict):
            park_confirmations.append((t, t["_budget_pause"], ticket))
        pending_rows.append({
            "id": t.get("id"), "type": t.get("type"), "priority": t.get("priority"),
            "attempt": t.get("_attempt"), "queued_at": t.get("queued_at"),
            "queue_seq": t.get("_queue_seq"),
            "task": _frozen({**{key: t.get(key) for key in _PENDING_FIELDS},
                             # In-process receipt metadata never changes the saved queue format.
                             **_saved_ticket(t, ticket),
                             **subagent_intent_fields(t), **carried_basis(t),
                             **{key: t[key] for key in ('admitted_dispatch', '_project_scope_none', '_working_recovery', '_seed_return', '_worker_crashes',
                                                        # #939: the execution budget and its carried clock offset travel with the row.
                                                        'execution_timeout_sec', '_execution_consumed_sec', '_execution_handoff_sec',
                                                        '_execution_owner', PROGRESS_ANCESTORS_FIELD,  # carrier and admitted order
                                                        '_archive_refusal_unsaid', '_room_made', '_opening_claim',  # restart_retention, held_notes
                                                        ) if key in t}}),
            **({"lane_wait": waits[str(t.get("id") or "")]} if str(t.get("id") or "") in waits else {}),
        })
    running_rows = []
    for task_id, meta in running_items:
        task = meta.get("task") if isinstance(meta.get("task"), dict) else {}
        running_rows.append({"id": task_id, "type": task.get("type"), "priority": task.get("priority"),
                             **_frozen(_row_facts(meta)), "task": _frozen(without_folder_observations(task))})
    from ouroboros.server_restart import _AGENT_RESTART_REPLY, agent_restart_snapshot

    _STATE["park_activity_captured"].update(_STATE["park_activity"])
    if reason in _EXPORT_REASONS:
        from ouroboros.server_process import _restart_requested, _supervisor_stop

        if _supervisor_stop.is_set() or _restart_requested.is_set():  # the process is ending, its writer open or not
            _STATE["process_export"] = True
    return {
        "revision": _STATE["revision"], "seq": _STATE["capture_seq"], "census": census,
        "reason": reason, "rollback_readable": reason in _EXPORT_REASONS or reason in _LATE_REASONS and (
            _STATE["process_export"] or reason in _ADMISSION_REASONS and bool(_queue().RETURNS_NAMED)),
        "forced": reason in _FORCED_REASONS,
        "pending": pending_rows, "running": running_rows, "park_confirmations": park_confirmations,
        "admission_holds": admission_holds, "park_activity": list(_STATE["park_activity"].values()),
        "restore_publication": _queue().PRIOR_DIRECT_ROOTS.get(RESTORE_PUBLICATION),
        "receiver_revoked": receiver_revoked(),
        "acceptance_fences": acceptance_fences, "budget_root_fences": budget_root_fences,
        "pool": pool,
        "restart_intent": agent_restart_snapshot(), "restart_reply": dict(_AGENT_RESTART_REPLY),
        "heartbeats": {tid: meta.get("last_heartbeat_at") for tid, meta in running_items},
    }


def _pool_counts() -> Dict[str, Any]:
    """The pool's published facts, measured by ``worker_pool_lifecycle.pool_slot_counts`` (its docstring names
    each count) from the ACTUAL pool, plus the last reading of the machine's memory (``memory_admission``:
    ``pool_admission.facts``, dated by its own ``read_at``). A slot mid-reap is not
    assignable, so no reader is told of a free slot that is not. A failed measurement publishes
    ``pool_observation_status: "unknown"`` with null counts: never zeros, which would read as an empty pool."""
    try:
        from supervisor import pool_admission, workers as _workers_mod
        from supervisor.worker_pool_lifecycle import pool_slot_counts

        counts = pool_slot_counts(_workers_mod.WORKERS)
        disabled = _workers_mod._worker_pool_execution_state()["disabled_reason"]
        # Absence is counted above, not an explicit disablement.
        counts["worker_pool_disabled_reason"] = "" if disabled == "no_workers" else disabled
        counts["pool_observation_status"] = "observed"
        counts["memory_admission"] = pool_admission.facts()
        return counts
    except Exception:
        log.debug("Worker pool facts unavailable; published as unknown", exc_info=True)  # every tick: no warning flood
        return {**dict.fromkeys(_POOL_COUNT_KEYS), "worker_pool_disabled_reason": "unknown",
                "pool_observation_status": "unknown", "pool_observation_error": "introspection_failed"}


def _pool_census(counts: Dict[str, Any]) -> Dict[str, Any]:
    """The pool facts a reader decides on from the document itself: the disablement and its reason, whether any
    process is started (``model_detach.pool_available``), and whether starts are admitted and why (the verdict, not
    the reading's bytes); a failed measurement is its own shape. The counts change with every boot, retirement and
    reap while no row changes; they reach readers on the certificate (``_certify``,
    ``queue_observation.load_queue_document``), so such a change rewrites ``queue.alive`` and not the document,
    which keeps the counts of its own write."""
    if counts.get("pool_observation_status") != "observed":
        return counts
    memory = counts.get("memory_admission") or {}
    return {"worker_pool_disabled_reason": counts["worker_pool_disabled_reason"],
            "started": counts["worker_total"] + counts["lane_carrier_total"] > 0,
            "memory_admission": (bool(memory.get("starts_admitted")), memory.get("reason", ""))}


def _certified_pool(counts: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The counts ``queue.alive`` carries (``_POOL_COUNT_KEYS``, the reader's ``POOL_COUNT_KEYS``); None for a
    failed measurement, whose readers keep the document's own counts."""
    if counts.get("pool_observation_status") != "observed":
        return None
    return {key: counts.get(key) for key in _POOL_COUNT_KEYS}


def _documents(capture: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    """Outside Q: the two documents of this capture and their texts; task values interned unless rollback-readable."""
    from ouroboros.budget_pause import BUDGET_HOLD_KEY

    payload = {
        SCHEMA_VERSION_KEY: QUEUE_SNAPSHOT_SCHEMA_VERSION,
        # Embedded rows are the shape format 1 named; an older body treats only 1 as current and would
        # otherwise run its legacy conversion over this export (RV_MAIN, queue publication minor).
        FORMAT_KEY: 1 if capture["rollback_readable"] else FORMAT_VERSION,
        "pending_count": len(capture["pending"]), "running_count": len(capture["running"]),
        **capture["pool"],
        "acceptance_fences": capture["acceptance_fences"],
        "budget_root_fences": capture["budget_root_fences"],
        "pending": capture["pending"], "running": capture["running"],
        **({"park_activity": capture["park_activity"]} if capture.get("park_activity") else {}),
        "restart_intent": capture["restart_intent"], "restart_reply": capture["restart_reply"],
    }
    fenced = {str(row.get("root_task_id") or "") for row in capture["budget_root_fences"]}
    members = {}
    for task in [row["task"] for row in capture["pending"]] + [row["task"] for row in capture["running"]]:
        if str(task.get("root_task_id") or task.get("id") or "") in fenced:
            # Rows carry every _PENDING_FIELDS key (None when unset); a member names only what is set, as the
            # live tasks did: readers ask ``key in member`` (``queue_transitions`` reads ``_working_recovery`` so).
            member = {key: task[key] for key in ("id", "_budget_pause", "_continuation_prepared")
                      if task.get(key) is not None}
            for key, fields in ((BUDGET_HOLD_KEY, ("reason", "release")),
                                ("_owner_wait_resume", ("refusal",)), ("_working_recovery", ("refusal",)),
                                ("_resume_selection", ("fence_id", "refusal")),
                                ("_budget_pause_resume", ("pause_id", "grant_id", "authority", "root_fence_id", "selected_by", "selection_door", "root_grant_id", "root_resume_generation"))):
                if task.get(key) is not None:
                    value = task[key]
                    member[key] = {k: value[k] for k in fields if k in value} if isinstance(value, dict) else value
            members[str(task.get("id") or "")] = member
    dispatch = {"budget_root_fences": capture["budget_root_fences"], "members": members}
    snapshot = machine_json(payload) if capture["rollback_readable"] else _share_replicated(payload)
    return ({_SNAPSHOT_NAME: payload, "queue_dispatch.json": dispatch},
            {_SNAPSHOT_NAME: snapshot, "queue_dispatch.json": machine_json(dispatch)})


def _share_replicated(payload: Dict[str, Any]) -> str:
    """Replace every large task value that appears more than once (top level and one level inside
    ``metadata``) by its address, set the table of those values, and return the document's text. A
    value published once stays where it is: only replication is waste, and a raw reader still sees
    singletons inline. The rows are this publication's own frozen capture (``_frozen``: no container reached
    twice), so they are rewritten in place.

    Each place's value is encoded once: that text says whether it is large and whether it repeats (one
    text is kept per distinct value), its address is the sha256 of that text, and the document's text is
    the skeleton's (a placeholder for each value published once and for each table entry; a repeated
    value's places hold its token) with the texts spliced in, so neither a row nor the table is encoded
    again (``machine_json`` is compositional, as ``shared_values`` relies on). A splice that does not
    place every placeholder exactly once falls back to encoding the document whole.
    """
    kept: Dict[str, str] = {}  # one text per distinct value: a repeat's own copy is dropped at once
    counts: Dict[str, int] = {}  # text -> its places
    places = []  # (container, key, value, text) of every large value, in document order

    for container, key, value in shared_value_slots(payload):
        if token_digest(value):  # also when the digest matches something this write would share
            payload[FORMAT_KEY] = 1
            return machine_json(payload)  # nothing rewritten yet; embedded rows have no reference grammar
        if (text := _large_text(value)) is not None:
            text = kept.setdefault(text, text)
            counts[text] = counts.get(text, 0) + 1
            places.append((container, key, value, text))

    prefix, holes = uuid.uuid4().hex, {}  # placeholder address (this publication's own) -> the text it stands for

    def hole(text: str) -> Dict[str, str]:
        address = f"{prefix}{len(holes):032x}"
        holes[address] = text
        return token(address)

    addresses: Dict[str, str] = {}  # text -> its address
    shared: Dict[str, Any] = {}  # address -> the first value with that text
    table: Dict[str, Any] = {}  # address -> the placeholder of that text
    for container, key, value, text in places:
        if counts[text] == 1:
            container[key] = hole(text)
            continue
        if text not in addresses:
            digest = addresses[text] = hashlib.sha256(text.encode("utf-8")).hexdigest()
            shared[digest], table[digest] = value, hole(text)
        container[key] = token(addresses[text])
    payload[SHARED_KEY] = table
    skeleton = machine_json(payload)
    payload[SHARED_KEY] = shared
    for container, key, value, text in places:
        if counts[text] == 1:
            container[key] = value
    pieces, position, placed = [], 0, set()
    for match in _TOKEN_TEXT.finditer(skeleton):
        text = holes.get(match.group(1))
        if text is not None:
            if match.group(1) in placed:  # a placeholder seen twice: stray data or a shared container
                return machine_json(payload)
            pieces += (skeleton[position:match.start()], text)
            position = match.end()
            placed.add(match.group(1))
    pieces.append(skeleton[position:])
    return "".join(pieces) if len(placed) == len(holes) else machine_json(payload)


def _large_text(value: Any) -> Optional[str]:
    """The text of a value large enough to share (a string of at least ``SHARED_MIN_LENGTH`` characters, a
    non-empty dict or list whose text is at least that long), else None."""
    if isinstance(value, str):
        return machine_json(value) if len(value) >= SHARED_MIN_LENGTH else None
    if isinstance(value, (dict, list)) and value:
        text = machine_json(value)
        return text if len(text) >= SHARED_MIN_LENGTH else None
    return None


def _stamped(document: Dict[str, Any], text: str, generation: str, reason: str) -> str:
    """The written text: ``document`` (whose text is ``text``) with its generation, time and reason after its
    own keys, appended to that text instead of encoding the document again."""
    stamp = {"generation": generation, "ts": utc_now_iso(), "reason": reason}
    if not document or stamp.keys() & document.keys():
        return machine_json({**document, **stamp})
    return f"{text[:-1]},{machine_json(stamp)[1:]}"


def _dispatch_restrictions(doc):
    """Monetary latches and the members selected under each. An absent latch admits the tree."""
    from ouroboros.budget_pause import budget_fence_selected

    members = doc["members"]
    return {row["root_task_id"]: (row, {tid: member for tid, member in members.items()
                                        if budget_fence_selected(member, row)})
            for row in doc["budget_root_fences"] if row.get("cause") != "owner_pause"
            and row.get("status") in {"active", "paused"}}


def _before_snapshot(old, new):
    """Only write early if permission actually shrinks. During a mixed change both sets of limits hold."""
    from ouroboros.queue_observation import valid_dispatch_facts
    if not old or not isinstance(old.get("generation"), str) or not old["generation"].strip() or not valid_dispatch_facts(old):
        return None
    try:
        before, after = _dispatch_restrictions(old), _dispatch_restrictions(new)
    except (KeyError, TypeError, ValueError, AttributeError):
        return None  # an unreadable old permission is only replaced after durability
    if not any(root not in before or before[root][1].keys() - selected.keys()
               for root, (_, selected) in after.items()):
        return None
    if not any(root not in after or after[root][1].keys() - selected.keys()
               for root, (_, selected) in before.items()):
        return new
    fences, members = [], {}
    for root, (fence, selected) in (before | after).items():
        fences.append(fence)
        allowed = selected if root not in before else before[root][1]
        members.update((tid, member) for tid, member in selected.items() if tid in allowed)
    return {"budget_root_fences": fences, "members": members}


def _publish(capture: Dict[str, Any], *, writer: Optional[_TickWriter] = None) -> bool:
    """Outside Q, one writer at a time: encode, compare, then revoke -> changed documents -> certify.

    ``writer``: the tick's thread names itself, so a capture of a generation that ended while it was encoding
    (``reset`` replaced the writer) is never written over the next generation's documents.
    """
    documents, encoded = _documents(capture)
    with _PUBLISH_LOCK:
        if capture["receiver_revoked"] != receiver_revoked():
            return False  # a captured return cannot be published after revocation
        if _queue().PRIOR_DIRECT_ROOTS.get("retry_pausing_envelopes"):
            return False
        if writer is not None and writer is not _WRITER:
            return False  # an ended generation's capture: the next generation owns the documents now
        previous = _queue().QUEUE_PUBLICATION
        if _STATE["published_seq"] > capture["seq"]:
            # A later capture already published newer documents; while a later write failed, the bundle on
            # disk is unknown, so that publication is no durability for this caller either.
            return not (_STATE["write_failed"] or capture["forced"])
        # After a failed write the bundle on disk is unknown: byte equality with the last cache proves nothing,
        # so every document is rewritten under a new generation and certified (R2/R3-A).
        if (previous is None or previous[0] != _queue().QUEUE_SNAPSHOT_PATH or capture["forced"]
                or _STATE["write_failed"]):
            stale = list(documents)
        else:
            stale = [name for name in documents if previous[1].get(name) != encoded[name]]
        changed = bool(stale)
        generation = uuid.uuid4().hex if changed else previous[2]
        snapshot_generation = generation if _SNAPSHOT_NAME in stale else previous[2]
        state = _queue().QUEUE_SNAPSHOT_PATH.parent

        def write(name, document, content):
            stamp = generation if document is documents[name] else uuid.uuid4().hex
            stamped = _stamped(document, content, stamp, capture["reason"])
            if _queue().atomic_write_text(state / name, stamped) is False:
                raise OSError(f"queue publication failed: {name}")

        try:
            early = None
            dispatch = documents[_DISPATCH_NAME]
            if changed:
                _revoke_alive(state)
                if _DISPATCH_NAME in stale:
                    early = _before_snapshot(read_json_dict(state / _DISPATCH_NAME), dispatch)
                    if early is not None:
                        write(_DISPATCH_NAME, early, machine_json(early))
                if _SNAPSHOT_NAME in stale:
                    write(_SNAPSHOT_NAME, documents[_SNAPSHOT_NAME], encoded[_SNAPSHOT_NAME])
            if capture["receiver_revoked"] != receiver_revoked():
                raise OSError("Restore revoked the captured returns before queue certification")
            pool = _certified_pool(capture["pool"])
            if changed or _alive_due(capture["heartbeats"], pool):
                _certify(state, snapshot_generation, capture["heartbeats"], pool)
            if _DISPATCH_NAME in stale and early is not dispatch:
                write(_DISPATCH_NAME, dispatch, encoded[_DISPATCH_NAME])
            _complete_restore_publication(_queue(), capture.get("restore_publication"))
            if changed:
                _queue().QUEUE_PUBLICATION = (_queue().QUEUE_SNAPSHOT_PATH, encoded, snapshot_generation)
            _STATE["park_confirmations"] = capture["revision"], capture["park_confirmations"]
            _STATE["admission_holds"] = capture["admission_holds"]  # the held rows the bundle on disk now carries
            for _task, _marker, ticket in capture["park_confirmations"]:
                if hasattr(ticket, "certified"):
                    ticket.certified = True  # its moved turn may be answered even after the ticket leaves
            _STATE["published"] = max(_STATE["published"], capture["revision"])
            _STATE["published_seq"] = max(_STATE["published_seq"], capture["seq"])
            _STATE["census"] = capture["census"]  # written, so the tick's next census compares against it
            _STATE["write_failed"] = False
            _STATE["failed_streak"] = 0  # a landed write ends the run of failures
            return True
        except Exception:
            # The census stays the last WRITTEN one: the next tick captures and retries this change; and
            # the stale document on disk is not certified again until a publication lands (N9).
            # A queued older capture may carry permission this failed barrier has just refused.
            _STATE["published_seq"] = capture["seq"]
            _STATE["write_failed"] = True
            _STATE["failed_writes"] += 1  # one completed failed write: the tick answers it once
            _STATE["failed_streak"] += 1  # ...and at the loop's limit, on every tick until a write lands
            log.warning("Failed to persist queue snapshot (reason=%s)", capture["reason"], exc_info=True)
            return False


def _complete_restore_publication(q, handover) -> None:
    """Only under the publisher lock after the completed write, never while reading the pause envelopes."""
    if handover is None or handover is not q.PRIOR_DIRECT_ROOTS.get(RESTORE_PUBLICATION):
        return
    from supervisor.direct_roots import release_direct_roots

    transaction, fragment = handover
    if not spend_queue_return(q.DRIVE_ROOT, transaction, waiting=None):
        raise OSError("The restored queue was saved; its restart return still awaits acknowledgement")
    if fragment is not None:
        release_direct_roots(q.DRIVE_ROOT, fragment)
    q.PRIOR_DIRECT_ROOTS.pop(RESTORE_PUBLICATION)


def _refresh_alive(pool: Dict[str, Any], measured_after: int) -> Optional[bool]:
    """A tick with nothing to publish: keep the certificate fresh for its readers (the heartbeats, and the counts of
    the pool that tick measured after capture ``measured_after``), never a new generation. A capture taken after that
    measurement, once written, certified newer counts of its own: the refresh leaves them."""
    published = _queue().QUEUE_PUBLICATION
    if published is None:
        return None  # nothing of this process is certified; a kept saved queue stays uncertified
    if _STATE["write_failed"]:
        return False  # the document on disk is older than the facts: no certificate until a write lands
    with _queue()._queue_lock:
        heartbeats = {tid: (meta.get("last_heartbeat_at") if isinstance(meta, dict) else None)
                      for tid, meta in _queue().RUNNING.items()}
    pool = _certified_pool(pool)
    if not _alive_due(heartbeats, pool):
        return True
    with _PUBLISH_LOCK:
        if _STATE["write_failed"]:
            return False  # a barrier failed while this refresh was in flight: its revoked certificate stays revoked (R3-B)
        if _queue().QUEUE_PUBLICATION is not published or _STATE["published_seq"] > measured_after:
            return True  # a publication landed meanwhile and certified itself, or a later capture's counts stand
        try:
            _certify(_queue().QUEUE_SNAPSHOT_PATH.parent, published[2], heartbeats, pool)
        except Exception:
            log.warning("Failed to refresh queue liveness", exc_info=True)
            return False
    return True


def _alive_due(heartbeats: Dict[str, Any], pool: Optional[Dict[str, Any]]) -> bool:
    return (heartbeats != _STATE["alive_heartbeats"] or pool != _STATE["alive_pool"]
            or time.monotonic() - _STATE["alive_written_at"] >= QUEUE_ALIVE_REFRESH_SEC)


def _revoke_alive(state) -> None:
    for attempt in range(3):
        try:
            (state / _ALIVE_NAME).unlink(missing_ok=True)
            return
        except PermissionError:
            if attempt == 2:
                raise
            time.sleep(0.01)  # Windows readers briefly deny delete sharing.


def _certify(state, generation: str, heartbeats: Dict[str, Any], pool: Optional[Dict[str, Any]]) -> None:
    """Only the snapshot's pulse. A crash can lose freshness."""
    alive = {"generation": generation, "ts": utc_now_iso(), "heartbeats": heartbeats,
             **({"pool": pool} if pool is not None else {})}
    if _write_alive(state / _ALIVE_NAME, json.dumps(alive, separators=(",", ":"))) is False:
        raise OSError("queue liveness publication failed")
    _STATE["alive_heartbeats"] = dict(heartbeats)
    _STATE["alive_pool"] = pool
    _STATE["alive_written_at"] = time.monotonic()


def _write_alive(path, content: str) -> None:
    write_text_atomic(path, content, fsync=False)
