"""Writes progress rows of the chat one at a time beside the supervisor's loop.

The supervisor generation's single in-flight best-effort dialogue append.

Only the foreground consumer offers a row. Its audience is already selected.
The daemon tries the write without waiting for a storage lock and projects a
committed card. The consumer hands an unwritten step to dialogue_retry before
its one live publication. Immediate writers use the same live row projection.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from ouroboros import dialogue_retry
from ouroboros.dialogue_store import _TASK_KEYS, facts
from ouroboros.store import StoreBusy, StoreError, acquisition_budget
from supervisor.log_addressing import committed_progress_project

log = logging.getLogger(__name__)
_DEFERRED = frozenset({"retry_predecessor", "acquire_busy", "write_deferred"})
_UNWRITTEN_ON_CLOSE = _DEFERRED | {"closed_before_write", "stopped_before_write", "writer_unavailable"}
_ACTIVE: dict[dialogue_retry.DialogueRoot, ProgressWriter] = {}


def progress_projection(row, receipt, pending="") -> tuple[dict, dict]:
    """One identity for both live lanes; the log starts with the physical row's own facts."""
    from ouroboros.chat_references import projection_fields

    if receipt is None:
        shown = {"pending_row": pending} if pending else {}
    else:
        row = receipt.row
        shown = {**projection_fields(row, progress=True), "stored_history_id": f"progress:{receipt.seq}"}
    log_frame = {**row, **shown}
    for key in ("progress_offer_id", "progress_offer_project_thread"):
        log_frame.pop(key, None)
    return shown, log_frame


def write_progress_projection(root, bound_root, row, *, require_write: bool) -> tuple[dict, dict | None]:
    """Store off-slot progress and prepare (do not send) its live row and log."""
    from ouroboros import dialogue_store

    writer = dialogue_store.append if require_write else dialogue_store.append_quietly
    written, held = dialogue_retry.held_write(writer, root if require_write else bound_root, "progress", row,
                                               idempotent=require_write, emit_live=False)
    if written is not None:
        _project_narration(bound_root, written)
    shown, frame = progress_projection(row, written, held.get("pending_row", ""))
    return shown, None if written is not None and written.duplicate else frame


def _project_narration(root, receipt, *, defer=False) -> None:
    try:
        from ouroboros.task_activity_facts import record_narration

        record_narration(root, receipt.row, seq=receipt.seq, defer=defer)
    except Exception:  # an optional card projection cannot revoke the confirmed dialogue row
        log.warning("Supervisor progress card projection failed", exc_info=True)


def stream_progress_log(frame: dict, *, project_thread: bool | None = None) -> None:
    """The async slot has already fixed the display room; an ordinary log still follows current bindings."""
    from ouroboros.dialogue_store import _stream_live

    if project_thread is None:
        _stream_live(frame)
        return
    token = committed_progress_project.set((frame, project_thread))
    try:
        _stream_live(frame)
    finally:
        committed_progress_project.reset(token)


def _active_slot(root: Any) -> _Write | None:
    writer = _ACTIVE.get(dialogue_retry.dialogue_root(root)) if _ACTIVE else None
    return writer._slot if writer is not None else None


def physical_pending_for(root: Any, task_ids: Iterable[str]) -> bool:
    """Match a slot through its live attempt. A bound dialogue root needs no I/O."""
    slot = _active_slot(root)
    return slot is not None and not slot.ids.isdisjoint(task_ids)


@dataclass(slots=True)
class _Predecessor:
    observed: bool = False
    held_seq: int | None = None  # pending until the slot leaves the live publisher

    def __call__(self) -> int | None:
        return self.held_seq


def capture_progress_predecessor(root: Any, lineage: Iterable[str] | None) -> Callable[[], int | None] | None:
    """Capture this physical predecessor, if related; an unknown lineage may be related to any tree."""
    slot = _active_slot(root)
    if slot is None:
        return None
    dependencies = None if slot.lineage is None else slot.ids.union(slot.lineage)
    if lineage is None or not dependencies or not dependencies.isdisjoint(lineage):
        slot.token.observed = True
        return slot.token  # no reference from the token back to the payload or bridge
    return None


@dataclass
class _Write:
    row: dict
    ids: frozenset[str]
    publish: Callable[..., None]
    withdraw: Callable[[], None] | None
    offered_at: float
    lineage: tuple[str, ...] | None
    outcome: str = ""
    receipt: Any = None
    token: _Predecessor = field(default_factory=_Predecessor)


class ProgressWriter:
    @classmethod
    def for_bridge(cls, root, bridge, *, stopping):
        """Only a bridge that can signal both input and slot readiness can own this wait."""
        signal = getattr(bridge, "inbox_signal", None)
        if signal is not None:
            return cls(root, signal=signal, stopping=stopping)
        return None

    def __init__(self, root: Any, *, signal: threading.Condition, stopping: Callable[[], bool]):
        self.root, self._key = root, dialogue_retry.dialogue_root(root)
        self._changed, self._stopping = signal, stopping
        self._slot: _Write | None = None
        self._thread: threading.Thread | None = None
        self._after_notice = None  # one child ending on this foreground turn, even if its notice was withheld
        self._closed = False
        self._counts: Counter[str] = Counter()
        self._max_slot_sec = 0.0
        self._total_slot_sec = 0.0

    @property
    def pending(self) -> bool:
        return self._slot is not None

    @property
    def ready(self) -> bool:
        return (slot := self._slot) is None or bool(slot.outcome)

    def may_publish(self) -> bool:
        return not self._closed and not self._stopping()

    def offer(self, row: dict, publish: Callable[..., None], withdraw: Callable[[], None] | None, *,
              lineage: tuple[str, ...] | None = ()) -> None:
        """Hold an addressed row through its write or transfer and live publication."""
        columns = facts(row)
        ids = frozenset(columns[key] for key in _TASK_KEYS if columns[key])
        lineage = None if lineage is None else tuple(lineage)
        dependencies = None if lineage is None else ids.union(lineage)
        follows = dialogue_retry.pending_progress(self._key, dependencies or None)
        with self._changed:
            if self._slot is not None or _ACTIVE.get(self._key, self) is not self:
                raise RuntimeError("Supervisor progress writer is already occupied")
            if self._closed or self._stopping():
                self._counts["stopped_before_write"] += 1
                return
            self._slot = _Write(row, ids, publish, withdraw, time.monotonic(), lineage,
                                outcome="retry_predecessor" if follows else "")
            _ACTIVE[self._key] = self
            self._counts["offered"] += 1
            if not self._slot.outcome and self._thread is None:
                thread = threading.Thread(target=self._run, name="supervisor-progress-writer", daemon=True)
                try:
                    thread.start()
                except RuntimeError:
                    self._slot.outcome = "writer_unavailable"
                    log.warning("Could not start the supervisor progress writer", exc_info=True)
                else:
                    self._thread = thread
            self._changed.notify_all()

    def _run(self) -> None:
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._closed or (self._slot is not None and not self._slot.outcome))
                if self._closed:
                    return
                slot = self._slot
            try:
                outcome, receipt = ("stopped_before_write", None) if self._stopping() else self._append(slot)
            except Exception:
                log.warning("Supervisor progress writer failed before acknowledging its slot", exc_info=True)
                outcome, receipt = "write_unknown", None
            with self._changed:
                slot.receipt, slot.outcome = receipt, outcome
                self._changed.notify_all()

    def _append(self, slot: _Write) -> tuple[str, Any]:
        try:
            from ouroboros.dialogue_store import append_progress

            with acquisition_budget(0):
                receipt = append_progress(self.root, slot.row)
        except (StoreError, OSError, ValueError) as exc:
            phase = getattr(exc, "store_phase", None)
            if dialogue_retry.retryable_progress_error(exc):
                if isinstance(exc, StoreBusy) and exc.reason == "contention" and phase == "acquire":
                    return "acquire_busy", None
                return "write_deferred", None
            # append_progress propagates plain ValueError/OSError only before the write.
            proof = getattr(exc, "rollback_confirmed", None)
            refused = proof is True or (proof is None and not isinstance(exc, StoreError))
            return ("write_refused" if refused else "write_unknown"), None
        except Exception:
            log.warning("Supervisor progress write returned no receipt", exc_info=True)
            return "write_unknown", None
        _project_narration(self._key, receipt, defer=not self.may_publish())
        return "committed", receipt

    def publish_ready(self) -> bool:
        """Consume a completed slot once, keeping it visible to readers through publication."""
        slot = self._slot
        if slot is None:
            return True
        if not slot.outcome or not self.may_publish():  # close owns the unsent slot once the generation stops
            return False
        held_seq = 0
        try:
            self._counts[slot.outcome] += 1
            if slot.outcome in {"committed", "write_unknown"} or slot.outcome in _DEFERRED:
                with acquisition_budget(0):
                    pending = ""
                    if slot.outcome in _DEFERRED:
                        # Only the selected chat producer names an ordered row; no name on unknown commit or eviction.
                        pending = dialogue_retry.pending_key("progress", slot.row) if slot.row.get("progress_offer_id") else ""
                        held_seq = self._retain(slot, pending=pending)
                    slot.publish(slot.receipt, **({"pending": pending} if held_seq and pending else {}))
                self._counts["publish_returned"] += 1  # both calls returned; no transport receipt is implied
            elif slot.withdraw is not None:
                slot.withdraw()
        except Exception:
            self._counts["publication_unknown"] += 1
            log.warning("Supervisor progress publication did not return", exc_info=True)
        finally:
            age = time.monotonic() - slot.offered_at
            self._max_slot_sec = max(self._max_slot_sec, age)
            self._total_slot_sec += age
            with self._changed:
                slot.token.held_seq = held_seq  # both the transfer and the live attempts have returned
                self._slot = None
            if self._after_notice is not None and self.may_publish():
                continuation, self._after_notice = self._after_notice, None
                continuation()
            if slot.token.observed:
                from supervisor.events_chat_delivery import request_deferred_delivery_replay

                request_deferred_delivery_replay(self._key)
        return True

    def after_publication(self, terminal: Callable) -> None:
        """Continue the child ending once this turn's optional notice has left the slot."""
        if self.pending or not self.may_publish():
            self._after_notice = terminal
        else:
            terminal()

    def _retain(self, slot: _Write, *, pending: str = "") -> int:
        ticket = dialogue_retry.retain_progress(self._key, slot.row, lineage=slot.lineage, pending=pending)
        self._counts["retry_retained" if ticket else "retry_unretained"] += 1
        return ticket

    def withheld_room(self) -> None:
        _ACTIVE.setdefault(self._key, self)
        self._counts["withheld_room"] += 1

    def snapshot(self) -> dict:
        slot = self._slot
        return {"busy": slot is not None, "slot_age_sec": round(time.monotonic() - slot.offered_at, 6) if slot else None,
                "max_slot_sec": round(self._max_slot_sec, 6), "total_slot_sec": round(self._total_slot_sec, 6),
                "outcomes": dict(self._counts)}

    def close(self, *, retain_unwritten: bool = False) -> Callable | None:
        """Retire on the supervisor thread, which Panic never joins.

        The ordinary door can retain an unshown, proven unwritten row for its
        final dialogue drain and take the child's storage-only continuation.
        This method issues neither a store write nor a frame.
        """
        with self._changed:
            self._closed = True
            self._changed.notify_all()
        if self._thread is not None:
            self._thread.join()
        slot = self._slot
        try:
            if slot is not None:
                outcome = slot.outcome or "closed_before_write"  # after join, no daemon can take it
                self._counts[outcome] += 1
                self._counts["stopped_before_publish"] += 1
                if retain_unwritten and outcome in _UNWRITTEN_ON_CLOSE:
                    self._retain(slot)
        except Exception:
            self._counts["retry_handoff_unknown"] += 1
            log.warning("Could not confirm retention of the supervisor's unwritten step at close", exc_info=True)
        finally:
            # Closing an unpublished slot must never release live continuations.
            # The ordinary door can hand them off durably without this token.
            if _ACTIVE.get(self._key) is self:
                _ACTIVE.pop(self._key, None)
            self._slot = None
        continuation, self._after_notice = self._after_notice, None
        return continuation if retain_unwritten else None


def load_snapshot(root: Any) -> dict | None:
    writer = _ACTIVE.get(dialogue_retry.dialogue_root(root)) if _ACTIVE else None
    return writer.snapshot() if writer is not None else None
