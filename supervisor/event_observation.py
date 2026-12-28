"""The supervisor event bus: one Manager-backed queue, two consumer paths.

The bus is the ordinary ``queue.Queue`` the process-lifetime manager serves,
with these facts kept under its own mutex and nothing else:

* **Main and telemetry.** Main takes strict FIFO control ahead of best-effort
  progress. A delivery, placement or terminal first serves older progress of
  its addressed work and the descendants named by producer lineage. Room
  bindings are irrelevant to this order. A pass has one ingress sequence cut;
  ``restore_front`` returns unserved rows to their original position and age.
  A batch's dispatched prefix stops holding a follower at its ``note_served_prefix``
  receipt; the writer's slot and the retry buffer own its remaining wait.
  The independent telemetry drain never retires main's in-flight observations. It can
  carry an optional Presence readiness hint of a control row at the same ingress cut.
* **Pending idle inputs.** One snapshot separates unresolved lifecycle addresses
  from fresh, source-dated progress by producer attempt. Telemetry cannot defer
  silence. The index neither folds activity nor grants a lease; the timeout owner
  rechecks the running attempt. A later enqueue cannot change an earlier snapshot.
* **Outstanding deliveries.** A ``send_message`` carrying a ``delivery_id`` is
  outstanding from its put until the consumer releases it after the handler
  returned or raised (``ouroboros/server_liveness.py``). The replay duty asks
  this membership before it enqueues a copy (``put_unless_outstanding``), so a
  queued or in-flight original is never duplicated and never counted as a
  retry. Volatile: a new server generation starts empty; the durable outbox
  stays the authority on what is owed.
* **Delivered activity.** Per delegated run (task, run), the journal seqs that
  typed ``delegated_activity`` frames accepted here carried (``activity_spans``):
  each queued or in-flight frame's exactly (the last drain's batch is in flight
  until the next drain), the handled ones as a few disjoint spans. A frame whose room the
  store was too busy to name can retry its binding read before sending (``activity_room_available``);
  one the consumer finally could not place withdraws its own. A terminal
  delivery samples this before reading retained ranges; its conditional put checks again
  under this mutex. On overlap the caller re-frames off-lock; ordinary Feed puts keep their
  stream facts. Like delivery membership, this index is volatile. Handled spans are bounded per run and in runs, dropping the
  oldest when a batch retires, which only makes a later replay recover more. A frame whose send failed after the send
  seam's door (its row written or retained, its transport begun) stays counted,
  never sent again. A frame shown live whose row the store never kept (the
  retry buffer's overflow, ``dialogue_retry``) stays counted, and a withdrawal
  after a task's last terminal read is seen by no replay: both are accepted
  best-effort losses.
* **Lane depth and age.** Each envelope keeps the manager process's own
  monotonic stamp of its put; ``lane_facts`` answers per lane how many wait
  and how long the oldest has (the per-minute ``supervisor_load`` row reads
  it), one process and one clock. A restored envelope keeps its first stamp;
  ``drain`` hands each envelope its wait on that clock, the consumer's event lag.
"""
from __future__ import annotations

import contextvars
import heapq
import logging
import math
import queue
import time
from bisect import bisect_left, bisect_right, insort
from collections import Counter, OrderedDict, defaultdict, deque
from dataclasses import dataclass, replace
from multiprocessing.context import SpawnContext, SpawnProcess
from multiprocessing.managers import SyncManager
from threading import Condition
from typing import Any

from ouroboros.deadline_utils import activity_now, parse_deadline_ts
from ouroboros.owner_stop_receipt import EVENT_FIELD as RETAINED_WORK_FIELD
from ouroboros.runtime_limits import MAX_SUBAGENT_DEPTH_HARD_CAP, SUPERVISOR_EVENT_BATCH_MAX_SEC
from ouroboros.terminal_outbox import TERMINAL_MESSAGE_ID
from supervisor.event_taxonomy import (
    CONTROL_LANE, PRESENCE_EARLY_ACK_FIELD, PRESENCE_PARK_BARRIER_FIELD, PROGRESS_LANE, TELEMETRY_LANE,
    TREE_BARRIER, disposition_for,
)

log = logging.getLogger(__name__)

_ACTIVITY_RUNS = 1024  # delegated runs whose delivered spans the bus keeps; the least recently put is dropped first
_ACTIVITY_SPANS = 64  # disjoint spans kept per run; the lowest, the likeliest already stored, is dropped first
activity_room_retry = contextvars.ContextVar("activity_room_retry", default=None)
main_pass_owns_retry = contextvars.ContextVar("main_pass_owns_retry", default=False)
IdleInputSnapshot = tuple[set[str], list[dict[str, Any]]]
PROGRESS_ANCESTORS_FIELD = "_progress_ancestors"  # admission facts for queue order, not a room address
HOST_NARRATION = "host_narration"


def progress_ancestors(row: Any) -> tuple[str, ...]:
    """Snapshot the admitted ancestor IDs; a legacy row may carry only parent and root."""
    value = row.get(PROGRESS_ANCESTORS_FIELD) if isinstance(row, dict) else None
    return (tuple(key for item in value[:MAX_SUBAGENT_DEPTH_HARD_CAP] if isinstance(item, str) and (key := item.strip()))
            if isinstance(value, (tuple, list)) else ())


@dataclass(frozen=True, slots=True)
class ProgressRetryWait:
    """No eligible main event can pass the deferred step at this observation.

    Wait on the existing bridge inbox for at most this long, not on the store
    or the Manager. An inbox arrival can be served before the retry is due.
    """

    seconds: float


@dataclass
class RetainedActivityPut:
    """One recovery frame's local handoff through the progress callback, even through a wrapper that discards
    its return. Never serialized as progress metadata. None: no conditional call; False: no acceptance receipt;
    a list: overlap (empty when accepted)."""

    run: tuple[str, str]
    result: list[tuple[int, int]] | bool | None = None


retained_activity_put: contextvars.ContextVar[RetainedActivityPut | None] = contextvars.ContextVar(
    "retained_activity_put", default=None)


def idle_input_addresses(event: Any) -> frozenset[str]:
    """Routing addresses of an existing idle-input event, without interpreting work.

    ``log_event`` is telemetry, even when its payload names a lifecycle event:
    its handler does not fold activity. Heartbeats and host narration likewise
    never change the idle inputs. Only lifecycle inputs defer by address alone.
    """
    if not isinstance(event, dict):
        return frozenset()
    kind = str(event.get("type") or "")
    disposition = disposition_for(kind)
    if disposition is None or not disposition.idle_input:
        return frozenset()
    if kind == "send_message" and (not event.get("is_progress") or event.get(HOST_NARRATION)):
        return frozenset()
    return frozenset(str(event[key]) for key in ("task_id", "parent_task_id", "root_task_id")
                     if event.get(key))


def event_lane(event: Any) -> str:
    """Only optional progress can yield; a named send or a retained-work receipt stays FIFO control."""
    if not isinstance(event, dict):
        return CONTROL_LANE
    kind = str(event.get("type") or "")
    if kind == "send_message" and event.get("is_progress") is True:
        meta = _event_meta(event, "progress_meta")
        if not (event.get("delivery_id") or event.get("terminal_custody_notice") or event.get(RETAINED_WORK_FIELD)
                or meta.get("terminal_receipt") == "retained_work"):
            return PROGRESS_LANE
    disposition = disposition_for(kind)
    return disposition.lane if disposition is not None else CONTROL_LANE


def _event_progress_barrier(event: dict) -> str:
    """A moved Presence park can answer its waiting Host during the pause handler."""
    kind = event.get("type")
    if kind == "budget_pause" and event.get(PRESENCE_PARK_BARRIER_FIELD) is True:
        return TREE_BARRIER
    disposition = disposition_for(kind)
    return disposition.progress_barrier if disposition is not None else ""


def room_retry_count(event: dict) -> int:
    count = event.get("_room_retries")
    return count if type(count) is int and count >= 0 else 0


def _next_room_retry(event: dict) -> dict:
    return {**event, "_room_retries": room_retry_count(event) + 1}


def room_retry_expired(event: dict) -> bool:
    """The Manager judges its own clock; a plain queue carries the local deadline."""
    deadline = event.get("_local_room_retry_until")
    return event.get("_room_retry_expired") is True or (isinstance(deadline, (int, float))
                                                        and time.monotonic() >= deadline)


def requeue_room_event(ctx: Any, event: dict, *, event_q: Any = None, progress: bool = False) -> bool:
    """The legacy put for a proven unsent row without original-position retry custody."""
    from supervisor import workers

    try:
        bus = event_q if event_q is not None else getattr(ctx, "EVENT_Q", None) or workers.get_event_q(create=False)
        retry = _next_room_retry(event)
        if progress and "_local_room_retry_until" not in retry:
            retry["_local_room_retry_until"] = time.monotonic() + SUPERVISOR_EVENT_BATCH_MAX_SEC
        bus.put(retry)
        return True
    except Exception:
        log.warning("A busy room's row could not go back on the bus", exc_info=True)
        return False


def _event_meta(event: dict, key: str) -> dict:
    value = event.get(key)
    return value if isinstance(value, dict) else {}


_Scope = tuple[str, str | None]
_UNKNOWN_WORK: _Scope = ("work", None)
_ALL_PROGRESS: _Scope = ("all", None)


def progress_lineage(event: dict, *, barrier: bool = False) -> tuple[str, ...] | None:
    """Producer FIFO then ancestor IDs for progress; only the addressed tree for a barrier.

    For a barrier, () waits only for unaddressed steps; None is a task terminal
    whose missing lineage conservatively waits for all earlier steps. A progress
    producer without an identity returns None. Rooms do not define lineage.
    """
    progress = _event_meta(event, "progress_meta")
    addresses = (event, progress, _event_meta(event, "metadata"))

    def address(field: str) -> str:
        for source in addresses:
            if isinstance(value := source.get(field), str) and (key := value.strip()):
                return key
        return ""

    subagent = progress.get("subagent_task_id")
    subagent = subagent.strip() if isinstance(subagent, str) else ""
    task = address("task_id") or subagent
    parent, root = address("parent_task_id"), address("root_task_id")
    if barrier:
        owner = task or root or parent
        if event.get("type") in ("presence_turn_initial", "presence_turn_settled"):
            # The Host waits on the original turn, but a proven retry can
            # publish progress under a different physical task id.
            if (physical := address("physical_id")) and physical != owner:
                return (owner, physical) if owner else (physical,)
        if owner:
            return (owner,)
        # Ordinary named notices share outbox dedupe with task finals, not their scope.
        return None if TERMINAL_MESSAGE_ID.fullmatch(outstanding_delivery_id(event)) else ()
    if not task:
        return None
    return tuple(dict.fromkeys(target for target in (
        task, subagent, parent, root, address("order_task_id"),
        *(progress_ancestors(event) or progress_ancestors(addresses[2])),
    ) if target))


def _progress_scopes(event: dict, barrier: str = "") -> tuple[_Scope, ...]:
    lineage = progress_lineage(event, barrier=barrier == TREE_BARRIER)
    if barrier == TREE_BARRIER:
        return ((_ALL_PROGRESS,) if lineage is None else
                (_UNKNOWN_WORK, *(scope for owner in lineage for scope in (("task", owner), ("subtree", owner)))))
    if lineage is None:
        return (_UNKNOWN_WORK,)
    # The first index is the producer's FIFO. Subtree membership can differ
    # between two frames by that producer when only one frame carries lineage.
    return (("task", lineage[0]), *(("subtree", owner) for owner in lineage))


class _SequenceIndex:
    """Ordered live sequences with cheap arbitrary removal and reinsertion at the original sequence."""

    __slots__ = ("live", "order")

    def __init__(self) -> None:
        self.live: set[int] = set()
        self.order: list[int] = []

    def add(self, seq: int) -> None:
        self.live.add(seq)
        heapq.heappush(self.order, seq)

    def remove(self, seq: int) -> None:
        self.live.remove(seq)
        if len(self.order) > 2 * len(self.live):
            # A dependency may remove a row far from the head. Compact only
            # after paying for that work in removals, keeping space O(live).
            self.order = list(self.live)
            heapq.heapify(self.order)

    def first(self) -> int | None:
        while self.order and self.order[0] not in self.live:
            heapq.heappop(self.order)
        return self.order[0] if self.order else None


@dataclass(frozen=True, slots=True)
class _SourceStamp:
    task: str
    attempt: int | str | None
    ts: str | int | float
    spoken: float

    @property
    def key(self) -> tuple[str, int | str | None]:
        return self.task, self.attempt


def source_epoch(value: Any) -> float | None:
    """An ISO stamp or epoch seconds; absence and invalid stamps cannot date activity."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            seconds = float(value)
        except OverflowError:
            return None
        return seconds if math.isfinite(seconds) else None
    stamped = parse_deadline_ts(value)
    return stamped.timestamp() if stamped is not None else None


def _source_stamp(event: dict, *, progress: bool = False) -> _SourceStamp | None:
    if not event.get("task_id"):
        return None
    ts = event.get("ts")
    if (spoken := source_epoch(ts)) is None or (progress and spoken <= 0):
        return None
    attempt = event.get("task_attempt")
    if attempt in (None, ""):
        attempt = None
    elif not (type(attempt) is int and attempt >= 0 or isinstance(attempt, str) and attempt.isascii()
              and attempt.isdecimal() and (attempt == "0" or not attempt.startswith("0"))):
        return None  # a malformed explicit attempt cannot become an unscoped legacy stamp
    if progress and isinstance(attempt, str):
        try:
            attempt = int(attempt)
        except ValueError:
            return None
    return _SourceStamp(str(event["task_id"]), attempt, spoken if progress else ts, spoken)


class _QueuedStamps:
    """An attempt's live stamps. Ordinary FIFO consumption advances a compacted prefix."""

    def __init__(self) -> None:
        self.stamps: list[tuple[float, int, _SourceStamp]] = []
        self.first = 0

    def add(self, seq: int, beat: _SourceStamp) -> None:
        insort(self.stamps, (beat.spoken, seq, beat), self.first)

    def remove(self, seq: int, beat: _SourceStamp) -> bool:
        index = bisect_left(self.stamps, (beat.spoken, seq), self.first)
        if index == self.first:
            self.first += 1
        else:
            self.stamps.pop(index)
        if 2 * self.first >= len(self.stamps):
            del self.stamps[:self.first]
            self.first = 0
        return bool(self.stamps)

    def at_or_before(self, now: float, seq: int) -> _SourceStamp | None:
        end = bisect_right(self.stamps, (now, seq + 1), self.first)
        return self.stamps[end - 1][2] if end > self.first else None


@dataclass(frozen=True, slots=True)
class _Envelope:
    event: Any
    seq: int
    put_at: float
    lane: str
    addresses: frozenset[str]
    carried: tuple[tuple[str, str], list[tuple[int, int]]] | None
    scopes: tuple[_Scope, ...]
    heartbeat: _SourceStamp | None
    progress_input: bool
    progress_stamp: _SourceStamp | None
    retry_at: float = 0.0
    retry_until: float = 0.0


@dataclass(frozen=True, slots=True)
class PresenceReadyHint:
    """The telemetry consumer may notify the waiter while the source frame remains in control."""

    frame: dict


def outstanding_delivery_id(event: Any) -> str:
    """The delivery identity a queued send carries ('' for anything else)."""
    if isinstance(event, dict) and str(event.get("type") or "") == "send_message":
        return str(event.get("delivery_id") or "")
    return ""


def outstanding_answers_task(event: Any) -> str:
    """The task one queued send's own answer to my human belongs to ('' for anything else): a ``send_message`` whose
    ``progress_meta.answers_owner_rows`` names at least one row (``owner_delivery._answering``), the one text whose
    later absence a settlement of that task's unanswered words would read as an answer never sent. The derived key it
    feeds (``answers_delivery_key``) rides the delivery membership's own counting: put once, released by the consumer's
    per-event receipt, never a dedupe of any ``delivery_id`` and never a field of the stored row."""
    if isinstance(event, dict) and str(event.get("type") or "") == "send_message":
        meta = event.get("progress_meta") if isinstance(event.get("progress_meta"), dict) else {}
        named = "answers_owner_rows" in meta  # absent: a frame that never went through the sender's stamp
        rows = meta.get("answers_owner_rows")
        if str(event.get("task_id") or "") and (rows is None and named or isinstance(rows, list) and rows):
            return str(event["task_id"])  # named rows, or ``None``: the sender could not read where the text lands
    return ""


def answers_delivery_key(task_id: str) -> str:
    """The delivery-membership key of TASK's answer-bearing sends: namespaced off every real ``delivery_id``
    (``final:``/``cancel:``/``cascade:`` are the only families), so it can never collide with the replay dedupe."""
    return f"answers:{task_id}"


def merge_spans(spans: Any) -> list[tuple[int, int]]:
    """Inclusive seq spans as sorted disjoint ones; only touching or overlapping spans join, a hole never fills."""
    merged: list[tuple[int, int]] = []
    for first, last in sorted(spans):
        if merged and first <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], last))
        else:
            merged.append((first, last))
    return merged


def minus_spans(spans: Any, cuts: Any) -> list[tuple[int, int]]:
    """The seqs of ``spans`` outside every span of ``cuts``, as sorted disjoint inclusive spans."""
    left, remaining = [], iter(merge_spans(cuts))
    cut = next(remaining, None)
    for first, last in merge_spans(spans):
        while cut is not None and cut[0] <= last:
            if cut[1] >= first:
                if cut[0] > first:
                    left.append((first, cut[0] - 1))
                first = cut[1] + 1
                if cut[1] >= last:
                    break  # a cut can also cover one or more later spans
            cut = next(remaining, None)
        if first <= last:
            left.append((first, last))
    return left


def activity_spans(record: Any) -> list[tuple[int, int]]:
    """The journal seqs a typed ``delegated_activity`` record shows exactly (``ouroboros/delegate_activity.py``): its
    ``(after_seq, source.read_through]`` outside its own gaps, as inclusive spans. Nothing for a window or provisional
    record, a malformed one or one without its run: never the observed fence (``through_seq``), a hole, or its text.
    An ``unreadable`` gap is a served line this reader could not use, the same in every range that holds it: shown as
    such, it is carried. A seq not served (``not_served``) stays out for a later range to fill, and so does an older
    record's folded ``not_read`` run (``delegate_activity._frames`` writes none), which may span seqs not served."""
    source = record.get("source") if isinstance(record, dict) else None
    if not isinstance(source, dict) or source.get("kind") != "run_events" or source.get("provisional"):
        return []
    after, through, gaps = record.get("after_seq"), source.get("read_through"), record.get("gaps") or []
    if not (type(after) is int and type(through) is int and 0 <= after < through and isinstance(gaps, list)
            and all(isinstance(record.get(key), str) and record[key] for key in ("task_id", "run_id"))):
        return []
    holes = [(gap.get("after_seq"), gap.get("through_seq")) for gap in gaps if isinstance(gap, dict)]
    if len(holes) != len(gaps) or any(type(a) is not int or type(b) is not int or a >= b for a, b in holes):
        return []
    return minus_spans([(after + 1, through)],
                       [(a + 1, b) for (a, b), gap in zip(holes, gaps) if gap.get("reason") != "unreadable"])


def carried_activity(event: Any) -> tuple[tuple[str, str], list[tuple[int, int]]] | None:
    """A progress send's typed delegated-activity record of the frame's own task: its (task, run) and the seqs it
    shows; None for anything else (another send, a record of another task)."""
    typed = isinstance(event, dict) and event.get("type") == "send_message" and event.get("is_progress") is True
    meta = event.get("progress_meta") if typed else None
    record = meta.get("delegated_activity") if isinstance(meta, dict) else None
    spans = activity_spans(record) if isinstance(record, dict) and record.get("task_id") == event.get("task_id") else []
    return ((record["task_id"], record["run_id"]), spans) if spans else None


class ObservedEventQueue(queue.Queue):
    """One queue mutex owns pending rows, their order, and their observation indexes."""

    def __init__(self, maxsize: int = 0) -> None:
        super().__init__(maxsize)
        self._telemetry_ready = Condition(self.mutex)

    def _init(self, maxsize: int) -> None:
        self._lanes: dict[str, deque[_Envelope]] = {CONTROL_LANE: deque(), TELEMETRY_LANE: deque()}
        self._seq = 0
        self._progress: dict[int, _Envelope] = {}
        self._progress_order = _SequenceIndex()
        self._progress_by_scope: dict[_Scope, _SequenceIndex] = defaultdict(_SequenceIndex)
        self._heartbeats: dict[tuple[str, int | str | None], _QueuedStamps] = defaultdict(_QueuedStamps)
        self._telemetry_taken: list[_SourceStamp] = []
        self._telemetry_stop_seq: int | None = None
        self._presence_hints: OrderedDict[int, _Envelope] = OrderedDict()  # only mirrored, not taken or lane-counted
        self._pending: Counter[str] = Counter()
        self._pending_progress_addresses: Counter[str] = Counter()  # no-window diagnostic projection
        self._pending_progress: dict[tuple[str, int | str | None], _QueuedStamps] = defaultdict(_QueuedStamps)
        self._outstanding: Counter[str] = Counter()
        self._activity: OrderedDict[tuple[str, str], list[tuple[int, int]]] = OrderedDict()  # handled, bounded
        self._carrying: dict[tuple[str, str], Counter[tuple[int, int]]] = {}  # queued frames' spans, exact
        self._taken: dict[int, _Envelope] = {}  # main's last batch, until restore or retire
        self._served: set[int] = set()  # the taken batch's dispatched rows; the hold no longer counts them

    def _qsize(self) -> int:
        return len(self._progress) + sum(len(lane) for lane in self._lanes.values())

    def _put(self, item: Any) -> None:
        self._seq += 1
        lane = event_lane(item)
        kind = item.get("type") if isinstance(item, dict) else None
        barrier = _event_progress_barrier(item) if lane == CONTROL_LANE and isinstance(item, dict) else ""
        addresses = idle_input_addresses(item)
        progress_input = bool(addresses and kind == "send_message")
        # Capture indexing facts by value: a local producer may keep its dict.
        row = _Envelope(item, self._seq, time.monotonic(), lane, addresses, carried_activity(item),
                        _progress_scopes(item, barrier) if lane == PROGRESS_LANE or barrier else (),
                        _source_stamp(item) if kind == "task_heartbeat" else None, progress_input,
                        _source_stamp(item, progress=True) if progress_input else None)
        self._queue_row(row)
        if (kind == "presence_turn_initial" and item.get(PRESENCE_EARLY_ACK_FIELD) is True
                and item.get("return_capacity") is False):
            self._presence_hints[row.seq] = row
            self._telemetry_ready.notify()
        delivery_id = outstanding_delivery_id(item)
        if delivery_id:
            self._outstanding[delivery_id] += 1
        if task_id := outstanding_answers_task(item):
            self._outstanding[answers_delivery_key(task_id)] += 1  # released by the consumer's same per-event receipt

    def _queue_row(self, row: _Envelope, *, restore: bool = False) -> None:
        if row.lane == PROGRESS_LANE:
            self._progress[row.seq] = row
            self._progress_order.add(row.seq)
            for scope in row.scopes:
                self._progress_by_scope[scope].add(row.seq)
        else:
            lane = self._lanes[row.lane]
            if restore:
                lane.appendleft(row)
            else:
                lane.append(row)
            if row.lane == TELEMETRY_LANE:
                if (beat := row.heartbeat) is not None:
                    self._heartbeats[beat.key].add(row.seq, beat)
                self._telemetry_ready.notify()
        pending = self._pending_progress_addresses if row.progress_input else self._pending
        pending.update(row.addresses)
        if (stamp := row.progress_stamp) is not None:
            self._pending_progress[stamp.key].add(row.seq, stamp)
        self._carry(row.carried)

    def _take_telemetry_row(self) -> _Envelope:
        row = self._lanes[TELEMETRY_LANE].popleft()
        if (beat := row.heartbeat) is not None and not self._heartbeats[beat.key].remove(row.seq, beat):
            del self._heartbeats[beat.key]
        return row

    def _remove_progress(self, row: _Envelope) -> None:
        del self._progress[row.seq]
        self._progress_order.remove(row.seq)
        for scope in row.scopes:
            members = self._progress_by_scope[scope]
            members.remove(row.seq)
            if not members.live:
                del self._progress_by_scope[scope]

    def _carry(self, carried: Any, step: int = 1) -> Any:
        """Count a queued frame's spans in (``step`` 1) or out (-1) of ``_carrying``; the frame's claim, unchanged."""
        if carried:
            counts = self._carrying.setdefault(carried[0], Counter())
            for span in carried[1]:
                counts[span] += step
                if counts[span] <= 0:
                    del counts[span]
            if not counts:
                del self._carrying[carried[0]]
        return carried

    def _retire(self) -> None:
        """The consumer took a new batch, so the last one was handled: its claims join the bounded handled spans."""
        for row in self._taken.values():
            if self._presence_hints:
                self._presence_hints.pop(row.seq, None)  # a taken but unserved suffix may still be restored
            if row.carried is None:
                continue
            run, spans = row.carried
            self._activity[run] = merge_spans([*self._activity.pop(run, ()), *spans])[-_ACTIVITY_SPANS:]
            if len(self._activity) > _ACTIVITY_RUNS:
                self._activity.popitem(last=False)
        self._taken.clear()
        self._served.clear()

    def _head(self, lane: str) -> _Envelope | None:
        if lane == PROGRESS_LANE:
            return self._progress.get(self._progress_order.first())
        items = self._lanes[lane]
        return items[0] if items else None

    def _main_head(self, cutoff: int, split_telemetry: bool) -> _Envelope | None:
        if (control := self._head(CONTROL_LANE)) is not None:
            if control.seq > cutoff:
                return None  # late control waits for next pass; no old progress crosses it
            before = self._progress_before(control)
            return self._progress[before] if before is not None else control
        if (head := self._head(PROGRESS_LANE)) is not None and head.seq <= cutoff:
            return head
        if not split_telemetry and (head := self._head(TELEMETRY_LANE)) is not None and head.seq <= cutoff:
            return head
        return None

    def _progress_before(self, control: _Envelope) -> int | None:
        if control.scopes == (_ALL_PROGRESS,):
            before = self._progress_order.first()
            return before if before is not None and before < control.seq else None
        before = min((seq for scope in control.scopes
                      if (index := self._progress_by_scope.get(scope)) is not None
                      and (seq := index.first()) is not None), default=control.seq)
        if before >= control.seq:
            return None
        owner = self._progress[before].scopes[0]
        # A subtree match may select a later frame whose earlier progress
        # lacks that lineage. Take the producer's head before that frame.
        return self._progress_by_scope[owner].first() if owner[0] == "task" else before

    def _take(self, row: _Envelope) -> None:
        if row.lane == PROGRESS_LANE:
            self._remove_progress(row)
        elif row.lane == CONTROL_LANE:
            self._lanes[CONTROL_LANE].popleft()
        else:
            self._take_telemetry_row()
        pending = self._pending_progress_addresses if row.progress_input else self._pending
        for address in row.addresses:
            pending[address] -= 1
            if not pending[address]:
                del pending[address]
        if (stamp := row.progress_stamp) is not None and not self._pending_progress[stamp.key].remove(row.seq, stamp):
            del self._pending_progress[stamp.key]
        self._carry(row.carried, -1)
        self._taken[row.seq] = row

    def _get(self) -> Any:
        self._retire()
        row = self._main_head(self._seq, False)  # queue.Queue holds the mutex and checked nonempty
        self._take(row)
        return row.event

    def drain(self, max_items: int) -> list:
        """One batch in get order when main owns all three lanes (no separate telemetry consumer)."""
        return self.drain_pass_batch(max_items, None)[0]

    def drain_pass_batch(
        self, limit: int, remaining: int | None, split_telemetry: bool = False,
    ) -> tuple[list, int | ProgressRetryWait, bool]:
        """Take main envelopes ``(event, put_at, waited_sec, seq)`` in one manager round trip.

        ``None`` opens a pass at the current ingress cut; pass the opaque remainder
        back unchanged. With an exhausted remainder (0), limit 0 only observes newer control
        and retires the served batch. A late control stays for the next pass and asks main to
        skip its idle wait. An empty take can return a bounded retry wait instead of a remainder.
        The retry travels alone so another refusal never transfers a second copy of its untouched tail.
        Main services telemetry only before a separate consumer owns it. Taking a send never releases its delivery id.
        """
        with self.mutex:
            cutoff = self._seq if remaining is None else remaining
            self._retire()
            for _ in range(max(0, int(limit))):
                if (row := self._main_head(cutoff, split_telemetry)) is None:
                    break
                if row.retry_until:
                    if self._taken:
                        break  # hand off the eligible prefix first, without its deferred successor
                    now = time.monotonic()
                    if row.retry_at > now:
                        return [], ProgressRetryWait(row.retry_at - now), False
                    self._take(row)
                    if now >= row.retry_until:
                        self._taken[row.seq] = replace(row, event={**row.event, "_room_retry_expired": True})
                    break
                self._take(row)
            now = time.monotonic()
            batch = [(row.event, row.put_at, round(now - row.put_at, 3), row.seq) for row in self._taken.values()]
            if batch:
                self.not_full.notify(len(batch))
            lanes = (CONTROL_LANE, PROGRESS_LANE) if split_telemetry else (CONTROL_LANE, PROGRESS_LANE, TELEMETRY_LANE)
            left = cutoff if any((head := self._head(lane)) is not None and head.seq <= cutoff for lane in lanes) else 0
            control = self._head(CONTROL_LANE)
            return batch, left, control is not None and control.seq > cutoff

    def drain_telemetry(self, limit: int, timeout: float | None = 0) -> list:
        """For the telemetry consumer: triples (event or readiness hint, put_at, wait), empty on timeout or stop cut.

        Taking a new batch retires this consumer's previous in-flight heartbeats.
        It never changes main's pending inputs, deliveries, or activity spans.
        """
        with self._telemetry_ready:
            self._telemetry_taken = []
            lane = self._lanes[TELEMETRY_LANE]
            hints = self._presence_hints
            if limit > 0:
                self._telemetry_ready.wait_for(lambda: hints or lane or self._telemetry_stop_seq is not None, timeout)
            cut = self._telemetry_stop_seq
            taken = []
            limit = max(0, int(limit))
            while hints and len(taken) < limit:
                if cut is not None and next(iter(hints)) > cut:
                    break
                taken.append(hints.popitem(last=False)[1])
            hint_count = len(taken)
            for _ in range(limit - hint_count):
                if not lane or (cut is not None and lane[0].seq > cut):
                    break
                row = self._take_telemetry_row()
                taken.append(row)
                if row.heartbeat is not None:
                    self._telemetry_taken.append(row.heartbeat)
            now = time.monotonic()
            if len(taken) > hint_count:
                self.not_full.notify(len(taken) - hint_count)
            return [(PresenceReadyHint(row.event) if i < hint_count else row.event, row.put_at, round(now - row.put_at, 3))
                    for i, row in enumerate(taken)]

    def stop_telemetry(self) -> None:
        """Wake the telemetry consumer to finish the queued prefix at final process shutdown.

        Later puts are beyond the teardown drain's coverage; this neither drops
        them nor closes the shared bus. Panic does not call or wait for this.
        """
        with self._telemetry_ready:
            if self._telemetry_stop_seq is None:
                self._telemetry_stop_seq = self._seq
            self._telemetry_ready.notify_all()

    def pending_heartbeats(self) -> list[dict[str, Any]]:
        """Latest non-future source per task/attempt at the bus snapshot, including in-flight batches.

        Index only queued beats, not history: a newer stamp cannot dominate an older one across a clock correction.
        The lookup visits each attempt and the two bounded taken batches, never the telemetry backlog.
        """
        with self.mutex:
            now = activity_now(time.time)
            latest = {key: beat for key, stamps in self._heartbeats.items()
                      if (beat := stamps.at_or_before(now, self._seq)) is not None}
            for beat in (*self._telemetry_taken, *(row.heartbeat for row in self._taken.values())):
                if (beat is not None and beat.spoken <= now
                        and ((prior := latest.get(beat.key)) is None or beat.spoken > prior.spoken)):
                    latest[beat.key] = beat
            return [{"task_id": beat.task, "ts": beat.ts, "task_attempt": beat.attempt} for beat in latest.values()]

    def restore_front(self, first_seq: int, *, retry_first: bool = False) -> float:
        """Return main's last taken suffix starting at this seq, in *take* order.

        Progress may have been selected out of its lane's FIFO (or out of one scope's
        FIFO by another scope); fresh puts cannot change where that row belongs.
        A proven pre-send refusal dates only its first row and keeps its first deadline.
        Return the bridge wait only if the next eligible main row is still deferred.
        """
        if retry_first:
            from ouroboros._usage_wait import ACQUISITION_SLICE_SEC

        with self.mutex:
            suffix = list(self._taken)
            start = suffix.index(first_seq)
            if retry_first:
                row, now = self._taken[first_seq], time.monotonic()
                until = row.retry_until or now + SUPERVISOR_EVENT_BATCH_MAX_SEC
                self._taken[first_seq] = replace(row, event=_next_room_retry(row.event), retry_until=until,
                                                 retry_at=min(now + ACQUISITION_SLICE_SEC, until))
            for seq in reversed(suffix[start:]):
                self._served.discard(seq)  # a restored row is owed again until its next dispatch
                self._queue_row(self._taken.pop(seq), restore=True)
            self.not_empty.notify(len(suffix) - start)
            if retry_first and (head := self._main_head(self._seq, True)) is not None and head.retry_at:
                return max(0.0, head.retry_at - time.monotonic())
            return 0.0

    def note_served_prefix(self, count: int) -> None:
        """The consumer's stall receipt: the first ``count`` rows of the taken batch, in
        take order, are dispatched, so the progress-hold observation stops counting them
        before the batch retires. Their publication or withdrawal is complete or owned
        by the writer's slot and the retry buffer; an untouched row keeps counting, and
        a restored row counts again."""
        with self.mutex:
            for seq in list(self._taken)[:max(0, int(count))]:
                self._served.add(seq)

    def pending_idle_inputs(self, *, now: float | None = None, max_age: float | None = None) -> set[str] | IdleInputSnapshot:
        """Read the per-attempt index at the locked wall time, or at an explicit test cut."""
        with self.mutex:
            if now is None and max_age is None:
                return self._pending.keys() | self._pending_progress_addresses.keys()
            now = activity_now(time.time) if now is None else now
            max_age = 0 if max_age is None else max_age
            rows = [{"task_id": stamp.task, "task_attempt": stamp.attempt, "ts": stamp.spoken}
                    for stamps in self._pending_progress.values()
                    if (stamp := stamps.at_or_before(now, self._seq)) is not None and now - stamp.spoken < max_age]
            return set(self._pending), rows

    def pending_progress_cut(self, ids: frozenset[str], through: int | None = None) -> tuple[int, bool]:
        """The main bus's ingress cut and whether its watched progress prefix is still owned.

        Taking or restoring a batch preserves its sequence. Query the queued scope heads and
        the one bounded taken batch under the same mutex, without consuming either. A taken
        row the batch's ``note_served_prefix`` receipt covered no longer counts; its wait
        moved to the writer's slot or the retry buffer.
        """
        with self.mutex:
            cut = self._seq if through is None else through
            queued = any((index := self._progress_by_scope.get(("subtree", task))) is not None
                         and (first := index.first()) is not None and first <= cut for task in ids)
            return cut, queued or any(row.seq <= cut and row.seq not in self._served
                                     and row.lane == PROGRESS_LANE
                                     and any(kind == "subtree" and task in ids for kind, task in row.scopes)
                                     for row in self._taken.values())

    def lane_facts(self) -> dict[str, dict[str, Any]]:
        """Per lane: the envelopes waiting and the age in seconds of the oldest (None when empty)."""
        with self.mutex:
            now = time.monotonic()
            return {name: {"depth": len(lane), "oldest_age_sec": round(now - head.put_at, 1)
                           if (head := self._head(name)) is not None else None}
                    for name, lane in (*self._lanes.items(), (PROGRESS_LANE, self._progress))}

    def release_delivery(self, delivery_id: str) -> None:
        """The consumer's receipt: one queued send of this id left the handler."""
        delivery_id = str(delivery_id or "")
        with self.mutex:
            if self._outstanding[delivery_id] > 1:
                self._outstanding[delivery_id] -= 1
            else:
                self._outstanding.pop(delivery_id, None)

    def delivery_outstanding(self, delivery_id: str, *, family: bool = False) -> bool:
        """A family such as ``final:<task>`` omits only the last component of an id."""
        with self.mutex:
            if family:
                return any(key.rpartition(":")[0] == delivery_id for key in self._outstanding)
            return bool(self._outstanding.get(str(delivery_id or "")))

    def answers_delivery_outstanding(self, task_id: str) -> bool:
        """Is one of TASK's own answer-bearing sends queued or being handled? (``answers_delivery_key``.)"""
        with self.mutex:
            return bool(self._outstanding.get(answers_delivery_key(str(task_id or ""))))

    def release_answers_delivery(self, task_id: str) -> None:
        """The consumer's receipt for one dequeued answer-bearing send of TASK (the same finally as ``release_delivery``)."""
        key = answers_delivery_key(str(task_id or ""))
        with self.mutex:
            if self._outstanding[key] > 1:
                self._outstanding[key] -= 1
            else:
                self._outstanding.pop(key, None)

    def delivered_activity(self, task_id: str, run_id: str) -> list[tuple[int, int]]:
        """The seq spans of TASK's delegated RUN that frames accepted by this bus carried (``carried_activity``)."""
        with self.mutex:
            return self._activity_under_mutex((str(task_id), str(run_id)))

    def _activity_under_mutex(self, run: tuple[str, str]) -> list[tuple[int, int]]:
        in_flight = (span for row in self._taken.values() if row.carried is not None and row.carried[0] == run
                     for span in row.carried[1])
        return merge_spans([*self._activity.get(run, ()), *self._carrying.get(run, ()), *in_flight])

    def put_retained_activity(self, event: Any) -> list[tuple[int, int]]:
        """Accept a recovery frame only if none of its seqs are already carried. Return just the intersecting
        spans on refusal, leaving the queue alone: the reader alone knows how to re-frame text, gaps and counts.
        An empty list confirms acceptance. Uses the same nowait admission and accounting as outbox replay."""
        carried = carried_activity(event)
        with self.not_full:
            if carried is not None:
                run, spans = carried
                missing = minus_spans(spans, self._activity_under_mutex(run))
                if missing != spans:
                    return minus_spans(spans, missing)
            self._put_nowait_under_mutex(event)
        return []

    def _put_nowait_under_mutex(self, event: Any) -> None:
        if 0 < self.maxsize <= self._qsize():
            raise queue.Full
        self._put(event)
        self.unfinished_tasks += 1
        self.not_empty.notify()

    def forget_activity(self, task_id: str, run_id: str, spans: list) -> None:
        """The consumer's receipt for a frame that reached no room: its spans no longer count as delivered. A frame
        in flight (the batch being handled until the next drain) gives up only its own claim; the seqs a handled frame
        showed earlier stay carried. Once its batch retired, the same receipt cuts them."""
        run = (str(task_id), str(run_id))
        claim = (run, [(first, last) for first, last in spans])
        with self.mutex:
            for seq, row in self._taken.items():
                if row.carried == claim:
                    self._taken[seq] = replace(row, carried=None)  # only the in-flight frame's claim
                    return
            if run in self._activity:  # a hole cut inside splits a span: the bound holds here too
                self._activity[run] = minus_spans(self._activity[run], spans)[-_ACTIVITY_SPANS:]

    def put_unless_outstanding(self, event: Any) -> bool:
        """Enqueue atomically unless a send of the same ``delivery_id`` is queued or in flight.

        The ``put_nowait`` path of ``queue.Queue`` under the same condition, with
        the membership check inside it: a check followed by an ordinary put would
        still race the consumer. ``queue.Full`` propagates like ``put_nowait``.
        """
        with self.not_full:
            delivery_id = outstanding_delivery_id(event)
            if delivery_id and self._outstanding.get(delivery_id):
                return False
            self._put_nowait_under_mutex(event)
            return True


class _QueueChild(SpawnProcess):
    """Bind the direct child before Process.start publishes it to active_children.

    Panic, the manager finalizer and ordinary teardown then share one reaper.
    """

    def __init__(self, *args, **kwargs):
        from ouroboros.platform_layer import hold_child

        super().__init__(*args, **kwargs)
        hold_child(self, None, None)


class EventQueueManager(SyncManager):
    """Same process-lifetime manager, with the supervisor's queue factory."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if isinstance(self._ctx, SpawnContext):
            self._ctx = SpawnContext()  # never modify multiprocessing's shared context
            self._ctx.Process = _QueueChild


EventQueueManager.register("Queue", ObservedEventQueue)


def pending_idle_observations(
    event_queue: Any, *, now: float | None = None, max_age: float | None = None,
) -> set[str] | IdleInputSnapshot | None:
    """Read outside Q; missing/broken observation is unknown, never empty.

    No actor clock or progress fact is advanced. The domain timeout owner uses
    this only to defer its idle inference, never deadline/ceiling/owner controls.
    """
    dated = now is not None or max_age is not None
    try:
        window = {"now": now, "max_age": max_age} if dated else {}
        pending = event_queue.pending_idle_inputs(**window)
        lifecycle, progress = pending if dated else (pending, [])
        if (not isinstance(lifecycle, (set, frozenset)) or any(not isinstance(v, str) for v in lifecycle)
                or not isinstance(progress, list)):
            raise ValueError("invalid supervisor event observation")
        return (lifecycle, progress) if dated else set(lifecycle)
    except Exception:
        log.warning("Supervisor idle inputs are unobservable; idle decisions deferred", exc_info=True)
        return None


def delivery_outstanding(event_queue: Any, delivery_id: str, *, family: bool = False) -> bool | None:
    """Is a send of this id (or family) queued or being handled? ``None`` = unobservable.

    Mirrors ``pending_idle_observations``: a bus without the membership method
    or a broken proxy answers unknown, and the caller treats unknown as "maybe
    still queued" (no copy, no attempt counted), never as absence.
    """
    try:
        observe, key = event_queue.delivery_outstanding, str(delivery_id or "")
        outstanding = observe(key, family=True) if family else observe(key)
        if not isinstance(outstanding, bool):
            raise ValueError("invalid supervisor delivery observation")
        return outstanding
    except Exception:
        log.warning("Supervisor delivery membership is unobservable for %s", delivery_id, exc_info=True)
        return None


def answers_delivery_outstanding(event_queue: Any, task_id: str) -> bool | None:
    """Is one of TASK's own answer-bearing sends queued or being handled? ``None`` = unobservable, the same honest
    unknown as ``delivery_outstanding``: the unanswered-words settlement reads it before judging an answer absent
    (``unanswered_owner_mail``), so unknown is "maybe still on its way", never absence. Scoped to the one task: another
    work's traffic never decides it."""
    try:
        outstanding = event_queue.answers_delivery_outstanding(str(task_id or ""))
        if not isinstance(outstanding, bool):
            raise ValueError("invalid supervisor answer-delivery observation")
        return outstanding
    except Exception:
        log.warning("Supervisor answer delivery is unobservable for %s", task_id, exc_info=True)
        return None


def delivered_activity(event_queue: Any, task_id: str, run_id: str) -> list[tuple[int, int]] | None:
    """``ObservedEventQueue.delivered_activity`` read outside Q, through any endpoint that forwards it (a worker's
    ``TurnEventQueue``). ``None`` = unobservable: a terminal replay then proves nothing delivered and recovers."""
    try:
        spans = event_queue.delivered_activity(str(task_id or ""), str(run_id or ""))
        if spans is None:
            return None
        spans = [(first, last) for first, last in spans]
        if any(type(first) is not int or type(last) is not int or first > last for first, last in spans):
            raise ValueError("invalid supervisor activity observation")
        return spans
    except Exception:
        log.debug("Delivered activity of %s is unobservable", run_id, exc_info=True)
        return None


def revoke_activity(event_queue: Any, event: Any) -> None:
    """Withdraw what a typed delegated-activity frame that reached no room claimed delivered. A bus that cannot be
    told keeps the claim, logged; a lost bus takes it along, its successor starting empty."""
    carried = carried_activity(event)
    if carried is not None:
        try:
            event_queue.forget_activity(*carried[0], carried[1])
        except Exception:
            log.warning("Delivered activity of %s could not be withdrawn", carried[0][1], exc_info=True)


def withdraw_activity(ctx: Any, event: Any) -> None:
    """``revoke_activity`` on the server's bus (the events context names none): a frame that reached no room, or
    one whose send failed before it began, no longer counts as carried, so a terminal replay recovers its seqs."""
    from supervisor import workers

    try:
        bus = getattr(ctx, "EVENT_Q", None) or workers.get_event_q(create=False)
    except Exception:
        log.warning("Delivered activity could not be withdrawn: no bus", exc_info=True)
        return
    revoke_activity(bus, event)


def direct_activity_follows_placement(
    chat_id: Any, meta: dict, is_progress: bool, *, direct_carrier: bool = False,
) -> bool:
    """An owner-range direct activity frame can follow only its exact task's explicit binding.

    The carrier keeps its starting chat after conversion, including an owner transport chat.
    The range excludes hidden, A2A and Place ids; it grants no transport audience.
    """
    if not (is_progress and (direct_carrier or meta.get("_is_direct_chat") is True) and meta.get("delegated_activity")):
        return False
    if type(chat_id) not in (int, str):
        return False
    from ouroboros.dialogue_store import OWNER_ROOMS

    try:
        return OWNER_ROOMS[0] <= int(chat_id) <= OWNER_ROOMS[1]
    except ValueError:
        return False


def activity_room_available(ctx: Any, event: dict, *, carried: bool) -> bool:
    """Warm the strict binding of a carried frame or direct owner activity (even without journal seqs)
    before the zero-budget send, off Q and in FIFO order.

    ``one_read`` shares success with the sender. Only contention can spend the drain's one wait slice.
    Any failed warm-up must withdraw a carried claim: no effect could have begun here.
    """
    meta = event.get("progress_meta")
    if not isinstance(meta, dict) or not event.get("task_id"):
        return True
    from ouroboros import store_bindings
    from ouroboros._usage_wait import ACQUISITION_SLICE_SEC
    from ouroboros.project_dialogue import ROOM_FIXED_ROW_TYPES
    from ouroboros.store import StoreBusy, StoreError, acquisition_budget, published_transactions

    available = False
    try:
        deadline = activity_room_retry.get()
        root = getattr(ctx, "DRIVE_ROOT", None)
        if deadline is not None and root and str(event.get("system_type") or "") not in ROOM_FIXED_ROW_TYPES:
            direct_carrier = event.get("_is_direct_chat") is True
            eligible = carried
            if direct_carrier or meta.get("_is_direct_chat") is True:
                eligible = direct_activity_follows_placement(event.get("chat_id"), meta, True, direct_carrier=direct_carrier)
            if not eligible:
                available = True
                return True
            try:
                with acquisition_budget(0):
                    store_bindings.projection(root)
            except StoreBusy:
                activity_room_retry.set(None)  # consume the wait even on failure or expiry
                wait = min(ACQUISITION_SLICE_SEC, deadline - time.monotonic())
                if wait <= 0:
                    return False
                with acquisition_budget(wait), published_transactions():
                    store_bindings.projection(root)
        available = True
        return True
    except (StoreError, ValueError):
        return False
    finally:
        if not available and carried:
            withdraw_activity(ctx, event)


def lane_observations(event_queue: Any) -> dict[str, dict[str, Any]] | None:
    """``lane_facts`` read outside Q; a bus that cannot answer is unknown (None), never empty."""
    try:
        facts = event_queue.lane_facts()
        if not isinstance(facts, dict):
            raise ValueError("invalid supervisor lane observation")
        return facts
    except Exception:
        log.debug("Supervisor lane depths are unobservable", exc_info=True)
        return None
