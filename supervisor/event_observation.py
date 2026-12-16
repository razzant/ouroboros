"""The supervisor event bus: one Manager-backed queue, two lanes, one consumer.

The bus is the ordinary ``queue.Queue`` the process-lifetime manager serves,
with these facts kept under its own mutex and nothing else:

* **Two lanes.** Every event kind rides the lane its ``EventDisposition``
  declares (``supervisor/event_taxonomy.py``): ``control`` for chat sends,
  task start/stop, admission and controls; ``telemetry`` for heartbeats, usage
  rows and ``log_event`` frames. ``get`` serves the oldest control event while
  any exists, else the oldest telemetry event, FIFO inside each lane, so a
  backlog of worker telemetry can never sit in front of an answer or a control
  (owner decision, 14 Oct 2026). Producers keep one ``put``; the single
  supervisor consumer takes one bounded batch per drain pass in that same order
  (``drain``: one manager round trip, not one per event) and hands an unserved
  tail back to the front of its lanes (``restore_front``). Nothing is re-put.
* **Pending idle inputs.** The bounded drain cannot conclude idleness while a
  fact that may change that decision is still queued, in either lane. This
  index counts only pending envelopes; it neither folds activity nor grants a
  lease. The consumer finishes dispatch before checking timeouts. A later
  enqueue is ordinary concurrent activity, not a claim about the earlier
  snapshot.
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
import logging
import queue
import time
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass
from multiprocessing.managers import SyncManager
from typing import Any

from supervisor.event_taxonomy import CONTROL_LANE, TELEMETRY_LANE, disposition_for

log = logging.getLogger(__name__)

_ACTIVITY_RUNS = 1024  # delegated runs whose delivered spans the bus keeps; the least recently put is dropped first
_ACTIVITY_SPANS = 64  # disjoint spans kept per run; the lowest, the likeliest already stored, is dropped first
activity_room_retry = contextvars.ContextVar("activity_room_retry", default=None)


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
    never change the idle inputs. Exact attempts remain the handlers' authority;
    a stale frame can delay observation only until it leaves this queue.
    """
    if not isinstance(event, dict):
        return frozenset()
    kind = str(event.get("type") or "")
    disposition = disposition_for(kind)
    if disposition is None or not disposition.idle_input:
        return frozenset()
    if kind == "send_message" and (not event.get("is_progress") or event.get("host_narration")):
        return frozenset()
    return frozenset(str(event[key]) for key in ("task_id", "parent_task_id", "root_task_id")
                     if event.get(key))


def event_lane(event: Any) -> str:
    """The lane one event rides, read from its declared disposition; undeclared kinds are control."""
    kind = str(event.get("type") or "") if isinstance(event, dict) else ""
    disposition = disposition_for(kind)
    return TELEMETRY_LANE if disposition is not None and disposition.lane == TELEMETRY_LANE else CONTROL_LANE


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
    """The manager's ordinary FIFO with two lanes and two indexes, not another bus."""

    def _init(self, maxsize: int) -> None:
        self._lanes: dict[str, deque] = {CONTROL_LANE: deque(), TELEMETRY_LANE: deque()}
        self._pending: Counter[str] = Counter()
        self._outstanding: Counter[str] = Counter()
        self._activity: OrderedDict[tuple[str, str], list[tuple[int, int]]] = OrderedDict()  # handled, bounded
        self._carrying: dict[tuple[str, str], Counter[tuple[int, int]]] = {}  # queued frames' spans, exact
        self._taken: list[tuple[tuple[str, str], list[tuple[int, int]]]] = []  # the last drain's, in flight

    def _qsize(self) -> int:
        return sum(len(lane) for lane in self._lanes.values())

    def _put(self, item: Any) -> None:
        addresses = idle_input_addresses(item)
        # Retain the addresses by value: an in-process producer may keep or
        # mutate its original dict, while the manager transport copies it.
        self._lanes[event_lane(item)].append((item, addresses, time.monotonic(), self._carry(carried_activity(item))))
        self._pending.update(addresses)
        delivery_id = outstanding_delivery_id(item)
        if delivery_id:
            self._outstanding[delivery_id] += 1
        if task_id := outstanding_answers_task(item):
            self._outstanding[answers_delivery_key(task_id)] += 1  # released by the consumer's same per-event receipt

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
        for run, spans in self._taken:
            self._activity[run] = merge_spans([*self._activity.pop(run, ()), *spans])[-_ACTIVITY_SPANS:]
            if len(self._activity) > _ACTIVITY_RUNS:
                self._activity.popitem(last=False)
        self._taken = []

    def _take(self) -> tuple:
        lane = self._lanes[CONTROL_LANE] or self._lanes[TELEMETRY_LANE]
        item, addresses, put_at, carried = lane.popleft()
        for address in addresses:
            self._pending[address] -= 1
            if not self._pending[address]:
                del self._pending[address]
        if self._carry(carried, -1):
            self._taken.append(carried)
        return item, put_at

    def _get(self) -> Any:
        self._retire()
        return self._take()[0]

    def drain(self, max_items: int) -> list:
        """Up to ``max_items`` envelopes ``(event, put_at, waited_sec)`` in ONE call, in the order that
        many consecutive ``get`` calls would serve them now: control lane first, FIFO in each lane.

        The consumer's one manager round trip per drain pass (cost law L11; one ``get_nowait``
        per event paid ~940 proxy round trips a minute on 01.11). ``put_at`` is this bus's own
        put stamp, opaque to the consumer: ``restore_front`` keeps the lane ages exact with it;
        ``waited_sec`` is the envelope's wait in the bus, put to this take, on that same clock.
        The idle-input index forgets what is taken exactly as ``get`` does; delivery membership
        is untouched (the consumer releases each send after its handler, as before).
        """
        with self.mutex:
            self._retire()
            taken, now = [self._take() for _ in range(min(max(0, int(max_items)), self._qsize()))], time.monotonic()
            taken = [(item, put_at, round(now - put_at, 3)) for item, put_at in taken]
            if taken:
                self.not_full.notify(len(taken))
        return taken

    def restore_front(self, envelopes: list) -> None:
        """Hand back the unserved tail of a ``drain``: each envelope returns to the FRONT of its
        lane, in its order, with its own put stamp and its idle-input addresses, ahead of
        everything put since — as if it had never been taken. Used when a drain pass stops at
        its time bound or a handler raises; no producer put happens, membership was never released.
        """
        with self.mutex:
            for item, put_at, *_waited in reversed(list(envelopes)):
                addresses, carried = idle_input_addresses(item), carried_activity(item)
                if carried in self._taken:  # queued again, not handled: exact until it is taken and retired
                    self._taken.remove(carried)
                self._lanes[event_lane(item)].appendleft((item, addresses, put_at, self._carry(carried)))
                self._pending.update(addresses)
            if envelopes:
                self.not_empty.notify(len(envelopes))

    def pending_idle_inputs(self) -> set[str]:
        """One atomic snapshot of addresses with an unconsumed idle input, both lanes."""
        with self.mutex:
            return set(self._pending)

    def lane_facts(self) -> dict[str, dict[str, Any]]:
        """Per lane: the envelopes waiting and the age in seconds of the oldest (None when empty)."""
        with self.mutex:
            now = time.monotonic()
            return {name: {"depth": len(lane), "oldest_age_sec": round(now - lane[0][2], 1) if lane else None}
                    for name, lane in self._lanes.items()}

    def release_delivery(self, delivery_id: str) -> None:
        """The consumer's receipt: one queued send of this id left the handler."""
        delivery_id = str(delivery_id or "")
        with self.mutex:
            if self._outstanding[delivery_id] > 1:
                self._outstanding[delivery_id] -= 1
            else:
                self._outstanding.pop(delivery_id, None)

    def delivery_outstanding(self, delivery_id: str) -> bool:
        with self.mutex:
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
        return merge_spans([*self._activity.get(run, ()), *self._carrying.get(run, ()),
                            *(span for taken, spans in self._taken if taken == run for span in spans)])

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
        with self.mutex:
            if (claim := (run, [(first, last) for first, last in spans])) in self._taken:  # the frame in flight
                self._taken.remove(claim)  # its own claim goes; another frame's of the same seqs stays
                return  # what retired was other frames' own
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


class EventQueueManager(SyncManager):
    """Same process-lifetime manager, with the supervisor's queue factory."""


EventQueueManager.register("Queue", ObservedEventQueue)


def pending_idle_observations(event_queue: Any) -> set[str] | None:
    """Read outside Q; missing/broken observation is unknown, never empty.

    No actor clock or progress fact is advanced. The domain timeout owner uses
    this only to defer its idle inference, never deadline/ceiling/owner controls.
    """
    try:
        pending = event_queue.pending_idle_inputs()
        if not isinstance(pending, (set, frozenset)) or any(not isinstance(v, str) for v in pending):
            raise ValueError("invalid supervisor event observation")
        return set(pending)
    except Exception:
        log.warning("Supervisor idle inputs are unobservable; idle decisions deferred", exc_info=True)
        return None


def delivery_outstanding(event_queue: Any, delivery_id: str) -> bool | None:
    """Is a send of this id queued or being handled? ``None`` = unobservable.

    Mirrors ``pending_idle_observations``: a bus without the membership method
    or a broken proxy answers unknown, and the caller treats unknown as "maybe
    still queued" (no copy, no attempt counted), never as absence.
    """
    try:
        outstanding = event_queue.delivery_outstanding(str(delivery_id or ""))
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
