"""The supervisor's display and diagnostic projections, written off its loop by one host duty.

Producers only mark what changed: the telemetry consumer's ``llm_usage`` handler calls ``mark_budget_dirty``
and marks its root in ``LIVE_ROOT_COSTS``; the duty watchdog captures
an overrun at detection (its duty, running time, thread stack and instant: ``journal_duty_stall``); an
owner turn's first dispatch is stamped by its observer (``update_generation_facts``). At the end of its
maintenance look the loop takes what is due (``take``: the marked roots with the RUNNING task carrying
each and a copy of the fields the projection reads, and the budget mark) and hands it to ONE coalescing
pass (``project``), the ``display-projections`` row of ``server_maintenance.HOST_DUTIES``: its latch, its
start and its stall watchdog are the other duties'. The pass does what the loop once did inline, where one
stalled ``os.replace`` of ``state.json`` (134 s) or ``os.stat`` of ``usage.sqlite`` (145.6 s) stopped owner
intake on 27.11.2026:

* the queued diagnostics, oldest first: an overrun's warning line and ``host_duty_stall`` row, then its
  ``host_duty_stall_end`` (``journal_duty_stall_end``; this duty queues its own while it holds its latch),
  each episode once and in order;
* each due root's cost figure (``LiveRootCosts.read``), published while its carrier still stands; a mark
  made during the read keeps the root due, so the figure may trail the latest mark by one read;
* the compatibility budget write (``supervisor.state.update_budget_from_usage``: the ledger read before
  STATE_LOCK, its ``(compaction_epoch, seq)`` order under it); a refused or raising write leaves the
  mark owed and its next attempt no sooner than ``BUDGET_PROJECTION_RETRY_SEC``;
* ordinary bound owner input's last activity and, independently, its latest dated zone report, including a
  report whose synchronous state write was refused;
* the after-update facts (``update_generation_facts.publish_pending``) and late sleep
  measurements, whose tree receipt can wait on a file lock.

A mark made while a pass runs is the next pass's; a pass that cannot start leaves its work due. The
state pair keeps its synchronous writer under ``locks/state.lock``. While a replace stands here, a transition
that truly needs a state write can still wait for that lock (``update_state``: 4 s), but ordinary intake need
not take it to date activity. A failed deferred stamp is logged and waits for the retry interval; the accepted
message is independent. Nothing here is admission, paid dispatch, caps or receipts (§10.28). While this duty
stands, other duties' overrun rows wait in memory: two per overrunning pass.

Each lifespan's end takes ONE last pass (``drain``), in its teardown right after the supervisor stopped and
the terminal custody was written, after the pass in flight and inside the share of the stop grace its door
gives it and the socket lines together (``server_control.finish_display_and_socket_lines``: half of what is
left, so the owned stop after it keeps the larger part): the loop's context (``bind``) gives it the budget
mark of a turn a stop or a restart ended before its look, beside the queued rows and newer after-update
facts. No pass starts after it: a duty that ends later writes its own closing row, behind what is still
queued, on its own thread (``journal_duty_stall_end``), never under the latch the restart census reads, and
one writer at a time keeps the journal in queue order. A later drain (the restart census before the store
switch, the exit, the direct re-exec) waits for that one and reads whether a pass still runs, and the store
switch refuses while one does; it takes the last pass itself only where no teardown did. A new lifespan in
this interpreter opens the duty again (``reopen``). What stays unwritten (a pass that outlived its share of
the grace or one for which no time was left) may be lost: the ledger records money, the ingress row records speech.
"""

from __future__ import annotations

import collections
import logging
import threading
import time
from datetime import datetime
from typing import Any, Callable, Deque, Dict, List, NamedTuple, Optional, Tuple

from ouroboros import consciousness_clock as clock
from ouroboros.cost_projection import LIVE_ROOT_COSTS, DueRoot
from ouroboros.deadline_utils import parse_deadline_ts
from ouroboros.process_logging import RecordHandoff
from ouroboros.runtime_limits import BUDGET_PROJECTION_RETRY_SEC
from ouroboros.server_process import DATA_DIR, log
from ouroboros.utils import utc_now_iso

DUTY_NAME = "display-projections"
LATCH = threading.Lock()  # single flight: the loop takes it before a pass starts, the pass releases it
_ROWS: Deque[Tuple[Optional[tuple], Dict[str, Any]]] = collections.deque()  # (warning line, journal row)
_ROWS_LOCK = threading.Lock()
_WRITE_LOCK = threading.Lock()  # one writer of the queue at a time, from a row's pop to its append (``_write_rows``)
_CLOSED = threading.Event()  # this lifespan's end took its last pass (``drain``): no pass starts until ``reopen``
_END = threading.Lock()  # held by the drain that takes the last pass: a later drain waits for it, then reads
_CONTEXT: Any = None  # the bound supervisor loop's event context (``bind``)
_ACTIVITY_LOCK = threading.Lock()  # memory only; never held over a state write or a wait for LATCH
_BUDGET_MARK_LOCK = threading.Lock()  # shared by the telemetry consumer, the loop and the projection duty
# The drain's own warnings are logged on a stop door's thread, which must never wait on a log sink (a write that
# stalls server.log holds its handler): they leave it through one ordered, bounded handoff, which the door's
# ``finish_record_handoffs`` waits for inside the same share (``server_control.finish_display_and_socket_lines``).
_DRAIN_LOG = RecordHandoff(f"{DUTY_NAME}-drain-log")


class OwnerZone(NamedTuple):
    fact: Dict[str, Any]
    sent: datetime
    sender: Optional[Tuple[int, int]]  # None for the local owner; otherwise the existing external zone authority


class OwnerActivity(NamedTuple):
    owner: Tuple[str, int, int]  # initialization and established primary binding; no new binding is made here
    at: datetime
    context: Any
    zone: Optional[OwnerZone]


_ACTIVITY: Optional[OwnerActivity] = None  # bounded unpublished refresh, not custody of the input
_ACTIVITY_RETRY_AT = 0.0


class ProjectionWork(NamedTuple):
    """What the loop found due, taken on the loop: nothing in it is shared with the live RUNNING map."""

    drive_root: Any
    roots: Tuple[DueRoot, ...]
    budget: Optional[Callable[[], None]]  # the compatibility write and where its outcome goes, when due
    activity: Optional[OwnerActivity] = None


def bind(ctx: Any) -> None:
    """Bind the event context before intake. A new supervisor does not inherit a prior one's mark."""
    global _CONTEXT, _ACTIVITY, _ACTIVITY_RETRY_AT
    with _ACTIVITY_LOCK:
        _CONTEXT, _ACTIVITY = ctx, None
        _ACTIVITY_RETRY_AT = 0.0


def reopen() -> None:
    """A lifespan starts in this interpreter (``server.lifespan``): the duty an earlier lifespan's end closed opens
    again, with no loop context until its supervisor binds one. A pass that end left unjoined keeps the latch until
    it ends, so nothing runs beside it."""
    global _CONTEXT, _ACTIVITY
    with _ACTIVITY_LOCK:
        _CONTEXT, _ACTIVITY = None, None
        _CLOSED.clear()


def _activity_owner(state: dict) -> Optional[Tuple[str, int, int]]:
    from supervisor.state import CURRENT_QUALITIES, STATE_READ_KEY, control_value

    if STATE_READ_KEY in state:
        read = state[STATE_READ_KEY]
        if not isinstance(read, dict) or read.get("source") != "primary" or read.get("quality") not in CURRENT_QUALITIES:
            return None  # recovery of an unrelated switch is fine; a backup observation is not a current primary
    identity = state.get("initialization_id")
    known_id, user = control_value(state, "owner_id")
    known_chat, chat = control_value(state, "owner_chat_id")
    if (isinstance(identity, str) and identity and known_id and known_chat
            and type(user) is int and type(chat) is int and user > 0 and chat > 0):
        return identity, user, chat
    return None


def _primary_sender_before_external_binding(state: dict, owner: Tuple[str, int, int], sender: Any) -> bool:
    from supervisor.state import control_value

    return (sender is not None and all(type(value) is int for value in sender) and sender == owner[1:]
            and control_value(state, "owner_external_id") == (True, None)
            and control_value(state, "owner_external_chat_id") == (True, None))


def _zone_owner(state: dict, sender: Optional[Tuple[int, int]]) -> bool:
    if sender is None:
        return True
    from ouroboros.server_control import external_owner_binding

    known, owner, pair = external_owner_binding(state)
    return known and owner is not None and pair == sender


def _remember_activity(ctx: Any, state: dict, owner: Tuple[str, int, int], instant: datetime,
                       zone: Optional[OwnerZone], *, routine: bool = False) -> Optional[OwnerActivity]:
    global _ACTIVITY, _ACTIVITY_RETRY_AT
    with _ACTIVITY_LOCK:
        if ctx is not _CONTEXT or (routine and _CLOSED.is_set()):
            return None
        if _ACTIVITY is not None and _ACTIVITY.owner == owner:
            instant = max(instant, _ACTIVITY.at)
            prior = _ACTIVITY.zone
            if zone is None:
                zone = prior
            elif prior is not None and _zone_owner(state, prior.sender):
                if routine and zone.sent == prior.sent and zone.fact != prior.fact:
                    return None  # equal-time but distinct reports keep their synchronous attempt
                if prior.sent > zone.sent:
                    zone = prior
        else:
            _ACTIVITY_RETRY_AT = 0.0
        _ACTIVITY = OwnerActivity(owner, instant, ctx, zone)
        return _ACTIVITY


def record_owner_activity(ctx: Any, state: dict, at: str, bind_owner: Callable[[dict], None], *, ordinary: bool,
                          sender: Optional[Tuple[int, int]], owns_zone: bool,
                          metadata: Any, accepted: Any, message: Any) -> None:
    """Keep first contact, commands and new zones synchronous. Only their dated zone evidence can retry later.

    For activity alone, a confirmed primary pair can predate registration of the separate external command slot.
    The caller owns the actual command/binding decisions and the source for a zone report.
    """
    from supervisor.state import StateUnavailable

    owner, instant = _activity_owner(state), parse_deadline_ts(at)
    raw_zone = clock.reported_timezone(metadata, accepted) if owns_zone else None
    report, sent = clock.owner_zone_report(raw_zone, message, at) if raw_zone not in (None, "") else (None, None)
    zone = OwnerZone(report, sent or instant, sender) if report is not None and instant is not None else None
    if ordinary and owner is not None and instant is not None:
        held = state.get(clock.OWNER_ZONE_STATE_KEY)
        unchanged = (zone is not None and sent is not None and isinstance(held, dict)
                     and held.get("zone") == zone.fact["zone"]
                     and (sent != clock.zone_report_time(held) or zone.fact == held))
        routine = raw_zone in (None, "") or unchanged
        if routine and (owns_zone or _primary_sender_before_external_binding(state, owner, sender)):
            if _remember_activity(ctx, state, owner, instant, zone, routine=True) is not None:
                return

    saved, entered = None, False

    def stamp(live: dict) -> None:
        nonlocal saved, entered
        entered = True
        live_owner = _activity_owner(live)
        same_owner = ((owner is None or owner == live_owner)
                      and state.get("initialization_id") == live.get("initialization_id"))
        if owns_zone and same_owner and _zone_owner(live, sender):
            if zone is not None and instant is not None and live_owner is not None:
                # Publish the order while holding the state writer's lock, before an old pass can acquire it.
                # This is also the retry mark if either file cannot be replaced.
                saved = _remember_activity(ctx, live, live_owner, instant, zone)
            _fold_zone(live, saved or _pending_activity(ctx))
            if saved is None and report is not None:
                clock.note_owner_zone(live, report, sent)
        bind_owner(live)
        _stamp_activity_date(live, saved.at.isoformat() if saved is not None else at)

    try:
        ctx.update_state(stamp)
    except StateUnavailable as exc:
        if not entered and owner is not None and instant is not None and zone is not None and sent is not None:
            _remember_activity(ctx, state, owner, instant, zone)
        log.warning("Owner activity not stamped: %s (primary_written=%s)", exc, exc.primary_written)
    else:
        _retire_activity(saved)


def _fold_zone(live: dict, mark: Optional[OwnerActivity]) -> None:
    if (mark is not None and (zone := mark.zone) is not None and mark.owner == _activity_owner(live)
            and _zone_owner(live, zone.sender)):
        clock.note_owner_zone(live, zone.fact, zone.sent)


def _pending_activity(ctx: Any) -> Optional[OwnerActivity]:
    with _ACTIVITY_LOCK:
        return _ACTIVITY if ctx is _CONTEXT else None


def owner_clock_state(drive_root: Any, read: Callable[[], dict]) -> dict:
    """Freeze the wake's clock evidence, including a report still waiting or being written by the duty."""
    with _ACTIVITY_LOCK:
        mark = _ACTIVITY if getattr(_CONTEXT, "DRIVE_ROOT", None) == drive_root else None
    live = read()
    _fold_zone(live, mark)
    return live


def _activity_mark(ctx: Any, *, draining: bool = False) -> Optional[OwnerActivity]:
    with _ACTIVITY_LOCK:
        return _ACTIVITY if ctx is _CONTEXT and (draining or time.monotonic() >= _ACTIVITY_RETRY_AT) else None


class _ObsoleteActivity(Exception):
    """No stamp from the preceding installation or owner may be published."""


def _stamp_activity_date(live: dict, at: str) -> None:
    """Both intake and its deferred writer advance this display date without moving its clock backwards."""
    latest = parse_deadline_ts(live.get("last_owner_message_at"))
    instant = parse_deadline_ts(at)
    if instant is not None and (latest is None or instant > latest):
        live["last_owner_message_at"] = at


def _retire_activity(mark: Optional[OwnerActivity]) -> None:
    global _ACTIVITY
    with _ACTIVITY_LOCK:
        if _ACTIVITY is mark:
            _ACTIVITY = None


def _write_owner_activity(activity: OwnerActivity) -> None:
    from supervisor.state import StateUnavailable

    global _ACTIVITY_RETRY_AT
    selected = None

    def stamp(live: dict) -> None:
        nonlocal selected
        mark = _pending_activity(activity.context)
        if mark is None or mark.owner != activity.owner:
            raise _ObsoleteActivity  # the turn has since written it or moved to another owner
        selected = mark
        if mark.owner != _activity_owner(live):
            raise _ObsoleteActivity
        _stamp_activity_date(live, mark.at.isoformat())
        _fold_zone(live, mark)

    try:
        activity.context.update_state(stamp)
    except _ObsoleteActivity:
        pass
    except Exception as exc:
        with _ACTIVITY_LOCK:
            if activity.context is _CONTEXT and _ACTIVITY is not None and _ACTIVITY.owner == activity.owner:
                _ACTIVITY_RETRY_AT = time.monotonic() + BUDGET_PROJECTION_RETRY_SEC
        if not isinstance(exc, StateUnavailable):
            raise  # recovery's journal append can raise here; project logs the original exception
        log.warning("Owner activity not stamped: %s (primary_written=%s)", exc, exc.primary_written)
        return  # keep the mark; even a primary-only success still owes the paired write
    _retire_activity(selected)


def take(ctx: Any) -> Optional[ProjectionWork]:
    """Take due roots and budget on the loop. The activity mark stays visible until its paired write succeeds."""
    from ouroboros import owner_wait_store, update_generation_facts

    drive_root = getattr(ctx, "DRIVE_ROOT", None)
    roots = LIVE_ROOT_COSTS.take(getattr(ctx, "RUNNING", None), drive_root)
    budget = _take_budget_mark(ctx)
    activity = _activity_mark(ctx)
    if (roots or budget is not None or activity is not None or _rows_queued() or update_generation_facts.pending()
            or owner_wait_store.sleep_measurements_pending()):
        return ProjectionWork(drive_root, roots, budget, activity)
    return None


def mark_budget_dirty(ctx: Any) -> None:
    """Coalesce a usage observation into this context's next compatibility projection."""
    with _BUDGET_MARK_LOCK:
        ctx.budget_projection_dirty = True


def _take_budget_mark(ctx: Any) -> Optional[Callable[[], None]]:
    """Take and clear a due mark under the producer's lock, before doing any ledger I/O.

    A mark that arrives during the write stays owed. A failed write rearms it with the retry bound.
    The caller holds the projection latch, independently of the memory-only mark lock."""
    with _BUDGET_MARK_LOCK:
        if not getattr(ctx, "budget_projection_dirty", False):
            return None
        if time.monotonic() < float(getattr(ctx, "budget_projection_retry_at", 0.0) or 0.0):
            return None
        ctx.budget_projection_dirty = False

    def write() -> None:
        now = time.monotonic()
        try:
            written = ctx.update_budget_from_usage({}) is not False
        except Exception:
            written = False
            log.error("Compatibility budget projection update failed; retrying in %.0fs",
                      BUDGET_PROJECTION_RETRY_SEC, exc_info=True)
        else:
            if not written:
                log.warning("Compatibility budget projection not written (ledger marker unknown or stale); "
                            "retrying in %.0fs", BUDGET_PROJECTION_RETRY_SEC)
        with _BUDGET_MARK_LOCK:
            ctx.budget_projection_retry_at = 0.0 if written else now + BUDGET_PROJECTION_RETRY_SEC
            if not written:
                ctx.budget_projection_dirty = True

    return write


def dispatch(ctx: Any, start: Callable[..., bool], busy: Callable[[Any, float], None],
             duty_of: Optional[Callable[[Any], Optional[Dict[str, Any]]]] = None) -> None:
    """The tick's look, on the loop (``server_maintenance``): a pass still running is the watchdog's
    (``busy`` journals it once past the projection's retry bound); otherwise, when anything is due, one
    pass starts with the snapshot taken here (``duty_of``: its watchdog entry, which it closes itself).
    A start that fails has released the latch; its work is due again. A look that raises frees the latch
    for the next tick's; after the last pass nothing starts."""
    if not LATCH.acquire(blocking=False):
        busy(LATCH, BUDGET_PROJECTION_RETRY_SEC)
        return
    try:
        work = None if _CLOSED.is_set() else take(ctx)
    except Exception:
        log.warning("The display projections' look failed; the next tick looks again", exc_info=True)
        work = None
    if work is None:
        LATCH.release()
    elif not start(LATCH, DUTY_NAME, project, (work, LATCH, duty_of)):
        LIVE_ROOT_COSTS.restore(work.roots)
        if work.budget is not None:
            mark_budget_dirty(ctx)


def project(work: Optional[ProjectionWork], latch: Any = None,
            duty_of: Optional[Callable[[Any], Optional[Dict[str, Any]]]] = None) -> None:
    """ONE pass, off the loop: queued rows, due root figures, budget, owner activity, then after-update
    facts. A step that raises is logged and the next one still runs. Last, still holding its latch, a watched
    pass queues its own closing row (its watchdog entry, ``duty_of``), so the last pass, which reads the queued
    rows under that latch (``drain``), finds it; then it releases the latch, and after the lifespan's last pass,
    when no pass writes again, writes the queue itself on this thread: a census read meanwhile finds no pass."""
    from ouroboros import owner_wait_store, update_generation_facts

    steps: List[Tuple[str, Callable[[], None]]] = [("journal rows", _write_rows)]
    if work is not None:
        steps.append(("root cost figures", lambda: LIVE_ROOT_COSTS.read(work.roots, work.drive_root)))
        if work.budget is not None:
            steps.append(("budget projection", work.budget))
        if work.activity is not None:
            steps.append(("owner activity", lambda: _write_owner_activity(work.activity)))
    steps.append(("after-update facts", update_generation_facts.publish_pending))
    steps.append(("sleep measurements", lambda: owner_wait_store.retry_wait_writes(measurements=True)))
    try:
        for name, step in steps:
            try:
                step()
            except Exception:
                log.warning("Display projection step failed: %s", name, exc_info=True)
    finally:
        queued = False
        try:
            if latch is not None and duty_of is not None and (duty := duty_of(latch)) is not None:
                queued = _queue_duty_stall_end(duty)
        finally:
            if latch is not None:
                latch.release()
        if queued and _CLOSED.is_set():
            _write_rows()


def journal_duty_stall(duty: Dict[str, Any], cadence_sec: float, stack: List[str], flags: Dict[str, Any]) -> None:
    """At detection, on the loop (``server_maintenance._duty_busy``): the episode as it stands now becomes its
    warning line and ``host_duty_stall`` row, queued for the pass, and the per-duty count of the after-update
    facts moves in memory. Under the queue's lock an onset is queued before its end, or not at all when the pass
    ended while its stack was read: no stall row stands without its closing row."""
    running = round(time.time() - duty["since"], 1)
    row = {"ts": utc_now_iso(), "type": "host_duty_stall", "duty": duty["name"], "running_sec": running,
           "cadence_sec": cadence_sec, **flags, **({"stack": stack} if stack else {})}
    line = ("Off-loop duty %s has run %.0fs, past its %.0fs cadence; its thread is at: %s",
            duty["name"], running, cadence_sec, stack[-1] if stack else "(stack unavailable)")
    with _ROWS_LOCK:
        if duty.get("ended"):
            return
        duty["alerted"] = True
        _ROWS.append((line, row))
    try:
        from ouroboros.update_generation_facts import observe_duty_overrun

        observe_duty_overrun(duty["name"])  # once per alerted pass: the after-update facts count it
    except Exception:
        log.debug("generation duty observation failed", exc_info=True)


def journal_duty_stall_end(duty: Dict[str, Any]) -> None:
    """A pass ended, on its own thread once its latch was released (``server_maintenance._duty_ended``): an alerted
    one's closing row is queued behind its onset row, once. After the lifespan's last pass (``drain``) no pass writes
    the queue again, so that thread writes it itself, its onset first, holding no latch a later drain reads (the
    restart census); this duty's own pass does the same, queueing under its latch and writing after it (``project``)."""
    if _queue_duty_stall_end(duty) and _CLOSED.is_set():
        _write_rows()


def _queue_duty_stall_end(duty: Dict[str, Any]) -> bool:
    """An alerted pass's closing row, queued behind its onset row, once: True when this call queued it."""
    with _ROWS_LOCK:
        if duty.get("ended"):
            return False
        duty["ended"] = True
        if duty["alerted"]:
            _ROWS.append((None, {"ts": utc_now_iso(), "type": "host_duty_stall_end", "duty": duty["name"],
                                 "running_sec": round(time.time() - duty["since"], 1)}))
        return duty["alerted"]


def _rows_queued() -> bool:
    with _ROWS_LOCK:
        return bool(_ROWS)


def _write_rows() -> None:
    """The queued lines and rows, oldest first, by one writer at a time from each row's pop to its append (the pass;
    after the last pass also a duty that ended, ``journal_duty_stall_end``), so the journal keeps the queue's order;
    a row that cannot be written is logged at debug and dropped, as the loop's own append dropped it."""
    from supervisor.state import append_jsonl

    while True:
        with _WRITE_LOCK:
            with _ROWS_LOCK:
                if not _ROWS:
                    return
                line, row = _ROWS.popleft()
            if line:
                log.warning(*line)
            try:
                append_jsonl(DATA_DIR / "logs" / "supervisor.jsonl", row)
            except Exception:
                log.debug("%s row failed", row.get("type"), exc_info=True)


def drain(deadline: Optional[float] = None) -> bool:
    """A lifespan's end: its teardown, right after the supervisor stopped and the terminal custody was written
    (``server_control.finish_display_and_socket_lines``), then the restart census before the store switch, the exit
    and the direct re-exec (``server_control.drain_display_projections``). The first call closes the duty, so no pass
    starts after it until a new lifespan (``reopen``), waits for a pass in flight, then runs the last pass: the bound
    context's due budget and pending activity (``bind``), queued rows and after-update facts, again while rows arrive
    meanwhile (an overrun the watchdog still found); root figures are heartbeat display and end with the process. A
    later call waits for that first one to end, then only reads whether a pass still runs; Panic waits for nothing.
    Each caller waits until its ``deadline`` at most (monotonic: the share of the stop grace its door takes, half of
    what is left, ``server_control``; without a started grace no last pass runs), and no pass starts that there is no
    time left to wait for; its warnings never wait on a log sink (``_DRAIN_LOG``). True when no pass is left running:
    one that is stays unjoined, its unwritten work the exit's loss."""
    from ouroboros import update_generation_facts
    from ouroboros.server_control import panic_termination_requested

    if panic_termination_requested():
        return not LATCH.locked()
    wait = max(0.0, deadline - time.monotonic()) if deadline is not None else 0.0
    cutoff = time.monotonic() + wait
    if not _END.acquire(timeout=wait):
        return False  # the drain taking the last pass outlived this caller's share: a pass may still run
    try:
        with _ACTIVITY_LOCK:
            first = not _CLOSED.is_set()
            _CLOSED.set()
            ctx = _CONTEXT
        if not first or wait <= 0.0:
            return not LATCH.locked()  # a later call reads what the first left; without a grace no last pass runs
        if not LATCH.acquire(timeout=max(0.0, cutoff - time.monotonic())):
            _DRAIN_LOG.log(log, logging.WARNING,
                           "The display projections' pass outlived its share of the stop grace; it stays unjoined")
            return False
        budget = _take_budget_mark(ctx) if ctx is not None else None
        activity = _activity_mark(ctx, draining=True)
        while budget is not None or activity is not None or _rows_queued() or update_generation_facts.pending():
            if not _start_last_pass(ProjectionWork(None, (), budget, activity), cutoff, ctx):
                return True
            budget, activity = None, None
            if not LATCH.acquire(timeout=max(0.0, cutoff - time.monotonic())):
                _DRAIN_LOG.log(log, logging.WARNING, "The display projections' last pass outlived its share of the "
                               "stop grace; its rest stays unwritten")
                return False
        LATCH.release()
        return True
    finally:
        _END.release()


def _start_last_pass(work: ProjectionWork, cutoff: float, ctx: Any) -> bool:
    """One last pass off the caller's thread, which releases the latch the caller holds when it ends. None starts when
    no time is left to wait for it (``cutoff``) or no thread starts: the latch is released and a taken mark is owed
    again, its work unwritten. False when none started."""
    try:
        if time.monotonic() < cutoff:
            threading.Thread(target=project, args=(work, LATCH),
                             name=f"{DUTY_NAME}-drain", daemon=True).start()
            return True
        _DRAIN_LOG.log(log, logging.WARNING, "No time is left in the stop grace to wait for the display projections' "
                       "last pass; its work stays unwritten")
    except Exception:
        _DRAIN_LOG.log(log, logging.WARNING, "The display projections' last pass could not start; its work stays "
                       "unwritten", exc_info=True)
    LATCH.release()
    if work.budget is not None:
        mark_budget_dirty(ctx)
    return False
