"""What the body tells a held run's owner while the run works: its speech and the engine's reach.

A delegated run once spoke to the owner only while its author sat in ``delegate_wait``'s supervising
tick, which alone told the owner the engine had stopped answering; that tick is gone (``delegate_wait``
is a sleep on runs). The body (``delegate_collection.BodyRuntime``) observes every held run whoever
waits, so both are its own here, one owner each (pool-capacity D3), and its journal read is the only
one made for a run:

* **Speech.** A run the body observes, whose task is live (running, queued or asleep, or a direct
  turn), has one stream of its journal open (``gateways.claudexor_run_events``; the compact wait
  carries no speech) on a transport and thread of its own that only receive. It stays open between beats: an
  engine takes in one new connection per turn of its loop, so one per run and beat would keep a slow engine
  silent for everybody. One speech thread per body (``Feed.speak``) publishes what arrived once per beat, a journal's
  last words at its end: a run's events become one typed record, or consecutive records where skipped seqs would need
  more gap names than one record carries (``delegate_activity._frames``), each handed over by
  ``delegate_progress.emit_stream``; what the bus did not take is offered again from memory. The body's looks only hand
  that thread their listing, so one held up by the queue or a store delays no speech. A stream that broke is opened
  again after the last seq received, at most once per beat. A journal that ended is not, while the run is followed:
  until custody records that end the body asks for the run by its address (``Feed.ended``), so it hears it also when
  its shared watch goes unanswered. A new body resumes at the last retained range (re-read once: a reader keeps each
  seq once). After the body records the run's terminal the stream stays until the journal's end or a whole beat that
  brings nothing; a broken one is opened once more, and not again unless that brought something, however long the
  engine took. Words in hand when the task is over are offered to its card once more. An engine without the stream, or
  a journal the engine refused for good (``journal_refused``: what it served is shown first, it is never read again),
  keeps the window view: each detail the body reads gives the record of its new timeline rows (``delegate_progress.emit``).
* **Engine unreachable.** A pass nothing answered (a socket that carried nothing, never a slow read or
  a refusal) opens one episode; the first answer closes it. Each live task holding an observed run hears
  both once per episode through its own progress channel.
* **My human's words owed to a run.** Frames the host's placement at receipt left pending (the engine
  did not answer then, or the send's outcome was unknown) are sent by the body once the engine answers
  the run again, on its own observation pass (``delegate_message_store.replay_frames``); the starter's
  round top stays the idempotent catch-up.
* **The parent's view.** A dated record of what the body last saw of a held run
  (``state/delegate_observation/<run_id>.json``, about 300 bytes; ``read_observation``): written
  only when the run's state or question changed, or the engine stopped or resumed answering it
  (the outage class above), with the time that began, never once per read; removed once the run
  settled or left the held set (a new body sweeps what an earlier one left). A reader holding no body
  (a worker's roster) says it in past words only (``recorded_activity``).

A frame reaches the owner as its worker's progress frame does (``Agent._emit_progress``): one
``send_message`` progress event on the supervisor's bus, with the task's chat and lineage.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import pathlib
import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, Iterable, Optional

from ouroboros.gateways.claudexor_run_events import RunEventsRead, cut_run_events, receive_run_events
from ouroboros.utils import atomic_write_json
from supervisor.event_observation import PROGRESS_ANCESTORS_FIELD, progress_ancestors

log = logging.getLogger(__name__)
_TICK_SEC = 3  # the body's observation beat
_OBSERVATION_CURRENT_SEC = 4 * _TICK_SEC

_UNREACHABLE = "daemon_unreachable"  # the gateway's reason for a read nothing answered (``_observation_reason``)
_KEPT = ("task_id", "invocation_id", "run_state", "waiting_on_user", "async_questions_only", "answered",
         "reason")  # what a record says


def _observation_dir(root: Any) -> pathlib.Path:
    return pathlib.Path(root) / "state" / "delegate_observation"


def observation_path(root: Any, run_id: str) -> pathlib.Path:
    return _observation_dir(root) / f"{run_id}.json"


def read_observation(root: Any, run_id: str) -> tuple:
    """``(record, "")`` of the body's latest record of a run, else ``(None, why)``: one read with no lock and no
    retry, so a missing or racing file (Windows ``os.replace``) is the fact ``unknown``."""
    try:
        record = json.loads(observation_path(root, run_id).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, "no_observation_record"
    except (OSError, ValueError):
        return None, "unreadable"
    return (record, "") if isinstance(record, dict) else (None, "unreadable")


def forget_observations(root: Any, run_ids: Iterable[str]) -> None:
    """Remove the records of runs that settled or left the held set (``Feed.refresh``)."""
    for run_id in run_ids:
        try:
            observation_path(root, run_id).unlink(missing_ok=True)
        except OSError:
            log.debug("Observation record of %s not removed; the next pass retries", run_id, exc_info=True)


def _bus() -> Any:
    from supervisor.workers import get_event_q

    return get_event_q(create=False)


def live_tasks(task_ids: Iterable[str]) -> Dict[str, Dict[str, Any]]:
    """The live tasks among ``task_ids`` and where their frames go: a running task's row, a queued or
    sleeping one's pending row, a direct turn's registry entry. A task nobody runs or holds has no card
    to speak into. One look at the queue for the lot, never under the body's own lock."""
    from ouroboros.subagent_messages import initiator_meta, subagent_message_meta
    from supervisor import queue as q
    from supervisor.active_activity import get_direct_activity_registry

    wanted, rows = {str(task_id) for task_id in task_ids if task_id}, {}
    if wanted:
        with q._queue_lock:
            for task_id in wanted:
                meta = q.RUNNING.get(task_id)
                if isinstance(meta, dict) and isinstance(meta.get("task"), dict):
                    rows[task_id] = meta["task"]
            missing = wanted - set(rows)
            if missing:  # one pass over the pending rows, memory only (no I/O under the queue lock)
                rows.update((str(row.get("id")), row) for row in q.PENDING
                            if isinstance(row, dict) and str(row.get("id") or "") in missing)
        registry = get_direct_activity_registry()
        for task_id in wanted - set(rows):
            turn = registry.get(task_id)
            if turn is not None:  # its metadata as its own progress binder reads it
                metadata = getattr(getattr(turn, "actor", None), "_current_task_metadata", None)
                rows[task_id] = {**(metadata if isinstance(metadata, dict) else {}), "id": task_id,
                                 "chat_id": turn.chat_id, "_is_direct_chat": True}
    from ouroboros.terminal_time import source_task_attempt

    targets = {}
    for task_id, row in rows.items():
        meta = subagent_message_meta(row, task_id=task_id, event="progress")
        meta.update(initiator_meta(row))
        targets[task_id] = {"chat_id": row.get("chat_id"), "meta": meta, "attempt": source_task_attempt(row),
                            "direct": bool(row.get("_is_direct_chat")), PROGRESS_ANCESTORS_FIELD: progress_ancestors(row)}
    return targets


def publisher(task_id: str, target: Dict[str, Any]):
    """The task's progress channel as its worker binds it (``Agent._emit_progress``): one call, one event."""
    from ouroboros.subagent_messages import delegated_activity_meta, executor_observation_meta
    from ouroboros.utils import utc_now_iso

    def emit(text: str, *, incident=None, executor_observation=None, delegated_activity=None) -> None:
        meta = {**(incident or {}), **target["meta"]}
        if executor_observation is not None and (observation := executor_observation_meta(
                executor_observation, task_id=task_id, task_attempt=target["attempt"])):
            meta["executor_observation"] = observation
        if delegated_activity is not None and (activity := delegated_activity_meta(
                delegated_activity, task_id=task_id)):
            meta["delegated_activity"] = activity
        meta["narration"] = False
        _bus().put({"type": "send_message", "chat_id": target["chat_id"], "text": f"💬 {text}",
                    "format": "markdown", "is_progress": True, "role": "system", "system_type": "host_progress",
                    "task_id": task_id, "ts": utc_now_iso(), "progress_meta": meta,
                    **({PROGRESS_ANCESTORS_FIELD: ancestors} if (ancestors := target.get(PROGRESS_ANCESTORS_FIELD)) else {}),
                    **({"task_attempt": target["attempt"]} if target["attempt"] is not None else {}),
                    **({"_is_direct_chat": True} if target["direct"] else {})})
    return emit


def _context(root: pathlib.Path, entry: Any, target: Dict[str, Any], handed: list) -> SimpleNamespace:
    """The run's task as the activity reader addresses it, with a channel that counts what it handed over."""
    emit = publisher(entry.task_id, target)

    def counted(text: str, **meta: Any) -> None:
        emit(text, **meta)
        handed.append(meta.get("delegated_activity"))
    return SimpleNamespace(task_id=entry.task_id, drive_root=str(root), task_metadata={},
                           task_attempt=target["attempt"], emit_progress_fn=counted)


def journal_refused(entry: Any) -> bool:
    """The engine refused this run's journal for good (``retryable: false``, as after retention): it is not read again."""
    from ouroboros import delegate_activity

    return delegate_activity._memo(entry.task_id, entry.run_id).refused is not None


def journal_listed(gateway: Any) -> Optional[bool]:
    """Whether this engine serves a run's own journal, from what this process already knows: no request
    (the body's observation pass reads the catalog first); ``None`` while nobody asked this engine."""
    from ouroboros.gateways.claudexor_run_events import RUN_EVENTS_OPERATION, route_known

    if gateway is None or not getattr(gateway, "engine_version", "") \
            or not callable(getattr(gateway, "open_run_events", None)):
        return False
    return route_known(gateway, RUN_EVENTS_OPERATION)


@dataclass
class _Cursor:
    """Where one run's window view was shown to and its last timeline (an engine without the stream)."""
    seq: Optional[int] = None
    window: Any = None


class _Tail:
    """One followed run's journal. Its receiver thread writes ``read`` while a stream is open."""

    def __init__(self, entry: Any, target: Dict[str, Any]) -> None:
        self.entry = entry
        self.target = target  # where its words go: to the attempt of its task they were received under
        self.read = RunEventsRead()  # received and not handed over yet
        self.shown: Optional[int] = None  # the last seq handed over; None before the first opening
        self.thread: Optional[threading.Thread] = None  # the receiver, alive while its stream is
        self.response: Any = None  # the open stream
        self.heard = self.broke = None  # the journal's cursor at the last beat: of the open stream, of a broken one
        self.left = False

    @property
    def closed(self) -> bool:
        return self.thread is None or not self.thread.is_alive()

    def quiet(self) -> bool:
        """At a beat: whether an open stream brought nothing since the last one, or a broken one nothing by the opening
        made for it since, however long its answer took. An opening still unanswered says neither."""
        if self.closed:
            before, self.broke, self.heard = self.broke, self.read.through_seq, None
            return self.broke == before
        before, self.heard = self.heard, None if self.response is None else self.read.through_seq
        return self.heard is not None and self.heard == before

    def opened(self, response: Any) -> None:
        self.response = response
        if self.left:
            cut_run_events(response)

    def let_go(self) -> None:
        self.left = True  # first: a stream that opens now is cut by ``opened``
        if (response := self.response) is not None:
            cut_run_events(response)


class Feed:
    """One body generation's speech and reach duties (the module docstring)."""

    def __init__(self, root: Any) -> None:
        self.root = pathlib.Path(root)
        self.lock = threading.Lock()
        self.held: Dict[str, Any] = {}  # the body's last listing: run id -> ``_Held``
        self.live: Dict[str, Dict[str, Any]] = {}  # the live tasks of the observed and followed runs
        self.tails: Dict[str, _Tail] = {}  # the followed runs, the speech thread's own (``speak``)
        self.wake = threading.Event()  # the speech thread has something to do before its beat
        self.windows: Dict[str, _Cursor] = {}
        self.outage: Optional[tuple] = None  # the open episode: (its UTC start, its millisecond stamp)
        self.told: set = set()  # tasks told of the open episode
        self.placing: Dict[str, Any] = {}  # run id -> its send in flight
        self.record_lock = threading.Lock()  # one record write at a time (``record``)
        self.recorded: Dict[str, Dict[str, Any]] = {}  # run id -> the record this body wrote or read
        self.answered_at: Dict[str, float] = {}  # run id -> wall time of its latest answered read
        self.swept = False  # whether this body removed the records an earlier one left

    def refresh(self, held: Dict[str, Any]) -> None:
        """The body's latest listing, and the live tasks (with a chat their frames can go to: a worker drops a
        frame without one) of the runs it observes and of those still draining their journal."""
        targets = live_tasks({run.entry.task_id for run in held.values() if run.observe}
                             | {tail.entry.task_id for tail in list(self.tails.values())})
        with self.lock:
            self.held = held
            self.live = {task_id: target for task_id, target in targets.items() if target["chat_id"] is not None}
            for run_id in set(self.windows) - set(held):
                del self.windows[run_id]
            self.placing = {run_id: job for run_id, job in self.placing.items() if run_id in held}
        self.wake.set()
        with self.record_lock:  # the parent lists open runs only: a settled or released run's record goes
            known = set(self.recorded)
            if not self.swept:
                try:
                    known |= {name[:-5] for name in os.listdir(_observation_dir(self.root)) if name.endswith(".json")}
                except OSError:
                    pass
                self.swept = True
            gone = [rid for rid in known if rid not in held or held[rid].entry.settled]
            forget_observations(self.root, gone)
            for run_id in gone:
                self.recorded.pop(run_id, None)
                self.answered_at.pop(run_id, None)

    def record(self, entry: Any, fact: Dict[str, Any], error: Any = None) -> None:
        """Keep what one read saw of a held run for its parent (``read_observation``) when it changed: the run's
        state and question as read, or that the engine stopped answering (the outage class ``reached`` tells the
        owner), dated by when that began. A slow read or a refusal says nothing; nothing is written per read."""
        now = time.time()
        if error is not None and (fact["answered"] or str(getattr(error, "observation_reason", "") or "")
                                  != _UNREACHABLE):
            return
        with self.record_lock:
            last = self.recorded.get(entry.run_id)
            if last is None:
                last = read_observation(self.root, entry.run_id)[0] or {}
            new = {"run_id": entry.run_id, "task_id": entry.task_id, "invocation_id": entry.invocation_id,
                   "run_state": fact["run_state"], "waiting_on_user": fact["waiting_on_user"],
                   "async_questions_only": bool(fact.get("async_questions_only")),
                   "answered": error is None, "reason": "" if error is None else _UNREACHABLE}
            if error is None:
                self.answered_at[entry.run_id] = now
            elif last.get("invocation_id") == entry.invocation_id:  # unanswered: its last answered state stands
                new.update(run_state=str(last.get("run_state") or ""), waiting_on_user=bool(last.get("waiting_on_user")),
                           async_questions_only=bool(last.get("async_questions_only")))
            if all(new[key] == last.get(key) for key in _KEPT):
                self.recorded[entry.run_id] = last
                return
            answered = self.answered_at.get(entry.run_id)
            new.update(since=_iso(now), last_answered_at=_iso(answered) if answered is not None
                       else str(last.get("last_answered_at") or ""))
            try:
                path = observation_path(self.root, entry.run_id)
                path.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_json(path, new)
            except OSError:
                log.debug("Observation record of %s unwritten; the next change writes it", entry.run_id, exc_info=True)
                return
            self.recorded[entry.run_id] = new

    def place(self, runtime: Any, held: Dict[str, Any]) -> None:
        """Derive demand from durable frames on every pass, including after restart or a receipt in another
        process. Send once the engine answers: one job per run, idempotent with the starter's round top."""
        from ouroboros.delegate_message_store import pending_runs, replay_frames

        pending = pending_runs(self.root, held)
        with self.lock:
            due = [run_id for run_id in pending if run_id not in self.placing or self.placing[run_id].done()]
        for run_id in due:
            if runtime.observation(run_id).get("answered"):
                with self.lock:
                    self.placing[run_id] = runtime.observers.submit(replay_frames, self.root, held[run_id].entry)

    def ended(self, run_id: str) -> bool:
        """Whether the run's journal said it ended: it is not opened again while the body observes the run."""
        return (tail := self.tails.get(run_id)) is not None and tail.read.ended

    def speak(self, runtime: Any) -> None:
        """The body's one speech thread, which alone owns ``tails``: a round over the last listing at every beat, and one
        at each look of the body and each journal's end for what waits for no beat. It ends with the body, cutting every
        stream and waiting for none."""
        due = 0.0
        while runtime.active:
            self.wake.clear()
            if beat := (now := time.monotonic()) >= due:
                due = now + _TICK_SEC
            for run_id, run in {**dict.fromkeys(self.tails), **self.held}.items():
                try:
                    if runtime.active:
                        self.tend(runtime, run_id, run, beat)
                except Exception:
                    log.warning("Speech of delegated run %s stands still this round", run_id, exc_info=True)
            self.wake.wait(max(0.0, due - time.monotonic()))
        for tail in self.tails.values():
            tail.let_go()

    def tend(self, runtime: Any, run_id: str, run: Any, beat: bool) -> None:
        """One run (None: no longer held), in this order. Publish what arrived: once per beat, but at once a journal's
        last words at its end and those for a task that is over or goes on as its next attempt. Let go of a stream
        nobody needs: its task is over, custody closed its run as absent, or has the run's end and nothing came since
        (``_Tail.quiet``). Open the stream of an observed run of a live task, at once, and after a break or a refusal at
        the next beat; an ended journal is only kept, while its run is observed (``ended``)."""
        from ouroboros import delegate_custody_current as current

        tail = self.tails.get(run_id)
        entry = run.entry if run is not None else current.run(self.root, run_id) or tail.entry
        observed, target = run is not None and run.observe, self.live.get(entry.task_id)
        if tail is None and not (observed and target):
            return
        tail = tail or _Tail(entry, target)
        tail.entry, closed = entry, tail.closed  # asked before the words are taken: a closed stream brings no more
        if (beat or tail.read.ended or target != tail.target) and self._publish(tail):
            tail.target = target or tail.target
        words, ended = tail.read.events, tail.read.ended
        needed = observed or words or not (ended or not entry.terminal_state or beat and tail.quiet())
        if not (ended and observed or target and needed and not journal_refused(entry)):
            tail.let_go()
            self.tails.pop(run_id, None)
        elif (beat or tail.thread is None) and closed and not ended and not words and self._may_open(runtime, entry):
            self.tails[run_id] = tail
            tail.thread = threading.Thread(target=self._receive, args=(runtime, tail), name="run-speech", daemon=True)
            tail.thread.start()

    def _may_open(self, runtime: Any, entry: Any) -> bool:
        """The run's engine serves its journal, from its own store, and did not leave the run's last observation
        unanswered: an engine that is down or stands still is asked by the body's watch alone, not by every run."""
        from ouroboros.execution_domain import run_store_refusal

        gateway = runtime.engine(entry)
        return (journal_listed(gateway) is True and run_store_refusal(gateway, entry) is None
                and not runtime.unobservable(entry)
                and runtime.observation(entry.run_id).get("answered") is not False)

    def _receive(self, runtime: Any, tail: _Tail) -> None:
        """A receiver thread: one opening of the run's journal, on the run's own engine, from the last seq received
        until it ends, breaks or is let go. It publishes nothing and nobody waits for it, so it starts nothing that is
        no longer wanted, and no tunnel: a remote engine is reached through the one its observer keeps."""
        from ouroboros.delegate_activity import shown_cursor
        from ouroboros.execution_domain import run_gateway, run_store_refusal

        entry = tail.entry
        try:
            if tail.left or not runtime.active:
                return
            with contextlib.closing(run_gateway(entry, runtime._gateway, attach=False)) as gateway:
                if tail.shown is None:
                    ctx = SimpleNamespace(task_id=entry.task_id, drive_root=str(self.root), task_metadata={})
                    tail.shown = tail.read.through_seq = shown_cursor(ctx, entry.task_id, entry.run_id)
                if not tail.left and run_store_refusal(gateway, entry) is None:
                    receive_run_events(gateway, entry.run_id, tail.read, opened=tail.opened)
        except Exception:
            log.debug("Journal of delegated run %s not received; the body opens it again", entry.run_id, exc_info=True)
        finally:
            tail.response = None
            if tail.read.ended:  # its last words and its end wait for no beat
                self.wake.set()
                runtime.changed.set()

    def _publish(self, tail: _Tail) -> bool:
        """Hand over what the tail received as one read in order; False when some of it was not taken: it stays in memory
        and is offered again. A journal the engine refused for good is offered once; the window view replays what its
        unhanded frame left (``delegate_activity.window_observations``). Words another publisher of this run's live
        words showed (a terminal replay at the run's end, #6098) are not offered again: the feed keeps its record,
        but its words are no longer its to hand over."""
        from ouroboros import delegate_activity, delegate_progress

        entry, ended, problem = tail.entry, tail.read.ended, tail.read.problem  # before the events: none is then missing
        events = list(tail.read.events)
        if not events and (problem is None or problem["retryable"]):
            return True
        shown = int(delegate_activity._memo(entry.task_id, entry.run_id).shown_through or 0)
        if shown > int(tail.shown or 0):  # a replay already showed words past this tail's cursor (#6098)
            tail.shown = shown
            del tail.read.events[:sum(event.seq <= shown for event in tail.read.events)]
            events = list(tail.read.events)
            if not events and (problem is None or problem["retryable"]):
                return True
        read = RunEventsRead(events, events[-1].seq if events else tail.shown, ended, problem=problem)
        if whole := delegate_progress.emit_stream(_context(self.root, entry, tail.target, []), entry.run_id, read,
                                                  after_seq=tail.shown):
            tail.shown = read.through_seq
        else:  # the bus is away or a frame failed: what follows the last frame committed is offered again
            tail.shown = max(tail.shown, int(delegate_activity._memo(entry.task_id, entry.run_id).shown_through or 0))
        del tail.read.events[:sum(event.seq <= tail.shown for event in events)]
        return whole

    def window(self, entry: Any, gateway: Any, detail: Dict[str, Any]) -> None:
        """An engine without the run's journal, or a journal it refused for good: the new timeline rows of a
        detail the body read are the record, with the run's latest typed actor (the window view the wait
        published); words an unhanded frame left go first (``delegate_activity.window_observations``)."""
        from ouroboros import delegate_activity, delegate_progress

        seq, target = detail.get("lastSeq"), self.live.get(entry.task_id)
        if (target is None or type(seq) is not int
                or journal_listed(gateway) is not False and not journal_refused(entry)):
            return
        handed: list = []
        ctx = _context(self.root, entry, target, handed)
        with self.lock:
            state = self.windows.setdefault(entry.run_id, _Cursor())
        if state.seq is None:
            state.seq = delegate_activity.shown_cursor(ctx, entry.task_id, entry.run_id)
            state.window = delegate_progress.WindowObservations()
            state.window.observe_baseline(detail, state.seq)
        if seq > state.seq:
            delegate_progress.emit(ctx, entry.run_id, state.window.record(detail, seq), detail=detail,
                                   entry=entry, after_seq=state.seq)
            if handed:
                state.seq = seq

    def reached(self, entry: Any, *, answered: bool, error: Any = None) -> None:
        """One observation's word on the engine: an answer closes the open episode, a read no daemon
        answered opens one (or tells a task it has not told yet); a slow read or a refusal says nothing."""
        if answered:
            with self.lock:
                episode, told, self.outage, self.told = self.outage, self.told, None, set()
            for task_id in sorted(told) if episode else ():
                self._line(task_id, "Delegation daemon reachable again; the outage that began at "
                           f"{episode[0]} is over and delegated runs are being observed again.",
                           f"delegation_daemon_recovered:{episode[1]}", "ok")
            return
        if str(getattr(error, "observation_reason", "") or "") != _UNREACHABLE or entry.task_id not in self.live:
            return
        with self.lock:
            if self.outage is None:
                opened = time.time()
                self.outage = (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(opened)),
                               str(int(opened * 1000)))
            if entry.task_id in self.told:
                return
            self.told.add(entry.task_id)
            episode = self.outage
        self._line(entry.task_id, f"Delegation daemon unreachable since {episode[0]}; delegated runs are not "
                   "being observed, the runs themselves keep going.", f"delegation_daemon_unreachable:{episode[1]}",
                   "warn")

    def _line(self, task_id: str, text: str, key: str, tone: str) -> None:
        """One owner-visible line per episode and task: the typed ``task_incident``/``toast_once`` pair the
        client toasts once, so no host state is written for the dedup."""
        target = self.live.get(task_id)
        if target is None:
            return
        try:
            publisher(task_id, target)(text, incident={"task_incident": "delegation_daemon_unreachable",
                                                       "toast_once": f"{task_id}:{key}", "toast_tone": tone})
        except Exception:
            log.debug("Delegation reach line for %s unavailable", task_id, exc_info=True)


def run_activity(observation: Any) -> Optional[bool]:
    """What one dated observation of a run says of its work (the body observer's,
    ``delegate_feed.current_activity``): True running (``async_questions_only`` questions hold
    nothing), False waiting (queued for capacity, paused on its question, terminal), None
    unanswered or unknown. A running run counts as working: an engine-internal provider wait
    carries no typed fact."""
    from ouroboros.delegate_custody import TERMINAL_STATES

    if not isinstance(observation, dict) or observation.get("answered") is not True:
        return None
    run_state = str(observation.get("run_state") or "")
    if run_state == "running":
        return not observation.get("waiting_on_user") or observation.get("async_questions_only") is True
    return False if run_state == "queued" or run_state in TERMINAL_STATES else None


def _names(fact: Any, task_id: str, run_id: str, invocation_id: str) -> bool:
    """Whether an observation, current or dated, names this task's run and (when given) its invocation."""
    return (fact.get("task_id") == str(task_id) and fact.get("run_id") == str(run_id)
            and (not invocation_id or fact.get("invocation_id") == str(invocation_id)))


def _observed_activity(runtime: Any, task_id: str, run_id: str, invocation_id: str) -> Optional[bool]:
    if runtime is None:
        return None
    try:
        fact = runtime.observation(run_id)
        current = "at" in fact and 0 <= time.monotonic() - float(fact["at"]) <= _OBSERVATION_CURRENT_SEC
    except (OSError, RuntimeError):
        log.debug("Delegated run observation unavailable for %s", run_id, exc_info=True)
        return None
    except (TypeError, ValueError):
        return None
    if not current or not _names(fact, task_id, run_id, invocation_id):
        return None
    return run_activity(fact)


def current_activities(root: Any, runs: Iterable[tuple]) -> dict:
    """Read only the addressed (task, run, invocation) facts from the existing body observer."""
    if not runs:
        return {}
    from ouroboros.delegate_collection import body_runtime

    try:
        runtime = body_runtime(root)
    except (OSError, RuntimeError):
        log.debug("Delegated run observer unavailable", exc_info=True)
        runtime = None
    return {key: _observed_activity(runtime, *key) for key in runs}


def current_activity(root: Any, task_id: str, run_id: str, invocation_id: str = "") -> Optional[bool]:
    """Whether the same task's held run and (when given) invocation was observed working within a few ticks."""
    from ouroboros.delegate_collection import body_runtime

    return _observed_activity(body_runtime(root), task_id, run_id, invocation_id)


def recorded_activity(root: Any, task_id: str, run_id: str, invocation_id: str = "") -> Optional[bool]:
    """What the body's dated record of this task's run and (when given) invocation last said of its work, for a
    reader with no body of its own (a worker): True working, False waiting. A record is written only on a change and
    proves no recent read, so this is the PAST, never present evidence. None: no readable record, one naming
    another task, run or invocation, the engine not answering when it was written, or a run that had ended (a
    finished run is not a waiting one)."""
    from ouroboros.delegate_custody import TERMINAL_STATES

    record = read_observation(root, run_id)[0]
    if (record is None or not _names(record, task_id, run_id, invocation_id)
            or str(record.get("run_state") or "") in TERMINAL_STATES):
        return None
    return run_activity(record)


def announce_working(entry: Any) -> None:
    """A held run works now and did not at its last read (or had none): say so the way a resumed attempt
    does, since its task may be a sleeper whose Telegram typing had stopped (DESIGN §9). Best effort: a
    lost frame costs one missed cue."""
    try:
        from ouroboros.model_sleep import announce_resumed
        from supervisor.workers import get_event_q

        target = live_tasks([entry.task_id]).get(entry.task_id)
        if target is not None:
            announce_resumed(SimpleNamespace(event_queue=get_event_q(create=False), task_id=entry.task_id,
                                             current_chat_id=target["chat_id"]))
    except Exception:
        log.debug("Working-again announce unavailable for %s", entry.run_id, exc_info=True)


def owe_placement(root: Any) -> None:
    """Wake this process's body sooner; any body's next pass discovers the durable pending frames itself."""
    from ouroboros.delegate_collection import body_runtime

    runtime = body_runtime(root)
    if runtime is not None:
        runtime.changed.set()


def _iso(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))
