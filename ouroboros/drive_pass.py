"""The removal pass of finished works' drives in a process of its own: the maintenance lane ``drives``.

Moving one drive asks the file system and the store thousands of small questions. On a thread of the server each of them
gives the interpreter away and waits milliseconds to get it back: a drive took ten to forty seconds there, a part of them
under the queue lock everything else waits for. The pass is the same code here (``drive_pruning``, ``drive_use``,
``task_custody``), with every check it had. What only the process that serves the queue can say or do, the child asks it
over its own stdin and stdout, one JSON line a question and one an answer:

- ``live`` (one work), ``family`` (the works of a family, with the signed rows the child read) and ``queued``: the
  supervisor's probe and the queue's memory;
- ``words``: closes a work's unanswered owner words, a receipt only the queue's own process may write;
- ``drain`` and ``undrain``: that process closes its cached store handles under a drive about to move and opens none there
  until its move or refusal, as this one does (a handle in use there refuses the move: ``store_busy``);
- ``enter`` and ``leave``: the queue lock, which the lane's thread holds for the child between the two; taking it answers
  what the drive's last checks ask. A child that ends meanwhile, or keeps it past ``HOLD_SEC``, is ended, and the lock is
  given back only after its exit: a process that is gone moves nothing;
- ``goes_on``: the one question under that lock, right before the drive is renamed: a server that closes, or is gone, moves
  nothing either.

Each answer also says whether that process is closing (the pass then stops, as it did there) and whether its start's
import of inherited process records still runs (``drive_use``). The child sends what it logs the same way (``log``,
unanswered), and its report last.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import pathlib
import threading
import time
from typing import Any, BinaryIO, Callable, Dict, Iterator, Optional, Tuple

log = logging.getLogger(__name__)
NAME, LANE = "drive_settlement", "drives"
HOLD_SEC = 60.0  # a child that keeps the queue lock this long hangs, and is ended: its last checks take well under a second
LINE_BYTES = 16 * 1024 * 1024  # one question or answer: the signed rows of a family are the largest ...
FAMILY_ROWS = 256  # ... a thousand works' in several questions


# ---- the pass --------------------------------------------------------------------------------

SETTLEMENT_VERDICTS = "drive_settlement_verdicts"  # meta: each retained drive's verdict with its basis (task_custody)


def settlement_verdicts(root: pathlib.Path) -> Dict[str, Any]:
    """The retained drives' durable verdicts (``task_custody.rested_verdict``): decoded by a settlement lap
    that walks, never by a pass whose layouts rest."""
    from ouroboros import store

    with store.open_store(root, write=False) as txn:
        value = txn.meta(SETTLEMENT_VERDICTS)
    return {key: dict(item) for key, item in value.items() if isinstance(item, dict)} if isinstance(value, dict) else {}


def _young_counted(report: Dict[str, Any]) -> Dict[str, Any]:
    """A layout's prune report as the pass's event carries it: a copy with every field as returned, except that
    the drives still inside the retention term (the rule, not a hold) leave ``skipped`` for
    ``younger_than_retention_count``, so the row no longer grows with every young drive on every pass (#3237)."""
    out = {**report, "younger_than_retention_count": 0}
    if isinstance(report.get("skipped"), list):
        out["skipped"] = [item for item in report["skipped"] if item.get("reason") != "younger_than_retention"]
        out["younger_than_retention_count"] = len(report["skipped"]) - len(out["skipped"])
    return out


def _rests_of(row: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    rest = row.get("rest")
    return {key: dict(value) for key, value in rest.items() if isinstance(value, dict)} if isinstance(rest, dict) else {}


def run_pass(root: Any, *, live: Any = None, guard: Any = None, stop: Callable[[], bool] = lambda: False) -> int:
    """Settle terminal child and direct drives past retention (consider cancelled helpers early) through
    ``task_custody.settle_child_drive``, at most ``DRIVE_SETTLEMENTS_PER_PASS`` attempts per layout and pass, continuing
    from the previous pass's cursor. Returns how many drives left. LIVE is the
    supervisor's probe and GUARD its ownership interlock: this process's own, unless the pass runs apart from the queue
    (``QueueServer``). The cursor and each layout's rest (``drive_pruning.layout_basis``: the layout directory, the
    terminal-write counter, the server generation, the retention setting, the release, plus the earliest retention instant
    of a drive left young) are the ``drive_settlement`` job row; the verdicts of retained drives are the
    ``drive_settlement_verdicts`` meta row, decoded only by a lap that walks. Both are written only when they move, so a
    restart neither restarts the lap nor re-hashes an unchanged retained drive, a layout whose inputs stand is not even
    listed, a task completing elsewhere costs one indexed read of the rows written terminal since, and a new drive its
    creator published (``drive_pruning.record_drive_arrival``) one look at that drive, its row forgotten here. A drive
    kept because its custody is not proven is material evidence in the event. The moved drives' deletion and the pending
    child-ref promotions are other lanes' jobs."""
    from ouroboros import maintenance_jobs, store
    from ouroboros.headless import (DRIVE_SETTLEMENTS_PER_PASS, HEADLESS_TASKS_DIR, TASK_DRIVES_DIR,
                                    prune_headless_task_drives, prune_task_drives)
    from ouroboros.drive_pruning import forget_arrivals
    from supervisor.queue import task_settlement_interlock, task_settlement_liveness

    root = pathlib.Path(root)
    live, guard = live or task_settlement_liveness, guard or (lambda: task_settlement_interlock(stop=stop))
    row = maintenance_jobs.job(root, NAME) or {}
    cursors = {key: str(value or "") for key, value in (row.get("cursor") or {}).items()}
    rests = _rests_of(row)
    before = json.dumps([cursors, rests], sort_keys=True)
    legacy = row.get("retained")  # an older body kept the verdicts on this row: they move to their own once
    loaded: Dict[str, Any] = {"map": dict(legacy), "before": ""} if isinstance(legacy, dict) else {}

    def rested() -> Dict[str, Any]:
        if "map" not in loaded:
            loaded["map"] = settlement_verdicts(root)
            loaded["before"] = json.dumps(loaded["map"], sort_keys=True)
        return loaded["map"]

    reports, looked = {}, {}
    layouts = (("headless", prune_headless_task_drives, HEADLESS_TASKS_DIR), ("direct", prune_task_drives, TASK_DRIVES_DIR))
    for key, prune, base in layouts:
        if stop():
            break  # what a layout before it did is recorded all the same, and this one's rest stands as it was
        reports[key] = prune(root, live=live, guard=guard, stop=stop, budget=DRIVE_SETTLEMENTS_PER_PASS,
                             after=cursors.get(key, ""), rested=rested, rest=rests.setdefault(key, {}))
        cursors[key] = str(reports[key].get("cursor") or "")
        looked[base.name] = list(reports[key].get("arrivals") or ())
    if not reports:
        return 0
    moved_map = "map" in loaded and json.dumps(loaded["map"], sort_keys=True) != loaded["before"]
    moved_row = json.dumps([cursors, rests], sort_keys=True) != before or "retained" in row
    if moved_map or moved_row or any(looked.values()):
        with store.open_store(root, write=True) as txn:  # one transaction: the lap's facts and its verdicts move together
            if moved_map:
                txn.set_meta(SETTLEMENT_VERDICTS, loaded["map"])
            if "retained" in row:
                maintenance_jobs.forget_in(txn, NAME, "retained")
            maintenance_jobs.record_in(txn, NAME, cursor=cursors, rest=rests)
            for base_name, task_ids in looked.items():
                forget_arrivals(txn, base_name, task_ids)  # the published drives this lap looked at
    # What the pass holds, as facts: every retained drive's durable verdict (the decoded map) and this pass's
    # transient and not-yet-terminal skips; the term's wait and a rested verdict are not holds. A pass that
    # decoded no verdicts (both layouts at rest, or nothing reached) and moved nothing writes nothing; one that
    # is evidence all the same reads the verdicts first, so what it reports holding is never a part of them.
    released = sum(len(report.get("pruned") or ()) for report in reports.values())
    errors = [f"{row.get('task_id')}: {row.get('error')}" for report in reports.values() for row in report.get("errors") or ()]
    if "map" in loaded or released or errors or "last_error" in row:
        holds = maintenance_jobs.Holds()
        for task_id, verdict in sorted(rested().items()):
            holds.note(verdict.get("reason") or "other", task_id)
        for report in reports.values():
            for skipped in report.get("skipped") or ():
                task_id = skipped.get("task_id")
                if task_id in loaded["map"]:
                    continue  # record_rest already put this drive in the durable map this pass
                if skipped.get("reason") not in ("younger_than_retention", "custody_unchanged"):
                    holds.note(skipped.get("reason"), task_id)
        maintenance_jobs.record_pass(root, NAME, {
            **maintenance_jobs.pass_report(released, holds, errors),
            **{key: _young_counted(report) for key, report in reports.items()}}, event="headless_task_drive_prune")
    return released


# ---- the child half --------------------------------------------------------------------------

class QueueServer:
    """The process that serves the queue, as the pass's child asks it: the pass's ``live`` probe, and its ``guard``."""

    _NOTHING: Dict[str, Any] = {"occupants": [], "trees": [], "family": []}

    def __init__(self, answers: BinaryIO, questions: BinaryIO) -> None:
        self._answers, self._questions = answers, questions
        # As the last answer said: its generation is closing, and the start's import of inherited process records still
        # runs. Before the first one, nothing says that import has ended.
        self.closing, self.importing = False, True
        self._last: Dict[str, Any] = dict(self._NOTHING)  # what the last checks of the drive about to move will ask ...
        self._held: Optional[Dict[str, Any]] = None  # ... and what was said of it as the lock was taken

    def _say(self, message: Dict[str, Any]) -> None:
        line = json.dumps(message, ensure_ascii=True, separators=(",", ":")).encode("ascii") + b"\n"
        if len(line) > LINE_BYTES:  # the server would end the pass over it, each time at the same drive: that drive waits alone
            raise ValueError(f"a question of {len(line)} bytes")
        self._questions.write(line)
        self._questions.flush()

    def _ask(self, what: str, **facts: Any) -> Any:
        try:
            self._say({"ask": what, **facts})
            line = self._answers.readline()
        except OSError:
            line = b""
        if not line.endswith(b"\n"):  # nothing may go on without it: no ``except Exception`` on the way out keeps this
            raise SystemExit("the server that started this pass is gone")
        answer = json.loads(line)
        self.closing, self.importing = bool(answer["closing"]), bool(answer["importing"])
        if "busy" in answer:
            from ouroboros.store import StoreBusy

            raise StoreBusy(answer["busy"], reason="contention")
        if "error" in answer:
            raise RuntimeError(f"the server could not answer {what}: {answer['error']}")
        return answer["is"]

    def over(self) -> bool:
        """The pass's ``stop``: the server closes, as its last answer said (it ends a child that asks nothing meanwhile)."""
        return self.closing

    def goes_on(self) -> bool:
        """Asked right before a move, with everything proven: no answer, no move. In the instant after it the store's write lock
        guards the family: it is held through the move, and every way to put these works to work again writes a row."""
        return self._ask("goes_on")

    def __call__(self, task_id: str) -> Optional[bool]:
        if self._held is not None and task_id in self._held["alive"]:
            return self._held["alive"][task_id]
        return self._ask("live", task=str(task_id))

    def family(self, rows: Dict[str, tuple]) -> Tuple[Dict[str, Optional[bool]], Dict[str, tuple]]:
        """``{task: liveness}`` of these works by the rows read here, and the stamps of other rows the probe read."""
        alive: Dict[str, Optional[bool]] = dict.fromkeys(rows, False)
        outside: Dict[str, Any] = {}
        items = list(rows.items())
        for start in range(0, len(items), FAMILY_ROWS):
            said = self._ask("family", rows=dict(items[start:start + FAMILY_ROWS]))
            alive.update(said["alive"])
            for task, stamp in said["outside"].items():
                outside.setdefault(task, tuple(stamp) if stamp is not None else None)  # the first reading of a row stands
        return alive, outside

    def queued(self, trees: Any, tasks: Any, fresh: bool) -> bool:
        trees, tasks = sorted(trees), sorted(tasks)
        if self._held is not None and (trees, tasks) == (self._last["trees"], self._last["family"]):
            return self._held["queued"]
        return self._ask("queued", trees=trees, tasks=tasks, fresh=bool(fresh))

    def words(self, task_id: str) -> Optional[int]:
        return self._ask("words", task=str(task_id))

    def about_to_move(self, occupants: Any, proof: Any) -> None:
        """What the last checks of a proven move will ask, kept so that taking the lock answers it: everybody else waits for
        each question more, and only ``goes_on`` is asked with the store's own write lock in hand."""
        self._last = {"occupants": list(occupants), "trees": sorted(proof.trees), "family": sorted(proof.stamps)}

    @contextlib.contextmanager
    def drained(self, base: pathlib.Path) -> Iterator[None]:
        """The server's half of ``store_connections.drained_connections_under``: its pool is its own. Entered before the
        mover looks at the store: a handle idling there keeps open the write-ahead log this process has to see folded."""
        self._ask("drain", base=str(base))
        try:
            yield
        finally:
            self._ask("undrain")

    @contextlib.contextmanager
    def guard(self) -> Iterator[bool]:
        self._held = self._ask("enter", **self._last)
        try:
            yield self._held["allowed"]
        finally:
            self._held, self._last = None, dict(self._NOTHING)
            self._ask("leave")

    def report(self, line: str) -> None:
        self._questions.write(line.encode("ascii") + b"\n")
        self._questions.flush()


class _Logged(logging.Handler):
    """What the pass logs reaches the server's log: a child of this kind has no stderr of its own."""

    def __init__(self, server: QueueServer) -> None:
        super().__init__(logging.WARNING)
        self._server = server

    def emit(self, record: logging.LogRecord) -> None:
        with contextlib.suppress(Exception):
            self._server._say({"log": [record.levelno, self.format(record)[-8000:]]})


_SERVER: Optional[QueueServer] = None


def attach() -> QueueServer:
    """Take this process's stdin and stdout for the channel alone: whatever else prints or reads here, or in a process
    started here, finds the null device (as in ``gateway.history_reader.main``)."""
    global _SERVER
    answers, questions = os.fdopen(os.dup(0), "rb"), os.fdopen(os.dup(1), "wb")
    with open(os.devnull, "r+b") as nowhere:
        os.dup2(nowhere.fileno(), 0)
        os.dup2(nowhere.fileno(), 1)
    _SERVER = QueueServer(answers, questions)
    logging.getLogger().addHandler(_Logged(_SERVER))
    return _SERVER


def due(root: pathlib.Path, row: Dict[str, Any], _facts: Any, child: bool) -> bool:
    """A layout of drives does not rest (``drive_pruning.layout_at_rest``: its inputs alone, no listing), or the last pass
    failed: only one that ends clears that. A process that neither serves the queue nor has one to ask (every job, run by
    hand) could prove nothing dead: it leaves the pass, and what the last one found, alone."""
    from ouroboros.drive_pruning import HEADLESS_TASKS_DIR, TASK_DRIVES_DIR, layout_at_rest
    from supervisor.queue import owns_live_queue

    if child and _SERVER is None and not owns_live_queue(root):
        return False
    rests = _rests_of(row)
    return "last_error" in row or not all(layout_at_rest(root, root / base, rests.get(key, {})) for key, base in (
        ("headless", HEADLESS_TASKS_DIR), ("direct", TASK_DRIVES_DIR)))


def run(root: pathlib.Path, should_stop: Callable[[], bool]) -> Dict[str, Any]:
    server = _SERVER
    moved = run_pass(root, stop=should_stop) if server is None else run_pass(
        root, live=server, guard=server.guard, stop=lambda: should_stop() or server.over())
    return {"state": "done", "items": moved}


# ---- the server half -------------------------------------------------------------------------

_CLOSING: Callable[[], bool] = lambda: False  # the generation that asked for the pass


class DrivePassInterrupted(RuntimeError):
    """The pass's child ended without its report, and nobody had asked it to."""


def request(closing: Callable[[], bool]) -> None:
    """The reconcile sweep's cadence asks the lane for a pass, which ends with the generation that asked (CLOSING)."""
    global _CLOSING
    from ouroboros.maintenance import child

    _CLOSING = closing
    child.request(lane=LANE)


class _Asked:
    """One child's questions, answered on the lane's thread: the queue lock is that thread's while the child has it."""

    def __init__(self, process: Any, interrupt: Callable[[Any], None], root: pathlib.Path, closing: Callable[[], bool]) -> None:
        from ouroboros.drive_use import DriveUse
        from supervisor.queue import task_settlement_liveness

        self._root, self.closing = root, closing
        self._live, self._use = task_settlement_liveness, DriveUse(root, task_settlement_liveness)
        self._lock: Optional[contextlib.ExitStack] = None
        self._drained: Optional[contextlib.ExitStack] = None
        self._since: Optional[float] = None  # when the child was given the lock it has now
        self._over = threading.Event()
        threading.Thread(target=self._watch, args=(process, interrupt), name="drive-pass-watch", daemon=True).start()

    def _watch(self, process: Any, interrupt: Callable[[Any], None]) -> None:
        """End a child that hangs with the lock, and one whose generation closed: between two answers it cannot see that.
        INTERRUPT may have to leave it running (no process table could be read); with the lock it is then killed by its
        handle, since everybody waits for that lock, and its launch is settled as one that was cut short."""
        while not self._over.wait(min(1.0, HOLD_SEC)):
            since = self._since
            hangs = since is not None and time.monotonic() - since > HOLD_SEC
            if hangs or self.closing():
                interrupt(process)
                if hangs and self._since == since and process.poll() is None:
                    with contextlib.suppress(OSError):
                        process.kill()

    def live(self, task: str) -> Optional[bool]:
        return self._live(task)

    def family(self, rows: Dict[str, list]) -> Dict[str, Any]:
        from ouroboros.task_results import load_task_result
        from supervisor.task_ownership import TaskOwnershipRead

        outside: Dict[str, Any] = {}

        def signed(task: str) -> tuple:
            if task in rows:
                row, stamp = rows[task]
                return row, tuple(stamp) if stamp is not None else None
            row, outside[task] = load_task_result(self._root, task, strict=True, signed=True)
            return row, outside[task]

        reads = TaskOwnershipRead(self._root, signed_result=signed)
        said = {task: self._live(task, ownership=reads) for task in rows}
        return {"alive": {task: alive for task, alive in said.items() if alive is not False}, "outside": outside}

    def queued(self, trees: list, tasks: list, fresh: bool) -> bool:
        from ouroboros.drive_use import Use

        if self._use.queue is None:
            raise RuntimeError("this process serves no queue of that root")
        return self._use._queued(Use(trees=set(trees), stamps=dict.fromkeys(tasks)), fresh=fresh)

    def words(self, task: str) -> Optional[int]:
        from ouroboros.unanswered_owner_mail import settle_unanswered_owner_words
        from supervisor.message_bus import try_get_bridge

        if self.closing():
            return None  # a bus this process is taking down proves no answer absent: owed, the next generation's pass asks
        return settle_unanswered_owner_words(self._root, task, bridge=try_get_bridge())  # open surfaces see it at once

    def drain(self, base: str) -> None:
        from ouroboros.store_connections import drained_connections_under

        if self._drained is not None:
            raise ValueError("another drive's handles are still kept out")
        with contextlib.ExitStack() as entering:
            entering.enter_context(drained_connections_under(pathlib.Path(base)))
            self._drained = entering.pop_all()

    def undrain(self) -> None:
        held, self._drained = self._drained, None
        if held is not None:
            held.close()

    def enter(self, occupants: Any = (), trees: Any = (), family: Any = ()) -> Dict[str, Any]:
        """Take the queue lock for the child, and say under it what its drive's last checks ask of this process."""
        from supervisor.queue import task_settlement_interlock

        if self._lock is not None:
            raise ValueError("the child has the queue lock already")  # a second grant would outlive the one ``leave``
        with contextlib.ExitStack() as entering:
            allowed = entering.enter_context(task_settlement_interlock(stop=self.closing))
            entering.callback(setattr, self, "_since", None)
            self._since = time.monotonic()
            said = {"allowed": allowed, "alive": {task: self._live(task) for task in occupants},
                    "queued": self.queued(trees, family, True)}
            self._lock = entering.pop_all()
        return said

    def goes_on(self) -> bool:
        return not self.closing()

    def leave(self) -> None:
        held, self._lock = self._lock, None
        if held is not None:
            held.close()

    def close(self) -> None:
        try:
            self.leave()
        finally:
            self.undrain()
            self._over.set()


def _gone(process: Any) -> int:
    """The child's exit code, once it has one: whatever breaks the wait off is no exit, and the queue lock may hang on it."""
    pause = 0.5
    while True:
        try:
            return process.wait()
        except Exception:
            pause = min(60.0, pause * 2)
            log.warning("Drive pass: the end of its child %s could not be read yet", getattr(process, "pid", "?"), exc_info=True)
            time.sleep(pause)


_ASKED = frozenset({"live", "family", "queued", "words", "drain", "undrain", "enter", "goes_on", "leave"})


def serve(process: Any, interrupt: Callable[[Any], None], *, root: pathlib.Path, closing: Callable[[], bool],
          interrupted: Callable[[], bool] = lambda: False, days: Optional[int] = None) -> Tuple[bytes, int]:
    """Answer the lane's child until its report: ``read_job_report``'s sibling for a child that asks while it works. A torn,
    stray or oversized line ends the child, and what it was moving stays as its last finished step left it. A child that
    ended without a report, unasked, is a fact on the job's row, as a pass that threw is (Dashboard -> Storage). DAYS is the
    retention the child was started with, a copy in its environment: once the owner's setting is another, its pass is over
    and the next one starts with that."""
    from ouroboros import maintenance_jobs
    from ouroboros.maintenance import _report_fields
    from ouroboros.owned_shutdown import inherited_import_running
    from ouroboros.retention import get_gc_retention_days
    from ouroboros.startup_historical_audit import read_job_lines
    from ouroboros.store import StoreBusy

    ended, report, over = _CLOSING, [b""], threading.Event()

    def ending() -> bool:  # once over, over: a setting that is changed back finds a child already told to end
        if closing() or ended() or days is not None and get_gc_retention_days() != days:
            over.set()
        return over.is_set()

    asked = _Asked(process, interrupt, root, ending)

    def heard(raw: bytes) -> None:
        message = json.loads(raw)
        if not isinstance(message, dict):
            raise ValueError("not a line of the pass")
        if "log" in message:
            log.log(int(message["log"][0]), "Drive pass: %s", message["log"][1])
            return
        if "status" in message:
            report[0] = raw if raw.endswith(b"\n") else b""
            return
        what = message.pop("ask", None)
        if what not in _ASKED:
            raise ValueError(f"not a question of the pass: {what}")
        importing = inherited_import_running()  # before anything the answer rests on, and off the lock ``enter`` takes
        try:
            answer = {"is": getattr(asked, what)(**message)}
        except StoreBusy as exc:
            answer = {"busy": str(exc)}
        except Exception as exc:
            log.warning("Drive pass: %s was not answered", what, exc_info=True)
            answer = {"error": f"{type(exc).__name__}: {exc}"}
        answer.update(closing=asked.closing(), importing=importing)
        process.stdin.write(json.dumps(answer, ensure_ascii=True, separators=(",", ":")).encode("ascii") + b"\n")
        process.stdin.flush()

    try:
        exit_code = read_job_lines(process, heard, interrupt, line_bytes=LINE_BYTES)
    except Exception:  # the child is gone, or what it wrote is no line of this channel
        log.debug("Drive pass channel ended early", exc_info=True)
        report[0] = b""
        with contextlib.suppress(Exception):
            interrupt(process)
        exit_code = _gone(process)
    finally:
        asked.close()  # it has exited: nothing it began under the lock can go on
    fields = _report_fields(report[0])
    if not (asked.closing() or interrupted() or fields and (fields["status"] != "failed" or NAME in fields["jobs"])):
        maintenance_jobs.record_threw(root, NAME, DrivePassInterrupted(f"exit {exit_code}"))
    return report[0], exit_code
