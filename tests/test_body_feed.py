"""The body is the one observer of held runs (pool-capacity D3): their speech, their rights floor, the engine's reach.

Driven through the real body (``delegate_collection.BodyRuntime``, its driver parked), the real custody rows, the
supervisor queue's rows as the live tasks, and engine doubles that speak the wire the gateway adapters read. No
nanny runs in these tests: what reaches the owner, and what stops a run wider than its grant, happen with every
author asleep.
"""
from __future__ import annotations

import contextlib
import json
import queue
import threading
import time

import pytest

from ouroboros import delegate_activity, delegate_feed
from ouroboros import delegate_collection as body
from ouroboros import delegate_custody_current as current
from ouroboros.gateways import claudexor_observation as obs
from ouroboros.gateways import claudexor_run_events as run_events
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from tests.test_delegate_body_collection import started, terminal

WAIT_MANY = {"method": "POST", "path": "/v2/runs/wait-many"}
EVENTS = {"method": "GET", "path": "/v2/runs/:id/events"}
TOKEN = "t" * 43


def _speech(run_id, seq, text, **facts):
    return seq, {"type": "harness.event", "seq": seq, "run_id": run_id,
                 "payload": {"type": "message", "text": text, "harness_id": "codex", "attempt_id": "a1", **facts}}


def _frames(events, *, end=False):
    text = "".join(f"id: {seq}\nevent: {value['type']}\ndata: {json.dumps(value)}\n\n" for seq, value in events)
    return text + ("event: end\ndata: {}\n\n" if end else "")


class _Stream:
    """One open journal stream: what it opened with, then what the run says, until the journal or the engine ends it
    (``None``) or the body shuts its socket down."""
    status_code = 200

    def __init__(self, journal, run_id, text):
        self.journal, self.run_id, self.wire = journal, run_id, queue.SimpleQueue()
        self.extensions = {"network_stream": self}
        self.said = self.asked = 0
        self.say(text)

    def say(self, text):
        self.said += 1
        self.wire.put(text)

    def get_extra_info(self, _name):  # its socket
        return self

    def shutdown(self, _how):
        self.journal.shut.append(self.run_id)
        self.say(None)

    def iter_text(self):
        with self.journal.lock:
            self.journal.open_now += 1
        try:
            while True:
                self.asked += 1  # whoever asks for more has taken in what came before
                text = self.wire.get(timeout=30)
                if text is None:
                    return
                yield text
        finally:
            with self.journal.lock:
                self.journal.open_now -= 1


class Journal:
    """Every run's journal on one engine: per run, what its successive openings serve at once (then nothing), and what
    the run says into the open stream. ``headers``: until set, an opening waits for its answer. ``gone``: what an opening
    meets instead, a refusal's status or, as 0, a stream that ends at once and says nothing."""
    def __init__(self, batches=None):
        self.batches, self.opens, self.lock = dict(batches or {}), [], threading.Lock()
        self.streams, self.shut, self.open_now = {}, [], 0
        self.headers, self.gone = threading.Event(), None
        self.headers.set()

    @contextlib.contextmanager
    def open(self, run_id, after_seq):
        with self.lock:
            self.opens.append((run_id, after_seq))
            batches = self.batches.get(run_id) or []
            stream = self.streams[run_id] = _Stream(self, run_id, batches.pop(0) if batches else "")
        if self.gone is not None:
            stream.status_code, stream.read = self.gone or 200, lambda: b"{}"
            stream.say(None)
        assert self.headers.wait(30)
        yield stream

    def say(self, run_id, *events, end=False):
        self.streams[run_id].say(_frames(events, end=end))

    def drop(self, run_id):
        """The engine closes the stream without the journal's end (it stops, or the connection breaks)."""
        self.streams[run_id].say(None)

    def taken(self, run_id):
        """Whether the open stream's reader has taken in all it was told, waited for."""
        return _until(lambda: run_id in self.streams and self.streams[run_id].asked > self.streams[run_id].said)


def _engine(journal=None, *, details=None, routes=(WAIT_MANY, EVENTS), attention=None, made=None, reads=None):
    """An engine double class, one instance per transport the body opens (``made`` counts them, ``reads`` the details)."""
    class Engine:
        engine_version, engine_build_sha, store_identity = "5.1.0", "sha-body-feed", ""
        cancels: list = []

        def __init__(self):
            if made is not None:
                made.append(self)

        def operations(self, *, timeout_sec=None):
            return list(routes)

        def wait_run_attention(self, targets, *, wait_ms, timeout_sec, include_blocking=False):
            if targets == [{"runId": obs.PROBE_RUN_ID, "seen": None}]:
                return {"wakeReason": "timeout", "attention": [], "summaries": [{"problem": "not_found"}]}
            answer = attention.pop(0) if attention else None
            if isinstance(answer, BaseException):
                raise answer
            return {"wakeReason": "timeout", "attention": [], "summaries": [
                {"status": "running", "pending": False, "token": TOKEN, "problem": None} for _ in targets]}

        def get_run(self, run_id, **_kw):
            if reads is not None:
                reads.append(run_id)
            script = details[run_id]
            answer = script.pop(0) if len(script) > 1 else script[0]
            if isinstance(answer, BaseException):
                raise answer
            return answer

        def cancel_run(self, run_id, reason=""):
            Engine.cancels.append((run_id, reason))
            details[run_id][:] = [{**details[run_id][0], "summary": {
                **details[run_id][0]["summary"], "state": "cancelled"}}]
            return {"accepted": True, "status": "cancelling"}

        def close(self):
            pass
    if journal is not None:
        Engine.open_run_events = lambda self, run_id, after_seq: journal.open(run_id, after_seq)
    if WAIT_MANY not in routes:
        del Engine.wait_run_attention
    return Engine


class _Bus:
    def __init__(self):
        self.events, self.lock = [], threading.Lock()

    def put(self, event):
        with self.lock:
            self.events.append(event)

    def frames(self, task_id=None):
        with self.lock:
            return [event for event in self.events if task_id in (None, event["task_id"])]


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Live tasks in the supervisor queue (asleep: pending, no worker), a bus, fresh process memos, a short beat."""
    from supervisor import queue as q
    from supervisor.active_activity import get_direct_activity_registry

    monkeypatch.setattr(obs, "_SUPPORT", {})
    monkeypatch.setattr(run_events, "_SUPPORT", {})
    delegate_activity.reset_process_memo()
    monkeypatch.setattr(q, "PENDING", [])
    monkeypatch.setattr(q, "RUNNING", {})
    get_direct_activity_registry().clear()
    bus = _Bus()
    monkeypatch.setattr(delegate_feed, "_bus", lambda: bus)
    monkeypatch.setattr(delegate_feed, "_TICK_SEC", 0.05)
    yield type("World", (), {"root": tmp_path, "queue": q, "bus": bus})
    delegate_activity.reset_process_memo()


def _asleep(world, task_id, chat_id=7, **row):
    world.queue.PENDING.append({"id": task_id, "type": "task", "chat_id": chat_id, **row})


@contextlib.contextmanager
def _body(world, factory, *, speaks=False):
    """The real body with its driver parked in its first tick; the test drives the real tick itself, and the rounds of
    its speech thread too (``_beat``) unless the body ``speaks`` on its own."""
    release, entered, tick, speak = (threading.Event(), threading.Event(), body.BodyRuntime.tick,
                                     delegate_feed.Feed.speak)
    body.BodyRuntime.tick = lambda _runtime: entered.set() or release.wait(30)
    if not speaks:  # parked until the body stops: what is left of it then cuts the streams
        delegate_feed.Feed.speak = lambda feed, runtime: release.wait(30) and speak(feed, runtime)
    try:
        runtime = body.start_body_runtime(world.root, gateway_factory=factory)
        assert entered.wait(5)
    finally:
        body.BodyRuntime.tick, delegate_feed.Feed.speak = tick, speak
    try:
        yield runtime, (lambda: tick(runtime))
    finally:
        runtime.close(wait=False)
        release.set()
        runtime.close(wait=True)


def _until(check, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.01)
    return check()


def _beat(runtime, tick, beat=True):
    """One beat of the body, or one look between beats: its tick with the passes and reads finished, then a round of its
    speech; the journals' receivers go on."""
    time.sleep(0.07 if delegate_feed._TICK_SEC < 1 else 0)
    tick()
    for _ in range(2):  # a pass hands a due detail to its run's own read
        with runtime.lock:
            jobs = list(runtime.reads.values())
        for job in jobs:
            job.exception(timeout=30)
    feed = runtime.feed
    for run_id, run in {**dict.fromkeys(feed.tails), **feed.held}.items():
        feed.tend(runtime, run_id, run, beat)


def _open(runtime, tick, journal):
    """The beat that opens the streams; what they serve arrives after it."""
    journal.headers.clear()
    _beat(runtime, tick)
    journal.headers.set()


def _activities(world, task_id=None):
    return [frame["progress_meta"]["delegated_activity"] for frame in world.bus.frames(task_id)]


def _knows_the_journal(runtime, factory):
    """The observation pass read this engine's catalog (the first pass of any body does): the stream is listed."""
    runtime._observing = factory()
    assert run_events.route_listed(runtime._observing, run_events.RUN_EVENTS_OPERATION, timeout_sec=1)
    runtime._compact_wait = True


@pytest.mark.parametrize("outcome", ["prepared", "delivery_unknown"])
def test_fresh_body_reconstructs_pending_owner_frame_retry(world, monkeypatch, outcome):
    import hashlib

    from ouroboros import delegate_message_store as frames
    from tests.test_delegate_message import _Stub, _install, _receipts
    from tests.test_owner_words_at_receipt import _open_run

    entry = _open_run(world.root, "run-live", task_id="t-nanny", root_task_id="t-nanny")
    _asleep(world, "t-nanny")
    ctx = frames.starter(world.root, entry)
    row, _prior = frames.place_frame(ctx, entry, "Keep the original scope", owner_words={
        "address": "chat 7 / owner-m1", "chat_id": 7, "ts": "2026-11-09T10:00:00+00:00"}, host=True)
    message_id, wire = row["frame"]["message_id"], row["wire_text"]
    if outcome != "prepared":
        frames.record_outcome(ctx, entry.run_id, message_id, outcome, "daemon_unreachable")
    stub = _install(monkeypatch, _Stub(result={"outcome": "delivered", "reason": ""}))
    details = {entry.run_id: [{"summary": {"runId": entry.run_id, "state": "running"}, "lastSeq": 1}]}
    with _body(world, _engine(details=details, routes=())) as (runtime, tick):
        assert frames.pending_frames(ctx, entry.run_id)
        tick()  # a new body asks for the shared wait first; this engine lists none, so the next look reads the run
        assert _until(lambda: runtime._compact_wait is False)
        tick()
        assert _until(lambda: runtime.observation(entry.run_id).get("answered"))
        tick()
        assert _until(lambda: bool(stub.posts)), "the durable frame needs no process-local hint"
        runtime.feed.placing[entry.run_id].result(timeout=10)
        tick()
        assert [(post["key"], post["text"]) for post in stub.posts] == [(message_id, wire)]
        assert frames.pending_frames(ctx, entry.run_id) == []
        receipts = [r for r in _receipts(world.root) if r["message_id"] == message_id]  # digest and size, no read
        digest = hashlib.sha256(row["text"].encode("utf-8")).hexdigest()
        assert receipts and {r.get("text_sha256") for r in receipts} == {digest} and stub.reads == []


def test_an_answered_run_without_pending_frames_costs_only_one_followed_set_read(world, monkeypatch):
    from types import SimpleNamespace
    from ouroboros import delegate_message_store as frames, store

    entries = [started(world.root, rid, "task") for rid in ("run-empty", "run-delivered", "run-elsewhere")]
    ctx = frames.starter(world.root, entries[1])
    for entry in entries[1:]:
        row, _prior = frames.place_frame(ctx, entry, "scope", {"address": "owner:1"}, host=True)
        if entry.run_id == "run-delivered":
            frames.record_outcome(ctx, entry.run_id, row["frame"]["message_id"], "delivered", "")
    opened, queries, real_open = [], [], store.open_store

    @contextlib.contextmanager
    def counted(*args, **kwargs):
        opened.append(kwargs["write"])
        with real_open(*args, **kwargs) as txn:
            txn.conn.set_trace_callback(queries.append)
            try:
                yield txn
            finally:
                txn.conn.set_trace_callback(None)

    monkeypatch.setattr(store, "open_store", counted)
    monkeypatch.setattr(frames, "starter", lambda *_a: pytest.fail("no starter read without a pending frame"))
    runtime = SimpleNamespace(observation=lambda _rid: {"answered": True}, observers=SimpleNamespace(
        submit=lambda *_a: pytest.fail("no job without a pending frame in a followed run")))
    feed = delegate_feed.Feed(world.root)
    held = {entry.run_id: SimpleNamespace(entry=entry) for entry in entries[:2]}
    for _ in range(2):
        feed.place(runtime, held)
    assert opened == [False, False]
    assert len([query for query in queries if "FROM obligations" in query]) == 2
    assert not frames.pending_runs(world.root, held)


def test_a_run_that_speaks_across_beats_is_opened_once_and_published_once_per_beat_with_the_nanny_asleep(world):
    entry = started(world.root, "run-s", "task-s")
    _asleep(world, "task-s")
    journal, made = Journal({"run-s": [_frames([_speech("run-s", 1, "hello"), _speech("run-s", 2, "world")])]}), []
    factory = _engine(journal, made=made)
    with _body(world, factory) as (runtime, tick):
        _knows_the_journal(runtime, factory)
        made.clear()
        _open(runtime, tick, journal)
        for words in ((), (_speech("run-s", 3, "again"), _speech("run-s", 4, "and on")), (_speech("run-s", 5, "last"),)):
            if words:
                journal.say("run-s", *words[:1])  # two arrivals inside one beat are one record
                journal.say("run-s", *words[1:])
            assert journal.taken("run-s")
            _beat(runtime, tick)
        for _ in range(20):
            _beat(runtime, tick)
        assert journal.opens == [("run-s", 0)] and len(made) == 1, "one opening on one transport, quiet beats included"
        assert journal.shut == []
    frames = world.bus.frames()
    assert [(frame["progress_meta"]["delegated_activity"]["after_seq"],
             frame["progress_meta"]["delegated_activity"]["through_seq"]) for frame in frames] == [(0, 2), (2, 4), (4, 5)]
    assert "hello" in frames[0]["text"] and "again" in frames[1]["text"] and "last" in frames[2]["text"]
    assert {(frame["type"], frame["chat_id"], frame["task_id"], frame["is_progress"], frame["role"],
             frame["system_type"], frame["progress_meta"]["narration"]) for frame in frames} == {
        ("send_message", 7, entry.task_id, True, "system", "host_progress", False)}


def test_a_body_that_looks_more_often_than_its_beat_publishes_once_per_beat_and_a_journals_end_at_once(world, monkeypatch):
    """A request for a run, or my human's words placed, wakes the body between beats: no more records of a speaking run
    for that. The journal's end wakes the speech thread itself, so the last words are not held back, and the body, which
    owes the run its read."""
    from types import SimpleNamespace

    passed, tended, tend = [0.0], [], delegate_feed.Feed.tend
    monkeypatch.setattr(delegate_feed, "_TICK_SEC", 3600)
    monkeypatch.setattr(delegate_feed, "time", SimpleNamespace(
        time=time.time, strftime=time.strftime, gmtime=time.gmtime, monotonic=lambda: time.monotonic() + passed[0]))
    monkeypatch.setattr(delegate_feed.Feed, "tend", lambda *a: tend(*a) or tended.append(a[-1]))
    started(world.root, "run-s", "task-s")
    _asleep(world, "task-s")
    journal = Journal()
    factory = _engine(journal, details={"run-s": [_running("run-s")]})
    with _body(world, factory, speaks=True) as (runtime, tick):
        _knows_the_journal(runtime, factory)

        def look():
            rounds = len(tended)
            tick()
            assert _until(lambda: len(tended) > rounds)
        look()
        assert journal.taken("run-s"), "a new run is followed at once"
        journal.say("run-s", _speech("run-s", 1, "one"))
        assert journal.taken("run-s")
        for _ in range(5):
            look()
        assert world.bus.frames() == [] and not any(tended)
        passed[0] = 3600.0  # the beat has passed
        look()
        assert [activity["through_seq"] for activity in _activities(world)] == [1] and any(tended)
        runtime.changed.clear()
        journal.say("run-s", _speech("run-s", 2, "two"), end=True)
        assert _until(lambda: [activity["through_seq"] for activity in _activities(world)] == [1, 2])
        assert runtime.changed.wait(10)


def test_a_body_held_up_by_the_queue_delays_no_speech(world):
    """The tick waits for the queue's lock and two stores; what the runs say goes on to the last known address."""
    started(world.root, "run-s", "task-s")
    _asleep(world, "task-s")
    journal = Journal()
    factory = _engine(journal)
    with _body(world, factory, speaks=True) as (runtime, tick):
        _knows_the_journal(runtime, factory)
        tick()
        assert journal.taken("run-s")
        look = threading.Thread(target=tick)
        with world.queue._queue_lock:
            time.sleep(0.07)
            look.start()
            for seq, words in ((1, "one"), (2, "two")):
                journal.say("run-s", _speech("run-s", seq, words))
                assert _until(lambda: [a["through_seq"] for a in _activities(world)] == list(range(1, seq + 1)))
            assert look.is_alive(), "the body still waits"
        look.join(10)


@pytest.mark.parametrize("bus", ["takes", "away-at-the-change"])
def test_words_go_out_under_the_attempt_they_were_received_under(world, monkeypatch, bus):
    """After a crash the same task goes on as its next attempt and keeps the run: what the run said before it is the
    first attempt's, also when the bus did not take it at once."""
    started(world.root, "run-s", "task-s")
    _asleep(world, "task-s", _attempt=1)
    journal, put, away = Journal(), world.bus.put, [False]

    def refuse(event):
        if away[0]:
            raise BrokenPipeError("the bus went away")
        put(event)

    monkeypatch.setattr(world.bus, "put", refuse)
    factory = _engine(journal)
    with _body(world, factory) as (runtime, tick):
        _knows_the_journal(runtime, factory)
        _beat(runtime, tick)
        assert journal.taken("run-s")
        journal.say("run-s", _speech("run-s", 1, "before the crash"))
        assert journal.taken("run-s")
        world.queue.PENDING[0]["_attempt"] = 2
        away[0] = bus != "takes"
        _beat(runtime, tick, beat=False)
        assert len(world.bus.frames()) == (bus == "takes"), "at once, before anything is heard for the next attempt"
        away[0] = False
        _beat(runtime, tick)
        journal.say("run-s", _speech("run-s", 2, "after it"))
        assert journal.taken("run-s")
        _beat(runtime, tick)
        assert len(journal.opens) == 1
    assert [(frame["task_attempt"], frame["progress_meta"]["delegated_activity"]["through_seq"])
            for frame in world.bus.frames()] == [(1, 1), (2, 2)]


def test_a_task_that_goes_and_returns_while_the_bus_is_slow_shows_each_word_once(world, monkeypatch):
    started(world.root, "run-a", "task-a")
    started(world.root, "run-s", "task-s")
    _asleep(world, "task-a")
    _asleep(world, "task-s", _attempt=1)
    journal, put, entered, go = Journal(), world.bus.put, threading.Event(), threading.Event()

    def slow(event):
        if event["task_id"] == "task-a" and not go.is_set():
            entered.set()
            assert go.wait(30)
        put(event)

    monkeypatch.setattr(world.bus, "put", slow)
    factory = _engine(journal)

    def looks(count):
        for _ in range(count):
            time.sleep(0.07)
            tick()
    with _body(world, factory, speaks=True) as (runtime, tick):
        _knows_the_journal(runtime, factory)
        tick()
        assert journal.taken("run-a") and journal.taken("run-s")
        journal.say("run-a", _speech("run-a", 1, "slowly"))
        assert _until(lambda: looks(1) or entered.is_set())
        journal.say("run-s", _speech("run-s", 1, "before"))
        assert journal.taken("run-s")
        journal.batches["run-s"] = [_frames([_speech("run-s", 1, "before")])]  # what a second opening would be served
        row = world.queue.PENDING.pop()
        looks(2)
        world.queue.PENDING.append({**row, "_attempt": 2})
        looks(2)
        go.set()
        assert _until(lambda: looks(1) or world.bus.frames("task-s"))
        assert _until(lambda: journal.taken("run-s"))
        journal.say("run-s", _speech("run-s", 2, "after"))
        assert _until(lambda: looks(1) or len(world.bus.frames("task-s")) > 1)
        looks(3)
    assert [(frame["task_attempt"], [part["text"] for part in frame["progress_meta"]["delegated_activity"]["parts"]])
            for frame in world.bus.frames("task-s")] == [(1, ["before"]), (2, ["after"])]


def _running(run_id, seq=1):
    return {"summary": {"runId": run_id, "state": "running", "effectiveAccess": "readonly"}, "lastSeq": seq,
            "pendingInteractions": []}


@pytest.mark.parametrize(("watch", "before"), [("deaf", []), ("deaf", ["fails"]), ("answers", ["running"] * 3)],
                         ids=["deaf-watch", "failed-read", "not-yet-over"])
def test_an_ended_journal_is_never_reopened_and_its_run_is_asked_by_address_until_custody_has_the_end(world, watch, before):
    """The end of a run's journal earns the run its own addressed read, again at every beat while that read fails or
    finds the run not over yet: the terminal is recorded though the body's shared watch is deaf throughout."""
    started(world.root, "run-s", "task-s")
    _asleep(world, "task-s")
    journal, reads = Journal(), []
    first = [_running("run-s") if what == "running" else _hole("observation_read_timeout") for what in before]
    factory = _engine(journal, details={"run-s": [*first, terminal("run-s")]}, reads=reads,
                      attention=[None, *(_hole("observation_read_timeout") for _ in range(20))] if watch == "deaf" else None)
    with _body(world, factory) as (runtime, tick):
        runtime.collection_ready = lambda: False
        _knows_the_journal(runtime, factory)
        _open(runtime, tick, journal)
        assert journal.taken("run-s")
        for _ in range(3):
            _beat(runtime, tick)
        assert reads == [], "while the journal goes on, the shared watch alone asks about the run"
        journal.say("run-s", _speech("run-s", 1, "done"), end=True)
        assert _until(lambda: journal.open_now == 0)
        for _ in before:
            _beat(runtime, tick)
            assert not current.run(world.root, "run-s").terminal_source
        _beat(runtime, tick)
        assert current.run(world.root, "run-s").terminal_state == "succeeded"
        for _ in range(5):
            _beat(runtime, tick)
        assert reads == ["run-s"] * (1 + len(before)) and journal.opens == [("run-s", 0)]
        assert runtime.feed.tails == {}, "nothing is kept once custody has the end and its words are out"
    assert [activity["through_seq"] for activity in _activities(world)] == [1]


@pytest.mark.parametrize("unshown", [False, True], ids=["words-out", "bus-away"])
def test_a_stream_that_breaks_without_an_end_is_opened_again_after_the_last_seq_received(world, monkeypatch, unshown):
    started(world.root, "run-s", "task-s")
    _asleep(world, "task-s")
    cut_frame = _frames([_speech("run-s", 3, "cut")])[:-20]
    journal = Journal({"run-s": [_frames([_speech("run-s", 1, "one"), _speech("run-s", 2, "two")]) + cut_frame,
                                 _frames([_speech("run-s", 3, "three")])]})
    factory, put, away = _engine(journal), world.bus.put, [unshown]

    def refuse(event):
        if away[0]:
            raise BrokenPipeError("the bus went away")
        put(event)

    monkeypatch.setattr(world.bus, "put", refuse)
    with _body(world, factory) as (runtime, tick):
        _knows_the_journal(runtime, factory)
        _open(runtime, tick, journal)
        assert journal.taken("run-s")
        journal.drop("run-s")
        assert _until(lambda: runtime.feed.tails["run-s"].closed)
        for _ in range(4 if unshown else 0):
            _beat(runtime, tick)
        if unshown:
            assert world.bus.frames() == [] and journal.opens == [("run-s", 0)], \
                "words the bus refused are offered again from memory; the engine is asked nothing"
            away[0] = False
        _beat(runtime, tick)
        _beat(runtime, tick)
        assert journal.taken("run-s") and journal.opens == [("run-s", 0), ("run-s", 2)]
        _beat(runtime, tick)
    assert [(a["after_seq"], a["through_seq"], [part["text"] for part in a["parts"]]) for a in _activities(world)] == [
        (0, 2, ["one", "two"]), (2, 3, ["three"])]


def test_the_body_stops_at_once_with_a_stream_still_waiting_for_its_headers_and_one_open(world):
    journal = Journal()
    factory = _engine(journal)
    with _body(world, factory) as (runtime, tick):
        _knows_the_journal(runtime, factory)
        for run_id, task_id in (("run-open", "task-a"), ("run-waits", "task-b")):
            started(world.root, run_id, task_id)
            _asleep(world, task_id)
            _beat(runtime, tick)
            assert _until(lambda: run_id in journal.streams and journal.open_now == 1 and journal.taken("run-open"))
            journal.headers.clear()  # the next opening is answered by nobody
        threads = {run_id: tail.thread for run_id, tail in runtime.feed.tails.items()}
        assert journal.opens == [("run-open", 0), ("run-waits", 0)]
        began = time.monotonic()
    assert time.monotonic() - began < 5 and journal.shut == ["run-open"]
    assert _until(lambda: not threads["run-open"].is_alive()) and threads["run-waits"].is_alive()
    journal.headers.set()
    assert _until(lambda: not threads["run-waits"].is_alive()), "it is cut as soon as it opens"
    assert journal.shut == ["run-open", "run-waits"] and world.bus.frames() == []


@pytest.mark.parametrize("why", ["body-stopped", "task-over"])
def test_a_receiver_that_comes_too_late_starts_nothing(world, monkeypatch, why):
    """Its thread runs only after the body stopped or the run's task was over: it opens no connection, whose handshake
    could outlive the body."""
    from types import SimpleNamespace

    late = []

    class Late:
        def __init__(self, *, target, args, **_kw):
            self.run = lambda: target(*args)

        def start(self):
            late.append(self)

        def is_alive(self):
            return True

    started(world.root, "run-s", "task-s")
    _asleep(world, "task-s")
    journal, made = Journal(), []
    factory = _engine(journal, made=made)
    with _body(world, factory) as (runtime, tick):
        _knows_the_journal(runtime, factory)
        monkeypatch.setattr(delegate_feed, "threading", SimpleNamespace(Thread=Late))
        _beat(runtime, tick)
        made.clear()
        if why == "task-over":
            world.queue.PENDING.clear()
            _beat(runtime, tick)
            late[0].run()
    late[0].run()
    assert len(late) == 1 and made == [] and journal.opens == []


@pytest.mark.parametrize("engine", ["another-store", "peer"])
def test_a_run_whose_engine_cannot_serve_its_journal_opens_nothing(world, monkeypatch, engine):
    """A recovered run is read from its own store alone, and a linked Ouroboros serves no journal: neither is dialled,
    however many beats pass (each dial is a connection the engine takes in one at a time)."""
    from ouroboros import execution_domain
    from ouroboros.gateways.peer import PeerGateway

    peer = {"kind": "peer", "place_id": "place", "link_id": "link"}
    started(world.root, "run-s", "task-s", **({"engine_ref": peer} if engine == "peer" else {
        "daemon_store_id": "store-a", "window_started_at": ""}))
    _asleep(world, "task-s")
    journal, made = Journal(), []
    factory = _engine(journal, made=made)
    factory.store_identity = "store-b"
    client = object.__new__(PeerGateway)
    client.engine_ref, client.store_identity = peer, ""
    monkeypatch.setattr(PeerGateway, "get_run", lambda self, run_id, **_kw: _running(run_id))
    monkeypatch.setattr(PeerGateway, "close", lambda self: None)
    monkeypatch.setattr(execution_domain, "bound_gateway", lambda ref, **_kw: client)
    with _body(world, factory) as (runtime, tick):
        _knows_the_journal(runtime, factory)
        made.clear()
        for _ in range(20):
            _beat(runtime, tick)
        assert runtime.observation("run-s").get("answered") is (engine == "peer")
        assert made == [] and journal.opens == [] and runtime.feed.tails == {}


@pytest.mark.parametrize("reason", ["task-over", "terminal-recorded", "stopped-and-settled"])
def test_a_stream_nobody_needs_is_shut_down_and_not_only_closed(world, monkeypatch, reason):
    """The task is over: at once, also between beats, and the words in hand still go to its card. Custody has the run's
    end though its journal goes on, or a Stop settled it and the source of that end was not kept: once a whole beat after
    that brings nothing."""
    from ouroboros import delegate_custody as custody

    entry = started(world.root, "run-s", "task-s")
    _asleep(world, "task-s")
    journal = Journal({"run-s": [_frames([_speech("run-s", 1, "one")])]})
    factory = _engine(journal)
    with _body(world, factory) as (runtime, tick):
        runtime.collection_ready = lambda: False
        _knows_the_journal(runtime, factory)
        _open(runtime, tick, journal)
        assert journal.taken("run-s")
        for _ in range(3):
            _beat(runtime, tick)
        assert journal.shut == [] and journal.open_now == 1, "a quiet run that is observed keeps its stream"
        if reason == "terminal-recorded":
            body.observe_run(world.root, entry, terminal("run-s"))
            _beat(runtime, tick)  # the silence before custody had the end counts for nothing
        elif reason == "stopped-and-settled":  # the row leaves the listing with it
            assert custody.emit(world.root, custody.SETTLED, {"run_id": "run-s", "task_id": "task-s", "state": "cancelled"})
            monkeypatch.setattr(runtime, "_held", lambda: {})
            _beat(runtime, tick)
        journal.say("run-s", _speech("run-s", 2, "the last words"))
        assert journal.taken("run-s")
        if reason != "task-over":
            _beat(runtime, tick)
            assert journal.shut == []
        else:
            world.queue.PENDING.clear()
            _beat(runtime, tick, beat=False)
            assert journal.shut == ["run-s"]
        for _ in range(3):
            _beat(runtime, tick)
        assert [a["through_seq"] for a in _activities(world)] == [1, 2]
        assert journal.shut == ["run-s"] and _until(lambda: journal.open_now == 0)
        assert journal.opens == [("run-s", 0)] and runtime.feed.tails == {}


@pytest.mark.parametrize("answer", [404, 410, 0], ids=["404", "410", "empty"])
@pytest.mark.parametrize("closed", ["with-its-end", "as-absent"])
def test_a_run_that_is_gone_is_not_dialled_until_its_task_ends(world, answer, closed):
    """The streams break and the engine no longer has the journals, while the task lives on. Once custody has a run's
    end, one more opening at the next beat and a beat of silence are all; one closed as absent is asked nothing."""
    ids = [f"run-{index}" for index in range(3)]
    entries = [started(world.root, run_id, "task-s") for run_id in ids]
    started(world.root, "run-on", "task-s")  # the parent's other run goes on, so the task is observed
    _asleep(world, "task-s")
    journal = Journal()
    absent = ClaudexorUnavailable("run_not_found", "no such run", status_code=404)
    factory = _engine(journal, details={run_id: [absent] for run_id in ids})
    with _body(world, factory) as (runtime, tick):
        runtime.collection_ready = lambda: False
        _knows_the_journal(runtime, factory)
        _beat(runtime, tick)
        assert _until(lambda: journal.open_now == 4)
        journal.gone = answer
        for run_id, entry in zip(ids, entries):
            journal.say(run_id, _speech(run_id, 1, "the last words"))
            assert journal.taken(run_id)
            journal.drop(run_id)
            if closed == "with-its-end":
                assert body.observe_run(world.root, entry, terminal(run_id))
            else:
                runtime._observe(entry)
                assert current.run(world.root, run_id).settled
        assert _until(lambda: journal.open_now == 1)
        for _ in range(3):
            for _ in range(5):  # the body looks more often than its beat
                _beat(runtime, tick, beat=False)
            _beat(runtime, tick)
            assert _until(lambda: all(tail.closed for run_id, tail in runtime.feed.tails.items() if run_id != "run-on"))
        assert set(runtime.feed.tails) == {"run-on"} and journal.open_now == 1
        assert len(journal.opens) == 4 + (3 if closed == "with-its-end" else 0)
    assert sorted((activity["run_id"], activity["through_seq"]) for activity in _activities(world)) == [
        (run_id, 1) for run_id in ids]


@pytest.mark.parametrize("answer", ["gone", "speaks-a-beat-later"])
def test_an_ended_run_is_asked_once_more_by_an_engine_slower_than_a_beat(world, answer):
    """Custody has the run's end, its stream broke, and the next opening is answered only after a whole beat. Refused, it
    was the last one though the parent goes on; opened, it has a beat of its own to bring the last words."""
    entry = started(world.root, "run-s", "task-s")
    started(world.root, "run-on", "task-s")  # the parent's other run goes on, so the task is observed
    _asleep(world, "task-s")
    journal = Journal()
    factory = _engine(journal)
    with _body(world, factory) as (runtime, tick):
        runtime.collection_ready = lambda: False
        _knows_the_journal(runtime, factory)
        _beat(runtime, tick)
        assert _until(lambda: journal.open_now == 2)
        journal.drop("run-s")
        assert body.observe_run(world.root, entry, terminal("run-s"))
        assert _until(lambda: runtime.feed.tails["run-s"].closed)
        journal.gone = 404 if answer == "gone" else None
        for _ in range(4 if answer == "gone" else 1):
            journal.headers.clear()
            for _ in range(2):  # the second beat finds the opening unanswered
                _beat(runtime, tick)
            journal.headers.set()
            assert _until(lambda: journal.open_now == 2 or all(
                tail.closed for run_id, tail in runtime.feed.tails.items() if run_id == "run-s"))
        if answer != "gone":
            _beat(runtime, tick)
            assert journal.shut == []
            journal.say("run-s", _speech("run-s", 1, "the last words"), end=True)
            assert _until(lambda: journal.open_now == 1)
            _beat(runtime, tick)
        assert set(runtime.feed.tails) == {"run-on"}
        assert [run_id for run_id, _after in journal.opens].count("run-s") == 2
    assert [activity["through_seq"] for activity in _activities(world)] == [1] * (answer != "gone")


def test_closing_the_body_cuts_the_streams_while_one_of_its_looks_stands_still(world, monkeypatch):
    monkeypatch.setattr(delegate_feed, "_TICK_SEC", 3600)
    started(world.root, "run-s", "task-s")
    _asleep(world, "task-s")
    journal = Journal()
    factory = _engine(journal)
    with _body(world, factory, speaks=True) as (runtime, tick):
        _knows_the_journal(runtime, factory)
        tick()
        assert journal.taken("run-s")
        time.sleep(0.2)  # the speech thread waits for its next beat
        runtime.close(wait=False)
        assert _until(lambda: journal.shut == ["run-s"], 5) and runtime.thread.is_alive()


def test_a_new_body_resumes_at_the_last_retained_range_and_a_task_nobody_holds_is_not_read(world):
    started(world.root, "run-r", "task-r")
    _asleep(world, "task-r")
    journal = Journal({"run-r": [_frames([_speech("run-r", 1, "one"), _speech("run-r", 2, "two")]),
                                 _frames([_speech("run-r", 1, "one"), _speech("run-r", 2, "two"),
                                          _speech("run-r", 3, "three")])]})
    factory = _engine(journal)
    with _body(world, factory) as (runtime, tick):
        _knows_the_journal(runtime, factory)
        _open(runtime, tick, journal)
        assert journal.taken("run-r")
        _beat(runtime, tick)
        assert len(world.bus.frames()) == 1
    delegate_activity.reset_process_memo()  # a restarted server: nothing of what this process showed is known
    with _body(world, factory) as (runtime, tick):
        _knows_the_journal(runtime, factory)
        _open(runtime, tick, journal)
        assert journal.taken("run-r")
        _beat(runtime, tick)
        assert journal.opens == [("run-r", 0), ("run-r", 0)], "the retained range (1..2) is read again once"
        assert [activity["through_seq"] for activity in _activities(world)] == [2, 3]
    world.queue.PENDING.clear()  # the task is over: nobody has a card for the run's words
    with _body(world, factory) as (runtime, tick):
        _knows_the_journal(runtime, factory)
        _beat(runtime, tick)
        assert runtime.feed.tails == {} and len(journal.opens) == 2


def test_the_frame_has_the_shape_its_worker_gave_it(world, monkeypatch):
    """The body's frame for a delegated record is the event the task's own worker emitted for it."""
    import queue as queue_module
    from types import SimpleNamespace

    from ouroboros.agent import OuroborosAgent
    from ouroboros.subagent_messages import initiator_meta, subagent_message_meta

    task = {"id": "child-1", "chat_id": 9, "_attempt": 2, "delegation_role": "subagent", "parent_task_id": "root-1",
            "root_task_id": "root-1", "metadata": {"initiator": "consciousness", "subagent_role": "researcher"}}
    _asleep(world, "child-1", chat_id=9, **{k: v for k, v in task.items() if k not in ("id", "chat_id")})
    record = {"v": 1, "task_id": "child-1", "run_id": "run-c", "after_seq": 0, "through_seq": 1,
              "source": {"kind": "run_events", "read_through": 1, "events": 1},
              "parts": [{"kind": "message", "actor": "codex/a1", "text": "hi", "first_seq": 1, "last_seq": 1}]}
    target = delegate_feed.live_tasks(["child-1"])["child-1"]
    delegate_feed.publisher("child-1", target)("speech", delegated_activity=record)
    worker = SimpleNamespace(_event_queue=queue_module.Queue(), _last_progress_ts=0.0,
                             _current_chat_id=None, _current_task_id=None)
    bound = {**task["metadata"], **{key: task[key] for key in ("parent_task_id", "root_task_id", "delegation_role")}}
    meta = subagent_message_meta(bound, task_id="child-1", event="progress")  # the worker's own projection
    meta.update(initiator_meta(bound))
    emit = OuroborosAgent._bind_task_progress(worker, "child-1", 9, meta, task_attempt=2)
    worker._emit_progress = lambda text, **kw: OuroborosAgent._emit_progress(worker, text, **kw)
    emit("speech", delegated_activity=record)
    ours, theirs = world.bus.frames()[0], worker._event_queue.get_nowait()
    assert {**ours, "ts": ""} == {**theirs, "ts": ""}
    assert ours["progress_meta"]["delegated_activity"] == record


def test_an_engine_without_the_run_journal_keeps_the_window_view(world):
    started(world.root, "run-w", "task-w")
    _asleep(world, "task-w")

    def detail(seq, rows):
        return {"summary": {"runId": "run-w", "state": "running", "effectiveAccess": "readonly"}, "lastSeq": seq,
                "timeline": [{"type": "message", "title": text, "textKind": "message", "detail": text,
                              "harnessId": "codex", "attemptId": "a1"} for text in rows], "pendingInteractions": []}
    details = {"run-w": [detail(2, ["one", "two"]), detail(2, ["one", "two"]), detail(3, ["one", "two", "three"])]}
    factory = _engine(details=details, routes=())
    with _body(world, factory) as (runtime, _tick):
        runtime.feed.refresh(runtime._held())
        entry = current.run(world.root, "run-w")
        for _ in range(3):
            runtime._observe(entry)
    frames = world.bus.frames()
    assert [frame["progress_meta"]["delegated_activity"]["source"]["kind"] for frame in frames] == ["timeline_window"] * 2
    assert [frame["progress_meta"]["delegated_activity"]["through_seq"] for frame in frames] == [2, 3], \
        "an unchanged detail publishes nothing"
    observation = frames[0]["progress_meta"]["executor_observation"]
    assert (observation["run_id"], observation["harness_id"], observation["revision"]) == ("run-w", "codex", 2)


def _engine_refusal(code, retryable):
    """The engine's own refusal inside an open event stream (``run-events-stream.ts``)."""
    from tests.test_delegated_activity import _refusal

    return _refusal(code, retryable)


def _reclaimed_detail(run_id, seq, texts):
    return {"summary": {"runId": run_id, "state": "running", "effectiveAccess": "readonly"}, "lastSeq": seq,
            "timeline": [{"type": "message", "title": text, "textKind": "message", "detail": text,
                          "harnessId": "codex", "attemptId": "a1"} for text in texts], "pendingInteractions": []}


@pytest.mark.parametrize(("served", "retryable"), [([(1, "hello"), (2, "world")], False), ([], True)],
                         ids=["partial-then-reclaimed", "refused-at-once"])
def test_a_refused_journal_shows_what_it_served_and_a_refusal_for_good_is_not_read_again(world, served, retryable):
    """#3051 on the body's feed: the words served before the engine's refusal reach the owner, a retryable refusal
    is a failed read asked again next beat, and a refusal for good is never read again."""
    entry = started(world.root, "run-s", "task-s")
    _asleep(world, "task-s")
    code = "run_event_not_found" if retryable else "run_expired_by_retention"
    journal = Journal({"run-s": [_frames([_speech("run-s", seq, text) for seq, text in served])
                                 + _engine_refusal(code, retryable)]})
    factory = _engine(journal)
    with _body(world, factory) as (runtime, tick):
        _knows_the_journal(runtime, factory)
        _open(runtime, tick, journal)
        assert _until(lambda: runtime.feed.tails["run-s"].closed)
        for _ in range(3):
            _beat(runtime, tick)
        if retryable:
            assert journal.taken("run-s") and journal.opens == [("run-s", 0), ("run-s", 0)]
            assert not delegate_feed.journal_refused(entry)
        else:
            [activity] = _activities(world)
            assert activity["through_seq"] == 2 and "hello" in world.bus.frames()[0]["text"]
            assert delegate_feed.journal_refused(entry) and runtime.feed.tails == {}
            assert journal.opens == [("run-s", 0)], "refused for good: no second read"
    assert len(world.bus.frames()) == (0 if retryable else 1)


def test_after_a_refusal_for_good_the_window_view_shows_first_the_words_a_failed_frame_left(world, monkeypatch):
    """#3051: the frame of the words read just before the refusal could not be handed over. The journal is not read
    again; the body's detail read shows those words first (its window view), then the range it cannot show."""
    entry = started(world.root, "run-s", "task-s")
    _asleep(world, "task-s")
    journal = Journal({"run-s": [_frames([_speech("run-s", 1, "hello"), _speech("run-s", 2, "world")])
                                 + _engine_refusal("run_expired_by_retention", False)]})
    factory = _engine(journal, details={"run-s": [_reclaimed_detail("run-s", 5, ["later words"])]})
    real_put, failed = world.bus.put, []

    def put_after_a_failure(event):
        if not failed:
            failed.append(event)
            raise RuntimeError("progress channel closed")
        real_put(event)

    monkeypatch.setattr(world.bus, "put", put_after_a_failure)
    with _body(world, factory) as (runtime, tick):
        _knows_the_journal(runtime, factory)
        assert _until(lambda: _beat(runtime, tick) or failed) and delegate_feed.journal_refused(entry)
        _beat(runtime, tick)
        assert world.bus.frames() == [] and journal.opens == [("run-s", 0)] and runtime.feed.tails == {}
        runtime._observe(current.run(world.root, "run-s"))
    shown = [frame["progress_meta"]["delegated_activity"] for frame in world.bus.frames()]
    assert [part["text"] for part in shown[0]["parts"]] == ["hello", "world"], "the undelivered words come first"
    assert shown[1]["source"]["kind"] == "timeline_window" and shown[1]["source"]["retryable"] is False
    assert shown[1]["gaps"][0]["reason"] == "stream_error:run_expired_by_retention"
    assert shown[1]["gaps"][0]["retryable"] is False
    assert journal.opens == [("run-s", 0)], "a journal refused for good is not read again"


def test_a_refusal_with_nothing_new_publishes_the_shown_ranges_availability_once(world, monkeypatch):
    """#3051: an earlier range was shown but its full source could not be kept here; the engine then refuses the
    journal for good with no new event. Live readers learn the range is not recoverable from a reread, once."""
    from ouroboros.subagent_messages import delegated_activity_meta

    started(world.root, "run-s", "task-s")
    _asleep(world, "task-s")
    monkeypatch.setattr(delegate_activity, "_persist", lambda *_a, **_kw: {})
    journal = Journal({"run-s": [_frames([_speech("run-s", 1, "earlier words " * 200)])]})
    factory = _engine(journal)
    with _body(world, factory) as (runtime, tick):
        _knows_the_journal(runtime, factory)
        assert _until(lambda: _beat(runtime, tick) or world.bus.frames())
        journal.streams["run-s"].wire.put(_engine_refusal("run_expired_by_retention", False))
        assert _until(lambda: _beat(runtime, tick) or not runtime.feed.tails)
        for _ in range(3):
            _beat(runtime, tick)
    first, second = _activities(world)
    assert first["source"].get("retained") is False
    assert (second["after_seq"], second["through_seq"]) == (0, 1) and not second["parts"] and not second.get("gaps")
    assert second["source"]["kind"] == "timeline_window" and second["source"]["retryable"] is False
    assert delegated_activity_meta(second, task_id="task-s") == second
    assert journal.opens == [("run-s", 0)]


def test_a_run_on_a_work_engine_is_followed_through_that_engine(world, monkeypatch):
    """#3054: a run started on a work engine is read through that engine; the owned engine's transport never reads it.
    Only the body's observer attaches to an engine elsewhere; the journal goes through what the observer holds open."""
    from ouroboros import execution_domain

    bound = {"kind": "work", "descriptor": "/work/descriptor", "store": "work-store"}
    started(world.root, "run-w", "task-w", engine_ref=bound)
    _asleep(world, "task-w")
    journal, made, seen = Journal({"run-w": [_frames([_speech("run-w", 1, "from the work engine")])]}), [], []
    work = _engine(journal, details={"run-w": [_running("run-w")]})
    monkeypatch.setattr(execution_domain, "bound_gateway",
                        lambda ref, **kw: seen.append((ref, kw.get("attach", True))) or work())
    with _body(world, _engine(None, routes=(), made=made)) as (runtime, tick):
        assert _until(lambda: _beat(runtime, tick) or world.bus.frames())
        assert journal.opens == [("run-w", 0)] and made == [] and seen == [(bound, True), (bound, False)], \
            "one client observes the run, one receives its journal"
    assert "from the work engine" in world.bus.frames()[0]["text"]


@pytest.mark.parametrize("fails", ["second_put", "first_record"])
def test_what_a_failed_frame_left_is_offered_again_from_memory_once_and_in_order(world, monkeypatch, fails):
    """One read of an ended journal whose skipped seqs cut it into several frames (``delegate_activity._frames``), the
    bus refusing the second, or the first frame failing before it was made: the next beat hands over what follows the
    last frame that went out, and the engine is asked nothing for it."""
    started(world.root, "run-w", "task-w")
    _asleep(world, "task-w")
    served = [_speech("run-w", seq, f"Step {seq}.") for seq in range(2, 201, 2)]  # each skipped seq a hole
    handed = 80 if fails == "second_put" else 0
    journal = Journal({"run-w": [_frames(served, end=True)]})
    real, puts, record, made = world.bus.put, [], delegate_activity._record, []

    def put(event):
        puts.append(event)
        if fails == "second_put" and len(puts) == 2:
            raise BrokenPipeError("the bus went away")
        real(event)

    def first_record(*args, **kwargs):  # nothing staged, nothing handed: the reader fails before its first frame
        made.append(1)
        if len(made) == 1:
            raise OSError("the record could not be made")
        return record(*args, **kwargs)

    monkeypatch.setattr(world.bus, "put", put)
    if fails == "first_record":
        monkeypatch.setattr(delegate_activity, "_record", first_record)
    factory = _engine(journal, details={"run-w": [_running("run-w")]})
    with _body(world, factory) as (runtime, tick):
        _knows_the_journal(runtime, factory)
        _open(runtime, tick, journal)
        assert _until(lambda: runtime.feed.ended("run-w"))
        tail = runtime.feed.tails["run-w"]
        _beat(runtime, tick)
        assert tail.shown == handed and len(world.bus.frames()) == handed // 80, "only through the frame handed over"
        assert [event.seq for event in tail.read.events] == list(range(handed + 2, 201, 2))
        _beat(runtime, tick)
        assert tail.shown == 200 and not tail.read.events
        assert journal.opens == [("run-w", 0)]
    assert [part["seq"] for activity in _activities(world) for part in activity["parts"]] == list(range(2, 201, 2)), \
        "every served seq shown once, in order"


# One cited message as the Claude adapter journals it: its blocks stream as drafts no key completes,
# one text then names the drafts it joins, and the typed answer repeats that text.
KEYS, WHOLE = ["claude:ses-1:1:0", "claude:ses-1:1:1"], "Part one. Part two."
CITED = [_speech("run-s", seq, text, harness_id="claude", attempt_id="a01", **facts) for seq, text, facts in (
    (1, "Part one.", {"speech": {"key": KEYS[0], "op": "fragment"}, "payload": {"delta": True}}),
    (2, " Part two.", {"speech": {"key": KEYS[1], "op": "fragment"}, "payload": {"delta": True}}),
    (3, WHOLE, {"payload": {"joined_speech_keys": KEYS}}),
    (4, WHOLE, {"final": True, "payload": {"final_source": "result"}}))]


@pytest.mark.parametrize(("beats", "spans", "shown", "said"), [
    pytest.param([(4, "")], [(0, 4)], "", [": Part one. Part two."], id="one-beat"),
    pytest.param([(1, ""), (2, ""), (3, ""), (4, "")], [(0, 1), (1, 2), (2, 3), (3, 4)], WHOLE,
                 [": Part one.", ":  Part two.", " (complete as streamed above)"], id="a-beat-each"),
    pytest.param([(1, ""), (2, "bus"), (3, "bus"), (4, "")], [(0, 1), (1, 4)], "Part one.",
                 [": Part one.", " (continued, complete):  Part two."], id="bus-away"),
    pytest.param([(1, ""), (2, "stream"), (4, "")], [(0, 1), (1, 2), (2, 4)], WHOLE,
                 [": Part one.", ":  Part two.", " (complete as streamed above)"], id="stream-broken"),
])
def test_a_text_joining_two_drafts_is_said_once_however_beats_bus_and_stream_cut_it(
        world, monkeypatch, beats, spans, shown, said):
    """Each beat finds the journal written through one seq, and may find the bus away or the stream broken. The text
    takes the place of drafts read with it and adds only what no earlier frame showed. A refused beat showed nothing:
    its words are offered again from memory, neither lost nor doubled. A stream opened again goes on from the drafts
    already heard."""
    started(world.root, "run-s", "task-s")
    _asleep(world, "task-s")
    journal, put, fails, heard = Journal(), world.bus.put, "", 0

    def take(event):
        if fails == "bus":
            raise BrokenPipeError("the bus went away")
        put(event)

    monkeypatch.setattr(world.bus, "put", take)
    factory = _engine(journal)
    with _body(world, factory) as (runtime, tick):
        _knows_the_journal(runtime, factory)
        _beat(runtime, tick)
        for through, fails in beats:
            assert journal.taken("run-s"), "a stream is open, after a break too"
            journal.say("run-s", *CITED[heard:through])
            assert journal.taken("run-s")
            heard = through
            if fails == "stream":
                journal.drop("run-s")
                assert _until(lambda: runtime.feed.tails["run-s"].closed)
            _beat(runtime, tick)
    assert journal.opens == [("run-s", 0), *(("run-s", seq) for seq, broke in beats if broke == "stream")]
    activities = _activities(world)
    assert [(activity["after_seq"], activity["through_seq"]) for activity in activities] == spans
    *drafts, joined, answer = [part for activity in activities for part in activity["parts"]]
    assert (joined["text"], joined.get("speech")) == (WHOLE, {"key": KEYS[0], "op": "complete", "joined": KEYS})
    assert ("".join(part["text"] for part in drafts), joined.get("carried", 0)) == (shown, len(shown))
    assert (answer["text"], answer.get("final")) == (WHOLE, True)
    lines = [line for frame in world.bus.frames() for line in frame["text"].splitlines()]
    assert [line.removeprefix("claude · a01") for line in lines if line.startswith("claude")] == [
        *said, f" (answer): {WHOLE}"], "each word once, then the typed answer"


def test_the_body_records_an_async_questions_whole_set_fact_for_its_parent(world):
    """#3066: the parent's view of a run never reads a question that holds nothing as a blocked agent."""
    from ouroboros.tools.control_task_results import _delegated_run_facts

    entry = started(world.root, "run-q", "task-q")
    feed = delegate_feed.Feed(world.root)
    fact = {"run_state": "running", "waiting_on_user": True, "async_questions_only": True, "answered": True}
    feed.record(entry, fact)
    record, why = delegate_feed.read_observation(world.root, "run-q")
    assert not why and (record["waiting_on_user"], record["async_questions_only"]) == (True, True)
    [row] = _delegated_run_facts(world.root, "task-q")
    assert row["observation"]["observed_waiting_on_user"] is True
    assert row["observation"]["observed_async_questions_only"] is True
    feed.record(entry, {**fact, "async_questions_only": False})  # a blocking question arrived: the fact changes
    [row] = _delegated_run_facts(world.root, "task-q")
    assert row["observation"]["observed_waiting_on_user"] is True and "observed_async_questions_only" not in row["observation"]


def test_the_body_holds_every_observed_run_to_its_recorded_grant(world, monkeypatch):
    from ouroboros import usage_accounting

    monkeypatch.setattr(usage_accounting, "record_subscription_session", lambda *a, **kw: "attempt")
    wide = started(world.root, "run-wide", "task-a")  # its start row records the readonly grant
    fine = started(world.root, "run-fine", "task-a")

    def running(run_id, access):
        return [{"summary": {"runId": run_id, "state": "running", "effectiveAccess": access}, "lastSeq": 3,
                 "pendingInteractions": []}]
    factory = _engine(details={"run-wide": running("run-wide", "full"), "run-fine": running("run-fine", "readonly")},
                      routes=())
    with _body(world, factory) as (runtime, _tick):
        runtime._observe(wide)
        runtime._observe(fine)
        runtime._observe(current.run(world.root, "run-wide"))  # the next beat reads the stopped run again
    assert factory.cancels == [("run-wide", "access_profile_widened")], "one stop, the floor's own reason"
    assert current.run(world.root, "run-wide").containment_fault.get("reason") == "access_profile_widened"
    assert not current.run(world.root, "run-fine").containment_fault, "a run within its grant is left alone"


@pytest.mark.parametrize("first", ["answered", "refused"])
def test_a_new_body_holds_the_runs_it_finds_working_to_their_grants(world, monkeypatch, first):
    """After a restart the engine's shared answer says only that a run works, not with what access: a run wider than its
    grant is found by its first details all the same, though it asks nothing and has not ended."""
    from ouroboros import usage_accounting

    monkeypatch.setattr(usage_accounting, "record_subscription_session", lambda *a, **kw: "attempt")
    details = {run_id: [{**_running(run_id), "summary": {**_running(run_id)["summary"], "effectiveAccess": access}}]
               for run_id, access in (("run-fine", "readonly"), ("run-wide", "full"))}
    for run_id in details:
        started(world.root, run_id, "task-a")
        if first == "refused":
            details[run_id].insert(0, ClaudexorUnavailable("daemon_busy", "local RPC timed out", status_code=503))
    factory = _engine(details=details, routes=(WAIT_MANY,))
    with _body(world, factory) as (runtime, tick):
        for _ in range(2 if first == "answered" else 5):
            _beat(runtime, tick)
    assert factory.cancels == [("run-wide", "access_profile_widened")]
    assert not current.run(world.root, "run-fine").containment_fault


def test_the_wake_read_leaves_a_recorded_grant_to_the_body_and_holds_a_row_without_one(tmp_path, monkeypatch):
    """A wake's one read (``tools/delegate._read_run``) does not cancel a run whose start row recorded its grant: the
    body holds that run's floor. A row with no recorded grant has only the read's live derivation, which halts it."""
    from tests._delegated_transport_shared import _delegating_ctx, _isolation_stub
    from ouroboros.tools import delegate

    ctx = _delegating_ctx(tmp_path, acting=False)
    for access, status in (("readonly", "progress"), ("", "refused")):
        cancelled = _isolation_stub(monkeypatch, run_dir=tmp_path / "run-1", effective_access="full")
        delegate._CUSTODY.clear()
        delegate._CUSTODY["run-1"] = delegate._RunCustody(task_id=ctx.task_id, route_id="some-route", model="m",
                                                          project_id="prj", access=access, mode="ask")
        out = json.loads(delegate._read_run(ctx, "run-1", 0))
        assert out["status"] == status, (access, out)
        assert bool(cancelled) is (not access)
    delegate._CUSTODY.clear()


def _hole(reason="daemon_unreachable"):
    return ClaudexorUnavailable("daemon_unreachable", "nothing answered", observation_timeout=True,
                                observation_reason=reason)


def test_an_unreachable_engine_is_one_owner_line_each_way_per_episode(world):
    """N passes nothing answered tell each live task once; the first answered pass tells it once more and closes
    the episode. A slow read and a refusal that never reached the daemon say nothing, and the second episode is a
    second pair of lines on both client surfaces (its own stamp, named in the text)."""
    a1, a2, b = (started(world.root, rid, tid) for rid, tid in (("run-a1", "task-a"), ("run-a2", "task-a"),
                                                               ("run-b", "task-b")))
    _asleep(world, "task-a")
    _asleep(world, "task-b", chat_id=8)
    passes = [_hole(), _hole(), _hole("observation_read_timeout"), None, _hole("observation_read_timeout"),
              None, _hole(), None]
    factory = _engine(attention=passes)
    with _body(world, factory) as (runtime, _tick):
        runtime.feed.refresh(runtime._held())
        entries = [current.run(world.root, entry.run_id) for entry in (a1, a2, b)]
        for index in range(len(passes)):
            if index == 6:
                time.sleep(0.002)  # a second episode in another millisecond
                runtime._drop_observer_gateway()
                runtime._gateway = lambda: (_ for _ in ()).throw(ClaudexorUnavailable("daemon_not_discovered", "gone"))
                with pytest.raises(ClaudexorUnavailable):
                    runtime._watch(entries)  # never reached the daemon: opens nothing, closes nothing
                del runtime._gateway
            runtime._watch(entries)
    lines = [(frame["task_id"], frame["text"], frame["progress_meta"]) for frame in world.bus.frames()]
    for task in ("task-a", "task-b"):
        mine = [(text, meta) for task_id, text, meta in lines if task_id == task]
        assert [text.startswith("💬 Delegation daemon unreachable since ") for text, _ in mine] == [
            True, False, True, False], mine
        assert [text.startswith("💬 Delegation daemon reachable again; the outage that began at ")
                for text, _ in mine] == [False, True, False, True], mine
        keys = [meta["toast_once"] for _, meta in mine]
        assert len(set(keys)) == 4 and all(key.startswith(f"{task}:delegation_daemon_") for key in keys)
        assert keys[0].rsplit(":", 1)[1] == keys[1].rsplit(":", 1)[1] != keys[2].rsplit(":", 1)[1]
        assert [meta["toast_tone"] for _, meta in mine] == ["warn", "ok", "warn", "ok"]
        assert {meta["task_incident"] for _, meta in mine} == {"delegation_daemon_unreachable"}


def test_the_body_records_a_runs_state_for_its_parent_when_it_changes_and_removes_it_once_settled(world, monkeypatch):
    """The parent's view of a held run (``delegate_feed.read_observation``) has one writer, the body: a record when
    the run's state or question changes or the engine stops or resumes answering (the owner line's outage class),
    dated by when that began, never once per read; a slow read changes nothing. A settled run's record goes, and a
    new body removes the records an earlier one left for runs it no longer holds."""
    from types import SimpleNamespace

    from ouroboros import delegate_custody as custody

    clock = [1_800_000_000.0]
    monkeypatch.setattr(delegate_feed, "time", SimpleNamespace(
        time=lambda: clock[0], strftime=time.strftime, gmtime=time.gmtime, monotonic=time.monotonic))
    writes, real = [], delegate_feed.atomic_write_json
    monkeypatch.setattr(delegate_feed, "atomic_write_json", lambda path, value: writes.append(value) or real(path, value))
    entry = started(world.root, "run-p", "task-p")

    def detail(run_id="run-p", asks=False):
        return {"summary": {"runId": run_id, "state": "running", "effectiveAccess": "readonly", "waitingOnUser": asks},
                "lastSeq": 3, "pendingInteractions": []}
    details = {"run-p": [detail()]}
    leftover = delegate_feed.observation_path(world.root, "run-gone")
    with _body(world, _engine(details=details, routes=())) as (runtime, _tick):
        for _ in range(3):
            runtime._observe(entry)
            clock[0] += 5
        assert [(w["run_state"], w["answered"], w["since"]) for w in writes] == [
            ("running", True, "2027-01-15T08:00:00Z")], "three reads of one state: one record"
        details["run-p"][:] = [detail("run-p", asks=True)]
        runtime._observe(entry)
        clock[0] += 5
        runtime._unanswered([entry], _hole(), None)
        clock[0] += 5
        runtime._unanswered([entry], _hole(), None)
        runtime._unanswered([entry], _hole("observation_read_timeout"), None)
        assert len(writes) == 3
        record, why = delegate_feed.read_observation(world.root, "run-p")
        assert why == "" and (record["run_state"], record["waiting_on_user"], record["reason"]) == (
            "running", True, "daemon_unreachable"), "the last answered state stands beside why it is not current"
        assert (record["since"], record["last_answered_at"]) == ("2027-01-15T08:00:20Z", "2027-01-15T08:00:15Z")
        runtime._observe(entry)
        assert len(writes) == 4 and delegate_feed.read_observation(world.root, "run-p")[0]["answered"] is True
        assert custody.emit(world.root, custody.SETTLED, {"run_id": "run-p", "task_id": "task-p", "state": "succeeded"})
        runtime.feed.refresh(runtime._held())
        assert delegate_feed.read_observation(world.root, "run-p") == (None, "no_observation_record")
    leftover.write_text("{}", encoding="utf-8")  # an earlier body's record of a run that settled while none ran
    kept = started(world.root, "run-k", "task-k")
    with _body(world, _engine(details={"run-k": [detail("run-k")]}, routes=())) as (runtime, _tick):
        runtime._observe(kept)
        runtime.feed.refresh(runtime._held())
        assert not leftover.exists() and delegate_feed.read_observation(world.root, "run-k")[1] == ""


@pytest.mark.parametrize("runs", [20, 60, 200])
def test_one_observer_reads_every_run_at_once_and_a_quiet_run_blocks_no_speech(world, runs):
    """The cost of one observer at 20/60/200 held runs: one open stream per run, each on the run's own transport and
    thread, no pool width in between, and one job that publishes for all of them. With every other run quiet, one
    run's two spans reach the owner, each once, and further beats open nothing."""
    for index in range(runs):
        started(world.root, f"run-{index:03d}", f"task-{index:03d}")
        _asleep(world, f"task-{index:03d}")
    journal, made = Journal({"run-000": [_frames([_speech("run-000", 1, "first")])]}), []
    factory = _engine(journal, made=made)
    with _body(world, factory) as (runtime, tick):
        _knows_the_journal(runtime, factory)
        made.clear()
        _open(runtime, tick, journal)
        assert _until(lambda: journal.open_now == runs) and journal.taken("run-000")
        _beat(runtime, tick)
        journal.say("run-000", _speech("run-000", 2, "second"))
        assert journal.taken("run-000")
        for _ in range(3):
            _beat(runtime, tick)
        assert [(frame["task_id"], frame["progress_meta"]["delegated_activity"]["through_seq"])
                for frame in world.bus.frames()] == [("task-000", 1), ("task-000", 2)]
        assert len(made) == len(journal.opens) == journal.open_now == runs, "the compact pass keeps the observer's own"
        assert len(runtime.observers.threads) < 5, "a quiet stream is no job the body's close would wait for"
    assert runtime.observers.threads == set() and _until(lambda: journal.open_now == 0)


@pytest.mark.parametrize("runs", [20, 60, 200])
def test_an_engine_outage_costs_each_followed_run_one_attempt_per_beat_and_none_while_nothing_answers(world, runs, tmp_path):
    """Every stream's transport refuses: each run tries once per beat, never in a busy loop, however often the body looks
    in between. Once the body's own watch goes unanswered too, no run dials, though the engine's process stands under its
    descriptor; the first answer opens each stream once."""
    from types import SimpleNamespace

    from ouroboros.gateways.claudexor_metadata import descriptor_stamp

    for index in range(runs):
        started(world.root, f"run-{index:03d}", f"task-{index:03d}")
        _asleep(world, f"task-{index:03d}")
    attempts, journal = [], Journal()
    looks = 5 if runs == 20 else 1
    factory = _engine(journal, attention=[*[None] * (2 + 2 * looks), *(_hole("observation_read_timeout") for _ in range(3))])
    (tmp_path / "engine.json").write_text("{}", encoding="utf-8")
    factory._endpoint = SimpleNamespace(descriptor_path=str(tmp_path / "engine.json"), token="t",
                                        descriptor_identity=descriptor_stamp(tmp_path / "engine.json"))

    def refusing():
        attempts.append(1)
        raise _hole()

    def settled():
        return _until(lambda: all(tail.closed for tail in runtime.feed.tails.values()))
    with _body(world, factory) as (runtime, tick):
        _knows_the_journal(runtime, factory)
        runtime._gateway = refusing
        for beat in (1, 2):
            _beat(runtime, tick)
            assert settled()
            for _ in range(looks):
                _beat(runtime, tick, beat=False)
            assert settled() and len(attempts) == runs * beat
        for _ in range(3):  # the watch goes unanswered
            _beat(runtime, tick)
        del runtime._gateway
        assert len(attempts) == runs * 2 and journal.opens == []
        for _ in range(3):  # answered again at the first of them
            _beat(runtime, tick)
        assert _until(lambda: journal.open_now == runs) and len(journal.opens) == runs
