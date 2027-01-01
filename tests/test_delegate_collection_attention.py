"""The body observer watches held runs through the compact wait and reads detail on a reason."""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import Future
from contextlib import suppress

import pytest

from ouroboros import delegate_collection as body
from ouroboros import delegate_custody_current as current
from ouroboros import delegate_feed
from ouroboros.delegate_feed import _TICK_SEC
from ouroboros.gateways import claudexor_observation as obs
from ouroboros.gateways import claudexor_run_events as run_events
from ouroboros.gateways.claudexor import _READ_TIMEOUT_SEC, SHORT_POLL_TIMEOUT_SEC, ClaudexorUnavailable
from tests.test_delegate_body_collection import started, terminal

TOKEN_A = "a" * 43
TOKEN_B = "b" * 43
# A running run past its first event as the engine shows it: with the profile it enforced, which the
# body's rights floor reads on every detail it fetches (the narrowest never breaches a grant).
RUNNING = {"state": "running", "effectiveAccess": "readonly"}


def _summary(status="running", pending=False, token=TOKEN_A):
    return {"status": status, "pending": pending, "token": token, "problem": None}


def _wake(reason, summaries, attention=()):
    return {"wakeReason": reason, "attention": list(attention), "summaries": summaries}


def _retryable(code="store_closed"):
    exc = ClaudexorUnavailable(code, "the store is closed for maintenance", status_code=503)
    exc.problem = {"code": code, "message": "the store is closed for maintenance", "retryable": True}
    return exc


def _question(interaction_id="int-1"):
    return {"interactionId": interaction_id, "runId": "run-one", "questions": [
        {"id": "q1", "question": "Which branch?", "options": [], "multi_select": False}]}


class Engine:
    """An engine listing the compact wait: scripted per pass, details on demand; ``repaired`` says
    whether its route accepts the problem acknowledgement (the contract probe's answer)."""
    engine_version = "4.8.1"
    engine_build_sha = "sha-attention"
    store_identity = ""
    routes = [{"method": "POST", "path": "/v2/runs/wait-many"}]
    repaired = True
    probe_answer = None  # when set, the contract probe raises (an exception) or returns it instead
    blocking_opt_in = False  # the route also answers the ``includeBlocking`` opt-in (claudexor #628)
    opt_in_probes: list = []
    wakes: list = []
    details: dict = {}
    requests: list = []
    probes: list = []
    detail_reads: list = []
    catalog: list = []
    hold = False  # honour the requested hold (an engine default stands in for ``None``)

    def operations(self, *, timeout_sec=None):
        if Engine.catalog and isinstance(Engine.catalog[0], BaseException):
            raise Engine.catalog.pop(0)
        return list(self.routes)

    def wait_run_attention(self, targets, *, wait_ms, timeout_sec, include_blocking=False):
        if targets == [{"runId": obs.PROBE_RUN_ID, "seen": None}]:
            if include_blocking and not Engine.blocking_opt_in:  # a strict input that predates the opt-in
                Engine.opt_in_probes.append(wait_ms)
                raise ClaudexorUnavailable("invalid_request", "Unrecognized key(s): 'includeBlocking'", status_code=400)
            Engine.probes.append(wait_ms)
            if isinstance(Engine.probe_answer, BaseException):
                raise Engine.probe_answer
            if Engine.probe_answer is not None:
                return Engine.probe_answer
            if not Engine.repaired:
                raise ClaudexorUnavailable("invalid_request", "targets[0].seen: expected string", status_code=400)
            return _wake("timeout", [{"status": None, "pending": None, "token": None, "problem": "not_found"}])
        Engine.requests.append({"targets": targets, "wait_ms": wait_ms,
                                **({"include_blocking": True} if include_blocking else {})})
        if Engine.hold:
            time.sleep((25_000 if wait_ms is None else wait_ms) / 1000)
        answer = Engine.wakes.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def get_run(self, rid, **kwargs):
        Engine.detail_reads.append(rid)
        answer = Engine.details[rid]
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def close(self):
        pass


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    """The real runtime with its driver parked; ``step`` runs one tick and joins its passes."""
    monkeypatch.setattr(obs, "_SUPPORT", {})
    monkeypatch.setattr(run_events, "_SUPPORT", {})
    Engine.wakes, Engine.details, Engine.requests, Engine.detail_reads, Engine.catalog = [], {}, [], [], []
    Engine.probes, Engine.hold, Engine.repaired, Engine.probe_answer = [], False, True, None
    Engine.blocking_opt_in, Engine.opt_in_probes = False, []
    release, entered = threading.Event(), threading.Event()
    tick = body.BodyRuntime.tick

    def park(_runtime):
        entered.set()
        assert release.wait(10)

    monkeypatch.setattr(body.BodyRuntime, "tick", park)
    instance = body.start_body_runtime(tmp_path, gateway_factory=Engine)
    assert entered.wait(3)
    # These tests start past the first look; ``step.newborn`` puts a new body's own state back.
    born, instance._compact_wait = instance._compact_wait, True

    def step():
        tick(instance)
        with instance.lock:
            jobs = list(instance.reads.values()) + list(instance.collections.values())
        for job in jobs:
            job.result(timeout=5)
        with instance.lock:
            jobs = list(instance.reads.values())
        for job in jobs:  # the pass hands each due detail to its run's own read, which may fail on its own
            job.exception(timeout=5)

    step.tick = lambda: tick(instance)
    step.newborn = lambda: setattr(instance, "_compact_wait", born)
    try:
        yield instance, step
    finally:
        instance.close(wait=False)
        release.set()
        instance.close(wait=True)


def test_a_quiet_run_is_watched_and_held_to_its_grant(tmp_path, runtime):
    """#6097: the shared wait names no access, so a quiet row of a run with a recorded grant still owes its rights
    floor the one detail read -- a run the engine ran wider is held within seconds, not only at a question, a problem
    or its end. The row is remembered; the grant is held by that one read, and only by it."""
    instance, step = runtime
    entry = started(tmp_path)
    Engine.details[entry.run_id] = {"summary": {"runId": entry.run_id, **RUNNING}, "lastSeq": 1, "pendingInteractions": []}
    Engine.wakes.append(_wake("timeout", [_summary()]))
    step()
    assert Engine.requests[0]["targets"] == [{"runId": entry.run_id}]
    assert Engine.requests[0]["wait_ms"] == _TICK_SEC * 1000, "the hold is the observer's own tick window"
    assert Engine.detail_reads == [entry.run_id], "the quiet row's grant is held with its one detail read"
    fact = instance.observation(entry.run_id)
    assert fact["answered"] is True and fact["run_state"] == "running" and fact["waiting_on_user"] is False


def test_a_later_run_is_held_to_its_grant_on_its_quiet_row(tmp_path, runtime, monkeypatch):
    """#6097: the body already serves the shared wait when this run starts, so the wait reports it. A quiet row of it
    -- no question, no problem, not ended -- used to be only remembered, so its grant went unchecked until one of those
    events; a run the engine ran wider was then stopped at its end or first question instead of within seconds. The
    quiet row now owes its grant the one detail read that holds it, and a conforming run is held and left standing."""
    instance, step = runtime
    checked = []
    monkeypatch.setattr(body, "hold_to_grant", lambda _root, _gateway, entry, _detail: checked.append(entry.run_id))
    started(tmp_path, rid="run-late", tid="task-late")
    Engine.details["run-late"] = {"summary": {"runId": "run-late", **RUNNING}, "lastSeq": 1, "pendingInteractions": []}
    Engine.wakes.append(_wake("timeout", [_summary()]))
    step()
    assert checked == ["run-late"], "the later run's quiet row holds its grant, before any question or end"
    assert instance.observation("run-late")["run_state"] == "running"


def test_first_compact_status_holds_the_next_dispatch(tmp_path, runtime, monkeypatch):
    from copy import copy

    from ouroboros import delegate_custody as custody, owner_pause
    from ouroboros.task_results import write_task_result
    from tests._budget_pause_exact_helpers import _loop_ctx
    from tests._delegated_transport_shared import Engine as Transport, _bind_without_state, _rows
    from tests._owner_pause_ended_helpers import REQUEST, _decide, _fence, _pending

    monkeypatch.setattr(custody, "_CUSTODY", {})
    # The serving store the recovered run was admitted in (the real gateway learns it at
    # handshake); the compact summary's position link alone never proves the store.
    monkeypatch.setattr(Engine, "store_identity", "store-a")
    write_task_result(tmp_path, "root-1", "running", root_task_id="root-1")
    assert _decide(tmp_path, _pending(tmp_path, "root-1", "lost"))
    ctx, _ = _loop_ctx(tmp_path, "root-1")
    transport = Transport(tmp_path)
    job = transport.accept("lost", REQUEST)
    rid = transport.commands[job]["run"]
    with transport.gateway() as gateway:
        entry = _bind_without_state(tmp_path, gateway, transport, rid)
    instance, _ = runtime
    Engine.wakes.append(ClaudexorUnavailable("daemon_unreachable", "read timed out",
                         observation_timeout=True, observation_reason="observation_read_timeout"))
    instance._watch([entry], hold=False)
    assert instance.observation(rid)["answered"] is False and not Engine.detail_reads
    assert not owner_pause.fence_closed(_fence(tmp_path))
    for observer in (entry, copy(entry)):  # Both readers loaded the row before either observed activity.
        Engine.wakes.append(_wake("timeout", [_summary("running")]))
        instance._watch([observer], hold=False)
        fact = instance.observation(rid)
        assert fact["answered"] and fact["run_state"] == "running" and not Engine.detail_reads
        with pytest.raises(owner_pause.OwnerPauseRefused):
            owner_pause.run_operation(ctx, lambda: pytest.fail("dispatch crossed the new fence"))
    assert len(_rows(tmp_path, custody.START_STATE_OBSERVED, "lost")) == 1
    assert _fence(tmp_path)["observe_only"] and not transport.creates and not transport.cancels


def test_the_compact_summary_of_another_store_never_consumes_the_recovered_start_state(tmp_path, runtime,
                                                                                             monkeypatch):
    """The summary's position link names the run but proves no store: a substituted store's row
    keeps ``unknown``; the genuine store's summary establishes it."""
    from ouroboros import delegate_custody as custody, owner_pause
    from ouroboros.task_results import write_task_result
    from tests._delegated_transport_shared import Engine as Transport, _bind_without_state, _rows
    from tests._owner_pause_ended_helpers import REQUEST, _decide, _fence, _pending

    monkeypatch.setattr(custody, "_CUSTODY", {})
    write_task_result(tmp_path, "root-1", "running", root_task_id="root-1")
    assert _decide(tmp_path, _pending(tmp_path, "root-1", "lost"))
    transport = Transport(tmp_path)
    job = transport.accept("lost", REQUEST)
    rid = transport.commands[job]["run"]
    with transport.gateway() as gateway:
        entry = _bind_without_state(tmp_path, gateway, transport, rid)
    instance, _ = runtime
    monkeypatch.setattr(Engine, "store_identity", "store-b")  # the daemon serves another store now
    instance._watch([entry], hold=False)
    fact = instance.observation(rid)
    assert not fact["answered"] and fact["error_code"] == "run_store_mismatch"
    assert not Engine.requests and not Engine.detail_reads
    assert current.run(tmp_path, rid).resume_start_state == "unknown"
    assert not _rows(tmp_path, custody.START_STATE_OBSERVED) and not owner_pause.fence_closed(_fence(tmp_path))
    monkeypatch.setattr(Engine, "store_identity", "store-a")  # the genuine store answers again
    Engine.wakes.append(_wake("timeout", [_summary("running")]))
    instance._watch([entry], hold=False)
    assert current.run(tmp_path, rid).resume_start_state == "running"
    assert len(_rows(tmp_path, custody.START_STATE_OBSERVED, "lost")) == 1


@pytest.mark.parametrize("detail_fallback", [False, True])
def test_compact_watch_omits_a_foreign_recovered_run_without_skipping_its_neighbor(tmp_path, runtime, monkeypatch,
                                                                              detail_fallback):
    instance, _ = runtime
    entry = started(tmp_path, daemon_store_id="store-a", window_started_at="")
    neighbor = started(tmp_path, rid="run-two", tid="task-two", daemon_store_id="store-b", window_started_at="")
    assert entry.resume_start_state is None and neighbor.resume_start_state is None
    monkeypatch.setattr(Engine, "store_identity", "store-b")
    Engine.details.update({entry.run_id: terminal(entry.run_id, "foreign"), neighbor.run_id: terminal(neighbor.run_id)})
    original_wait = Engine.wait_run_attention

    def wait(self, targets, **kwargs):
        if targets != [{"runId": obs.PROBE_RUN_ID, "seen": None}]:
            Engine.wakes.append(ClaudexorUnavailable("not_found", "no such route", status_code=404)
                if detail_fallback else _wake("attention", [_summary("succeeded")] * len(targets), range(len(targets))))
        return original_wait(self, targets, **kwargs)

    monkeypatch.setattr(Engine, "wait_run_attention", wait)
    instance._watch([entry, neighbor], hold=False)
    for job in list(instance.reads.values()):
        job.result(timeout=5)
    assert Engine.requests[0]["targets"] == [{"runId": neighbor.run_id}]
    assert Engine.detail_reads == [neighbor.run_id]
    assert current.run(tmp_path, neighbor.run_id).terminal_source
    assert not current.run(tmp_path, entry.run_id).terminal_source and entry.run_id not in instance.seen
    assert not instance.observation(entry.run_id)["answered"]

    instance._drop_observer_gateway()
    monkeypatch.setattr(Engine, "store_identity", "store-a")
    Engine.details[entry.run_id] = terminal(entry.run_id, "original")
    instance._observe(entry)
    fresh = current.run(tmp_path, entry.run_id)
    assert Engine.detail_reads == [neighbor.run_id, entry.run_id]
    assert body._read_source(tmp_path, fresh, fresh.terminal_source)["primaryOutput"]["text"] == "original"


def test_attention_fetches_the_question_before_the_token_is_acknowledged(tmp_path, runtime):
    instance, step = runtime
    entry = started(tmp_path)
    asked = {"summary": {"runId": entry.run_id, **RUNNING, "waitingOnUser": True},
             "lastSeq": 2, "pendingInteractions": [_question()]}
    Engine.details[entry.run_id] = asked
    Engine.wakes.append(_wake("attention", [_summary(pending=True, token=TOKEN_B)], attention=[0]))
    step()
    assert Engine.detail_reads == [entry.run_id]
    assert current.run(tmp_path, entry.run_id).pending_interaction_ids == ["int-1"]
    assert instance.seen[entry.run_id] == TOKEN_B
    Engine.wakes.append(_wake("timeout", [_summary(pending=True, token=TOKEN_B)]))
    step()
    assert Engine.requests[1]["targets"] == [{"runId": entry.run_id, "seen": TOKEN_B}]
    assert Engine.detail_reads == [entry.run_id], "a known question is not fetched again"


def test_a_failed_fetch_leaves_the_token_unacknowledged_so_the_question_wakes_again(tmp_path, runtime):
    instance, step = runtime
    entry = started(tmp_path)
    Engine.details[entry.run_id] = ClaudexorUnavailable("daemon_busy", "local RPC timed out", status_code=503)
    Engine.wakes.append(_wake("attention", [_summary(pending=True, token=TOKEN_B)], attention=[0]))
    step()
    assert Engine.detail_reads == [entry.run_id]
    assert entry.run_id not in instance.seen
    assert instance.observation(entry.run_id)["error_code"] == "daemon_busy"


def test_a_slow_detail_holds_no_other_run_and_still_arrives(tmp_path, runtime, monkeypatch):
    """#5935: ended runs were read one after another, five seconds for each; the first that took longer closed the
    shared client, so every run behind it stayed unread and its author slept on."""
    instance, step = runtime
    runs = {rid: started(tmp_path, rid=rid, tid="task-" + rid) for rid in ("run-a", "run-b", "run-c", "run-d")}
    Engine.details.update({rid: terminal(rid, "answer of " + rid) for rid in runs})
    release, bounds, get_run = threading.Event(), [], Engine.get_run

    def slow(self, rid, **kwargs):
        bounds.append(kwargs.get("timeout_sec"))
        assert rid != "run-b" or release.wait(60)
        return get_run(self, rid, **kwargs)

    monkeypatch.setattr(Engine, "get_run", slow)
    ended = [_summary("succeeded", token=TOKEN_B)] * 3
    Engine.wakes.append(_wake("attention", [*ended, _summary()], attention=[0, 1, 2]))
    try:
        instance._watch(list(runs.values()), hold=False)
        with instance.lock:
            reads = dict(instance.reads)
        assert set(reads) == {"run-a", "run-b", "run-c"}
        for rid in ("run-a", "run-c"):
            reads[rid].result(timeout=30)
            assert current.run(tmp_path, rid).terminal_source and instance.seen[rid] == TOKEN_B
        assert not current.run(tmp_path, "run-b").terminal_source and "run-b" not in instance.seen
        Engine.wakes.append(_wake("timeout", [_summary()]))
        step.tick()
        with instance.lock:
            again, watching = instance.reads["run-b"], instance.reads[instance._WATCH]
        watching.result(timeout=30)
        assert again is reads["run-b"], "one read of a run at a time"
        assert Engine.requests[-1]["targets"] == [{"runId": "run-d"}], "a run being read is not asked about again"
    finally:
        release.set()
    reads["run-b"].result(timeout=30)
    assert current.run(tmp_path, "run-b").terminal_source and instance.seen["run-b"] == TOKEN_B
    # run-d is a quiet row too: #6097 holds its grant with one detail read of its own, beside the three ends.
    assert bounds == [60.0] * 4, "an ordinary read's bound, always named: without one a remote engine brings its files first"


@pytest.mark.parametrize("ended", [True, False])
def test_a_detail_the_busy_store_refused_stays_owed(tmp_path, runtime, monkeypatch, ended):
    """``emit`` answers False when the store was busy: acknowledged all the same, the end or the question would never be
    read again and its author would sleep until something else woke it."""
    instance, step = runtime
    entry = started(tmp_path)
    Engine.details[entry.run_id] = terminal(entry.run_id) if ended else {
        "summary": {"runId": entry.run_id, **RUNNING, "waitingOnUser": True}, "lastSeq": 2, "pendingInteractions": [_question()]}
    due = _wake("attention", [_summary("succeeded" if ended else "running", pending=not ended, token=TOKEN_B)], attention=[0])
    Engine.wakes.extend([due, due])
    with monkeypatch.context() as busy:
        busy.setattr(body.c, "emit", lambda *_args, **_kwargs: False)
        step()
    assert entry.run_id not in instance.seen and instance.observation(entry.run_id)["answered"]
    step()
    row = current.run(tmp_path, entry.run_id)
    assert row.terminal_state == "succeeded" if ended else row.pending_interaction_ids == ["int-1"]
    assert instance.seen[entry.run_id] == TOKEN_B and Engine.detail_reads == [entry.run_id] * 2


def test_only_an_expired_read_bound_is_said_aloud(tmp_path, runtime, caplog):
    instance, step = runtime
    late = ClaudexorUnavailable("daemon_unavailable", "failed after 60.0s: ReadTimeout")
    late.observation_reason = "observation_read_timeout"
    gone = ClaudexorUnavailable("daemon_unavailable", "connection refused")
    gone.observation_reason = "daemon_unreachable"
    for rid, error in (("run-late", late), ("run-gone", gone)):
        started(tmp_path, rid=rid, tid="task-" + rid)
        Engine.details[rid] = error
    Engine.wakes.append(_wake("attention", [_summary("succeeded", token=TOKEN_B)] * 2, attention=[0, 1]))
    Engine.wakes.append(_wake("timeout", [_summary()] * 2))
    with caplog.at_level(logging.WARNING, logger=body.log.name):
        step()
        step()
    said = [record.getMessage() for record in caplog.records if "remains owed" in record.getMessage()]
    assert len(said) == 1 and "run-late" in said[0] and "60.0s" in said[0]


def test_a_terminal_wake_retains_the_source_through_one_detail_read(tmp_path, runtime):
    instance, step = runtime
    entry = started(tmp_path)
    Engine.details[entry.run_id] = terminal(entry.run_id)
    Engine.wakes.append(_wake("attention", [_summary(status="succeeded", token=TOKEN_B)], attention=[0]))
    step()
    fresh = current.run(tmp_path, entry.run_id)
    assert fresh.terminal_state == "succeeded" and fresh.terminal_source
    assert Engine.detail_reads == [entry.run_id]


def test_a_hole_is_remembered_as_unanswered_and_never_raises_out_of_the_pass(tmp_path, runtime):
    instance, step = runtime
    entry = started(tmp_path)
    Engine.wakes.append(ClaudexorUnavailable("daemon_unreachable", "read bound expired",
                                             observation_timeout=True, observation_reason="observation_read_timeout"))
    step()
    fact = instance.observation(entry.run_id)
    assert fact["answered"] is False and fact["error_code"] == "daemon_unreachable"
    assert Engine.detail_reads == []


@pytest.mark.parametrize("kind", ["not_found", "snapshot_unavailable"])
def test_a_problem_row_takes_the_addressed_read_that_may_say_absent_then_acknowledges_it(tmp_path, runtime, kind):
    instance, step = runtime
    entry = started(tmp_path)
    Engine.details[entry.run_id] = {"summary": {"runId": entry.run_id, **RUNNING}, "lastSeq": 1,
                                    "pendingInteractions": []}
    Engine.wakes.append(_wake("problems", [{"status": None, "pending": None, "token": None, "problem": kind}]))
    step()
    assert Engine.detail_reads == [entry.run_id], "a problem row is not absence; the addressed read decides"
    assert instance.observation(entry.run_id)["run_state"] == "running"
    assert instance.seen[entry.run_id] == obs.ACKNOWLEDGED_PROBLEM
    Engine.wakes.append(_wake("timeout", [{"status": None, "pending": None, "token": None, "problem": kind}]))
    step()
    assert Engine.requests[1]["targets"] == [{"runId": entry.run_id, "seen": None}], "acknowledged: the engine holds again"
    assert Engine.detail_reads == [entry.run_id, entry.run_id], "the addressed read is taken again, not spun"


def test_a_problem_row_whose_addressed_read_fails_stays_unacknowledged(tmp_path, runtime):
    instance, step = runtime
    entry = started(tmp_path)
    Engine.details[entry.run_id] = ClaudexorUnavailable("daemon_busy", "local RPC timed out", status_code=503)
    Engine.wakes.append(_wake("problems", [{"status": None, "pending": None, "token": None, "problem": "not_found"}]))
    step()
    assert Engine.detail_reads == [entry.run_id] and entry.run_id not in instance.seen


def test_an_engine_whose_route_rejects_the_acknowledgement_keeps_todays_beat_of_one_detail_per_run(tmp_path, runtime):
    instance, step = runtime
    instance._compact_wait = False  # never learned on this engine
    Engine.repaired = False  # lists the route, serves it unrepaired: the release number says nothing
    entry = started(tmp_path)
    other = started(tmp_path, rid="run-two", tid="task-two")
    for rid in (entry.run_id, other.run_id):
        Engine.details[rid] = {"summary": {"runId": rid, **RUNNING}, "lastSeq": 1, "pendingInteractions": []}
    step()
    assert Engine.requests == [] and sorted(Engine.detail_reads) == [entry.run_id, other.run_id]
    assert Engine.probes == [0], "probed once, remembered for this engine identity"
    step()
    assert len(Engine.detail_reads) == 4 and Engine.probes == [0]


def _held(tmp_path, count):
    """``count`` running runs, each with a detail the engine would serve by its address."""
    ids = [started(tmp_path, rid=f"run-{i}", tid=f"task-{i}").run_id for i in range(count)]
    Engine.details.update({rid: {"summary": {"runId": rid, **RUNNING}, "lastSeq": 1, "pendingInteractions": []}
                           for rid in ids})
    return ids


def _working(monkeypatch, *script):
    """The engine answers each shared pass that every run it was asked about works; ``script`` holds what its next passes
    raise instead (None: nothing)."""
    script, asked = list(script), Engine.wait_run_attention

    def wait(self, targets, **kwargs):
        if targets[0]["runId"] != obs.PROBE_RUN_ID:
            Engine.wakes.append((script.pop(0) if script else None) or _wake("timeout", [_summary()] * len(targets)))
        return asked(self, targets, **kwargs)

    monkeypatch.setattr(Engine, "wait_run_attention", wait)


def _details(monkeypatch, before=lambda _rid: None):
    """The details being read and, at the start of each, how many were; ``before`` runs inside a read, ahead of its answer."""
    reading, most, answer = [], [], Engine.get_run

    def get_run(self, rid, **kwargs):
        reading.append(rid)
        most.append(len(reading))
        try:
            before(rid)
            return answer(self, rid, **kwargs)
        finally:
            reading.remove(rid)

    monkeypatch.setattr(Engine, "get_run", get_run)
    return reading, most


def _lost(reason="observation_read_timeout"):
    return ClaudexorUnavailable("daemon_unreachable", "nothing answered", observation_timeout=True, observation_reason=reason)


def _until(check, timeout=20.0):
    deadline = time.monotonic() + timeout
    while not check() and time.monotonic() < deadline:
        time.sleep(0.01)
    return check()


def test_a_new_body_asks_once_for_all_its_runs_and_reads_them_only_one_after_another(tmp_path, runtime, monkeypatch):
    """Before anybody asked, one shared pass finds out whether the engine serves the wait; a read per run at once, each
    on a connection of its own, kept a slow engine from answering a restarted body at all. Each run with a recorded
    grant still gets the one read its rights floor needs, in turn; a row that recorded none has nothing to hold it to."""
    from ouroboros import delegate_custody as custody

    instance, step = runtime
    step.newborn()
    ids = _held(tmp_path, 19)
    assert custody.record_started(tmp_path, custody.RunCustody(
        run_id="run-old", task_id="task-old", invocation_id="inv-old", route_id="test", model="test", mode="ask"))
    bounds, asked = [], Engine.wait_run_attention
    monkeypatch.setattr(Engine, "wait_run_attention", lambda self, targets, **kw: (
        bounds.append(kw["timeout_sec"]), asked(self, targets, **kw))[1])
    _reading, most = _details(monkeypatch, lambda _rid: time.sleep(0.005))
    Engine.wakes += [_wake("timeout", [_summary()] * 20)] * 2
    step()
    assert Engine.probes == [0], "one question for all, not one per run"
    assert sorted(row["runId"] for row in Engine.requests[0]["targets"]) == sorted([*ids, "run-old"])
    assert len(Engine.requests) == 1 and Engine.detail_reads == sorted(ids) and set(most) == {1}
    assert all(instance.observation(rid)["run_state"] == "running" for rid in ids)
    assert Engine.requests[0]["wait_ms"] == 0 and set(bounds) == {_READ_TIMEOUT_SEC}, "as a run's own first read had it"
    step()
    assert Engine.requests.pop()["wait_ms"] == _TICK_SEC * 1000 and bounds[-1] == SHORT_POLL_TIMEOUT_SEC, "then it holds"
    assert len(Engine.detail_reads) == len(ids), "once, not at every beat"
    # A run asked for while a pass is out gets its present state beside it, at once.
    late = started(tmp_path, rid="run-late", tid="task-late")
    instance.reads[instance._WATCH] = Future()  # the pass still out
    assert instance.ensure_runs([(late.run_id, late.invocation_id)], task_id=late.task_id)
    Engine.wakes.append(_wake("timeout", [_summary()]))
    step.tick()
    instance.reads[instance._PRIME].result(timeout=5)
    instance.reads.pop(instance._WATCH)
    assert Engine.requests[1] == {"targets": [{"runId": "run-late"}], "wait_ms": 0}
    assert instance.observation("run-late")["run_state"] == "running"


@pytest.mark.parametrize("engine", ["refuses-one", "is-slow", "holds-expire", "quick"])
def test_each_run_found_at_the_start_has_one_detail_held_to_its_grant(tmp_path, runtime, monkeypatch, engine):
    """The shared answer names no access. A refused read stays owed, and the next run goes first; replies longer than a
    beat, and holds that expire meanwhile, stop no other run and let no second read out beside the first; a run custody
    closed meanwhile is not read."""
    from ouroboros import delegate_custody as custody

    monkeypatch.setattr(delegate_feed, "_TICK_SEC", 0.05)
    instance, step = runtime
    step.newborn()
    ids, checked, refused, go = _held(tmp_path, 4), [], [], threading.Event()
    slow = engine in ("is-slow", "holds-expire")

    def before(rid):
        assert go.wait(30)
        time.sleep(0.2 if slow else 0)
        if engine == "refuses-one" and rid == ids[0] and not refused:
            refused.append(rid)
            raise _retryable()

    _reading, most = _details(monkeypatch, before)
    monkeypatch.setattr(body, "hold_to_grant", lambda _root, _gateway, entry, _detail: checked.append(entry.run_id))
    _working(monkeypatch, None, *[_lost()] * (9999 if engine == "holds-expire" else 0))

    def looked(times=1):
        for _ in range(times):
            step.tick()
            time.sleep(0.02)
        return len(checked) >= 3
    assert _until(lambda: looked() or most)
    assert custody.emit(tmp_path, custody.CLOSED_ABSENT, {"run_id": ids[1], "task_id": "task-1", "reason": "test"})
    go.set()
    assert _until(looked)
    looked(10)
    left = [ids[2], ids[3], ids[0]] if engine == "refuses-one" else [ids[0], ids[2], ids[3]]
    assert checked == left and refused == ids[:1] * (engine == "refuses-one") and set(most) == {1}


def test_an_engine_that_refuses_the_owed_details_is_asked_for_one_a_pass_in_turn(tmp_path, runtime, monkeypatch):
    instance, step = runtime
    step.newborn()
    ids = _held(tmp_path, 3)
    Engine.details.update({rid: _retryable() for rid in ids})
    _working(monkeypatch)
    for _ in range(5):
        step()
    assert Engine.detail_reads == [*ids, *ids[:2]] and len(Engine.requests) == 5


def test_a_question_the_engine_keeps_refusing_leaves_the_other_runs_their_detail(tmp_path, runtime, monkeypatch):
    """Its read, asked again by every pass and longer than a beat each time, is not one of the owed ones in turn."""
    monkeypatch.setattr(delegate_feed, "_TICK_SEC", 0.05)
    instance, step = runtime
    step.newborn()
    (asks, quiet), go, checked = _held(tmp_path, 2), threading.Event(), []

    def before(rid):
        if rid == asks:
            assert go.wait(30)
            raise _retryable()

    def wait(self, targets, **kwargs):
        if targets[0]["runId"] != obs.PROBE_RUN_ID:
            index = [row["runId"] for row in targets].index(asks)
            rows = [_summary(pending=at == index) for at in range(len(targets))]
            Engine.wakes.append(_wake("attention", rows, attention=[index]))
        return answers(self, targets, **kwargs)

    _details(monkeypatch, before)
    answers = Engine.wait_run_attention
    monkeypatch.setattr(Engine, "wait_run_attention", wait)
    monkeypatch.setattr(body, "hold_to_grant", lambda _root, _gateway, entry, _detail: checked.append(entry.run_id))
    for _ in range(3):
        go.clear()
        step.tick()
        instance.reads[instance._WATCH].result(timeout=10)
        go.set()
        assert instance.reads[asks].exception(timeout=5)
    assert checked == [quiet]


def test_while_the_first_question_is_out_a_later_run_waits_for_the_next_pass_with_the_others(tmp_path, runtime, monkeypatch):
    """The first reply is lost. Answered meanwhile, a pass for one later run would have spoken for the engine, and the
    runs of the lost one were never held to their grants."""
    instance, step = runtime
    step.newborn()
    ids, go, asked = _held(tmp_path, 2), threading.Event(), []
    _working(monkeypatch)
    answers = Engine.wait_run_attention

    def wait(self, targets, **kwargs):
        if targets[0]["runId"] != obs.PROBE_RUN_ID:
            asked.append(sorted(row["runId"] for row in targets))
            if len(asked) == 1:
                assert go.wait(30)
                raise _lost()
        return answers(self, targets, **kwargs)

    monkeypatch.setattr(Engine, "wait_run_attention", wait)
    step.tick()
    assert _until(lambda: asked)
    late = started(tmp_path, rid="run-late", tid="task-late")
    Engine.details["run-late"] = Engine.details["run-0"]
    assert instance.ensure_runs([(late.run_id, late.invocation_id)], task_id=late.task_id)
    step.tick()
    for key, job in list(instance.reads.items()):
        if key != instance._WATCH:
            job.exception(timeout=5)
    first = instance.reads[instance._WATCH]
    go.set()
    first.result(timeout=5)
    for _ in range(3):
        step()
    assert sorted(Engine.detail_reads) == [*ids, "run-late"], "each held to its grant once"
    assert asked == [ids, *[[*ids, "run-late"]] * 3]


def test_a_pass_beside_the_shared_one_reads_none_of_the_details_still_owed(tmp_path, runtime, monkeypatch):
    instance, step = runtime
    step.newborn()
    ids, go = _held(tmp_path, 3), threading.Event()
    reading, most = _details(monkeypatch, lambda _rid: go.wait(30))
    _working(monkeypatch)
    assert _until(lambda: step.tick() or reading)
    late = started(tmp_path, rid="run-late", tid="task-late")
    assert instance.ensure_runs([(late.run_id, late.invocation_id)], task_id=late.task_id)
    step.tick()
    try:
        assert _until(lambda: instance.observation("run-late").get("run_state") == "running")
        instance.reads[instance._PRIME].exception(timeout=10)
        assert reading == ids[:1] and most == [1]
    finally:
        go.set()
    assert _until(lambda: step.tick() or len(Engine.detail_reads) == 3)
    assert Engine.detail_reads == ids and set(most) == {1}


def test_the_last_detail_begun_after_a_pass_is_in_before_the_next_pass_asks(tmp_path, runtime, monkeypatch):
    """Cut off with the beat it was begun in, it held the one connection the next pass needs, and that pass had to dial
    behind every stream a restarted body opens."""
    monkeypatch.setattr(delegate_feed, "_TICK_SEC", 1.0)
    instance, step = runtime
    step.newborn()
    ids, beside = _held(tmp_path, 4), []
    reading, _most = _details(monkeypatch, lambda _rid: time.sleep(0.6))
    _working(monkeypatch)
    answers = Engine.wait_run_attention
    monkeypatch.setattr(Engine, "wait_run_attention", lambda self, targets, **kw: (
        beside.extend(reading), answers(self, targets, **kw))[1])
    while len(Engine.detail_reads) < 4 and len(Engine.requests) < 9:
        step.tick()
        instance.reads[instance._WATCH].result(timeout=10)
    assert beside == [] and Engine.detail_reads == ids and len(Engine.requests) == 2


@pytest.mark.parametrize("beat", [1.0, 0.5], ids=["whole", "cut-short"])
def test_a_first_read_that_hangs_holds_the_shared_wait_for_a_beat_at_most(tmp_path, runtime, monkeypatch, beat):
    """The next passes come while it is out, each a beat later; no other run's read overtakes it, nor when a wait ends
    before its time, as one may by a step of the Windows clock."""
    from ouroboros import delegate_containment

    waited = delegate_containment.wait
    monkeypatch.setattr(delegate_containment, "wait", lambda reads, timeout: waited(reads, timeout * beat))
    monkeypatch.setattr(delegate_feed, "_TICK_SEC", 0.05)
    instance, step = runtime
    step.newborn()
    ids, release = _held(tmp_path, 2), threading.Event()
    reading, _most = _details(monkeypatch, lambda rid: rid != ids[0] or release.wait(30))
    _working(monkeypatch)
    try:
        for look in (1, 2, 3):
            step.tick()
            instance.reads[instance._WATCH].result(timeout=5)
            assert len(Engine.requests) == look, "the next pass comes while the read is still out"
        assert reading == ids[:1] and Engine.detail_reads == []
    finally:
        release.set()
    assert instance.reads[ids[0]].exception(timeout=5) is None
    step()
    assert Engine.detail_reads == ids


@pytest.mark.parametrize("engine", ["not-listed", "unrepaired", "unread-catalog"])
def test_a_new_body_reads_each_run_from_its_second_look_on_where_the_engine_has_no_wait(tmp_path, runtime, monkeypatch,
                                                                                       engine):
    instance, step = runtime
    step.newborn()
    ids = _held(tmp_path, 3)
    if engine == "not-listed":
        monkeypatch.setattr(Engine, "routes", [{"method": "GET", "path": "/v2/runs/:id"}])
    elif engine == "unrepaired":
        Engine.repaired = False
    else:  # an answer that is no catalog: it says nothing of the wait, and the runs are not kept waiting for it
        Engine.catalog += [ClaudexorUnavailable("malformed_response", "not a list", status_code=200) for _ in range(9)]
    step()
    assert Engine.requests == [] and Engine.detail_reads == []
    for look in (1, 2):
        step()
        assert sorted(Engine.detail_reads) == sorted(ids * look), "one beat later at most, then every beat"
    assert all(instance.observation(rid)["run_state"] == "running" for rid in ids)


@pytest.mark.parametrize("silent", ["connection", "catalog", "probe", "busy"])
def test_an_engine_that_does_not_answer_a_new_body_is_asked_once_per_beat(tmp_path, runtime, silent):
    """Silent, or busy with its own recovery: either way it said nothing about the wait, and is not read run by run."""
    instance, step = runtime
    step.newborn()
    ids = _held(tmp_path, 20)
    hole = ClaudexorUnavailable("daemon_unreachable", "read bound expired", observation_timeout=True,
                                observation_reason="observation_read_timeout")
    asked = []

    def ask(*_args, **_kwargs):
        asked.append(silent)
        raise hole

    if silent == "connection":
        instance.gateway_factory = ask
    elif silent == "catalog":
        Engine.catalog += [hole] * 3
    else:
        Engine.probe_answer = hole if silent == "probe" else ClaudexorUnavailable(
            "daemon_recovery_only", "the engine is recovering", status_code=503)
    for beat in (1, 2, 3):
        with suppress(ClaudexorUnavailable):  # the pass that got no client fails as a job
            step()
        assert Engine.detail_reads == [] and Engine.requests == [], "silence is no answer about the wait"
        assert {"connection": len(asked), "catalog": 3 - len(Engine.catalog)}.get(silent, len(Engine.probes)) == beat
    assert all(instance.observation(rid)["run_state"] == "" for rid in ids), "each run knows nothing was learned of it"
    assert {instance.observation(rid)["answered"] for rid in ids} == {silent == "busy"}
    instance.gateway_factory, Engine.probe_answer = Engine, None  # it answers again
    Engine.wakes.append(_wake("timeout", [_summary()] * 20))
    step()
    assert Engine.detail_reads == sorted(ids), "one after another, for each run's grant"
    assert all(instance.observation(rid)["run_state"] == "running" for rid in ids)


def test_the_first_question_stays_due_until_the_engine_answered_it_for_the_runs(tmp_path, runtime, monkeypatch):
    """The probe is answered and the connection breaks on the first real pass: taken for an engine known to serve the
    wait, one whose replies need ten seconds was asked within the short bound for ever after, and nobody was heard."""
    instance, step = runtime
    step.newborn()
    [rid, *_others] = _held(tmp_path, 3)
    asks, asked = [], Engine.wait_run_attention
    monkeypatch.setattr(Engine, "wait_run_attention", lambda self, targets, **kw: (
        asks.append((kw["wait_ms"], kw["timeout_sec"])), asked(self, targets, **kw))[1])
    lost = ClaudexorUnavailable("daemon_unreachable", "connection reset", observation_timeout=True,
                                observation_reason="daemon_unreachable")
    Engine.wakes += [lost, lost, *[_wake("timeout", [_summary()] * 3)] * 2]
    step()
    instance._observe(current.run(tmp_path, rid))  # a run's own read asks the probe alone: it answers for no pass
    step()
    step()
    assert set(asks) == {(0, _READ_TIMEOUT_SEC)}, "at once, within an ordinary read's bound, until it is answered"
    assert instance.observation("run-2")["run_state"] == "running"
    step()
    assert asks[-1] == (_TICK_SEC * 1000, SHORT_POLL_TIMEOUT_SEC), "then the pass holds"


def test_support_is_learned_by_the_first_read_then_the_pass_takes_over(tmp_path, runtime):
    instance, step = runtime
    instance._compact_wait = False
    entry = started(tmp_path)
    Engine.details[entry.run_id] = {"summary": {"runId": entry.run_id, **RUNNING}, "lastSeq": 1,
                                    "pendingInteractions": []}
    step()
    assert Engine.detail_reads == [entry.run_id] and Engine.requests == []
    Engine.wakes.append(_wake("timeout", [_summary()]))
    step()
    assert Engine.detail_reads == [entry.run_id] and len(Engine.requests) == 1 and instance._compact_wait is True


def test_shutdown_during_a_hold_is_bounded_by_the_observers_tick_and_transport_bound(tmp_path, runtime):
    """Closing the client does not wake a receive blocked in the hold on every platform, so the
    pass itself must end within the tick plus the transport bound (about eight seconds), never
    the engine's window; the double honours the hold it was asked for and answers at once after it."""
    instance, step = runtime
    entry = started(tmp_path)
    Engine.hold = True
    Engine.wakes.append(_wake("timeout", [_summary()]))
    began = time.monotonic()
    pass_ = instance.observers.submit(instance._watch, [entry])
    time.sleep(0.2)  # the pass is inside its hold
    instance._drop_observer_gateway()
    pass_.result(timeout=_TICK_SEC + 2.0)
    assert time.monotonic() - began < _TICK_SEC + 1.0, "a hold that answers at its end: the tick, not the engine's window"


def test_a_catalog_hole_never_blocks_the_old_read(tmp_path, runtime):
    instance, step = runtime
    instance._compact_wait = False
    entry = started(tmp_path)
    Engine.details[entry.run_id] = {"summary": {"runId": entry.run_id, **RUNNING}, "lastSeq": 1,
                                    "pendingInteractions": []}
    Engine.catalog.append(ClaudexorUnavailable("daemon_unreachable", "read bound expired", observation_timeout=True,
                                               observation_reason="observation_read_timeout"))
    step()
    assert Engine.detail_reads == [entry.run_id], "the question could not be asked; the old read ran regardless"
    assert instance.observation(entry.run_id)["run_state"] == "running" and instance._compact_wait is False


def test_an_unread_catalog_in_the_pass_switches_nothing_off_and_is_asked_again(tmp_path, runtime, caplog):
    """The gateway raises ``malformed_response`` for a catalog that is not a list of operation objects (Astra r3):
    the compact pass reads it as "not supported this beat", never as the wait route's refusal."""
    instance, step = runtime
    entry = started(tmp_path)
    Engine.details[entry.run_id] = {"summary": {"runId": entry.run_id, **RUNNING}, "lastSeq": 1,
                                    "pendingInteractions": []}
    Engine.catalog.append(ClaudexorUnavailable("malformed_response", "operation catalog is not a list of objects",
                                               status_code=200))
    caplog.set_level(logging.WARNING, logger=body.__name__)
    step()
    assert obs._SUPPORT == {} and run_events._SUPPORT == {}, "nothing remembered of a catalog that was not read"
    assert instance._compact_wait is False and Engine.probes == [] and Engine.requests == []
    assert not any("compact wait unusable" in record.message for record in caplog.records)
    step()  # the old read runs and asks the question again: the readable catalog and the probe answer it
    assert Engine.detail_reads == [entry.run_id] and Engine.probes == [0]
    assert obs._SUPPORT.get(("4.8.1", "sha-attention")) is True
    Engine.wakes.append(_wake("timeout", [_summary()]))
    step()  # and the pass takes over
    assert Engine.detail_reads == [entry.run_id] and instance._compact_wait is True


@pytest.mark.parametrize("refusal", [_retryable("store_closed"),
                                     ClaudexorUnavailable("conflict", "another writer", status_code=409)],
                         ids=["503-retryable", "409"])
def test_a_persistently_refused_probe_never_blocks_the_old_read_and_is_asked_again(tmp_path, runtime, refusal):
    instance, step = runtime
    instance._compact_wait = False
    entry = started(tmp_path)
    Engine.details[entry.run_id] = terminal(entry.run_id)
    Engine.probe_answer = refusal
    step()
    fresh = current.run(tmp_path, entry.run_id)
    assert fresh.terminal_state == "succeeded" and fresh.terminal_source, "the old read reached the terminal"
    assert Engine.probes == [0] and instance._compact_wait is False
    assert obs._SUPPORT == {}, "nothing remembered of the refusal"
    other = started(tmp_path, rid="run-two", tid="task-two")
    Engine.details[other.run_id] = {"summary": {"runId": other.run_id, **RUNNING}, "lastSeq": 1,
                                    "pendingInteractions": []}
    step()
    assert len(Engine.probes) == 2 and other.run_id in Engine.detail_reads, "asked again next beat; read regardless"


def test_a_retryable_refusal_of_the_pass_is_a_hole_not_a_verdict(tmp_path, runtime, caplog):
    instance, step = runtime
    entry = started(tmp_path)
    Engine.wakes.append(_retryable("store_maintenance_failed"))
    caplog.set_level(logging.WARNING, logger=body.__name__)
    step()
    fact = instance.observation(entry.run_id)
    assert fact["answered"] is True and fact["error_code"] == "store_maintenance_failed"
    assert instance._compact_wait is True and obs._SUPPORT.get(("4.8.1", "sha-attention")) is True, "not switched off"
    assert not any("compact wait unusable" in record.message for record in caplog.records)
    Engine.wakes.append(_wake("timeout", [_summary()]))
    step()
    assert len(Engine.requests) == 2 and Engine.detail_reads == [], "the next pass holds again"


def test_a_plain_refusal_of_the_pass_forgets_once(tmp_path, runtime, caplog):
    instance, step = runtime
    entry = started(tmp_path)
    Engine.details[entry.run_id] = {"summary": {"runId": entry.run_id, **RUNNING}, "lastSeq": 1,
                                    "pendingInteractions": []}
    Engine.wakes.append(ClaudexorUnavailable("conflict", "another writer", status_code=409))
    caplog.set_level(logging.WARNING, logger=body.__name__)
    step()
    assert instance._compact_wait is False and obs._SUPPORT.get(("4.8.1", "sha-attention")) is False
    assert sum("compact wait unusable" in record.message for record in caplog.records) == 1
    step()
    assert Engine.detail_reads == [entry.run_id] and len(Engine.requests) == 1


def test_a_refused_or_malformed_pass_returns_the_observer_to_its_old_beat_once(tmp_path, runtime, caplog):
    instance, step = runtime
    entry = started(tmp_path)
    Engine.details[entry.run_id] = {"summary": {"runId": entry.run_id, **RUNNING}, "lastSeq": 1,
                                    "pendingInteractions": []}
    Engine.wakes.append({"wakeReason": "attention", "attention": [], "summaries": []})  # a batch of the wrong size
    caplog.set_level(logging.WARNING, logger=body.__name__)
    step()
    assert instance._compact_wait is False and Engine.detail_reads == []
    assert instance.observation(entry.run_id)["error_code"] == "malformed_response", "nothing swallowed silently"
    assert sum("compact wait unusable" in record.message for record in caplog.records) == 1
    step()
    step()
    assert Engine.detail_reads == [entry.run_id] * 2 and len(Engine.requests) == 1, "the old beat, not relearned from the cache"
    assert sum("compact wait unusable" in record.message for record in caplog.records) == 1, "logged once"


def test_an_answered_question_is_cleared_by_one_addressed_read_and_other_quiet_rows_stay_read_free(tmp_path, runtime):
    instance, step = runtime
    entry = started(tmp_path)
    Engine.details[entry.run_id] = {"summary": {"runId": entry.run_id, **RUNNING, "waitingOnUser": True},
                                    "lastSeq": 2, "pendingInteractions": [_question()]}
    Engine.wakes.append(_wake("attention", [_summary(pending=True, token=TOKEN_B)], attention=[0]))
    step()
    assert current.run(tmp_path, entry.run_id).pending_interaction_ids == ["int-1"]
    answered = "c" * 43
    Engine.details[entry.run_id] = {"summary": {"runId": entry.run_id, **RUNNING, "waitingOnUser": False},
                                    "lastSeq": 3, "pendingInteractions": []}
    Engine.wakes.append(_wake("timeout", [_summary(pending=False, token=answered)]))
    step()
    assert Engine.detail_reads == [entry.run_id] * 2, "the answered question earns one addressed read"
    assert current.run(tmp_path, entry.run_id).pending_interaction_ids == []
    Engine.wakes.append(_wake("timeout", [_summary(pending=False, token=answered)]))
    step()
    assert Engine.detail_reads == [entry.run_id] * 2, "every other quiet row stays read-free"


def test_an_engine_that_lost_the_route_returns_the_observer_to_its_old_beat(tmp_path, runtime):
    instance, step = runtime
    entry = started(tmp_path)
    Engine.details[entry.run_id] = {"summary": {"runId": entry.run_id, **RUNNING}, "lastSeq": 1,
                                    "pendingInteractions": []}
    Engine.wakes.append(ClaudexorUnavailable("not_found", "no such route", status_code=404))
    step()
    assert Engine.detail_reads == [entry.run_id], "the pass that met the 404 read the detail itself"
    assert instance._compact_wait is False
    step()
    assert Engine.detail_reads == [entry.run_id, entry.run_id] and len(Engine.requests) == 1


def test_a_quiet_async_question_keeps_the_run_working_as_its_detail_said(tmp_path, runtime):
    """claudexor #628: the compact row an opted-in engine marks ``blocking: false`` says what the
    full detail said (a working run with attention), so the quiet pass never rewrites it as paused."""
    from ouroboros.delegate_feed import run_activity

    instance, step = runtime
    entry = started(tmp_path)
    Engine.blocking_opt_in = True
    Engine.details[entry.run_id] = {
        "summary": {"runId": entry.run_id, "state": "running", "waitingOnUser": True, "asyncQuestionsOnly": True},
        "lastSeq": 2, "pendingInteractions": [{**_question(), "delivery": "async"}]}
    marked = {**_summary(pending=True, token=TOKEN_B), "blocking": False}
    Engine.wakes += [_wake("attention", [marked], [0]), _wake("timeout", [marked])]
    step()
    assert Engine.detail_reads == [entry.run_id] and Engine.requests[0]["include_blocking"] is True
    fetched = instance.observation(entry.run_id)
    assert fetched["waiting_on_user"] is True and fetched["async_questions_only"] is True
    assert run_activity(fetched) is True, "a question that holds nothing leaves the run working"
    step()
    assert Engine.detail_reads == [entry.run_id], "the quiet pass reads no detail"
    quiet = instance.observation(entry.run_id)
    assert (quiet["waiting_on_user"], quiet["async_questions_only"], run_activity(quiet)) == (True, True, True)


def test_an_unknown_blocking_fact_keeps_the_paused_meaning(tmp_path, runtime):
    from ouroboros.delegate_feed import run_activity

    instance, step = runtime
    entry = started(tmp_path)
    Engine.wakes.append(_wake("timeout", [_summary(pending=True, token=TOKEN_B)]))
    instance.seen[entry.run_id] = TOKEN_B
    step()
    fact = instance.observation(entry.run_id)
    assert fact["waiting_on_user"] is True and fact["async_questions_only"] is False
    assert run_activity(fact) is False, "an engine that does not say keeps the old meaning"
