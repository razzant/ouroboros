"""A new message whose execution provably has not started waits through storage contention and runs once
(owner 2026-10-21, A); its controls still end that wait, and nothing past it is replayed or held falsely.

Every test drives the real conversation lane — the admission writes the RUNNING row and hands the turn
to the ready lane spare (``conversation_lane.admit_turn`` / ``handle_chat_direct``), and the body runs
here through the real worker body (``worker_process.run_worker_task``, as a carrier runs it) — or the
real agent ``handle_task`` against a real SQLite lock on temporary stores (``exclusive_hold``). A fake
clock stands in for long waits; no provider, server, port or live data is reached.

Under the carrier law a turn's body never reports to the chat from the server: a body that raises
before its start leaves the exception terminal the carrier records (``_record_task_exception``), an
immediate Stop before the body leaves no worker-authored terminal (custody settles it), and a pause
takes the pooled path (the ``budget_pause`` frame parks the RUNNING row). The ``lane`` fixture's
``consume`` is the supervisor's consumer for those frames.

Each attempt on a held store still spends its whole busy wait before it reports contention: 10 s on the
current store (``store.STORE_WAIT_SEC``), 45 s on the money store (``USAGE_LOCK_TIMEOUT_SEC``: its reads and the
one question's deciding read). What the lane does next does not depend on that length, so ``short_waits`` cuts both
to ``SHORT_WAIT_SEC`` through their call-time seams (``store.acquisition_budget``, the money store's read bound and
the deciding read's deadline); production keeps its own.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ouroboros import store, usage_store
from ouroboros.settings_integrity import task_settings_snapshot
from tests._budget_pause_exact_helpers import _install_queue
from tests._store_journal_shared import exclusive_hold

BINDING = {"billing_group_id": "S", "billing_group_limit_usd": 20.0,
           "billing_group_limit_source": "initial_task_admission", "billing_group_limit_revision": "cap-1"}
SHORT_WAIT_SEC = 0.05


@pytest.fixture(autouse=True)
def short_waits(monkeypatch):
    from ouroboros import usage_admission

    monkeypatch.setattr(usage_store, "USAGE_LOCK_TIMEOUT_SEC", SHORT_WAIT_SEC)
    monkeypatch.setattr(usage_admission, "USAGE_LOCK_TIMEOUT_SEC", SHORT_WAIT_SEC)  # ``_deciding_read``'s own deadline
    with store.acquisition_budget(SHORT_WAIT_SEC):
        yield


@pytest.fixture
def lane(tmp_path, monkeypatch):
    """A direct turn of task ``S``: admitted to the conversation lane as the server admits it, its body run
    here by the real worker body as the carrier runs it, with the body observed and the clock faked."""
    import os

    from ouroboros import _usage_wait, queue_observation, utils
    from ouroboros.utils import append_jsonl
    from supervisor import conversation_lane, events_budget, message_bus, worker_chat_lane
    from supervisor.worker_process import run_worker_task
    from tests.conversation_carrier_support import dispatched_tasks, install_lane_spare

    root = tmp_path / "data"
    (root / "state").mkdir(parents=True)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(root / "settings.json"))
    _q, _state, workers = _install_queue(root, monkeypatch)
    spare = install_lane_spare(workers, 90)  # the ready idle carrier the admission hands the turn to
    # The carrier is this thread: a Stop's custody that captures the busy slot mid-wait cannot kill it
    # (its kill escalation is refused and the sweep retries, the 202 the doors answer); the carrier's
    # own wait then observes the Stop and custody settles the row afterwards.
    spare.proc.join, spare.proc.terminate, spare.proc.exitcode = (lambda timeout=None: None), (lambda: None), None
    world = SimpleNamespace(root=root, workers=workers, spare=spare, body=[], sleeps=[], errors=[], released=[],
                            events=[], clock=[0.0], on_sleep=lambda _n: None, blockers=[], body_error=None, replies=[])
    task = {"id": "S", "type": "task", "_is_direct_chat": True, "chat_id": 7, "_attempt": 1, "text": "keep this input"}
    world.task = task

    def scoped(received):
        world.body.append(received)
        assert not world.blockers or all(getattr(b, "closed", False) for b in world.blockers)
        if world.body_error is not None:
            raise world.body_error
        return []

    def sleep(_seconds):
        world.sleeps.append(world.clock[0])
        world.on_sleep(len(world.sleeps))

    class Bus:
        """The supervisor's event bus: every frame the carrier puts, in order."""

        def put(self, event, *_a, **_k):
            world.events.append(event)

        put_nowait = put

    bus = Bus()
    monkeypatch.setattr(queue_observation, "_sleep", sleep)
    monkeypatch.setattr(_usage_wait, "time", SimpleNamespace(monotonic=lambda: world.clock[0]))
    monkeypatch.setattr("ouroboros.config.get_task_idle_timeout_sec", lambda: 900.0)
    monkeypatch.setattr("ouroboros.subagent_runtime.apply_task_start_settings_or_disclose",
                        lambda *_a, **_k: task_settings_snapshot({}, os.environ))
    monkeypatch.setattr("ouroboros.project_naming.spawn_turn_namer", lambda *_a, **_k: None)
    monkeypatch.setattr(workers, "get_event_q", lambda **_k: bus)
    monkeypatch.setattr(message_bus, "get_bridge", lambda: SimpleNamespace(push_log=lambda _e: None,
                                                                            send_chat_action=lambda *_a, **_k: None))
    report_error = worker_chat_lane._report_direct_chat_error

    def observed_report(admitted, error):  # the admission's own refusals (a lane turn's body reports none)
        world.errors.append(error)
        report_error(admitted, error)

    monkeypatch.setattr(worker_chat_lane, "_report_direct_chat_error", observed_report)
    monkeypatch.setattr(workers, "send_with_budget", lambda *args, **kwargs: world.replies.append((args, kwargs)))
    monkeypatch.setattr(workers, "_get_chat_agent", lambda: pytest.fail("the server constructed an agent"))
    host = _host(root, scoped)
    world.host = host
    supervisor = SimpleNamespace(RUNNING=workers.RUNNING, PENDING=workers.PENDING, WORKERS=workers.WORKERS,
                                 DRIVE_ROOT=root, sort_pending=_q.sort_pending,
                                 persist_queue_snapshot=_q.persist_queue_snapshot, bridge=message_bus.get_bridge(),
                                 append_jsonl=append_jsonl)

    def consume(frames):
        """The supervisor's consumers for the carrier's frames: a pause parks the RUNNING row on the
        ordinary pooled path (``events_budget``), a terminal releases it."""
        for event in frames:
            kind = str(event.get("type") or "") if isinstance(event, dict) else ""
            if kind == "budget_pause":
                events_budget._handle_budget_pause(event, supervisor)
            elif kind == "task_done" and str(event.get("task_id") or "") in workers.RUNNING:
                with _q._queue_lock:
                    workers.RUNNING.pop(str(event["task_id"]), None)

    def carry(actor=None, body_task=None):
        """Run the turn the admission dispatched to the spare through the real worker body, here, as a
        worker process would (the carrier is one); the supervisor then consumes its frames. True when
        the body and its hand-off completed, or when the carrier returned the turn's own end (the spent budget's
        refusal before the body: its ``task_done`` releases the row); False when the body raised (the exception is
        the task's own terminal, recorded by the carrier; the row is left to the supervisor's dead-carrier recovery)."""
        dispatched = dispatched_tasks(spare)
        assert len(dispatched) == 1, dispatched
        body_task = dispatched[0] if body_task is None else body_task
        start = len(world.events)
        ok = True
        try:
            with monkeypatch.context() as carrier:
                carrier.setenv(utils.WORKER_PROCESS_ENV, "1")
                run_worker_task(actor or host, body_task, wid=spare.wid, out_q=bus, repo_dir=str(workers.REPO_DIR),
                                drive_root=str(root))
        except Exception as error:
            world.errors.append(error)
            ok = False
        finally:
            if spare.busy_task_id == body_task.get("id"):
                spare.busy_task_id = None
            world.released.append(str(body_task.get("id") or ""))
        consume(world.events[start:])
        return ok

    def admit():
        """As ``handle_chat_direct`` admits: the RUNNING row under Q and the gate lock, then, outside Q, its
        barrier and the ready spare's queue (``dispatch_admitted_turn``)."""
        with _q._queue_lock, workers._repo_writer_gate_lock:
            meta = conversation_lane.admit_turn(task, chat_id=7, client_message_id="m-1", reply_expected=True)
        conversation_lane.dispatch_admitted_turn(meta)
        assert meta["worker_id"] == spare.wid and spare.busy_task_id == "S"
        return meta

    def run(agent=None):
        """Admit the seed the test holds and carry it: the body runs on that same dict."""
        admit()
        return carry(agent, body_task=task)

    def carrier_died(exitcode=1):
        """The supervisor's recovery of the dead carrier's row, the pooled path every lane row takes: a
        terminal the carrier recorded wins; evidence it cannot read keeps the job for a later pass
        (``TerminalFileRecoveryPending``, returned as its reason), never a terminal of its own."""
        from supervisor.task_reaper import TerminalFileRecoveryPending
        from supervisor.worker_health import recover_confirmed_dead_worker

        meta = workers.RUNNING["S"]
        job = {"worker": spare, "worker_id": spare.wid, "task_id": "S", "task": meta["task"], "attempt": 1,
               "meta": meta, "exitcode": exitcode, "drive_root": str(root), "skip_respawn": True}
        alive, spare.busy_task_id = spare.proc.is_alive, "S"  # the dead carrier's slot still names its task
        spare.proc.is_alive, spare.proc.exitcode = (lambda: False), exitcode
        start = len(world.events)
        try:
            recover_confirmed_dead_worker(job)
        except TerminalFileRecoveryPending as pending:
            return str(pending)
        finally:
            spare.proc.is_alive = alive
            if spare.busy_task_id == "S":
                spare.busy_task_id = None
        consume(world.events[start:])
        return ""

    world.run, world.admit, world.carry, world.consume, world.carrier_died = run, admit, carry, consume, carrier_died
    yield world
    for blocker in world.blockers:
        blocker.close()
    store.close_connections_under(root)


def _host(root, body):
    """The chat agent's surface the carrier, the census and the owner controls read, with BODY as its body."""
    import queue as queue_mod
    import threading

    from ouroboros.agent import OuroborosAgent

    host = SimpleNamespace(env=SimpleNamespace(drive_root=root, drive_path=lambda rel: root / rel),
                           _emit_live_log=lambda *_a, **_k: None,
                           _event_queue=None, _handle_task_scoped=body, _owner_message_admission_lock=threading.Lock(),
                           _busy=False, _accepting_owner_messages=False, _current_task_id=None, _current_chat_id=None,
                           _current_task_text="", _current_task_metadata={}, _last_activity_ts=None,
                           _incoming_messages=queue_mod.Queue())
    for name in ("handle_task", "_prepare_task_start", "_bind_turn", "_release_turn"):
        if hasattr(OuroborosAgent, name):
            setattr(host, name, getattr(OuroborosAgent, name).__get__(host))
    return host


def _carrier_agent(lane, repo=None):
    """The carrier's own actor, built as ``worker_main`` builds it: a fresh native agent whose continuation
    owner is the pooled owner wait over the carrier's queues (never the server's chat-agent factory)."""
    import queue as stdqueue
    from functools import partial

    from ouroboros.agent import make_agent
    from ouroboros.owner_wait import worker_owner_wait

    bus = lane.workers.get_event_q()
    agent = make_agent(repo_dir=str(repo or lane.workers.REPO_DIR), drive_root=str(lane.root), event_queue=bus)
    agent.owner_wait_callback = partial(worker_owner_wait, lane.spare.wid, stdqueue.Queue(), bus)
    return agent


def _dispatched(sent):
    """The task rows the assigner put on a worker's queue. The pool's quiescence probe of an idle project
    worker is no dispatch: with the lane spare present, that worker is the project pool's surplus (the one
    kept spare is the conversation lane's, owner decision 4A)."""
    return [row for row in sent if row.get("type") != "worker_quiescence"]


def _hold(world, path):
    world.blockers.append(exclusive_hold(path))


def _release(world):
    for blocker in world.blockers:
        blocker.close()
        blocker.closed = True


def _accept_stop(world):
    """The owner's Stop as its door records it. Its acceptance reads the task's lineage, so while the
    store is held it is refused, honestly and with nothing recorded; it lands in a moment the store is
    free, and the turn's wait, which meets the held store again, still has to observe it."""
    from ouroboros.cancel_intents import CancelIntentLineageIndeterminate, active_intent, request_cancel

    with pytest.raises(CancelIntentLineageIndeterminate):
        request_cancel(world.root, "S", reason="owner stop", source="http_single")
    assert active_intent(world.root, "S") is None
    _release(world)
    request_cancel(world.root, "S", reason="owner stop", source="http_single")
    _hold(world, store.store_path(world.root))


@pytest.mark.parametrize("phase", ["room", "billing"])
def test_an_unstarted_message_waits_past_the_turn_window_and_then_runs_once(lane, monkeypatch, phase):
    """Contention met at the room read, or only at the billing read after it (the store goes busy once the
    room was read), outlasts the running turn's 900 s accounting window on the fake clock: the unstarted
    input keeps waiting at THAT read (no ``accounting_wait_expired``), visibly, and runs exactly once when
    the store is free; a read that already succeeded is not repeated, and nothing is held or reported."""
    from ouroboros import settings_integrity, usage_admission
    from ouroboros.task_results import write_task_result

    write_task_result(lane.root, "S", "requested", billing_group=BINDING)
    store.close_connections_under(lane.root)
    reads = {"room": 0, "billing": 0}

    def counted(stage, read):
        def call(*args, **kwargs):
            reads[stage] += 1
            result = read(*args, **kwargs)
            if stage == "room" and phase == "billing" and not lane.blockers:
                _hold(lane, store.store_path(lane.root))  # busy from the billing read on
            return result
        return call

    monkeypatch.setattr(settings_integrity, "actor_settings_snapshot",
                        counted("room", settings_integrity.actor_settings_snapshot))
    monkeypatch.setattr(usage_admission, "task_billing_fields", counted("billing", usage_admission.task_billing_fields))
    if phase == "room":
        _hold(lane, store.store_path(lane.root))

    def on_sleep(count):
        lane.clock[0] += 1001.0 if count == 1 else 1.0
        if count == 2:
            _release(lane)

    lane.on_sleep = on_sleep
    assert lane.run() is True, lane.errors
    assert lane.body == [lane.task] and lane.released == ["S"] and lane.errors == []
    assert len(lane.sleeps) == 2 and lane.clock[0] > 900.0
    assert reads == ({"room": 2, "billing": 1} if phase == "room" else {"room": 1, "billing": 2})
    assert not lane.workers.PENDING, "storage contention is never a saved-work hold"
    rows = [json.loads(line) for line in (lane.root / "logs" / "events.jsonl").read_text().splitlines()]
    waits = [row for row in rows if row.get("checkpoint_kind") == "usage_lock_wait"]
    assert [row["phase"] for row in waits] == ["entered", "ended"] and all(row["owner_visible"] for row in waits)


@pytest.mark.parametrize(("cached_metadata", "mode"), [(False, "WAL"), (True, "PERSIST")])
def test_money_store_contention_in_the_billing_read_waits_instead_of_starting_unbound(
        lane, monkeypatch, mode, cached_metadata):
    """No pinned binding: the billing read reaches the money store. Its positive contention is typed
    (``BillingAuthorityBusy``) and waited out as a lock, sliced, instead of a 45 s blocking read that
    then let the turn start unbound; once free, the initial binding is pinned and the body runs once."""
    from ouroboros import usage_ledger
    from ouroboros.task_results import load_task_result

    monkeypatch.setenv("TOTAL_BUDGET", "0")  # isolate billing, after the outer money gate
    monkeypatch.setattr(store, "_journal_mode", lambda *_args: mode)
    usage_store.migrate_from_journal(lane.root)
    if cached_metadata:
        # Boot/revival can drop readiness while its metadata connection stays pooled.
        usage_store.migrate_from_journal(lane.root)
        assert str(lane.root / usage_store.STORE_REL) not in usage_store._READY
    else:
        store.close_connections_under(lane.root)
    _hold(lane, lane.root / usage_store.STORE_REL)
    lane.on_sleep = lambda count: count == 3 and _release(lane)
    assert lane.run() is True, lane.errors
    assert lane.body == [lane.task] and len(lane.sleeps) == 3
    assert load_task_result(lane.root, "S")["billing_group"]["billing_group_id"] == "S"
    busy = usage_ledger.BillingAuthorityBusy("S", rollback_confirmed=True)
    assert isinstance(busy, usage_ledger.BillingAuthorityUnavailable) and busy.kind == "unreadable"


@pytest.mark.parametrize("transaction_active", [False, True])
def test_metadata_contention_does_not_claim_an_active_transaction_was_rolled_back(
        tmp_path, monkeypatch, transaction_active):
    """The metadata read proves safe retry only when no transaction remains on its connection."""
    import contextlib
    import sqlite3

    from ouroboros.usage_ledger import UsageLockUnavailable

    def busy(_sql):
        raise sqlite3.OperationalError("database is locked")

    conn = SimpleNamespace(execute=busy, in_transaction=transaction_active)
    monkeypatch.setattr(store, "connection", lambda *_a, **_k: contextlib.nullcontext(conn))
    with pytest.raises(UsageLockUnavailable) as caught:
        usage_store._stored_meta(tmp_path / usage_store.STORE_REL, store.TIER_ENFORCED, 0.0)
    assert caught.value.reason == "contention"
    assert caught.value.rollback_confirmed is (not transaction_active)


@pytest.mark.parametrize("budget", [0.0, 20.0], ids=["uncapped", "configured"])
def test_first_money_read_waits_for_initialization_lock_before_body(lane, monkeypatch, budget):
    """A competing initializer owns the process lock; this caller has no transaction."""
    import threading

    from ouroboros.task_results import load_task_result

    monkeypatch.setenv("TOTAL_BUDGET", str(budget))  # 0.0: no global limit
    usage_store.migrate_from_journal(lane.root)
    usage_store.forget(lane.root)
    lock = usage_store._process_lock(lane.root / usage_store.STORE_REL)
    held, release, released = threading.Event(), threading.Event(), threading.Event()

    def initializer():
        with lock:
            held.set()
            release.wait(60)  # longer than the existing 45-second initialization acquisition
        released.set()

    thread = threading.Thread(target=initializer)
    thread.start()
    assert held.wait(5)

    def unblock(count):
        assert count == 1 and not lane.body
        release.set()
        assert released.wait(5)

    lane.on_sleep = unblock
    try:
        assert lane.run() is True, lane.errors
        assert len(lane.sleeps) == 1 and lane.body == [lane.task] and not lane.errors
        assert load_task_result(lane.root, "S")["billing_group"]["billing_group_id"] == "S"
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()


@pytest.mark.parametrize("control", ["stop", "deadline", "absolute_ceiling"])
def test_a_control_ends_the_wait_and_the_unstarted_turn_concludes_without_a_hold(lane, control):
    """Stop, a reached deadline or the execution ceiling still end the wait. Nothing of the body ran, so
    no saved-work hold is invented and no pause is read as authority: an immediate Stop before the body
    leaves no worker-authored terminal (the pooled custody settles it ``cancelled``), and a bound is the
    typed before-start exception the carrier raises — over a store it cannot read it records no terminal
    and leaves the row to the supervisor's recovery (the 2026-10-20 held messages)."""
    from ouroboros.cancel_intents import active_intent
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor.task_lifecycle import drive_cancel_intent_scope

    write_task_result(lane.root, "S", "requested", billing_group=BINDING)
    store.close_connections_under(lane.root)
    _hold(lane, store.store_path(lane.root))

    def on_sleep(count):
        if count == 1:
            if control == "stop":
                _accept_stop(lane)
            elif control == "deadline":
                lane.task["deadline_at"] = "2000-01-01T00:00:00Z"
            else:
                lane.task["execution_timeout_sec"] = 0.000000001

    lane.on_sleep = on_sleep
    result = lane.run()
    assert lane.body == [] and lane.released == ["S"] and not lane.workers.PENDING
    assert len(lane.sleeps) == 1 and lane.replies == []
    _release(lane)
    stored = load_task_result(lane.root, "S")
    assert stored["status"] == "requested" and not stored.get("budget_pause"), "no terminal, no pause invented"
    if control == "stop":
        assert result is True and lane.errors == [], "an immediate Stop before the body is custody's to settle"
        assert drive_cancel_intent_scope("S") == "cancelled"
        assert load_task_result(lane.root, "S")["status"] == "cancelled" and active_intent(lane.root, "S") is None
        return
    assert result is False and len(lane.errors) == 1 and isinstance(lane.errors[0], PhysicalDispatchInterrupted)
    assert lane.errors[0].before_task_start is True
    assert lane.errors[0].control_reason == {"deadline": "deadline", "absolute_ceiling": "absolute_ceiling"}[control]
    assert "S" in lane.workers.RUNNING, "the row is the supervisor's to recover, not concluded over unread evidence"


@pytest.mark.parametrize("control", ["absolute_ceiling", "deadline", "wrap_up", "teardown"])
def test_a_finalization_selected_before_the_body_keeps_its_typed_cause(lane, control):
    """Fourth panel (F2): while the unstarted turn waits on the held store, the host's grace control for its
    ceiling or deadline (``queue_timeouts``) or my human's Wrap up (the door's intent and its control) is published.
    Both end the wait as the same ``finalize_requested`` control with the same lifecycle; the host's bound keeps
    its own typed cause in the execution axis (``model_wait.control_cause``), so it is no owner's end, the wake
    names that cause and its final says which bound stopped it (``task_reaper._stop_detail``). My human's Wrap up
    stays their decision, worded as before. A teardown's quiet stop control (``inline_carrier.arm_inline_stop``, C14
    F2) names the host in its own frame: the probe that selects it keeps that origin (``model_wait.control_origin``),
    so the terminal says a restart or shutdown stopped the turn and no decided end reads it as my human's."""
    from ouroboros.consciousness_observation_views import _technical_cause
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
    from ouroboros.task_finalization import ended_by, owner_ended
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor.owner_stop import (HOST_STOP_PREFIX, REASON_OWNER_STOPPED_DIRECT_TURN as STOPPED,
                                       owner_stop_control_id)
    from supervisor.task_reaper import request_finalization_grace
    from tests.test_owner_stop_terminal_command import _press as _press_button

    write_task_result(lane.root, "S", "requested", billing_group=BINDING, chat_id=7)
    store.close_connections_under(lane.root)
    _hold(lane, store.store_path(lane.root))

    def on_sleep(count):
        if count == 1:
            _release(lane)
            if control == "wrap_up":
                intent = _press_button(lane.root, "S", "wrap_up")
                assert request_finalization_grace(lane.root, "S", REASON_OWNER_REQUESTED_FINALIZATION, chat_id=7,
                                                  stamp=1, control_msg_id=owner_stop_control_id(intent), quiet=True)
            elif control == "teardown":
                assert request_finalization_grace(lane.root, "S", STOPPED, chat_id=7, stamp=1, quiet=True,
                                                  control_text=f"{STOPPED}\n{HOST_STOP_PREFIX}server_shutdown")
            else:
                assert request_finalization_grace(lane.root, "S", control, chat_id=7, stamp=1)

    lane.on_sleep = on_sleep
    assert lane.run() is False and lane.body == [] and len(lane.errors) == 1
    error, = lane.errors
    assert isinstance(error, PhysicalDispatchInterrupted) and error.before_task_start is True
    assert error.control_reason == "finalize_requested"
    assert error.control_cause == {"wrap_up": REASON_OWNER_REQUESTED_FINALIZATION, "teardown": STOPPED}.get(control,
                                                                                                         control)
    stored = load_task_result(lane.root, "S")
    assert (stored["status"], stored["reason_code"]) == ("cancelled", "finalize_requested")
    assert stored["outcome_axes"]["execution"]["reason_code"] == (
        "finalize_requested" if control in ("wrap_up", "teardown") else control)
    final = [event["text"] for event in lane.events if event.get("type") == "send_message"][-1]  # past its toast
    if control == "teardown":
        assert error.control_origin == stored["cancel_origin"] == {"source": "server_shutdown",
                                                                   "control_reason": STOPPED}
        assert ended_by(stored) == "" and not owner_ended(stored) and _technical_cause(stored) == "server_shutdown"
        assert final == "⏹ A restart or shutdown stopped this chat turn before it started; no work was done."
    elif control == "wrap_up":
        assert ended_by(stored) == "finalize_requested" and owner_ended(stored) and _technical_cause(stored) == ""
        assert final == "⏹ The owner stopped this chat turn before it started; no work was done."
    else:
        assert ended_by(stored) == "" and not owner_ended(stored) and _technical_cause(stored) == control
        assert final == {"absolute_ceiling": "Absolute ceiling reached; task stopped.",
                         "deadline": "Absolute deadline reached; task stopped."}[control]


@pytest.mark.parametrize("evidence", ["unreadable", "readable"])
def test_after_the_body_an_unreadable_pause_record_holds_as_unknown_never_as_saved_on_stop(lane, evidence):
    """The body ran, possibly with effects, then raised. A readable record without a pause of this attempt
    is the failure's terminal; an unreadable one is never concluded over: the carrier records no terminal
    (its pause evidence decides, and it cannot be read), the row stays the supervisor's to recover, and
    that recovery keeps the job while the evidence is unreadable, with no replay grant and no new wait."""
    from ouroboros.task_results import load_task_result, write_task_result

    write_task_result(lane.root, "S", "requested", billing_group=BINDING)
    store.close_connections_under(lane.root)
    error = OSError("after the body, possibly after effects")

    def body(received):
        lane.body.append(received)
        if evidence == "unreadable":  # the store goes busy before the carrier reads the pause record
            store.close_connections_under(lane.root)
            _hold(lane, store.store_path(lane.root))
        raise error

    result = _run_with_body(lane, body)
    assert lane.body == [lane.task] and lane.released == ["S"] and lane.sleeps == []
    assert result is False and lane.errors == [error] and not lane.workers.PENDING
    if evidence == "readable":
        stored = load_task_result(lane.root, "S")
        assert stored["status"] == "failed" and stored["reason_code"] == "task_exception"
        return
    assert "S" in lane.workers.RUNNING, "held for the supervisor's recovery, never concluded over unread evidence"
    assert "unreadable" in lane.carrier_died(), "the recovery keeps the job while the evidence is unreadable"
    assert "S" in lane.workers.RUNNING and not lane.workers.PENDING
    _release(lane)
    stored = load_task_result(lane.root, "S")
    assert stored["status"] == "requested" and not stored.get("budget_pause") and not stored.get("_resume_selection")


def _run_with_body(lane, body):
    """The lane with BODY in place of the task body."""
    return lane.run(_host(lane.root, body))


def test_a_worker_s_immediate_stop_during_the_wait_leaves_the_terminal_to_the_supervisor(lane, monkeypatch):
    """A pooled task's preparation wait ended by the owner's immediate Stop returns no events, exactly as
    the body does: no worker-authored terminal before the supervisor's cancellation settles the task."""
    from ouroboros.agent import OuroborosAgent
    from ouroboros.task_results import load_task_result, write_task_result

    write_task_result(lane.root, "S", "running", billing_group=BINDING)
    store.close_connections_under(lane.root)
    _hold(lane, store.store_path(lane.root))
    monkeypatch.setattr("ouroboros.utils.in_worker_process", lambda: True)
    lane.on_sleep = lambda count: count == 1 and _accept_stop(lane)
    host = _host(lane.root, lambda _t: pytest.fail("the body never starts"))
    task = {**lane.task, "_is_direct_chat": False}
    assert OuroborosAgent.handle_task(host, task) == []
    _release(lane)
    assert load_task_result(lane.root, "S")["status"] == "running"


def test_a_busy_control_read_never_hides_a_local_stop_or_a_readable_pause(tmp_path, monkeypatch):
    """The strict probe at a send's dispatch window: a control store it cannot read is a gap only after
    every control it CAN read was checked: the local finalize control first, then the owner's Pause."""
    from ouroboros import llm_attempt, owner_pause
    from ouroboros.model_wait import task_model_wait_scope
    from ouroboros.owner_mailbox import KIND_FINALIZE_NOW, write_owner_message
    from ouroboros.task_results import write_task_result

    write_task_result(tmp_path, "S", "running")
    task = {"id": "S", "type": "task", "_attempt": 1}
    store.close_connections_under(tmp_path)
    blocker = exclusive_hold(store.store_path(tmp_path))
    try:
        with task_model_wait_scope(task=task, drive_root=tmp_path, event_queue=None, worker_slot_held=False) as owner:
            with pytest.raises(store.StoreBusy):
                owner.control_reason(strict_current=True)  # the legacy cancel latch is unreadable now
            monkeypatch.setattr(owner_pause, "scope_fence", lambda: {"state": "paused", "reason": "owner_pause"})
            with pytest.raises(llm_attempt.PhysicalDispatchInterrupted) as paused:
                llm_attempt.require_physical_dispatch_window()
            assert paused.value.control_reason == "owner_pause"
            monkeypatch.setattr(owner_pause, "scope_fence", lambda: {})
            assert write_owner_message(tmp_path, "deadline", "S", msg_id="grace-1", kind=KIND_FINALIZE_NOW)
            assert owner.control_reason(strict_current=True) == "finalize_requested"
    finally:
        blocker.close()
        store.close_connections_under(tmp_path)


def test_a_pause_pressed_during_the_wait_is_refused_honestly_and_writes_nothing(lane):
    """Pause acceptance itself needs the store. Pressed through the real door while the unstarted turn
    waits on the held store, it is answered with a retryable refusal (503) and no fence is recorded: no
    durable Pause is claimed that was never written. The turn keeps its own wait and runs once."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway.task_pause import api_task_pause
    from ouroboros.owner_pause import read_fence
    from ouroboros.task_results import write_task_result

    write_task_result(lane.root, "S", "requested", billing_group=BINDING)
    store.close_connections_under(lane.root)
    app = Starlette(routes=[Route("/api/tasks/{task_id}/pause", api_task_pause, methods=["POST"])])
    app.state.drive_root = lane.root
    answers = []
    _hold(lane, store.store_path(lane.root))

    def on_sleep(count):
        if count == 1:
            with TestClient(app) as client:
                answers.append(client.post("/api/tasks/S/pause", json={"request_id": "pause-1", "actor": "owner"}))
            _release(lane)

    lane.on_sleep = on_sleep
    assert lane.run() is True
    assert answers[0].status_code == 503, answers[0].text
    assert read_fence(lane.root, "S") == {}
    assert lane.body == [lane.task] and not lane.workers.PENDING


def _press(lane, route, endpoint, path, body=None):
    """One press of a real owner-control door (Starlette, in process; no port, no live data)."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    app = Starlette(routes=[Route(route, endpoint, methods=["POST"])])
    app.state.drive_root = lane.root
    with TestClient(app) as client:
        return client.post(path, **({"json": body} if body is not None else {}))


def test_an_ordinary_stop_accepted_during_the_wait_ends_the_turn_before_its_body(lane, monkeypatch):
    """The real Stop door, pressed while the unstarted turn waits on the held store. Refused while the store
    is held (its acceptance reads the store), with nothing recorded. Pressed in a moment the store is free,
    it is accepted against the LIVE waiting turn: the intent is durable before the answer and stays open
    (202, the cooperative stop armed), never a ``cancelled`` row over a turn nobody seemed to own. The
    turn's wait, meeting the held store again, observes it and ends with no body run; once the turn is
    gone the intent's own owner settles the row ``cancelled``."""
    from ouroboros.cancel_intents import active_intent
    from ouroboros.gateway.tasks import api_task_cancel
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor.task_lifecycle import drive_cancel_intent_scope

    monkeypatch.setenv("OUROBOROS_DIRECT_TURN_STOP_WAIT_SEC", "0.2")
    write_task_result(lane.root, "S", "requested", billing_group=BINDING, chat_id=7)
    store.close_connections_under(lane.root)
    _hold(lane, store.store_path(lane.root))
    answers, recorded = [], []

    def on_sleep(count):
        if count == 1:
            answers.append(_press(lane, "/api/tasks/{task_id}/cancel", api_task_cancel, "/api/tasks/S/cancel"))
            recorded.append(active_intent(lane.root, "S"))
            _release(lane)
            answers.append(_press(lane, "/api/tasks/{task_id}/cancel", api_task_cancel, "/api/tasks/S/cancel"))
            recorded.append(active_intent(lane.root, "S"))
            assert load_task_result(lane.root, "S")["status"] == "requested", "no cancelled row over a live turn"
            _hold(lane, store.store_path(lane.root))
        else:
            _release(lane)  # a turn that did not see the Stop would run its body now

    lane.on_sleep = on_sleep
    assert lane.run() is True and lane.errors == [], "no worker-authored terminal before custody settles the Stop"
    assert answers[0].status_code == 503 and recorded[0] is None, answers[0].text
    assert answers[1].status_code == 202 and answers[1].json()["cancel_state"] == "pending", answers[1].text
    assert recorded[1] and recorded[1]["request_id"]
    assert lane.body == [] and len(lane.sleeps) == 1 and lane.released == ["S"]
    assert not lane.workers.PENDING, "a Stop is never a paused or saved-on-stop hold"
    _release(lane)
    assert load_task_result(lane.root, "S")["status"] == "requested", "the carrier left the row to custody"
    assert drive_cancel_intent_scope("S") == "cancelled"
    assert load_task_result(lane.root, "S")["status"] == "cancelled" and active_intent(lane.root, "S") is None


def test_a_pause_accepted_during_the_wait_parks_the_input_before_its_body(lane, monkeypatch):
    """A refused press writes nothing. An accepted Pause survives a later blocked read, parks the
    original input without starting its body, and ordinary Resume selects that same input once."""
    from ouroboros.gateway.task_pause import api_task_pause
    from ouroboros.owner_pause import fence_closed, read_fence
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor import queue
    from ouroboros import model_wait
    clock = model_wait.time
    monkeypatch.setattr(model_wait, "time", SimpleNamespace(monotonic=lambda: lane.clock[0], time=clock.time))
    lane.task["execution_timeout_sec"] = 2000.0
    from tests.test_budget_pause_holds import _idle_worker

    write_task_result(lane.root, "S", "requested", billing_group=BINDING, chat_id=7)
    usage_store.migrate_from_journal(lane.root)
    _hold(lane, store.store_path(lane.root))
    answers = []
    def on_sleep(count):
        lane.clock[0] += 7.0
        if count == 1:
            press = ("/api/tasks/{task_id}/pause", api_task_pause, "/api/tasks/S/pause")
            answers.append(_press(lane, *press, {"request_id": "held", "actor": "owner"}))
            _release(lane)
            answers.append(_press(lane, *press, {"request_id": "free", "actor": "owner"}))
            _hold(lane, store.store_path(lane.root))
        elif count == 2:
            assert lane.body == [] and not lane.workers.PENDING
            _release(lane)
        else:
            pytest.fail("accepted Pause must park once its authority is readable")

    lane.on_sleep = on_sleep
    assert lane.run() is True, lane.errors
    assert answers[0].status_code == 503 and answers[1].status_code in (200, 202)
    assert lane.body == [] and lane.errors == [] and len(lane.sleeps) == 2
    [parked] = lane.workers.PENDING
    assert parked["text"] == lane.task["text"] and parked["id"] == "S"
    assert parked["_budget_pause"]["before_task_start"] is True
    assert parked["_execution_handoff_sec"] == 14.0
    from supervisor.restart_retention import retained_pending
    assert retained_pending(parked), "Restart preserves the closed Pause; it grants no execution"
    assert "checkpoint" not in parked["_budget_pause"]
    assert not load_task_result(lane.root, "S").get("budget_pause")
    assert fence_closed(read_fence(lane.root, "S"))
    sent = []
    _idle_worker(lane.workers, sent)
    lane.workers.assign_tasks()
    assert _dispatched(sent) == [], "a closed Pause cannot auto-dispatch"
    granted = queue.resume_budget_paused_task("S")
    assert granted["ok"] and granted["owner_pause_released"], granted
    lane.workers.assign_tasks()
    assert [row["id"] for row in _dispatched(sent)] == ["S"] and not lane.workers.PENDING
    [resumed] = _dispatched(sent)
    assert resumed["_execution_consumed_sec"] == 14.0, "Resume cannot reset the execution ceiling"
    def body(task):
        assert model_wait.current_model_wait().executed_seconds() >= 14.0
        lane.body.append(task)
        return []
    _host(lane.root, body).handle_task(resumed)
    lane.workers.assign_tasks()
    assert len(lane.body) == len(_dispatched(sent)) == 1


def test_a_pause_after_prestart_storage_wait_parks_the_real_loop_and_its_resume_runs_once(
        lane, monkeypatch, provider_catalog_offline):
    """After storage recovers, Pause during context preparation parks the real loop's exact source.
    Resume, assignment, a pre-body billing failure and death recovery preserve that same source/grant;
    the next Resume executes it once. Provider, context and OS-worker facts remain synthetic.
    The separate pre-body test covers an accepted Pause while preparation is still waiting.
    """
    from dataclasses import replace
    from functools import partial
    import queue as stdqueue

    from ouroboros import agent as agent_module, agent_task_pipeline, budget_pause, settings_integrity, utils
    from ouroboros.agent import Env, OuroborosAgent
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.gateway.task_pause import api_task_pause
    from ouroboros.owner_pause import read_fence
    from ouroboros.owner_wait import direct_owner_wait, worker_owner_wait
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.work_stop import stop_presentation
    from supervisor import queue, worker_health, worker_process
    from tests.test_budget_pause_holds import _idle_worker
    from tests.test_context_fit_v664 import _plan

    write_task_result(lane.root, "S", "requested", billing_group=BINDING, chat_id=7)
    usage_store.migrate_from_journal(lane.root)
    store.close_connections_under(lane.root)
    repo = lane.root.parent / "repo"
    repo.mkdir()
    monkeypatch.setattr(lane.workers, "REPO_DIR", repo)
    sends, reflections = [], []

    class Provider:
        def default_model(self):
            return "openai-compatible::test"

        def chat(self, **kwargs):
            sends.append(json.loads(json.dumps(kwargs.get("messages"), default=str)))
            return {"content": "Resumed answer.", "tool_calls": []}, {"cost": 0.0}

    def actor(*, pooled=False):
        if pooled:
            agent = OuroborosAgent(Env(repo_dir=repo, drive_root=lane.root))
            # worker_main binds this continuation owner before accepting a task.
            agent.owner_wait_callback = partial(worker_owner_wait, 0, stdqueue.Queue(), lane.workers.get_event_q())
        else:
            # The carrier's actor binds the same pooled continuation owner over its own queues;
            # the in-process ``direct_owner_wait`` factory now serves only the inline executors.
            agent = _carrier_agent(lane, repo)
            assert callable(agent.owner_wait_callback) and agent.owner_wait_callback is not direct_owner_wait
        agent.llm = Provider()
        return agent

    def messages(*, task, ctx, **_kwargs):
        assert callable(ctx.owner_wait_callback), "the carrier must bind its continuation owner"
        # Like the real builder, publish the captured plan on the context: the
        # real cold Resume rebinds it after restoring the saved transcript.
        if not answers:
            answers.append(_press(lane, "/api/tasks/{task_id}/pause", api_task_pause, "/api/tasks/S/pause",
                                  {"request_id": "context-pause", "actor": "owner"}))
        ctx.context_fit_plan = replace(_plan(), model=Provider().default_model(), provider="openai-compatible",
                                       user_content_json=json.dumps(task["text"]))
        return ctx.context_fit_plan.messages_for("max"), {"budget_remaining": 5.0}

    monkeypatch.setattr(OuroborosAgent, "_log_worker_boot_once", lambda self: None)
    monkeypatch.setattr(agent_module, "build_llm_messages", messages)
    monkeypatch.setattr(agent_task_pipeline, "_run_post_task_processing_async",
                        lambda _env, task, *_a, **_k: reflections.append(task["id"]))
    monkeypatch.setattr("ouroboros.claudexor_daemon.ensure_owned_gateway",
                        lambda *_a, **_k: pytest.fail("no daemon is reached"))
    answers = []

    def on_sleep(count):
        _release(lane)

    lane.on_sleep = on_sleep
    _hold(lane, store.store_path(lane.root))
    assert lane.run(actor()) is True, lane.errors
    assert answers[0].status_code in (200, 202), [a.text for a in answers]
    assert sends == [] and lane.errors == [] and lane.released == ["S"]
    pause = budget_pause.budget_pause_row(lane.root, "S")
    assert pause["rail"] == budget_pause.RAIL_OWNER_PAUSE and pause["source_ref"]
    assert pause["state"] == budget_pause.STATE_PAUSED
    assert pause["owner_fence_id"] == answers[0].json()["fence_id"]
    saved_bytes = read_actor_source_bytes(lane.root, "S", pause["source_ref"])
    saved = json.loads(saved_bytes)
    assert saved["task_id"] == "S" and saved["task_attempt"] == lane.task["_attempt"]
    assert json.dumps(saved["messages"]).count("keep this input") == 1
    [parked] = lane.workers.PENDING
    assert parked["_budget_pause"]["checkpoint"]["pause_id"] == pause["pause_id"]
    owner_fence = read_fence(lane.root, "S")
    assert owner_fence["fence_id"] == pause["owner_fence_id"]
    fences = {"owner": owner_fence, "budget": queue.BUDGET_ROOT_FENCES}
    assert stop_presentation(parked, fences)["reason"]["text"] == "You paused it"

    def resume_to_worker():
        granted = queue.resume_budget_paused_task("S")
        assert granted["ok"] and granted["exact_continuation"], granted
        sent = []
        _idle_worker(lane.workers, sent)
        lane.workers.assign_tasks()
        assert [row["id"] for row in sent] == ["S"] and "S" in lane.workers.RUNNING
        assert sent[0]["_budget_pause_resume"]["pause_id"] == pause["pause_id"]
        return sent

    first = resume_to_worker()
    first_grant_id = first[0]["_budget_pause_resume"]["grant_id"]
    from ouroboros import model_wait, usage_admission

    billing_read = usage_admission.task_billing_fields
    billing_unreadable, billing_busy = False, []
    resumed_reads = {"room": 0, "billing": 0}
    resumed_trace, resumed_sleeps = [], []
    sleep_start, event_start = len(lane.sleeps), len(lane.events)

    def observed(stage, read):
        def call(*args, **kwargs):
            if stage in resumed_reads:
                resumed_reads[stage] += 1
            resumed_trace.append({"stage": stage, "phase": "entered"})
            try:
                result = read(*args, **kwargs)
            except Exception as exc:
                resumed_trace.append({"stage": stage, "phase": "raised", "error": repr(exc),
                                      "reason": getattr(exc, "reason", None),
                                      "control_reason": getattr(exc, "control_reason", None)})
                raise
            resumed_trace.append({"stage": stage, "phase": "returned",
                                  "result": result if stage == "control" else type(result).__name__})
            if stage == "room" and not held:  # the room is read (its bindings live in this store): now hold it
                held.append(_hold(lane, store.store_path(lane.root)))
            return result
        return call

    def resumed_diagnostic(returned=None):
        def event_facts(events):
            if events is None:
                return None
            return [{key: row[key] for key in ("type", "task_id", "status", "reason_code", "data")
                     if key in row} for row in events]

        return json.dumps({
            "returned": event_facts(returned), "resumed_reads": resumed_reads, "billing_busy": billing_busy,
            "trace": resumed_trace,
            "on_sleep_counts": resumed_sleeps, "new_sleeps": len(lane.sleeps) - sleep_start,
            "events": event_facts(lane.events[event_start:]),
            "pending_events": event_facts(runner._pending_events) if returned is None else None,
            "provider_calls": len(sends), "reflections": reflections,
        }, default=str, sort_keys=True)

    def read_resumed_billing(*args, **kwargs):
        if billing_unreadable:
            raise PermissionError("billing preparation unreadable")
        try:
            return billing_read(*args, **kwargs)
        except store.StoreBusy as exc:
            billing_busy.append(exc.reason)
            raise

    def on_resumed_sleep(_count):
        nonlocal billing_unreadable
        resumed_sleeps.append(_count)
        resumed_trace.append({"stage": "sleep", "count": _count, "billing_unreadable": billing_unreadable})
        assert resumed_reads == {"room": 1, "billing": 1} and billing_busy == ["contention"], resumed_diagnostic()
        _release(lane)
        billing_unreadable = True

    # Fail billing's own retry after its real StoreBusy and sleep. The room preparation already succeeded and must not
    # run again; it reads the task bindings from the current store, so the hold begins once it has read them.
    lane.on_sleep = on_resumed_sleep
    held: list = []
    runner = actor(pooled=True)
    with monkeypatch.context() as worker_context:
        # Only the synthetic worker is a worker process. Resume, assignment and
        # death recovery below still run as the supervisor owning the live queue.
        worker_context.setenv(utils.WORKER_PROCESS_ENV, "1")
        worker_context.setattr(settings_integrity, "actor_settings_snapshot",
                               observed("room", settings_integrity.actor_settings_snapshot))
        worker_context.setattr(usage_admission, "task_billing_fields",
                               observed("billing", read_resumed_billing))
        worker_context.setattr(model_wait.TaskModelWait, "control_reason",
                               observed("control", model_wait.TaskModelWait.control_reason))
        worker_context.setattr(runner, "_handle_task_scoped", observed("body", runner._handle_task_scoped))
        with pytest.raises(PermissionError, match="billing preparation unreadable") as failed:
            returned = runner.handle_task(first[0])
            pytest.fail("Resumed preparation returned instead of raising PermissionError: "
                        + resumed_diagnostic(returned))
        assert resumed_reads == {"room": 1, "billing": 2} and billing_busy == ["contention"], resumed_diagnostic()
        assert resumed_sleeps == [sleep_start + 1], resumed_diagnostic()
        assert not any(row["stage"] == "body" for row in resumed_trace) and reflections == [], resumed_diagnostic()
        assert failed.value.before_task_start is True and sends == [], resumed_diagnostic()
        worker_process._record_task_exception(runner, first[0], failed.value, lane.root)
    assert load_task_result(lane.root, "S")["status"] not in ("failed", "cancelled", "completed")
    # Only OS liveness is synthetic: recovery must validate this worker,
    # RUNNING row and attempt through its real current-job guard.
    worker = lane.workers.WORKERS[0]
    worker.proc.is_alive = lambda: False
    monkeypatch.setattr(lane.workers, "send_with_budget", lambda *_a, **_k: None)
    worker_health._recover_crashed_task_without_terminal({
        "worker": worker, "worker_id": 0, "task_id": "S", "task": first[0], "attempt": first[0]["_attempt"],
        "meta": lane.workers.RUNNING["S"], "exitcode": 1, "drive_root": str(lane.root)}, queue)
    [again] = lane.workers.PENDING
    assert "S" not in lane.workers.RUNNING and "_budget_pause_resume" not in again
    assert again["_budget_pause"]["checkpoint"]["pause_id"] == pause["pause_id"]
    kept = budget_pause.budget_pause_row(lane.root, "S")
    assert kept["source_ref"] == pause["source_ref"] and not (kept.get("grant") or {}).get("consumed_at")
    assert read_actor_source_bytes(lane.root, "S", kept["source_ref"]) == saved_bytes

    second = resume_to_worker()
    assert second[0]["_budget_pause_resume"]["grant_id"] != first_grant_id
    with monkeypatch.context() as worker_context:
        worker_context.setenv(utils.WORKER_PROCESS_ENV, "1")
        events = actor(pooled=True).handle_task(second[0])
    assert len(sends) == 1, sends
    assert json.dumps(sends[0]).count("keep this input") == 1
    assert budget_pause.budget_pause_row(lane.root, "S")["grant"]["consumed_at"]
    result = load_task_result(lane.root, "S")
    assert result["status"] == "completed" and result["result"] == "Resumed answer.", result
    assert [event.get("type") for event in events].count("task_done") == 1
    assert not lane.workers.PENDING and reflections == ["S"]


def test_a_start_that_resumes_saved_work_keeps_it_when_its_wait_ends_before_the_body(lane):
    """Not starting THIS attempt is not having nothing saved. A start that resumes a continuation
    (``governing_continuation``) whose preparation wait a bound ends leaves the decision to its pause
    record, as after any body; the record is in the held store, so the carrier records no terminal over
    it and the row stays the supervisor's to recover (its recovery keeps the job while the evidence is
    unreadable), never concluded as an error that drops what it resumes. The lane admits only fresh
    turns today (a resumed pause continues on a pooled worker, the case above); this keeps the carrier's
    own exception path honest if one ever reaches it."""
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.task_results import load_task_result, write_task_result

    write_task_result(lane.root, "S", "requested", billing_group=BINDING)
    store.close_connections_under(lane.root)
    lane.task["_working_recovery"] = {"from_attempt": 1, "started_at": 1.0}
    _hold(lane, store.store_path(lane.root))
    lane.on_sleep = lambda count: count == 1 and lane.task.update(deadline_at="2000-01-01T00:00:00Z")
    assert lane.run() is False
    assert lane.body == [] and lane.released == ["S"] and not lane.workers.PENDING
    [error] = lane.errors
    assert isinstance(error, PhysicalDispatchInterrupted) and error.before_task_start is True
    assert "S" in lane.workers.RUNNING and "unreadable" in lane.carrier_died()
    _release(lane)
    stored = load_task_result(lane.root, "S")
    assert stored["status"] == "requested" and "_budget_pause_resume" not in stored, "nothing it resumes was dropped"


@pytest.mark.parametrize("mode", ["PERSIST", "WAL"])
def test_outer_chat_entry_waits_on_global_money_and_runs_the_original_input_once(lane, monkeypatch, mode):
    """The public chat door admits the input (its RUNNING row, its carrier) before the carrier's strict
    global-budget read meets a lock; the real agent keeps that exact turn visible past 900 s and invokes
    its body once after recovery."""
    from ouroboros.task_carrier import LANE_CONVERSATION
    from supervisor import worker_chat_lane

    monkeypatch.setattr(store, "_journal_mode", lambda *_: mode)
    usage_store.migrate_from_journal(lane.root)
    host = _host(lane.root, lambda task: lane.body.append(task) or [])
    monkeypatch.setattr("ouroboros.task_results.new_task_id", lambda: "S")
    monkeypatch.setattr(worker_chat_lane, "owner_conversation_admitted", lambda *_a: True)
    _hold(lane, lane.root / usage_store.STORE_REL)
    def on_sleep(count):
        assert lane.workers.RUNNING["S"]["lane"] == LANE_CONVERSATION, "the admitted row lists the waiting turn"
        assert host._busy and host._current_task_id == "S" and lane.body == []
        lane.clock[0] += 1001.0
        if count == 2:
            _release(lane)
    lane.on_sleep = on_sleep
    worker_chat_lane.handle_chat_direct(7, "keep this input", task_metadata={"client_message_id": "m-1"})
    assert lane.workers.RUNNING["S"]["worker_id"] == lane.spare.wid and lane.body == [] and lane.sleeps == []
    assert lane.carry(host) is True
    assert not lane.errors and not lane.replies and len(lane.sleeps) == 2
    assert len(lane.body) == 1 and lane.body[0]["text"] == "keep this input"
    assert lane.body[0]["id"] == "S" and lane.released == ["S"]


@pytest.mark.parametrize("remaining", [0.0, 2.0])
def test_global_money_is_rechecked_after_prestart_contention(lane, monkeypatch, caplog, remaining):
    """The start gate's one question rereads settled usage after contention, before the waiting turn's body: at the
    spent budget the turn is refused, the carrier returning its end (no raise) with the notice once. The wait writes
    no ledger-unavailable traceback: the gate's only money read is the question's, which waits typed."""
    from ouroboros import usage_accounting as ua
    from supervisor import state
    from tests._usage_store_testing import fresh_tariff_reads

    fresh_tariff_reads(monkeypatch)  # no catalog answers Main's tariff: unknown, so paid
    monkeypatch.setattr("ouroboros.settings_setup_contract.resolve_total_budget_usd", lambda: 10.0)  # the live $10
    usage_store.migrate_from_journal(lane.root)
    reservation = ua.reserve_attempt(ua.AttemptRequest(
        model="m", provider="openai", reservation_usd=10.0, global_limit_usd=10.0,
        drive_root=lane.root, task_id="other", root_task_id="other", source="test"))
    ua.mark_dispatched(reservation)
    assert state.budget_remaining({}, strict=True) == pytest.approx(10.0)
    _hold(lane, lane.root / usage_store.STORE_REL)
    def on_sleep(count):
        assert count == 1 and lane.body == []
        _release(lane)
        # The retry has already captured budget_remaining; change the temporary ledger
        # it reads by settling another task, keeping the real strict gate throughout.
        ua.settle_attempt(reservation, cost_usd=10.0 - remaining, cost_final=True)
    lane.on_sleep = on_sleep
    assert lane.run() is True and lane.errors == [], "a refusal is the turn's returned end, never a raise"
    assert "Budget ledger unavailable" not in caplog.text
    assert len(lane.sleeps) == 1 and lane.released == ["S"] and not lane.workers.PENDING
    assert lane.body == ([lane.task] if remaining > 0 else [])
    assert state.budget_remaining({}, strict=True) == pytest.approx(remaining)
    assert lane.replies == [], "a lane turn's body reports nothing from the server"
    if remaining == 0:
        from ouroboros.host_notice import STEPS
        from ouroboros.task_results import load_task_result

        [done] = [event for event in lane.events if event.get("type") == "task_done"]
        assert done["reason_code"] == "budget_exhausted" and "S" not in lane.workers.RUNNING
        stored = load_task_result(lane.root, "S")  # the carrier's typed terminal is the turn's conclusion
        assert stored["status"] == "failed" and stored["reason_code"] == "budget_exhausted"
        step = STEPS["raise_total_budget"]
        assert step.strip()
        # The record keeps the phrase and the owner's step (DESIGN principle 7), not the old pictograph line.
        assert stored["result"] == f"The total budget is spent, so this turn did not start. {step}", stored["result"]


def test_a_subscription_main_still_answers_at_the_reached_global_limit(lane, monkeypatch):
    """A reached global limit refuses paid admission only: a direct turn whose Main is a $0
    subscription route starts its body; its paid sends would still meet their reservation."""
    monkeypatch.setenv("OUROBOROS_MODEL", "claudexor::codex=gpt-6-astra")
    monkeypatch.setattr("ouroboros.settings_setup_contract.resolve_total_budget_usd", lambda: 0.0)  # reached
    assert lane.run() is True
    assert lane.body == [lane.task] and lane.errors == []


@pytest.mark.parametrize("model, starts", [("claudexor::codex=gpt-6-astra", True), ("openai/gpt-5.2", False)],
                         ids=["subscription", "paid"])
def test_a_transient_money_hold_in_the_one_question_waits_inside_the_before_start_owner(lane, monkeypatch, model,
                                                                                      starts):
    """F4 (#5062): at the reached limit the inline gate asks the one question inside the turn's before-start retry
    owner. A real SQLite hold on the money store makes the question's exact read raise the store's own contention error,
    which reaches that owner unchanged: the unstarted turn waits as the rest of its preparation does, and once the hold
    clears a subscription turn starts once with no budget notice while a paid route is still refused
    (``budget_exhausted``), its carrier returning the turn's end."""
    from ouroboros.task_results import load_task_result
    from tests._usage_store_testing import fresh_tariff_reads

    monkeypatch.setenv("OUROBOROS_MODEL", model)
    monkeypatch.setenv("USE_LOCAL_MAIN", "")
    monkeypatch.setattr("ouroboros.settings_setup_contract.resolve_total_budget_usd", lambda: 0.0)  # reached
    fresh_tariff_reads(monkeypatch)  # no catalog answers a tariff
    usage_store.migrate_from_journal(lane.root)
    _hold(lane, lane.root / usage_store.STORE_REL)

    def on_sleep(count):
        assert count == 1 and lane.body == []  # the owner's wait, before any body
        _release(lane)

    lane.on_sleep = on_sleep
    assert lane.run() is True and lane.errors == []
    assert len(lane.sleeps) == 1  # one wait inside the before-start owner, then one decision
    assert lane.body == ([lane.task] if starts else []) and lane.replies == []
    if not starts:
        assert load_task_result(lane.root, "S")["reason_code"] == "budget_exhausted"


@pytest.mark.parametrize("extra, gated", [
    ({"_presence_turn": True}, False),  # its door and its carrier asked before the RUNNING write: no second gate
    ({"_presence_turn": True, "budget_resumed_at": "2026-12-08T03:00:00+00:00"}, True),  # the owner's budget Resume
    ({"_presence_turn": True, "metadata": {"execution_transport": {"kind": "live_conversation"}}}, True),  # a call
    ({}, True),  # an ordinary direct turn, as before
    ({"_presence_turn": True, "_working_recovery": {"source_ref": "saved"}}, False),  # a moved turn's saved work
    ({"_owner_wait_resume": {"wait_id": "w-1", "restart_transaction_id": "tx-1"}}, False),  # its owner wait's return
    ({"_budget_pause_resume": {"pause_id": "p-1", "grant_id": "g-1"}}, False),  # a granted exact Resume
    ({"_presence_turn": True, "_attempt": 2}, False),  # another attempt of a place turn
    ({"original_task_id": "R"}, False),  # a reissue
    ({"timeout_retry_from": "R"}, False),  # a timeout's retry
], ids=["fresh_place_turn", "budget_resumed_place_turn", "fresh_call_turn", "owner_turn", "resumed_place_turn",
        "owner_wait_resume", "exact_resume", "second_attempt", "reissue", "timeout_retry"])
def test_at_the_reached_global_limit_the_strict_gate_judges_fresh_input_only(lane, monkeypatch, extra, gated):
    """The start gate judges a direct turn's fresh input (``owner_wait.fresh_input``) but a fresh place turn, which
    asked the total budget at its door and again before its RUNNING write (``place_intake.budget_asked_at_door``): its
    first reservation is its fence. A call (asked no such question there), a turn the owner resumed after a budget
    pause before it started and an owner's message meet the gate. A continuation, retry or reissue never does: a
    refusal here would conclude the turn and drop what it saved, so its context restores it and its loop or
    reservation parks it exactly at the spent limit."""
    import os

    from tests._usage_store_testing import fresh_tariff_reads

    monkeypatch.setenv("OUROBOROS_MODEL", "openai/gpt-5.2")
    monkeypatch.setenv("USE_LOCAL_MAIN", "")
    monkeypatch.setattr("ouroboros.settings_setup_contract.resolve_total_budget_usd", lambda: 0.0)  # reached
    fresh_tariff_reads(monkeypatch)  # no catalog answers its tariff: unknown, so paid
    task, start = {**lane.task, **extra}, task_settings_snapshot({}, os.environ)
    if not gated:
        _settings, scope = lane.host._prepare_task_start(task, start)
        assert scope.task_id == "S"
        return
    assert lane.host._prepare_task_start(task, start) is None  # refused: handle_task concludes it after its controls


def _spend(root, usd):
    """USD of known spend on ROOT's own ledger: another root's call, settled."""
    from ouroboros import usage_accounting as ua

    usage_store.migrate_from_journal(root)
    held = ua.reserve_attempt(ua.AttemptRequest(model="m", provider="openai", reservation_usd=usd, global_limit_usd=usd,
                                                drive_root=root, task_id="other", root_task_id="other", source="test"))
    ua.mark_dispatched(held)
    ua.settle_attempt(held, cost_usd=usd, cost_final=True)


@pytest.mark.parametrize("main, budget, refused", [("vendor/paid-model", "5", True), ("vendor/free-model", "5", False),
                                                   ("vendor/paid-model", "7", False)],
                         ids=["paid_route", "free_route", "funded"])
def test_a_pooled_worker_judges_a_fresh_turn_at_the_spent_budget_before_its_context(lane, monkeypatch, main, budget,
                                                                                   refused):
    """No process holds a copy of the total budget, so the carrier's own actor, built as ``worker_main`` builds it,
    reads the live limit and the ledger, through the one question alone (never ``supervisor.state.budget_remaining``):
    at a spent budget a fresh turn on a paid route is refused before its context is prepared, with the spent-budget
    notice once and the step to raise it, and its carrier returns that end instead of raising (the slot stays alive);
    one on a $0 route starts, its tariff read on the worker's own thread; a funded turn starts with no tariff read."""
    import threading

    from ouroboros.agent import OuroborosAgent
    from ouroboros.host_notice import STEPS
    from ouroboros.task_results import load_task_result
    from supervisor import state
    from tests._usage_store_testing import FREE_TARIFFS, fresh_tariff_reads

    class ContextPrepared(Exception):
        pass

    contexts = []

    def prepare_context(_self, task, *_a, **_k):
        contexts.append(task["id"])
        raise ContextPrepared

    repo = lane.root.parent / "repo"
    repo.mkdir()
    monkeypatch.setattr(lane.workers, "REPO_DIR", repo)
    monkeypatch.setattr(OuroborosAgent, "_log_worker_boot_once", lambda self: None)
    monkeypatch.setattr(OuroborosAgent, "_prepare_task_context", prepare_context)
    monkeypatch.setattr("ouroboros.claudexor_daemon.ensure_owned_gateway",
                        lambda *_a, **_k: pytest.fail("no daemon is reached"))
    monkeypatch.setenv("OUROBOROS_MODEL", main)
    monkeypatch.setenv("USE_LOCAL_MAIN", "")
    monkeypatch.setenv("TOTAL_BUDGET", budget)
    tariffs = fresh_tariff_reads(monkeypatch, FREE_TARIFFS)
    _spend(lane.root, 5.0)  # $5 known: the $5 limit is spent, the $7 one is not
    asked, read = [], state.budget_remaining
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **k: asked.append(a) or read(*a, **k))
    ran = lane.run(_carrier_agent(lane, repo))
    assert asked == [], "the gate's one read is the question's own"
    assert [(model, thread) for model, thread, _q in tariffs.reads] == (
        [] if budget == "7" else [(main, threading.current_thread().name)])
    if not refused:
        [error] = lane.errors
        assert ran is False and isinstance(error, ContextPrepared) and contexts == ["S"]
        return
    assert ran is True and lane.errors == [] and contexts == [], "returned, never raised: the carrier stays alive"
    stored = load_task_result(lane.root, "S")
    assert stored["status"] == "failed" and stored["reason_code"] == "budget_exhausted"
    assert stored["result"] == f"The total budget is spent, so this turn did not start. {STEPS['raise_total_budget']}"
    finals = [event for event in lane.events if event.get("type") == "send_message" and event.get("task_id") == "S"]
    assert [(final["text"], final["system_type"], final["progress_meta"]["notice"]["step"]) for final in finals] == [
        ("The total budget is spent, so this turn did not start.", "task_not_started", "raise_total_budget")]
    [done] = [event for event in lane.events if event.get("type") == "task_done"]
    assert (done["task_id"], done["status"], done["reason_code"], done["worker_id"]) == (
        "S", "failed", "budget_exhausted", lane.spare.wid)
    assert "S" not in lane.workers.RUNNING, "its own end released the row"


def _save_for_after_restart(monkeypatch, form):
    """The drain door saves the owner's message ``S`` on the durable queue (answered «Saved for execution after
    Restart»), in the ``form`` its writer left: ``current`` keeps the carrier's first step (``_conversation_prepare``);
    ``older_writer`` is a release before b7316f35463 (v7.9 and older), which removed it before the durable enqueue."""
    from supervisor import queue as supervisor_queue, worker_chat_lane
    from supervisor.conversation_lane import PREPARE_KEY

    monkeypatch.setattr("ouroboros.task_results.new_task_id", lambda: "S")
    monkeypatch.setattr(worker_chat_lane, "owner_conversation_admitted", lambda *_a: True)
    with monkeypatch.context() as restarting:
        restarting.setattr("ouroboros.server_restart.agent_restart_pending", lambda: True)
        restarting.setattr("ouroboros.server_restart.agent_restart_draining", lambda: True)
        restarting.setattr(supervisor_queue, "RETURNS_NAMED", {})
        if form == "older_writer":
            enqueue = supervisor_queue.enqueue_with_admission_receipt

            def older_writer(row, **kwargs):
                row.pop(PREPARE_KEY, None)  # as that writer did, just before the durable enqueue
                return enqueue(row, **kwargs)

            restarting.setattr(supervisor_queue, "enqueue_with_admission_receipt", older_writer)
        worker_chat_lane.handle_chat_direct(7, "keep this input", task_metadata={"client_message_id": "m-1"})


@pytest.mark.parametrize("form", ["current", "older_writer"])
@pytest.mark.parametrize("main, budget, refused", [("vendor/paid-model", "5", True), ("vendor/free-model", "5", False),
                                                   ("vendor/paid-model", "7", False)], ids=["paid", "free", "funded"])
def test_a_message_saved_for_after_restart_meets_the_spent_budget_when_it_starts(lane, monkeypatch, main, budget,
                                                                                refused, form):
    """A message answered «Saved for execution after Restart» waits on the durable queue as the owner's fresh input
    (the seed the queue keeps across Restart carries no continuation). Through the drain door, Restart's named return,
    the queue's restore and a real assignment pass, a spent total budget neither pauses it nor holds it back: the queue
    asks no tariff of it and dispatches it, and on a paid route its worker's start gate ends it before its body with the
    spent-budget notice, once, keyed to the turn, and the step to raise the budget, like any fresh message (owner
    answer 1A); a $0 route and a funded budget start it. P4: a message an older release saved without its carrier's
    first step ends the same way, by its refusal's origin and outcome, never as a crash of its worker."""
    from ouroboros import utils
    from ouroboros.host_notice import STEPS
    from ouroboros.task_results import load_task_result
    from supervisor import queue as supervisor_queue
    from supervisor.restart_retention import prepare_restart_returns
    from supervisor.worker_process import run_worker_task
    from tests._budget_pause_exact_helpers import _idle_worker
    from tests._usage_store_testing import FREE_TARIFFS, fresh_tariff_reads
    from tests.conversation_carrier_support import dispatched_tasks
    from tests.test_restart_saved_work import _ack

    monkeypatch.setenv("OUROBOROS_MODEL", main)
    monkeypatch.setenv("USE_LOCAL_MAIN", "")
    monkeypatch.setenv("TOTAL_BUDGET", budget)
    tariffs = fresh_tariff_reads(monkeypatch, FREE_TARIFFS)
    _save_for_after_restart(monkeypatch, form)
    assert [args[1] for args, _kwargs in lane.replies] == ["Saved for execution after Restart."]
    prepare_restart_returns(lane.root, {}, list(supervisor_queue.PENDING), transaction_id="saved-return")
    _ack(lane.root, "saved-return")
    supervisor_queue.PENDING.clear()
    assert supervisor_queue.restore_pending_from_snapshot() == 1  # what Restart restores
    _spend(lane.root, 5.0)  # $5 known while the message waited: the $5 limit is spent, the $7 one is not
    sent = []
    _idle_worker(lane.workers, sent)
    lane.workers.assign_tasks()
    carriers = [(0, row) for row in sent] + [(lane.spare.wid, row) for row in dispatched_tasks(lane.spare)]
    assert [row["id"] for _wid, row in carriers] == ["S"] and not lane.workers.PENDING, "never paused, never held back"
    [(wid, carried)] = carriers  # a project slot or the lane's carrier, whichever the queue chose
    assert bool(carried.get("_conversation_prepare")) is (form == "current")  # the restore keeps an absent one None
    assert not isinstance(carried.get("_budget_pause"), dict), "the queue wrote no pause over the gate's input"
    assert tariffs.reads == [], "the queue asks nothing of the gate's input"
    with monkeypatch.context() as carrier:
        carrier.setenv(utils.WORKER_PROCESS_ENV, "1")
        run_worker_task(lane.host, carried, wid=wid, out_q=lane.workers.get_event_q(),
                        repo_dir=str(lane.workers.REPO_DIR), drive_root=str(lane.root))  # returned, never raised
    if not refused:
        assert [task["text"] for task in lane.body] == ["keep this input"]
        return
    assert lane.body == []
    stored = load_task_result(lane.root, "S")
    assert stored["status"] == "failed" and stored["reason_code"] == "budget_exhausted"
    assert stored["result"] == f"The total budget is spent, so this turn did not start. {STEPS['raise_total_budget']}"
    [final] = [event for event in lane.events if isinstance(event, dict) and event.get("type") == "send_message"]
    assert final["text"] == "The total budget is spent, so this turn did not start."
    assert final["task_id"] == "S" and final["system_type"] == "task_not_started"
    [done] = [event for event in lane.events if isinstance(event, dict) and event.get("type") == "task_done"]
    assert done["task_id"] == "S" and done["reason_code"] == "budget_exhausted"


@pytest.mark.parametrize("form", ["current", "older_writer"])
def test_an_unexpected_failure_before_the_body_still_unwinds_to_the_crash_policy(lane, monkeypatch, form):
    """P4's other direction (#5062): only the spent budget's refusal of the owner's fresh input ends the turn by its
    origin and outcome. An unexpected failure before the body (here the start gate itself raising) still unwinds to the
    worker's crash policy in either form, its exception terminal recorded and no ``task_done`` returned (dead-carrier
    recovery settles the row): the older form's through the generic recorder, with no keyed final, the current one's
    through its carrier's exception terminal and keyed final, as before."""
    from ouroboros.task_results import load_task_result
    from supervisor.conversation_lane import PREPARE_KEY

    def raises(*_args, **_kwargs):
        raise RuntimeError("an unexpected failure in the start gate")

    monkeypatch.setattr("ouroboros.usage_admission.start_gate_refuses", raises)
    lane.admit()
    if form == "older_writer":
        assert lane.task.pop(PREPARE_KEY), "the row an older writer left carries no first step of its carrier"
    assert lane.carry(body_task=lane.task) is False and isinstance(lane.errors[-1], RuntimeError)
    assert lane.body == [] and load_task_result(lane.root, "S")["reason_code"] == "task_exception"
    assert [event for event in lane.events if event.get("type") == "task_done"] == []
    finals = [event["system_type"] for event in lane.events
              if event.get("type") == "send_message" and event.get("task_id") == "S"]
    assert finals == ([] if form == "older_writer" else ["task_error"])


@pytest.mark.parametrize("carried", ["row", "metadata", "runner"])
@pytest.mark.parametrize("spent", ["payer", "this_root"])
def test_the_start_gate_judges_a_turn_on_its_payer_roots_ledger(lane, monkeypatch, tmp_path, carried, spent):
    """A turn charged to another data root (its ``budget_drive_root``, on the row or only in its metadata) is judged on
    that root's ledger, by the funded read and by the one question alike, as the rest of its start reads it, never on
    the root this process binds (``supervisor.state.DRIVE_ROOT``): spent there, it is refused; spent only here, it
    starts. A turn that names none is charged to its runner's own budget root before the runner's drive (``runner``:
    a split runner, P1, ``usage_origin.payer_root``)."""
    import os
    import pathlib

    from supervisor import state
    from tests._usage_store_testing import fresh_tariff_reads

    payer = tmp_path / "payer"
    (payer / "state").mkdir(parents=True)
    assert pathlib.Path(state.DRIVE_ROOT) == lane.root != payer
    monkeypatch.setenv("OUROBOROS_MODEL", "openai/gpt-5.2")
    monkeypatch.setenv("USE_LOCAL_MAIN", "")
    monkeypatch.setenv("TOTAL_BUDGET", "5")
    fresh_tariff_reads(monkeypatch)  # no catalog answers its tariff: unknown, so paid
    usage_store.migrate_from_journal(payer)
    usage_store.migrate_from_journal(lane.root)
    _spend(payer if spent == "payer" else lane.root, 5.0)
    named = {"budget_drive_root": str(payer)}
    task = {**lane.task, **({} if carried == "runner" else named if carried == "row" else {"metadata": named})}
    if carried == "runner":  # the pool built this runner on the payer's root (``worker_process.run_worker_task``)
        monkeypatch.setattr(lane.host.env, "budget_drive_root", payer, raising=False)
    start = task_settings_snapshot({}, os.environ)
    if spent == "payer":
        assert lane.host._prepare_task_start(task, start) is None  # refused
        return
    _settings, scope = lane.host._prepare_task_start(task, start)
    assert scope.task_id == "S" and pathlib.Path(scope.drive_root) == payer


@pytest.mark.parametrize("rollback_confirmed", [False, True])
def test_contention_in_the_paid_question_waits_and_starts_the_turn_once(lane, monkeypatch, rollback_confirmed):
    """The one question runs in the turn's before-start wait: positive contention there waits and the turn starts
    once when the question then finds its route free, never reading as a spent budget; an outcome whose rollback is
    unconfirmed is not retried and ends as unknown, not as a spent budget."""
    from ouroboros.usage_ledger import UsageLockUnavailable

    asked = []

    def question(*_args, **_kwargs):
        asked.append(1)
        if len(asked) == 1:
            error = UsageLockUnavailable("held", reason="contention")
            error.rollback_confirmed = rollback_confirmed
            raise error
        return False

    monkeypatch.setattr("ouroboros.usage_admission.needs_paid_admission", question)
    assert lane.run() is rollback_confirmed
    assert len(asked) == (2 if rollback_confirmed else 1) and len(lane.sleeps) == int(rollback_confirmed)
    assert lane.body == ([lane.task] if rollback_confirmed else [])
    if not rollback_confirmed:
        [error] = lane.errors
        assert isinstance(error, UsageLockUnavailable)


@pytest.mark.parametrize("rollback_confirmed", [False, True])
def test_unconfirmed_money_outcome_never_retries_prestart(lane, monkeypatch, rollback_confirmed):
    from ouroboros.usage_ledger import UsageLockUnavailable

    calls = []
    def read(*_args, **_kwargs):  # the gate's one money read: the question, whose own first step is the funded read
        calls.append(1)
        if len(calls) == 1:
            error = UsageLockUnavailable("held", reason="contention")
            error.rollback_confirmed = rollback_confirmed
            raise error
        return False
    monkeypatch.setattr("ouroboros.usage_admission.needs_paid_admission", read)
    assert lane.run() is rollback_confirmed
    assert len(calls) == (2 if rollback_confirmed else 1)
    assert len(lane.sleeps) == int(rollback_confirmed)
    assert len(lane.body) == int(rollback_confirmed)


def test_prestart_pause_proof_cannot_requeue_a_prior_attempt_or_saved_work(lane):
    """The real queue consumer rejects a forged/stale prestart park before moving RUNNING."""
    from supervisor import events_budget, queue
    from ouroboros.task_results import write_task_result

    write_task_result(lane.root, "S", "running", billing_group=BINDING)
    for extra in ({"_attempt": 2}, {"_budget_pause_resume": {"pause_id": "saved"}}):
        task = {**lane.task, **extra}
        lane.workers.RUNNING["S"] = {"task": task, "attempt": task.get("_attempt", 1)}
        event = {"type": "budget_pause", "task_id": "S", "task_attempt": 1, "resource_limit": {
            "before_task_start": True, "task_attempt": 1, "replay_safe": True, "physical_calls": 0,
            "cause": "owner_pause", "fence_id": "stale", "root_task_id": "S", "scope": "root",
            "execution_consumed_sec": 0.0}}
        with pytest.raises(ValueError, match="fresh attempt"):
            events_budget._handle_budget_pause(event, SimpleNamespace(
                RUNNING=lane.workers.RUNNING, PENDING=lane.workers.PENDING, DRIVE_ROOT=lane.root))
        assert lane.workers.RUNNING["S"]["task"] == task and not lane.workers.PENDING
        assert not queue.BUDGET_ROOT_FENCES


def test_stop_after_accepted_prestart_pause_still_wins_while_storage_is_busy(lane, monkeypatch):
    from ouroboros.gateway.task_pause import api_task_pause
    from ouroboros.gateway.tasks import api_task_cancel
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor.task_lifecycle import drive_cancel_intent_scope

    monkeypatch.setenv("OUROBOROS_DIRECT_TURN_STOP_WAIT_SEC", "0.2")
    write_task_result(lane.root, "S", "requested", billing_group=BINDING, chat_id=7)
    _hold(lane, store.store_path(lane.root))
    answers = []
    def on_sleep(count):
        assert count == 1
        _release(lane)
        answers.append(_press(lane, "/api/tasks/{task_id}/pause", api_task_pause, "/api/tasks/S/pause",
                              {"request_id": "pause-before-stop", "actor": "owner"}))
        answers.append(_press(lane, "/api/tasks/{task_id}/cancel", api_task_cancel, "/api/tasks/S/cancel"))
        _hold(lane, store.store_path(lane.root))
    lane.on_sleep = on_sleep
    assert lane.run() is True and lane.errors == [], "the Stop wins: no pause event, no worker-authored terminal"
    assert answers[0].status_code in (200, 202) and answers[1].status_code == 202
    assert lane.body == [] and not lane.workers.PENDING and lane.replies == []
    _release(lane)
    assert load_task_result(lane.root, "S")["status"] == "requested"
    assert drive_cancel_intent_scope("S") == "cancelled"
    assert load_task_result(lane.root, "S")["status"] == "cancelled"


@pytest.mark.parametrize("money", ["funded", "spent"])
@pytest.mark.parametrize("control", ["stop", "pause", "none"])
def test_control_inside_successful_strict_budget_read_prevents_body(lane, monkeypatch, control, money):
    """SQLite waits inside a successful read: no exception reaches retry_presend.

    A real control door lands while the money file is locked under the gate's one question. The read then succeeds
    once, and the final preparation probe must still observe that accepted control: a funded turn never starts its
    body, and at the spent budget on a paid route the accepted Pause keeps the input (``scheduled``, owner pause) and
    the Stop ends it as a Stop, neither concluded as a spent budget; with no control the refusal stands.
    """
    import threading
    import time

    from ouroboros import _usage_wait, usage_admission
    from ouroboros.gateway.task_pause import api_task_pause
    from ouroboros.gateway.tasks import api_task_cancel
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.usage_ledger import USAGE_LOCK_TIMEOUT_SEC
    from tests._usage_store_testing import fresh_tariff_reads

    write_task_result(lane.root, "S", "requested", billing_group=BINDING, chat_id=7)
    usage_store.migrate_from_journal(lane.root)
    if money == "spent":
        monkeypatch.setenv("OUROBOROS_MODEL", "openai/gpt-5.2")
        monkeypatch.setenv("USE_LOCAL_MAIN", "")
        monkeypatch.setenv("TOTAL_BUDGET", "5")
        fresh_tariff_reads(monkeypatch)  # no catalog answers its tariff: unknown, so paid
        _spend(lane.root, 5.0)
    # Leave time for the real HTTP consumer to accept the control inside SQLite's
    # bounded acquisition, without converting this into the already-covered retry:
    # the read keeps production's wait (``short_waits`` would end it first).
    monkeypatch.setattr(_usage_wait, "ACQUISITION_SLICE_SEC", 2.0)
    monkeypatch.setattr(usage_store, "USAGE_LOCK_TIMEOUT_SEC", USAGE_LOCK_TIMEOUT_SEC)
    monkeypatch.setattr(usage_admission, "USAGE_LOCK_TIMEOUT_SEC", USAGE_LOCK_TIMEOUT_SEC)  # the deciding read's
    monkeypatch.setenv("OUROBOROS_DIRECT_TURN_STOP_WAIT_SEC", "0.01")
    entered = threading.Event()
    reads, answers, failures = [], [], []
    question = usage_admission.needs_paid_admission

    def read(*args, **kwargs):
        reads.append("entered")
        entered.set()
        result = question(*args, **kwargs)
        reads.append("returned")
        return result

    monkeypatch.setattr(usage_admission, "needs_paid_admission", read)
    _hold(lane, lane.root / usage_store.STORE_REL)

    def control_then_unlock():
        try:
            assert entered.wait(5)
            time.sleep(0.03)
            assert reads == ["entered"] and not lane.body
            if control == "stop":
                answers.append(_press(lane, "/api/tasks/{task_id}/cancel", api_task_cancel, "/api/tasks/S/cancel"))
            elif control == "pause":
                answers.append(_press(lane, "/api/tasks/{task_id}/pause", api_task_pause, "/api/tasks/S/pause",
                                      {"request_id": "inside-read", "actor": "owner"}))
            elif control == "deadline":
                lane.task["deadline_at"] = "2000-01-01T00:00:00Z"
            assert reads == ["entered"] and not lane.body
        except BaseException as exc:
            failures.append(exc)
        finally:
            _release(lane)

    controller = threading.Thread(target=control_then_unlock)
    controller.start()
    try:
        result = lane.run()
    finally:
        controller.join(5)
    assert not controller.is_alive() and not failures, failures
    assert all(answer.status_code in (200, 202) for answer in answers)
    assert reads == ["entered", "returned"] and not lane.sleeps
    assert len(lane.body) == int(control == "none" and money == "funded")
    notices = [event for event in lane.events if event.get("type") == "send_message" and event.get("task_id") == "S"]
    if control == "pause":
        assert result and lane.workers.PENDING[0]["text"] == lane.task["text"]
        assert lane.workers.PENDING[0]["_budget_pause"]["before_task_start"]
        assert lane.workers.PENDING[0]["_budget_pause"]["cause"] == "owner_pause" and notices == []
        assert load_task_result(lane.root, "S")["status"] != "failed", "the input is kept, never concluded"
    elif control == "stop":
        # An immediate Stop before the body: the carrier returns no terminal of its own; custody settles it.
        assert result and lane.errors == [] and not lane.workers.PENDING and notices == []
        assert load_task_result(lane.root, "S")["status"] == "requested"
    elif control == "deadline":
        assert not result and not lane.workers.PENDING
        assert lane.errors[0].before_task_start and lane.errors[0].control_reason == "deadline"
        assert load_task_result(lane.root, "S")["status"] == "failed", "the carrier's exception terminal"
    elif money == "funded":
        assert result and lane.body == [lane.task] and not lane.errors
    else:  # no control: the spent budget's refusal, returned by the carrier with the notice once
        assert result and not lane.errors and not lane.workers.PENDING
        assert [notice["system_type"] for notice in notices] == ["task_not_started"]
        assert load_task_result(lane.root, "S")["reason_code"] == "budget_exhausted"


@pytest.mark.parametrize("restart", [False, True], ids=["resume", "restart_resume"])
def test_inline_image_prestart_pause_survives_real_queue_consumers(lane, monkeypatch, restart):
    """Public inline-image ingress, accepted Pause, snapshot restore, Resume and
    assignment feed the original pixels to the actual model-content builder. My human's
    resumed turn continues on its conversation carrier, never the idle project slot.
    """
    import base64
    import io
    from PIL import Image

    from ouroboros.context import build_user_content
    from ouroboros.gateway.task_pause import api_task_pause
    from ouroboros.task_results import write_task_result
    from supervisor import queue, worker_chat_lane
    from tests.test_budget_pause_holds import _idle_worker

    stream = io.BytesIO()
    Image.new("RGB", (3, 2), (12, 34, 56)).save(stream, "PNG")
    pixels = stream.getvalue()
    encoded = base64.b64encode(pixels).decode("ascii")
    original = {"text": "keep this input", "image_base64": encoded, "image_mime": "image/png",
                "image_caption": "original caption"}
    expected = build_user_content(original)
    metadata = {"client_message_id": "m-image", "origin_message_ref": {"kind": "test", "id": "m-image"},
                "origin_message_text": original["text"]}
    host = _host(lane.root, lambda task: lane.body.append(task) or [])
    monkeypatch.setattr("ouroboros.task_results.new_task_id", lambda: "S")
    monkeypatch.setattr(worker_chat_lane, "owner_conversation_admitted", lambda *_a: True)
    write_task_result(lane.root, "S", "requested", billing_group=BINDING, chat_id=7)
    usage_store.migrate_from_journal(lane.root)
    _hold(lane, store.store_path(lane.root))
    answers = []

    def pause(count):
        assert count == 1
        _release(lane)
        answers.append(_press(lane, "/api/tasks/{task_id}/pause", api_task_pause, "/api/tasks/S/pause",
                              {"request_id": "inline-image", "actor": "owner"}))

    lane.on_sleep = pause
    worker_chat_lane.handle_chat_direct(7, original["text"],
        image_data=(encoded, original["image_mime"], original["image_caption"]), task_metadata=metadata)
    # The admission keeps the pixels as an actor source, never on the row or the snapshot.
    admitted = lane.workers.RUNNING["S"]["task"]
    assert admitted["image_source_ref"] and "image_base64" not in admitted
    assert lane.carry(host) is True
    assert answers[0].status_code in (200, 202) and not lane.body and not lane.errors
    [parked] = lane.workers.PENDING
    assert "image_base64" not in parked and encoded not in json.dumps(lane.events)
    assert queue.persist_queue_snapshot(reason="inline-image-test")
    snapshot = queue.QUEUE_SNAPSHOT_PATH.read_text()
    assert encoded not in snapshot
    if restart:
        lane.workers.PENDING.clear()
        queue.BUDGET_ROOT_FENCES.clear()
        store.close_connections_under(lane.root)
        assert queue.restore_pending_from_snapshot() == 1
    sent = []
    _idle_worker(lane.workers, sent)
    lane.workers.assign_tasks()
    assert not _dispatched(sent)
    granted = queue.resume_budget_paused_task("S")
    assert granted["ok"] and granted["owner_pause_released"], granted
    lane.workers.assign_tasks()
    from tests.conversation_carrier_support import dispatched_tasks

    [resumed] = dispatched_tasks(lane.spare)
    assert not _dispatched(sent) and lane.workers.RUNNING["S"]["lane"] == "conversation"
    assert resumed["id"] == "S" and resumed["text"] == original["text"]
    assert resumed["origin_message_ref"] == metadata["origin_message_ref"]
    assert resumed["origin_message_text"] == original["text"]
    observed = []
    _host(lane.root, lambda task: observed.append(build_user_content(task)) or []).handle_task(resumed)
    assert len(observed) == 1
    assert observed[0][0] == expected[0]
    actual_images = [block["image_url"] for block in observed[0] if block["type"] == "image_url"]
    expected_images = [block["image_url"] for block in expected if block["type"] == "image_url"]
    assert actual_images == expected_images and len(actual_images) == 1
    assert base64.b64decode(actual_images[0]["url"].split(",", 1)[1]) == pixels
    lane.workers.assign_tasks()
    assert not _dispatched(sent) and not dispatched_tasks(lane.spare) and not lane.workers.PENDING
