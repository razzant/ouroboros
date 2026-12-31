"""Recovery never re-runs an answered prompt (Astra R2, consilium unanimous).

With the answer on the live bus BEFORE the result store (owner 1A(1)), a worker
that dies or stalls inside the store leaves a task whose row is not terminal
while the host already holds its answer (owed in the outbox, delivered with a
receipt, or unreadable evidence). Both recovery owners — the hard-timeout reaper
and dead-worker recovery — finalize that attempt from the outbox's bytes through
the lifecycle-fault vocabulary instead of a fresh model attempt over the original
prompt. Without a registered answer each keeps its ordinary path (the guard is
two-sided): the reaper's timeout row and salvage, the crash retry.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ouroboros.task_results import load_task_result, write_task_result
from supervisor import terminal_delivery as td
from tests._cancel_intents_shared import _CaptureQueue, local_answer_host
from tests._cancel_intents_shared import qenv as _qenv

# The fixture is requested by name as a test parameter, so it is re-bound through a
# module attribute (a direct import that reappears as a parameter is an F811 under ruff).
qenv = _qenv


def _event(tid: str, text: str = "the authored answer") -> dict:
    return {"type": "send_message", "task_id": tid, "chat_id": 1, "text": text,
            "delivery_id": td.delivery_id_for(tid, text), "terminal_origin": "model_final"}


def _task(tid: str) -> dict:
    return {"id": tid, "type": "task", "chat_id": 1, "depth": 0, "root_task_id": tid,
            "parent_task_id": "", "delegation_role": "root", "_attempt": 1}


def _register(drive, tid: str, state: str, *, attempt: int | None = 1) -> dict:
    evt = {**_event(tid), **({"task_attempt": attempt} if attempt is not None else {})}
    if state == "unreadable":
        registry = drive / "state" / "terminal_deliveries.json"
        registry.parent.mkdir(parents=True, exist_ok=True)
        registry.write_text("{bad json", encoding="utf-8")
        return evt
    assert td.register_pending_delivery(drive, evt)
    if state == "delivered":
        assert td.register_delivery(drive, evt["delivery_id"], emitted={**evt, "resolved_chat_id": 1})
    if state == "exhausted":  # the host gave up: the row left pending, payload and copy kept
        (owed,) = td.pending_deliveries(drive)
        td._retire_exhausted(drive, [owed])
        assert td.terminal_answer_receipts(drive, tid)["state"] == "exhausted"
    return evt


@pytest.mark.parametrize("state", ["owed", "exhausted", "unreadable"])
def test_a_hard_timeout_finalizes_a_registered_answer_instead_of_rerunning_the_prompt(qenv, monkeypatch, state):
    """The reaper's own hard-deadline job (``queue_timeouts`` shape) over an attempt whose answer the host holds."""
    from ouroboros.headless import prepare_terminal_task_files
    from ouroboros.working_checkpoint import REASON_FINALIZATION_INCOMPLETE, final_answer_registered
    from supervisor import task_reaper as reaper, worker_health, workers

    tid = "early-answer-crash"
    write_task_result(qenv.drive, tid, "running", result="working", task_attempt=1)
    evt = _register(qenv.drive, tid, state)
    assert final_answer_registered(qenv.drive, tid)
    assert prepare_terminal_task_files(qenv.drive, _task(tid))["terminal_source_present"] is False
    monkeypatch.setattr(reaper, "_kill_and_confirm_worker_dead", lambda *a: True)
    monkeypatch.setattr(workers, "_reconcile_confirmed_dead_review_owner", lambda *a: None)
    monkeypatch.setattr(worker_health, "_retire_dead_model_consumers", lambda *a, **k: None)
    monkeypatch.setattr("ouroboros.tools.services.archive_task_service_logs", lambda *a: None)
    monkeypatch.setattr("supervisor.cancel_publication._audit_delegated_runs_on_kill", lambda *a, **k: {})
    monkeypatch.setattr(qenv.q, "reconstruct_task_cost", lambda *a, **k: {})
    monkeypatch.setattr(reaper, "send_with_budget", lambda *a, **k: pytest.fail("an adopted answer gets no stop notice"))
    monkeypatch.setattr(reaper, "_deliver_reap_salvage", lambda *a: pytest.fail("no second salvage"))
    monkeypatch.setattr(reaper, "_emit_reap_task_done", lambda *a, **k: pytest.fail("published as its own terminal"))
    finished = []
    monkeypatch.setattr(reaper, "_finish_self_finalized_task", lambda *a, **k: finished.append(a[5]))

    reaper.reap_timed_out_task({"worker_id": 0, "worker": None, "proc": SimpleNamespace(pid=0),
                                "drive_root": str(qenv.drive), "task_id": tid, "task": _task(tid),
                                "task_type": "task", "attempt": 1, "terminal_reason": "deadline",
                                "runtime_sec": 300, "deadline_reached": True, "ceiling_reached": False})

    assert finished == ["failed"] and qenv.q.PENDING == [], "the original prompt was placed in PENDING"
    stored = load_task_result(qenv.drive, tid)
    assert stored["status"] == "failed" and stored["reason_code"] == REASON_FINALIZATION_INCOMPLETE
    assert stored["outcome_axes"]["execution"]["status"] == "infra_failed"
    assert stored["finalization_recovery"] == {"cause": "deadline", "answer": state,
                                               "delivery_id": "" if state == "unreadable" else evt["delivery_id"],
                                               "attempt": 1, **({"delivery_bound": False} if state != "unreadable" else {})}
    assert "not run again" in stored["terminal_host_notice"]
    if state == "unreadable":
        assert "could not be read" in stored["terminal_host_notice"]
        assert stored["result"] == stored["terminal_host_notice"] and "terminal_origin" not in stored
    else:
        # The outbox's exact bytes (the pending row, or the retained receipt) become the result.
        assert stored["result"] == "the authored answer" and stored["terminal_origin"] == "model_final"
        assert {"owed": "the outbox delivers it", "exhausted": "was given up",
                "delivered": "delivered"}[state] in stored["terminal_host_notice"]
        if state == "exhausted":  # never the owed sentence once the host stopped sending
            assert "outbox delivers" not in stored["terminal_host_notice"]
            assert "its copy is kept at" in stored["terminal_host_notice"]
    assert final_answer_registered(qenv.drive, tid), "finalizing never retires the answer's custody"


@pytest.mark.parametrize(("exitcode", "state"), [(1, "owed"), (-11, "delivered"), (-11, "unreadable")])
def test_dead_worker_recovery_finalizes_a_registered_answer_without_a_requeue(qenv, monkeypatch, state, exitcode):
    from supervisor import task_reaper, worker_health as health, workers

    tid = "crash-after-answer"
    task = _task(tid)
    write_task_result(qenv.drive, tid, "running", result="working", task_attempt=1)
    evt = _register(qenv.drive, tid, state)
    monkeypatch.setattr(workers, "DRIVE_ROOT", qenv.drive)
    monkeypatch.setattr(workers, "reconstruct_task_cost",
                        lambda *_a, **_k: {"cost_accounting_status": "unavailable", "cost_final": False})
    monkeypatch.setattr(health, "_dead_job_is_current", lambda job: True)
    monkeypatch.setattr(health, "_complete_exact_budget_pause_after_death", lambda *_a, **_k: (False, False))
    finished: list = []
    monkeypatch.setattr(task_reaper, "_finish_self_finalized_task",
                        lambda *args, **kwargs: finished.append((args, kwargs)))
    monkeypatch.setattr(qenv.q, "enqueue_task",
                        lambda *_a, **_k: pytest.fail("the original prompt must not be requeued"))
    sent: list = []
    monkeypatch.setattr(workers, "send_with_budget", lambda *args, **kwargs: sent.append(args), raising=False)
    worker = SimpleNamespace(proc=SimpleNamespace(pid=4321, is_alive=lambda: False), active_capacity=True)
    job = {"worker": worker, "task_id": tid, "task": task, "meta": {"task": task, "attempt": 1},
           "worker_id": 0, "exitcode": exitcode, "drive_root": str(qenv.drive)}

    health._recover_crashed_task_without_terminal(job, qenv.q)

    (args, kwargs), = finished
    assert args[3] == tid and args[5] == "failed" and kwargs == {"worker_id": 0}
    stored = load_task_result(qenv.drive, tid)
    assert args[6]["status"] == stored["status"] == "failed"
    assert stored["reason_code"] == "finalization_incomplete"
    assert stored["finalization_recovery"]["cause"] == "worker_crash"
    if state != "unreadable":
        assert stored["result"] == "the authored answer"
        assert stored["finalization_recovery"]["delivery_id"] == evt["delivery_id"]
    assert sent == [], "no crash toast: the answer and the honest card speak"


@pytest.mark.parametrize("state", ["owed", "delivered"])
def test_dead_worker_recovery_keeps_a_first_direct_launchs_answer_on_its_own_attempt(qenv, monkeypatch, state):
    """A first direct launch ran as physical attempt 0 (its bound owner's stamp, its carrier's row) while the queue
    counts it 1. The adopted answer's custody names that 0, so the current answer's delivery still reads the outbox's
    own row (the same id, no new generation) while the queue's number stays the retry policy's."""
    from ouroboros.task_status import execution_owner_record
    from ouroboros.terminal_projection import current_answer_delivery
    from supervisor import task_reaper, worker_health as health, workers

    tid = "first-launch-answer"
    task = _task(tid)
    del task["_attempt"]  # admitted unnumbered, as ``conversation_lane.admit_turn`` seeds it
    task.update(_is_direct_chat=True, _execution_owner=execution_owner_record(qenv.drive, task, "direct"))
    write_task_result(qenv.drive, tid, "running", result="working", chat_id=1, task_attempt=0)
    evt = {**_event(tid), "task_attempt": 0}  # its final names the attempt that authored it
    assert td.register_pending_delivery(qenv.drive, evt)
    if state == "delivered":
        assert td.register_delivery(qenv.drive, evt["delivery_id"], emitted={**evt, "resolved_chat_id": 1})
    monkeypatch.setattr(workers, "DRIVE_ROOT", qenv.drive)
    monkeypatch.setattr(workers, "reconstruct_task_cost",
                        lambda *_a, **_k: {"cost_accounting_status": "unavailable", "cost_final": False})
    monkeypatch.setattr(health, "_dead_job_is_current", lambda job: True)
    monkeypatch.setattr(health, "_complete_exact_budget_pause_after_death", lambda *_a, **_k: (False, False))
    monkeypatch.setattr(task_reaper, "_finish_self_finalized_task", lambda *_a, **_k: None)
    monkeypatch.setattr(qenv.q, "enqueue_task",
                        lambda *_a, **_k: pytest.fail("the original prompt must not be requeued"))
    worker = SimpleNamespace(proc=SimpleNamespace(pid=4321, is_alive=lambda: False), active_capacity=True)
    job = {"worker": worker, "task_id": tid, "task": task, "meta": {"task": task, "attempt": 1},
           "worker_id": 0, "exitcode": 1, "drive_root": str(qenv.drive)}

    health._recover_crashed_task_without_terminal(job, qenv.q)

    stored = load_task_result(qenv.drive, tid)
    assert (stored["status"], stored["task_attempt"]) == ("failed", 0)
    assert stored["finalization_recovery"] == {"cause": "worker_crash", "answer": state,
                                               "delivery_id": evt["delivery_id"], "attempt": 0,
                                               "delivery_bound": state == "delivered",
                                               **({"chat_id": 1} if state == "delivered" else {})}
    assert current_answer_delivery(qenv.drive, {**stored, "task_id": tid}) == {"state": state}


@pytest.fixture
def retry_turn(qenv, monkeypatch):
    """Direct 0 → crash retry 2. Only the worker packet gets the new handoff token."""
    from ouroboros import agent, agent_task_pipeline as pipeline
    from supervisor import conversation_lane, events, queue_publication
    from tests._post_task_synthesis import _stubbed_stages
    from tests._task_done_host import task_done_host
    from tests.test_retry_ending import _retry

    root, stages, pushed = qenv.drive, [], []
    monkeypatch.setattr("ouroboros.config.DATA_DIR", root)
    monkeypatch.setattr(qenv.workers, "DRIVE_ROOT", root)
    monkeypatch.setattr(qenv.workers, "RUNNING", qenv.q.RUNNING)
    monkeypatch.setattr(queue_publication, "mark_dirty_locked", lambda *_: None)
    monkeypatch.setattr(events, "_checkpoint_coop_roots_on_root_done", lambda *_: None)
    monkeypatch.setattr(pipeline, "in_worker_process", lambda: True)
    _stubbed_stages(monkeypatch, stages)
    env, _, first, prior = _retry(root, direct_start=0)
    tid = first["id"]
    slot = SimpleNamespace(wid=3, in_q=_CaptureQueue(), proc=SimpleNamespace(pid=0, is_alive=lambda: False))
    qenv.workers.WORKERS[3] = slot
    with qenv.q._queue_lock:
        meta = conversation_lane.readmit_after_crash({**first, "_attempt": 2, "_worker_crashes": 1}, {})
        meta.pop("_unpublished")
        assert conversation_lane.hand_to_carrier(meta, slot)
    packet, = slot.in_q.events
    assert "_phase_generation" not in meta["task"] and packet["_phase_generation"] == meta["phase_generation"]

    def refuse_start(*args, **kwargs):
        raise OSError("start unavailable")

    with monkeypatch.context() as fault:
        fault.setattr(agent, "write_task_result", refuse_start)
        agent._persist_early_origin_stub(root, packet)
        actor = SimpleNamespace(env=env, _task_started_ts=1700000100)
        assert not agent.OuroborosAgent._persist_running_record(actor, packet)
    assert load_task_result(root, tid, strict=True) == prior
    assert (prior["status"], prior["task_attempt"], prior["execution_owner"]["task_attempt"]) == ("interrupted", 0, 0)
    job = dict(worker=slot, worker_id=3, task_id=tid, task=dict(meta["task"]), meta=meta, attempt=2,
               drive_root=str(root), exitcode=1)
    host, frames = local_answer_host(root, monkeypatch)
    ctx = task_done_host(root, [], pushed)
    ctx.RUNNING, ctx.WORKERS, ctx.EVENT_Q = qenv.q.RUNNING, qenv.workers.WORKERS, host.EVENT_Q

    def consume(done, status):
        assert slot.busy_task_id == tid and ctx.RUNNING[tid] is meta
        events._handle_task_done({**done, "worker_id": slot.wid}, ctx)
        assert slot.busy_task_id is None and tid not in ctx.RUNNING and not qenv.q.PENDING
        assert [e["status"] for e in pushed if e["type"] == "task_done"] == [status]

    return SimpleNamespace(env=env, task=packet, tid=tid, root=root, job=job, stages=stages, host=host,
                           frames=frames, consume=consume)


@pytest.mark.parametrize("fault", ["rollback", "lost_ack", "winner", "hold"])
def test_registered_retry_repeats_only_a_rolled_back_store(retry_turn, monkeypatch, fault):
    from ouroboros import agent_task_pipeline as pipeline, store
    from supervisor import events_chat_delivery
    from tests.test_retry_ending import _emit

    turn, writes = retry_turn, []

    def write(root, tid, status, **fields):
        assert td.terminal_answer_receipts(root, tid)["state"] == "owed"
        writes.append(fields["ts"])
        if len(writes) == 1:
            if fault == "lost_ack":
                write_task_result(root, tid, status, **fields)
                raise store.StoreBusy("ack lost", reason="contention")
            decide = fields["_last_word"]

            def rollback(txn, current, document):
                assert decide(txn, current, document) is not None
                raise store.StoreBusy("roll back after the decision", reason="contention")

            fields["_last_word"] = rollback
        elif fault == "winner":
            write_task_result(root, tid, "failed", result="Other ending", reason_code="worker_crash",
                              task_attempt=2, execution_owner=turn.task["_execution_owner"])
        elif fault == "hold":
            write_task_result(root, tid, "interrupted", _owner_hold={"reason": "owner"})
        return write_task_result(root, tid, status, **fields)

    monkeypatch.setattr(pipeline, "write_task_result", write)
    text, live, buffered = _emit(turn.env, turn.task)
    assert len(writes) == (1 if fault == "lost_ack" else 2) and len(set(writes)) == 1
    assert turn.stages == (["facts", "memory_fallback_draft", "promotion"] if fault == "rollback" else [])
    done, = [e for e in buffered if e["type"] == "task_done"]
    status = {"winner": "failed", "hold": "interrupted"}.get(fault, "completed")
    row = load_task_result(turn.root, turn.tid, strict=True)
    assert row["status"] == done["status"] == status
    if fault == "hold":
        assert row["_owner_hold"] and row["task_attempt"] == 0
    else:
        assert row["task_attempt"] == 2 and row["result"] == ("Other ending" if fault == "winner" else text)
    sent, = [e for e in live if e["type"] == "send_message"]
    copy, = [e for e in buffered if e["type"] == "send_message"]
    assert sent["delivery_id"] == copy["delivery_id"] and sent["task_attempt"] == copy["task_attempt"] == 2
    for event in (sent, copy):
        events_chat_delivery._handle_send_message(event, turn.host)
    assert [f["content"] for f in turn.frames
            if f.get("delivery_id") == sent["delivery_id"] and f["type"] == "chat"] == [text]
    turn.consume(done, status)


@pytest.mark.parametrize("when", ["before", "after", "unconfirmed", "deadline"])
def test_dead_retry_adopts_the_dispatched_attempt_and_its_receipt(retry_turn, qenv, monkeypatch, when):
    from ouroboros import agent_task_pipeline as pipeline, store
    from ouroboros.project_dialogue import completion_status_label
    from ouroboros.terminal_projection import current_answer_delivery
    from ouroboros.terminal_time import terminal_time_fact
    from ouroboros.working_checkpoint import RegisteredAnswerPending
    from supervisor import events_chat_delivery, task_reaper, worker_chat_lane, worker_health

    t = retry_turn
    if when == "unconfirmed":
        writes, live, buffered = [], _CaptureQueue(), []

        def unknown(*args, **kwargs):
            writes.append(True)
            error = store.StoreBusy("unconfirmed", reason="contention")
            error.rollback_confirmed = False
            raise error

        monkeypatch.setattr(pipeline, "write_task_result", unknown)
        with pytest.raises(RegisteredAnswerPending) as pending:
            pipeline.emit_task_results(t.env, None, None, buffered, t.task, "The answer", {"terminal_origin": "model_final"},
                                       {"tool_calls": []}, 0.0, t.root / "logs", event_queue=live)
        assert worker_chat_lane.conversation_exception_terminal(
            SimpleNamespace(env=t.env), t.task, pending.value, live, t.root) is None
        assert writes == [True] and not t.stages and all(e["type"] != "task_done" for e in buffered)
        assert load_task_result(t.root, t.tid, strict=True)["status"] == "interrupted"
        event, = [e for e in live.events if e["type"] == "send_message"]
    else:
        event = _register(t.root, t.tid, "owed", attempt=2)
    if when == "before":
        events_chat_delivery._handle_send_message(event, t.host)
    if when == "deadline":
        monkeypatch.setattr(task_reaper, "_kill_and_confirm_worker_dead", lambda *_: True)
        monkeypatch.setattr(task_reaper, "_respawn_after_reap", lambda *a, **kw: None)
        monkeypatch.setattr(qenv.workers, "_reconcile_confirmed_dead_review_owner", lambda *_: None)
        monkeypatch.setattr(worker_health, "_retire_dead_model_consumers", lambda *_: None)
        monkeypatch.setattr("ouroboros.tools.services.archive_task_service_logs", lambda *_: None)
        monkeypatch.setattr("supervisor.cancel_publication._audit_delegated_runs_on_kill", lambda *a, **kw: {})
        task_reaper.reap_timed_out_task(dict(t.job, proc=t.job["worker"].proc, task_type="task",
                                             terminal_reason="deadline", deadline_reached=True))
    else:
        worker_health._recover_crashed_task_without_terminal(t.job, qenv.q)
    done = t.host.EVENT_Q.get_nowait()
    assert done["type"] == "task_done"
    if when != "before":
        events_chat_delivery._handle_send_message(event, t.host)
    t.consume(done, "failed")
    row = load_task_result(t.root, t.tid, strict=True)
    assert (row["result"], row["reason_code"], row["task_attempt"]) == (event["text"], "finalization_incomplete", 2)
    assert row["execution_owner"] == t.job["task"]["_execution_owner"] and not row.get("started_at")
    assert terminal_time_fact(row)["source"] == "unknown" and row["finalization_recovery"]["delivery_bound"]
    assert current_answer_delivery(t.root, row) == {"state": "delivered"} and completion_status_label(row, {}) == "Done"
    sent = [f["content"] for f in t.frames if f["type"] == "chat" and f.get("delivery_id") == event["delivery_id"]]
    assert sent == [event["text"]]


@pytest.mark.parametrize("race", ["no_handoff", "wrong_drive", "redispatch", "failed"])
def test_adoption_needs_the_handoff_and_rechecks_the_winner_in_the_write(retry_turn, monkeypatch, race):
    from ouroboros import task_results
    from ouroboros.working_checkpoint import RegisteredAnswerPending, adopt_registered_answer

    t = retry_turn
    _register(t.root, t.tid, "owed", attempt=2)
    task = dict(t.task)
    if race == "no_handoff":
        task.pop("_phase_generation")
    if race == "wrong_drive":
        task["_execution_owner"] = {**task["_execution_owner"], "data_root": str(t.root / "other")}
    at_write = []

    def write(root, tid, status, **fields):
        if race == "redispatch":
            write_task_result(root, tid, "interrupted", admitted_dispatch_attempt=3)
        if race == "failed":
            write_task_result(root, tid, "failed", result="The winner", reason_code="other")
        at_write.append(load_task_result(root, tid, strict=True))
        return write_task_result(root, tid, status, **fields)

    monkeypatch.setattr(task_results, "write_task_result", write)
    if race == "failed":
        assert adopt_registered_answer(t.root, task, t.tid, attempt=2, cause="worker_crash") == at_write[0]
    else:
        with pytest.raises(RegisteredAnswerPending):
            adopt_registered_answer(t.root, task, t.tid, attempt=2, cause="worker_crash")
    assert [load_task_result(t.root, t.tid, strict=True)] == at_write


@pytest.mark.parametrize("refused", ["write", "read", "every read"])
def test_a_refused_finalization_write_keeps_the_job_for_the_next_health_tick(qenv, monkeypatch, refused):
    """A registered answer with a store that refuses the write, or a registry that does not open just then: no retry, no
    silent drop, and no ending for a work whose answer nobody could look up. The next look decides, by one read of the
    registry. One that stays shut past the wait ends the work as an unreadable one: its slot and its person are free."""
    from pathlib import Path

    from supervisor import task_reaper, worker_health as health, workers

    tid = "store-refuses"
    task = _task(tid)
    write_task_result(qenv.drive, tid, "running", result="working", task_attempt=1)
    _register(qenv.drive, tid, "owed")
    monkeypatch.setattr(workers, "DRIVE_ROOT", qenv.drive)
    monkeypatch.setattr(workers, "reconstruct_task_cost",
                        lambda *_a, **_k: {"cost_accounting_status": "unavailable", "cost_final": False})
    monkeypatch.setattr(health, "_dead_job_is_current", lambda job: True)
    monkeypatch.setattr(health, "_complete_exact_budget_pause_after_death", lambda *_a, **_k: (False, False))
    monkeypatch.setattr(qenv.q, "enqueue_task",
                        lambda *_a, **_k: pytest.fail("the original prompt must not be requeued"))

    def refuse(*_args, **_kwargs):
        raise OSError("store unavailable")

    monkeypatch.setattr(task_reaper, "_finish_self_finalized_task", lambda *_a, **_k: None)
    registry, real = qenv.drive / "state" / "terminal_deliveries.json", Path.read_text
    worker = SimpleNamespace(proc=SimpleNamespace(pid=4321, is_alive=lambda: False), active_capacity=True)
    job = {"worker": worker, "task_id": tid, "task": task, "meta": {"task": task, "attempt": 1},
           "worker_id": 0, "exitcode": 1, "drive_root": str(qenv.drive)}
    opens = []  # how many more reads of the registry the system allows

    def read_text(self, *args, **kwargs):
        if self == registry:
            opens.pop() if opens else refuse()
        return real(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        if refused == "write":
            patch.setattr("ouroboros.task_results.write_task_result", refuse)
        else:
            patch.setattr(Path, "read_text", read_text)
        with pytest.raises(task_reaper.TerminalFileRecoveryPending):
            health._recover_crashed_task_without_terminal(job, qenv.q)
        assert load_task_result(qenv.drive, tid)["status"] == "running"
        if refused == "read":
            opens.append("once")
            health._recover_crashed_task_without_terminal(job, qenv.q)
        elif refused == "every read":
            job["_outbox_retry_until"] = 0.0  # the wait has passed
            health._recover_crashed_task_without_terminal(job, qenv.q)
    if refused == "write":
        health._recover_crashed_task_without_terminal(job, qenv.q)
    stored = load_task_result(qenv.drive, tid)
    assert (stored["status"], stored["finalization_recovery"]["answer"]) == (
        "failed", "unreadable" if refused == "every read" else "owed")


@pytest.mark.parametrize("refused", [1, 2, "every", "another row"])
def test_a_restarts_stop_finds_the_answer_a_direct_turn_owes_by_one_read_asked_again(qenv, monkeypatch, refused):
    """The turn had spoken and only its result was not saved. One refused look wrote "stopped" beside the answer owed;
    a refused second look put a notice in the words' place. Another owed row that lost its contents hides no answer."""
    from ouroboros import cancel_intents, terminal_outbox
    from supervisor import cancel_publication

    tid = "spoke-before-the-stop"
    write_task_result(qenv.drive, tid, "running", task_attempt=1, execution_owner={"kind": "direct"}, chat_id=1, result="draft")
    evt = _register(qenv.drive, tid, "owed")
    cancel_intents.request_cancel(qenv.drive, tid, reason="server_shutdown", source="snapshot_restore")
    bus = _CaptureQueue()
    monkeypatch.setattr(qenv.workers, "get_event_q", lambda **_kw: bus)
    monkeypatch.setattr(qenv.workers, "DRIVE_ROOT", qenv.drive)
    looks, real = [], terminal_outbox._read_registry
    if refused == "another row":
        path = qenv.drive / "state" / "terminal_deliveries.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        saved["pending"][f"cancel:{tid}:earlier"] = None
        path.write_text(json.dumps(saved), encoding="utf-8")

    def read_registry(root):
        looks.append(root)
        if refused in (len(looks), "every"):
            raise PermissionError(13, "refused just now")
        return real(root)

    with monkeypatch.context() as patch:
        for owner in (terminal_outbox, td):
            patch.setattr(owner, "_read_registry", read_registry)
        first = qenv.tl.cancel_task_custody(tid)
        if refused in (1, "every"):
            assert first == qenv.q.CANCEL_FAILED and load_task_result(qenv.drive, tid)["status"] == "running"
            assert cancel_intents.active_intent(qenv.drive, tid), "the Stop waits for its next look"
            if refused == "every":  # and not for ever
                cancel_publication._OUTBOX_WAITS[tid]["_outbox_retry_until"] = 0.0
            qenv.tl.cancel_task_custody(tid)
    stored = load_task_result(qenv.drive, tid)
    assert not cancel_publication._OUTBOX_WAITS
    if refused == "every":
        assert stored["status"] == "cancelled"
    else:
        assert (stored["status"], stored["result"]) == ("failed", evt["text"])
        assert [row["delivery_id"] for row in td.pending_deliveries(qenv.drive)] == [evt["delivery_id"]]


def test_a_crashed_works_saved_rounds_wait_for_an_outbox_that_was_not_read(tmp_path, monkeypatch):
    """Whether its answer is owed is unknown then: "nothing to continue" would start the hours again from the request."""
    from pathlib import Path

    from ouroboros.working_checkpoint import checkpoint_path, prepare_recovery

    write_task_result(tmp_path, "crashed", "running", chat_id=1, task_attempt=1)
    checkpoint_path(tmp_path, "crashed", 1, create=True).write_text(json.dumps({
        "task_id": "crashed", "task_attempt": 1,
        "working": {"boundary": "post_batch", "seq": 7, "saved_at": "2026-12-24T10:00:00Z"}}), encoding="utf-8")
    assert td.register_pending_delivery(tmp_path, _event("another-work"))
    registry, real = tmp_path / "state" / "terminal_deliveries.json", Path.read_text
    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", lambda self, *a, **k: (_ for _ in ()).throw(OSError("injected"))
                      if self == registry else real(self, *a, **k))
        with pytest.raises(OSError):  # supervisor.worker_health keeps the job for its next look
            prepare_recovery(tmp_path, "crashed", from_attempt=1, cause="worker_crash")
    assert prepare_recovery(tmp_path, "crashed", from_attempt=1, cause="worker_crash")["seq"] == 7


def test_registered_answer_reads_the_outbox_never_the_result_prose(tmp_path):
    from ouroboros.working_checkpoint import registered_answer

    tid = "custody-read"
    write_task_result(tmp_path, tid, "running", result="prose the host must not adopt")
    assert registered_answer(tmp_path, tid) == {}
    evt = {**_event(tid, "owed bytes"), "task_attempt": 1}
    assert td.register_pending_delivery(tmp_path, evt)
    assert registered_answer(tmp_path, tid) == {"basis": "owed", "text": "owed bytes", "delivery_id": evt["delivery_id"],
                                                "terminal_origin": "model_final"}
    assert td.register_delivery(tmp_path, evt["delivery_id"], emitted={**evt, "resolved_chat_id": 1})
    assert registered_answer(tmp_path, tid) == {"basis": "delivered", "text": "owed bytes",
                                                "delivery_id": evt["delivery_id"], "terminal_origin": "model_final"}
    # A legacy delivered id proves no bytes; it still refuses regeneration.
    legacy = td.delivery_id_for(tid, "legacy")
    assert td.register_delivery(tmp_path, legacy)
    registry = tmp_path / "state" / "terminal_deliveries.json"
    data = json.loads(registry.read_text(encoding="utf-8"))
    data["receipts"].pop(evt["delivery_id"])
    data["answer_bindings"].pop(evt["delivery_id"])
    registry.write_text(json.dumps(data), encoding="utf-8")
    assert registered_answer(tmp_path, tid)["basis"] == "delivered"
    assert registered_answer(tmp_path, tid)["text"] == ""


@pytest.mark.parametrize("state", ["owed", "delivered", "none"])
@pytest.mark.parametrize("physical_attempt", [0, 1])
def test_a_final_timeout_without_retry_also_finalizes_a_registered_answer(qenv, monkeypatch, state, physical_attempt):
    """A hard deadline or ceiling adopts the held answer; without a registered answer the
    ordinary timeout row and salvage still happen. Either way the dead attempt's consumers retire,
    its controls reset, and nothing is queued after it."""
    from supervisor import task_reaper as reaper, worker_health, workers

    from ouroboros.task_status import execution_owner_record

    tid = "answer-at-deadline"
    task = {**_task(tid), "_attempt": 1}
    if physical_attempt == 0:
        task["_is_direct_chat"] = True
        task["_execution_owner"] = execution_owner_record(qenv.drive, {**task, "_attempt": 0}, "direct")
    write_task_result(qenv.drive, tid, "running", result="working", task_attempt=physical_attempt,
                      **({"execution_owner": task["_execution_owner"], "_is_direct_chat": True}
                         if physical_attempt == 0 else {}))
    if state != "none":
        evt = {**_event(tid, "complete authored answer"), "task_attempt": physical_attempt}
        assert td.register_pending_delivery(qenv.drive, evt)
        if state == "delivered":
            assert td.register_delivery(qenv.drive, evt["delivery_id"], emitted={**evt, "resolved_chat_id": 1})
    monkeypatch.setattr(reaper, "_kill_and_confirm_worker_dead", lambda *a: True)
    monkeypatch.setattr(workers, "_reconcile_confirmed_dead_review_owner", lambda *a: None)
    retired, reset = [], []
    monkeypatch.setattr(worker_health, "_retire_dead_model_consumers", lambda job: retired.append(job["task_id"]))
    monkeypatch.setattr("ouroboros.tools.services.archive_task_service_logs", lambda *a: None)
    monkeypatch.setattr("supervisor.cancel_publication._audit_delegated_runs_on_kill", lambda *a, **k: {})
    monkeypatch.setattr(qenv.q, "reconstruct_task_cost", lambda *a, **k: {})
    monkeypatch.setattr("ouroboros.owner_hurry.retry_reset",
                        lambda _drive, _root, task_id, **_k: reset.append(task_id))
    monkeypatch.setattr(reaper, "send_with_budget", lambda *a, **k: None)
    salvage, finished = [], []
    monkeypatch.setattr(reaper, "_deliver_reap_salvage", lambda *a, **kw: salvage.append((a, kw)))
    monkeypatch.setattr(reaper, "_emit_reap_task_done", lambda *a, **k: None)
    monkeypatch.setattr(reaper, "_finish_self_finalized_task", lambda *a, **k: finished.append(a[5]))
    reaper.reap_timed_out_task({"worker_id": 0, "worker": None, "proc": SimpleNamespace(pid=0),
                                "drive_root": str(qenv.drive), "task_id": tid, "task": task, "task_type": "task",
                                "attempt": 1, "terminal_reason": "hard_deadline", "runtime_sec": 300,
                                "deadline_reached": True})
    stored = load_task_result(qenv.drive, tid)
    assert retired == reset == [tid] and qenv.q.PENDING == [], "no successor follows a hard bound"
    if state == "none":
        assert stored["reason_code"] == "hard_deadline" and len(salvage) == 1 and finished == []
    else:
        assert (stored["result"], stored["reason_code"]) == ("complete authored answer", "finalization_incomplete")
        assert stored["finalization_recovery"]["attempt"] == physical_attempt
        assert salvage == [] and finished == ["failed"], "published as a terminal, never a second salvage message"


@pytest.mark.parametrize(("origin", "answer_state"), [("host_notice", "owed"), ("host_salvage", "delivered")])
def test_recovery_keeps_the_host_terminal_provenance(tmp_path, answer_state, origin):
    """A host-written final (provider-failure notice or salvage receipt) stays host-authored after
    recovery; a salvage receipt yields the full preserved bytes and their path, as a store would."""
    from ouroboros.task_finalization import prepare_terminal_send_event, register_final_answer_owed
    from ouroboros.working_checkpoint import adopt_registered_answer

    tid = "host-authored-terminal"
    task = {**_task(tid), "chat_id": 1}
    text = "The provider is unavailable; here is the preserved intermediate work."
    write_task_result(tmp_path, tid, "running", result="working", task_attempt=1)
    usage = {"terminal_origin": origin}
    event = prepare_terminal_send_event(tmp_path, task, text, usage,
                                        {"type": "send_message", "task_id": tid, "chat_id": 1, "text": text},
                                        presence=False)
    assert event["terminal_origin"] == origin and event["role"] == "system"
    assert register_final_answer_owed(task, event, env_drive_root=tmp_path) == "registered"
    if answer_state == "delivered":
        assert td.register_delivery(tmp_path, event["delivery_id"], emitted=event)
    stored = adopt_registered_answer(tmp_path, task, tid, attempt=1, cause="worker_crash")
    assert stored["terminal_origin"] == origin, "host text is never relabelled as the model's final"
    if origin == "host_salvage":
        assert stored["result"] == text and stored["terminal_salvage_path"] == usage["terminal_salvage_path"]
    else:
        assert stored["result"] == event["text"] and "terminal_salvage_path" not in stored


def test_an_unstamped_legacy_answer_claims_no_origin(tmp_path):
    from ouroboros.working_checkpoint import adopt_registered_answer

    tid = "legacy-final"
    write_task_result(tmp_path, tid, "running", result="working", task_attempt=1)
    legacy = {"type": "send_message", "task_id": tid, "chat_id": 1, "text": "old bytes",
              "delivery_id": td.delivery_id_for(tid, "old bytes")}
    assert td.register_pending_delivery(tmp_path, legacy)
    stored = adopt_registered_answer(tmp_path, _task(tid), tid, attempt=1, cause="worker_crash")
    assert stored["result"] == "old bytes" and "terminal_origin" not in stored


def test_an_earlier_attempts_registered_words_cannot_become_this_attempts_answer(tmp_path):
    from ouroboros.terminal_projection import current_answer_delivery
    from ouroboros.working_checkpoint import adopt_registered_answer, final_answer_registered

    tid = "earlier-attempt"
    write_task_result(tmp_path, tid, "running", result="working", chat_id=1, task_attempt=2,
                      terminal_origin="model_final")  # a carried field is no proof of the newly selected text
    event = _register(tmp_path, tid, "delivered", attempt=1)
    stored = adopt_registered_answer(tmp_path, {**_task(tid), "_attempt": 2}, tid, attempt=2, cause="worker_crash")
    assert stored["result"] == stored["terminal_host_notice"] and not stored.get("terminal_origin")
    assert "chat_id" not in stored["finalization_recovery"] and not stored["finalization_recovery"]["delivery_bound"]
    assert current_answer_delivery(tmp_path, stored) == {"state": "unknown"}
    assert final_answer_registered(tmp_path, tid)  # dedup does not require adopting the receipt's words
    (receipt,) = td.terminal_answer_receipts(tmp_path, tid)["delivered"]
    assert receipt["delivery_id"] == event["delivery_id"] and receipt["task_attempt"] == 1


@pytest.mark.parametrize("answer_state,copy", [
    ("owed", "current"), ("owed", "legacy"), ("delivered", "current"), ("delivered", "legacy"),
    ("exhausted", "current"), ("owed", "current_mismatch"), ("owed", "legacy_mismatch"),
    ("owed", "current_mismatch_with_matching_legacy"),
])
def test_a_timeout_keeps_the_registered_host_salvage_not_a_later_intermediate(qenv, monkeypatch, answer_state, copy):
    """Adopt the draft matching the registered receipt, never a later response, without consulting history."""
    from pathlib import Path

    from ouroboros import observability
    from ouroboros.task_finalization import prepare_terminal_send_event, register_final_answer_owed
    from supervisor import task_reaper as reaper, worker_health, workers
    from tests.test_delivery_forced_finalization import _forced_test_context

    loop, registry, ctx, trace = _forced_test_context(qenv.drive)
    tid = "parent1"
    task = {**_task(tid), "_attempt": 1}
    answer = "Complete useful answer retained before the provider failed."
    loop._replace_delivery_candidate(registry, ctx, trace, answer, control="replace")
    registry._ctx._owner_directives = [{"content": "Late answer constraint"}]
    latest = "I will revise the answer after checking the new constraint.\n" + "Intermediate notes. " * 400
    observability.persist_call(qenv.drive, task_id=tid, call_id="llm_2_response",
                               call_type="llm_response", payload={"message": {"content": latest}})
    monkeypatch.setattr(loop, "call_llm_with_retry", lambda *a, **k: (None, 0.0))
    text, usage, _ = loop._handle_provider_unavailable(ctx)
    assert text == answer and usage["terminal_origin"] == "host_salvage"
    write_task_result(qenv.drive, tid, "running", result="working", task_attempt=1,
                      terminal_salvage_path="earlier-answer.txt")  # merge must not carry forward an unverified pointer
    event = prepare_terminal_send_event(qenv.drive, task, text, usage,
                                        {"type": "send_message", "task_id": tid, "chat_id": 1, "text": text},
                                        presence=False)
    assert event["text"] != answer and event["delivery_id"] == td.delivery_id_for(tid, answer)
    assert register_final_answer_owed(task, event, env_drive_root=qenv.drive) == "registered"
    if answer_state == "delivered":
        assert td.register_delivery(qenv.drive, event["delivery_id"], emitted=event)
    if answer_state == "exhausted":
        with monkeypatch.context() as worker:
            worker.setattr("ouroboros.utils.in_worker_process", lambda: True)
            td._retire_exhausted(qenv.drive, [event])
        [exhausted] = td.terminal_answer_receipts(qenv.drive, tid)["exhausted"]
        assert Path(exhausted["preserved_path"]).read_bytes() == event["text"].encode("utf-8")
    current = Path(usage["terminal_salvage_path"])
    legacy = current.with_name(f"{tid}.txt")
    wrong_copy = copy in {"current_mismatch", "legacy_mismatch", "current_mismatch_with_matching_legacy"}
    kept = current.rename(legacy) if "legacy" in copy else current
    if wrong_copy:
        wrong_path = legacy if copy == "legacy_mismatch" else current
        wrong_path.write_bytes(latest.strip().encode("utf-8"))
        if wrong_path == kept:
            kept = None
    history_reads = []
    read_history = observability.latest_llm_response_text
    assert read_history(qenv.drive, tid) == latest.strip()  # this really is the newest response

    def watch_history(root, task_id):
        history_reads.append(task_id)
        return read_history(root, task_id)

    monkeypatch.setattr(observability, "latest_llm_response_text", watch_history)
    monkeypatch.setattr(reaper, "_kill_and_confirm_worker_dead", lambda *a: True)
    monkeypatch.setattr(workers, "_reconcile_confirmed_dead_review_owner", lambda *a: None)
    monkeypatch.setattr(worker_health, "_retire_dead_model_consumers", lambda *a, **k: None)
    monkeypatch.setattr("ouroboros.tools.services.archive_task_service_logs", lambda *a: None)
    monkeypatch.setattr("supervisor.cancel_publication._audit_delegated_runs_on_kill", lambda *a, **k: {})
    monkeypatch.setattr(qenv.q, "reconstruct_task_cost", lambda *a, **k: {})
    monkeypatch.setattr("ouroboros.owner_hurry.retry_reset", lambda *a, **k: None)
    monkeypatch.setattr(reaper, "send_with_budget", lambda *a, **k: None)
    monkeypatch.setattr(reaper, "_deliver_reap_salvage", lambda *a: pytest.fail("no second salvage"))
    monkeypatch.setattr(reaper, "_emit_reap_task_done", lambda *a, **k: None)
    monkeypatch.setattr(reaper, "_finish_self_finalized_task", lambda *a, **k: None)
    reaper.reap_timed_out_task({"worker_id": 0, "worker": None, "proc": SimpleNamespace(pid=0),
                                "drive_root": str(qenv.drive), "task_id": tid, "task": task, "task_type": "task",
                                "attempt": 1, "terminal_reason": "hard_deadline", "runtime_sec": 300,
                                "deadline_reached": True})
    stored = load_task_result(qenv.drive, tid)
    assert stored["terminal_origin"] == "host_salvage" and stored["reason_code"] == "finalization_incomplete"
    assert stored["finalization_recovery"]["delivery_id"] == event["delivery_id"]
    assert stored["finalization_recovery"]["answer"] == answer_state
    if kept is None:
        assert stored["result"] == event["text"] and not stored.get("terminal_salvage_path")
    else:
        assert stored["result"] == answer and stored["terminal_salvage_path"] == str(kept)
        assert kept.read_bytes() == answer.encode("utf-8")
    assert not history_reads and qenv.q.PENDING == []


@pytest.mark.parametrize("attempt", [0, 2])
@pytest.mark.parametrize("room", ["main", "project"])
@pytest.mark.parametrize("send_when", ["before_adoption", "after_adoption", "still_owed"])
def test_an_adopted_answer_reads_by_its_delivery_on_every_surface_of_its_row(qenv, monkeypatch, attempt, room, send_when):
    """Use the real sender/ack and a local receiver. History and the card describe the current ending; the fault stays."""
    import asyncio

    from ouroboros.gateway.history import make_chat_history_endpoint
    from ouroboros.gateway.state import _task_activity_facts
    from ouroboros.project_dialogue import completion_status_label, outcome_phase
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.terminal_projection import _project_row, current_answer_delivery, settle_terminal_projection
    from ouroboros.tools.control_task_results import _get_task_result
    from ouroboros.working_checkpoint import adopt_registered_answer
    from supervisor import events
    from supervisor import events_chat_delivery as sender

    tid = "cut-after-answer"
    chat = 1
    saved = {}
    if room == "project":
        project = create_project(qenv.drive, "recovered-answer", name="Recovered answer")
        chat = project["chat_id"]
        saved["project_id"] = project["id"]
        bind_task_to_project(qenv.drive, tid, project["id"], chat, origin={"absent": "system"})
    event = {**_event(tid, "Ответ тестового автора."), "chat_id": chat, "task_attempt": attempt}
    task = {**_task(tid), "_attempt": attempt, "chat_id": chat, **saved}
    write_task_result(qenv.drive, tid, "running", chat_id=chat, result="working", task_attempt=attempt, **saved)
    assert td.register_pending_delivery(qenv.drive, event)
    host, sent = local_answer_host(qenv.drive, monkeypatch)
    queue = host.EVENT_Q
    host.send_with_budget(chat, "Working", task_id=tid, is_progress=True, progress_meta={"task_attempt": attempt})
    if send_when == "before_adoption":
        sender._handle_send_message(event, host)
    adopted = adopt_registered_answer(qenv.drive, task, tid, attempt=attempt, cause="app_stop")
    snapshot = "delivered" if send_when == "before_adoption" else "owed"
    if send_when != "before_adoption":
        assert completion_status_label(adopted, {}) == "Stopped" and not adopted["finalization_recovery"]["delivery_bound"]
        assert outcome_phase(_task_activity_facts(qenv.drive, tid)["display"], {}) == "cancelled"
    if send_when == "after_adoption":
        settle_terminal_projection(qenv.drive, tid, task=task, event_queue=queue)  # delivery owns the re-entry
        sender._handle_send_message(event, host)
    delivered = send_when != "still_owed"
    if delivered:
        sender._handle_send_message(event, host)  # same buffered event, no second send
        if send_when == "before_adoption":
            settle_terminal_projection(qenv.drive, tid, task=task, event_queue=queue)
        if room == "project":  # the Main portal is a separate row, not a second send of the answer
            sender._handle_send_message(queue.get_nowait(), host)
    answer_frames = [frame for frame in sent if frame.get("type") == "chat" and frame.get("content") == event["text"]]
    assert len(answer_frames) == int(delivered)
    word = "Done" if delivered else "Stopped"
    stored = load_task_result(qenv.drive, tid)
    recovery = stored["finalization_recovery"]
    assert (stored["status"], stored["reason_code"], stored["terminal_origin"], stored["result"]) == (
        "failed", "finalization_incomplete", "model_final", event["text"])
    assert stored["outcome_axes"]["execution"]["status"] == "infra_failed"
    assert stored["terminal_host_notice"] == adopted["terminal_host_notice"]
    assert recovery == {"cause": "app_stop", "answer": snapshot, "delivery_id": event["delivery_id"],
                        "attempt": attempt, "delivery_bound": delivered, **({"chat_id": chat} if delivered else {})}
    if delivered:
        # The bounded transport cache can forget a send; the adopted authority keeps this already-bound fact.
        (sent_answer,) = td.terminal_answer_receipts(qenv.drive, tid)["delivered"]
        assert sent_answer["chat_id"] == sent_answer["resolved_chat_id"] == chat
        assert current_answer_delivery(qenv.drive, stored, receipts={"registry": "unreadable"}) == {"state": "delivered"}
    assert completion_status_label(stored, {}) == word
    row = _project_row(tid, stored, {}, {})
    assert row["text"].startswith(f"{word}. Root task {tid}.") and row["finalization_recovery"] == recovery
    assert ("The answer was delivered." in row["text"]) is delivered

    def history(room_id):
        response = asyncio.run(make_chat_history_endpoint(qenv.drive)(
            SimpleNamespace(query_params={"limit": "10", "chat_id": str(room_id)})))
        return [item for item in json.loads(response.body)["messages"] if item.get("task_id") == tid]

    rows = history(chat)
    shown = next((item for item in rows if item.get("system_type") == "task_summary"
                  or not delivered and item.get("is_progress")), {})
    assert shown, [(item.get("system_type"), item.get("role"), item.get("outcome_phase")) for item in rows]
    assert (shown["finalization_recovery"], shown["terminal_origin"]) == (recovery, "model_final")
    # settled_card.js prefers the current outcome, then the publication's own phase; Main's compact
    # summary does not generally copy the latter to the top level, unlike Project's open summary.
    phase = (shown.get("current_outcome", {}).get("outcome_phase") or
             shown.get("historical_terminal", {}).get("phase") or shown.get("outcome_phase"))
    assert phase == ("done" if delivered else "cancelled")
    if delivered and room == "project":
        portal = next(item for item in history(1) if item.get("system_type") == "project_completion_summary")
        assert portal["completion_notice"]["phase"] == "done" and "The answer was delivered." in portal["text"]

    census = _task_activity_facts(qenv.drive, tid)["display"]  # Activity folds the same record
    assert (census["finalization_recovery"], census["terminal_origin"]) == (recovery, "model_final")
    assert outcome_phase(census, {}) == phase

    published: list = []
    monkeypatch.setattr(events, "_finish_task_done_dispatch", lambda *_a, **kw: published.append(kw["task_done_event"]))
    events._handle_task_done({"task_id": tid, "status": "failed"}, SimpleNamespace(DRIVE_ROOT=qenv.drive, RUNNING={}, WORKERS={}))
    assert (published[0]["finalization_recovery"], published[0]["terminal_origin"]) == (recovery, "model_final")
    read = _get_task_result(SimpleNamespace(drive_root=qenv.drive, task_metadata={}), tid)
    handoff = json.loads(read.split("[SUBTASK_OUTCOME]\n", 1)[1].split("\n[/SUBTASK_OUTCOME]", 1)[0])
    assert handoff["finalization_recovery"] == recovery and handoff["outcome_phase"] == phase
    assert handoff.get("stopped_by") == {"cancelled": "cut off, nobody stopped it"}.get(phase), "never a person's stop"

    if send_when == "after_adoption" and room == "project" and attempt == 2:
        from ouroboros import terminal_outbox
        from ouroboros.consciousness_observation_views import _answer_delivery

        def state(result, *, destination=chat, receipts=None, recorded=None):
            return current_answer_delivery(qenv.drive, result, recorded=recorded,
                                           receipts={} if receipts is None else receipts,
                                           destination_chat_id=destination).get("state")

        legacy = {key: value for key, value in recovery.items() if key != "chat_id"}
        for malformed in (str(chat), float(chat), True):
            damaged = {**stored, "finalization_recovery": {**legacy, "chat_id": malformed}}
            assert state(damaged, destination=1 if malformed is True else chat) != "delivered"
            assert state(damaged, destination=None) == "delivered"

        unaddressed = {**stored, "finalization_recovery": legacy}
        assert state(unaddressed, destination=None) == "delivered"
        stale = {"state": "delivered", "delivery_id": event["delivery_id"], "task_attempt": attempt}
        assert state(unaddressed, recorded=stale) != "delivered"
        short = td.terminal_answer_receipts(qenv.drive, tid)
        (receipt,) = short["delivered"]
        assert _answer_delivery(qenv.drive, unaddressed, chat) == "confirmed"
        assert state(unaddressed, receipts={**short, "delivered": [{**receipt, "terminal_origin": "host_salvage"}]}) != "delivered"

        other_chat = create_project(qenv.drive, "other-answer", name="Other answer")["chat_id"]
        other = {**_event("later-answer"), "chat_id": other_chat}
        monkeypatch.setattr(terminal_outbox, "_REGISTRY_CAP", 1)
        assert td.register_delivery(qenv.drive, other["delivery_id"], emitted=other, strict=True)
        registry = terminal_outbox._read_registry(qenv.drive)
        assert set(registry["receipts"]) == {other["delivery_id"]}
        assert event["delivery_id"] in registry["answer_bindings"]
        assert td.terminal_answer_receipts(qenv.drive, tid)["delivered"] == [receipt]
        assert _answer_delivery(qenv.drive, stored, chat) == "confirmed"
        assert _answer_delivery(qenv.drive, stored, other_chat) == "unknown"

        # The normal replay duty retires the pin once the result owns the proof; it sends no answer again.
        before = list(sent)
        assert td.replay_pending_deliveries(qenv.drive, event_queue=queue) == []
        assert event["delivery_id"] not in terminal_outbox._read_registry(qenv.drive).get("answer_bindings", {})
        assert td.terminal_answer_receipts(qenv.drive, tid)["state"] == "unknown"
        assert sent == before and queue.empty()

        stored = load_task_result(qenv.drive, tid)
        assert _answer_delivery(qenv.drive, stored, chat) == "confirmed"
        assert _answer_delivery(qenv.drive, stored, other_chat) == "unknown"
        assert _answer_delivery(qenv.drive, {**stored, "finalization_recovery": legacy}, chat) == "unknown"


@pytest.mark.parametrize("changed", [{"task_attempt": 1}, {"task_attempt": None}, {"task_attempt": True},
                                     pytest.param({"chat_id": "other-room"}, id="other-valid-room"),
                                     {"text": "different"}, {"terminal_origin": "host_salvage"},
                                     pytest.param({"resolved_chat_id": None}, id="no-send-time-room"),
                                     pytest.param({"resolved_chat_id": True}, id="boolean-send-time-room"),
                                     pytest.param({"resolved_chat_id": "1"}, id="string-send-time-room"),
                                     pytest.param({"chat_id": "1"}, id="legacy-string-chat")])
def test_a_receipt_for_another_subject_cannot_finish_the_recovered_answer(tmp_path, changed):
    from ouroboros.project_dialogue import outcome_phase
    from ouroboros.terminal_projection import current_answer_delivery, settle_terminal_projection
    from ouroboros.working_checkpoint import adopt_registered_answer

    tid = "different-answer"
    event = {**_event(tid), "task_attempt": 2}
    write_task_result(tmp_path, tid, "running", chat_id=1, task_attempt=2)
    assert td.register_pending_delivery(tmp_path, event)
    adopt_registered_answer(tmp_path, _task(tid), tid, attempt=2, cause="app_stop")
    if changed.get("chat_id") == "other-room":
        from ouroboros.projects_registry import create_project

        changed = {"chat_id": create_project(tmp_path, "wrong-answer-room")["chat_id"]}
        assert changed["chat_id"] > 1
    legacy_string = changed.get("chat_id") == "1"
    emitted = {**event, "resolved_chat_id": 1, **({} if legacy_string else changed)}
    assert td.register_delivery(tmp_path, event["delivery_id"], emitted=emitted)
    if legacy_string:
        # Current send capture stores an int; simulate an already malformed receipt on disk.
        registry = tmp_path / "state" / "terminal_deliveries.json"
        data = json.loads(registry.read_text(encoding="utf-8"))
        for index in ("receipts", "answer_bindings"):
            data[index][event["delivery_id"]]["chat_id"] = "1"
        registry.write_text(json.dumps(data), encoding="utf-8")
    (receipt,) = td.terminal_answer_receipts(tmp_path, tid)["delivered"]
    assert receipt["chat_id"] == changed.get("chat_id", 1)
    settle_terminal_projection(tmp_path, tid, prepare=False)
    stored = load_task_result(tmp_path, tid)
    assert stored["finalization_recovery"]["delivery_bound"] is False
    assert "chat_id" not in stored["finalization_recovery"]
    assert current_answer_delivery(tmp_path, stored).get("state") != "delivered"
    assert outcome_phase(stored, {}) == "cancelled"


@pytest.mark.parametrize(("attempt_fields", "expected_attempt"), [
    ({"task_attempt": 0}, 0),
    ({}, None),
    ({"task_attempt": True}, None),
    ({"task_outcome": {"task_attempt": 2}}, None),
], ids=["stored-zero", "legacy", "invalid-bool", "projection-only"])
def test_rebuilt_final_receipt_keeps_only_the_producing_attempt(qenv, monkeypatch, attempt_fields, expected_attempt):
    """Completion-wins keeps the stored final's attempt through the local send and its ack."""
    from collections import deque

    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.utils import append_jsonl
    from supervisor import events_chat_delivery as sender
    from supervisor import message_bus as bus
    from tests._cancel_intents_shared import DeliveryBus

    tid = "rebuilt-final"
    words = "The **stored** answer."
    project = create_project(qenv.drive, "rebuilt-final", name="Rebuilt final")
    chat = project["chat_id"]
    bind_task_to_project(qenv.drive, tid, project["id"], chat, origin={"absent": "system"})
    write_task_result(qenv.drive, tid, "completed", chat_id=chat, result=words,
                      terminal_origin="model_final", **attempt_fields)
    stored = load_task_result(qenv.drive, tid)
    newer = {**_task(tid), "_attempt": 2, "task_attempt": 2}

    queue, bridge, sent = DeliveryBus(), bus.LocalChatBridge({}), []
    bridge._broadcast_fn = sent.append
    monkeypatch.setattr("supervisor.workers.get_event_q", lambda *, create=True: queue)
    monkeypatch.setattr(bus, "DATA_DIR", qenv.drive)
    monkeypatch.setattr(bus, "get_bridge", lambda: bridge)
    monkeypatch.setattr(bus, "load_state", lambda: {"session_id": "qualification", "owner_id": 7})
    monkeypatch.setattr(bus, "publish_event", lambda *_a, **_k: None)
    monkeypatch.setattr(sender, "_DELIVERED_MESSAGE_IDS", deque(maxlen=256))
    host = SimpleNamespace(DRIVE_ROOT=qenv.drive, RUNNING={tid: {"task": newer}}, EVENT_Q=queue,
                           append_jsonl=append_jsonl, send_with_budget=bus.send_with_budget)

    assert td.deliver_completed_result(qenv.drive, newer, tid, stored, event_queue=queue)
    event = queue.get_nowait()
    did = td.delivery_id_for(tid, words)
    assert (event["type"], event["delivery_id"], event["task_id"], event["chat_id"]) == ("send_message", did, tid, chat)
    assert sender._handle_send_message(event, host)
    fact = td.terminal_answer_receipts(qenv.drive, tid)
    assert fact["state"] == "delivered" and not fact["owed"]
    (receipt,) = fact["delivered"]
    assert (receipt["delivery_id"], receipt["task_id"], receipt["chat_id"]) == (did, tid, chat)
    proof = json.loads(read_actor_source_bytes(qenv.drive, tid, receipt["source_ref"]))
    assert (proof["text"], proof["format"], proof["terminal_origin"]) == (words, "markdown", "model_final")
    for carrier in (event, receipt, proof):
        if expected_attempt is None:
            assert "task_attempt" not in carrier
        else:
            assert type(carrier["task_attempt"]) is int and carrier["task_attempt"] == expected_attempt
    assert sum(frame.get("type") == "chat" and frame.get("content") == words for frame in sent) == 1


def test_a_stored_adoption_is_never_replaced_by_the_timeout_report_when_its_binding_fails(qenv, monkeypatch):
    """The reaper adopts a delivered answer, then binding its receipt fails (the room rule cannot read the store).
    The stored answer stays the ending: no timeout row, salvage, stop notice or second terminal (Astra R1)."""
    from supervisor import task_reaper as reaper, worker_health, workers

    tid = "binding-fails-after-store"
    write_task_result(qenv.drive, tid, "running", result="working", task_attempt=1)
    event = {**_event(tid), "task_attempt": 1}
    assert td.register_pending_delivery(qenv.drive, event)
    assert td.register_delivery(qenv.drive, event["delivery_id"], emitted={**event, "resolved_chat_id": 1})

    def unreadable_room(*_args, **_kwargs):
        raise ValueError("project_source_unknown")

    monkeypatch.setattr("ouroboros.terminal_projection.bind_recovered_answer_delivery", unreadable_room)
    monkeypatch.setattr(reaper, "_kill_and_confirm_worker_dead", lambda *a: True)
    monkeypatch.setattr(workers, "_reconcile_confirmed_dead_review_owner", lambda *a: None)
    monkeypatch.setattr(worker_health, "_retire_dead_model_consumers", lambda *a, **k: None)
    monkeypatch.setattr("ouroboros.tools.services.archive_task_service_logs", lambda *a: None)
    monkeypatch.setattr("supervisor.cancel_publication._audit_delegated_runs_on_kill", lambda *a, **k: {})
    monkeypatch.setattr(qenv.q, "reconstruct_task_cost", lambda *a, **k: {})
    monkeypatch.setattr(reaper, "send_with_budget", lambda *a, **k: pytest.fail("a stored answer gets no stop notice"))
    monkeypatch.setattr(reaper, "_deliver_reap_salvage", lambda *a: pytest.fail("no timeout salvage over it"))
    monkeypatch.setattr(reaper, "_emit_reap_task_done", lambda *a, **k: pytest.fail("no timeout terminal"))
    finished = []
    monkeypatch.setattr(reaper, "_finish_self_finalized_task", lambda *a, **k: finished.append(a[5]))

    reaper.reap_timed_out_task({"worker_id": 0, "worker": None, "proc": SimpleNamespace(pid=0),
                                "drive_root": str(qenv.drive), "task_id": tid, "task": _task(tid),
                                "task_type": "task", "attempt": 1, "terminal_reason": "hard_deadline",
                                "runtime_sec": 300, "deadline_reached": True, "ceiling_reached": False})

    stored = load_task_result(qenv.drive, tid)
    assert (stored["reason_code"], stored["result"]) == ("finalization_incomplete", "the authored answer")
    assert stored["finalization_recovery"]["delivery_bound"] is False, "its settlement binds it later"
    assert finished == ["failed"] and qenv.q.PENDING == []


def test_one_outbox_read_decides_both_the_binding_and_the_published_ending(tmp_path, monkeypatch):
    """The sender's acknowledgement lands right after a settlement read the outbox (Astra R2). That settlement
    decides from its one read (the answer is still owed: no card); the next publishes Done with the bound answer,
    never Stopped beside a receipt that only a second read saw."""
    from ouroboros import terminal_projection as projection
    from ouroboros.working_checkpoint import adopt_registered_answer
    from tests import _dialogue as dialogue_test

    tid = "ack-between-reads"
    event = {**_event(tid), "task_attempt": 2}
    write_task_result(tmp_path, tid, "running", chat_id=1, task_attempt=2)
    assert td.register_pending_delivery(tmp_path, event)
    adopt_registered_answer(tmp_path, _task(tid), tid, attempt=2, cause="app_stop")
    read, reads = projection._delivery_disposition, []

    def acknowledged_after_the_first_read(root, task_id):
        snapshot = read(root, task_id)
        if not reads:
            assert td.register_delivery(tmp_path, event["delivery_id"], emitted={**event, "resolved_chat_id": 1})
        reads.append(snapshot.get("state"))
        return snapshot

    def cards():
        return [row for row in dialogue_test.chat_rows(tmp_path) if row.get("summary_id") == f"task-terminal:{tid}"]

    monkeypatch.setattr(projection, "_delivery_disposition", acknowledged_after_the_first_read)
    assert projection.settle_terminal_projection(tmp_path, tid) == projection.SETTLEMENT_DEFERRED
    assert reads == ["owed"] and cards() == []
    projection.settle_terminal_projection(tmp_path, tid)
    (card,) = cards()
    assert card["text"].startswith(f"Done. Root task {tid}.")
    assert card["finalization_recovery"]["delivery_bound"] is True


@pytest.mark.parametrize("projection_lock", ["free", "held"])
def test_a_late_exact_receipt_binds_an_answer_adopted_after_its_send_was_given_up(tmp_path, projection_lock):
    """The outbox gave the send up, recovery adopted the answer as exhausted, then the send returned after all: its
    receipt retires exactly that exhausted mark (``register_delivery``). The acknowledgement's re-entry binds the
    adopted answer, also while another publication holds the projection lock (Astra R3)."""
    from contextlib import nullcontext

    from ouroboros.project_dialogue import outcome_phase
    from ouroboros.terminal_projection import (
        SETTLEMENT_DEFERRED, _publication_lock, current_answer_delivery, settle_terminal_projection,
    )
    from ouroboros.working_checkpoint import adopt_registered_answer

    tid = "given-up-then-sent"
    write_task_result(tmp_path, tid, "running", chat_id=1, task_attempt=2)
    event = _register(tmp_path, tid, "exhausted", attempt=2)
    stored = adopt_registered_answer(tmp_path, _task(tid), tid, attempt=2, cause="app_stop")
    assert (stored["finalization_recovery"]["answer"], outcome_phase(stored, {})) == ("exhausted", "cancelled")
    assert td.register_delivery(tmp_path, event["delivery_id"], emitted={**event, "resolved_chat_id": 1})
    assert td.terminal_answer_receipts(tmp_path, tid)["state"] == "delivered"
    with (_publication_lock(tmp_path, tid) if projection_lock == "held" else nullcontext(True)) as held:
        assert held
        settled = settle_terminal_projection(tmp_path, tid, prepare=False)  # the acknowledgement's re-entry
    assert settled == SETTLEMENT_DEFERRED or projection_lock == "free"
    stored = load_task_result(tmp_path, tid)
    recovery = stored["finalization_recovery"]
    assert (recovery["answer"], recovery["delivery_bound"], recovery["chat_id"]) == ("exhausted", True, 1)
    assert current_answer_delivery(tmp_path, stored) == {"state": "delivered"}
    assert outcome_phase(stored, {}) == "done"


@pytest.mark.parametrize("move_when", ["before_adoption", "after_adoption"])
def test_main_receipt_survives_placement_into_a_project(qenv, monkeypatch, move_when):
    """A native Main send survives Project placement on either side of recovery, without confirming Project."""
    from ouroboros.consciousness_observation_views import _answer_delivery
    from ouroboros.project_dialogue import outcome_phase
    from ouroboros.projects_registry import RoomResolver, bind_task_to_project, create_project
    from ouroboros.terminal_projection import current_answer_delivery
    from ouroboros.working_checkpoint import adopt_registered_answer, delivered_answer_cause
    from supervisor import events_chat_delivery as sender
    from tests._dialogue import chat_rows

    root = qenv.drive
    tid = "moved-after-main-final"
    event = {**_event(tid), "task_attempt": 2}
    write_task_result(root, tid, "running", chat_id=1, task_attempt=2)
    assert td.register_pending_delivery(root, event)
    host, sent = local_answer_host(root, monkeypatch)
    assert sender._handle_send_message(event, host)
    project = create_project(root, "moved-after-final")
    if move_when == "before_adoption":
        bind_task_to_project(root, tid, project["id"], project["chat_id"], origin={"absent": "system"})
    adopt_registered_answer(root, _task(tid), tid, attempt=2, cause="app_stop")
    if move_when == "after_adoption":
        bind_task_to_project(root, tid, project["id"], project["chat_id"], origin={"absent": "system"})
    assert RoomResolver(root, strict=True)(tid, "", tid) == project["chat_id"]
    stored = load_task_result(root, tid)
    assert stored["finalization_recovery"]["chat_id"] == 1
    assert outcome_phase(stored, {}) == "done" and delivered_answer_cause(stored)
    assert [frame["chat_id"] for frame in sent if frame.get("content") == event["text"]] == [1]
    assert [row["chat_id"] for row in chat_rows(root) if row.get("text") == event["text"]] == [1]
    assert current_answer_delivery(root, stored, destination_chat_id=1) == {"state": "delivered"}
    assert current_answer_delivery(root, stored, destination_chat_id=project["chat_id"]).get("state") != "delivered"
    assert _answer_delivery(root, stored, project["chat_id"]) == "unknown"  # the wake's Project-only reader


@pytest.mark.parametrize("sender_receipt", ["native", "legacy", "string-chat", "resolver-failed",
                                            "different-stored-room", "string-stored-room", "missing-stored-room"])
def test_the_bus_owns_the_send_time_room_when_placement_changes_after_routing(qenv, monkeypatch, sender_receipt):
    from collections import deque

    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.utils import append_jsonl
    from ouroboros.working_checkpoint import adopt_registered_answer
    from supervisor import events_chat_delivery as sender, message_bus as bus
    from tests._cancel_intents_shared import DeliveryBus

    tid = "move-after-first-room-lookup"
    event = {**_event(tid), "task_attempt": 2}
    write_task_result(qenv.drive, tid, "running", chat_id=1, task_attempt=2)
    project = create_project(qenv.drive, "new-room")
    queue, bridge, sent = DeliveryBus(), bus.LocalChatBridge({}), []
    bridge._broadcast_fn = sent.append
    monkeypatch.setattr(bus, "DATA_DIR", qenv.drive)
    monkeypatch.setattr(bus, "get_bridge", lambda: bridge)
    monkeypatch.setattr(bus, "load_state", lambda: {"owner_id": 7})
    monkeypatch.setattr(bus, "publish_event", lambda *_a, **_k: None)
    monkeypatch.setattr(sender, "_DELIVERED_MESSAGE_IDS", deque(maxlen=256))
    monkeypatch.setattr(sender, "_DEFERRED_DELIVERIES", set())

    def failed_resolver(*_a, **_k):
        raise RuntimeError("synthetic room resolver error")

    log_chat = bus.log_chat

    def log_with_unconfirmed_room(*args, **kwargs):
        stored = log_chat(*args, **kwargs)
        if sender_receipt == "different-stored-room":
            return {**stored, "chat_id": 1}
        if sender_receipt == "string-stored-room":
            return {**stored, "chat_id": str(stored["chat_id"])}
        return None

    def send(chat_id, text, **kwargs):
        assert chat_id == 1  # the producer resolved Main; placement changes before the bus reads
        bind_task_to_project(qenv.drive, tid, project["id"], project["chat_id"], origin={"absent": "system"})
        with monkeypatch.context() as wiring:
            if sender_receipt == "resolver-failed":
                wiring.setattr(bus, "RoomResolver", failed_resolver)
            if sender_receipt.endswith("stored-room"):
                wiring.setattr(bus, "log_chat", log_with_unconfirmed_room)
            facts = bus.send_with_budget(chat_id, text, **kwargs)
        if sender_receipt == "legacy":
            return None
        if sender_receipt == "string-chat":
            return {**facts, "chat_id": str(facts["chat_id"])}
        return facts

    host = SimpleNamespace(DRIVE_ROOT=qenv.drive, RUNNING={}, EVENT_Q=queue, send_with_budget=send, append_jsonl=append_jsonl)
    assert td.register_pending_delivery(qenv.drive, event)
    if sender_receipt == "resolver-failed":
        from tests._dialogue import chat_rows

        # The last strict read, before history or transport, failed. The first send is still available.
        before = td.pending_deliveries(qenv.drive)
        assert not sender._handle_send_message(event, host)
        assert not sent and not any(row.get("delivery_id") == event["delivery_id"] for row in chat_rows(qenv.drive))
        assert td.pending_deliveries(qenv.drive) == before and not td.already_delivered(qenv.drive, event["delivery_id"])
        assert td.replay_pending_deliveries(qenv.drive, event_queue=queue) == [event["delivery_id"]]
        assert td.replay_pending_deliveries(qenv.drive, event_queue=queue) == [] and queue.empty()
        assert [row["chat_id"] for row in chat_rows(qenv.drive) if row.get("delivery_id") == event["delivery_id"]] == [project["chat_id"]]
    assert sender._handle_send_message(event, host)
    (receipt,) = td.terminal_answer_receipts(qenv.drive, tid)["delivered"]
    proof = json.loads(read_actor_source_bytes(qenv.drive, tid, receipt["source_ref"]))
    confirmed = sender_receipt in {"native", "resolver-failed"}
    for facts in (receipt, proof):
        if confirmed:
            assert facts["resolved_chat_id"] == facts["chat_id"] == project["chat_id"]
        elif sender_receipt == "different-stored-room":
            assert facts["resolved_chat_id"] == 1 and facts["chat_id"] == project["chat_id"]
        else:
            assert "resolved_chat_id" not in facts
    (answer,) = [frame for frame in sent if frame.get("type") == "chat" and frame.get("content") == event["text"]]
    assert answer["chat_id"] == project["chat_id"]
    assert not td.pending_deliveries(qenv.drive)  # lack of a witness does not trigger a resend
    stored = adopt_registered_answer(qenv.drive, _task(tid), tid, attempt=2, cause="app_stop")
    assert stored["finalization_recovery"]["delivery_bound"] is confirmed
    assert stored["finalization_recovery"].get("chat_id") == (project["chat_id"] if confirmed else None)


def test_successful_final_retires_only_its_binding_without_replaying(tmp_path):
    from ouroboros import terminal_outbox
    from tests._cancel_intents_shared import DeliveryBus

    tid = "normal-final-binding"
    event = {**_event(tid), "task_attempt": 2, "resolved_chat_id": 1}
    did = event["delivery_id"]
    write_task_result(tmp_path, tid, "running", chat_id=1, task_attempt=2)
    assert td.register_delivery(tmp_path, did, emitted=event)
    queue = DeliveryBus()
    assert td.replay_pending_deliveries(tmp_path, event_queue=queue) == []
    registry = terminal_outbox._read_registry(tmp_path)
    assert registry["answer_bindings"][did] == registry["receipts"][did]

    write_task_result(tmp_path, tid, "completed", chat_id=1, task_attempt=2, result=event["text"], terminal_origin="model_final")
    before = load_task_result(tmp_path, tid)
    assert td.replay_pending_deliveries(tmp_path, event_queue=queue) == []
    after = terminal_outbox._read_registry(tmp_path)
    assert did not in after.get("answer_bindings", {})
    assert after["receipts"][did] == registry["receipts"][did]
    assert load_task_result(tmp_path, tid) == before and queue.empty()


@pytest.mark.parametrize("room", ["main", "project"])
@pytest.mark.parametrize("receipt_when", ["before_terminal", "before_marker", "after_marker"])
def test_live_recovered_card_follows_its_receipt_across_terminal_publication(tmp_path, monkeypatch, room, receipt_when):
    from ouroboros import project_dialogue as dialogue, terminal_projection as projection
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.working_checkpoint import adopt_registered_answer
    from supervisor import events_chat_delivery as sender, message_bus as bus
    from supervisor.events_task_done import _push_terminal_log
    from tests._dialogue import chat_rows

    tid = "owed-answer-live-card"
    chat = 1
    if room == "project":
        project = create_project(tmp_path, "owed-answer-card-room")
        chat = project["chat_id"]
        bind_task_to_project(tmp_path, tid, project["id"], chat, origin={"absent": "system"})
    task = {**_task(tid), "chat_id": chat, "_is_direct_chat": True}
    write_task_result(tmp_path, tid, "running", chat_id=chat, task_attempt=2, _is_direct_chat=True)
    event = {**_event(tid), "chat_id": chat, "task_attempt": 2}
    assert td.register_pending_delivery(tmp_path, event)
    host, frames = local_answer_host(tmp_path, monkeypatch)
    host.bridge = bus.get_bridge()
    monkeypatch.setattr(bus, "_BRIDGE", host.bridge)
    failed = adopt_registered_answer(tmp_path, task, tid, attempt=2, cause="app_stop")
    assert failed["finalization_recovery"]["delivery_bound"] is False
    terminal = {"type": "task_done", "task_id": tid, "chat_id": chat, "status": "failed",
                "reason_code": failed["reason_code"], "outcome_axes": failed["outcome_axes"],
                "finalization_recovery": failed["finalization_recovery"]}
    assert projection.settle_terminal_projection(tmp_path, tid, task=task, event=terminal,
                                                event_queue=host.EVENT_Q) == projection.SETTLEMENT_DEFERRED

    def logs(kind):
        return [f for f in frames if f["type"] == "log" and f["data"]["type"] == kind]

    had_marker = receipt_when == "after_marker"
    if had_marker:
        td._retire_exhausted(tmp_path, td.pending_deliveries(tmp_path))
        projection.settle_terminal_projection(tmp_path, tid, task=task, event=terminal, event_queue=host.EVENT_Q)
    assert isinstance(load_task_result(tmp_path, tid).get("canonical_terminal_projection"), dict) is had_marker

    append = dialogue.append_canonical_task_summary

    def observe_marker(*args, **kwargs):
        assert len(logs("task_outcome_updated")) == 1, "the repaint must not wait for a Project publication marker"
        return append(*args, **kwargs)

    monkeypatch.setattr(dialogue, "append_canonical_task_summary", observe_marker)
    early = receipt_when == "before_terminal"
    if not early:
        _push_terminal_log(host, terminal, failed)
        assert logs("task_done")[0]["data"]["finalization_recovery"]["delivery_bound"] is False
    assert sender._handle_send_message(event, host)
    if early:  # Even a snapshot loaded before the receipt yields a fresh initial frame.
        _push_terminal_log(host, terminal, failed)
        assert logs("task_done")[0]["data"]["finalization_recovery"]["delivery_bound"] is True

    (update,) = logs("task_outcome_updated")
    (done,) = logs("task_done")
    stored = load_task_result(tmp_path, tid)
    assert dialogue.outcome_phase(stored, {}) == "done" and stored["status"] == "failed"
    assert isinstance(stored.get("canonical_terminal_projection"), dict)
    assert (update["chat_id"], update["data"]["task_id"], update["data"]["task_attempt"]) == (chat, tid, 2)
    assert update.get("project_thread", False) is (room == "project")
    current = update["data"]["current_outcome"]
    assert current["outcome_phase"] == "done" and current["revision"] != failed["updated_at"]
    assert (frames.index(update) < frames.index(done)) is early
    assert event["text"] not in json.dumps(update)
    assert len([r for r in chat_rows(tmp_path) if r.get("text") == event["text"]]) == 1
    assert td.replay_pending_deliveries(tmp_path, event_queue=host.EVENT_Q) == []
    assert logs("task_outcome_updated") == [update] and logs("task_done") == [done]


@pytest.mark.parametrize("delivery_end", ["ack", "exhausted", "ack_before_first_frame", "ack_after_frame_read"])
def test_dispatched_recovered_card_closes_finalizing_once(tmp_path, monkeypatch, delivery_end):
    """One settlement even when the ACK overtakes frame assembly or the push of an already assembled frame."""
    from pathlib import Path

    from ouroboros.headless import prepare_terminal_task_files
    from ouroboros.working_checkpoint import adopt_registered_answer
    from supervisor import message_bus
    from supervisor.events import dispatch_event
    from tests._dialogue import chat_rows
    from tests._task_done_host import task_done_host

    root, tid = tmp_path, "recovered-live-closure"
    task = {**_task(tid), "_is_direct_chat": True}
    write_task_result(root, tid, "running", chat_id=1, task_attempt=1, _is_direct_chat=True)
    event = {**_event(tid), "task_attempt": 1}
    did = event["delivery_id"]
    assert td.register_pending_delivery(root, event)
    recovered = adopt_registered_answer(root, task, tid, attempt=1, cause="worker_crash")
    assert recovered["finalization_recovery"]["delivery_bound"] is False
    assert not prepare_terminal_task_files(root, task)["error"]

    answer_host, frames = local_answer_host(root, monkeypatch)
    ctx = task_done_host(root, [], [])
    ctx.bridge = message_bus.get_bridge()
    ctx.EVENT_Q = wire = answer_host.EVENT_Q
    ctx.send_with_budget = answer_host.send_with_budget
    ctx.RUNNING[tid] = {"task": task, "attempt": 1}
    monkeypatch.setattr(message_bus, "_BRIDGE", ctx.bridge)

    def endings():
        return [f for f in frames if f["type"] == "log" and f["data"].get("task_id") == tid
                and f["data"]["type"] in {"task_done", "task_outcome_updated"}]

    def cards():
        return [r for r in chat_rows(root) if r.get("summary_id") == f"task-terminal:{tid}"]

    raced = delivery_end.startswith("ack_")
    if delivery_end == "ack_before_first_frame":
        def acknowledge_before_first_push(*, reason):
            # task_done chose to wait; its normal snapshot runs before the live frame is pushed.
            assert reason == "task_done" and not endings() and not cards()
            assert td.terminal_answer_receipts(root, tid)["state"] == "owed"
            dispatch_event(dict(event), ctx)
            assert td.terminal_answer_receipts(root, tid)["state"] == "delivered" and cards()

        ctx.persist_queue_snapshot = acknowledge_before_first_push
    elif delivery_end == "ack_after_frame_read":
        push = ctx.bridge.push_log

        def acknowledge_after_frame_read(frame):
            # _push_terminal_frame already computed this frame, but the consumer has not received it yet.
            if (frame.get("type"), frame.get("task_id")) == ("task_done", tid):
                assert frame["task_phase"] == "finalizing" and not endings() and not cards()
                dispatch_event(dict(event), ctx)
                assert td.terminal_answer_receipts(root, tid)["state"] == "delivered" and cards()
            push(frame)

        monkeypatch.setattr(ctx.bridge, "push_log", acknowledge_after_frame_read)
    dispatch_event({"type": "task_done", "task_id": tid, "task_type": "task", "status": "failed",
                    "chat_id": 1, "worker_id": 0, "_files_prepared_attempt": 1}, ctx)
    first = endings()[-1]
    initial = first["data"]
    assert (first["chat_id"], initial["type"], initial["task_attempt"]) == (1, "task_done", 1)
    if not raced:
        assert endings() == [first] and initial["task_phase"] == "finalizing" and initial["outcome_final"] is False
        assert not cards() and td.terminal_answer_receipts(root, tid)["state"] == "owed"

    def sweep():
        return td.replay_pending_deliveries(root, event_queue=wire)

    if delivery_end != "exhausted":
        if not raced:
            dispatch_event(dict(event), ctx)
        dispatch_event(dict(event), ctx)  # a duplicate ACK must neither resend nor repaint
    else:
        send = ctx.bridge.send_message

        def refuse_answer(chat_id, text, **kwargs):
            if (kwargs.get("progress_meta") or {}).get("delivery_id") == did:
                return False, "synthetic transport refusal"
            return send(chat_id, text, **kwargs)

        monkeypatch.setattr(ctx.bridge, "send_message", refuse_answer)
        monkeypatch.setattr(td, "_REPLAY_MIN_AGE_SEC", 0)
        for number in range(1, td._PENDING_MAX_REPLAYS + 1):
            sweep()  # the first retry can be queued; a deferred retry can execute inside the sweep
            if not wire.empty():
                retry = wire.get_nowait()
                assert retry["delivery_id"] == did
                dispatch_event(retry, ctx)
                wire.release_delivery(did)
            (owed,) = td.pending_deliveries(root)
            assert owed["dispatch_attempts"] == number and endings() == [first]
        assert sweep() == []  # the first sweep after the last failed transport closes the debt

    assert sweep() == [] and wire.empty()
    update, kept = endings() if raced else reversed(endings())
    assert kept == first and (update["chat_id"], update["data"]["type"]) == (1, "task_outcome_updated")
    current = update["data"]["current_outcome"]
    assert (current["task_id"], current["task_attempt"], current["status"]) == (tid, 1, "failed")
    if delivery_end == "ack_before_first_frame":
        assert initial["finalization_recovery"]["delivery_bound"] is True
        # An earlier repaint may have found no card. The first task_done must stand on its own.
        assert initial.get("task_phase") != "finalizing" and initial.get("outcome_final") is not False
        assert initial["revision"] >= current["revision"]
    else:
        assert current["revision"] > initial["revision"]
    if delivery_end == "ack_after_frame_read":
        import asyncio

        from ouroboros.gateway.tasks import api_task_get

        assert initial["outcome_final"] is False  # the consumer can see an older frame even after the repaint
        request = SimpleNamespace(path_params={"task_id": tid}, query_params={},
                                  app=SimpleNamespace(state=SimpleNamespace(drive_root=root)))
        response = asyncio.run(api_task_get(request))
        assert response.status_code == 200
        detail = json.loads(response.body)
        assert detail.get("task_phase") != "finalizing" and detail["finalization_recovery"]["delivery_bound"] is True
    (card,) = cards()
    assert card["outcome_final"] is True and card["outcome_phase"] == current["outcome_phase"]
    replies = [f for f in frames if f["type"] == "chat" and f.get("delivery_id") == did]
    incidents = [f for f in frames if f.get("system_type") == "terminal_incident"]
    if delivery_end != "exhausted":
        assert current["outcome_phase"] == "done" and current["finalization_recovery"]["delivery_bound"] is True
        assert "terminal_delivery" not in current and td.terminal_answer_receipts(root, tid)["state"] == "delivered"
        assert [f["content"] for f in replies] == [event["text"]] and not incidents
    else:
        assert current["outcome_phase"] == "cancelled" and current["finalization_recovery"]["delivery_bound"] is False
        delivery = current["terminal_delivery"]
        assert delivery == card["terminal_delivery"] and delivery["state"] == "exhausted"
        assert (delivery["delivery_id"], delivery["chat_id"]) == (did, 1)
        assert Path(delivery["preserved_path"]).read_text(encoding="utf-8") == event["text"]
        assert "terminal_delivery_exhausted" in current["outcome_axes"]["objective"]["warnings"]
        assert not replies and [f["chat_id"] for f in incidents] == [1]


@pytest.mark.parametrize("fault", ["store-busy", "source-unavailable", "other-attempt", "other-source"])
def test_late_sender_binding_survives_a_retired_projection_and_receipt_eviction(tmp_path, monkeypatch, fault):
    from datetime import datetime

    from ouroboros import artifacts, terminal_outbox, terminal_projection as projection
    from ouroboros.project_dialogue import outcome_phase
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.working_checkpoint import adopt_registered_answer
    from supervisor import events_chat_delivery as sender, message_bus as bus
    from tests._dialogue import chat_rows

    tid = "published-before-late-ack"
    # Exercise both audiences with the same real sender: a direct turn born in a Project owes no Main mirror.
    project = create_project(tmp_path, "late-delivery-room") if fault == "source-unavailable" else None
    chat_id = project["chat_id"] if project else 1
    task = {**_task(tid), "chat_id": chat_id, "_is_direct_chat": bool(project)}
    write_task_result(tmp_path, tid, "running", chat_id=chat_id, task_attempt=2, _is_direct_chat=bool(project))
    if project:
        bind_task_to_project(tmp_path, tid, project["id"], chat_id, origin={"absent": "system"})
    host, frames = local_answer_host(tmp_path, monkeypatch)
    monkeypatch.setattr(bus, "_BRIDGE", bus.get_bridge())
    queue = host.EVENT_Q
    event = {**_event(tid), "chat_id": chat_id, "task_attempt": 3 if fault == "other-attempt" else 2}
    did = event["delivery_id"]
    read = artifacts.read_actor_source_bytes

    def temporarily_unreadable(root, task_id, ref, **kwargs):
        if task_id == tid:
            raise FileNotFoundError("the addressed source is moving between stores")
        return read(root, task_id, ref, **kwargs)

    def binding_busy(*_args, **_kwargs):
        raise OSError("the result store is unavailable after the late send")

    with monkeypatch.context() as blocked:
        if fault == "store-busy":
            _register(tmp_path, tid, "exhausted", attempt=2)
        else:
            assert td.register_pending_delivery(tmp_path, event)
            assert sender._handle_send_message(event, host)
            if fault == "other-source":
                registry = tmp_path / "state" / "terminal_deliveries.json"
                index = terminal_outbox._read_registry(tmp_path)
                receipt = index["answer_bindings"][did]
                other = json.loads(read(tmp_path, tid, receipt["source_ref"]))
                other["task_attempt"] = 3  # duly stored exact bytes describing a different send
                ref = artifacts.store_actor_source_bytes(tmp_path, tid, category="context_checkpoints",
                    source_id="terminal-delivery", data=json.dumps(other).encode(), extension="json")
                for key in ("receipts", "answer_bindings"):
                    index[key][did]["source_ref"] = ref
                registry.write_text(json.dumps(index), encoding="utf-8")
            blocked.setattr(artifacts, "read_actor_source_bytes", temporarily_unreadable)
        adopted = adopt_registered_answer(tmp_path, task, tid, attempt=2, cause="app_stop")
        assert projection.settle_terminal_projection(tmp_path, tid, event_queue=queue) == projection.SETTLEMENT_SETTLED
        if fault == "store-busy":
            blocked.setattr(projection, "bind_recovered_answer_delivery", binding_busy)
            assert sender._handle_send_message(event, host)
        else:
            assert adopted["result"] == adopted["terminal_host_notice"] and not adopted.get("terminal_origin")
        (published,) = [r for r in chat_rows(tmp_path) if r.get("summary_id") == f"task-terminal:{tid}"]
        assert published["outcome_phase"] == "cancelled" and not projection.terminal_projection_owed(tid, load_task_result(tmp_path, tid))
        assert "source_pending" not in published["finalization_recovery"] and "_recovered_answer_source" not in published
        assert not td.pending_deliveries(tmp_path) and did in terminal_outbox._read_registry(tmp_path)["answer_bindings"]
        monkeypatch.setattr(terminal_outbox, "_REGISTRY_CAP", 1)
        later = _event("a-later-receipt")
        assert td.register_delivery(tmp_path, later["delivery_id"], emitted=later)
        assert did not in terminal_outbox._read_registry(tmp_path)["receipts"]
        if fault == "source-unavailable":
            assert td.replay_pending_deliveries(tmp_path, event_queue=queue) == []
            assert did in terminal_outbox._read_registry(tmp_path)["answer_bindings"]

    before = list(frames)
    before_result = load_task_result(tmp_path, tid)
    before_rows = chat_rows(tmp_path)
    changed = fault in {"store-busy", "source-unavailable"}
    assert td.replay_pending_deliveries(tmp_path, event_queue=queue) == []
    stored = load_task_result(tmp_path, tid)
    assert outcome_phase(stored, {}) == ("done" if changed else "cancelled")
    assert stored["result"] == (event["text"] if changed else stored["terminal_host_notice"])
    assert len(frames) - len(before) == int(changed)
    if changed:
        update = frames[-1]
        assert (update["type"], update["chat_id"], update["data"]["type"]) == ("log", chat_id, "task_outcome_updated")
        assert (update["data"]["chat_id"], update["data"]["task_id"], update["data"]["task_attempt"]) == (chat_id, tid, 2)
        assert update.get("project_thread", False) is bool(project)
        current = update["data"]["current_outcome"]
        assert (current["task_id"], current["task_attempt"], current["revision"]) == (tid, 2, stored["updated_at"])
        assert datetime.fromisoformat(current["revision"]) > datetime.fromisoformat(before_result["updated_at"])
        assert current["finalization_recovery"]["delivery_bound"] and current["outcome_phase"] == "done"
        assert event["text"] not in json.dumps(update)
    assert chat_rows(tmp_path) == before_rows  # a card revision writes no new chat or summary row
    assert not terminal_outbox._read_registry(tmp_path).get("answer_bindings")
    assert td.replay_pending_deliveries(tmp_path, event_queue=queue) == [] and queue.empty()
    assert len(frames) - len(before) == int(changed)
    assert sum(x.get("type") == "chat" and x.get("content") == event["text"] for x in frames) == 1


@pytest.mark.parametrize("end", ["owner_requested_finalization", "http_single", None])
def test_an_accepted_end_rides_the_exact_senders_receipt_while_its_source_is_unreadable(tmp_path, monkeypatch, end):
    """The answer was sent; recovery cannot read the send's own source. The exact native sender's receipt (and its
    binding debt) keeps that attempt's decided end (``terminal_outbox.exact_sender_fields``), so adoption keeps it
    beside the still-selected source and the work reads as ended by my human. A technical end keeps the source alone,
    another attempt opens neither, and binding the readable bytes later repeats the end. A receipt end its bytes do not
    repeat proves no end, nor does one naming another attempt while the bytes are unreadable."""
    from ouroboros import artifacts
    from ouroboros.task_finalization import owner_ended
    from ouroboros.terminal_outbox import InvalidAnswerSource, read_emitted_answer, registered_answer
    from ouroboros.terminal_projection import bind_recovered_answer_delivery
    from ouroboros.working_checkpoint import adopt_registered_answer

    def offline(*_args, **_kwargs):
        raise RuntimeError("synthetic: the source store is offline")

    tid = "end-beside-its-receipt"
    write_task_result(tmp_path, tid, "running", chat_id=1, task_attempt=2)
    event = {**_event(tid), "task_attempt": 2, **({"ended_by": {"cause": end, "task_attempt": 2}} if end else {})}
    did = event["delivery_id"]
    assert td.register_pending_delivery(tmp_path, event)
    assert td.register_delivery(tmp_path, did, emitted={**event, "resolved_chat_id": 1})
    (receipt,) = td.terminal_answer_receipts(tmp_path, tid)["delivered"]
    expected = {"cause": end, "task_attempt": 2} if end else None
    registry = tmp_path / "state" / "terminal_deliveries.json"
    index = json.loads(registry.read_text(encoding="utf-8"))
    assert receipt.get("ended_by") == index["answer_bindings"][did].get("ended_by") == expected
    assert read_emitted_answer(tmp_path, tid, receipt).get("ended_by") == expected
    with monkeypatch.context() as unreadable:
        unreadable.setattr(artifacts, "read_actor_source_bytes", offline)
        current, older = (registered_answer(tmp_path, tid, attempt=n) for n in (2, 1))
        adopted = adopt_registered_answer(tmp_path, _task(tid), tid, attempt=2, cause="worker_crash")
    assert (current["basis"], current["text"], current.get("ended_by")) == ("delivered", "", end)
    assert current["source_pending"]["ref"] == receipt["source_ref"]
    assert "ended_by" not in older and "source_pending" not in older
    recovery = adopted["finalization_recovery"]
    assert (recovery.get("ended_by"), recovery["delivery_bound"]) == (end, False)
    assert adopted["_recovered_answer_source"]["ref"] == receipt["source_ref"]
    assert owner_ended(adopted) is (end is not None)
    bound = bind_recovered_answer_delivery(tmp_path, adopted)
    assert (bound["finalization_recovery"]["delivery_bound"], bound["finalization_recovery"].get("ended_by")) == (
        True, end)
    assert bound["result"] == event["text"] and "_recovered_answer_source" not in bound
    if end:
        other = "http_single" if end == "owner_requested_finalization" else "owner_requested_finalization"
        for forged in ({"cause": other, "task_attempt": 2}, {"cause": end, "task_attempt": 1}):
            for key in ("receipts", "answer_bindings"):
                index[key][did] = {**index[key][did], "ended_by": forged}
            registry.write_text(json.dumps(index), encoding="utf-8")
            (receipt,) = td.terminal_answer_receipts(tmp_path, tid)["delivered"]
            with pytest.raises(InvalidAnswerSource):
                read_emitted_answer(tmp_path, tid, receipt)
            assert "ended_by" not in registered_answer(tmp_path, tid, attempt=2)
            if forged["task_attempt"] != 2:
                with monkeypatch.context() as unreadable:
                    unreadable.setattr(artifacts, "read_actor_source_bytes", offline)
                    assert "ended_by" not in registered_answer(tmp_path, tid, attempt=2)


@pytest.mark.parametrize(("registered", "named"), [
    ({"cause": "owner_requested_finalization", "task_attempt": 2}, False),  # my human's Wrap up of this attempt
    ({"cause": "owner_requested_finalization", "task_attempt": 1}, True),   # another attempt's end proves nothing
    (None, True),                                                           # a technical end: the line stands
])
def test_an_answer_adopted_while_the_registry_was_unreadable_is_judged_by_its_attempts_registration(
        tmp_path, monkeypatch, registered, named):
    """Fifth panel (Astra): recovery adopted the answer while the delivery registry itself was unreadable, so the row
    records ``answer`` unreadable and no decided end. The wake's transition reads this attempt's own registration
    once (``consciousness_observation_views._registered_end``): my human's registered end hides the line, another
    attempt's or none keeps it, and a registry still unreadable is a gap asked again, never an absence. Nothing is
    bound, resent or continued."""
    from ouroboros.consciousness_observation_views import TransitionUnreadable, _registered_end
    from ouroboros.working_checkpoint import adopt_registered_answer

    def offline(*_args, **_kwargs):
        raise OSError("synthetic: the delivery registry is offline")

    tid = "adopted-while-unreadable"
    write_task_result(tmp_path, tid, "running", chat_id=1, task_attempt=2)
    event = {**_event(tid), "task_attempt": 2, **({"ended_by": registered} if registered else {})}
    assert td.register_pending_delivery(tmp_path, event)
    with monkeypatch.context() as unreadable:
        unreadable.setattr(td, "_read_registry", offline)
        adopted = adopt_registered_answer(tmp_path, _task(tid), tid, attempt=2, cause="worker_crash")
        assert (adopted["finalization_recovery"]["answer"], adopted["finalization_recovery"].get("ended_by")) == (
            "unreadable", None)
        with pytest.raises(TransitionUnreadable):
            _registered_end(tmp_path, tid, adopted)
    registry = (tmp_path / "state" / "terminal_deliveries.json").read_bytes()
    assert _registered_end(tmp_path, tid, adopted) is not named
    assert (tmp_path / "state" / "terminal_deliveries.json").read_bytes() == registry  # read only
    assert _registered_end(tmp_path, tid, {**adopted, "finalization_recovery": {
        **adopted["finalization_recovery"], "answer": "owed"}}) is False  # any other basis carries its own end


def test_legacy_receipt_does_not_confirm_the_recovered_final(tmp_path):
    from ouroboros.project_dialogue import outcome_phase
    from ouroboros.terminal_projection import _project_row, current_answer_delivery
    from ouroboros.working_checkpoint import adopt_registered_answer

    tid = "unstamped-send"
    write_task_result(tmp_path, tid, "running", chat_id=1, task_attempt=2)
    _register(tmp_path, tid, "delivered", attempt=None)  # original send lacks a producing attempt
    stored = adopt_registered_answer(tmp_path, _task(tid), tid, attempt=2, cause="app_stop")
    recovery = stored["finalization_recovery"]
    assert (recovery["answer"], recovery["delivery_bound"], outcome_phase(stored, {})) == ("delivered", False, "cancelled")
    assert stored["result"] == stored["terminal_host_notice"] and not stored.get("terminal_origin")
    receipt = current_answer_delivery(tmp_path, stored)
    assert receipt == {"state": "unknown"}
    card = _project_row(tid, stored, {}, {}, delivery=receipt)
    assert "Delivery of this final answer is unconfirmed." in card["text"]
    assert "registry could not be read" not in card["text"]

    unreadable = current_answer_delivery(tmp_path, stored, receipts={"registry": "unreadable"})
    card = _project_row(tid, stored, {}, {}, delivery=unreadable)
    assert card["terminal_delivery"] == {"state": "unknown", "registry": "unreadable"}
    assert "delivery registry could not be read" in card["text"]


def test_a_hidden_partition_receipt_proves_the_send_but_claims_no_delivery_to_a_person(tmp_path):
    """A headless task's room is the hidden partition (chat 0), which no person reads: its final is never owed there,
    yet its live send leaves an exact receipt. Recovery keeps that room as the send's technical proof, so the
    transport reads delivered and no unreadable registry is blamed, while the ending, the Done word and the
    Continue refusal stay those of a delivery no person confirmed (Grok R4)."""
    from ouroboros.consciousness_observation_views import _answer_delivery
    from ouroboros.owner_continue import continuation_eligibility
    from ouroboros.project_dialogue import outcome_phase
    from ouroboros.terminal_projection import current_answer_delivery
    from ouroboros.working_checkpoint import adopt_registered_answer, delivered_answer_cause

    tid = "headless-answer"
    event = {**_event(tid), "chat_id": 0, "task_attempt": 1}
    write_task_result(tmp_path, tid, "running", chat_id=0, task_attempt=1)
    assert td.register_delivery(tmp_path, event["delivery_id"], emitted={**event, "resolved_chat_id": 0})
    stored = adopt_registered_answer(tmp_path, {**_task(tid), "chat_id": 0}, tid, attempt=1, cause="worker_crash")
    recovery = stored["finalization_recovery"]
    assert (recovery["answer"], recovery["delivery_bound"], recovery["chat_id"]) == ("delivered", False, 0)
    assert current_answer_delivery(tmp_path, stored) == {"state": "delivered"}
    assert _answer_delivery(tmp_path, stored, 0) == "unknown"
    assert delivered_answer_cause(stored) == "" and outcome_phase(stored, {}) == "cancelled"
    assert continuation_eligibility(stored, tid)["refusal"] == "finalization_delivery_unconfirmed"
