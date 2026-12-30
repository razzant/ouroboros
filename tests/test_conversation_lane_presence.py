"""A Host-admitted Presence turn's body runs in a conversation-lane carrier (A7).

The Host keeps authentication, capture, dedup and its reservation; ``dispatch_presence_turn``
admits the body as a lane RUNNING row (origin ``presence``, carrier ``conversation``); the
carrier re-admits from durable facts, takes the gate itself, runs ``run_presence_turn`` and
reports its settlement as ONE frame the Host resolves its waiter from; errors travel by
value. An arrival for a carried author is accepted through one transaction under the
author's mailbox lock against its durable intake fact.
"""

import json
import pathlib
import queue as stdqueue
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ouroboros import presence_carrier, presence_runner
from ouroboros.presence_carrier import (
    PRESENCE_RUN_KEY, carry_presence_turn, dispatch_presence_turn, handle_presence_turn_settled, presence_seed_task,
)
from ouroboros.presence_events import PresenceTurnError
from ouroboros.presence_executions import PresenceTurnExecution
from ouroboros.presence_runner import PresenceTurnEvent, PresenceTurnExecutions, PresenceTurnResult
from ouroboros.task_carrier import EXECUTOR_WORKER, LANE_CONVERSATION
from supervisor import conversation_lane, workers
from tests.test_owner_wait_pool import InputQueue, Process, pool as pool  # noqa: F401 -- fixture
from tests.test_presence_runner import _admission, _event
from tests.worker_pool_support import affirm_ready


_REAL_LANE_RECONCILE = conversation_lane.reconcile_conversation_lane


def _payload(event: PresenceTurnEvent) -> dict:
    return {"source_event_id": event.source_event_id, "provider": event.provider, "account_id": event.account_id,
            "conversation_id": event.conversation_id, "thread_id": event.thread_id,
            "conversation_key": event.conversation_key, "actor": dict(event.actor),
            "conversation": dict(event.conversation), "message": dict(event.message), "text": event.text}


@pytest.fixture
def lane(pool, monkeypatch):
    monkeypatch.setattr(conversation_lane, "reconcile_conversation_lane", _REAL_LANE_RECONCILE)
    monkeypatch.setattr(conversation_lane, "_ARMED_TABLE", id(workers.WORKERS))
    monkeypatch.setattr(workers, "_get_chat_agent", lambda: pytest.fail("the server constructed an agent"))
    spare = workers.Worker(5, Process(5005), InputQueue(), lane=LANE_CONVERSATION)
    affirm_ready(spare)
    workers.WORKERS[5] = spare
    pool.spare = spare
    yield pool
    _join_refill()  # a pass still under way ends on this test's table and stand-ins, never on what follows them


def _join_refill():
    refill = conversation_lane._REFILL["thread"]  # None: no request is being served
    if refill is not None:
        refill.join(30)
        assert not refill.is_alive(), "the lane's refill thread did not end"


def _hand_over(lane, source_event_id):
    """One Host turn through the real dispatch; its row as the handoff left it."""
    admission, event = _admission(), replace(_event(), source_event_id=source_event_id)
    turn_id = presence_runner.presence_turn_task_id(admission.binding_id, source_event_id)
    dispatch_presence_turn(PresenceTurnExecution(turn_id), drive_root=lane.root, skill_name="telegram-bot",
                           admission=admission, event=event, event_payload=_payload(event), staged_files=[],
                           gate_wait=True)
    return workers.RUNNING[turn_id]


@pytest.mark.parametrize("stale", [False, True])
def test_presence_retries_during_drain_before_the_update_takes_its_list(lane, monkeypatch, stale):
    from supervisor import restart_retention, update_merge

    monkeypatch.setattr(restart_retention, "_update_returns", {})
    monkeypatch.setattr(workers, "_repo_writer_gate_owner", None)
    monkeypatch.setattr(workers, "_repo_writer_boot_quiz_proof", None)
    undo = workers.begin_repo_writer_drain("managed_update:smart", "update")
    with monkeypatch.context() as closed:
        if stale:  # gate closed between the off-Q read and admission
            closed.setattr(workers, "repo_writer_admission_fact", lambda **kw: ("", "absent", {}))
        with pytest.raises(presence_runner.PresenceTurnNotStarted):
            _hand_over(lane, "during-drain")
        assert not conversation_lane.awaiting_turns() and lane.spare.in_q.empty()
    undo()
    tx = {"task_id": "resolver", "phase": "assisted_resolution", "attempt_id": "one"}

    def read():
        assert not workers._queue_lock._is_owned()
        return "valid", tx

    monkeypatch.setattr(update_merge, "read_update_tx_strict", read)
    monkeypatch.setattr(workers, "_repo_writer_gate_reason", update_merge.assisted_writer_gate_reason(tx))
    assert _hand_over(lane, "during-drain")["worker_id"] == lane.spare.wid


def test_the_host_dispatches_the_body_as_a_presence_lane_row(lane):
    admission, event = _admission(), _event()
    registry = PresenceTurnExecutions()
    turn_id = presence_runner.presence_turn_task_id(admission.binding_id, event.source_event_id)  # the Host's id
    execution, started = registry.start_or_dispatch(
        turn_id, identity="id-1", reserve=lambda: True, release=lambda: None,
        dispatch=lambda execution: dispatch_presence_turn(
            execution, drive_root=lane.root, skill_name="telegram-bot", admission=admission, event=event,
            event_payload=_payload(event), staged_files=[], gate_wait=True))
    assert started and execution is registry.find(turn_id)
    rows = {tid: meta for tid, meta in workers.RUNNING.items() if meta.get("lane") == LANE_CONVERSATION}
    assert len(rows) == 1
    tid, meta = next(iter(rows.items()))
    task = meta["task"]
    assert task["_presence_turn"] and task["_execution_owner"]["kind"] == "presence"
    assert task["_execution_owner"]["lane"] == LANE_CONVERSATION and task["_execution_owner"]["executor"] == EXECUTOR_WORKER
    assert task["metadata"]["presence_request_waits"] is True
    dispatched = lane.spare.in_q.get_nowait()
    assert dispatched["id"] == tid and dispatched[PRESENCE_RUN_KEY]["skill_name"] == "telegram-bot"
    assert dispatched[PRESENCE_RUN_KEY]["event"]["source_event_id"] == event.source_event_id
    assert not workers.PENDING
    # The settlement frame resolves the waiter and releases the row and the slot.
    handle_presence_turn_settled({"turn_id": tid, "physical_id": tid, "error": None,
                                  **presence_carrier._frame_identity(dispatched, lane.spare.wid), "pid": lane.spare.proc.pid,
                                  "result": presence_carrier._result_payload(
                                      PresenceTurnResult(outcome="message", text="Hi", task_id=tid))},
                                 SimpleNamespace(RUNNING=workers.RUNNING, WORKERS=workers.WORKERS))
    assert execution.result.result(timeout=1).text == "Hi"
    assert tid not in workers.RUNNING and lane.spare.busy_task_id is None and registry.find(tid) is None


def test_the_carrier_runs_the_turn_under_the_gate_and_settles_by_frame(tmp_path, monkeypatch):
    repo, data = tmp_path / "repo", tmp_path / "data"
    repo.mkdir()
    data.mkdir()
    admission, event = _admission(), _event()
    from ouroboros import presence_admission
    monkeypatch.setattr(presence_admission, "admit_presence_turn", lambda **kw: admission)
    seen = {}

    class Agent:
        def __init__(self, **kwargs):
            self.owner_wait_callback = None

        def handle_task(self, task):
            seen.update(task)
            from ouroboros.task_results import write_task_result
            write_task_result(pathlib.Path(data), task["id"], "completed", metadata=task["metadata"], result="Hi")
            return [{"type": "presence_result", "outcome": "message", "text": "Hi", "work_ref": ""}]

    monkeypatch.setattr("ouroboros.agent.make_agent", lambda **kwargs: Agent(**kwargs))
    task = presence_seed_task(admission=admission, event=event, skill_name="telegram-bot",
                              event_payload=_payload(event), staged_files=[], gate_wait=True)
    task["_execution_owner"] = {"kind": "presence", "lane": LANE_CONVERSATION, "executor": EXECUTOR_WORKER}
    out_q = stdqueue.Queue()
    carry_presence_turn(task, out_q, repo, data, owner_wait_callback="pooled-wait")
    frames = []
    while not out_q.empty():
        frames.append(out_q.get_nowait())
    settled = [f for f in frames if f["type"] == "presence_turn_settled"]
    assert len(settled) == 1 and settled[0]["error"] is None and settled[0]["result"]["text"] == "Hi"
    assert seen["_execution_owner"]["lane"] == LANE_CONVERSATION  # the carrier facts rode the presence record
    assert seen["metadata"]["presence_request_waits"] is True  # the Host request waits: the post-task rule's fact
    # The gate was taken and released by the carrier: a second turn in the conversation is admissible.
    gate = presence_runner._configured_gate(data)
    lease, busy = gate.try_admit(event.conversation_key)
    assert lease is not None and busy == ""
    lease.release()


def test_a_refusal_travels_by_value_to_the_waiter(lane):
    registry = PresenceTurnExecutions()
    execution, _started = registry.start_or_dispatch("presence-2", identity="id-2", reserve=lambda: True,
                                                      release=lambda: None, dispatch=lambda execution: None)
    error = PresenceTurnError("presence_capacity_full", "conversation", disposition="retry")
    error.retry_after = 1
    handle_presence_turn_settled({"turn_id": "presence-2", "physical_id": "presence-2", "result": None,
                                  "error": presence_carrier._error_payload(error)},
                                 SimpleNamespace(RUNNING=workers.RUNNING, WORKERS=workers.WORKERS))
    with pytest.raises(PresenceTurnError) as raised:
        execution.result.result(timeout=1)
    assert raised.value.code == "presence_capacity_full" and raised.value.retry_after == 1
    assert registry.find("presence-2") is None


def test_a_dispatch_that_raises_settles_the_waiter_and_reraises(lane):
    registry = PresenceTurnExecutions()

    def boom(execution):
        raise RuntimeError("no lane")

    with pytest.raises(RuntimeError):
        registry.start_or_dispatch("presence-3", identity="", reserve=lambda: True, release=lambda: None, dispatch=boom)
    assert registry.find("presence-3") is None


def test_a_remote_author_accepts_mail_only_while_its_durable_intake_is_open(tmp_path):
    from ouroboros.conversation_lease import (
        accept_author_mail, author_intake_accepting, close_author_intake, open_author_intake,
    )

    root = tmp_path
    (root / "memory" / "owner_mailbox").mkdir(parents=True)
    appended = []

    def append(admit=None):
        if admit is not None and not admit():
            return False
        appended.append(1)
        return True

    assert accept_author_mail(root, "author-1", "key-1", append) is False  # no fact: nobody reads
    open_author_intake(root, "author-1", "key-1")
    assert author_intake_accepting(root, "author-1", "key-1") and not author_intake_accepting(root, "author-1", "other")
    assert accept_author_mail(root, "author-1", "key-1", append) is True and appended == [1]
    assert accept_author_mail(root, "author-1", "other-key", append) is False
    close_author_intake(root, "author-1")
    assert accept_author_mail(root, "author-1", "key-1", append) is False and appended == [1]
    # The runner opens the fact before the body and closes it in its own finally once the body returned
    # (``presence_runner.run_presence_turn``), after the wait scope closed: never inside the agent's release.
    close_author_intake(root, "author-1")  # closing twice is quiet
    assert not author_intake_accepting(root, "author-1", "key-1")


_REAL_THREAD = __import__("threading").Thread  # the pool fixture stubs the lifecycle's threads; the inline carrier needs one


def _failed_pool_boot(root, monkeypatch):
    """Keep the supervisor's own generation, initializer failure and watchdog exit."""
    import threading
    import server
    from ouroboros import server_control
    from supervisor import queue, workspace_preparation

    watches, body = [], threading.Event()
    monkeypatch.setattr(workspace_preparation, "_CURRENT", [None])
    monkeypatch.setattr(server, "DATA_DIR", root)
    monkeypatch.setattr(server, "REPO_DIR", root / "repo")
    monkeypatch.setattr(server, "_consciousness", None)
    monkeypatch.setattr(server, "_supervisor_error", None)
    monkeypatch.setattr(server, "_bootstrap_ok", None)
    monkeypatch.setattr(server, "_supervisor_thread", None)
    monkeypatch.setattr(server, "BOOT", server.server_boot.BootDocument())
    for flag in ("_supervisor_ready", "_supervisor_init_done", "_exit_signalled", "_supervisor_stop", "_restart_requested"):
        monkeypatch.setattr(server, flag, threading.Event())
    monkeypatch.setattr(server_control, "_restart_stop_requested", False)
    monkeypatch.setattr(server, "_start_supervisor_liveness_watchdog", lambda _, stop: watches.append(stop))
    for name in ("_apply_settings_to_env", "_open_dialogue", "_startup_worker_pids", "_run_startup_task_recovery"):
        monkeypatch.setattr(server, name, lambda *a, **kw: None)
    monkeypatch.setattr(server, "_bootstrap_supervisor_repo", lambda _: (True, ""))
    monkeypatch.setattr(server.server_boot, "wait_event_queue", lambda stop: True)
    for path in ("ouroboros.usage_store.migrate_from_journal", "ouroboros.store_switch.require_published",
                 "ouroboros.store_import.note_current_stamp", "supervisor.workers.init", "supervisor.workers.kill_workers"):
        monkeypatch.setattr(path, lambda *a, **kw: None)
    monkeypatch.setattr(queue, "restore_pending_from_snapshot", lambda **kw: 0)
    monkeypatch.setattr(workers, "_CTX", None)
    monkeypatch.setattr(workers, "mp", SimpleNamespace(get_context=lambda _: SimpleNamespace(Queue=InputQueue)))
    monkeypatch.setattr("supervisor.update_merge.resolver_slot_owed", lambda: False)

    def refuse(*args):
        raise OSError("boot spawn refused")

    monkeypatch.setattr("supervisor.worker_process.spawn_worker_process", refuse)
    workers.WORKERS.clear()
    workers.RUNNING.clear()
    server._run_supervisor({}, body_stop=body)
    assert server._supervisor_error == "Supervisor init failed: boot spawn refused" and watches[0].is_set()
    assert conversation_lane.spawn_refusal() == "carrier_spawn_refused:OSError"
    return body


@pytest.mark.parametrize("server", [False, True], ids=["host_alone", "server_whose_boot_spawn_failed"])
def test_a_host_serving_alone_runs_the_turn_on_the_disclosed_degraded_executor(pool, tmp_path, monkeypatch, server):
    """A Host serving without a supervisor queue of its own (no ``queue.init`` in this process) has no pool
    generation to wait for: that physical fact (2A) runs the body on this process's thread as
    ``inline_degraded``, disclosed in the row and the vitals, and its own frames resolve the Host's waiter.
    A SERVER before its pool arms is the typed refusal below, never this executor; a server whose boot spawn
    failed is that same physical fact (no supervisor loop will retry it), disclosed with its own reason."""
    import os

    from supervisor import inline_carrier, message_bus, queue

    monkeypatch.setattr(conversation_lane, "_ARMED_TABLE", None)  # no generation is armed here
    monkeypatch.setattr(queue, "INITIALIZED", server)  # a Host serving alone owns no live queue
    monkeypatch.setattr(queue, "OWNER_PID", os.getpid())
    monkeypatch.setattr(conversation_lane, "_SPAWN_REFUSED", [""])
    if server:
        body = _failed_pool_boot(pool.root, monkeypatch)
    assert queue.owns_live_queue(pool.root) is server
    monkeypatch.setattr(workers, "_get_chat_agent", lambda: pytest.fail("a Presence body needs no native agent"))
    monkeypatch.setattr(inline_carrier, "threading", SimpleNamespace(Thread=_REAL_THREAD))
    monkeypatch.setattr(inline_carrier, "_INLINE", type(inline_carrier._INLINE)(maxlen=50))
    monkeypatch.setattr(inline_carrier, "_DEGRADED_TOTAL", [0])
    monkeypatch.setattr(message_bus, "_BRIDGE", SimpleNamespace(send_chat_action=lambda *a, **k: None,
                                                                 broadcast=lambda m: None, push_log=lambda *a, **k: None))
    monkeypatch.setattr(workers, "send_with_budget", lambda *a, **k: None)
    monkeypatch.setattr(workers, "REPO_DIR", tmp_path / "repo")
    (pool.root / "logs").mkdir(parents=True, exist_ok=True)
    admission, event = _admission(), _event()
    from ouroboros import presence_admission
    monkeypatch.setattr(presence_admission, "admit_presence_turn", lambda **kw: admission)
    ran = []

    def runner(**kwargs):
        ran.append(kwargs)
        return PresenceTurnResult(outcome="message", text="Hi", task_id=kwargs["admitted"].conversation_key and "x")

    presence_carrier.set_presence_runner(pool.root, runner)
    try:
        registry = PresenceTurnExecutions()
        turn_id = presence_runner.presence_turn_task_id(admission.binding_id, event.source_event_id)
        execution, started = registry.start_or_dispatch(
            turn_id, identity="id-u", reserve=lambda: True, release=lambda: None,
            dispatch=lambda execution: dispatch_presence_turn(
                execution, drive_root=pool.root, skill_name="telegram-bot", admission=admission, event=event,
                event_payload=_payload(event), staged_files=[], gate_wait=True))
        assert started
        assert execution.result.result(timeout=10).text == "Hi"  # settled by the executor's own frame
        # The frame releases its lane row before resolving the waiter; still join the actual carrier before
        # asserting teardown, rather than racing the rest of handle_presence_turn_settled.
        for slot in list(workers.WORKERS.values()):
            if slot.proc.pid is None:
                slot.proc.join(5)
                assert not slot.proc.is_alive()
        assert ran and ran[0]["carrier_owner"]["executor"] == "inline_degraded"
        assert turn_id not in workers.RUNNING and registry.find(turn_id) is None
        vitals = inline_carrier.inline_vitals()
        assert vitals["degraded_total"] == 1 and vitals["inline_executions"][-1]["reason"] == (
            "carrier_spawn_refused:OSError" if server else "pool_not_started")
        assert vitals["inline_executions"][-1]["task_id"] == turn_id
        if server:
            from supervisor import workspace_preparation
            from ouroboros import server_control
            generation = workspace_preparation.current_generation()
            assert generation.launches_closed()  # supervisor jobs still have no running loop
            with monkeypatch.context() as patch:
                patch.setattr(workers, "_repo_writer_gate_reason", "restart:checkout_changed")
                with pytest.raises(presence_runner.PresenceTurnNotStarted):
                    _hand_over(pool, "changed-checkout")
            with monkeypatch.context() as patch:
                patch.setitem(queue.RETURNS_NAMED, "door", "planned_restart")
                with pytest.raises(presence_runner.PresenceTurnNotStarted):
                    _hand_over(pool, "named")
            for block, release in ((generation.pause, lambda: generation.pause(resume=True)),
                                   (body.set, body.clear)):
                block()
                with pytest.raises(presence_runner.PresenceTurnNotStarted):
                    _hand_over(pool, "stopping")
                release()
            monkeypatch.setattr(server_control, "_restart_stop_requested", True)
            with pytest.raises(presence_runner.PresenceTurnNotStarted):
                _hand_over(pool, "panic")
            assert len(ran) == 1 and not workers.RUNNING
    finally:
        presence_carrier.set_presence_runner(pool.root, None)
        for slot in list(workers.WORKERS.values()):
            if getattr(slot.proc, "join", None) and slot.proc.pid is None:
                slot.proc.join(5)


@pytest.mark.parametrize("saved", [False, True], ids=["empty_saved_queue", "saved_queue_not_restored"])
@pytest.mark.parametrize("initialized", [False, True], ids=["before_queue_init", "after_queue_init"])
def test_a_server_before_its_pool_arms_refuses_the_turn_typed_and_touches_no_saved_queue(
    pool, monkeypatch, saved, initialized,
):
    """S9: in the server process (it owns the live queue of this root) a Presence event that arrives before the
    pool arms (the boot's window between ``queue.init`` and ``spawn_workers``, or after a whole-table stop) is not
    started: ``PresenceTurnNotStarted``, the typed 503 ``presence_turn_not_started`` retry the connector already
    handles (CREATING_SKILLS), never the degraded executor on a server thread. Nothing is admitted, so no one-row
    document is published over a saved queue this generation has not restored yet (#1952): the saved
    snapshot's bytes stay as they were."""
    import os

    from supervisor import queue
    from supervisor.inline_carrier import inline_vitals

    monkeypatch.setattr(conversation_lane, "_ARMED_TABLE", None)
    monkeypatch.setattr(queue, "INITIALIZED", initialized)
    monkeypatch.setattr(queue, "OWNER_PID", os.getpid())
    assert queue.owns_live_queue(pool.root) is initialized
    path = queue.QUEUE_SNAPSHOT_PATH
    if saved:  # the previous generation's queue, not restored by this one yet
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"ts": "2026-11-02T17:54:00+00:00", "pending": [{"id": "saved", "task": {"id": "saved"}}],
                                    "running": []}), encoding="utf-8")
    before = path.read_bytes() if saved else None
    degraded_before = inline_vitals()["degraded_total"]
    admission, event = _admission(), _event()
    from ouroboros import presence_admission
    monkeypatch.setattr(presence_admission, "admit_presence_turn", lambda **kw: admission)
    registry = PresenceTurnExecutions()
    turn_id = presence_runner.presence_turn_task_id(admission.binding_id, event.source_event_id)
    with pytest.raises(presence_runner.PresenceTurnNotStarted):
        dispatch_presence_turn(PresenceTurnExecution(turn_id), drive_root=pool.root, skill_name="telegram-bot",
                               admission=admission, event=event, event_payload=_payload(event), staged_files=[],
                               gate_wait=True, managed_queue=True)
    assert turn_id not in workers.RUNNING and registry.find(turn_id) is None
    assert inline_vitals()["degraded_total"] == degraded_before, "nothing ran on a server thread"
    if saved:
        assert path.read_bytes() == before, "the saved queue is untouched"
    else:
        assert not path.exists()


@pytest.mark.parametrize("publication", [False, None])
def test_an_embedded_host_without_a_retrying_lane_refuses_unconfirmed_admission(pool, monkeypatch, publication):
    import os

    from ouroboros import presence_admission
    from supervisor import inline_carrier, queue

    monkeypatch.setattr(conversation_lane, "_ARMED_TABLE", None)
    monkeypatch.setattr(conversation_lane, "_SPAWN_REFUSED", ["carrier_spawn_refused:OSError"])
    monkeypatch.setattr(queue, "INITIALIZED", True)
    monkeypatch.setattr(queue, "OWNER_PID", os.getpid())
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda **kw: None)
    monkeypatch.setattr(queue, "publish_queue_snapshot", lambda **kw: publication)
    monkeypatch.setattr(inline_carrier, "start_inline_turn", lambda *a, **kw: pytest.fail("turn started"))
    admission, event = _admission(), _event()
    monkeypatch.setattr(presence_admission, "admit_presence_turn", lambda **kw: admission)
    turn_id = presence_runner.presence_turn_task_id(admission.binding_id, event.source_event_id)
    with pytest.raises(presence_runner.PresenceTurnNotStarted, match="turn did not start"):
        dispatch_presence_turn(PresenceTurnExecution(turn_id), drive_root=pool.root, skill_name="telegram-bot",
                               admission=admission, event=event, event_payload=_payload(event), staged_files=[],
                               gate_wait=True, managed_queue=True)
    assert turn_id not in workers.RUNNING


@pytest.mark.parametrize("changes, armed, busy", [
    (("other1",), False, ""), (("turn",), False, ""), (("other1", "turn"), False, ""),
    (("other1", "other2"), False, ""), (("other1", "other2", "turn"), False, ""),
    (("other1", "other2", ("other3", "other4")), False, "queue"),
    (("other1", "other2", ("other3", "other4")), False, "sidecar"), (("turn",), True, ""),
], ids=["unrelated-stop", "stop-for-this-turn", "late-stop-for-this-turn", "repeated-unrelated-changes",
        "stop-during-withdrawal", "queue-busy-twice", "sidecar-unavailable", "armed-lane"])
def test_a_stop_projection_change_during_first_presence_handoff(pool, monkeypatch, changes, armed, busy):
    import os
    from dataclasses import replace

    from ouroboros import cancel_intents
    from ouroboros.presence_executions import PresenceTurnInterrupted
    from ouroboros.task_results import load_task_result
    from ouroboros.utils import append_jsonl
    from supervisor import events, inline_carrier, queue

    # A real server whose boot spawn failed can admit via inline but no tick can take an awaiting row.
    monkeypatch.setattr(conversation_lane, "_ARMED_TABLE", id(workers.WORKERS) if armed else None)
    monkeypatch.setattr(conversation_lane, "_SPAWN_REFUSED", ["" if armed else "carrier_spawn_refused:OSError"])
    monkeypatch.setattr(queue, "INITIALIZED", True)
    monkeypatch.setattr(queue, "OWNER_PID", os.getpid())
    # Each parameter is a different Host. It must own a different event id:
    # registries stay discoverable while an earlier mocked carrier is alive.
    source_id = f"handoff:{'armed' if armed else 'unarmed'}:{busy}:{len(changes)}:{changes[-1]}"
    admission, event = _admission(), replace(_event(), source_event_id=source_id)
    tid = presence_runner.presence_turn_task_id(admission.binding_id, event.source_event_id)
    identity = presence_runner.presence_event_identity(admission.binding_id, event)
    registry = PresenceTurnExecutions()
    handed, publications, released, reads = [], [], [], []
    real_read = cancel_intents.read_active_intents
    bus = stdqueue.Queue()

    def publish(*, reason):
        assert not queue._queue_lock._is_owned()
        publications.append((reason, tid in workers.RUNNING))
        return True

    def read(root, **kwargs):
        assert not queue._queue_lock._is_owned()
        result = real_read(root, **kwargs)
        meta = workers.RUNNING.get(tid)
        if meta is None or meta.get("presence_handoff_refusal"):
            return result  # preflight and the locked withdrawal read must not mint a second Stop
        if len(reads) < len(changes):
            change = changes[len(reads)]
            for target in change if isinstance(change, tuple) else (change,):
                cancel_intents.request_cancel(root, tid if target == "turn" else target, source="owner")
        reads.append(set(result[0]))
        return result

    monkeypatch.setattr(queue, "publish_queue_snapshot", publish)
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda **kw: None)
    monkeypatch.setattr(cancel_intents, "read_active_intents", read)
    monkeypatch.setattr(inline_carrier, "start_inline_turn", lambda meta, **kw: handed.append((meta, kw)))
    monkeypatch.setattr(workers, "get_event_q", lambda: bus)
    acquisitions = []
    if busy == "queue":
        acquire = queue._queue_lock.acquire

        def busy_twice_per_request(*, blocking):
            assert blocking is False
            granted = len(acquisitions) >= 4 and acquire(blocking=False)
            acquisitions.append(granted)
            return granted

        monkeypatch.setattr(queue._queue_lock, "acquire", busy_twice_per_request)
    elif busy == "sidecar":
        lock = cancel_intents.cancellation_projection_lock

        def unavailable_twice(root, *, wait):
            assert not wait and not queue._queue_lock._is_owned()
            available = len(acquisitions) >= 2
            acquisitions.append(available)
            if not available:
                raise TimeoutError("cancel-intent projection lock unavailable")
            return lock(root, wait=wait)

        monkeypatch.setattr(cancel_intents, "cancellation_projection_lock", unavailable_twice)

    def start():
        return registry.start_or_dispatch(
            tid, identity=identity, reserve=lambda: True, release=lambda: released.append(tid),
            dispatch=lambda execution: dispatch_presence_turn(
                execution, drive_root=pool.root, skill_name="telegram-bot", admission=admission, event=event,
                event_payload=_payload(event), staged_files=[], gate_wait=True, managed_queue=True))

    if busy:
        for repeat in range(2):
            with pytest.raises(presence_runner.PresenceTurnNotStarted, match="retry the same event"):
                start()
            row = workers.RUNNING[tid]
            if repeat == 0:
                first = row
            assert row is first and row["worker_id"] is None and not handed
            assert row not in conversation_lane.awaiting_turns()  # even a now-ready lane cannot launch these facts
            assert registry.find(tid) is None and released == [tid] * (repeat + 1)
            assert publications == [("conversation_turn_admitted", True)]
        with pytest.raises(presence_runner.PresenceTurnNotStarted, match="turn did not start"):
            start()
        assert tid not in workers.RUNNING and registry.find(tid) is None and released == [tid] * 3
        assert acquisitions == ([False, False, False, False, True] if busy == "queue" else [False, False, True])
        assert publications == [("conversation_turn_admitted", True), ("conversation_turn_stop_projection_changed", False)]
        execution, started = start()
        assert started and len(handed) == 1 and handed[0][0] is workers.RUNNING[tid] and handed[0][0] is not first
        registry.settle_from_frame(execution, result=None)
    elif changes == ("other1", "other2", "turn"):
        with pytest.raises(PresenceTurnError) as stopped:
            start()
        assert stopped.value.code == "presence_turn_cancelled" and stopped.value.disposition == "retained"
        assert not handed and tid not in workers.RUNNING and released == [tid] and registry.find(tid) is None
        assert load_task_result(pool.root, tid, strict=True)["status"] == "cancelled"
        assert bus.get_nowait()["type"] == "task_done" and bus.empty()
    elif len(changes) >= 2 and "turn" not in changes:
        with pytest.raises(presence_runner.PresenceTurnNotStarted, match="turn did not start"):
            start()
        assert not handed and tid not in workers.RUNNING and registry.find(tid) is None
        assert released == [tid]
        assert publications == [("conversation_turn_admitted", True), ("conversation_turn_stop_projection_changed", False)]
    else:
        execution, started = start()
        assert started and registry.find(tid) is execution and not released
        assert publications == [("conversation_turn_admitted", True)]
        if "turn" in changes:
            assert not handed and workers.RUNNING[tid]["worker_id"] is None
            assert len(reads) == (1 if armed else len(changes) + 1)
            monkeypatch.setattr(cancel_intents, "read_active_intents", real_read)
            assert queue.cancel_task_custody(tid) == "cancelled"
            assert load_task_result(pool.root, tid, strict=True)["status"] == "cancelled"
            assert tid not in workers.RUNNING
            terminal = bus.get_nowait()
            assert terminal["type"] == "task_done" and terminal["task_id"] == tid and bus.empty()
            ctx = SimpleNamespace(DRIVE_ROOT=pool.root, RUNNING=workers.RUNNING, WORKERS=workers.WORKERS,
                                  append_jsonl=append_jsonl, bridge=SimpleNamespace(push_log=lambda _frame: None),
                                  persist_queue_snapshot=lambda **kw: None)
            if armed:
                assert not execution.initial.done() and not execution.result.done() and not released
                events._handle_task_done(terminal, ctx)
                for future in (execution.initial, execution.result):
                    with pytest.raises(PresenceTurnInterrupted):
                        future.result(timeout=0)
                assert released == [tid] and registry.find(tid) is None
            else:
                for future in (execution.initial, execution.result):
                    with pytest.raises(PresenceTurnError) as stopped:
                        future.result(timeout=0)
                    assert stopped.value.code == "presence_turn_cancelled" and stopped.value.disposition == "retained"
                assert released == [tid] and registry.find(tid) is None
                # A resend cannot start the degraded carrier. Give the late
                # observer a different in-memory holder as a separate race probe.
                with pytest.raises(PresenceTurnError) as resend:
                    start()
                assert resend.value.code == "presence_turn_cancelled" and not handed
                later, _ = registry.start_or_dispatch(
                    tid, identity=identity, reserve=lambda: True, release=lambda: released.append(tid),
                    dispatch=lambda execution: None)
                new_row = {"task": {"id": tid, "type": "presence"}, "lane": LANE_CONVERSATION, "worker_id": None}
                workers.RUNNING[tid] = new_row
                events._handle_task_done(terminal, ctx)
                assert workers.RUNNING[tid] is new_row and registry.find(tid) is later
                assert not later.initial.done() and not later.result.done() and released == [tid, tid]
                registry.settle_from_frame(later, result=None)
            return
        else:
            assert handed == [(workers.RUNNING[tid], {"executor": "inline_degraded", "reason": "carrier_spawn_refused:OSError",
                                                       "gate": ("", "absent", {})})]
            registry.settle_from_frame(execution, result=None)
    assert len(reads) == (4 if busy else min(3, len(changes) + 1))


@pytest.mark.parametrize("door", ["wrap-up", "inline-thread-refused"])
def test_stop_of_a_workerless_presence_is_durable_before_answering_the_host(pool, monkeypatch, door):
    import os
    from dataclasses import replace
    from threading import Event

    from ouroboros import cancel_intents
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.task_results import load_task_result
    from supervisor import inline_carrier, owner_stop, queue

    monkeypatch.setattr(conversation_lane, "_ARMED_TABLE", None)
    monkeypatch.setattr(conversation_lane, "_SPAWN_REFUSED", ["carrier_spawn_refused:OSError"])
    monkeypatch.setattr(queue, "INITIALIZED", True)
    monkeypatch.setattr(queue, "OWNER_PID", os.getpid())
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda **kw: None)
    bus = stdqueue.Queue()
    monkeypatch.setattr(workers, "get_event_q", lambda *a, **kw: bus)
    admission, event = _admission(), replace(_event(), source_event_id=f"failed-boot:{door}")
    tid = presence_runner.presence_turn_task_id(admission.binding_id, event.source_event_id)
    identity = presence_runner.presence_event_identity(admission.binding_id, event)
    registry = PresenceTurnExecutions()
    released, requests = [], []

    def start():
        return registry.start_or_dispatch(
            tid, identity=identity, reserve=lambda: True, release=lambda: released.append(tid),
            dispatch=lambda execution: dispatch_presence_turn(
                execution, drive_root=pool.root, skill_name="telegram-bot", admission=admission, event=event,
                event_payload=_payload(event), staged_files=[], gate_wait=True, managed_queue=True))

    def never_start(*args, **kwargs):
        pytest.fail("a stopped intake tried to start its body")

    if door == "wrap-up":
        from starlette.applications import Starlette
        from starlette.routing import Route
        from starlette.testclient import TestClient

        from ouroboros.gateway.tasks import api_task_cancel

        app = Starlette(routes=[Route("/api/tasks/{task_id}/cancel", api_task_cancel, methods=["POST"])])
        app.state.drive_root = pool.root
        acknowledged = Event()
        begin = owner_stop.begin_graceful_stop

        def observe_begin(task_id):
            requests.append(cancel_intents.active_intent(pool.root, task_id))
            try:
                begin(task_id)
            finally:
                acknowledged.set()

        def publish(*, reason):
            assert not queue._queue_lock._is_owned()
            assert reason == "conversation_turn_admitted" and workers.RUNNING[tid]["worker_id"] is None
            with TestClient(app) as client:
                response = client.post(f"/api/tasks/{tid}/cancel", json={"stop_policy": "finalize_then_cancel"})
            assert response.status_code == 202 and response.json()["cancel_state"] == "pending", response.text
            assert acknowledged.wait(5)
            return True

        monkeypatch.setattr(owner_stop, "begin_graceful_stop", observe_begin)
        monkeypatch.setattr(inline_carrier, "start_inline_turn", never_start)
        monkeypatch.setattr(queue, "publish_queue_snapshot", publish)
        execution, started = start()
        assert started and requests[0]["stop_policy"] == "finalize_then_cancel"
        for future in (execution.initial, execution.result):
            with pytest.raises(PresenceTurnError) as stopped:
                future.result(timeout=0)
            assert (stopped.value.code, stopped.value.disposition) == ("presence_turn_cancelled", "retained")
        assert not [entry for entry in drain_owner_entries(pool.root, tid, set()) if entry["kind"] == "finalize_now"]
    else:
        real_lock = cancel_intents.cancellation_projection_lock
        monkeypatch.setattr(queue, "publish_queue_snapshot", lambda **kw: True)

        def refuse_thread(_carrier):
            assert queue._queue_lock._is_owned() and workers.RUNNING[tid]["worker_id"] is not None
            raise RuntimeError("could not start a thread")

        def late_stop(root, *, wait):
            assert not queue._queue_lock._is_owned()
            if not requests:
                assert workers.RUNNING[tid]["worker_id"] is None  # the real inline failure unwound the slot
                requests.append(cancel_intents.request_cancel(root, tid, source="owner"))
            return real_lock(root, wait=wait)

        monkeypatch.setattr(inline_carrier.InlineCarrier, "start", refuse_thread)
        monkeypatch.setattr(cancel_intents, "cancellation_projection_lock", late_stop)
        with pytest.raises(PresenceTurnError) as stopped:
            start()
        assert (stopped.value.code, stopped.value.disposition) == ("presence_turn_cancelled", "retained")
        assert requests[0]["request_id"]

    assert load_task_result(pool.root, tid, strict=True)["status"] == "cancelled"
    assert cancel_intents.active_intent(pool.root, tid) is None
    assert tid not in workers.RUNNING and registry.find(tid) is None and released == [tid]
    terminal = bus.get_nowait()
    assert terminal["type"] == "task_done" and terminal["task_id"] == tid and bus.empty()
    with pytest.raises(PresenceTurnError) as resend:
        start()
    assert resend.value.code == "presence_turn_cancelled" and released == [tid, tid]


def test_wrap_up_settles_after_a_failed_boot_presence_retry_withdraws_the_row(pool, monkeypatch):
    import os
    from dataclasses import replace

    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros import cancel_intents
    from ouroboros.gateway.tasks import api_task_cancel
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.task_results import load_task_result
    from supervisor import inline_carrier, owner_stop, queue

    monkeypatch.setattr(conversation_lane, "_ARMED_TABLE", None)
    monkeypatch.setattr(conversation_lane, "_SPAWN_REFUSED", ["carrier_spawn_refused:OSError"])
    monkeypatch.setattr(queue, "INITIALIZED", True)
    monkeypatch.setattr(queue, "OWNER_PID", os.getpid())
    monkeypatch.setattr(queue, "FINALIZATION_GRACE_SEC", 120)
    monkeypatch.setattr(queue, "publish_queue_snapshot", lambda **kw: True)
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda **kw: None)
    bus = stdqueue.Queue()
    monkeypatch.setattr(workers, "get_event_q", lambda *args, **kw: bus)

    admission, event = _admission(), replace(_event(), source_event_id="wrap-up-after-retry-withdrawal")
    tid = presence_runner.presence_turn_task_id(admission.binding_id, event.source_event_id)
    identity = presence_runner.presence_event_identity(admission.binding_id, event)
    registry = PresenceTurnExecutions()
    released, handed = [], []

    def start():
        return registry.start_or_dispatch(
            tid, identity=identity, reserve=lambda: True, release=lambda: released.append(tid),
            dispatch=lambda execution: dispatch_presence_turn(
                execution, drive_root=pool.root, skill_name="telegram-bot", admission=admission, event=event,
                event_payload=_payload(event), staged_files=[], gate_wait=True, managed_queue=True))

    def refuse_thread(_carrier):
        assert workers.RUNNING[tid]["worker_id"] is not None
        raise RuntimeError("could not start a thread")

    def busy(*, blocking):
        assert not blocking
        return False

    with monkeypatch.context() as refusal:
        refusal.setattr(inline_carrier.InlineCarrier, "start", refuse_thread)
        refusal.setattr(queue._queue_lock, "acquire", busy)
        with pytest.raises(presence_runner.PresenceTurnNotStarted, match="still held"):
            start()
    refused_row = workers.RUNNING[tid]
    assert refused_row["presence_handoff_refusal"] and refused_row["worker_id"] is None
    assert registry.find(tid) is None and released == [tid]
    monkeypatch.setattr(inline_carrier, "start_inline_turn", lambda meta, **kw: handed.append(meta))

    request_cancel = cancel_intents.request_cancel

    def withdraw_before_intent(root, task_id, **kwargs):
        # HTTP already proved live ownership of the refused row. Let the exact
        # resend withdraw it before handing the HTTP request to the real writer.
        assert task_id == tid and kwargs["allow_settled_target"] is True
        assert workers.RUNNING[tid] is refused_row and cancel_intents.active_intent(root, tid) is None
        with pytest.raises(presence_runner.PresenceTurnNotStarted, match="turn did not start"):
            start()
        assert tid not in workers.RUNNING and not handed
        return request_cancel(root, task_id, **kwargs)

    monkeypatch.setattr(cancel_intents, "request_cancel", withdraw_before_intent)
    begin = owner_stop.begin_graceful_stop
    ingress = stdqueue.Queue()
    monkeypatch.setattr(owner_stop, "begin_graceful_stop", ingress.put)  # hold the pass for the pending-state check
    app = Starlette(routes=[Route("/api/tasks/{task_id}/cancel", api_task_cancel, methods=["POST"])])
    app.state.drive_root = pool.root
    with TestClient(app) as client:
        response = client.post(f"/api/tasks/{tid}/cancel", json={"stop_policy": "finalize_then_cancel"})
    assert response.status_code == 202 and response.json()["cancel_state"] == "pending", response.text
    assert ingress.get(timeout=5) == tid
    intent = cancel_intents.active_intent(pool.root, tid, strict=True)
    assert intent["source"] == "http_graceful" and intent["stop_policy"] == "finalize_then_cancel"
    with pytest.raises(presence_runner.PresenceTurnNotStarted, match="Stop custody changed or is pending"):
        start()
    assert tid not in workers.RUNNING and not handed and released == [tid] * 3

    begin(tid)  # no supervisor tick: the HTTP kick-off must drive the saved intent
    assert cancel_intents.active_intent(pool.root, tid, strict=True) is None
    assert load_task_result(pool.root, tid, strict=True) is None
    assert bus.empty() and not drain_owner_entries(pool.root, tid, set())
    events = map(json.loads, (pool.root / "logs" / "supervisor.jsonl").read_text().splitlines())
    assert [row["outcome"] for row in events if row.get("type") == "cancel_intent"
            and row.get("event") == "settled" and row.get("request_id") == intent["request_id"]] == ["not_found"]
    execution, started = start()
    assert started and handed == [workers.RUNNING[tid]] and handed[0] is not refused_row
    registry.settle_from_frame(execution, result=None)
    assert released == [tid] * 4


def test_an_owner_turns_intake_follows_its_own_loop_and_never_another_writers(tmp_path):
    """An owner turn's fact (``owner:<chat>``, its carrier's) moves with its loop's admission whatever the loop's
    metadata says; a fact another attempt or another process wrote stays as its writer left it."""
    import json

    from ouroboros.conversation_lease import (
        _intake_path,
        author_intake_accepting,
        follow_loop_admission,
        open_author_intake,
    )

    (tmp_path / "memory" / "owner_mailbox").mkdir(parents=True)
    loop = SimpleNamespace(task_id="main-turn", drive_root=tmp_path, task_metadata={}, task_attempt=None)
    assert open_author_intake(tmp_path, "main-turn", "owner:1", attempt=1)
    follow_loop_admission(loop, False)  # the final drain is about to read
    assert author_intake_accepting(tmp_path, "main-turn", "owner:1", attempt=1) is False
    follow_loop_admission(loop, True)  # a follow-up reopened its loop
    assert author_intake_accepting(tmp_path, "main-turn", "owner:1", attempt=1) is True
    follow_loop_admission(SimpleNamespace(**{**vars(loop), "task_attempt": 2}), False)  # not this attempt's loop
    assert author_intake_accepting(tmp_path, "main-turn", "owner:1", attempt=1) is True
    path = _intake_path(tmp_path, "main-turn")
    path.write_text(json.dumps({**json.loads(path.read_text()), "pid": 1}))
    follow_loop_admission(loop, False)  # another process's fact is its own
    assert json.loads(path.read_text())["accepting"] is True


def test_a_dead_carriers_intake_accepts_nothing_and_the_rows_end_closes_it(tmp_path):
    """A carrier that died before its release leaves ``accepting: true`` behind: the fact is its writer's, so a
    dead writer accepts nothing (an arrival would be swallowed), and the row's end in the server closes it."""
    import json
    import subprocess
    import sys

    from ouroboros.conversation_lease import author_intake_accepting, open_author_intake

    root = tmp_path
    (root / "memory" / "owner_mailbox").mkdir(parents=True)
    open_author_intake(root, "author-dead", "key")
    assert author_intake_accepting(root, "author-dead", "key")
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()  # reaped: its pid names no process now
    path = root / "memory" / "owner_mailbox" / "author-dead.intake.json"
    row = json.loads(path.read_text())
    row["pid"] = gone.pid
    path.write_text(json.dumps(row))
    assert not author_intake_accepting(root, "author-dead", "key"), "a dead writer reads no mail"
    open_author_intake(root, "author-live", "key")
    assert author_intake_accepting(root, "author-live", "key")
    handle_presence_turn_settled({"turn_id": "author-live", "physical_id": "author-live", "error": None, "result": None},
                                 SimpleNamespace(RUNNING={}, WORKERS={}, DRIVE_ROOT=root))
    assert not author_intake_accepting(root, "author-live", "key")
    assert not (root / "memory" / "owner_mailbox" / "author-live.intake.json").exists()


def test_the_intake_writers_liveness_is_the_platform_layers_probe(tmp_path, monkeypatch):
    """Review C3: the writer's liveness is ``platform_layer.pid_is_alive`` (OpenProcess on Windows), never a raw
    ``os.kill(pid, 0)``, which on Windows delivers CTRL_C_EVENT to the pid's console group and proves nothing."""
    import os

    from ouroboros import platform_layer
    from ouroboros.conversation_lease import author_intake_accepting, open_author_intake

    (tmp_path / "memory" / "owner_mailbox").mkdir(parents=True)
    open_author_intake(tmp_path, "author", "key")  # written by this (live) process
    probed = []
    monkeypatch.setattr(platform_layer, "pid_is_alive", lambda pid: probed.append(pid) or False)
    assert not author_intake_accepting(tmp_path, "author", "key")
    assert probed == [os.getpid()]
    monkeypatch.setattr(platform_layer, "pid_is_alive", lambda pid: True)
    assert author_intake_accepting(tmp_path, "author", "key")


def test_a_presence_turn_whose_carrier_ended_unreported_settles_at_its_published_terminal(tmp_path):
    """Review C2: a Stop's custody kill (or a crash, or a pool stop) ends a Presence carrier before its
    ``presence_turn_settled`` frame. The server's published terminal (the ``task_done`` dispatch, once the row left
    RUNNING) settles the Host waiter with a typed retry: its in-flight reservation returns, and a retry of the same
    event starts a fresh execution instead of joining the dead one forever. A turn its carrier already settled
    keeps its own answer: the terminal finds no live waiter to overwrite."""
    from ouroboros.presence_executions import PresenceTurnInterrupted
    from ouroboros.task_results import write_task_result
    from ouroboros.utils import append_jsonl
    from supervisor import events

    (tmp_path / "memory" / "owner_mailbox").mkdir(parents=True)
    metadata = {"source": "presence", "presence": {"binding_id": "b"}}
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}, WORKERS={}, append_jsonl=append_jsonl,
                          bridge=SimpleNamespace(push_log=lambda _frame: None),
                          persist_queue_snapshot=lambda reason="": None)
    registry, released = PresenceTurnExecutions(), []

    def start(turn_id):
        return registry.start_or_dispatch(turn_id, identity="i", reserve=lambda: True,
                                          release=lambda: released.append(turn_id), dispatch=lambda execution: None)

    killed, started = start("pres-killed")
    assert started and registry.live() == ["pres-killed"]
    write_task_result(tmp_path, "pres-killed", "cancelled", result="Running task cancelled and worker terminated.",
                      metadata=metadata)  # the custody's terminal; the row already left RUNNING
    events._handle_task_done({"task_id": "pres-killed", "status": "cancelled", "task_type": "presence",
                              "chat_id": 5}, ctx)
    with pytest.raises(PresenceTurnInterrupted):
        killed.result.result(timeout=1)
    assert released == ["pres-killed"] and registry.live() == []
    retry, started_again = start("pres-killed")
    assert started_again and retry is not killed  # the resend is admitted afresh; its durable row answers it

    answered, _ = start("pres-answered")
    handle_presence_turn_settled({"turn_id": "pres-answered", "physical_id": "pres-answered", "error": None,
                                  "result": {"outcome": "message", "text": "hello", "task_id": "pres-answered"}}, ctx)
    write_task_result(tmp_path, "pres-answered", "completed", result="hello", metadata=metadata)
    events._handle_task_done({"task_id": "pres-answered", "status": "completed", "task_type": "presence",
                              "chat_id": 5}, ctx)
    assert answered.result.result(timeout=1).text == "hello" and released.count("pres-answered") == 1


def test_the_carrier_takes_the_hosts_admitted_signal_facts_by_value():
    """Review K2: the Host admits ``WAKE_FACTS`` plus the authenticated connector's declared signals (its live
    publication, in the server). The seed carries the facts the Host admitted, and the carrier's re-admission
    honours them by value, never its own process's registry; a fact nobody vouched for is still refused."""
    from dataclasses import replace

    from ouroboros.presence_events import presence_turn_event

    event = replace(_event(), facts=("mention", "signal.words"))
    payload = {"source_event_id": event.source_event_id, "provider": event.provider, "account_id": event.account_id,
               "conversation_id": event.conversation_id, "thread_id": event.thread_id,
               "conversation_key": event.conversation_key, "actor": dict(event.actor),
               "conversation": dict(event.conversation), "message": dict(event.message), "text": event.text,
               "facts": list(event.facts)}
    seed = presence_seed_task(admission=_admission(), event=event, skill_name="telegram-bot", event_payload=payload,
                              staged_files=[], gate_wait=False)
    vouched = seed[PRESENCE_RUN_KEY]["vouched_facts"]
    assert vouched == ["mention", "signal.words"]
    readmitted = presence_turn_event(seed[PRESENCE_RUN_KEY]["event"], _admission(), vouched_facts=vouched)
    assert readmitted.facts == ("mention", "signal.words")
    with pytest.raises(PresenceTurnError) as refused:
        presence_turn_event(seed[PRESENCE_RUN_KEY]["event"], _admission())
    assert refused.value.code == "presence_payload_invalid"


def test_the_carrier_takes_the_words_the_host_read_for_its_facts_by_value(tmp_path, monkeypatch):
    """A focus names its kinds in its connector's declared words (``focus.matched_labels``): the Host's door reads them
    onto its admission and the seed carries that map whole, by value, since attention also matches kinds the event
    never names (``from_bot`` from its author, ``any_message``). The carrier's re-admission, whose process has no
    registry, takes the map; its focus keeps the words of the kinds it matched, explicit or implicit, and no others."""
    from dataclasses import replace

    from ouroboros import presence_admission
    from ouroboros.places import Place, WakeItem
    from ouroboros.presence_context import focus_metadata

    place = Place(place_id="place-1", connector="telegram-bot", provider="telegram", account_id="bot-1",
                  conversation_id="room-1", thread_id="topic-1",
                  wakes=tuple(WakeItem(fact, "owner") for fact in ("signal.words", "from_bot", "any_message")))
    monkeypatch.setattr(presence_admission, "admit_presence_turn",  # its place, and no words of its own
                        lambda **_kw: replace(_admission(), place=place))
    seen = {}

    def module_runner(*, admission, event, **_kw):  # what the runner's focus reads (``presence_runner._build_task``)
        seen["words"], seen["focus"] = admission.fact_labels, focus_metadata(admission, event, "t", 1)["focus"]
        return PresenceTurnResult(outcome="silent", text="", task_id="t")

    monkeypatch.setattr(presence_carrier, "run_presence_turn", module_runner)
    words = {"signal.words": "Words you chose appear", "from_bot": "Written by a bot",
             "any_message": "Anything said here", "direct_message": "Mail to you"}
    declared = dict(words)
    event = replace(_event(), facts=("mention", "signal.words"), actor={**_event().actor, "is_bot": True})
    seed = presence_seed_task(admission=replace(_admission(), fact_labels=words), event=event,
                              skill_name="telegram-bot", event_payload={**_payload(event), "facts": list(event.facts)},
                              staged_files=[], gate_wait=False)
    words.clear()  # the door's own map: the seed already holds its copy
    frames = stdqueue.Queue()
    presence_carrier.carry_presence_turn(json.loads(json.dumps(seed)), frames, tmp_path, tmp_path)
    assert frames.get_nowait()["error"] is None
    assert seen["focus"]["matched_wakes"] == ["signal.words", "from_bot", "any_message"], seen["focus"]
    assert seen["focus"].get("matched_labels") == {fact: declared[fact] for fact in seen["focus"]["matched_wakes"]}
    assert seen["words"] == seed[PRESENCE_RUN_KEY]["fact_labels"] == declared


def test_a_version_2_event_finding_the_gate_busy_is_refused_before_any_lane_admission(lane, monkeypatch):
    """Review M11: version 2 never waits in the gate. A busy gate is refused before the lane admits anything (no
    row, no barrier, no spare claimed, no carrier spawned) with base's answer: the busy resource named, retry
    after 1 s for the conversation and 5 s for the active-turn cap; a free gate admits the turn as usual."""
    from ouroboros.conversation_lease import PresenceTurnGate

    monkeypatch.setenv("OUROBOROS_PRESENCE_MAX_ACTIVE", "1")
    admission, event = _admission(), _event()
    other_process = PresenceTurnGate(1, state_root=lane.root / "state")  # another process's view of the same files

    def dispatch_v2():
        registry = PresenceTurnExecutions()
        turn_id = presence_runner.presence_turn_task_id(admission.binding_id, event.source_event_id)
        return registry.start_or_dispatch(
            turn_id, identity="id-v2", reserve=lambda: True, release=lambda: None,
            dispatch=lambda execution: dispatch_presence_turn(
                execution, drive_root=lane.root, skill_name="telegram-bot", admission=admission, event=event,
                event_payload=_payload(event), staged_files=[], gate_wait=False))

    for held_key, busy, retry_after in ((event.conversation_key, "conversation", 1), ("chat:a:other:", "capacity", 5)):
        holder = other_process.acquire(held_key)
        try:
            with pytest.raises(PresenceTurnError) as refused:
                dispatch_v2()
        finally:
            holder.release()
        assert (refused.value.code, refused.value.field, refused.value.retry_after) == (
            "presence_capacity_full", busy, retry_after)
        assert not _lane_rows() and lane.spare.busy_task_id is None and lane.spare.in_q.empty()
    execution, started = dispatch_v2()
    assert started and len(_lane_rows()) == 1


def _lane_rows():
    return [meta for meta in workers.RUNNING.values() if meta.get("lane") == LANE_CONVERSATION]


def test_a_carried_presence_author_gets_no_generic_owner_wait_and_parks_its_review_through_the_carrier(
        tmp_path, monkeypatch):
    """Review M9: a Presence agent never holds the generic owner-wait capability (no sleep, detach, owner Pause or
    budget pause: those rails gate on it). The carrier's pooled wait reaches only the qualified review/private
    question park, through the turn's lease."""
    from ouroboros import agent as agent_module, presence_admission

    seen = {}
    monkeypatch.setattr(presence_admission, "admit_presence_turn", lambda **_kw: _admission())
    monkeypatch.setattr(agent_module, "make_agent", lambda **_kw: SimpleNamespace(owner_wait_callback=None))

    def module_runner(*, agent_factory, admitted, **_kw):  # the carrier's own runner path, with its factory
        agent = agent_factory(repo_dir=str(tmp_path), drive_root=str(tmp_path), event_queue=None)
        seen.update(generic=agent.owner_wait_callback, review=getattr(admitted, "review_wait", None))
        return PresenceTurnResult(outcome="silent", text="", task_id="t")

    monkeypatch.setattr(presence_carrier, "run_presence_turn", module_runner)
    pooled_wait = object()
    task = presence_seed_task(admission=_admission(), event=_event(), skill_name="telegram-bot",
                              event_payload=_payload(_event()), staged_files=[], gate_wait=False)
    frames = stdqueue.Queue()
    presence_carrier.carry_presence_turn(task, frames, tmp_path, tmp_path, owner_wait_callback=pooled_wait)
    assert seen == {"generic": None, "review": pooled_wait}
    settled = [frame for frame in list(frames.queue) if frame.get("type") == "presence_turn_settled"]
    assert len(settled) == 1 and settled[0]["error"] is None


def test_a_durable_intake_follows_its_loops_admission_under_the_mail_lock(tmp_path, monkeypatch):
    """Review M10: the loop's admission transitions move a Presence author's durable intake (closed before the final
    drain, reopened for a follow-up); only the writer's own process moves its fact, a non-Presence turn has none,
    and open/close honour the mail lock (an unordered open is refused, a close never leaves the fact standing)."""
    import contextlib
    import json

    from ouroboros import task_custody
    from ouroboros.conversation_lease import (
        _intake_path, accept_author_mail, close_author_intake, follow_loop_admission, open_author_intake,
    )

    (tmp_path / "memory" / "owner_mailbox").mkdir(parents=True)
    appended = []

    def append(admit=None):
        if admit is not None and not admit():
            return False
        appended.append(1)
        return True

    author = SimpleNamespace(task_id="author-m10", drive_root=tmp_path, task_metadata={"presence": {"binding_id": "b"}})
    assert open_author_intake(tmp_path, "author-m10", "key") is True
    follow_loop_admission(author, False)  # the final drain is about to read
    assert accept_author_mail(tmp_path, "author-m10", "key", append) is False and appended == []
    follow_loop_admission(author, True)  # an owner follow-up reopened the loop
    assert accept_author_mail(tmp_path, "author-m10", "key", append) is True and appended == [1]
    follow_loop_admission(SimpleNamespace(task_id="author-m10", drive_root=tmp_path, task_metadata={}), False)
    assert accept_author_mail(tmp_path, "author-m10", "key", append) is True  # a non-Presence turn moves nothing
    path = _intake_path(tmp_path, "author-m10")
    path.write_text(json.dumps({**json.loads(path.read_text()), "pid": 1}))
    follow_loop_admission(author, False)
    assert json.loads(path.read_text())["accepting"] is True  # another process's fact is its own
    close_author_intake(tmp_path, "author-m10")

    monkeypatch.setattr(task_custody, "task_mail_lock", lambda *_a, **_k: contextlib.nullcontext(False))
    assert open_author_intake(tmp_path, "author-unordered", "key") is False
    assert not _intake_path(tmp_path, "author-unordered").exists()
    _intake_path(tmp_path, "author-held").write_text('{"accepting": true, "conversation_key": "key", "pid": 1}')
    assert close_author_intake(tmp_path, "author-held") is False and not _intake_path(tmp_path, "author-held").exists()
