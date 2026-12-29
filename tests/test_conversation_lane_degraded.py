"""The degraded executor is chosen only on a physical fact, runs the same worker body on a server
thread, and is disclosed (owner decision 2A; E7).

A refused carrier spawn or a repo-writer marker window runs the admitted turn inline with the
owner's notice, a journal row and a vitals count; a merely busy lane leaves the row awaiting its
carrier. A live call is the other inline executor (``executor=inline_call``), named in its row.
A Presence author's pseudo-slot is negative: the boot's old-workers stop leaves a live one its turn
and row while the pool starts beside it; every other stop takes it.
"""

import json
import threading
import time
from types import SimpleNamespace

import pytest

from ouroboros.task_carrier import EXECUTOR_INLINE_CALL, EXECUTOR_INLINE_DEGRADED, LANE_CONVERSATION
from supervisor import conversation_lane, inline_carrier, worker_chat_lane, workers
from tests.test_owner_wait_pool import InputQueue, Process, pool as pool  # noqa: F401 -- fixture
from tests.worker_pool_support import affirm_ready

_REAL_THREAD = threading.Thread  # captured at collection: the pool fixture stubs the lifecycle's threads
_REAL_LANE_RECONCILE = conversation_lane.reconcile_conversation_lane  # the shared pool fixture stubs it
_REAL_WRITER_GATE = workers.repo_writer_admission_closed


class Actor:
    def __init__(self):
        self.ran, self.owner_wait_callback, self._event_queue = [], None, None
        self.env = SimpleNamespace(drive_root=None, drive_path=lambda rel: None)

    def handle_task(self, task):
        self.ran.append(task)
        return [{"type": "task_done", "task_id": task["id"], "chat_id": task["chat_id"], "status": "completed"}]


@pytest.fixture
def degraded(pool, monkeypatch):
    from supervisor import message_bus

    sent = []
    monkeypatch.setattr(message_bus, "_BRIDGE", SimpleNamespace(send_chat_action=lambda *a, **k: None,
                                                                 broadcast=lambda m: None, push_log=lambda *a, **k: None))
    monkeypatch.setattr(workers, "send_with_budget", lambda *a, **k: sent.append((a, k)))
    monkeypatch.setattr(conversation_lane, "_ARMED_TABLE", id(workers.WORKERS))
    monkeypatch.setattr(conversation_lane, "_SPAWN_REFUSED", [""])  # a fresh generation records no refusal
    monkeypatch.setattr(conversation_lane, "_SPAWN_RETRY_AT", 0.)
    actor = Actor()
    monkeypatch.setattr(workers, "_get_chat_agent", lambda: actor)
    monkeypatch.setattr(inline_carrier, "_INLINE", type(inline_carrier._INLINE)(maxlen=50))
    monkeypatch.setattr(inline_carrier, "threading", SimpleNamespace(Thread=_REAL_THREAD))  # a real carrier thread
    monkeypatch.setattr(inline_carrier, "_DEGRADED_TOTAL", [0])
    (pool.root / "logs").mkdir(parents=True, exist_ok=True)
    pool.actor, pool.sent = actor, sent
    return pool


def _inline_slot():
    return next((w for w in workers.WORKERS.values() if w.executor == EXECUTOR_INLINE_DEGRADED), None)


def _await_inline(slot):
    slot.proc.join(10)
    assert not slot.proc.is_alive()


@pytest.mark.parametrize("fact", ["spawn_refused", "marker_window"])
def test_a_physical_fact_runs_the_turn_inline_and_discloses_it(degraded, monkeypatch, fact):
    # A fast actor can retire before admission returns. Observe its slot at the actual start.
    started, start = [], inline_carrier.InlineCarrier.start

    def observe(carrier):
        started.append(_inline_slot())
        start(carrier)

    monkeypatch.setattr(inline_carrier.InlineCarrier, "start", observe)
    if fact == "spawn_refused":
        monkeypatch.setattr(conversation_lane, "_SPAWN_REFUSED", ["carrier_spawn_refused:OSError"])
    else:
        from supervisor import update_merge

        monkeypatch.setattr(workers, "repo_writer_admission_closed", _REAL_WRITER_GATE)
        monkeypatch.setattr(update_merge, "read_update_tx_strict", lambda: ("valid", {"phase": "assisted_resolution"}))
    worker_chat_lane.handle_chat_direct(1, "hello", None, task_metadata={"client_message_id": "cm-d"})
    [slot] = started
    assert slot is not None and slot.lane == LANE_CONVERSATION and slot.proc.pid is None
    _await_inline(slot)
    assert degraded.actor.ran and degraded.actor.ran[0]["text"] == "hello"
    assert "task_contract" in degraded.actor.ran[0]  # the same first step a carrier runs
    tid = degraded.actor.ran[0]["id"]
    meta = workers.RUNNING[tid]
    assert meta["executor"] == EXECUTOR_INLINE_DEGRADED and meta["task"]["_execution_owner"]["executor"] == EXECUTOR_INLINE_DEGRADED
    assert slot.wid not in workers.WORKERS  # the pseudo-slot ends with its thread
    vitals = inline_carrier.inline_vitals()
    assert vitals["degraded_total"] == 1 and vitals["inline_executions"][-1]["task_id"] == tid
    reason = vitals["inline_executions"][-1]["reason"]
    assert reason == ("carrier_spawn_refused:OSError" if fact == "spawn_refused" else "repo_writer_gate_closed")
    notice = [k for a, k in degraded.sent if k.get("progress_meta", {}).get("task_incident") == "conversation_degraded_executor"]
    assert len(notice) == 1
    rows = [json.loads(line) for line in (degraded.root / "logs" / "supervisor.jsonl").read_text().splitlines()]
    assert [row["executor"] for row in rows if row["type"] == "conversation_inline_executor"] == [EXECUTOR_INLINE_DEGRADED]


def test_a_busy_lane_never_selects_the_degraded_executor(degraded):
    busy = workers.Worker(5, Process(5005), InputQueue(), lane=LANE_CONVERSATION, busy_task_id="other")
    affirm_ready(busy)
    workers.WORKERS[5] = busy
    worker_chat_lane.handle_chat_direct(1, "hello", None, task_metadata={"client_message_id": "cm-b"})
    assert _inline_slot() is None and not degraded.actor.ran
    meta = next(m for m in workers.RUNNING.values() if m.get("lane") == LANE_CONVERSATION and m["task"]["text"] == "hello")
    assert meta["worker_id"] is None  # awaiting its carrier: the next ready one, or the spare being replenished
    assert inline_carrier.inline_vitals()["degraded_total"] == 0


def test_a_booting_spare_is_a_carrier_that_will_come(degraded, monkeypatch):
    monkeypatch.setattr(conversation_lane, "_SPAWN_REFUSED", ["carrier_spawn_refused:OSError"])
    booting = workers.Worker(6, Process(5006), InputQueue(), lane=LANE_CONVERSATION, reaping=True, booting=True)
    workers.WORKERS[6] = booting
    worker_chat_lane.handle_chat_direct(1, "hello", None, task_metadata={"client_message_id": "cm-c"})
    assert _inline_slot() is None and not degraded.actor.ran


def test_under_the_project_fence_the_tick_still_starts_a_waiting_turns_executor(degraded, monkeypatch):
    """S43 defect 1: the lane is independent of the project pool's exhaustion fence. Under the fence the tick
    reconciles the lane all the same: the lane's refused spawn is noticed and the waiting turn's degraded
    executor starts, instead of the owner's hello waiting forever beside a fenced pool."""
    from supervisor import worker_pool_lifecycle

    monkeypatch.setattr(workers, "_WORKER_POOL_DISABLED_REASON", "worker_readiness_exhausted")
    monkeypatch.setattr(workers, "load_state", lambda: {"owner_chat_id": 1})
    monkeypatch.setattr(conversation_lane, "reconcile_conversation_lane", _REAL_LANE_RECONCILE)
    busy = workers.Worker(5, Process(5005), InputQueue(), lane=LANE_CONVERSATION, busy_task_id="other")
    affirm_ready(busy)
    workers.WORKERS[5] = busy

    def refused(*_a, **_k):
        raise OSError("fork refused")

    monkeypatch.setattr(worker_pool_lifecycle, "_spawn_worker_slot", refused)
    worker_chat_lane.handle_chat_direct(1, "hello", None, task_metadata={"client_message_id": "cm-fence"})
    meta = next(m for m in workers.RUNNING.values() if m.get("lane") == LANE_CONVERSATION and m["task"]["text"] == "hello")
    assert meta["worker_id"] is None and not degraded.actor.ran  # awaiting: a busy lane is no physical fact
    workers.assign_tasks()  # the tick under the fence: the lane is reconciled, the refusal is now the fact
    deadline = time.time() + 10
    while not degraded.actor.ran and time.time() < deadline:
        time.sleep(0.02)
    assert degraded.actor.ran and degraded.actor.ran[0]["text"] == "hello"
    assert meta["executor"] == EXECUTOR_INLINE_DEGRADED
    assert inline_carrier.inline_vitals()["inline_executions"][-1]["reason"] == "carrier_spawn_refused:OSError"
    for slot in list(workers.WORKERS.values()):  # the executor's thread ends with its pseudo-slot
        if slot.executor == EXECUTOR_INLINE_DEGRADED:
            slot.proc.join(10)


def test_the_degraded_executor_is_a_health_and_runtime_vitals_fact(degraded, monkeypatch):
    """Owner decision 2A: the degraded executor is a fact of /api/health (in memory) and of the Runtime
    vitals the mind reads (from the journal row the disclosure wrote), not only a chat notice."""
    import asyncio
    import json as _json

    from ouroboros.context_runtime_facts import vitals_fact
    from ouroboros.gateway import state as gateway_state

    monkeypatch.setattr(conversation_lane, "_SPAWN_REFUSED", ["carrier_spawn_refused:OSError"])
    worker_chat_lane.handle_chat_direct(1, "hello", None, task_metadata={"client_message_id": "cm-v"})
    slot = _inline_slot()
    _await_inline(slot)
    tid = degraded.actor.ran[0]["id"]
    fact = inline_carrier.inline_executors_fact()
    assert fact["degraded_total"] == 1 and fact["recent"][-1]["task_id"] == tid
    assert fact["recent"][-1]["executor"] == EXECUTOR_INLINE_DEGRADED
    monkeypatch.setattr(gateway_state, "_live_boot", lambda request: {"phase": "serving"})
    health = _json.loads(asyncio.run(gateway_state.api_health(SimpleNamespace())).body)
    assert health["inline_executors"]["degraded_total"] == 1 and health["inline_executors"]["recent"][-1]["task_id"] == tid
    vitals = vitals_fact(degraded.root, observed_at="2026-11-02T12:00:00+00:00")
    assert vitals is not None and any(EXECUTOR_INLINE_DEGRADED in line and tid in line for line in vitals["inline_executors"])


def test_a_degraded_executor_whose_thread_cannot_start_leaves_the_row_admitted_and_no_pseudo_slot(degraded, monkeypatch):
    """A process that can start no thread ran nothing: the pseudo-slot and the activity entry leave, the row
    is admitted and awaiting again (its owner record names the worker executor), and the caller learns it by
    type (``InlineExecutorUnavailable``) instead of a bound row whose executor never ran."""
    from ouroboros.task_carrier import EXECUTOR_WORKER
    from supervisor.active_activity import get_direct_activity_registry
    from supervisor.conversation_lane import admit_turn

    class Refusing:
        def __init__(self, *args, **kwargs):
            self.name = kwargs.get("name", "")

        def start(self):
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(inline_carrier, "threading", SimpleNamespace(Thread=Refusing))
    from supervisor.conversation_lane import publish_awaiting_rows

    task = {"id": "t-unstarted", "chat_id": 1, "text": "hello", "metadata": {}}
    with workers._queue_lock:
        meta = admit_turn(task, chat_id=1, client_message_id="cm-u")
    assert publish_awaiting_rows()  # the admission's barrier, outside Q, before any executor may hold the row
    with workers._queue_lock:
        with pytest.raises(inline_carrier.InlineExecutorUnavailable):
            inline_carrier.start_inline_turn(meta, executor=EXECUTOR_INLINE_DEGRADED, reason="pool_not_started")
    assert workers.RUNNING["t-unstarted"] is meta and meta["worker_id"] is None and "executor" not in meta
    assert meta["task"]["_execution_owner"]["executor"] == EXECUTOR_WORKER
    assert _inline_slot() is None and get_direct_activity_registry().get("t-unstarted") is None


@pytest.mark.parametrize("chat_id", [1, 93])
def test_owner_turn_stays_preparing_when_degraded_thread_cannot_start(degraded, monkeypatch, chat_id):
    from os import getpid

    from supervisor import message_bus, queue

    monkeypatch.setattr(queue, "INITIALIZED", True)
    monkeypatch.setattr(queue, "OWNER_PID", getpid())
    monkeypatch.setattr(queue, "QUEUE_PUBLICATION", None)
    monkeypatch.setattr(conversation_lane, "_SPAWN_REFUSED", ["carrier_spawn_refused:OSError"])
    actions = []
    monkeypatch.setattr(message_bus.get_bridge(), "send_chat_action", lambda *a, **k: actions.append((a, k)))

    def refuse_start(_carrier):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(inline_carrier.InlineCarrier, "start", refuse_start)
    meta = worker_chat_lane.handle_chat_direct(chat_id, "hello", task_metadata={"client_message_id": "cm-retry"})
    assert meta is not None and meta["worker_id"] is None and not meta.get("_unpublished")
    tid = meta["task"]["id"]
    assert not degraded.sent, "no terminal failure and no notice of inline execution"
    assert [(args, facts["activity_id"], facts["phase"]) for args, facts in actions] == [
        ((chat_id, "typing"), tid, "preparing")]
    assert not degraded.actor.ran and inline_carrier.inline_vitals()["degraded_total"] == 0
    [row] = conversation_lane.lane_turn_rows()
    assert (row["chat_id"], row["client_message_id"], row["phase"], row["carrier"]) == (
        chat_id, "cm-retry", "preparing", "awaiting")

    spare = _ready_spare()
    workers.WORKERS[spare.wid] = spare
    with workers._queue_lock:
        assert conversation_lane.dispatch_awaiting_turns() == 1
        assert conversation_lane.dispatch_awaiting_turns() == 0
    assert spare.in_q.get_nowait()["id"] == tid and spare.in_q.empty()
    assert conversation_lane.lane_turn_rows()[0]["phase"] == "working"



# ---- a live call's row is the inline executor's from admission to bind (review F1) ------------------------------

@pytest.mark.parametrize("thread_refused", [True, False])
def test_live_call_withdrawal_only_answers_not_started_with_thread_refusal(degraded, monkeypatch, thread_refused):
    from ouroboros import call_peers, live_conversation
    from supervisor import message_bus

    class Turn:
        model = "synthetic"
        spec = SimpleNamespace(call_id="call-unbound")

    closed, actions = [], []
    monkeypatch.setattr(live_conversation, "LiveConversationTurn", Turn)
    monkeypatch.setattr(call_peers, "close_hub", lambda call_id, reason, **_: closed.append((call_id, reason)))
    monkeypatch.setattr(message_bus.get_bridge(), "send_chat_action", lambda *a, **k: actions.append((a, k)))

    def refuse(*_args, **_kwargs):
        raise RuntimeError("synthetic executor failure")

    if thread_refused:
        monkeypatch.setattr(inline_carrier.InlineCarrier, "start", refuse)  # real producer types physical nonstart
    else:
        monkeypatch.setattr(inline_carrier, "start_inline_turn", refuse)  # no such evidence at this boundary

    worker_chat_lane.handle_chat_direct(1, "hello", task_metadata={"client_message_id": "cm-call"}, realtime_turn=Turn())
    assert closed == [("call-unbound", "call_start_failed")]
    assert not degraded.actor.ran and conversation_lane.lane_turn_rows() == []
    assert inline_carrier.inline_vitals()["inline_executions"] == []
    [(args, action)] = actions
    [(_, terminal)] = degraded.sent
    assert args == (1, "typing") and action["client_message_id"] == "cm-call"
    assert terminal["task_id"] == action["activity_id"] and terminal["task_id"] not in workers.RUNNING
    assert (action["phase"], terminal["system_type"]) == (
        ("preparing", "task_not_started") if thread_refused else ("thinking", "task_error"))


def _ready_spare(wid=5):
    spare = workers.Worker(wid, Process(5000 + wid), InputQueue(), lane=LANE_CONVERSATION, busy_task_id=None)
    affirm_ready(spare)
    workers.WORKERS[wid] = spare
    return spare


@pytest.fixture
def draining(degraded, monkeypatch):
    """Apply closes and finishes its real empty-registry drain between publication and binding."""
    from supervisor import active_activity, worker_process

    for name in ("_repo_writer_gate_reason", "_repo_writer_return_id"):
        monkeypatch.setattr(workers, name, "")
    monkeypatch.setattr(workers, "_repo_writer_gate_owner", None)
    monkeypatch.setattr(workers, "_repo_writer_boot_quiz_proof", None)
    monkeypatch.setattr(workers, "repo_writer_admission_closed", _REAL_WRITER_GATE)
    monkeypatch.setattr(conversation_lane, "reconcile_conversation_lane", _REAL_LANE_RECONCILE)
    monkeypatch.setattr(conversation_lane, "_SPAWN_REFUSED", ["carrier_spawn_refused:OSError"])
    monkeypatch.setattr(worker_process, "run_worker_task", lambda agent, task, **kw: degraded.actor.ran.append(task))
    registry = active_activity.get_direct_activity_registry()
    register, publish = registry.register, conversation_lane.publish_awaiting_rows
    degraded.binds = []

    def observe(*args, **kwargs):
        degraded.binds.append((args[0], workers._queue_lock._is_owned(), workers._repo_writer_gate_lock._is_owned()))
        return register(*args, **kwargs)

    def close():
        workers.close_repo_writer_admission("managed_update:smart", "apply")
        assert workers.drain_repo_writers(timeout=0) == []

    def publish_then_close():
        assert not workers._queue_lock._is_owned() and not workers._repo_writer_gate_lock._is_owned()
        result = publish()
        if not degraded.drained:
            close()
            degraded.drained = True
        return result

    degraded.drained = False
    monkeypatch.setattr(registry, "register", observe)
    monkeypatch.setattr(conversation_lane, "publish_awaiting_rows", publish_then_close)
    return degraded


@pytest.mark.parametrize("door", ["admission", "tick", "process", "failed_boot_presence"])
def test_drained_update_cannot_gain_a_late_conversation_writer(draining, monkeypatch, door):
    from supervisor import queue

    presence = door == "failed_boot_presence"
    if presence:
        monkeypatch.setattr(conversation_lane, "_ARMED_TABLE", None)
    task = {"id": "late", "chat_id": 1, "text": "once", "_is_direct_chat": True}
    if presence:
        task.update(_presence_turn=True, _presence_run={"request_waits": True})
    spare = _ready_spare() if door == "process" else None
    with queue._queue_lock, workers._repo_writer_gate_lock:
        meta = conversation_lane.admit_turn(task, chat_id=1)
    if door == "tick":
        conversation_lane.replenish_after_claim()
    elif presence:
        with pytest.raises(conversation_lane.ConversationAdmissionUnconfirmed):
            conversation_lane.dispatch_admitted_turn(meta)
    else:
        conversation_lane.dispatch_admitted_turn(meta)
    assert draining.drained and not draining.binds and not draining.actor.ran
    assert meta["worker_id"] is None and "_unpublished" not in meta
    if presence:
        assert "late" not in workers.RUNNING  # a failed boot has no tick. Its Host can retry this event.
        return
    conversation_lane.replenish_after_claim()
    assert workers.RUNNING["late"] is meta and not draining.binds and not draining.created
    assert meta["task"]["_execution_owner"]["executor"] == "worker"
    if spare is None:
        spare = _ready_spare()
    assert spare.in_q.empty()
    assert workers.open_repo_writer_admission("managed_update:smart")
    for _ in range(2):
        conversation_lane.replenish_after_claim()
    assert meta["worker_id"] == spare.wid and spare.in_q.get_nowait()["id"] == "late" and spare.in_q.empty()


def test_drained_update_refuses_and_closes_a_call_reserved_before_the_drain(draining, monkeypatch):
    from ouroboros import call_peers, live_conversation

    class Turn:
        model = "synthetic"
        spec = SimpleNamespace(call_id="late-call")

    closed = []
    monkeypatch.setattr(live_conversation, "LiveConversationTurn", Turn)
    monkeypatch.setattr(call_peers, "close_hub", lambda call_id, reason, **_: closed.append((call_id, reason)))
    worker_chat_lane.handle_chat_direct(1, "call", task_metadata={"client_message_id": "late-call"}, realtime_turn=Turn())
    assert draining.drained and closed == [("late-call", "call_start_failed")]
    assert not draining.binds and not draining.actor.ran and not conversation_lane.lane_turn_rows()
    assert not workers.PENDING and _inline_slot() is None
    assert [sent["system_type"] for _, sent in draining.sent] == ["task_not_started"]


def test_resolver_window_still_binds_a_chat_under_both_locks(draining, monkeypatch):
    from supervisor import update_merge

    draining.drained = True  # this latch belongs to the resolver, not the destructive drain
    tx = {"task_id": "resolver", "phase": "assisted_resolution", "attempt_id": "one"}
    def read():
        assert not workers._queue_lock._is_owned()
        return "valid", tx

    monkeypatch.setattr(update_merge, "read_update_tx_strict", read)
    workers.close_repo_writer_admission(update_merge.assisted_writer_gate_reason(tx))
    with workers._queue_lock, workers._repo_writer_gate_lock:
        meta = conversation_lane.admit_turn({"id": "chat", "chat_id": 1, "text": "while resolving"}, chat_id=1)
    conversation_lane.dispatch_admitted_turn(meta)
    assert draining.binds == [("chat", True, True)]
    if slot := _inline_slot():
        _await_inline(slot)
    assert [task["id"] for task in draining.actor.ran] == ["chat"]


@pytest.mark.parametrize("dispatcher", ["admission", "tick", "inline"])
def test_assisted_binding_serializes_the_last_read_with_the_real_marker_writer(draining, monkeypatch, dispatcher):
    from contextlib import contextmanager
    from supervisor import active_activity, git_ops, queue, update_merge

    draining.drained = True
    (draining.root / ".git").mkdir()
    monkeypatch.setattr(git_ops, "REPO_DIR", draining.root)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", draining.root)
    tx = {"task_id": "resolver", "phase": "committing_assisted", "attempt_id": "one"}
    update_merge.write_update_tx(tx)
    if dispatcher != "tick":  # a recovered resolver has only the durable marker
        workers.close_repo_writer_admission(update_merge.assisted_writer_gate_reason(tx))
    with queue._queue_lock, workers._repo_writer_gate_lock:
        meta = conversation_lane.admit_turn({"id": "race", "chat_id": 1, "text": "once"}, chat_id=1)
    assert conversation_lane.publish_awaiting_rows()
    lock, read = git_ops.bootstrap_transition_lock, update_merge.read_update_tx_strict
    transitions, protected, handoffs = [], [], []

    @contextmanager
    def observe_lock(timeout_sec=None):
        assert not queue._queue_lock._is_owned()
        with lock(timeout_sec=0):
            transitions.append(timeout_sec)
            try:
                yield
            finally:
                transitions.pop()
                assert not queue._queue_lock._is_owned()

    def observe_read():
        assert not queue._queue_lock._is_owned()
        marker = read()
        if transitions:
            with pytest.raises(git_ops.BootstrapTransitionBusy):
                update_merge.write_update_tx({**tx, "phase": "rolling_back"})
            protected.append(list(transitions))
        return marker

    target, method = ((active_activity.get_direct_activity_registry(), "register") if dispatcher == "inline"
                      else (_ready_spare().in_q, "put"))
    bind = getattr(target, method)

    def observe_bind(*args, **kwargs):
        handoffs.append((list(transitions), queue._queue_lock._is_owned(), workers._repo_writer_gate_lock._is_owned()))
        return bind(*args, **kwargs)

    monkeypatch.setattr(target, method, observe_bind)
    monkeypatch.setattr(git_ops, "bootstrap_transition_lock", observe_lock)
    monkeypatch.setattr(update_merge, "read_update_tx_strict", observe_read)
    dispatch = (conversation_lane.dispatch_awaiting_turns if dispatcher == "tick"
                else lambda: conversation_lane.dispatch_admitted_turn(meta))
    with lock(timeout_sec=0):  # the writer already owns it, leave the exact row for a later pass
        dispatch()
    assert not handoffs and meta["worker_id"] is None and not meta.get("_inline_preparing")
    with monkeypatch.context() as busy:
        def refuse_q(blocking=True):
            assert not blocking and transitions
            return False

        busy.setattr(queue._queue_lock, "acquire", refuse_q)
        dispatch()
    assert not handoffs and not transitions and meta["worker_id"] is None and not meta.get("_inline_preparing")
    dispatch()
    if slot := _inline_slot():
        _await_inline(slot)
    assert protected and all(attempt == [0] for attempt in protected)
    assert handoffs == [([0], True, True)] and not transitions
    update_merge.write_update_tx({**tx, "phase": "pending_boot_smoke"})


def test_drain_during_actor_construction_keeps_the_text_for_exactly_one_later_thread(draining, monkeypatch):
    draining.drained = True  # let the first check pass, close immediately before registration instead
    with workers._queue_lock, workers._repo_writer_gate_lock:
        meta = conversation_lane.admit_turn({"id": "race", "chat_id": 1, "text": "once"}, chat_id=1)

    def prepare():
        assert not workers._repo_writer_gate_lock._is_owned()
        workers.close_repo_writer_admission("managed_update:smart", "apply")
        assert not workers.drain_repo_writers(timeout=0)
        return draining.actor

    with monkeypatch.context() as patch:
        patch.setattr(workers, "_get_chat_agent", prepare)
        conversation_lane.dispatch_admitted_turn(meta)
    assert not draining.binds and workers.RUNNING["race"] is meta and meta["worker_id"] is None
    assert meta["task"]["_execution_owner"]["executor"] == "worker"
    assert workers.open_repo_writer_admission("managed_update:smart")
    for _ in range(2):
        conversation_lane.replenish_after_claim()
    if slot := _inline_slot():
        _await_inline(slot)
    assert draining.binds == [("race", True, True)]
    assert [row["id"] for row in draining.actor.ran] == ["race"]


@pytest.mark.parametrize("dispatcher", ["admission", "tick", "call"])
def test_same_resolver_latch_cannot_hide_rollback_during_agent_construction(draining, monkeypatch, dispatcher):
    from supervisor import update_merge

    draining.drained = True
    tx = {"task_id": "resolver", "phase": "committing_assisted", "attempt_id": "one"}
    workers.close_repo_writer_admission(update_merge.assisted_writer_gate_reason(tx))
    locks = []

    def prepare():
        locks.append((workers._queue_lock._is_owned(), workers._repo_writer_gate_lock._is_owned()))
        tx["phase"] = "rolling_back"
        return draining.actor

    monkeypatch.setattr(workers, "_get_chat_agent", prepare)
    monkeypatch.setattr(update_merge, "read_update_tx_strict", lambda: ("valid", dict(tx)))
    if dispatcher == "call":
        inline_carrier.run_inline_turn(1, "call", None, None, {})
        assert not conversation_lane.lane_turn_rows()
    else:
        with workers._queue_lock, workers._repo_writer_gate_lock:
            meta = conversation_lane.admit_turn({"id": "chat", "chat_id": 1, "text": "once"}, chat_id=1)
        if dispatcher == "tick":
            conversation_lane.replenish_after_claim()
        else:
            conversation_lane.dispatch_admitted_turn(meta)
        assert meta["worker_id"] is None and workers.RUNNING["chat"] is meta
    assert not draining.binds and not draining.actor.ran and locks == [(False, False)]


def test_a_live_call_turn_is_reserved_for_its_inline_executor_from_admission_to_bind(degraded, monkeypatch):
    """The row's barrier runs outside Q, and the supervisor tick reconciles the lane in that window with a READY idle
    spare at hand. The row is the admitting executor's: the tick hands it to no carrier, spawns no carrier for it,
    and the owner's words run once, on the inline executor."""
    from supervisor.inline_carrier import EXECUTOR_INLINE_CALL

    monkeypatch.setattr(conversation_lane, "reconcile_conversation_lane", _REAL_LANE_RECONCILE)
    spare = _ready_spare()
    real_publish, ticked = conversation_lane.publish_awaiting_rows, []

    def publish_then_tick():
        ok = real_publish()
        if not ticked:  # the tick's own pass runs the barrier again: once is the window
            ticked.append(True)
            conversation_lane.reconcile_conversation_lane()
        return ok

    monkeypatch.setattr(conversation_lane, "publish_awaiting_rows", publish_then_tick)
    meta = inline_carrier.run_inline_turn(1, "hello from the call", None, None, {"client_message_id": "cm-live"},
                                          executor=EXECUTOR_INLINE_CALL)
    assert ticked and meta is not None
    assert spare.busy_task_id is None and spare.in_q.empty(), "the tick's dispatch never handed the row to the spare"
    assert degraded.created == [], "a reserved row awaits no carrier: the tick started none for it"
    assert meta["executor"] == EXECUTOR_INLINE_CALL and meta["worker_id"] is not None and "_inline_bind" not in meta
    deadline = time.time() + 10
    while not degraded.actor.ran and time.time() < deadline:
        time.sleep(0.02)
    assert [t["text"] for t in degraded.actor.ran] == ["hello from the call"]
    assert [row["executor"] for row in inline_carrier.inline_vitals()["inline_executions"]] == [EXECUTOR_INLINE_CALL]
    for slot in list(workers.WORKERS.values()):
        if slot.executor == EXECUTOR_INLINE_CALL:
            slot.proc.join(10)


def test_a_reserved_row_gets_its_barrier_and_no_carrier_until_its_executor_binds_it(degraded):
    """The mechanism under the law above: the admission barrier lands for a reserved row like any other, and the lane's
    two dispatch doors pass it by while a READY spare sits idle; ``start_inline_turn`` clears the mark as it binds."""
    from supervisor.conversation_lane import admit_turn

    spare = _ready_spare()
    task = {"id": "t-reserved", "chat_id": 1, "text": "hello", "metadata": {}}
    with workers._queue_lock:
        meta = admit_turn(task, chat_id=1, client_message_id="cm-r", reserved=True)
    assert meta["_unpublished"] and meta["_inline_bind"]
    assert conversation_lane.publish_awaiting_rows() and "_unpublished" not in meta
    with workers._queue_lock:
        assert conversation_lane.dispatch_awaiting_turns() == 0
    conversation_lane.dispatch_admitted_turn(meta)
    assert meta["worker_id"] is None and spare.busy_task_id is None and spare.in_q.empty()
    with workers._queue_lock:
        slot = inline_carrier.start_inline_turn(meta, executor=EXECUTOR_INLINE_DEGRADED, reason="test")
    assert meta["worker_id"] == slot.wid and "_inline_bind" not in meta
    slot.proc.join(10)


def test_start_inline_turn_refuses_a_row_a_carrier_already_holds(degraded):
    """No second executor: a row bound to a carrier is refused by type, with no pseudo-slot, actor or disclosure."""
    from supervisor.active_activity import get_direct_activity_registry
    from supervisor.conversation_lane import admit_turn

    task = {"id": "t-held", "chat_id": 1, "text": "hello", "metadata": {}}
    with workers._queue_lock:
        meta = admit_turn(task, chat_id=1, client_message_id="cm-h")
    assert conversation_lane.publish_awaiting_rows()
    meta["worker_id"] = 5  # a carrier holds the turn
    with workers._queue_lock, pytest.raises(RuntimeError, match="held"):
        inline_carrier.start_inline_turn(meta, executor=EXECUTOR_INLINE_DEGRADED, reason="pool_not_started")
    assert meta["worker_id"] == 5 and "executor" not in meta and _inline_slot() is None
    assert get_direct_activity_registry().get("t-held") is None
    assert inline_carrier.inline_vitals()["inline_executions"] == []


@pytest.mark.parametrize("executor", [EXECUTOR_INLINE_CALL, EXECUTOR_INLINE_DEGRADED])
def test_inline_start_phases_reach_the_admitted_row(degraded, monkeypatch, executor):
    """The real inline thread/worker endpoint keeps admission's generation, like the pool handoff."""
    out = InputQueue()
    monkeypatch.setattr(workers, "get_event_q", lambda *a, **k: out)

    def handle(task):
        degraded.actor.ran.append(task)
        for kind in ("context_building_started", "context_building_finished"):
            degraded.actor._event_queue.put({"type": "log_event", "data": {"type": kind, "task_id": task["id"]}})
        return []

    monkeypatch.setattr(degraded.actor, "handle_task", handle)
    task = worker_chat_lane._seed_task(1, "hello", None, None, {"client_message_id": "cm-phase"})
    task["_conversation_prepare"] = {"quiet": False}
    with workers._queue_lock:
        meta = conversation_lane.admit_turn(task, chat_id=1, client_message_id="cm-phase", reserved=True)
    assert conversation_lane.publish_awaiting_rows()
    with workers._queue_lock:
        slot = inline_carrier.start_inline_turn(meta, executor=executor, reason="test")
    _await_inline(slot)
    frames = []
    while not out.empty():
        frame = out.get_nowait()
        if frame.get("type") == "direct_turn_phase":
            frames.append(frame)
    assert [frame["phase"] for frame in frames] == ["context_building", "context_built"]
    ctx = SimpleNamespace(RUNNING=workers.RUNNING)
    conversation_lane.handle_direct_turn_phase({**frames[0], "phase_generation": "previous", "phase": "dispatched"}, ctx)
    assert not meta.get("turn_phase")
    for frame in frames:
        conversation_lane.handle_direct_turn_phase(frame, ctx)
        assert meta.get("turn_phase") == frame["phase"]
    assert all(frame.get("phase_generation") == meta["phase_generation"] for frame in frames)


@pytest.mark.parametrize("executor,raises", [(EXECUTOR_INLINE_CALL, False), (EXECUTOR_INLINE_DEGRADED, False),
                                             (EXECUTOR_INLINE_DEGRADED, True)])
def test_a_still_live_inline_executor_has_a_stop_wait_not_a_failed_kill(degraded, monkeypatch, caplog, executor, raises):
    from ouroboros.cancel_intents import active_intent, request_cancel
    from ouroboros.gateway import tasks as routes
    from supervisor import queue, worker_pool_lifecycle

    taken, joined, incidents = [], [], []
    entered, release = threading.Event(), threading.Event()

    def handle(_task):
        entered.set()
        release.wait()  # Only the test's finally may end the turn under observation.
        return []

    def arm(task_id):
        taken.append(task_id)
        if raises:
            raise OSError("could not arm cooperative control")

    monkeypatch.setattr(degraded.actor, "handle_task", handle)
    monkeypatch.setattr(inline_carrier, "arm_inline_stop", arm)
    monkeypatch.setattr(worker_pool_lifecycle, "kill_worker_tree", lambda *_a, **_kw: pytest.fail("a thread has no process to kill"))
    monkeypatch.setattr(routes, "_record_cascade_incident", lambda *args: incidents.append(args))
    task = {"id": "inline-stop", "chat_id": 1, "text": "hello", "metadata": {}}
    with queue._queue_lock:
        meta = conversation_lane.admit_turn(task, chat_id=1, client_message_id="cm-stop", reserved=True)
    assert conversation_lane.publish_awaiting_rows()
    with queue._queue_lock:
        slot = inline_carrier.start_inline_turn(meta, executor=executor, reason="test")
    try:
        assert entered.wait(5)
        join = slot.proc.join
        later_press = {}

        def short_join(timeout):
            if raises and not joined:  # a second press lands during the first failed teardown
                later_press.update(request_cancel(degraded.root, task["id"], source="http_cascade",
                                                   scope="cascade", stop_action_id="second-press"))
            joined.append(timeout)
            join(0)

        with monkeypatch.context() as shortened:
            shortened.setattr(slot.proc, "join", short_join)
            intent = request_cancel(degraded.root, task["id"], source="http_cascade", scope="cascade", stop_action_id="press")
            response = routes._drive_stop(task["id"], intent, cascade=True)
        assert response.status_code == 202 and active_intent(degraded.root, task["id"])["state"] == "requested"
        assert workers.RUNNING[task["id"]] is meta and slot.proc.is_alive() and not slot.reaping
        assert joined == [5] * 4 and taken == [task["id"]]
        rows = [json.loads(line) for line in (degraded.root / "logs" / "supervisor.jsonl").read_text().splitlines()]
        stops = [row for row in rows if row.get("type") == "cancel_intent" and row.get("task_id") == task["id"]]
        waits = [row["waiting_for"] for row in stops if row.get("event") == "cascade_waiting"]
        assert waits == ([] if raises else ["inline_executor"])
        assert bool(incidents) is raises
        assert not [row for row in caplog.records if "survived kill escalation" in row.getMessage()]
        assert bool([row for row in caplog.records if "inline Stop request failed" in row.getMessage()]) is raises
        first_claim = next(row for row in stops if row.get("event") == "claimed")
        first_release = next(row for row in stops if row.get("event") == "claim_released")
        assert (first_release["request_id"], first_release["control_id"]) == (
            first_claim["request_id"], first_claim["control_id"])
        if raises:
            current = active_intent(degraded.root, task["id"])
            assert current["request_id"] == later_press["request_id"] == first_claim["request_id"]
            assert current["followup_stop"]["control_id"] == later_press["followup_stop"]["control_id"]
            assert current["followup_stop"]["control_id"] != first_claim["control_id"]
            assert first_release["error"] == "inline Stop request failed"
    finally:
        release.set()
        _await_inline(slot)


# ---- a live Presence author's negative pseudo-slot: only the boot's old-workers stop spares it (#3149) ----------

@pytest.fixture
def author(degraded, monkeypatch):
    """The standalone Host's Presence author: no queue and no armed pool in this process, where
    ``dispatch_presence_turn`` admits (an embedded Host refuses typed before its pool arms:
    ``tests/test_conversation_lane_presence.py``), so the lane's own dispatch runs the body on the degraded
    executor over ``_UnarmedFrames``. The body is held (the seam under test is the stop); released, it sends
    the one ``presence_turn_settled`` frame ``carry_presence_turn`` sends, which the real handler settles.

    Nothing here signals a process or attaches a controller: ``_tear_down_slots`` calls workers' own
    ``kill_worker_tree``, which the pool fixture's lifecycle double does not replace, so it is an inert
    record; the platform's process-tree kills fail the test if anything else reaches them. A spawn forks
    no child: context, process factory and ledger stay stubs."""
    import os

    from ouroboros import platform_layer, presence_carrier
    from ouroboros.presence_runner import PresenceTurnExecutions, PresenceTurnResult
    from supervisor import queue, worker_process

    monkeypatch.setattr(conversation_lane, "_ARMED_TABLE", None)  # no pool generation has armed yet
    monkeypatch.setattr(queue, "INITIALIZED", False)  # nor does this process own a queue
    monkeypatch.setattr(queue, "OWNER_PID", os.getpid())
    torn = []
    monkeypatch.setattr(workers, "kill_worker_tree", lambda pid, **kwargs: torn.append(pid))
    for name in ("kill_pid_tree", "request_process_tree_kill"):
        monkeypatch.setattr(platform_layer, name, lambda *a, _name=name, **k: pytest.fail(f"a real {_name}"))
    monkeypatch.setattr(workers, "_audit_delegate_terminal_custody", lambda *a, **k: None)
    monkeypatch.setattr(workers, "mp", SimpleNamespace(get_context=lambda method: SimpleNamespace(Queue=InputQueue)))
    monkeypatch.setattr(worker_process, "spawn_worker_process",
                        lambda ctx, wid, in_q, event_q, repo_dir, drive_root: Process(3000 + wid))
    monkeypatch.setattr(workers, "_verify_worker_sha_after_spawn", lambda *a, **k: None)

    entered, release, ran = threading.Event(), threading.Event(), []

    def held_body(agent, task, *, wid, out_q, **kwargs):
        turn_id = str(task["id"])
        ran.append(turn_id)
        entered.set()
        release.wait(10)
        result = PresenceTurnResult(outcome="message", text="Hi", task_id=turn_id)
        out_q.put({"type": "presence_turn_settled", "turn_id": turn_id, "task_id": turn_id, "physical_id": turn_id,
                   "result": presence_carrier._result_payload(result), "error": None,
                   **presence_carrier._frame_identity(task, wid, None)})
        return []

    monkeypatch.setattr(worker_process, "run_worker_task", held_body)
    settled, released = [], []
    real_settle = presence_carrier.handle_presence_turn_settled

    def settle(evt, ctx):  # the real handler, counted: ``_UnarmedFrames`` reads it at each frame
        settled.append(evt["turn_id"])
        real_settle(evt, ctx)

    monkeypatch.setattr(presence_carrier, "handle_presence_turn_settled", settle)
    registry = PresenceTurnExecutions()  # the Host's waiters

    def start(turn_id):
        assert not conversation_lane.armed() and not queue.owns_live_queue(degraded.root)
        task = {"id": turn_id, "chat_id": 1, "text": "hello", "metadata": {}, "_presence_turn": True,
                presence_carrier.PRESENCE_RUN_KEY: {"skill_name": "telegram-bot"}}

        def dispatch(execution):  # admitted as ``dispatch_presence_turn`` admits a Host turn: never reserved
            with workers._queue_lock, workers._repo_writer_gate_lock:
                meta = conversation_lane.admit_turn(task, chat_id=1, client_message_id=f"src-{turn_id}",
                                                    quiet=True, reply_expected=False, standalone_host=True)
            conversation_lane.dispatch_admitted_turn(meta)

        execution, started = registry.start_or_dispatch(turn_id, identity=f"id-{turn_id}", reserve=lambda: True,
                                                          release=lambda: released.append(turn_id), dispatch=dispatch)
        assert started and entered.wait(10)  # the body holds its turn now
        meta = workers.RUNNING[turn_id]
        assert meta["executor"] == EXECUTOR_INLINE_DEGRADED and "_inline_bind" not in meta
        assert inline_carrier.inline_vitals()["inline_executions"][-1]["reason"] == "pool_not_started"
        return execution, meta, workers.WORKERS[meta["worker_id"]]

    degraded.start, degraded.release, degraded.ran, degraded.registry = start, release, ran, registry
    degraded.torn, degraded.settled, degraded.released = torn, settled, released
    return degraded


def test_boot_sweep_keeps_a_live_presence_author_its_row_and_the_new_pool(author):
    """The boot's old-workers stop (server.py ``kill_workers(preserve_pending=True, startup=True)``) took a
    live Host author's slot and RUNNING row (``lanes=None`` owns every slot), and the spawn's empty-pool
    invariant then refused or lost the new pool. The live author keeps its own turn instead, every other
    slot stays the stop's, the pool starts beside it, and the author's one settlement ends its row."""
    from supervisor import worker_pool_lifecycle

    execution, meta, slot = author.start("t-live-author")
    assert slot.wid < 0 and slot.proc.is_alive()
    author.original.proc.alive = False  # a stopped worker slot; its row "owner" is still RUNNING on it

    assert workers.kill_workers(preserve_pending=True, startup=True)

    assert 0 not in workers.WORKERS and "owner" not in workers.RUNNING  # retired and settled, as at every boot
    # The number of a worker that is dead may be a stranger's: left alone, but on Windows, where it is given to nobody yet.
    assert author.torn == ([42] if workers.IS_WINDOWS else [])  # met only the inert record; the author has no process
    assert workers.WORKERS[slot.wid] is slot and slot.proc.is_alive()
    assert not slot.reaping and not slot.proc.stop_requested  # neither asked to stop nor reaped
    assert workers.RUNNING["t-live-author"] is meta and meta["worker_id"] == slot.wid
    assert not execution.result.done() and author.settled == [] and author.released == []  # the Host still waits
    state = worker_pool_lifecycle._worker_pool_execution_state()  # a lone Host thread: no pool, carrier or capacity
    assert state["available"] is False and state["disabled_reason"] == "no_workers"
    assert worker_pool_lifecycle.pool_slot_counts()["lane_carrier_total"] == 0

    workers.spawn_workers()  # the ordinary new pool, beside the live thread
    fresh = workers.WORKERS[0]
    assert fresh is not author.original and fresh.lane == LANE_CONVERSATION and fresh.booting
    assert workers.WORKERS[slot.wid] is slot and slot.proc.is_alive()
    assert workers.RUNNING["t-live-author"] is meta
    assert worker_pool_lifecycle._worker_pool_execution_state()["available"] is True

    # One Host result: released, the author sends its one settlement through its own frames; the real handler
    # releases the row and answers the Host's waiter, and the body's exit owns its pseudo-slot. (The waiter can
    # be answered before that exit: join the carrier before reading the rest.)
    author.release.set()
    assert execution.result.result(timeout=10).text == "Hi"
    slot.proc.join(10)
    assert not slot.proc.is_alive() and slot.wid not in workers.WORKERS and author.ran == ["t-live-author"]
    assert author.settled == ["t-live-author"] and author.released == ["t-live-author"]
    assert "t-live-author" not in workers.RUNNING and author.registry.find("t-live-author") is None
    assert workers.WORKERS[0] is fresh and fresh.busy_task_id is None and fresh.booting  # the new pool, untouched
    assert worker_pool_lifecycle._worker_pool_execution_state()["available"] is True


def test_an_ordinary_stop_still_takes_a_live_presence_author(author):
    """Every other stop keeps whole-table ownership (Panic, Restart, a managed update): without ``startup``
    the live author is asked to stop cooperatively, its slot is taken and its row settles as before."""
    from ouroboros.task_results import load_task_result

    _, _, slot = author.start("t-ordinary-stop")

    assert workers.kill_workers(force=True, terminal_status="cancelled", result_reason="Server shutdown.",
                                archive_service_logs=False, reconcile_delegate_custody=False)

    assert slot.proc.stop_requested and slot.wid not in workers.WORKERS  # the cooperative request reached it
    assert author.torn == [42]  # only the worker slot with a process met the (inert) process-tree seam
    assert "t-ordinary-stop" not in workers.RUNNING  # its row settled, not spared
    assert load_task_result(author.root, "t-ordinary-stop")["status"] == "cancelled"
    author.release.set()
    slot.proc.join(10)  # the unconfirmed thread ends at its own boundary; its late frame finds no row to release
    assert "t-ordinary-stop" not in workers.RUNNING and author.ran == ["t-ordinary-stop"]


def test_boot_sweep_spares_a_published_unbound_presence_admission_for_the_new_pool_carrier(author, monkeypatch):
    """#3149: ``admit_turn`` writes the RUNNING row under Q and ``publish_awaiting_rows`` clears ``_unpublished``
    outside Q before ``dispatch_admitted_turn`` re-takes Q to bind a carrier. If ``kill_workers(startup=True)`` and
    ``spawn_workers()`` run in that unlocked window, the unbound Presence row survives (while dead worker rows and
    non-Presence lane rows are settled), waits for the booting carrier instead of starting a second inline thread,
    dispatches once to the opened carrier, and settles once."""
    from ouroboros import presence_carrier
    from ouroboros.presence_runner import PresenceTurnResult
    from supervisor import queue

    monkeypatch.setattr(queue, "INITIALIZED", True)  # these admission rows really publish to the fixture's snapshot
    monkeypatch.setattr(conversation_lane, "reconcile_conversation_lane", _REAL_LANE_RECONCILE)
    author.original.proc.alive = False
    author.original.busy_task_id = "stale-worker-presence"
    workers.RUNNING["stale-worker-presence"] = {
        "task": {"id": "stale-worker-presence", "chat_id": 1, "text": "old", "_presence_turn": True,
                 "_execution_owner": {"kind": "presence", "lane": LANE_CONVERSATION}},
        "worker_id": 0, "attempt": 1, "started_at": time.time(), "last_heartbeat_at": time.time(),
        "lane": LANE_CONVERSATION,
    }
    with workers._queue_lock, workers._repo_writer_gate_lock:
        direct_meta = conversation_lane.admit_turn(
            {"id": "stale-direct", "chat_id": 1, "text": "hi", "_is_direct_chat": True, "metadata": {}},
            chat_id=1, client_message_id="cm-stale-direct",
        )
    assert conversation_lane.publish_awaiting_rows() and "_unpublished" not in direct_meta

    turn_id = "t-unbound-pool"
    task = {"id": turn_id, "chat_id": 1, "text": "hello", "metadata": {}, "_presence_turn": True,
            "drive_root": str(author.root), presence_carrier.PRESENCE_RUN_KEY: {"skill_name": "telegram-bot"}}
    real_publish, booted = conversation_lane.publish_awaiting_rows, []

    def publish_then_boot():
        ok = real_publish()
        if not booted:
            booted.append(True)
            meta = workers.RUNNING[turn_id]
            assert "_unpublished" not in meta and meta["worker_id"] is None
            assert workers.kill_workers(preserve_pending=True, startup=True)
            assert 0 not in workers.WORKERS and author.torn == ([42] if workers.IS_WINDOWS else [])
            assert "stale-worker-presence" not in workers.RUNNING and "stale-direct" not in workers.RUNNING
            assert workers.RUNNING[turn_id] is meta and meta["worker_id"] is None
            workers.spawn_workers()
        return ok

    monkeypatch.setattr(conversation_lane, "publish_awaiting_rows", publish_then_boot)

    def dispatch(_execution):
        with workers._queue_lock, workers._repo_writer_gate_lock:
            meta = conversation_lane.admit_turn(task, chat_id=1, client_message_id=f"src-{turn_id}",
                                                quiet=True, reply_expected=False)
        conversation_lane.dispatch_admitted_turn(meta)

    execution, started = author.registry.start_or_dispatch(
        turn_id, identity=f"id-{turn_id}", reserve=lambda: True,
        release=lambda: author.released.append(turn_id), dispatch=dispatch,
    )
    assert started and booted
    meta = workers.RUNNING[turn_id]
    fresh = workers.WORKERS[0]
    assert fresh.lane == LANE_CONVERSATION and fresh.booting
    assert _inline_slot() is None and author.ran == [] and meta["worker_id"] is None  # awaiting the booting carrier

    affirm_ready(fresh)
    fresh.reaping = False
    conversation_lane.reconcile_conversation_lane()
    assert meta["worker_id"] == 0 and fresh.busy_task_id == turn_id
    dispatched = fresh.in_q.get_nowait()
    assert dispatched["id"] == turn_id and fresh.in_q.empty()
    assert workers.WORKERS[1].lane == LANE_CONVERSATION  # the claimed spare was replenished

    result = PresenceTurnResult(outcome="message", text="Hi", task_id=turn_id)
    presence_carrier.handle_presence_turn_settled({
        "type": "presence_turn_settled", "turn_id": turn_id, "task_id": turn_id, "physical_id": turn_id,
        "result": presence_carrier._result_payload(result), "error": None,
        **presence_carrier._frame_identity(dispatched, 0, None), "pid": fresh.proc.pid,
    }, workers)
    assert execution.result.result(timeout=1).text == "Hi"
    assert author.settled == [turn_id] and author.released == [turn_id]
    assert turn_id not in workers.RUNNING and fresh.busy_task_id is None


def test_boot_sweep_before_spawn_lets_published_unbound_presence_bind_inline_and_settle_once(author, monkeypatch):
    """#3149: when ``kill_workers(startup=True)`` runs in the unlocked post-publication window and
    ``dispatch_admitted_turn`` re-takes Q BEFORE ``spawn_workers()``, the spared row binds one negative Host
    pseudo-slot, the new pool starts beside it, and the turn settles once."""
    from ouroboros import presence_carrier
    from supervisor import queue

    monkeypatch.setattr(queue, "INITIALIZED", True)
    author.original.proc.alive = False
    turn_id = "t-unbound-inline"
    task = {"id": turn_id, "chat_id": 1, "text": "hello", "metadata": {}, "_presence_turn": True,
            "drive_root": str(author.root), presence_carrier.PRESENCE_RUN_KEY: {"skill_name": "telegram-bot"}}
    real_publish, swept = conversation_lane.publish_awaiting_rows, []

    def publish_then_sweep():
        ok = real_publish()
        if not swept:
            swept.append(True)
            assert workers.kill_workers(preserve_pending=True, startup=True)
            assert 0 not in workers.WORKERS and turn_id in workers.RUNNING
        return ok

    monkeypatch.setattr(conversation_lane, "publish_awaiting_rows", publish_then_sweep)

    def dispatch(_execution):
        with workers._queue_lock, workers._repo_writer_gate_lock:
            meta = conversation_lane.admit_turn(task, chat_id=1, client_message_id=f"src-{turn_id}",
                                                quiet=True, reply_expected=False)
        conversation_lane.dispatch_admitted_turn(meta)

    execution, started = author.registry.start_or_dispatch(
        turn_id, identity=f"id-{turn_id}", reserve=lambda: True,
        release=lambda: author.released.append(turn_id), dispatch=dispatch,
    )
    assert started and swept
    slot = _inline_slot()
    assert slot is not None and slot.wid < 0 and workers.RUNNING[turn_id]["worker_id"] == slot.wid
    workers.spawn_workers()
    assert 0 in workers.WORKERS and workers.WORKERS[slot.wid] is slot
    author.release.set()
    assert execution.result.result(timeout=10).text == "Hi"
    slot.proc.join(10)
    assert slot.wid not in workers.WORKERS and turn_id not in workers.RUNNING
    assert author.ran == [turn_id] and author.settled == [turn_id] and author.released == [turn_id]


def test_ordinary_stop_and_cancel_custody_still_settle_an_unbound_presence_admission(author, monkeypatch):
    """Without ``startup=True``, a whole-table stop and per-task ``cancel_task_custody`` both settle an unbound
    published Presence row cleanly without starting a carrier."""
    from ouroboros import presence_carrier
    from ouroboros.cancel_intents import request_cancel
    from ouroboros.task_results import load_task_result
    from supervisor import queue, task_lifecycle

    monkeypatch.setattr(queue, "INITIALIZED", True)
    with workers._queue_lock, workers._repo_writer_gate_lock:
        meta = conversation_lane.admit_turn(
            {"id": "t-unbound-shutdown", "chat_id": 1, "text": "hello", "metadata": {}, "_presence_turn": True,
             "drive_root": str(author.root), presence_carrier.PRESENCE_RUN_KEY: {"skill_name": "telegram-bot"}},
            chat_id=1, client_message_id="src-shutdown", quiet=True, reply_expected=False,
        )
    assert conversation_lane.publish_awaiting_rows() and "_unpublished" not in meta and meta["worker_id"] is None
    assert workers.kill_workers(force=True, terminal_status="cancelled", result_reason="Server shutdown.",
                                archive_service_logs=False, reconcile_delegate_custody=False)
    assert "t-unbound-shutdown" not in workers.RUNNING
    assert load_task_result(author.root, "t-unbound-shutdown")["status"] == "cancelled"

    real_publish, cancelled = conversation_lane.publish_awaiting_rows, []

    def publish_then_cancel():
        ok = real_publish()
        if not cancelled:
            cancelled.append(True)
            request_cancel(author.root, "t-unbound-cancel", reason="owner stop", source="http")
            assert task_lifecycle.cancel_task_custody("t-unbound-cancel", deliver=False) == "cancelled"
        return ok

    monkeypatch.setattr(conversation_lane, "publish_awaiting_rows", publish_then_cancel)
    with workers._queue_lock, workers._repo_writer_gate_lock:
        meta2 = conversation_lane.admit_turn(
            {"id": "t-unbound-cancel", "chat_id": 1, "text": "hello", "metadata": {}, "_presence_turn": True,
             "drive_root": str(author.root), presence_carrier.PRESENCE_RUN_KEY: {"skill_name": "telegram-bot"}},
            chat_id=1, client_message_id="src-cancel", quiet=True, reply_expected=False,
        )
    conversation_lane.dispatch_admitted_turn(meta2)
    assert cancelled and _inline_slot() is None and author.ran == []
    assert "t-unbound-cancel" not in workers.RUNNING
    assert load_task_result(author.root, "t-unbound-cancel")["status"] == "cancelled"
