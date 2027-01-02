"""An own-clock wake that returns is the same wake: Safety still reads it, and nobody loses an event.

The clock, the conversation lane, the queue with its saved snapshot, the carrier's body, the exact Pause, the
working checkpoint, both continuation readers and the Safety check are the real ones. Constructed: the model
(none is called), the worker processes, and the agent's loop (``_Turn`` binds and restores a context in its order).
Every task crosses to its carrier through pickle, as the worker's queue sends it: what the carrier learns in its
copy reaches the server's row only through the frames it sends.
"""

from __future__ import annotations

import json
import pickle
import queue as stdqueue
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ouroboros import agent, budget_pause, consciousness_transitions, consciousness_wake, dialogue_store, working_checkpoint
from ouroboros import consciousness as clock_module
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.context import build_user_content
from ouroboros.loop_messages import _initialize_owner_directives
from ouroboros.main_context_authority import project_main_task_authority
from ouroboros.owner_wait import governing_continuation
from ouroboros.presence_bindings import conversation_key
from ouroboros.queue_observation import load_queue_document
from ouroboros.task_results import load_task_result, write_task_result
from supervisor import message_bus, queue, state, worker_pool_lifecycle, workers
from supervisor.consciousness_carriers import finish_pooled_wake
from supervisor.owner_pause_control import request_owner_pause
from supervisor.restart_retention import prepare_restart_returns
from tests._budget_pause_exact_helpers import _fast_hold, _install_queue, _loop_ctx, _quiet_external
from tests._restart_saved_work_helpers import _ack, _stop_and_boot
from tests._safety_fixtures import supervisor as supervisor
from tests._safety_wake_shared import REPO
from tests._safety_wake_shared import wake as wake
from tests._worker_recovery_helpers import InertProcess, _crash, _pool_events, kill_inert
from tests.conversation_carrier_support import _LaneFrames, park_lane_pause
from tests.worker_pool_support import affirm_ready, double_tree_kill

BEFORE = "Fixture: the reading group meets in the garden."
BETWEEN = "Fixture: the reading group moved to the library."
AFTER = "Fixture: the reading group chose a new book."
REFUSED = {"wake_material_mismatch", "wake_source_unavailable", "foreign_wake_source", "opening_not_verified"}


class _Turn:
    """The body one carrier runs: the agent's start record and context, then ``step`` in place of model rounds."""

    def __init__(self, world, step):
        self.world, self.step = world, step
        self.env = agent.Env(repo_dir=REPO, drive_root=world.root)
        self._task_started_ts = time.time()

    class Started(Exception):
        """The real start passed its RUNNING check and reached context building."""

    _persist_running_record = agent.OuroborosAgent._persist_running_record

    def _emit_live_log(self, kind, **fields):
        assert kind == "context_building_started"
        raise self.Started

    def handle_task(self, task):
        root = self.world.root
        with pytest.raises(self.Started):
            agent.OuroborosAgent._prepare_task_context(self, task, authority_refusal={})
        ctx, limit = _loop_ctx(root, task["id"], direct=True, attempt=task.get("_attempt") or 1)
        ctx.task_metadata, ctx.task_contract = dict(task["metadata"]), task.get("task_contract") or {}
        ctx._current_llm_call_meta = {"llm_call_id": f"call-{len(self.world.turns)}"}
        content = build_user_content(task)
        if self.world.form == "nano_pointer" and not self.world.turns:
            from ouroboros.context_input_selection import task_input_pointer

            full = json.dumps(content, ensure_ascii=False)
            pointer = task_input_pointer(self.env, task, full)
            ctx.context_fit_plan = SimpleNamespace(start=("nano",), user_content_json=full,
                                                   nano_projection=SimpleNamespace(user_content_json=pointer))
            content = json.loads(pointer)
        elif self.world.form and not self.world.turns:
            content = task["metadata"]["wake_observation"][self.world.form]
        limit.messages[:1] = [{"role": "system", "content": "Fixture core"}, {"role": "user", "content": content}]
        limit.messages.append({"role": "tool", "tool_call_id": "call_b", "content": "done b"})
        ctx._owner_directives, ctx.messages = [], limit.messages
        _initialize_owner_directives(ctx, limit.messages)  # ``run_llm_loop`` does it before it reads a saved state
        ctx.budget_pause_resume, ctx.working_recovery = task.get("_budget_pause_resume"), task.get("_working_recovery")
        if ctx.budget_pause_resume:
            saved = budget_pause.load_budget_pause(ctx)
            budget_pause.resume_paused_loop(limit.tools, saved, limit.messages, {}, {}, set(), budget_remaining_usd=5.0)
        elif ctx.working_recovery:
            saved = working_checkpoint.load_recovery(ctx)
            working_checkpoint.resume_from_working(limit.tools, saved, limit.messages, {}, {}, set())
        turn = SimpleNamespace(task=task, ctx=ctx, limit=limit, opening=dict(limit.messages[1]))
        self.world.turns.append(turn)
        try:
            self.step(turn)
        except budget_pause.BudgetPauseRequested as paused:
            return [budget_pause.pause_event(task, paused.pause)]
        return []


class _World:
    """One installation, its clock and the wakes its carriers run (``turns``)."""

    def __init__(self, h, root, monkeypatch):
        self.h, self.root, self.form = h, root, None
        self.turns, self.admitted, self.carriers = [], {}, 50
        self.clock = clock_module.BackgroundConsciousness(root, REPO, lambda: 1, now=time.time() - 901)
        self.observe = Mock(wraps=consciousness_wake.observe_wake)
        self.prune = Mock(wraps=consciousness_transitions.prune)
        monkeypatch.setattr(consciousness_wake, "observe_wake", self.observe)
        monkeypatch.setattr(consciousness_transitions, "prune", self.prune)

    def boot(self):
        _stop_and_boot(queue, workers)
        self.clock = clock_module.BackgroundConsciousness(self.root, REPO, lambda: 1)

    def event(self, text):
        """A line of a connected place, which a wake reads in its own observation."""
        dialogue_store.append(self.root, "chat", {
            "ts": clock_module._iso(time.time()), "direction": "in", "chat_id": 111, "user_id": 42,
            "source": "presence:slack", "sender_label": "Reader", "text": text,
            "transport": {"provider": "slack", "account_id": "A", "conversation_id": "C", "thread_id": "",
                          "conversation_key": conversation_key("slack", "A", "C", ""),
                          "actor": {"kind": "user", "platform_actor_id": "reader"}, "message": {"message_id": text}}})

    def admit(self):
        """The clock's own alarm admits a wake and binds its facts; an idle carrier runs it."""
        for _ in range(2):  # a wake never takes the last idle one, my human's
            slot = workers.Worker(self.carriers, InertProcess(), stdqueue.Queue(), lane="conversation")
            workers.WORKERS[self.carriers] = affirm_ready(slot)
            self.carriers += 1
        known = set(workers.RUNNING)
        assert self.clock.tick(max(time.time(), self.clock.next_wake_at + 1)) == "launched"
        [task_id] = set(workers.RUNNING) - known
        wid = workers.RUNNING[task_id]["worker_id"]
        sent = workers.WORKERS[wid].in_q.get_nowait()
        assert sent["id"] == task_id
        self.admitted[task_id] = pickle.dumps(sent)
        return sent, wid

    def wake(self, step=lambda turn: None):
        return self.carry(*self.admit(), step)

    def carry(self, sent, wid, step=lambda turn: None, *, runner=None):
        """The real worker body over its own copy of the task; an exact pause is parked by the supervisor's handler."""
        from supervisor.worker_process import run_worker_task

        bus = stdqueue.Queue()
        run_worker_task(runner or _Turn(self, step), pickle.loads(pickle.dumps(sent)), wid=wid,
                        out_q=_LaneFrames(bus, workers), repo_dir=str(REPO), drive_root=str(self.root))
        while not bus.empty():
            if (frame := bus.get_nowait()).get("type") == "budget_pause":
                park_lane_pause(frame, worker_id=wid)
        return self.turns[-1]

    def failed_start(self, packet, error, match):
        """Exercise the agent's real exception boundary before any RUNNING write or model call."""
        from tests._agent_entry_helpers import task_entry_agent

        runner = task_entry_agent(self.root, None)
        runner.env = agent.Env(repo_dir=REPO, drive_root=self.root)
        runner.tools = SimpleNamespace(_ctx=None)
        runner._start_task_heartbeat_loop = lambda _tid: None
        runner._persist_running_record = lambda _task: pytest.fail("overwriting a saved wake")
        runner.handle_task = lambda task: agent.OuroborosAgent._handle_task_scoped(runner, task)
        with pytest.raises(error, match=match):
            self.carry(packet, workers.RUNNING[packet["id"]]["worker_id"], runner=runner)

    def dispatch(self):
        """The queue dispatches the row it kept to our inert carrier."""
        if selected := governing_continuation(workers.PENDING[0]):
            [published] = load_queue_document(self.root, fresh=True)["pending"]
            assert governing_continuation(published["task"]) == selected
            assert "_wake_prepare" not in published["task"], "a rollback reader would take another observation"
        commands = stdqueue.Queue()
        workers.WORKERS[0] = affirm_ready(workers.Worker(0, InertProcess(), commands))
        workers.assign_tasks()
        sent = commands.get_nowait()
        assert workers.RUNNING[sent["id"]]["worker_id"] == 0
        return sent

    def returned(self):
        return self.carry(self.dispatch(), 0)

    def resume(self, task_id):
        resumed = queue.resume_budget_paused_task(task_id)
        assert resumed["ok"], resumed
        return self.returned()

    def safety(self, turn):
        """(passed, the typed cause of a hold) for one new ordinary send of this turn."""
        self.h.ctx, seen, asked = turn.ctx, len(self.h.events), len(self.h.calls)
        ok, _message = self.h.check({"channel": "C", "text": f"A proposed answer {seen}."})
        assert (len(self.h.calls) > asked) is ok, "a held check asks no model"
        held = [event for event in self.h.events[seen:] if event["type"] == "safety_hold"]
        return ok, (held[0].get("wake_observation") or {}).get("cause", "") if held else ""

    def finish(self, turn):
        """The terminal as the agent stores it, then the ``task_done`` handler's word to the clock."""
        from ouroboros.agent_task_pipeline import _store_task_result

        task = turn.task
        _store_task_result(agent.Env(repo_dir=REPO, drive_root=self.root), task, "Fixture note.",
                           {"execution_status": "ok", "terminal_origin": "model_final"}, {})
        terminal = load_task_result(self.root, task["id"], strict=True)
        assert terminal["status"] == "completed"
        finish_pooled_wake(SimpleNamespace(consciousness=self.clock), task["id"], terminal, task)
        workers.RUNNING.pop(task["id"], None)

    def observed(self, turn):
        """The whole observation stored for this wake, every event line in it."""
        source = turn.task["metadata"]["wake_observation"]["source"]
        return read_actor_source_bytes(self.root, turn.task["id"], source).decode("utf-8")

    def second_capture(self, task_id):
        """The old worker used the server's original seed again, after another event."""
        self.event(BETWEEN)
        again = pickle.loads(self.admitted[task_id])
        consciousness_wake.prepare_wake(again, self.root)
        return again["metadata"]["wake_observation"]


@pytest.fixture
def world(wake, tmp_path, monkeypatch):
    _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    for module in (workers, worker_pool_lifecycle):
        monkeypatch.setattr(module, "kill_worker_tree", kill_inert)
    double_tree_kill(monkeypatch, lambda *_a, **_k: pytest.fail("no OS process may be signalled"))
    monkeypatch.setattr(workers, "REPO_DIR", tmp_path)
    monkeypatch.setattr(workers, "_repo_writer_gate_reason", "")
    state.save_state({"bg_consciousness_enabled": True, "owner_chat_id": 1})
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    monkeypatch.setattr(message_bus, "get_bridge", lambda: SimpleNamespace(
        push_log=lambda *_a: None, broadcast=lambda *_a: None, send_chat_action=lambda *_a, **_k: None))
    monkeypatch.setattr(clock_module, "allowance_window", lambda *_a, **_k: {
        "status": "available", "limit_usd": 20.0, "settled_usd": 2.5, "remaining_usd": 17.5})
    monkeypatch.setenv("OUROBOROS_BG_WAKEUP_MIN", "900")
    monkeypatch.setenv("OUROBOROS_BG_WAKEUP_MAX", "14400")
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_AUTONOMY", "act")
    monkeypatch.setattr("ouroboros.owner_wait.rebind_restored_route", lambda *_a, **_k: (None, "max"))  # no model here
    _fast_hold(monkeypatch, budget_pause)
    _quiet_external(monkeypatch, budget_pause)
    made = _World(wake, tmp_path, monkeypatch)
    made.event(BEFORE)
    return made


def _paused(world, between, *, before_save=lambda turn: None):
    """The wake checked by Safety, then stopped by my human's Pause at a round boundary."""

    def step(turn):
        turn.before = world.safety(turn)
        before_save(turn)
        assert request_owner_pause(turn.ctx.task_id, request_id="fixture-pause")["ok"]
        budget_pause.enter_owner_pause(turn.limit)

    first = world.wake(step)
    budget_pause.end_dispatch_fence(first.task["id"])
    between()
    return first


def _pause(world, between=lambda: None):
    """Pause and Resume in one process: a cold return from the row the queue holds in memory."""
    first = _paused(world, between)
    return first, world.resume(first.task["id"])


def _restart(world, between=lambda: None, *, before_save=lambda turn: None, dispatch_only=False):
    """An acknowledged Restart while the wake runs: its saved step returns from the queue file on disk."""

    def step(turn):
        turn.before = world.safety(turn)
        before_save(turn)
        working_checkpoint.save_round(turn.limit, "pre_effect")

    first = world.wake(step)
    named = prepare_restart_returns(world.root, workers.RUNNING, workers.PENDING, transaction_id="fixture-restart")
    assert named == {first.task["id"]}
    _ack(world.root, "fixture-restart")
    between()
    world.boot()
    return first, world.dispatch() if dispatch_only else world.returned()


def _restart_while_paused(world, between=lambda: None):
    """The application restarts over a paused wake, then my human resumes it: a queued row comes back from disk."""
    first = _paused(world, between)
    world.boot()
    [parked] = workers.PENDING
    assert parked["_budget_pause"]["exact_continuation"] and "_wake_prepare" not in parked
    return first, world.resume(first.task["id"])


@pytest.mark.parametrize("leave", [_pause, _restart, _restart_while_paused], ids=lambda leave: leave.__name__[1:])
def test_safety_reads_a_returned_wake_as_the_same_wake(world, leave):
    prior = world.wake()
    world.finish(prior)  # an accepted chain to extend and prune
    world.event("Reminder: " + BEFORE)
    first, back = leave(world, lambda: world.event(BETWEEN))
    assert first.before == (True, "")
    assert back.task["id"] == first.task["id"] and back.ctx is not first.ctx
    assert back.ctx.messages[1] == first.opening, "the mind continues from its first opening"
    assert world.safety(back) == (True, "")
    assert back.task["text"] == first.task["text"] == first.opening["content"]
    assert "_wake_prepare" not in back.task and "_conversation_prepare" not in back.task
    assert world.observe.call_count == 2 and world.prune.call_count == 1
    current = load_task_result(world.root, first.task["id"], strict=True)
    objective = first.task["task_contract"]["objective"]
    assert objective == first.task["text"].strip()
    assert back.task["task_contract"]["objective"] == back.ctx.task_metadata["task_contract"]["objective"] == objective
    assert current["task_contract"]["objective"] == current["metadata"]["task_contract"]["objective"] == objective
    for field in ("wake_observation", "wake_continuity"):
        assert current["metadata"][field] == back.ctx.task_metadata[field] == first.task["metadata"][field]
    assert current["metadata"]["wake_continuity"]["last_authored"] == prior.ctx.task_id
    assert BETWEEN not in str(back.ctx.messages)
    world.event(AFTER)
    world.finish(back)
    boundary = current["metadata"]["wake_observation"]["accepted_boundary"]
    assert state.load_state()[clock_module.OBSERVATION_STATE_KEY] == boundary
    consciousness_transitions.read_chain(world.root, boundary["transition_chain"])
    following = world.wake()
    assert following.task["id"] != first.task["id"] and BEFORE in str(first.opening)
    observed = world.observed(following)
    assert BEFORE not in observed and BETWEEN in observed and AFTER in observed


def _crash_retry(task_id, monkeypatch):
    from supervisor import conversation_lane

    admitted = []
    # Stop at readmission. Real dispatch could start an inline executor instead of our inert carrier.
    with monkeypatch.context() as patch:
        patch.setattr(conversation_lane, "dispatch_admitted_turn", admitted.append)
        _crash(queue, workers, patch, task_id)
    [retry] = admitted
    assert retry["task"]["id"] == task_id and retry["attempt"] == 2 and "_phase_generation" not in retry["task"]
    # Only the carrier's copy bears the handoff stamp (``hand_to_carrier``, ``_bind_inline_turn``), never the queue's
    # own row; without it no ending can claim the retry's attempt (``terminal_time.dispatched_attempt``).
    sent = {**retry["task"], "_phase_generation": retry["phase_generation"]}
    return sent, next(wid for wid, slot in workers.WORKERS.items() if not slot.busy_task_id)


@pytest.mark.parametrize("saved", [True, False], ids=["working-checkpoint", "before-first-checkpoint"])
def test_crash_retry_observes_again_only_without_saved_work(world, monkeypatch, saved):
    first = world.wake()
    if saved:
        assert working_checkpoint.save_round(first.limit, "pre_effect")
    world.event(BETWEEN)
    back = world.carry(*_crash_retry(first.ctx.task_id, monkeypatch))
    assert governing_continuation(back.task) == ("working" if saved else "")
    assert world.observe.call_count == (1 if saved else 2)
    assert (BETWEEN in world.observed(back)) == (not saved)
    assert world.safety(back) == (True, "")
    assert back.ctx.task_contract["objective"] == back.task["text"].strip()
    if saved:
        assert back.opening == first.opening
        assert back.ctx.task_contract["objective"] == first.ctx.task_contract["objective"]
    else:
        assert BETWEEN in back.ctx.task_contract["objective"]


def test_a_busy_frozen_start_keeps_the_same_observation_through_settlement(world, monkeypatch):
    from ouroboros import artifacts
    from ouroboros.evidence_packs import EvidenceUnavailable

    first, packet = _restart(world, lambda: world.event(BETWEEN), dispatch_only=True)
    frozen = packet["_working_recovery"]["source_ref"]
    reads = []

    def busy(root, tid, ref, **kwargs):
        if ref == frozen:
            reads.append(load_task_result(root, tid)["metadata"].get("wake_observation"))
            if len(reads) == 1:
                raise EvidenceUnavailable("fixture: busy source", reason="busy")
            if len(reads) == 2:
                raise OSError("fixture: wrapped lock") from EvidenceUnavailable("fixture: busy source", reason="busy")
        return read_actor_source_bytes(root, tid, ref, **kwargs)

    monkeypatch.setattr(artifacts, "read_actor_source_bytes", busy)
    back = world.carry(packet, 0)
    original = first.ctx.task_metadata["wake_observation"]
    assert all(row == original for row in reads) and len(reads) >= 3
    assert world.safety(back) == (True, "") and world.observe.call_count == 1
    assert back.ctx.task_contract["objective"] == first.ctx.task_contract["objective"]
    assert back.ctx.task_metadata["wake_continuity"] == first.ctx.task_metadata["wake_continuity"]
    world.finish(back)
    assert state.load_state()[clock_module.OBSERVATION_STATE_KEY] == original["accepted_boundary"]
    following = world.observed(world.wake())
    assert BEFORE not in following and BETWEEN in following


def _restart_wait(world):
    from ouroboros import owner_wait

    first = world.wake()
    ctx, limit = first.ctx, first.limit
    wait = owner_wait.checkpoint_owner_wait(ctx, limit.messages, {}, limit.accumulated_usage, 4, [], set())
    owner_wait.set_owner_wait(world.root, ctx.task_id, {**wait, "state": "waiting"})
    assert owner_wait.prepare_owner_wait_handoffs(world.root, workers.RUNNING, "restart") == {ctx.task_id}
    return first, workers.RUNNING[ctx.task_id]["task"]


@pytest.mark.parametrize("carrier", ["working", "owner_wait"])
def test_no_start_from_a_heartbeat_when_the_saved_wake_cannot_be_read(world, monkeypatch, carrier):
    from ouroboros import owner_wait

    if carrier == "working":
        first, packet = _restart(world, dispatch_only=True)
        target, reader = working_checkpoint, "load_recovery"
    else:
        first, packet = _restart_wait(world)
        target, reader = owner_wait, "load_owner_wait"
    assert governing_continuation(packet) == carrier
    stored = load_task_result(world.root, packet["id"])
    # A second preparation in an older version could leave unrelated notes beside this saved opening.
    write_task_result(world.root, packet["id"], stored["status"], metadata={
        **stored["metadata"], "wake_continuity": {"last_authored": "unrelated"}})
    lost = Mock(side_effect=ValueError("fixture: lost checkpoint"))
    with monkeypatch.context() as patch:
        patch.setattr(target, reader, lost)
        world.failed_start(packet, ValueError, "lost checkpoint")
    assert lost.call_count == 2 and world.turns == [first] and world.observe.call_count == 1
    end = load_task_result(world.root, packet["id"])
    assert end["status"] == "failed" and end["reason_code"] == "task_exception"
    assert end["terminal_origin"] == "host_notice" and "call count unknown" in end["trace_summary"]
    assert all(end["loop_outcome"]["usage"][k] is None for k in ("total_rounds", "prompt_tokens", "completion_tokens"))
    assert end["metadata"]["wake_observation"] == {
        k: v for k, v in first.ctx.task_metadata["wake_observation"].items() if k != "accepted_boundary"}
    assert "wake_continuity" not in end["metadata"]
    finish_pooled_wake(SimpleNamespace(consciousness=world.clock), packet["id"], end, packet)
    assert world.clock._continuity["last_authored"] != "unrelated"
    assert not state.load_state().get(clock_module.OBSERVATION_STATE_KEY)


def test_busy_owner_wait_recheck_rejects_a_wait_spent_after_the_start_read(world, monkeypatch):
    from ouroboros import loop, owner_wait
    from ouroboros.store import StoreBusy

    first, packet = _restart_wait(world)
    ctx = first.ctx
    saved = agent._load_start_continuation(ctx, packet)

    def busy(root, tid, ref):
        assert ref == ctx.owner_wait_resume["source_ref"]
        owner_wait.set_owner_wait(root, tid, lambda wait: {**wait, "state": "resumed"}, saved["wait_id"])
        raise StoreBusy("fixture: writing", reason="contention")

    monkeypatch.setattr(owner_wait, "read_actor_source_bytes", busy)
    monkeypatch.setattr(loop, "_initial_round_route", lambda *_: ("m", "high", False, "max", "max", None))
    with pytest.raises(ValueError, match="not an active planned-restart handoff"):
        loop.run_llm_loop(saved["messages"], first.limit.tools, None, world.root / "logs", Mock(), stdqueue.Queue(),
                          task_id=ctx.task_id, drive_root=world.root)


def _check_substitution(world, back, other):
    """Start with the unmodified return, then replace the observation or its evidence alone."""
    ctx, bound = back.ctx, "wake_observation"
    assert world.safety(back) == (True, "")
    own = ctx.task_metadata[bound]
    for fault, capture in {"observation": other, "evidence": {**own, "safety_source": other["safety_source"]}}.items():
        ctx.task_metadata[bound] = capture
        passed, cause = world.safety(back)
        assert not passed and cause in REFUSED, (fault, cause)
    ctx.task_metadata[bound] = own


def test_a_returned_wake_refuses_another_wakes_material(world):
    earlier = world.wake()
    world.finish(earlier)
    _, back = _pause(world)
    _check_substitution(world, back, earlier.task["metadata"]["wake_observation"])


def test_a_returned_wake_refuses_changed_material_under_its_own_id(world):
    first, back = _restart(world)
    _check_substitution(world, back, world.second_capture(first.ctx.task_id))
    ctx, bound = back.ctx, "wake_observation"
    own = ctx.task_metadata[bound]
    ctx.task_metadata[bound] = {**own, "projection_text": own["projection_text"] + " Changed."}
    passed, cause = world.safety(back)
    assert not passed and cause in REFUSED
    ctx.task_metadata[bound] = own
    [opening] = [row for row in ctx._owner_directives if row["source"] == "initial_text"]
    opening["content"] += " Changed."
    passed, cause = world.safety(back)
    assert not passed and cause in REFUSED, ("a changed opening", cause)


@pytest.mark.parametrize("fault", ["missing", "foreign_source", "second_capture", "later_boundary", "later_source"])
def test_the_clock_rejects_an_unconfirmed_boundary_on_the_same_id(world, fault):
    first = _paused(world, lambda: None)
    task_id = first.task["id"]
    stored = load_task_result(world.root, task_id)
    metadata = stored["metadata"]
    original = metadata.pop("wake_observation")
    if fault in {"second_capture", "later_boundary", "later_source"}:
        # A pre-upgrade return saved the initial_text of A while its RUNNING record held B.
        later = world.second_capture(task_id)
        assert later["accepted_boundary"] != original["accepted_boundary"]
        if fault == "later_source":
            # A coherent source, header and boundary, but the saved opening and mask are still A's.
            metadata["wake_observation"] = {**original, **{key: later[key] for key in (
                "source", "accepted_boundary", "window", "captured_at")}}
        else:
            metadata["wake_observation"] = later if fault == "second_capture" else {
                **original, "accepted_boundary": later["accepted_boundary"]}
        metadata["wake_continuity"] = {"last_authored": "unrelated"}
    elif fault == "foreign_source":
        original["source"]["task_id"] = "another-task"
        metadata["wake_observation"] = original
    metadata["task_contract"] = {**stored["task_contract"], "objective": BETWEEN}
    write_task_result(world.root, task_id, stored["status"], metadata=metadata, task_contract=metadata["task_contract"])
    before = world.observe.call_count
    back = world.resume(task_id)
    assert world.observe.call_count == before
    assert back.ctx.messages[1] == first.opening and back.task["text"] == first.opening["content"]
    assert BETWEEN not in back.ctx.task_contract["objective"]
    passed, cause = world.safety(back)
    assert not passed and cause in REFUSED | {"missing_wake_binding"}
    running = load_task_result(world.root, task_id)["metadata"]
    assert not running.get("wake_observation", {}).get("accepted_boundary")
    assert "wake_continuity" not in running
    world.finish(back)
    assert not state.load_state().get(clock_module.OBSERVATION_STATE_KEY)
    following = world.observed(world.wake())
    assert BEFORE in following and (fault in {"missing", "foreign_source"} or BETWEEN in following)


def test_a_pruned_unaccepted_tip_preserves_the_opening_but_repeats_the_window(world, monkeypatch):
    first = _paused(world, lambda: world.event(BETWEEN))
    original = first.ctx.task_metadata["wake_observation"]
    tip = original["accepted_boundary"]["transition_chain"]["link"]
    (world.root / consciousness_transitions.CHAIN_REL / f"{tip}.json").unlink()
    with monkeypatch.context() as patch:
        patch.setattr(consciousness_transitions, "read_chain", lambda *_: pytest.fail("only the tip"))
        back = world.resume(first.ctx.task_id)
    assert back.opening == first.opening and world.safety(back) == (True, "")
    assert not back.ctx.task_metadata["wake_observation"].get("accepted_boundary")
    world.finish(back)
    assert not state.load_state().get(clock_module.OBSERVATION_STATE_KEY)
    following = world.observed(world.wake())
    assert BEFORE in following and BETWEEN in following


def _no_mask(*, strict):
    raise ValueError("fixture: no mask")


@pytest.mark.parametrize("form", [None, "nano_pointer"])
def test_a_failed_mask_stays_failed_but_the_minds_own_capture_survives(world, monkeypatch, form):
    world.form = form
    with monkeypatch.context() as patch:
        patch.setattr(world.h.module, "configured_secret_values", _no_mask)
        first = _paused(world, lambda: world.event(BETWEEN))
    back = world.resume(first.task["id"])
    assert first.before == world.safety(back) == (False, "observation_mask_unavailable")
    assert world.observe.call_count == 1 and back.task["text"] == first.opening["content"]
    assert back.ctx.task_contract["objective"] == first.ctx.task_contract["objective"]
    original = first.task["metadata"]["wake_observation"]
    assert back.ctx.task_metadata["wake_observation"] == original
    assert back.ctx.task_metadata["wake_continuity"] == first.task["metadata"]["wake_continuity"]
    world.finish(back)
    assert state.load_state()[clock_module.OBSERVATION_STATE_KEY] == original["accepted_boundary"]
    observed = world.observed(world.wake())
    assert BETWEEN in observed and BEFORE not in observed


def _return_agent(world):
    from tests._agent_entry_helpers import task_entry_agent

    runner = task_entry_agent(world.root, None)
    runner.env = agent.Env(repo_dir=REPO, drive_root=world.root)
    runner.tools = SimpleNamespace(_ctx=None)
    runner._start_task_heartbeat_loop = lambda _tid: None
    runner.handle_task = lambda task: agent.OuroborosAgent._handle_task_scoped(runner, task)
    return runner


def _unsaved_start(world, monkeypatch, packet, wid, *, error=OSError):
    write = Mock(side_effect=error("fixture: start write failed"))
    with monkeypatch.context() as patch:
        patch.setattr(agent, "write_task_result", write)
        patch.setattr(agent, "ToolContext", lambda **kw: pytest.fail("built context without a saved start"))
        with pytest.raises(error):
            world.carry(packet, wid, runner=_return_agent(world))
    assert write.call_args.kwargs["metadata"]["wake_observation"]["accepted_boundary"]
    return load_task_result(world.root, packet["id"], strict=True)


def test_unsaved_first_wake_leaves_its_events_for_the_next_wake(world, monkeypatch):
    packet, wid = world.admit()
    end = _unsaved_start(world, monkeypatch, packet, wid)
    assert end["status"] == "failed" and end["reason_code"] == "task_exception"
    tid = packet["id"]
    finish_pooled_wake(SimpleNamespace(consciousness=world.clock), tid, end, packet)
    workers.RUNNING.pop(tid)
    assert world.clock._last_wake_outcome == "failed"
    assert not state.load_state().get(clock_module.OBSERVATION_STATE_KEY)
    assert BEFORE in world.observed(world.wake())


@pytest.mark.parametrize("reason", ["task_exception", "worker_crash_retry_exhausted"])
def test_unsaved_crash_retry_keeps_the_last_accepted_boundary(world, monkeypatch, reason):
    prior = world.wake()
    world.finish(prior)
    accepted = state.load_state()[clock_module.OBSERVATION_STATE_KEY]
    world.event(BETWEEN)
    first = world.wake()
    tid = first.ctx.task_id
    original = first.ctx.task_metadata["wake_observation"]
    tip = original["accepted_boundary"]["transition_chain"]["link"]
    retained = {k: v for k, v in original.items() if k != "accepted_boundary"}
    world.event(AFTER)
    packet, wid = _crash_retry(tid, monkeypatch)
    assert not governing_continuation(packet)
    if reason == "task_exception":
        end = _unsaved_start(world, monkeypatch, packet, wid)
    else:
        from supervisor import worker_health

        # The carrier dies after pruning but before RUNNING, outside the agent's exception handler.
        meta, slot = workers.RUNNING[tid], workers.WORKERS[wid]
        meta["worker_id"], slot.busy_task_id = wid, tid
        interrupted = _unsaved_start(world, monkeypatch, packet, wid, error=SystemExit)
        assert interrupted["status"] == "interrupted" and interrupted["task_attempt"] != packet["_attempt"]
        assert interrupted["metadata"]["wake_observation"] == retained
        slot.proc.terminate()
        monkeypatch.setattr(workers, "QUEUE_MAX_RETRIES", 1)
        monkeypatch.setattr(workers, "send_with_budget", Mock())
        monkeypatch.setattr(workers, "reconstruct_task_cost", lambda *_a, **_k: {})
        worker_health._recover_crashed_task_without_terminal({
            "worker": slot, "worker_id": wid, "task_id": tid, "task": meta["task"], "meta": meta,
            "attempt": meta["attempt"], "exitcode": -9, "drive_root": str(world.root),
        }, queue, current=interrupted)
        assert tid not in workers.RUNNING
        end = load_task_result(world.root, tid, strict=True)
    assert end["status"] == "failed" and end["reason_code"] == reason
    assert not (world.root / consciousness_transitions.CHAIN_REL / f"{tip}.json").exists()
    assert end["metadata"]["wake_observation"] == retained
    assert "wake_continuity" not in end["metadata"]
    finish_pooled_wake(SimpleNamespace(consciousness=world.clock), tid, end, packet)
    if reason == "task_exception":
        workers.RUNNING.pop(tid)
    assert world.clock._last_wake_outcome == "failed"
    assert state.load_state()[clock_module.OBSERVATION_STATE_KEY] == accepted
    following = world.observed(world.wake())
    assert BEFORE not in following and BETWEEN in following and AFTER in following


@pytest.mark.parametrize("saved", [False, True], ids=["fresh", "working-checkpoint"])
def test_stop_before_retry_start_keeps_the_last_confirmed_wake(world, monkeypatch, saved):
    from ouroboros import cancel_intents
    from ouroboros.model_wait import task_model_wait_scope
    from tests._cancel_intents_shared import stub_worker_retirement

    prior = world.wake()
    world.finish(prior)
    accepted = state.load_state()[clock_module.OBSERVATION_STATE_KEY]
    world.event(BETWEEN)
    first = world.wake()
    tid = first.ctx.task_id
    original = first.ctx.task_metadata["wake_observation"]["accepted_boundary"]
    tip = world.root / consciousness_transitions.CHAIN_REL / f"{original['transition_chain']['link']}.json"
    if saved:
        assert working_checkpoint.save_round(first.limit, "pre_effect")
    world.event(AFTER)
    packet, wid = _crash_retry(tid, monkeypatch)
    slot = workers.WORKERS[wid]
    assert isinstance(slot.proc, InertProcess) and slot.proc.is_alive()
    workers.RUNNING[tid]["worker_id"], slot.busy_task_id = wid, tid
    stub_worker_retirement(queue, workers, monkeypatch)
    monkeypatch.setattr(worker_pool_lifecycle, "remember_launch_groups", Mock())

    def stop_at_write(task):
        assert tip.exists() is saved
        assert (task["metadata"]["wake_observation"]["accepted_boundary"] == original) is saved
        cancel_intents.request_cancel(world.root, tid, source="http_single")
        return False

    runner = _return_agent(world)
    runner._persist_running_record = stop_at_write
    with task_model_wait_scope(task=packet, drive_root=world.root, event_queue=None, worker_slot_held=True):
        world.carry(packet, wid, runner=runner)
    assert queue.cancel_task_custody(tid, deliver=False) == queue.CANCEL_CANCELLED
    assert not slot.proc.is_alive() and tid not in workers.RUNNING
    end = load_task_result(world.root, tid, strict=True)
    assert end["status"] == "cancelled" and end["cancel_origin"]["source"] == "http_single"
    finish_pooled_wake(SimpleNamespace(consciousness=world.clock), tid, end, packet)
    settled = state.load_state()
    following = world.wake()
    observed = world.observed(following)
    assert BEFORE not in observed and AFTER in observed
    assert (BETWEEN in observed) == (not saved)
    assert settled[clock_module.OBSERVATION_STATE_KEY] == (original if saved else accepted)
    assert ("wake_continuity" in end["metadata"]) is saved
    assert following.ctx.task_metadata["wake_continuity"]["last_authored"] == prior.ctx.task_id
    world.finish(following)
    assert state.load_state()[clock_module.OBSERVATION_STATE_KEY]["task_id"] == following.ctx.task_id


@pytest.mark.parametrize("entry", ["carrier", "inline", "deployment"])
@pytest.mark.parametrize("saved", [False, True], ids=["fresh", "working-checkpoint"])
def test_stop_or_finalize_at_the_retry_entry_keeps_the_last_confirmed_wake(world, monkeypatch, saved, entry):
    from ouroboros import deployment_extensions
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.task_carrier import EXECUTOR_INLINE_DEGRADED, LANE_CONVERSATION
    from supervisor.worker_process import run_worker_task

    prior = world.wake()
    world.finish(prior)
    accepted = state.load_state()[clock_module.OBSERVATION_STATE_KEY]
    world.event(BETWEEN)
    first = world.wake()
    tid, kept = first.ctx.task_id, first.ctx.task_metadata["wake_observation"]
    if saved:
        assert working_checkpoint.save_round(first.limit, "pre_effect")
    world.event(AFTER)
    packet, wid = _crash_retry(tid, monkeypatch)
    runner = _return_agent(world)
    runner.handle_task = agent.OuroborosAgent.handle_task.__get__(runner)  # the real entry and its pre-start probe
    runner._prepare_task_start = lambda *_: ("fixture", None)
    runner._persist_running_record = lambda *_: pytest.fail("the body must not start")
    seen, frames = [], stdqueue.Queue()
    # Inline, an immediate Stop has no worker to kill and settle it: the probe's "cancelled" ends the turn here.
    inline = entry == "inline"
    reason = {"carrier": "finalize_requested", "inline": "cancelled", "deployment": deployment_extensions.HOLD_REASON}[entry]

    def control(waiter, **kw):
        seen.append(kw.get("before_task_start"))
        if inline:  # as ``_control_reason`` records the immediate Stop it read
            waiter.control_origin = {"source": "http_single", "stop_policy": "immediate"}
        return reason

    with monkeypatch.context() as patch:
        patch.setattr("ouroboros.model_wait.dispatch_control_reason", control)
        if entry == "deployment":  # the first check refuses through emit_task_results, before agent entry
            runner.llm = runner.memory = None
            patch.setattr(workers, "send_with_budget", lambda *_a, **_kw: None)
            patch.setattr(deployment_extensions, "hold_reason", lambda: reason)
            patch.setattr(deployment_extensions, "hold_text", lambda: "Required extension missing.")
            world.carry(packet, wid, runner=runner)
        elif inline:  # the degraded executor runs the same body over a shallow copy of the live admission
            owner = {**(packet.get("_execution_owner") or {}), "lane": LANE_CONVERSATION,
                     "executor": EXECUTOR_INLINE_DEGRADED}
            run_worker_task(runner, {**packet, "_execution_owner": owner}, wid=wid,
                            out_q=_LaneFrames(frames, workers), repo_dir=str(REPO), drive_root=str(world.root))
        else:
            with pytest.raises(PhysicalDispatchInterrupted, match="finalize_requested"):
                world.carry(packet, wid, runner=runner)
    assert seen == ([] if entry == "deployment" else [True])
    end = load_task_result(world.root, tid, strict=True)
    assert end["status"] == ("failed" if entry == "deployment" else "cancelled") and end["reason_code"] == reason
    assert end["task_attempt"] == packet["_attempt"] == 2  # the retry's own attempt claims the ending
    if inline:  # the inline executor releases its turn at once, the Stop's origin kept
        assert end["cancel_origin"]["source"] == "http_single"
        done = [f for f in frames.queue if isinstance(f, dict) and f.get("type") == "task_done"]
        assert [f["status"] for f in done] == ["cancelled"]
    # The row's confirmed read survives; the observation prepared for the unstarted retry never does.
    assert end["metadata"]["wake_observation"] == (kept if saved else {
        k: v for k, v in kept.items() if k != "accepted_boundary"})
    assert ("wake_continuity" in end["metadata"]) is saved
    finish_pooled_wake(SimpleNamespace(consciousness=world.clock), tid, end, packet)
    workers.RUNNING.pop(tid, None)
    settled = state.load_state()[clock_module.OBSERVATION_STATE_KEY]
    assert settled == (kept["accepted_boundary"] if saved else accepted)
    observed = world.observed(world.wake())
    assert BEFORE not in observed and AFTER in observed and (BETWEEN in observed) == (not saved)


def test_unsaved_resume_leaves_the_exact_wake_for_recovery(world, monkeypatch):
    first = _paused(world, lambda: world.event(BETWEEN))
    tid = first.ctx.task_id
    assert queue.resume_budget_paused_task(tid)["ok"]
    packet = world.dispatch()
    granted = load_task_result(world.root, tid)
    assert granted["task_attempt"] != packet["_attempt"]
    row = _unsaved_start(world, monkeypatch, packet, 0)
    assert row["budget_pause"] == granted["budget_pause"] and row["status"] == granted["status"]
    with monkeypatch.context() as patch:
        patch.setattr("supervisor.conversation_lane.dispatch_admitted_turn", lambda *_a, **_k: pytest.fail("must park"))
        _crash(queue, workers, patch, tid)
    back = world.resume(tid)
    assert back.opening == first.opening and world.observe.call_count == 1
    assert world.safety(back) == (True, "")
    world.finish(back)
    assert load_task_result(world.root, tid)["task_attempt"] == packet["_attempt"]
    accepted = first.ctx.task_metadata["wake_observation"]["accepted_boundary"]
    assert state.load_state()[clock_module.OBSERVATION_STATE_KEY] == accepted


@pytest.mark.parametrize("stage", ["read", "write"])
def test_stop_during_wake_recovery_leaves_the_ending_to_the_supervisor(world, monkeypatch, stage):
    from ouroboros import artifacts, cancel_intents
    from ouroboros.evidence_packs import EvidenceUnavailable
    from ouroboros.model_wait import task_model_wait_scope

    first, packet = _restart(world, dispatch_only=True)
    tid = packet["id"]
    runner = _return_agent(world)

    def refuse_start(task):
        assert stage == "write", "Stop must end the read before the write"
        assert task["metadata"]["wake_observation"] == first.ctx.task_metadata["wake_observation"]
        cancel_intents.request_cancel(world.root, tid, source="http_single")
        return False

    runner._persist_running_record = refuse_start

    def busy(root, task_id, ref, **kwargs):
        if stage == "read" and ref == first.ctx.task_metadata["wake_observation"]["source"]:
            assert not cancel_intents.active_intent(root, task_id), "Stop must end the first wait"
            cancel_intents.request_cancel(root, task_id, source="http_single")
            raise EvidenceUnavailable("fixture: busy", reason="busy")
        return read_actor_source_bytes(root, task_id, ref, **kwargs)

    monkeypatch.setattr(artifacts, "read_actor_source_bytes", busy)
    with task_model_wait_scope(task=packet, drive_root=world.root, event_queue=None, worker_slot_held=True):
        assert runner.handle_task(packet) == []
    assert cancel_intents.active_intent(world.root, tid) and tid in workers.RUNNING
    assert load_task_result(world.root, tid)["status"] not in {"failed", "cancelled", "completed"}


def _sleep_now(turn):
    turn.ctx._model_sleep = {"sleep_id": "s1", "mode": "cold", "wake_at": "2001-01-01T00:00:00+00:00"}
    budget_pause.enter_cold_sleep(turn.limit)
    pytest.fail("sleep did not park")


@pytest.mark.parametrize("reason, attempts", [("contention", 2), ("uninspectable", 1)])
def test_failed_return_retries_only_a_contended_record(tmp_path, monkeypatch, reason, attempts):
    from ouroboros.model_wait import task_model_wait_scope
    from ouroboros.store import StoreBusy
    from supervisor.exact_resume_publication import record_failed_wake_return

    ctx, _ = _loop_ctx(tmp_path)
    point = {"pause_id": "sleep", "pause_generation": 1, "source_ref": {"path": "saved"}}
    ctx.budget_pause_resume = {**point, "grant_id": "g", "grant_generation": 2}
    pause = {**point, "state": "resume_granted", "reason": "sleep", "task_attempt": ctx.task_attempt,
             "grant": {"grant_id": "g", "generation": 2}}
    read = Mock(return_value=pause)
    write = Mock(side_effect=[StoreBusy("fixture", reason=reason), None])
    monkeypatch.setattr(budget_pause, "budget_pause_row", read)
    monkeypatch.setattr(budget_pause, "set_budget_pause", write)
    with task_model_wait_scope(task={"id": ctx.task_id}, drive_root=tmp_path, event_queue=None, worker_slot_held=True):
        record_failed_wake_return(ctx)
    assert read.call_count == write.call_count == attempts
    assert write.call_args.args[2]["grant"] == {**pause["grant"], "return_refusal": "saved_work_unverified"}


@pytest.mark.parametrize("reason", ["deadline", "finalize_requested", "cancelled"])
def test_control_during_grant_recheck_keeps_the_unconsumed_grant(tmp_path, monkeypatch, reason):
    from ouroboros import cancel_intents, loop
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.model_wait import task_model_wait_scope
    from ouroboros.store import StoreBusy
    from tests._budget_pause_exact_helpers import _parked

    q, _, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    task, _ = _parked(tmp_path, monkeypatch)
    tid = task["id"]
    assert q.resume_budget_paused_task(tid)["ok"]
    workers.PENDING.remove(task)  # the worker has taken the handoff
    ctx, _ = _loop_ctx(tmp_path, tid)
    ctx.task_metadata = task["metadata"] = {"initiator": "consciousness", "wake_cause": "own_clock"}
    ctx.budget_pause_resume = task["_budget_pause_resume"]
    saved = budget_pause.load_budget_pause(ctx)
    runner = _return_agent(SimpleNamespace(root=tmp_path))
    runner.llm, runner.tools._ctx = None, ctx
    runner._prepare_task_context = lambda *_: (ctx, saved["messages"], {"opening_effort": "high"})
    monkeypatch.setattr(loop, "_initial_round_route", lambda *_: ("m", "high", False, "max", "max", None))
    recheck = Mock(side_effect=[StoreBusy("fixture", reason="contention")])
    monkeypatch.setattr(loop, "load_budget_pause", recheck)
    with task_model_wait_scope(task=task, drive_root=tmp_path, event_queue=None, worker_slot_held=True) as waiter:
        if reason == "cancelled":
            cancel_intents.request_cancel(tmp_path, tid, source="http_single")
            assert runner.handle_task(task) == []
        else:
            monkeypatch.setattr(waiter, "control_reason", lambda **_: reason)
            with pytest.raises(PhysicalDispatchInterrupted) as stopped:
                runner.handle_task(task)
            assert stopped.value.control_reason == reason
    recheck.assert_called_once_with(ctx)
    row = load_task_result(tmp_path, tid)
    assert row["status"] not in {"failed", "cancelled", "completed"}
    assert row["budget_pause"]["grant"] == saved["_pause_row"]["grant"]


def test_losing_a_worker_before_it_reads_a_ready_wake_keeps_the_wake_due(world, monkeypatch):
    from ouroboros.work_stop import continuation_refusal
    from supervisor.sleep_wake import wake_ready_sleepers

    monkeypatch.setattr("ouroboros.model_sleep.cold_blockers", lambda *_a, **_kw: [])
    first = world.wake(_sleep_now)
    tid = first.ctx.task_id
    budget_pause.end_dispatch_fence(tid)
    assert wake_ready_sleepers(queue, only=tid)[0]["ok"]
    lost = pickle.loads(pickle.dumps(world.dispatch()))  # the lost worker's private copy
    with monkeypatch.context() as patch:
        patch.setattr("supervisor.conversation_lane.dispatch_admitted_turn", lambda *_a, **_k: pytest.fail("must park"))
        _crash(queue, workers, patch, tid)
    [parked] = workers.PENDING
    assert not continuation_refusal(parked)
    row = load_task_result(world.root, tid)
    assert row["reason_code"] == "model_sleeping" and row["budget_pause"]["grant"]["revoked_at"]
    assert "refusal" not in row["resource_limit"]
    assert wake_ready_sleepers(queue, only=tid)[0]["ok"]
    next_packet = world.dispatch()
    assert next_packet["_budget_pause_resume"]["grant_id"] != lost["_budget_pause_resume"]["grant_id"]
    ctx, _ = _loop_ctx(world.root, tid, attempt=lost["_attempt"])
    with pytest.raises(ValueError, match="no live single-use grant"):
        agent._load_start_continuation(ctx, lost)  # even a late failure belongs to the lost grant alone
    assert not budget_pause.budget_pause_row(world.root, tid)["grant"].get("return_refusal")
    back = world.carry(next_packet, 0)
    assert back.opening == first.opening and world.observe.call_count == 1


@pytest.mark.parametrize("fault, form", [
    ("grant", None), ("old_grant", "projection_text"), ("record", "projection_text"),
    ("source", "projection_text"), ("source", "nano_pointer"), ("unsent", "projection_text"),
    ("unsent", "nano_pointer"), ("abandoned", "nano_pointer"), ("sleep", "projection_text"),
    ("recheck", "projection_text"), ("authority", "projection_text"), ("restart", "projection_text"),
])
def test_a_failed_return_parks_the_same_wake_until_its_sources_can_be_read(world, monkeypatch, fault, form):
    from ouroboros import artifacts, model_sleep, task_results
    from supervisor.sleep_wake import wake_ready_sleepers

    world.form = form
    sleep = fault in {"sleep", "recheck", "restart"}

    def stop(turn):
        if fault == "old_grant":
            turn.ctx._owner_directives[0].pop("wake_source_sha256")
        if fault in {"unsent", "abandoned"}:
            del turn.limit.messages[2:]
            turn.limit.round_idx, turn.limit.accumulated_usage = 0, {}
            if fault == "abandoned":
                turn.ctx._abandoned_model_attempts = ["first-send"]
                turn.limit.round_idx, turn.limit.budget_tail = 1, "no_tool"
        if sleep:
            _sleep_now(turn)
        if fault == "authority":
            budget_pause.request_pause(turn.limit, rail=budget_pause.RAIL_CONTROL_AUTHORITY, scope="task",
                                       cause="owner_pause_authority_unreadable", reason_text="fixture: busy")
            pytest.fail("technical wait did not park")
        assert request_owner_pause(turn.ctx.task_id, request_id="fixture-pause")["ok"]
        budget_pause.enter_owner_pause(turn.limit)

    with monkeypatch.context() as patch:
        if form == "nano_pointer":
            patch.setattr(world.h.module, "configured_secret_values", _no_mask)
        patch.setattr(model_sleep, "cold_blockers", lambda *_a, **_kw: [])
        first = world.wake(stop)
    tid = first.ctx.task_id
    budget_pause.end_dispatch_fence(tid)
    world.event(BETWEEN)
    if sleep:
        assert wake_ready_sleepers(queue, only=tid)[0]["ok"]
    elif fault == "authority":
        assert workers.PENDING[0]["_budget_pause_resume"]["authority"] == "authority_readable"
    else:
        assert queue.resume_budget_paused_task(tid)["ok"]
    packet = world.dispatch()
    granted = budget_pause.budget_pause_row(world.root, tid)
    original = first.ctx.task_metadata["wake_observation"]
    # A permanently absent observation after an automatic wake must not trigger repeated launches.
    error = FileNotFoundError if fault == "sleep" else OSError
    failed = Mock(side_effect=error("fixture: read interrupted"))
    expected = granted["source_ref"] if fault.endswith("grant") or fault == "recheck" else original["source"]
    if fault == "abandoned":
        assert granted["resume_point"]["abandoned_model_attempts"] == ["first-send"]
    if fault in {"unsent", "abandoned"} and form == "nano_pointer":
        expected = json.loads(first.opening["content"].splitlines()[-1])

    def unreadable(root, task_id, ref, **kwargs):
        if ref == expected:
            failed()
        return read_actor_source_bytes(root, task_id, ref, **kwargs)

    with monkeypatch.context() as patch:
        if fault == "recheck":
            from ouroboros import loop

            runner = _return_agent(world)
            runner.llm = None

            def prepare(task, _refusal):
                ctx, _ = _loop_ctx(world.root, tid, direct=True, attempt=task["_attempt"])
                ctx.task_metadata, ctx.task_contract = task["metadata"], task.get("task_contract") or {}
                saved = agent._load_start_continuation(ctx, task)
                assert runner._persist_running_record(task)
                runner.tools._ctx = ctx
                patch.setattr(artifacts, "read_actor_source_bytes", unreadable)
                return ctx, saved["messages"], {"opening_effort": "high"}

            runner._prepare_task_context = prepare
            patch.setattr(loop, "_initial_round_route", lambda *_: ("m", "high", False, "max", "max", None))
            with pytest.raises(error, match="read interrupted"):
                world.carry(packet, 0, runner=runner)
        elif fault == "record":
            patch.setattr(task_results, "load_task_result", lambda *a, **kw: (
                failed() if kw.get("body_only") else load_task_result(*a, **kw)))
        else:
            patch.setattr(artifacts, "read_actor_source_bytes", unreadable)
        if fault != "recheck":
            world.failed_start(packet, error, "read interrupted")
        assert failed.call_count == 2 and world.turns == [first]
    assert load_task_result(world.root, tid)["metadata"]["wake_observation"] == original
    if fault == "restart":
        world.boot()  # shutdown gets the failed grant before the worker reaper does
    else:
        with monkeypatch.context() as patch:
            patch.setattr("supervisor.conversation_lane.dispatch_admitted_turn", lambda *_a, **_k: pytest.fail("must park"))
            _crash(queue, workers, patch, tid)
    [parked] = workers.PENDING
    assert parked["id"] == tid and tid not in workers.RUNNING
    # A published PENDING row carries absent resume fields as null. Neither form selects a grant.
    assert parked.get("_budget_pause_resume") is None and not governing_continuation(parked)
    row = load_task_result(world.root, tid)
    pause = row["budget_pause"]
    assert row["status"] == "scheduled" and pause["state"] == "paused"
    assert pause["grant"]["revoked_at"] and pause["grant"]["grant_id"] == granted["grant"]["grant_id"]
    assert pause["source_ref"] == granted["source_ref"] and pause["pause_id"] == granted["pause_id"]
    assert row["metadata"]["wake_observation"] == original
    assert not state.load_state().get(clock_module.OBSERVATION_STATE_KEY)
    if sleep or fault == "authority":
        from ouroboros.work_stop import continuation_refusal

        refusal = continuation_refusal(parked)
        assert refusal["reason"] == "restore_refused:saved_work_unverified"
        assert row["reason_code"] == "restore_refused"
        assert row["resource_limit"]["resume_policy"] == budget_pause.RESUME_POLICY
        events = map(json.loads, (world.root / "logs/events.jsonl").read_text(encoding="utf-8").splitlines())
        [event] = [e for e in events if e.get("type") == "budget_scope_paused" and e.get("task_id") == tid
                   and e.get("park_grant_id") == granted["grant"]["grant_id"]]
        assert event["pause_id"] == granted["pause_id"] == refusal["pause_id"]
        assert refusal["task_attempt"] == packet["_attempt"] and refusal["grant_id"] == event["park_grant_id"]
        assert event["refusal"] == row["resource_limit"]["refusal"] == refusal
        assert event["auto_resume"] is row["resource_limit"]["auto_resume"] is False
        assert not any(outcome["ok"] for outcome in wake_ready_sleepers(queue, only=tid))
    back = world.resume(tid)
    assert back.ctx.messages[1] == first.opening and world.observe.call_count == 1
    assert back.ctx.task_contract["objective"] == first.ctx.task_contract["objective"]
    assert back.ctx.task_metadata["wake_observation"] == original
    assert world.safety(back) == ((False, "observation_mask_unavailable") if form == "nano_pointer" else (True, ""))
    world.finish(back)
    assert state.load_state()[clock_module.OBSERVATION_STATE_KEY] == original["accepted_boundary"]
    following = world.observed(world.wake())
    assert BEFORE not in following and BETWEEN in following


@pytest.mark.parametrize("legacy, form, replaced", [
    pytest.param(True, None, True, id="old-full-second-capture"),
    pytest.param(True, "projection_text", True, id="old-projection-second-capture"),
    pytest.param(True, "projection_text", False, id="old-projection-same-capture"),
    pytest.param(False, None, True, id="new-full-second-capture"),
])
def test_a_missing_mask_cannot_bind_a_second_capture_to_the_saved_opening(world, monkeypatch, legacy, form, replaced):
    """An old worker could park the loop's opening A over its own later RUNNING document B."""
    world.form = form

    def pause(turn):
        if legacy:  # the old host kept just these two fields when the mask failed
            [opening] = turn.ctx._owner_directives
            turn.ctx._owner_directives = [{key: opening[key] for key in ("source", "content")}]
        turn.before = world.safety(turn)
        if replaced:
            later = world.second_capture(turn.ctx.task_id)
            original = turn.task["metadata"]["wake_observation"]
            assert later["safety_source_error"] == original["safety_source_error"] == "observation_mask_unavailable"
            assert later["source"] != original["source"] and later["accepted_boundary"] != original["accepted_boundary"]
            other = {**turn.ctx.task_contract, "objective": BETWEEN}
            write_task_result(world.root, turn.ctx.task_id, "running", task_contract=other, metadata={
                **turn.task["metadata"], "task_contract": other, "wake_observation": later,
                "wake_continuity": {"last_authored": "unrelated"}})
        else:
            world.event(BETWEEN)
        assert request_owner_pause(turn.ctx.task_id, request_id="mask-outage")["ok"]
        budget_pause.enter_owner_pause(turn.limit)

    with monkeypatch.context() as patch:
        patch.setattr(world.h.module, "configured_secret_values", _no_mask)
        first = world.wake(pause)
    task_id = first.task["id"]
    budget_pause.end_dispatch_fence(task_id)
    back = world.resume(task_id)
    assert first.before == world.safety(back) == (False, "observation_mask_unavailable")
    assert not world.h.calls and back.ctx.messages[1] == first.opening
    assert BETWEEN not in back.ctx.task_contract["objective"]
    if not replaced:
        assert back.ctx.task_contract["objective"] == first.ctx.task_contract["objective"]
    running = load_task_result(world.root, task_id)["metadata"]
    world.finish(back)
    expected = None if replaced else first.task["metadata"]["wake_observation"]["accepted_boundary"]
    assert state.load_state().get(clock_module.OBSERVATION_STATE_KEY) == expected
    assert running["wake_observation"].get("accepted_boundary") == expected
    assert running.get("wake_continuity") == (None if replaced else first.task["metadata"]["wake_continuity"])
    assert world.observe.call_count == 1 + replaced
    observed = world.observed(world.wake())
    assert BETWEEN in observed and (BEFORE in observed) == replaced


@pytest.mark.parametrize("binding", ["digest", "overview", "second_capture"])
def test_an_old_unstamped_opening_is_not_recertified_on_return(world, monkeypatch, binding):
    from ouroboros import safety_wake
    from ouroboros.chat_chain import retain_memory_source

    def previous_format(task, facts, *args):
        actor = SimpleNamespace(drive_root=world.root, task_id=task["id"])
        facts["safety_source"] = retain_memory_source(
            actor, "wake_check_evidence", b'{"mask_stamp":"old-process-key"}', extension="json")

    def old_opening(turn):
        if binding != "digest":
            turn.ctx._owner_directives[0].pop("wake_source_sha256")
        if binding == "second_capture":
            tid = turn.ctx.task_id
            write_task_result(world.root, tid, "running", metadata={
                **turn.ctx.task_metadata, "wake_observation": world.second_capture(tid)})
        else:
            world.event(BETWEEN)

    world.form = "projection_text" if binding == "overview" else None
    with monkeypatch.context() as patch:
        patch.setattr(safety_wake, "bind", previous_format)
        first = _paused(world, lambda: None, before_save=old_opening)
    back = world.resume(first.task["id"])
    assert first.before == (False, "legacy_observation_unverified")
    if binding == "second_capture":
        assert "wake_observation" not in back.ctx.task_metadata
        assert world.safety(back) == (False, "missing_wake_binding")
    else:
        assert world.safety(back) == first.before
    assert back.opening == first.opening and not world.h.calls
    assert world.observe.call_count == 1 + (binding == "second_capture")
    world.finish(back)
    assert not state.load_state().get(clock_module.OBSERVATION_STATE_KEY)


@pytest.mark.parametrize("inline", [False, True])
def test_pre_body_pause_keeps_the_first_step_in_the_pending_snapshot(world, inline):
    from ouroboros.owner_pause import read_fence
    from supervisor.worker_chat_lane import prepare_conversation_task

    sent, wid = world.admit()
    task_id = sent["id"]
    seed = workers.RUNNING[task_id]["task"]["_wake_prepare"]
    seed["now"] = time.time() - 600
    # The degraded inline executor dispatches a shallow copy of the live admission.
    admission = workers.RUNNING[task_id]["task"]
    draft = {"source": "host_draft", "objective": admission["text"]}
    admission["task_contract"] = admission["metadata"]["task_contract"] = draft
    tentative = prepare_conversation_task(None, dict(admission) if inline else pickle.loads(world.admitted[task_id]), world.root)
    assert BEFORE in tentative["text"] and "wake_observation" not in admission["metadata"]
    assert draft["objective"] == admission["text"] == sent["text"]
    assert request_owner_pause(task_id, request_id="pause-before-body")["ok"]
    owner = SimpleNamespace(executed_seconds=lambda: 0.0, prestart_pause_fence=read_fence(world.root, task_id))
    error = SimpleNamespace(before_task_start=True, control_reason=budget_pause.RAIL_OWNER_PAUSE)
    event = budget_pause.prestart_pause_event(tentative, error, owner)
    park_lane_pause(event, worker_id=wid)
    world.event(BETWEEN)
    world.boot()
    [pending] = workers.PENDING
    assert pending["_budget_pause"]["before_task_start"] and pending["_budget_pause"]["physical_calls"] == 0
    assert pending["_wake_prepare"]["now"] == seed["now"]
    since = time.time()
    before = world.observe.call_count
    back = world.resume(task_id)
    assert not governing_continuation(back.task)
    assert world.observe.call_count == before + 1
    assert world.safety(back) == (True, "")
    assert BEFORE in world.observed(back) and BETWEEN in world.observed(back)
    assert world.observe.call_args.kwargs["since"] == seed["since"]
    for row in (back.task, load_task_result(world.root, task_id)):
        assert row["task_contract"]["objective"] == row["metadata"]["task_contract"]["objective"] == back.task["text"].strip()
    assert world.observe.call_args.kwargs["now"] >= since
    assert clock_module._iso(seed["now"]) in back.task["text"]


def test_the_clock_only_replaces_a_draft_derived_from_its_seed(world):
    sent, _ = world.admit()
    for owner in (sent, sent["metadata"]):
        owner["task_contract"] = {"source": "host_draft", "objective": sent["text"]}
    sent["objective"] = "Review the reading list."
    consciousness_wake.prepare_wake(sent, world.root)
    assert BEFORE in sent["text"]
    assert sent["task_contract"]["objective"] == sent["metadata"]["task_contract"]["objective"] == sent["objective"]


def test_a_direct_pause_keeps_the_exact_input_behind_its_shorter_opening(world):
    world.form = "projection_text"

    def pause(turn):
        # A direct turn's live wait owner also gives the pause its park_task.
        turn.ctx.model_wait_context = SimpleNamespace(task=turn.task, continuation_state=lambda: {})
        assert request_owner_pause(turn.ctx.task_id, request_id="fixture-park")["ok"]
        budget_pause.enter_owner_pause(turn.limit)

    first = world.wake(pause)
    task_id = first.task["id"]
    budget_pause.end_dispatch_fence(task_id)
    stored = load_task_result(world.root, task_id)
    whole = first.task["text"]
    assert stored["park_task"]["text"] == whole != first.opening["content"]
    assert stored["task_contract"]["objective"] != whole  # final newline
    old = {**stored["task_contract"], "disabled_tools": ["fixture-only"]}
    write_task_result(world.root, task_id, stored["status"], task_contract=old,
                      metadata={**stored["metadata"], "disabled_tools": old["disabled_tools"], "task_contract": old})
    back = world.resume(task_id)
    assert back.task["text"] == whole and back.ctx.messages[1] == first.opening
    assert back.ctx.task_contract["objective"] == first.ctx.task_contract["objective"]
    assert back.ctx.task_contract["disabled_tools"] == first.ctx.task_contract["disabled_tools"]
    assert back.ctx.task_metadata["disabled_tools"] == first.ctx.task_metadata["disabled_tools"]
    assert world.safety(back) == (True, "") and world.observe.call_count == 1


def _fit_whole_input(turn, world, monkeypatch):
    from ouroboros import loop
    from ouroboros.loop_model_call import _project_wake_input

    plan = SimpleNamespace(user_content_json=json.dumps(turn.task["text"], ensure_ascii=False))
    request = SimpleNamespace(messages=turn.limit.messages, tools=turn.limit.tools, context_fit_plan=plan,
                              task_id=turn.ctx.task_id, task_type="task", accumulated_usage={},
                              event_queue=None, drive_logs=world.root / "logs", round_idx=1)
    monkeypatch.setattr(loop, "_measure_round_main_fit", lambda *_a, **_kw: None)  # no known limit
    assert _project_wake_input(request)
    assert turn.ctx.messages[1]["content"] == turn.task["text"] != turn.opening["content"]


def test_unsent_nano_wake_without_a_capture_refuses_a_changed_transcript(world):
    world.form = "nano_pointer"

    def changed(turn):
        turn.limit.messages[1:] = [{"role": "user", "content": "Unrelated opening"}]
        turn.limit.round_idx, turn.limit.accumulated_usage = 0, {}

    first = _paused(world, lambda: None, before_save=changed)
    tid = first.ctx.task_id
    row = load_task_result(world.root, tid)
    row["metadata"].pop("wake_observation")
    write_task_result(world.root, tid, row["status"], metadata=row["metadata"])
    assert queue.resume_budget_paused_task(tid)["ok"]
    world.failed_start(world.dispatch(), ValueError, "unsent wake's source could not be verified")
    assert not budget_pause.budget_pause_row(world.root, tid)["grant"].get("consumed_at")


def test_restart_keeps_a_whole_input_the_round_restored_after_a_short_start(world, monkeypatch):
    world.form = "projection_text"
    world.event("A long list of books. " * 250)

    def fits_now(turn):
        del turn.limit.messages[2:]  # before any answer
        _fit_whole_input(turn, world, monkeypatch)
        turn.ctx.messages.insert(1, {"role": "user", "content": "[SYSTEM NOTICE]\nThe route changed."})

    first, back = _restart(world, before_save=fits_now)
    assert back.ctx.messages[2]["content"] == first.task["text"] == back.task["text"]
    assert back.ctx.task_contract["objective"] == first.ctx.task_contract["objective"]
    assert world.safety(back) == (True, "") and world.observe.call_count == 1


@pytest.mark.parametrize("form", ["projection_text", "nano_pointer"])
def test_zero_call_exact_pause_uses_the_saved_opening_and_waits_out_a_busy_read(world, monkeypatch, form):
    from ouroboros import task_results
    from ouroboros.store import StoreBusy

    world.form = form
    world.event("A long list of books. " * 250)

    def pause_before_send(turn):
        del turn.limit.messages[2:]
        turn.limit.round_idx, turn.limit.accumulated_usage = 0, {}
        assert request_owner_pause(turn.ctx.task_id, request_id="pause-at-first-round")["ok"]
        budget_pause.enter_owner_pause(turn.limit)

    first = world.wake(pause_before_send)
    task_id = first.task["id"]
    budget_pause.end_dispatch_fence(task_id)
    [pending] = workers.PENDING
    assert pending["_budget_pause"]["physical_calls"] == 0 and pending["_budget_pause"]["exact_continuation"]
    assert queue.resume_budget_paused_task(task_id)["ok"]
    packet = world.dispatch()
    reads = []

    def contend(root, tid, **kwargs):
        if tid == task_id and kwargs.get("strict"):
            if not kwargs.get("body_only") and not reads:
                reads.append("grant")
                raise OSError("fixture: grant read interrupted")
            if not kwargs.get("body_only"):
                return load_task_result(root, tid, **kwargs)
            reads.append(tid)
            if len(reads) == 2:
                raise StoreBusy("fixture: writing", reason="contention")
            if len(reads) == 3:
                raise (OSError if form == "projection_text" else ValueError)("fixture: transient read error")
        return load_task_result(root, tid, **kwargs)

    world.event(BETWEEN)
    monkeypatch.setattr(task_results, "load_task_result", contend)
    back = world.carry(packet, 0)
    assert reads == ["grant"] + [task_id] * 3
    assert governing_continuation(back.task) == "exact_pause"
    assert back.task["text"] == first.opening["content"] and back.ctx.messages[1] == first.opening
    assert world.safety(back) == (True, "") and world.observe.call_count == 1
    objective = first.ctx.task_contract["objective"]
    assert objective == first.task["text"].strip() != first.task["text"]
    assert len(objective) > len(back.task["text"])
    assert back.ctx.task_contract["objective"] == objective
    # The runtime prefix must still reference the assignment behind the shorter first turn.
    shown = project_main_task_authority(first.task)["task_contract"]["objective"]
    assert shown["representation"] == "assignment" and shown["source"]
    assert project_main_task_authority(back.task)["task_contract"]["objective"] == shown
    changed = {**back.task, "task_contract": {**back.ctx.task_contract, "objective": BETWEEN}}
    assert project_main_task_authority(changed)["task_contract"]["objective"] == BETWEEN


@pytest.mark.parametrize("mask", [True, False])
def test_direct_park_keeps_the_unsent_nano_wake_when_the_first_running_write_fails(world, monkeypatch, mask):
    from ouroboros import owner_wait
    from ouroboros.loop_round_limits import COLD_RETURN_ATTR

    world.form = "nano_pointer"
    world.event("A long list of books. " * 250)

    def failed_start(runner, task):
        # Recreate a pause saved by an older worker that still ran after this failure.
        assert not agent.OuroborosAgent._persist_running_record(runner, task)
        raise runner.Started

    def pause(turn):
        del turn.limit.messages[2:]
        turn.limit.round_idx, turn.limit.accumulated_usage = 0, {}
        # Neither the old tool policy nor any other parked metadata can replace the live one.
        parked = {**turn.task, "metadata": {**turn.ctx.task_metadata, "disabled_tools": ["old-policy"]},
                  "task_contract": {**turn.ctx.task_contract, "disabled_tools": ["old-policy"]}}
        turn.ctx.model_wait_context = SimpleNamespace(task=parked, continuation_state=lambda: {})
        assert request_owner_pause(turn.ctx.task_id, request_id="before-first-send")["ok"]
        budget_pause.enter_owner_pause(turn.limit)

    with monkeypatch.context() as patch:
        if not mask:
            patch.setattr(world.h.module, "configured_secret_values", _no_mask)
        patch.setattr(agent, "write_task_result", Mock(side_effect=OSError("fixture: first write failed")))
        patch.setattr(_Turn, "_persist_running_record", failed_start)
        first = world.wake(pause)
        agent.write_task_result.assert_called_once()
    tid = first.ctx.task_id
    budget_pause.end_dispatch_fence(tid)
    row = load_task_result(world.root, tid, strict=True)
    assert "wake_observation" not in (row.get("metadata") or {})
    assert row["park_task"]["metadata"]["wake_observation"] == first.ctx.task_metadata["wake_observation"]

    def rebind(tools, saved, messages):
        # As in rebind_restored_route, without consulting a model route.
        setattr(tools._ctx, COLD_RETURN_ATTR, not owner_wait._restores_unsent_pause(saved))
        return None, "max"

    monkeypatch.setattr(owner_wait, "rebind_restored_route", rebind)
    back = world.resume(tid)
    assert back.opening == first.opening and back.task["text"] == first.task["text"] != back.opening["content"]
    for key in ("wake_observation", "wake_continuity", "disabled_tools"):
        assert back.ctx.task_metadata[key] == first.ctx.task_metadata[key]
    assert back.ctx.task_contract["disabled_tools"] == first.ctx.task_contract["disabled_tools"]
    _fit_whole_input(back, world, monkeypatch)
    assert back.ctx._owner_directives == first.ctx._owner_directives
    assert world.safety(back) == ((True, "") if mask else (False, "observation_mask_unavailable"))
    assert world.observe.call_count == 1


@pytest.mark.parametrize("opening", ["unanswered", "answered", "now_whole"])
def test_restart_needs_only_a_surviving_unanswered_nano_pointer(world, monkeypatch, opening):
    from ouroboros import artifacts
    from ouroboros.context_input_selection import task_input_source

    world.form = "nano_pointer"

    def save(turn):
        if opening != "answered":
            del turn.limit.messages[2:]
        if opening == "now_whole":
            turn.limit.messages[1] = {"role": "user", "content": turn.task["text"]}

    first, packet = _restart(world, before_save=save, dispatch_only=True)
    source = task_input_source(first.opening["content"])
    assert source and source != first.ctx.task_metadata["wake_observation"]["source"]

    def missing(root, task_id, ref, **kwargs):
        if ref == source:
            raise FileNotFoundError("fixture: missing exact input")
        return read_actor_source_bytes(root, task_id, ref, **kwargs)

    monkeypatch.setattr(artifacts, "read_actor_source_bytes", missing)
    if opening == "unanswered":
        world.failed_start(packet, FileNotFoundError, "missing exact input")
        assert world.turns == [first]
        assert "accepted_boundary" not in load_task_result(world.root, first.ctx.task_id)["metadata"]["wake_observation"]
    else:
        back = world.carry(packet, 0)
        assert back.opening == first.limit.messages[1]
        assert back.ctx._owner_directives == first.ctx._owner_directives
    assert world.observe.call_count == 1


@pytest.mark.parametrize("fault", ["foreign_park", "mixed_legacy_capture", "mixed_legacy_overview"])
def test_a_park_must_belong_to_the_wake_and_cannot_override_a_mismatch(world, monkeypatch, fault):
    if fault == "mixed_legacy_overview":
        world.form = "projection_text"
        monkeypatch.setattr(world.h.module, "configured_secret_values", _no_mask)

    def pause(turn):
        turn.ctx._owner_directives[0].pop("wake_source_sha256")  # older host, before the independent stamp
        turn.ctx.model_wait_context = SimpleNamespace(task=turn.task, continuation_state=lambda: {})
        assert request_owner_pause(turn.ctx.task_id, request_id="fixture-park")["ok"]
        budget_pause.enter_owner_pause(turn.limit)

    first = world.wake(pause)
    tid = first.ctx.task_id
    budget_pause.end_dispatch_fence(tid)
    row = load_task_result(world.root, tid, strict=True)
    metadata, parked = row["metadata"], row["park_task"]
    if fault == "foreign_park":
        metadata.pop("wake_observation")
        parked["id"] = "another-task"
    else:
        later = world.second_capture(tid)
        metadata["wake_observation"].update({k: later[k] for k in ("source", "accepted_boundary", "window", "captured_at")})
        assert parked["metadata"]["wake_observation"] == first.ctx.task_metadata["wake_observation"]
    write_task_result(world.root, tid, row["status"], metadata=metadata, park_task=parked)
    back = world.resume(tid)
    cause = "observation_mask_unavailable" if fault == "mixed_legacy_overview" else "missing_wake_binding"
    assert back.opening == first.opening and world.safety(back) == (False, cause)
    assert "wake_continuity" not in back.ctx.task_metadata
    world.finish(back)
    assert not state.load_state().get(clock_module.OBSERVATION_STATE_KEY)
