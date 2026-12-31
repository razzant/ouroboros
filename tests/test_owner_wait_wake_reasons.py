"""TZ-2 B2 — a wake is not an answer.

The typed ``resume_reason`` vocabulary, the F10 race guard (a card answered a
second before the wake is never rolled back), the host notice that explains a
non-answer wake (a hurry named as what it is), and the bound facts: the task's
own deadline is hard, an unbounded wait has no general limit.
"""

import datetime
import queue
import threading
import time
from types import SimpleNamespace

import pytest

from ouroboros.owner_mailbox import (
    KIND_HURRY, KIND_QUIZ_ANSWER, drain_owner_entries, write_owner_message, write_task_message,
)
from ouroboros.owner_quiz import mark_wait_ended, quiz_states, record_answered, record_asked
from ouroboros.owner_wait import (
    _fresh_wake, append_wake_notice, classify_wake, owner_wait_ended_notice,
    wait_after_tools, worker_owner_wait,
)
from ouroboros.owner_wait_store import announce_wait_ended
from ouroboros.task_results import load_task_result
from tests._owner_wait_helpers import context, native_context, take_grant


def _bridge(monkeypatch):
    import supervisor.message_bus as mb

    frames: list = []
    bridge = mb.LocalChatBridge()
    bridge._broadcast_fn = frames.append
    monkeypatch.setattr(mb, "get_bridge", lambda: bridge)
    return frames


def _quiz_frames(frames):
    return [frame for frame in frames if frame.get("type") == "quiz_state"]


def _hurry(root, task_id):
    assert write_owner_message(root, "owner_hurry", task_id, msg_id="hurry:r1", kind=KIND_HURRY)


def _answer(root, task_id, quiz_id="q1"):
    assert write_owner_message(root, "Owner chose a", task_id,
                               msg_id=f"quiz_answer:{quiz_id}", kind=KIND_QUIZ_ANSWER)


def test_classify_wake_speaks_the_closed_vocabulary():
    answer = {"kind": KIND_QUIZ_ANSWER, "msg_id": "quiz_answer:q1"}
    other = {"kind": KIND_QUIZ_ANSWER, "msg_id": "quiz_answer:q0"}
    text = {"kind": "owner_text", "msg_id": "t"}
    hurry = {"kind": KIND_HURRY, "msg_id": "hurry:r1"}
    mail = {"kind": "task_message", "provenance": "independent_task", "source_task_id": "peer-1"}
    assert classify_wake([], "q1") == "unknown"
    assert classify_wake([answer], "q1") == "answer"
    assert classify_wake([other], "q1") == "owner_text"  # the owner spoke, but not to this card
    assert classify_wake([text], "q1") == "owner_text"
    assert classify_wake([hurry], "q1") == "hurry"
    assert classify_wake([mail], "q1") == "mail:peer-1"
    assert classify_wake([{"kind": "task_message", "provenance": "ancestor_task"}], "q1") == "mail:unknown"
    assert classify_wake([{"kind": "unlabelled"}], "q1") == "mail:unknown"  # closed vocabulary: never bare `mail`
    # Precedence: a control, this card's answer, owner words, hurry, then the mail that woke first.
    assert classify_wake([mail, hurry, text, answer, {"kind": "finalize_now"}], "q1") == "control:finalize_now"
    assert classify_wake([mail, hurry, text, answer], "q1") == "answer"
    assert classify_wake([mail, hurry, text], "q1") == "owner_text"
    assert classify_wake([mail, hurry], "q1") == "hurry"
    assert classify_wake([{**mail, "source_task_id": "peer-2"}, mail], "q1") == "mail:peer-2"


def test_a_wait_knows_its_answer_under_the_asker_scoped_identity(tmp_path):
    """Answers now arrive as ``quiz_answer:{asker}:{quiz}``; saved mail may keep ``quiz_answer:{quiz}``."""
    for msg_id in ("quiz_answer:q1", "quiz_answer:task-1:q1"):
        assert classify_wake([{"kind": KIND_QUIZ_ANSWER, "msg_id": msg_id}], "q1") == "answer"
    for msg_id in ("quiz_answer:q0", "quiz_answer:task-1:q0", "quiz_answer:q1:q0"):
        assert classify_wake([{"kind": KIND_QUIZ_ANSWER, "msg_id": msg_id}], "q1") == "owner_text"
    ctx = native_context(tmp_path)
    assert write_owner_message(tmp_path, "Owner chose a", ctx.task_id,
                               msg_id=f"quiz_answer:{ctx.task_id}:q1", kind=KIND_QUIZ_ANSWER)
    assert _fresh_wake(ctx, "q1", "timeout") == "answer"


def test_fresh_wake_upgrades_only_on_owner_authority(tmp_path):
    ctx = native_context(tmp_path)
    assert _fresh_wake(ctx, "q1", "timeout") == "timeout"
    _hurry(tmp_path, ctx.task_id)
    assert _fresh_wake(ctx, "q1", "unknown") == "hurry"
    assert _fresh_wake(ctx, "q1", "timeout") == "timeout"  # a hurry does not rewrite why the wait ended
    _answer(tmp_path, ctx.task_id)
    assert _fresh_wake(ctx, "q1", "timeout") == "answer"
    assert _fresh_wake(ctx, "q1", "hurry") == "answer"


def test_a_hurry_wakes_the_direct_wait_but_never_reads_as_an_answer(tmp_path, monkeypatch):
    ctx = native_context(tmp_path)
    ctx.current_chat_id = 1
    record_asked(tmp_path, ctx.task_id, quiz_id="q1", question="Which path?", options=["a", "b"],
                 wait_for_answer=True, chat_id=1, assumption="a meanwhile")
    frames = _bridge(monkeypatch)
    monkeypatch.setattr("ouroboros.owner_wait.time.sleep", lambda _seconds: _hurry(tmp_path, ctx.task_id))
    messages = []
    wait_after_tools(ctx, messages, {}, {}, 1, [], set())
    row = load_task_result(tmp_path, ctx.task_id)["owner_wait"]
    assert row["state"] == "resumed" and row["resume_reason"] == "hurry"
    block = quiz_states(tmp_path, ctx.task_id)["q1"]
    assert block["state"] == "open" and "wait_for_answer" not in block and block["wait_ended_at"]
    [frame] = _quiz_frames(frames)
    assert frame["state"] == "open" and frame["wait_for_answer"] is False and frame["chat_id"] == 1
    [notice] = messages
    assert notice["role"] == "user" and notice["content"].startswith("[SYSTEM NOTICE]")
    assert "owner hurry request" in notice["content"] and "not an answer" in notice["content"]
    assert "not a confirmed owner answer" in notice["content"] and "The question stays open" in notice["content"]
    # The hurry control stays the loop's to apply; nothing here forged an answer.
    assert [entry["kind"] for entry in drain_owner_entries(tmp_path, ctx.task_id, set())] == [KIND_HURRY]


@pytest.mark.parametrize("order", ["answer_before_parked", "answer_after_parked",
                                   "answer_before_parked_with_spent_bound"])
def test_an_answer_racing_the_park_is_reported_as_the_answer(tmp_path, order):
    """Both orders end the pooled wait with ``answer`` — never a bound expiry, never mail."""
    from ouroboros.deadline_utils import utc_now

    ctx = context(tmp_path)
    commands, events, ended = queue.Queue(), queue.Queue(), threading.Event()
    outcome = []
    checkpoint = {"wait_id": "w1", "quiz_id": "q1"}
    if order.endswith("spent_bound"):
        checkpoint.update({"wait_max_minutes": 5,
                           "wait_deadline_at": (utc_now() - datetime.timedelta(seconds=1)).isoformat()})
    thread = threading.Thread(target=lambda: (
        outcome.append(worker_owner_wait(2, commands, events, ctx, checkpoint)), ended.set()))
    thread.start()
    try:
        park = events.get(timeout=2)
        assert park["phase"] == "park"
        identity = {key: park[key] for key in ("type", "task_id", "task_attempt", "wait_id")}
        if order != "answer_after_parked":
            _answer(tmp_path, "root-1")
        commands.put({**identity, "phase": "parked"})
        if order == "answer_after_parked":
            _answer(tmp_path, "root-1")
        resume = events.get(timeout=3)
        assert resume["phase"] == "resume" and resume["resume_reason"] == "answer"
        assert not ended.is_set()  # a request, never a self-granted resume
        commands.put({**identity, "phase": "resume_granted"})
        thread.join(timeout=2)
        assert ended.is_set() and outcome == ["answer"]
    finally:
        commands.put({"type": "owner_wait", "phase": "resume_granted", "task_id": "root-1",
                      "task_attempt": 1, "wait_id": "w1"})
        thread.join(timeout=2)


def test_an_answer_a_second_before_the_wake_is_not_rolled_back(tmp_path, monkeypatch):
    from ouroboros.gateway.task_decision import _quiz_answer_frame

    record_asked(tmp_path, "root-1", quiz_id="q1", question="Which?", options=["a", "b"],
                 wait_for_answer=True, chat_id=1, assumption="a meanwhile")
    assert record_answered(tmp_path, "root-1", quiz_id="q1", option_index=1, request_id="r1")["ok"]
    frames = _bridge(monkeypatch)
    assert mark_wait_ended(tmp_path, "root-1", "q1") is False
    announce_wait_ended(tmp_path, "root-1", "q1", 1)
    block = quiz_states(tmp_path, "root-1")["q1"]
    assert block["state"] == "answered" and block["wait_for_answer"] is True
    assert "wait_ended_at" not in block and not _quiz_frames(frames)
    # The task was waiting when the owner answered: the frame must not claim it moved on.
    assert "You continued under the assumption" not in _quiz_answer_frame(block, 1, "")


def test_a_wait_end_before_the_answer_keeps_the_answer_and_its_audit_stamp(tmp_path, monkeypatch):
    from ouroboros.gateway.task_decision import _quiz_answer_frame

    record_asked(tmp_path, "root-1", quiz_id="q1", question="Which?", options=["a", "b"],
                 wait_for_answer=True, chat_id=1, assumption="a meanwhile")
    frames = _bridge(monkeypatch)
    announce_wait_ended(tmp_path, "root-1", "q1", 1)
    ended = quiz_states(tmp_path, "root-1")["q1"]
    assert "wait_for_answer" not in ended and ended["wait_ended_at"] and len(_quiz_frames(frames)) == 1
    answered = record_answered(tmp_path, "root-1", quiz_id="q1", option_index=0, request_id="r1")
    assert answered["ok"] and answered["block"]["state"] == "answered"
    block = quiz_states(tmp_path, "root-1")["q1"]
    assert block["state"] == "answered" and block["wait_ended_at"] == ended["wait_ended_at"]
    # The task really did continue under its assumption before this answer: the frame says so.
    assert "You continued under the assumption: a meanwhile" in _quiz_answer_frame(block, 0, "")
    # A later wake announces nothing: the answered card is never rolled back to open.
    assert mark_wait_ended(tmp_path, "root-1", "q1") is False
    announce_wait_ended(tmp_path, "root-1", "q1", 1)
    assert quiz_states(tmp_path, "root-1")["q1"]["state"] == "answered"
    assert len(_quiz_frames(frames)) == 1


def test_a_peer_wake_leaves_the_question_open_and_a_new_wait_ends_on_the_answer(tmp_path, monkeypatch):
    ctx = native_context(tmp_path)
    ctx.current_chat_id = 1
    record_asked(tmp_path, ctx.task_id, quiz_id="q1", question="Which path?", options=[],
                 wait_for_answer=True, chat_id=1)
    frames = _bridge(monkeypatch)
    monkeypatch.setattr("ouroboros.owner_wait.time.sleep", lambda _seconds: write_task_message(
        tmp_path, "Here is context", task_id=ctx.task_id, source_task_id="peer-1",
        provenance="independent_task"))
    messages = []
    wait_after_tools(ctx, messages, {}, {}, 1, [], set())
    first = load_task_result(tmp_path, ctx.task_id)["owner_wait"]
    assert first["resume_reason"] == "mail:peer-1" and ctx._owner_wait_requested == ""
    assert quiz_states(tmp_path, ctx.task_id)["q1"]["state"] == "open"
    [notice] = messages
    assert "task mail from peer-1" in notice["content"] and "The question stays open" in notice["content"]
    assert len(_quiz_frames(frames)) == 1
    # The loop drains and ACKs the peer mail; the model asks again: a NEW card, a NEW wait.
    ctx._loop_mailbox_seen_ids = {entry["msg_id"] for entry in drain_owner_entries(tmp_path, ctx.task_id, set())}
    record_asked(tmp_path, ctx.task_id, quiz_id="q2", question="Still: which path?", options=[],
                 wait_for_answer=True, chat_id=1)
    ctx._owner_wait_requested = "q2"

    def answer(_seconds):
        assert record_answered(tmp_path, ctx.task_id, quiz_id="q2", option_index=None,
                               request_id="r1", comment="Left")["ok"]
        _answer(tmp_path, ctx.task_id, "q2")

    monkeypatch.setattr("ouroboros.owner_wait.time.sleep", answer)
    wait_after_tools(ctx, messages, {}, {}, 2, [], set())
    second = load_task_result(tmp_path, ctx.task_id)["owner_wait"]
    assert second["wait_id"] != first["wait_id"] and second["state"] == "resumed"
    assert second["resume_reason"] == "answer" and len(messages) == 1  # no second notice
    assert quiz_states(tmp_path, ctx.task_id)["q2"]["state"] == "answered"
    assert len(_quiz_frames(frames)) == 1  # the answered card was not re-announced as open


def test_owner_wait_ended_notice_keeps_timeout_as_its_default(tmp_path, monkeypatch):
    ctx = native_context(tmp_path)
    record_asked(tmp_path, ctx.task_id, quiz_id="q1", question="?", options=[],
                 wait_for_answer=True, assumption="keep going")
    checkpoint, record = {"quiz_id": "q1", "wait_max_minutes": 5}, quiz_states(tmp_path, ctx.task_id)["q1"]
    timeout = owner_wait_ended_notice(checkpoint, record, "timeout")
    assert timeout == owner_wait_ended_notice(checkpoint, record)
    assert "No owner answer arrived within 5 minutes" in timeout["content"]
    assert timeout["content"].endswith("The assumption you stated with it: «keep going».")
    assert "No assumption was recorded; no answer is not consent." in owner_wait_ended_notice(checkpoint, {})["content"]
    ended = owner_wait_ended_notice(checkpoint, record, "not_answered", woke_by="task mail from peer-1")
    assert ended["role"] == "user" and ended["content"].startswith("[SYSTEM NOTICE]")
    assert "question q1 ended after task mail from peer-1, not a confirmed owner answer" in ended["content"]
    with pytest.raises(ValueError, match="unknown owner wait end reason"):
        owner_wait_ended_notice(checkpoint, record, "answer")
    # A record that cannot be read at the wait's end: the question is called neither open nor without an assumption.
    monkeypatch.setattr("ouroboros.task_store.read_document", lambda *_a, **_k: (_ for _ in ()).throw(OSError("store busy")))
    for outcome, said in (("timeout", "No owner answer arrived within 5 minutes."), ("mail:peer-1", "not a confirmed owner answer.")):
        told: list = []
        append_wake_notice(ctx, checkpoint, outcome, told)
        [notice] = [row["content"] for row in told]
        assert said in notice and "could not be read" in notice and "no answer is not consent" in notice, notice
        assert "stays open" not in notice and "No assumption was recorded" not in notice, notice


def test_the_notice_yields_to_rendered_owner_authority_and_to_a_landed_answer(tmp_path):
    ctx = native_context(tmp_path)
    record_asked(tmp_path, ctx.task_id, quiz_id="q1", question="?", options=[], wait_for_answer=True)
    checkpoint = {"quiz_id": "q1"}
    messages = []
    append_wake_notice(ctx, checkpoint, "model", messages)  # another model is no answer, and nothing else would say so
    assert "ended after a decision about this work's model, not a confirmed owner answer" in messages.pop()["content"]
    assert write_task_message(tmp_path, "edited", ctx.task_id, source_task_id="quiet-place", provenance="place_event",
                              place_arrival={"wake": False}, msg_id="quiet")
    write_task_message(tmp_path, "peer context", task_id=ctx.task_id, source_task_id="peer-1",
                       provenance="independent_task")
    append_wake_notice(ctx, checkpoint, "mail:peer-1", messages)
    assert len(messages) == 1 and "peer-1" in messages[0]["content"]
    assert "quiet-place" not in messages[0]["content"]
    assert write_owner_message(tmp_path, "Owner words", ctx.task_id, msg_id="t1")
    append_wake_notice(ctx, checkpoint, "mail:peer-1", messages)
    assert len(messages) == 1  # the owner's own words explain the wake; no host frame beside them
    append_wake_notice(ctx, {**checkpoint, "review_binding": "acceptance"}, "timeout", messages)
    assert len(messages) == 1  # the acceptance park is not an owner question
    append_wake_notice(ctx, checkpoint, None, messages)
    append_wake_notice(ctx, checkpoint, "control:deadline", messages)
    assert len(messages) == 1
    assert record_answered(tmp_path, ctx.task_id, quiz_id="q1", option_index=None,
                           request_id="r", comment="a")["ok"]
    for outcome in ("timeout", "model"):
        append_wake_notice(ctx, checkpoint, outcome, messages)
    assert len(messages) == 1  # an answer landed before this round: never claim silence


def test_an_unbounded_wait_has_no_general_limit_and_the_task_deadline_is_hard(tmp_path, monkeypatch):
    from ouroboros.model_wait import TaskModelWait
    from ouroboros.owner_wait import _wait_bound_fields, checkpoint_owner_wait

    ctx = native_context(tmp_path)
    assert _wait_bound_fields(ctx) == {}
    assert "wait_deadline_at" not in checkpoint_owner_wait(ctx, [], {}, {}, 1, [], set())
    polls = []

    def poll(_seconds):
        polls.append(1)
        if len(polls) == 25:
            assert write_owner_message(tmp_path, "Take the left path", ctx.task_id, msg_id="t1")

    monkeypatch.setattr("ouroboros.owner_wait.time.sleep", poll)
    messages = []
    wait_after_tools(ctx, messages, {}, {}, 1, [], set())
    row = load_task_result(tmp_path, ctx.task_id)["owner_wait"]
    assert len(polls) == 25 and row["resume_reason"] == "owner_text" and messages == []
    assert "wait_deadline_at" not in row and "wait_max_minutes" not in row

    # The task's own deadline is a hard axis, consulted before any mailbox fact.
    past = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=1)).isoformat()
    ctx._owner_wait_requested = "q1"
    ctx.model_wait_context = TaskModelWait(
        task={"id": ctx.task_id, "deadline_at": past}, drive_root=tmp_path,
        event_queue=ctx.event_queue, worker_slot_held=False)
    ctx.model_wait_context.tool_context = ctx
    monkeypatch.setattr("ouroboros.owner_wait.time.sleep",
                        lambda _seconds: pytest.fail("a passed deadline must not wait"))
    wait_after_tools(ctx, messages, {}, {}, 2, [], set())
    assert load_task_result(tmp_path, ctx.task_id)["owner_wait"]["resume_reason"] == "control:deadline"
    assert messages == []


def test_a_cold_handoff_is_refused_once_the_task_deadline_passed(tmp_path):
    from ouroboros.deadline_utils import utc_now
    from ouroboros.owner_wait import checkpoint_owner_wait, restore_owner_wait_allowed, set_owner_wait
    from ouroboros import delegate_restart_records

    ctx = context(tmp_path)
    block = checkpoint_owner_wait(ctx, [], {}, {}, 1, [], set())
    set_owner_wait(tmp_path, "root-1", {**block, "state": "waiting"})
    delegate_restart_records.write(tmp_path, {
        "transaction_id": "tx", "status": "normal_exit_acknowledged", "task_ids": ["root-1"]})
    handoff = {**block, "restart_transaction_id": "tx"}
    future = (utc_now() + datetime.timedelta(hours=1)).isoformat()
    past = (utc_now() - datetime.timedelta(seconds=1)).isoformat()
    assert restore_owner_wait_allowed(tmp_path, {"id": "root-1", "_owner_wait_resume": handoff, "deadline_at": future})
    assert not restore_owner_wait_allowed(tmp_path, {"id": "root-1", "_owner_wait_resume": handoff, "deadline_at": past})


@pytest.mark.parametrize("reason,announced", [
    ("hurry", True), ("mail:peer-1", True), ("owner_text", True), ("control:cancelled", False),
    ("control:finalize_now", False),
])
def test_the_pool_grant_announces_every_non_control_wake(tmp_path, monkeypatch, reason, announced):
    from ouroboros.owner_wait import set_owner_wait
    from ouroboros.task_results import write_task_result
    from supervisor import worker_owner_wait as supervisor_wait

    wait = {"wait_id": "w1", "task_attempt": 1, "quiz_id": "q1", "source_ref": "ref"}
    # The wait projection lives on the running task's lifecycle row, never on a bare one.
    with pytest.raises(ValueError, match="lifecycle owner"):
        set_owner_wait(tmp_path, "root-1", {**wait, "state": "waiting"})
    write_task_result(tmp_path, "root-1", "running", root_task_id="root-1", chat_id=1)
    record_asked(tmp_path, "root-1", quiz_id="q1", question="?", options=["a", "b"],
                 chat_id=1, wait_for_answer=True)
    frames = _bridge(monkeypatch)
    set_owner_wait(tmp_path, "root-1", {**wait, "state": "waiting"})
    worker = SimpleNamespace(wid=0, in_q=queue.Queue(), busy_task_id="root-1",
                             proc=SimpleNamespace(pid=7), reaping=False, active_capacity=False)
    meta = {"worker_id": 0, "attempt": 1, "owner_wait": {**wait, "state": "waiting"},
            "task": {"id": "root-1", "chat_id": 1}, "started_at": time.time()}
    pool = SimpleNamespace(RUNNING={"root-1": meta}, WORKERS={0: worker}, DRIVE_ROOT=tmp_path,
                           time=SimpleNamespace(time=time.time))
    supervisor_wait.handle_owner_wait(
        {"type": "owner_wait", "task_id": "root-1", "worker_id": 0, "pid": 7,
         "task_attempt": 1, "wait_id": "w1", "phase": "resume", "resume_reason": reason},
        pool,
    )
    monkeypatch.setattr(supervisor_wait, "_pool", lambda: pool, raising=False)
    monkeypatch.setattr(supervisor_wait, "_resume_memory_allowed", lambda *_: True)
    monkeypatch.setattr(supervisor_wait, "_resume_authority_allowed", lambda *_: True)
    monkeypatch.setattr("supervisor.queue.persist_queue_snapshot", lambda **_kw: True)
    assert supervisor_wait._grant_resume("root-1", meta, worker) is True
    row = load_task_result(tmp_path, "root-1")["owner_wait"]
    assert row["state"] == "resumed" and row["resume_reason"] == reason
    assert quiz_states(tmp_path, "root-1")["q1"]["wait_for_answer"] and not _quiz_frames(frames)
    assert ("resume_grant_id" in take_grant(pool, worker)) is announced
    block = quiz_states(tmp_path, "root-1")["q1"]
    assert block["state"] == "open"
    assert ("wait_for_answer" not in block) is announced and bool(_quiz_frames(frames)) is announced


@pytest.mark.parametrize("outcome,expects", [
    ("hurry", "owner hurry request"), ("mail:peer-1", "task mail from peer-1"),
    ("timeout", "No owner answer arrived within 5 minutes"), ("answer", None), ("control:deadline", None),
])
def test_a_cold_continuation_explains_a_non_answer_wake_like_warm(tmp_path, monkeypatch, outcome, expects):
    from ouroboros import loop
    from ouroboros.owner_wait import checkpoint_owner_wait, load_owner_wait, resume_native_loop, set_owner_wait
    from ouroboros.task_pacing import CostCeiling
    from ouroboros.task_results import write_task_result
    from ouroboros.tool_policy import format_capability_omissions, initial_tool_schemas, routine_capability_omissions
    from ouroboros.tools.registry import ToolRegistry

    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    ctx = registry._ctx
    ctx.task_id, ctx.task_attempt = "cold", 1
    ctx.active_model, ctx.active_effort = "m", "high"
    ctx.active_use_local, ctx.active_context_mode = False, "max"
    ctx._owner_wait_requested = "q1"
    ctx._owner_wait_max_minutes, ctx._owner_wait_deadline_at = 5, "2020-01-01T00:00:00+00:00"
    ctx._cost_ceiling = CostCeiling(state="disabled")
    ctx.context_fit_plan = None
    write_task_result(tmp_path, "cold", "running")
    record_asked(tmp_path, "cold", quiz_id="q1", question="?", options=["a", "b"],
                 wait_for_answer=True, assumption="a meanwhile")
    # Keep the catalog unchanged so these assertions isolate the wake notice.
    wait = checkpoint_owner_wait(ctx, [{"role": "user", "content": "go"}], {}, {}, 1,
                                 initial_tool_schemas(registry, context_mode="max"), set())
    set_owner_wait(tmp_path, "cold", {**wait, "state": "waiting"})
    ctx.owner_wait_resume = {**wait, "restart_transaction_id": "confirmed"}
    if outcome == "mail:peer-1":
        write_task_message(tmp_path, "context", task_id="cold", source_task_id="peer-1",
                           provenance="independent_task")
    elif outcome == "hurry":
        _hurry(tmp_path, "cold")
    ctx.owner_wait_callback = lambda *_: outcome
    saved = load_owner_wait(ctx)
    monkeypatch.setattr(loop, "_rebind_context_fit_plan", lambda *a, **k: (None, "max"))
    messages = []
    resume_native_loop(registry, saved, messages, {}, {}, set())
    routine = routine_capability_omissions(registry.capability_omissions())
    if routine:
        notes = format_capability_omissions(routine)
        assert messages.pop(1) == {"role": "user", "content": "[SYSTEM NOTICE]\n" + "\n".join(notes)}
    assert messages[0]["content"] == "go"
    assert "continued from its saved owner wait" in messages[1]["content"]
    if expects is None:
        assert len(messages) == 2
    else:
        assert len(messages) == 3 and expects in messages[2]["content"]
        assert messages[2]["content"].startswith("[SYSTEM NOTICE]")


@pytest.mark.parametrize("wake", ["hurry", "answer"])
def test_after_an_owner_wait_the_first_round_carries_the_hurry_words_only_for_a_hurry(tmp_path, monkeypatch, wake):
    """STEP4 4.5, at the owner-question wait: the Hurry that woke the wait reaches the next round's messages as one
    typed row of the owner's act (``HURRY_WORDS``), never as an answer; an answer wake carries no such row."""
    import ouroboros.loop as loop
    from ouroboros import owner_hurry as oh
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, OWNER_WORDS_KIND

    ctx = native_context(tmp_path)
    ctx.current_chat_id = 1
    record_asked(tmp_path, ctx.task_id, quiz_id="q1", question="Which path?", options=["a", "b"],
                 wait_for_answer=True, chat_id=1, assumption="a meanwhile")
    _bridge(monkeypatch)
    wake_with = _hurry if wake == "hurry" else _answer
    monkeypatch.setattr("ouroboros.owner_wait.time.sleep", lambda _seconds: wake_with(tmp_path, ctx.task_id))
    messages = []
    wait_after_tools(ctx, messages, {}, {}, 1, [], set())
    loop._drain_incoming_messages(messages, queue.Queue(), tmp_path, ctx.task_id,
                                  SimpleNamespace(put_nowait=lambda _event: None), set(), owner_ctx=ctx)
    rows = [message for message in messages if message.get("content") == oh.HURRY_WORDS]
    if wake == "hurry":
        assert len(rows) == 1 and rows[0][HOST_CONTEXT_KIND_KEY] == OWNER_WORDS_KIND
    else:
        assert rows == [] and not oh.latched(ctx)


def test_peer_question_wait_distinguishes_peer_answer_from_other_wakes_and_keeps_handoff(tmp_path, monkeypatch):
    from ouroboros.owner_wait import prepare_owner_wait_handoffs, set_owner_wait
    from ouroboros.peer_letters import answer, ask, letter_task_id
    from supervisor.restart_retention import _recovery_source, working_saved
    from tests._peer_letters_shared import published

    task_id = letter_task_id("place-1", "letter-1")
    ctx = native_context(tmp_path)
    ctx.task_id = task_id
    ctx.task_metadata = {"peer_letter": {"place_id": "place-1", "letter_id": "letter-1", "sender_label": "Velm"},
                         "delegation_role": "root"}
    from ouroboros.task_results import write_task_result

    write_task_result(tmp_path, task_id, "running", root_task_id=task_id, metadata=ctx.task_metadata)
    asked = ask(tmp_path, task_id, "Which folder?", published=published("place-1", "Which folder?"))
    qid = asked["question_id"]
    frames = _bridge(monkeypatch)

    ctx._peer_question_wait = {"question_id": qid, "sender": "Velm"}
    ctx._owner_wait_requested = f"peer-question:{qid}"
    monkeypatch.setattr("ouroboros.owner_wait.time.sleep", lambda _s: write_owner_message(
        tmp_path, "Check logs too", task_id, msg_id="owner:note"))
    messages: list = []
    wait_after_tools(ctx, messages, {}, {}, 1, [], set())
    first = load_task_result(tmp_path, task_id)["owner_wait"]
    assert (first["reason"], first["quiz_id"], first["resume_reason"]) == ("owner", "", "owner_text")
    assert first["peer_question"] == {"question_id": qid, "sender": "Velm"}
    assert len(messages) == 1 and "message from my human" in messages[0]["content"]
    assert "Velm has not answered: question" in messages[0]["content"] and _quiz_frames(frames) == []

    ctx._loop_mailbox_seen_ids = {entry["msg_id"] for entry in drain_owner_entries(tmp_path, task_id, set())}
    ctx._peer_question_wait = {"question_id": qid, "sender": "Velm"}
    ctx._owner_wait_requested = f"peer-question:{qid}"

    def deliver_peer_answer(_s):
        assert answer(tmp_path, task_id, qid, reply_letter_id="reply-1", reply_sha256="sha") == "answered"
        write_task_message(tmp_path, "> /var/log", task_id=task_id, source_task_id="", provenance="place_event",
                           place_arrival={"wake": True, "author": {"kind": "agent", "label": "Velm"},
                                          "peer_reply": {"letter_id": "reply-1", "question_id": qid}})

    monkeypatch.setattr("ouroboros.owner_wait.time.sleep", deliver_peer_answer)
    wait_after_tools(ctx, messages, {}, {}, 2, [], set())
    second = load_task_result(tmp_path, task_id)["owner_wait"]
    assert (second["reason"], second["resume_reason"]) == ("owner", "answer")
    assert len(messages) == 1, "the peer's answer adds no non-answer system notice"

    set_owner_wait(tmp_path, task_id, {**second, "state": "waiting"})
    assert working_saved(tmp_path, task_id, 1) is True
    recovered_task = {"id": task_id}
    assert _recovery_source(tmp_path, recovered_task, 1, "restart") is True
    assert recovered_task["_working_recovery"]["wait_id"] == second["wait_id"]
    task_row = {"id": task_id}
    selected = prepare_owner_wait_handoffs(tmp_path, {task_id: {"task": task_row}}, "tx-peer",
                                           include_sleep=False, direct=())
    assert selected == {task_id}
    assert task_row["_owner_wait_resume"]["peer_question"] == {"question_id": qid, "sender": "Velm"}


def test_accepted_reply_without_mailbox_entry_never_fakes_answer_and_discloses_incomplete_delivery(
        tmp_path, monkeypatch):
    from ouroboros.owner_mailbox import KIND_HURRY
    from ouroboros.owner_wait import _fresh_wake
    from ouroboros.peer_letters import answer, ask, letter_task_id
    from ouroboros.task_results import write_task_result
    from tests._peer_letters_shared import published

    task_id = letter_task_id("place-1", "letter-2")
    ctx = native_context(tmp_path)
    ctx.task_id = task_id
    ctx.task_metadata = {"peer_letter": {"place_id": "place-1", "letter_id": "letter-2", "sender_label": "Velm"},
                         "delegation_role": "root"}
    write_task_result(tmp_path, task_id, "running", root_task_id=task_id, metadata=ctx.task_metadata)
    qid = ask(tmp_path, task_id, "Which branch?", published=published("place-1", "Which branch?"))["question_id"]
    # Simulate _accept_reply having marked QUESTION_ANSWERED before write_task_message landed in the mailbox.
    assert answer(tmp_path, task_id, qid, reply_letter_id="reply-gap", reply_sha256="sha-gap") == "answered"

    ctx._peer_question_wait = {"question_id": qid, "sender": "Velm"}
    ctx._owner_wait_requested = f"peer-question:{qid}"
    monkeypatch.setattr("ouroboros.owner_wait.time.sleep", lambda _s: write_owner_message(
        tmp_path, "hurry", task_id, msg_id="hurry:gap", kind=KIND_HURRY))
    messages: list = []
    wait_after_tools(ctx, messages, {}, {}, 1, [], set())

    wait = load_task_result(tmp_path, task_id)["owner_wait"]
    assert wait["resume_reason"] == "hurry", "QUESTION_ANSWERED without mailbox entry must not become 'answer'"
    assert _fresh_wake(ctx, "", "hurry", peer_question_id=qid) == "hurry"
    assert len(messages) == 1
    notice = messages[0]["content"]
    assert "its delivery is unconfirmed" in notice and "no receipt of it in this task's mailbox is recorded" in notice
    assert "remains open" not in notice and "has not answered" not in notice and "not on an answer to it" in notice


def test_a_wait_notice_names_a_recorded_mailbox_receipt_apart_from_its_wake(tmp_path):
    """A wait on a peer question that ended on something else says only what is recorded: an answer whose mailbox
    receipt is recorded (``confirm_answer``'s ``reply_msg_id``) is in this task's mailbox, apart from the wake that
    ended the wait; one accepted without a receipt is unconfirmed; the answer's own wake needs no notice."""
    from ouroboros.peer_letters import answer, ask, confirm_answer, letter_task_id, peer_wait_notice
    from ouroboros.task_results import write_task_result
    from tests._peer_letters_shared import published

    task_id = letter_task_id("place-1", "letter-3")
    metadata = {"peer_letter": {"place_id": "place-1", "letter_id": "letter-3", "sender_label": "Velm"},
                "delegation_role": "root"}
    write_task_result(tmp_path, task_id, "running", root_task_id=task_id, metadata=metadata)
    qid = ask(tmp_path, task_id, "Which branch?", published=published("place-1", "Which branch?"))["question_id"]
    checkpoint = {"peer_question": {"question_id": qid, "sender": "Velm"}}
    reserved_now = answer(tmp_path, task_id, qid, reply_letter_id="reply-3", reply_sha256="sha-3", confirmed=False)
    assert reserved_now == "reserved"
    reserved = peer_wait_notice(tmp_path, task_id, checkpoint, "owner_text", "")["content"]
    assert "its delivery is unconfirmed" in reserved and "recorded in this task's mailbox as" not in reserved
    assert "can still complete it" in reserved and "completes it" not in reserved, "no promise of a repeat"
    unknown = peer_wait_notice(tmp_path, task_id, {"peer_question": {"question_id": "q-unknown", "sender": "Velm"}},
                               "owner_text", "")["content"]
    assert "is unknown" in unknown and "remains open" not in unknown and "not on an answer to it" in unknown
    assert confirm_answer(tmp_path, task_id, qid, reply_letter_id="reply-3", reply_sha256="sha-3",
                          msg_id="peer-reply-3") == "answered"
    confirmed = peer_wait_notice(tmp_path, task_id, checkpoint, "owner_text", "")["content"]
    assert "recorded in this task's mailbox as peer-reply-3" in confirmed and "unconfirmed" not in confirmed
    assert "ended after a message from my human, not on an answer to it" in confirmed
    assert peer_wait_notice(tmp_path, task_id, checkpoint, "answer", "") is None


def test_passive_place_mail_and_failed_polls_do_not_wake_a_worker(tmp_path, monkeypatch):
    from ouroboros import owner_wait, store

    ctx, events = context(tmp_path), []
    assert write_task_message(tmp_path, "edited", ctx.task_id, source_task_id="place", provenance="place_event",
                              place_arrival={"wake": False}, msg_id="quiet")
    assert classify_wake(owner_wait._wait_entries(ctx), "q1") == "unknown"
    peek, polls = owner_wait.OwnerMailboxPeek.pending, []

    def pending(self, *args):
        if len(polls) == 1:
            raise store.StoreBusy("busy", reason="contention")
        return peek(self, *args)

    def receive(**_kwargs):
        polls.append(len(events))
        assert len(polls) <= 4
        if len(polls) == 1:
            return {**events[0], "phase": "parked"}
        if len(polls) == 3:
            _answer(tmp_path, ctx.task_id)
        if len(polls) == 4:
            return {**events[-1], "phase": "resume_granted"}
        raise queue.Empty

    monkeypatch.setattr(owner_wait.OwnerMailboxPeek, "pending", pending)
    assert worker_owner_wait(0, SimpleNamespace(get=receive), SimpleNamespace(put=events.append),
                             ctx, {"wait_id": "one", "quiz_id": "q1"}) == "answer"
    assert polls == [1, 1, 1, 2] and events[1]["resume_reason"] == "answer"
    assert len(drain_owner_entries(tmp_path, ctx.task_id, set())) == 2

    def unavailable(*_):
        raise store.StoreBusy("busy", reason="contention")

    monkeypatch.setattr(owner_wait, "_wait_entries", unavailable)
    assert _fresh_wake(ctx, "q1", "unknown") == "unknown"


@pytest.mark.parametrize("error", ["contention", "uninspectable", "damaged"])
def test_closed_question_is_rechecked_on_the_same_stamp_after_contention(tmp_path, monkeypatch, caplog, error):
    from ouroboros import owner_wait, owner_quiz, store

    ctx = context(tmp_path)
    reads = []

    def closed(*args, strict):
        assert strict and store.bounded_wait(1) == 0
        reads.append(True)
        if len(reads) <= 2:
            if error == "damaged":
                raise store.StoreError("unreadable")
            raise store.StoreBusy("held", reason=error)
        return {"later": {"state": "closed"}}

    monkeypatch.setattr(owner_wait, "_CLOSURE_READS", {})
    monkeypatch.setattr(owner_quiz, "quiz_states", closed)
    assert owner_wait._sleep_wake(ctx, {"quiz_id": "later"}) is None
    assert _fresh_wake(ctx, "later", "timeout") == "timeout"
    assert not owner_wait._CLOSURE_READS
    assert _fresh_wake(ctx, "later", "timeout") == "question_closed"
    assert _fresh_wake(ctx, "later", "timeout") == "question_closed"
    assert len(reads) == 3
    warnings = [r for r in caplog.records if r.name == owner_wait.__name__ and r.levelname == "WARNING"]
    assert len(warnings) == int(error != "contention")
    if warnings:
        assert warnings[0].args == (ctx.task_id, "later")


@pytest.mark.parametrize("action", ["answer", "expire", "close", "park"])
def test_question_decision_can_overtake_the_first_wait_end_write(tmp_path, monkeypatch, action):
    from ouroboros import owner_quiz, owner_wait_store
    from ouroboros.owner_wait import direct_owner_wait, set_owner_wait

    ctx, frames = native_context(tmp_path), _bridge(monkeypatch)
    asked = dict(quiz_id="q1", question="Which?", options=["a", "b"], wait_for_answer=True,
                 assumption="a meanwhile", request_fingerprint="same")
    record_asked(tmp_path, ctx.task_id, **asked)
    marks = []

    def mark(*args, **kwargs):
        marks.append(kwargs["ended_at"])
        if len(marks) == 1:
            raise owner_wait_store.StoreBusy("held", reason="contention")
        return mark_wait_ended(*args, **kwargs)

    monkeypatch.setattr(owner_quiz, "mark_wait_ended", mark)
    checkpoint = {"quiz_id": "q1", "wait_id": "w", "wait_deadline_at": "2000-01-01T00:00:00+00:00"}
    assert direct_owner_wait(ctx, checkpoint) == "timeout"
    assert len(marks) == 1 and marks[0] and not _quiz_frames(frames)
    assert record_asked(tmp_path, ctx.task_id, **asked) == {"refused": "wait_ended"}
    if action == "expire":
        assert owner_quiz.reconcile_terminal(tmp_path, ctx.task_id) == ["q1"]
    if action == "park":
        set_owner_wait(tmp_path, ctx.task_id, {"state": "waiting", "wait_id": "next", "task_attempt": 1},
                       expected_attempt=1)
    if action == "close":
        assert owner_quiz.record_closed(tmp_path, ctx.task_id, quiz_id="q1", reason="withdrawn",
                                        actor_task_id=ctx.task_id)["ok"]
    else:
        answer = record_answered(tmp_path, ctx.task_id, quiz_id="q1", option_index=1, request_id="r1",
                                 allow_expired=action == "expire")
        assert answer["ok"] and "a meanwhile" in owner_quiz.recorded_answer_frame(answer["block"])
    block = quiz_states(tmp_path, ctx.task_id)["q1"]
    assert block["state"] == ("closed" if action == "close" else "answered")
    assert block["wait_ended_at"] == marks[0] and not block.get("wait_for_answer")
    owner_wait_store.retry_wait_writes()
    assert quiz_states(tmp_path, ctx.task_id)["q1"] == block and not _quiz_frames(frames)


@pytest.mark.parametrize("race", ["busy_write", "uncertain", "busy_read", "answered", "closed"])
def test_only_an_open_card_reports_the_delivered_end_after_contention(tmp_path, monkeypatch, race):
    from ouroboros import owner_quiz, owner_wait_store, store

    frames = _bridge(monkeypatch)
    ctx = context(tmp_path)
    record_asked(tmp_path, ctx.task_id, quiz_id="q1", question="Which?", options=["a", "b"],
                 wait_for_answer=True, chat_id=1)
    mark, read, steps = mark_wait_ended, quiz_states, []

    def write(*a, **kw):
        steps.append("mark")
        if race == "busy_write" and len(steps) == 1:
            raise store.StoreBusy("held", reason="contention")
        if race == "uncertain" and len(steps) == 1:
            assert mark(*a, **kw)
            error = store.StoreBusy("lost commit reply", reason="contention")
            error.rollback_confirmed = False
            raise error
        return mark(*a, **kw)

    def lookup(*a, **kw):
        steps.append("read")
        if race != "busy_write" and len(steps) == 2:
            raise store.StoreBusy("held", reason="contention")
        return read(*a, **kw)

    monkeypatch.setattr(owner_quiz, "mark_wait_ended", write)
    monkeypatch.setattr(owner_quiz, "quiz_states", lookup)
    announce_wait_ended(tmp_path, ctx.task_id, "q1", 1)
    assert not _quiz_frames(frames)
    if race == "answered":
        assert record_answered(tmp_path, ctx.task_id, quiz_id="q1", option_index=1, request_id="r1")["ok"]
    elif race == "closed":
        assert owner_quiz.record_closed(tmp_path, ctx.task_id, quiz_id="q1", reason="withdrawn",
                                        actor_task_id=ctx.task_id)["ok"]
    owner_wait_store.retry_wait_writes()
    owner_wait_store.retry_wait_writes()
    final = read(tmp_path, ctx.task_id)["q1"]
    assert not final.get("wait_for_answer") and final.get("wait_ended_at")
    assert steps.count("mark") == (2 if race in {"busy_write", "uncertain"} else 1)
    if race in ("answered", "closed"):
        assert final["state"] == race and not _quiz_frames(frames)
    else:
        [frame] = _quiz_frames(frames)
        assert frame["state"] == "open" and frame["wait_for_answer"] is False
