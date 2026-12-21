"""Owner-control addressability of a direct-chat turn an INLINE EXECUTOR runs in the server process.

The class (rc.7 QA regress, item 010): a self-modification typed into the chat ran as a
DIRECT-CHAT TURN on an actor inside the supervisor, never through the queue. ``agent.py``
writes its ordinary durable ``running`` row, so ``GET /api/tasks?status=running`` listed
it while every queue-keyed owner control (cancel, hurry, decisions) answered 404 "task not
found or not active" and the spend kept growing until ``/restart``.

Today an owner turn is carried by a conversation-lane worker and its Stop is the pooled
custody of its RUNNING row (``tests/test_conversation_lane_laws.py``, E9). A registered
in-process actor remains the shape of the two disclosed inline executors — a live
realtime call (``executor=inline_call``) and the degraded carrier (``inline_degraded``) —
which run the worker body on a thread of the server and register their actor in the
``DirectActivityRegistry``. The contract pinned here is theirs: ``supervisor.workers.direct_chat_turn``
is the ONE reader every ingress, the ownership predicate and the graceful-stop episode
resolve such a turn through — so a turn the task list shows as running is addressable,
and custody stops it COOPERATIVELY (``inline_carrier.stop_direct_chat_turn``: the finalize
control on the canonical owner mailbox, armed under the actor's admission lock).

The two ``orphan`` cases at the top pin the Stop of a durable running row
that NOTHING owns (no queue row, no worker, no live chat turn): the intent is
recorded first and custody's miss lane settles the stuck row ``cancelled``,
as the agent's ``cancel_task`` does — never a 404 that leaves it running.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros.gateway.tasks import api_task_cancel, api_tasks_list
from ouroboros.task_results import load_task_result, write_task_result
from tests.test_delivery_contention import sender as _delivery_sender

delivery_sender = _delivery_sender

TURN_ID = "40cc86d9"


def _isolate_queue(monkeypatch, tmp_path):
    from supervisor import queue, workers

    monkeypatch.setattr(queue, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(queue, "PENDING", [])
    monkeypatch.setattr(queue, "RUNNING", {})
    monkeypatch.setattr(workers, "WORKERS", {}, raising=False)
    monkeypatch.setattr(workers, "_chat_agent", None, raising=False)
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda reason="": None)
    return queue


def _client(tmp_path):
    app = Starlette(routes=[
        Route("/api/tasks/{task_id}/cancel", api_task_cancel, methods=["POST"]),
        Route("/api/tasks", api_tasks_list, methods=["GET"]),
    ])
    app.state.drive_root = tmp_path
    return TestClient(app)


def _write_snapshot(tmp_path, running_ids=()):
    from ouroboros.utils import utc_now_iso

    state = tmp_path / "state"
    state.mkdir(parents=True, exist_ok=True)
    (state / "queue_snapshot.json").write_text(json.dumps({
        "ts": utc_now_iso(),
        "pending": [],
        "running": [{"id": tid, "task": {"id": tid}} for tid in running_ids],
    }), encoding="utf-8")


def _live_chat_agent(monkeypatch, task_id=TURN_ID, *, accepting=True, chat_id=0):
    """An inline executor's actor mid-turn, shaped exactly as agent.py leaves it (the fields
    steering.py and workers.chat_turn_liveness read), registered as ``start_inline_turn`` registers it."""

    import threading

    agent = SimpleNamespace(
        _busy=True, _accepting_owner_messages=accepting,
        _current_task_id=task_id, _current_chat_id=chat_id,
        _current_task_metadata={"title": "Modify yourself"},
        _current_task_text="change the bubble colour and commit",
        _task_started_ts=1000.0, _last_activity_ts=1000.0,
        _owner_message_admission_lock=threading.Lock(),
    )
    from supervisor.active_activity import get_direct_activity_registry

    get_direct_activity_registry().register(task_id, chat_id=agent._current_chat_id, actor=agent)
    return agent


def _turn_released(agent, task_id=TURN_ID):
    """The turn's end as its runner performs it: the actor stops, then releases custody."""
    from supervisor.active_activity import get_direct_activity_registry

    agent._busy = False
    get_direct_activity_registry().unregister(task_id)


def _mailbox_kinds(tmp_path, task_id=TURN_ID):
    from ouroboros.owner_mailbox import _mailbox_path

    path = _mailbox_path(tmp_path, task_id)
    if not path.exists():
        return []
    return [json.loads(line).get("kind") for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --- a running row that nothing owns is stuck, and Stop settles it -------------

@pytest.mark.parametrize("snapshot", ["absent", "fresh_without_row"])
def test_orphaned_running_row_is_settled_cancelled_by_stop(tmp_path, monkeypatch, snapshot):
    """No queue row, no worker slot, no live chat turn: listed by the durable
    mirror (until the orphan projection catches it) with nothing behind it.
    Stop records its intent first and custody's miss lane settles the row
    ``cancelled`` (the agent tool's behaviour), instead of a 404 that left it
    listed as running."""
    from ouroboros.cancel_intents import active_intent

    _isolate_queue(monkeypatch, tmp_path)
    write_task_result(tmp_path, TURN_ID, "running", chat_id=0, description="orphan")
    if snapshot == "fresh_without_row":
        _write_snapshot(tmp_path, running_ids=())

    with _client(tmp_path) as client:
        listed = client.get("/api/tasks?status=running").json()
        cancel = client.post(f"/api/tasks/{TURN_ID}/cancel")

    assert [row["task_id"] for row in listed["tasks"]] == [TURN_ID]
    assert cancel.status_code == 200, cancel.text
    assert cancel.json() == {"ok": True, "task_id": TURN_ID}
    assert load_task_result(tmp_path, TURN_ID)["status"] == "cancelled"
    assert not active_intent(tmp_path, TURN_ID)


def test_running_row_present_in_queue_is_cancellable(tmp_path, monkeypatch):
    queue = _isolate_queue(monkeypatch, tmp_path)
    write_task_result(tmp_path, TURN_ID, "running", chat_id=0, description="pooled")
    queue.RUNNING[TURN_ID] = {"task": {"id": TURN_ID, "chat_id": 0}, "started_at": 1.0}
    from supervisor.queue_transitions import task_has_live_ownership

    assert task_has_live_ownership(TURN_ID) is True


# --- the direct-chat turn ----------------------------------------------------------

def test_live_direct_chat_turn_is_owned_and_admitted_by_every_owner_control(tmp_path, monkeypatch):
    queue = _isolate_queue(monkeypatch, tmp_path)
    _live_chat_agent(monkeypatch)
    write_task_result(tmp_path, TURN_ID, "running", chat_id=0, description="modify yourself")
    from supervisor.queue_transitions import task_has_live_ownership
    from supervisor.workers import direct_chat_turn
    from ouroboros.gateway.task_hurry import _admit_hurry_locked
    from ouroboros.gateway.task_decision import _live_root_task

    record = direct_chat_turn(TURN_ID)
    assert record is not None and record["_is_direct_chat"] is True
    assert record["id"] == TURN_ID and record["objective"].startswith("change the bubble")
    assert direct_chat_turn("deadbeef") is None
    assert task_has_live_ownership(TURN_ID) is True
    task, refusal, attempt = _admit_hurry_locked(TURN_ID)
    assert refusal == "" and task["id"] == TURN_ID and attempt == 1
    assert _live_root_task(TURN_ID)[0]["id"] == TURN_ID
    # A budget pause is a queue state a direct turn never enters — unchanged.
    assert queue.resume_budget_paused_task(TURN_ID)["error"] == "task_not_pending"


def test_closed_conversation_admission_is_not_owner_addressable(tmp_path, monkeypatch):
    _isolate_queue(monkeypatch, tmp_path)
    _live_chat_agent(monkeypatch, accepting=False)
    from supervisor.queue_transitions import task_has_live_ownership
    from supervisor.workers import direct_chat_turn

    assert direct_chat_turn(TURN_ID) is None
    assert task_has_live_ownership(TURN_ID) is False


def test_stop_keeps_custody_of_activity_with_closed_message_admission(tmp_path, monkeypatch):
    """Preparation/teardown still owns the actor after message admission closes."""
    from ouroboros.cancel_intents import active_intent

    _isolate_queue(monkeypatch, tmp_path)
    _live_chat_agent(monkeypatch, accepting=False)
    write_task_result(tmp_path, TURN_ID, "running", chat_id=0)
    with _client(tmp_path) as client:
        response = client.post(f"/api/tasks/{TURN_ID}/cancel", json={"stop_policy": "immediate"})
    assert response.status_code == 202, response.text
    assert response.json()["cancel_state"] == "pending"
    assert load_task_result(tmp_path, TURN_ID)["status"] == "running"
    assert active_intent(tmp_path, TURN_ID)


def test_stop_keeps_custody_when_admission_closes_after_capture_until_release(tmp_path, monkeypatch):
    """Stop captures a LIVE turn; the turn then closes message admission (its final
    delivery, a transport turn's run) while its runner still owns execution. Custody
    answers 202 and keeps the row and intent; once the runner releases the actor, the
    next custody pass settles the stop as usual."""
    import ouroboros.config as config
    from ouroboros.cancel_intents import active_intent
    from supervisor import task_reaper
    from supervisor.workers import direct_chat_turn, get_direct_chat_agent

    _isolate_queue(monkeypatch, tmp_path)
    agent = _live_chat_agent(monkeypatch)
    write_task_result(tmp_path, TURN_ID, "running", chat_id=0, description="modify yourself")
    _write_snapshot(tmp_path, running_ids=())
    monkeypatch.setattr(config, "get_direct_turn_stop_wait_sec", lambda: 5.0)
    real_request = task_reaper.request_finalization_grace

    def _control_then_close_admission(task_drive, task_id, reason, **kwargs):
        msg_id = real_request(task_drive, task_id, reason, **kwargs)
        agent._accepting_owner_messages = False  # still busy, still registered
        return msg_id

    monkeypatch.setattr(task_reaper, "request_finalization_grace", _control_then_close_admission)
    with _client(tmp_path) as client:
        first = client.post(f"/api/tasks/{TURN_ID}/cancel", json={"stop_policy": "immediate"})
        assert first.status_code == 202, first.text
        assert first.json()["cancel_state"] == "pending"
        assert direct_chat_turn(TURN_ID) is None and get_direct_chat_agent(TURN_ID) is agent
        assert load_task_result(tmp_path, TURN_ID)["status"] == "running"
        assert active_intent(tmp_path, TURN_ID)["request_id"] == first.json()["request_id"]
        assert "finalize_now" in _mailbox_kinds(tmp_path)
        _turn_released(agent)  # its runner exits without a terminal of its own
        second = client.post(f"/api/tasks/{TURN_ID}/cancel", json={"stop_policy": "immediate"})
    assert second.status_code == 200, second.text
    assert load_task_result(tmp_path, TURN_ID)["status"] == "cancelled"
    assert not active_intent(tmp_path, TURN_ID)


def test_stop_now_finalizes_the_direct_turn_cooperatively_and_answers_ok(tmp_path, monkeypatch):
    """Immediate stop: custody writes the finalize control to the canonical
    mailbox, the turn reaches its next round boundary and publishes its own
    terminal result, the intent settles against it and the owner sees 200."""
    import ouroboros.config as config

    _isolate_queue(monkeypatch, tmp_path)
    agent = _live_chat_agent(monkeypatch)
    write_task_result(tmp_path, TURN_ID, "running", chat_id=0, description="modify yourself")
    _write_snapshot(tmp_path, running_ids=())
    monkeypatch.setattr(config, "get_direct_turn_stop_wait_sec", lambda: 5.0)
    from supervisor import task_reaper

    real_request = task_reaper.request_finalization_grace

    def _control_then_yield(task_drive, task_id, reason, **kwargs):
        # The loop drains the control at its round boundary and finalizes:
        # simulate exactly that — the control is really written, then the
        # turn ends and the pipeline publishes its own terminal result.
        msg_id = real_request(task_drive, task_id, reason, **kwargs)
        write_task_result(tmp_path, TURN_ID, "completed", chat_id=0, description="modify yourself")
        _turn_released(agent)
        return msg_id

    monkeypatch.setattr(task_reaper, "request_finalization_grace", _control_then_yield)

    with _client(tmp_path) as client:
        cancel = client.post(f"/api/tasks/{TURN_ID}/cancel", json={"stop_policy": "immediate"})

    assert cancel.status_code == 200, cancel.text
    assert cancel.json()["ok"] is True
    assert "finalize_now" in _mailbox_kinds(tmp_path)
    # The pipeline's own terminal is the truth; custody did not overwrite it.
    assert load_task_result(tmp_path, TURN_ID)["status"] == "completed"
    from ouroboros.cancel_intents import active_intent

    assert not active_intent(tmp_path, TURN_ID)


def test_stop_now_on_a_turn_inside_a_long_step_answers_pending_and_keeps_the_stop_armed(tmp_path, monkeypatch):
    """A turn that has not reached a round boundary within the wait bound:
    202 pending, the durable row is NOT rewritten as cancelled (the miss
    finalizer must never run for a live turn), the control stays in the
    mailbox and the intent stays open for the sweep's next custody pass."""
    import ouroboros.config as config

    _isolate_queue(monkeypatch, tmp_path)
    _live_chat_agent(monkeypatch)
    write_task_result(tmp_path, TURN_ID, "running", chat_id=0, description="modify yourself")
    _write_snapshot(tmp_path, running_ids=())
    monkeypatch.setattr(config, "get_direct_turn_stop_wait_sec", lambda: 0.5)


    with _client(tmp_path) as client:
        cancel = client.post(f"/api/tasks/{TURN_ID}/cancel", json={"stop_policy": "immediate"})

    assert cancel.status_code == 202, cancel.text
    assert cancel.json()["cancel_state"] == "pending"
    assert load_task_result(tmp_path, TURN_ID)["status"] == "running"
    assert "finalize_now" in _mailbox_kinds(tmp_path)
    from ouroboros.cancel_intents import active_intent

    assert active_intent(tmp_path, TURN_ID)["request_id"] == cancel.json()["request_id"]


def test_wrap_up_arms_the_owner_stop_episode_for_the_direct_turn(tmp_path, monkeypatch):
    """Graceful stop (the default policy): the ingress answers 202 pending and
    the episode arms from the chat agent's record — the deterministic
    owner-stop control lands in the canonical mailbox for the loop to drain."""
    queue = _isolate_queue(monkeypatch, tmp_path)
    _live_chat_agent(monkeypatch)
    write_task_result(tmp_path, TURN_ID, "running", chat_id=0, description="modify yourself")
    _write_snapshot(tmp_path, running_ids=())
    monkeypatch.setattr(queue, "FINALIZATION_GRACE_SEC", 60, raising=False)
    from supervisor.owner_stop import begin_graceful_stop

    monkeypatch.setattr("supervisor.owner_stop.begin_graceful_stop", lambda task_id: None)
    with _client(tmp_path) as client:
        cancel = client.post(
            f"/api/tasks/{TURN_ID}/cancel", json={"stop_policy": "finalize_then_cancel"},
        )
    assert cancel.status_code == 202, cancel.text
    assert cancel.json()["cancel_state"] == "pending"

    # Run the ingress kick-off synchronously (the endpoint threads it).
    begin_graceful_stop(TURN_ID)
    from ouroboros.cancel_intents import active_intent
    from supervisor.owner_stop import owner_stop_control_id
    from ouroboros.owner_mailbox import _mailbox_path

    intent = active_intent(tmp_path, TURN_ID)
    assert intent
    rows = [json.loads(line) for line in _mailbox_path(tmp_path, TURN_ID).read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [row["kind"] for row in rows] == ["finalize_now"]
    assert rows[0]["msg_id"] == owner_stop_control_id(intent)
    # The next sweep tick re-arms idempotently: the latch lives on the chat
    # agent's record (a pooled task keeps it on its RUNNING row), so no second
    # control and no second owner toast.
    begin_graceful_stop(TURN_ID)
    rows_again = [line for line in _mailbox_path(tmp_path, TURN_ID).read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows_again) == 1
    from supervisor.workers import direct_chat_turn

    assert direct_chat_turn(TURN_ID)["finalization_control_msg_id"] == owner_stop_control_id(intent)


def test_direct_turn_progress_frames_carry_the_host_attested_cancelable_marker(tmp_path, monkeypatch):
    """The live card's Stop/Hurry control is gated on the supervisor's
    host-attested ``cancelable`` marker (web/modules/task_control_menu.js).
    A pooled root gets it from its RUNNING row; the direct turn has no row,
    so the delivery seam stamps it through the same ownership reader the
    cancel ingress uses — the card and the endpoint agree."""
    import types

    from supervisor.events import _handle_send_message

    _isolate_queue(monkeypatch, tmp_path)
    _live_chat_agent(monkeypatch)
    sent = []
    ctx = types.SimpleNamespace(
        DRIVE_ROOT=tmp_path, RUNNING={},
        send_with_budget=lambda *a, **k: sent.append(k),
        append_jsonl=lambda *a, **k: None,
    )
    _handle_send_message({
        "chat_id": 0, "task_id": TURN_ID, "text": "working",
        "is_progress": True, "format": "markdown",
    }, ctx)
    _handle_send_message({
        "chat_id": 0, "task_id": "deadbeef", "text": "working",
        "is_progress": True, "format": "markdown",
    }, ctx)
    assert sent[0]["progress_meta"].get("cancelable") is True
    assert (sent[1].get("progress_meta") or {}).get("cancelable") is not True


@pytest.mark.parametrize("retry", ["duplicate", "mailbox_refused", "transport_refused"])
def test_room_final_result_reaches_only_its_live_text_turns_once(tmp_path, monkeypatch, delivery_sender, retry):
    import queue

    from ouroboros import owner_mailbox as mail, working_checkpoint
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from supervisor import events_chat_delivery as delivery, message_bus, terminal_delivery as td
    from tests._budget_pause_exact_helpers import _loop_ctx
    from tests._dialogue import chat_rows

    supervisor, frames, _bus = delivery_sender
    alpha = create_project(tmp_path, "alpha", name="Alpha")["chat_id"]
    beta = create_project(tmp_path, "beta", name="Beta")["chat_id"]
    source, answer = "finished-task", "The synthetic research result is 42."
    bind_task_to_project(tmp_path, source, "alpha", alpha, origin={"absent": "system"})
    task = {"id": source, "root_task_id": source, "chat_id": alpha, "project_id": "alpha"}
    stored = write_task_result(tmp_path, source, "completed", result=answer,
                               root_task_id=source, chat_id=alpha, project_id="alpha", terminal_origin="model_final")
    event = td.build_completed_result_event(tmp_path, task, source, stored)
    assert event is not None
    # An old producer address must not override the resolved Project room.
    event["chat_id"] = beta
    recipients = ("text-first", "text-second")
    for tid, room in [(tid, alpha) for tid in recipients] + [("other-room", beta), (source, alpha)]:
        actor = _live_chat_agent(monkeypatch, tid, chat_id=room)
        assert not hasattr(actor, "_realtime_turn"), "this is the ordinary text path"
        if tid != source:
            write_task_result(tmp_path, tid, "running", chat_id=room)
    _live_chat_agent(monkeypatch, "ended-turn", chat_id=alpha, accepting=False)

    write = mail.write_task_message
    bridge = message_bus.get_bridge()
    send = bridge.send_message
    if retry == "mailbox_refused":
        # One recipient accepted the result; the next write fails. The retry
        # must complete the handoff without duplicating either mail or chat.
        monkeypatch.setattr(mail, "write_task_message", lambda root, text, tid, **kw:
                            False if tid == recipients[1] else write(root, text, tid, **kw))
    elif retry == "transport_refused":
        # A named producer registers its outbox debt before queueing the original.
        assert td.register_pending_delivery(tmp_path, event)
        monkeypatch.setattr(bridge, "send_message", lambda *a, **kw: (False, "synthetic refusal"))
    if retry != "duplicate":
        assert not delivery._handle_send_message(dict(event), supervisor)
        assert not td.already_delivered(tmp_path, event["delivery_id"])
        assert td.pending_deliveries(tmp_path)
        if retry == "mailbox_refused":
            assert len(frames) == 1
            assert len(mail.drain_owner_entries(tmp_path, recipients[0])) == 1
            assert mail.drain_owner_entries(tmp_path, recipients[1]) == []
        else:
            assert not frames
            assert all(not mail.drain_owner_entries(tmp_path, tid) for tid in recipients)
            [refused] = td.pending_deliveries(tmp_path)
            assert (refused["delivery_id"], refused["text"]) == (event["delivery_id"], answer)
            assert refused.get("transport_failed") is True and not refused.get("emitted")
            assert td._dispatch_attempts(refused) == 0
            assert [(row["chat_id"], row["text"]) for row in chat_rows(tmp_path)] == [(alpha, answer)]
        monkeypatch.setattr(mail, "write_task_message", write)
        monkeypatch.setattr(bridge, "send_message", send)

    if retry == "transport_refused":
        from tests.test_delivery_replay_membership import _age

        # Only the ordered replay owns the next send after a registered refusal.
        assert not delivery._handle_send_message(dict(event), supervisor)
        assert td.replay_pending_deliveries(tmp_path, event_queue=_bus) == []
        assert not frames
        _age(tmp_path)
        assert td.replay_pending_deliveries(tmp_path, event_queue=_bus) == [event["delivery_id"]]
    else:
        assert delivery._handle_send_message(dict(event), supervisor)
        assert delivery._handle_send_message(dict(event), supervisor)
    assert len(frames) == 1 and frames[0]["chat_id"] == alpha
    assert td.pending_deliveries(tmp_path) == []
    assert [(row["chat_id"], row["text"]) for row in chat_rows(tmp_path)] == [(alpha, answer)]
    for tid in ("other-room", "ended-turn", source):
        assert mail.drain_owner_entries(tmp_path, tid) == []

    for tid in recipients:
        [entry] = mail.drain_owner_entries(tmp_path, tid)
        assert entry["kind"] == mail.KIND_TASK_MESSAGE and entry["provenance"] == "system"
        assert entry["source_task_id"] == source and answer in entry["text"]
        assert entry["msg_id"] == f"room-result:{event['delivery_id']}:{tid}"
        ctx, limit = _loop_ctx(tmp_path, tid, direct=True)
        limit.messages, limit.owner_msg_seen = [], set()
        injected = queue.Queue()
        _drain_incoming_messages(limit.messages, queue.Queue(), tmp_path, tid, injected,
                                 limit.owner_msg_seen, owner_ctx=ctx, defer_content_ack=True)
        [row] = limit.messages
        assert row["role"] == "user" and answer in row["content"] and source in row["content"]
        assert row["content"].startswith("[System task message]")
        assert row.get("_host_context_kind") != "owner_words" and ctx._owner_directives == []
        assert not mail.mail_read_state(tmp_path, tid, entry["msg_id"])
        working_checkpoint.save_ready(limit)
        assert mail.mail_read_state(tmp_path, tid, entry["msg_id"]) is True
        assert injected.get_nowait()["type"] == "task_message_injected" and injected.empty()
        # A retry after the checkpoint also cannot recreate input, even with a
        # fresh seen set: the durable ACK belongs to the same delivery identity.
        assert delivery._handle_send_message(dict(event), supervisor)
        again = []
        _drain_incoming_messages(again, queue.Queue(), tmp_path, tid, injected, set(), owner_ctx=ctx)
        assert again == [] and injected.empty()
        assert len(mail._mailbox_path(tmp_path, tid).read_text(encoding="utf-8").splitlines()) == 1
    assert len(frames) == 1


def test_stop_now_on_a_turn_that_dies_without_a_terminal_publishes_cancelled(tmp_path, monkeypatch):
    """Adversarial finding: the lane's error path writes no task_result. If
    custody settled ``already_settled`` against a row still saying ``running``,
    the intent would be consumed and the row unreachable by any control
    forever — the rc.7 symptom re-created by a "successful" stop. Such a turn
    takes the same miss finalizer a pooled task does: durable ``cancelled``."""
    import ouroboros.config as config

    _isolate_queue(monkeypatch, tmp_path)
    agent = _live_chat_agent(monkeypatch)
    write_task_result(tmp_path, TURN_ID, "running", chat_id=0, description="modify yourself")
    _write_snapshot(tmp_path, running_ids=())
    monkeypatch.setattr(config, "get_direct_turn_stop_wait_sec", lambda: 5.0)
    from supervisor import task_reaper

    real_request = task_reaper.request_finalization_grace

    def _control_then_crash(task_drive, task_id, reason, **kwargs):
        msg_id = real_request(task_drive, task_id, reason, **kwargs)
        _turn_released(agent)  # the turn raised past the pipeline: no terminal written
        return msg_id

    monkeypatch.setattr(task_reaper, "request_finalization_grace", _control_then_crash)
    with _client(tmp_path) as client:
        cancel = client.post(f"/api/tasks/{TURN_ID}/cancel", json={"stop_policy": "immediate"})
    assert cancel.status_code == 200, cancel.text
    assert load_task_result(tmp_path, TURN_ID)["status"] == "cancelled"
    from ouroboros.cancel_intents import active_intent

    assert not active_intent(tmp_path, TURN_ID)


def test_stop_now_on_a_turn_that_already_ended_arms_nothing_and_answers_already_settled(tmp_path, monkeypatch):
    """Adversarial finding: a turn that finished between custody's ownership
    read and the control write must get neither a false owner toast over an
    answer that already landed nor an orphaned control; the pooled lane's
    ``already_settled`` envelope (404) applies."""
    import ouroboros.config as config

    _isolate_queue(monkeypatch, tmp_path)
    agent = _live_chat_agent(monkeypatch)
    write_task_result(tmp_path, TURN_ID, "running", chat_id=0, description="modify yourself")
    _write_snapshot(tmp_path, running_ids=())
    monkeypatch.setattr(config, "get_direct_turn_stop_wait_sec", lambda: 5.0)
    from supervisor import worker_chat_lane, workers

    real_reader = workers.direct_chat_turn
    reads = {"n": 0}

    def _turn_ends_after_custody_captured(task_id=""):
        reads["n"] += 1
        if reads["n"] == 2:  # custody capture, then the lane's re-check (no pre-probe: the row is unsettled)
            write_task_result(tmp_path, TURN_ID, "completed", chat_id=0, description="modify yourself")
            _turn_released(agent)
        return real_reader(task_id)

    monkeypatch.setattr(workers, "direct_chat_turn", _turn_ends_after_custody_captured)
    toasts = []
    monkeypatch.setattr(workers, "get_event_q", lambda: type("Q", (), {"put": lambda self, evt: toasts.append(evt)})())
    with _client(tmp_path) as client:
        cancel = client.post(f"/api/tasks/{TURN_ID}/cancel", json={"stop_policy": "immediate"})
    assert cancel.status_code == 404, cancel.text
    assert _mailbox_kinds(tmp_path) == []
    assert toasts == []
    assert load_task_result(tmp_path, TURN_ID)["status"] == "completed"
    assert worker_chat_lane.DIRECT_TURN_STOP_GONE == "gone"


def test_custody_retry_on_an_armed_turn_does_not_wait_again(tmp_path, monkeypatch):
    """Adversarial finding: the sweep runs custody every tick; a pass that finds
    the control already stamped answers at once instead of sleeping the bound
    on every tick."""
    import time

    import ouroboros.config as config

    _isolate_queue(monkeypatch, tmp_path)
    _live_chat_agent(monkeypatch)
    from supervisor import worker_chat_lane, workers

    monkeypatch.setattr(config, "get_direct_turn_stop_wait_sec", lambda: 5.0)
    workers.stamp_direct_chat_turn(TURN_ID, stop_control_msg_id="ctl-1")
    started = time.monotonic()
    outcome = worker_chat_lane.stop_direct_chat_turn(TURN_ID, workers.direct_chat_turn(TURN_ID))
    assert outcome == worker_chat_lane.DIRECT_TURN_STOP_LIVE
    assert time.monotonic() - started < 1.0
    assert _mailbox_kinds(tmp_path) == []


@pytest.mark.parametrize("readback_unknown", [False, True])
def test_inline_stop_reuses_control_after_close_eio(tmp_path, monkeypatch, readback_unknown):
    import errno

    import ouroboros.config as config
    from ouroboros import owner_mailbox as mail
    from supervisor import inline_carrier, workers

    _isolate_queue(monkeypatch, tmp_path)
    agent = _live_chat_agent(monkeypatch)
    captured = workers.direct_chat_turn(TURN_ID)
    target = mail._mailbox_path(tmp_path, TURN_ID)
    notices, sleeps, closes = [], [], []
    fds = set()
    real_open, real_close = os.open, os.close

    def opened(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        if os.fspath(path) == os.fspath(target) and flags & os.O_APPEND:
            fds.add(fd)
        return fd

    def closed(fd):
        real_close(fd)
        if fd in fds:
            fds.remove(fd)
            closes.append(fd)
            raise OSError(errno.EIO, "mailbox close confirmation lost")

    monkeypatch.setattr(config, "get_direct_turn_stop_wait_sec", lambda: 0.09)
    monkeypatch.setattr(inline_carrier, "time", SimpleNamespace(
        time=lambda: 1000, monotonic=lambda: len(sleeps) / 10, sleep=sleeps.append,
    ))
    monkeypatch.setattr(workers, "get_event_q", lambda: SimpleNamespace(put=notices.append))
    try:
        with monkeypatch.context() as patch:
            patch.setattr(os, "open", opened)
            patch.setattr(os, "close", closed)
            if readback_unknown:
                holds = mail._holds

                def fail_readback(path, msg_id):
                    if path == target and closes:
                        raise OSError(errno.EIO, "mailbox readback unavailable")
                    return holds(path, msg_id)

                patch.setattr(mail, "_holds", fail_readback)
            assert inline_carrier.stop_direct_chat_turn(TURN_ID, captured) == inline_carrier.DIRECT_TURN_STOP_LIVE
        assert len(closes) == 1
        [entry] = mail.drain_owner_entries(tmp_path, TURN_ID)
        assert entry["kind"] == mail.KIND_FINALIZE_NOW
        assert len(notices) == len(sleeps) == int(not readback_unknown)
        assert workers.direct_chat_turn(TURN_ID).get("stop_control_msg_id") == (
            None if readback_unknown else entry["msg_id"])
        # Even passes with a pre-arm capture get one control, one notice and at most one wait.
        for _ in range(2):
            assert inline_carrier.stop_direct_chat_turn(TURN_ID, captured) == inline_carrier.DIRECT_TURN_STOP_LIVE
        assert [row["msg_id"] for row in mail.mail_records(target)] == [entry["msg_id"]]
        assert workers.direct_chat_turn(TURN_ID)["stop_control_msg_id"] == entry["msg_id"]
        assert len(notices) == len(sleeps) == 1
    finally:
        _turn_released(agent)


def test_inline_stop_retries_pre_write_refusal_without_announcing_or_waiting(tmp_path, monkeypatch):
    import ouroboros.config as config
    from ouroboros import owner_mailbox as mail
    from supervisor import inline_carrier, workers

    _isolate_queue(monkeypatch, tmp_path)
    agent = _live_chat_agent(monkeypatch)
    ids, notices, sleeps = [], [], []
    append = mail.append_jsonl

    def append_after_refusal(path, row, **kwargs):
        ids.append(row["msg_id"])
        if len(ids) == 1:
            if (outcome := kwargs.get("outcome")) is not None:
                outcome["write_attempted"] = False
            return False
        return append(path, row, **kwargs)

    monkeypatch.setattr(mail, "append_jsonl", append_after_refusal)
    monkeypatch.setattr(config, "get_direct_turn_stop_wait_sec", lambda: 0.09)
    monkeypatch.setattr(inline_carrier, "time", SimpleNamespace(
        time=lambda: 1000, monotonic=lambda: len(sleeps) / 10, sleep=sleeps.append,
    ))
    monkeypatch.setattr(workers, "get_event_q", lambda: SimpleNamespace(put=notices.append))
    try:
        captured = workers.direct_chat_turn(TURN_ID)
        assert inline_carrier.stop_direct_chat_turn(TURN_ID, captured) == inline_carrier.DIRECT_TURN_STOP_LIVE
        assert not _mailbox_kinds(tmp_path) and not notices and not sleeps
        assert not workers.direct_chat_turn(TURN_ID).get("stop_control_msg_id")
        assert inline_carrier.stop_direct_chat_turn(TURN_ID, captured) == inline_carrier.DIRECT_TURN_STOP_LIVE
        assert len(ids) == 2 and len(set(ids)) == 1
        assert _mailbox_kinds(tmp_path) == [mail.KIND_FINALIZE_NOW]
        assert workers.direct_chat_turn(TURN_ID)["stop_control_msg_id"] == ids[0]
        assert len(notices) == len(sleeps) == 1
    finally:
        _turn_released(agent)


def test_cascade_custody_stops_the_direct_turn_quietly(tmp_path, monkeypatch):
    """``deliver=False`` (a cascade sweep speaks for the tree once): the control
    is written, the owner toast is not."""
    import ouroboros.config as config

    _isolate_queue(monkeypatch, tmp_path)
    _live_chat_agent(monkeypatch)
    from supervisor import worker_chat_lane, workers

    monkeypatch.setattr(config, "get_direct_turn_stop_wait_sec", lambda: 0.2)
    toasts = []
    monkeypatch.setattr(workers, "get_event_q", lambda: type("Q", (), {"put": lambda self, evt: toasts.append(evt)})())
    outcome = worker_chat_lane.stop_direct_chat_turn(TURN_ID, workers.direct_chat_turn(TURN_ID), deliver=False)
    assert outcome == worker_chat_lane.DIRECT_TURN_STOP_LIVE
    assert _mailbox_kinds(tmp_path) == ["finalize_now"]
    assert toasts == []


def test_settled_row_does_not_hide_a_still_busy_direct_turn_from_custody(tmp_path, monkeypatch):
    """Scope-review finding: the pipeline persists the terminal BEFORE post-task
    cognition, so a direct turn can be settled on disk and still busy (and
    spending). Custody must not take the settled fast path past a live turn:
    it arms the stop and answers pending until the agent is really done, then
    settles already_settled against the stored terminal."""
    import ouroboros.config as config

    _isolate_queue(monkeypatch, tmp_path)
    agent = _live_chat_agent(monkeypatch)
    write_task_result(tmp_path, TURN_ID, "completed", chat_id=0, description="modify yourself")
    _write_snapshot(tmp_path, running_ids=())
    monkeypatch.setattr(config, "get_direct_turn_stop_wait_sec", lambda: 0.3)
    with _client(tmp_path) as client:
        first = client.post(f"/api/tasks/{TURN_ID}/cancel", json={"stop_policy": "immediate"})
        assert first.status_code == 202, first.text          # armed, still busy
        assert first.json()["cancel_state"] == "pending"
        assert "finalize_now" in _mailbox_kinds(tmp_path)
        agent._busy = False                                    # the turn ends; no synthesis in flight
        from supervisor.active_activity import get_direct_activity_registry
        get_direct_activity_registry().unregister(TURN_ID)  # its runner has released custody
        second = client.post(f"/api/tasks/{TURN_ID}/cancel", json={"stop_policy": "immediate"})
    assert second.status_code == 404, second.text              # already settled, honestly
    assert load_task_result(tmp_path, TURN_ID)["status"] == "completed"
    from ouroboros.cancel_intents import active_intent

    assert not active_intent(tmp_path, TURN_ID)


def test_text_stop_waits_for_runner_after_message_admission_closes(tmp_path, monkeypatch):
    """Text cleanup has the same custody as a call, even after Stop captured the turn."""
    from supervisor import cancel_publication, task_lifecycle, worker_chat_lane

    queue = _isolate_queue(monkeypatch, tmp_path)
    agent = _live_chat_agent(monkeypatch)
    assert not hasattr(agent, "_realtime_turn")
    write_task_result(tmp_path, TURN_ID, "running", chat_id=0)
    released, settled = [], []
    monkeypatch.setattr(task_lifecycle, "_release_intent_claim", lambda *a, **kw: released.append(kw))
    monkeypatch.setattr(cancel_publication, "_finalize_cancel_intent_on_miss",
                        lambda *a, **kw: settled.append(a[1]) or task_lifecycle.CANCEL_CANCELLED)

    def close_admission(*args, **kwargs):
        agent._accepting_owner_messages = False
        return worker_chat_lane.DIRECT_TURN_STOP_GONE

    monkeypatch.setattr(worker_chat_lane, "stop_direct_chat_turn", close_admission)
    try:
        result = cancel_publication._finish_captured_chat_turn(queue, TURN_ID, {"id": TURN_ID})
        assert result == task_lifecycle.CANCEL_FAILED
        assert released[-1]["error"] == "direct activity still owns work"
        assert not settled and load_task_result(tmp_path, TURN_ID)["status"] == "running"
    finally:
        _turn_released(agent)
    assert cancel_publication._finish_captured_chat_turn(queue, TURN_ID, None) == task_lifecycle.CANCEL_CANCELLED
    assert settled == [TURN_ID]


def test_arming_the_stop_holds_the_turn_admission_lock_and_a_turn_that_ended_under_it_arms_nothing(tmp_path, monkeypatch):
    """Delta review: the liveness re-read and the control write must be ONE
    step under the agent's owner-message admission lock — the lock the turn's
    completion path flips ``_busy`` under — so a turn cannot end between them
    and still receive a control and a toast. Two pins: the write happens with
    the lock held; a completion that took the lock first leaves nothing."""
    import threading

    import ouroboros.config as config

    _isolate_queue(monkeypatch, tmp_path)
    agent = _live_chat_agent(monkeypatch)
    from supervisor import task_reaper, worker_chat_lane, workers

    monkeypatch.setattr(config, "get_direct_turn_stop_wait_sec", lambda: 0.2)
    real_request = task_reaper.request_finalization_grace
    held = []

    def _observe_lock(task_drive, task_id, reason, **kwargs):
        held.append(agent._owner_message_admission_lock.locked())
        return real_request(task_drive, task_id, reason, **kwargs)

    monkeypatch.setattr(task_reaper, "request_finalization_grace", _observe_lock)
    outcome = worker_chat_lane.stop_direct_chat_turn(TURN_ID, workers.direct_chat_turn(TURN_ID))
    assert outcome == worker_chat_lane.DIRECT_TURN_STOP_LIVE
    assert held == [True]
    assert _mailbox_kinds(tmp_path) == ["finalize_now"]

    # A second turn: its completion takes the lock and ends it before the arm.
    agent2 = _live_chat_agent(monkeypatch, task_id="beefcafe")
    toasts = []
    monkeypatch.setattr(workers, "get_event_q", lambda: type("Q", (), {"put": lambda self, evt: toasts.append(evt)})())
    with agent2._owner_message_admission_lock:
        agent2._busy = False
    record_before = {"id": "beefcafe", "chat_id": 0}
    outcome2 = worker_chat_lane.stop_direct_chat_turn("beefcafe", record_before)
    assert outcome2 == worker_chat_lane.DIRECT_TURN_STOP_GONE
    assert _mailbox_kinds(tmp_path, "beefcafe") == []
    assert toasts == []
    assert threading.current_thread() is threading.main_thread()


def test_wrap_up_on_a_turn_that_ended_under_its_lock_arms_nothing(tmp_path, monkeypatch):
    """Audit finding: the graceful episode must arm through the same atomic
    seam as the immediate stop. A completion that took the turn's admission
    lock first leaves no control and no toast; the episode reports "not
    armed" so custody settles the intent against the stored terminal."""
    queue = _isolate_queue(monkeypatch, tmp_path)
    agent = _live_chat_agent(monkeypatch)
    write_task_result(tmp_path, TURN_ID, "running", chat_id=0, description="modify yourself")
    _write_snapshot(tmp_path, running_ids=())
    monkeypatch.setattr(queue, "FINALIZATION_GRACE_SEC", 60, raising=False)
    from supervisor import workers
    from supervisor.owner_stop import begin_graceful_stop

    monkeypatch.setattr("supervisor.owner_stop.begin_graceful_stop", lambda task_id: None)
    with _client(tmp_path) as client:
        cancel = client.post(f"/api/tasks/{TURN_ID}/cancel", json={"stop_policy": "finalize_then_cancel"})
    assert cancel.status_code == 202, cancel.text
    toasts = []
    monkeypatch.setattr(workers, "get_event_q", lambda: type("Q", (), {"put": lambda self, evt: toasts.append(evt)})())
    real_reader = workers.direct_chat_turn
    reads = {"n": 0}

    def _ends_before_the_locked_arm(task_id=""):
        # The episode's first read still sees the turn; the completion then
        # takes the admission lock and ends it before the arm re-reads.
        reads["n"] += 1
        record = real_reader(task_id)
        if reads["n"] == 1:
            with agent._owner_message_admission_lock:
                write_task_result(tmp_path, TURN_ID, "completed", chat_id=0, description="modify yourself")
                agent._busy = False
        return record

    monkeypatch.setattr(workers, "direct_chat_turn", _ends_before_the_locked_arm)
    begin_graceful_stop(TURN_ID)
    assert _mailbox_kinds(tmp_path) == []
    assert toasts == []
    assert load_task_result(tmp_path, TURN_ID)["status"] == "completed"


# --- the turn ended, its PAID post-task synthesis is still billing (G18) -------

def _inflight_synthesis(monkeypatch, tmp_path, task_id=TURN_ID):
    """The real non-blocking post-task lane on its daemon thread, stage 1 held
    open behind an event: exactly the state ``emit_task_results`` leaves behind
    after the turn's caller returned and agent.py ended the turn's liveness."""
    import threading

    import ouroboros.agent_task_pipeline as pipeline
    import ouroboros.llm as llm_mod
    import ouroboros.post_task_evolution as pte

    env = SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path / "repo", drive_path=lambda rel: tmp_path / rel)
    for rel in ("logs", "memory", "repo"):
        (tmp_path / rel).mkdir(exist_ok=True)
    task = {"id": task_id, "type": "task", "chat_id": 0, "_is_direct_chat": True, "text": "modify yourself"}
    arrived, release = threading.Event(), threading.Event()
    calls = []

    def _stage(name):
        def _f(*a, **k):
            calls.append(name)
            # The first paid stage held open (the fallback draft since the scratchpad pass is retired, #918).
            if name == "memory_fallback_draft":
                arrived.set()
                assert release.wait(30), "stage gate never released"
            return None
        return _f

    monkeypatch.setattr(llm_mod, "LLMClient", lambda *a, **k: object())
    for name, attr in (("memory_fallback_draft", "_run_memory_fallback_draft"),
                       ("facts", "_record_task_facts")):
        monkeypatch.setattr(pipeline, attr, _stage(name))
    monkeypatch.setattr(pte, "maybe_promote", _stage("promotion"))
    spawned = []
    _real_thread = threading.Thread

    class CapturingThread(_real_thread):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            spawned.append(self)

    monkeypatch.setattr(pipeline.threading, "Thread", CapturingThread)
    pipeline._run_post_task_processing_async(
        env, task, {"rounds": 3, "cost": 0.01}, {"tool_calls": [], "reasoning_notes": []}, tmp_path / "logs")
    assert arrived.wait(30), "the synthesis never reached its first paid stage"
    return SimpleNamespace(thread=spawned[0], release=release, calls=calls)


def test_live_ownership_holds_through_the_inflight_synthesis_and_ends_with_its_checkpoint(tmp_path, monkeypatch):
    """``task_has_live_ownership`` answers True while the pipeline holds the
    turn's in-flight key (the turn itself is gone: no busy agent, no queue
    row) and False once the terminal checkpoint is stored and the key dropped."""
    queue = _isolate_queue(monkeypatch, tmp_path)
    write_task_result(tmp_path, TURN_ID, "completed", chat_id=0, description="modify yourself")
    assert queue.task_has_live_ownership(TURN_ID) is False
    synthesis = _inflight_synthesis(monkeypatch, tmp_path)
    try:
        assert queue.task_has_live_ownership(TURN_ID) is True
    finally:
        synthesis.release.set()
        synthesis.thread.join(30)
    assert not synthesis.thread.is_alive()
    assert queue.task_has_live_ownership(TURN_ID) is False
    checkpoint = load_task_result(tmp_path, TURN_ID)["root_phase_checkpoint"]
    assert checkpoint["post_task_synthesis"] == "completed", checkpoint


def test_stop_now_during_the_inflight_synthesis_is_accepted_and_stops_the_remaining_paid_stages(tmp_path, monkeypatch):
    """The audit-point-4 class, end to end over the UI's endpoint: the turn's
    answer has landed and only its paid synthesis is running. Stop-now is
    ACCEPTED (typed 202 pending, the durable immediate intent minted and
    left open by custody — never 404), the pipeline's per-stage gate then
    skips every remaining paid stage and discloses them; the next stop after
    the checkpoint settled answers the honest 404 with the intent drained."""
    from ouroboros.cancel_intents import INTENT_REQUESTED, active_intent

    _isolate_queue(monkeypatch, tmp_path)
    agent = _live_chat_agent(monkeypatch)
    agent._busy = False                                    # the turn's caller returned
    agent._accepting_owner_messages = False
    write_task_result(tmp_path, TURN_ID, "completed", chat_id=0, description="modify yourself")
    _write_snapshot(tmp_path, running_ids=())
    synthesis = _inflight_synthesis(monkeypatch, tmp_path)
    try:
        with _client(tmp_path) as client:
            first = client.post(f"/api/tasks/{TURN_ID}/cancel", json={"stop_policy": "immediate"})
            assert first.status_code == 202, first.text
            assert first.json()["cancel_state"] == "pending", first.text
            intent = active_intent(tmp_path, TURN_ID) or {}
            assert intent.get("state") == INTENT_REQUESTED, intent
            assert "post-task synthesis" in str(intent.get("last_error") or ""), intent
            assert _mailbox_kinds(tmp_path) == []          # no control for a loop that is gone
            synthesis.release.set()
            synthesis.thread.join(30)
            assert not synthesis.thread.is_alive()
            from supervisor.active_activity import get_direct_activity_registry
            get_direct_activity_registry().unregister(TURN_ID)  # its runner has released custody
            second = client.post(f"/api/tasks/{TURN_ID}/cancel", json={"stop_policy": "immediate"})
    finally:
        synthesis.release.set()
    assert second.status_code == 404, second.text
    assert synthesis.calls == ["facts", "memory_fallback_draft"], synthesis.calls
    stored = load_task_result(tmp_path, TURN_ID)
    assert stored["status"] == "completed"
    checkpoint = stored["root_phase_checkpoint"]
    assert checkpoint["post_task_synthesis"] == "degraded", checkpoint
    assert checkpoint["post_task_stop_reason"] == (
        "owner_stopped:skipped=promotion"), checkpoint
    assert not active_intent(tmp_path, TURN_ID)


def test_cascade_stop_now_during_the_inflight_synthesis_keeps_the_intent_open_and_stops_the_remaining_paid_stages(tmp_path, monkeypatch):
    """The UI's Stop sends ``cascade:true`` (task_control_menu.js), so the
    audit-point-4 state must hold over the CASCADE path too: the turn's answer
    landed (stored ``completed``, no queue row, no busy agent) and only its paid
    synthesis is running. The cascade's PHYSICAL postcondition must see the
    in-flight synthesis as live — the answer is the typed 202 pending, the
    cascade-scope immediate intent stays OPEN for the
    pipeline's per-stage gate, and the remaining paid stages are skipped.
    (rc.15 review MAJOR 1: the postcondition re-judged custody's refusal
    against the stored ``completed`` alone, settled the intent and answered
    ok:true while the next stage kept billing.) The next cascade stop after
    the checkpoint settled is the already-down replay: it drains the intent."""
    from ouroboros.cancel_intents import INTENT_REQUESTED, SCOPE_CASCADE, active_intent

    _isolate_queue(monkeypatch, tmp_path)
    agent = _live_chat_agent(monkeypatch)
    agent._busy = False                                    # the turn's caller returned
    agent._accepting_owner_messages = False
    write_task_result(tmp_path, TURN_ID, "completed", chat_id=0, description="modify yourself")
    _write_snapshot(tmp_path, running_ids=())
    synthesis = _inflight_synthesis(monkeypatch, tmp_path)
    body = {"cascade": True, "stop_policy": "immediate"}
    try:
        with _client(tmp_path) as client:
            first = client.post(f"/api/tasks/{TURN_ID}/cancel", json=body)
            assert first.status_code == 202, first.text
            assert first.json()["cancel_state"] == "pending", first.text
            intent = active_intent(tmp_path, TURN_ID) or {}
            assert intent.get("state") == INTENT_REQUESTED, intent
            assert intent.get("scope") == SCOPE_CASCADE, intent
            assert "post-task synthesis" in str(intent.get("last_error") or ""), intent
            assert _mailbox_kinds(tmp_path) == []          # no control for a loop that is gone
            assert synthesis.calls == ["facts", "memory_fallback_draft"], synthesis.calls
            synthesis.release.set()
            synthesis.thread.join(30)
            assert not synthesis.thread.is_alive()
            assert synthesis.calls == ["facts", "memory_fallback_draft"], synthesis.calls
            second = client.post(f"/api/tasks/{TURN_ID}/cancel", json=body)
    finally:
        synthesis.release.set()
    assert second.status_code == 200 and second.json().get("cascade") is True, second.text
    stored = load_task_result(tmp_path, TURN_ID)
    assert stored["status"] == "completed"
    checkpoint = stored["root_phase_checkpoint"]
    assert checkpoint["post_task_synthesis"] == "degraded", checkpoint
    assert checkpoint["post_task_stop_reason"] == (
        "owner_stopped:skipped=promotion"), checkpoint
    assert not active_intent(tmp_path, TURN_ID)


def _windows_shell_processes() -> list:
    """Windows only, for the ``sh`` stimulus's failure text: every shell and sleep alive, whatever their parent chain."""
    if os.name != "nt":
        return []
    import psutil

    return sorted((process.info["pid"], process.info["ppid"], process.info["name"])
                  for process in psutil.process_iter(["pid", "ppid", "name"])
                  if process.info["name"] in {"sh.exe", "bash.exe", "sleep.exe"})


@pytest.mark.parametrize("stimulus", ["native tree", "sh"])
def test_stop_now_ends_a_command_the_direct_turn_is_running_through_its_open_intent(tmp_path, monkeypatch, stimulus):
    """R4: the direct turn's Stop control is drained only at a round boundary, so a command the turn was running
    kept its whole wait. The real public Stop now leaves the intent open for a turn still inside a step (202); the
    turn's own command wait reads it, kills the command's process group within a poll and keeps the output so far.
    Its boundary then ends the turn as before (the control stays in the mailbox).

    ``native tree``: two interpreters on every host, the root waiting on a child that holds the same pipes, so only
    the whole group's (Windows: tree's) kill closes them before the 5 s output bound. It says nothing about a shell.
    ``sh``: the original stimulus. UNRESOLVED on Windows, not fixed by the other case: a Git-for-Windows ``sh`` tree
    kept the pipes past Stop now's ``taskkill /F /T`` (CI 41634598146, job 125912568384: 5.2 s and 5.3 s, its reader
    threads leaked), cause not established natively. Its failure there names the shells still alive."""
    import sys
    import threading
    import time

    import ouroboros.config as config
    from ouroboros.cancel_intents import active_intent
    from ouroboros.model_wait import task_model_wait_scope
    from ouroboros.tools.shell import _run_shell

    _isolate_queue(monkeypatch, tmp_path)
    _live_chat_agent(monkeypatch)
    write_task_result(tmp_path, TURN_ID, "running", chat_id=0, description="modify yourself")
    _write_snapshot(tmp_path, running_ids=())
    monkeypatch.setattr(config, "get_direct_turn_stop_wait_sec", lambda: 0.5)
    work = tmp_path / "work"
    work.mkdir()
    ran = {}
    ready = work / "tree.ready"
    child = f"import pathlib, time; pathlib.Path({str(ready)!r}).touch(); time.sleep(25)"
    command = ["sh", "-c", "echo started; sleep 25; echo finished"] if stimulus == "sh" else [
        sys.executable, "-c", f"import subprocess, sys; print('started', flush=True); subprocess.run("
        f"[sys.executable, '-c', {child!r}], stdout=sys.stdout, stderr=sys.stderr); print('finished', flush=True)"]

    def turn_runs_a_command():
        task = {"id": TURN_ID, "type": "task", "_is_direct_chat": True, "chat_id": 0, "_attempt": 1}
        with task_model_wait_scope(task=task, drive_root=tmp_path, event_queue=None, worker_slot_held=False) as owner:
            ctx = SimpleNamespace(repo_dir=work, drive_root=tmp_path, drive_logs=lambda: tmp_path, task_id=TURN_ID,
                                  model_wait_context=owner)
            ran["started"] = time.monotonic()
            ran["text"] = _run_shell(ctx, command, timeout_sec=60)
            ran["ended"] = time.monotonic()

    turn = threading.Thread(target=turn_runs_a_command, name="direct-turn-command", daemon=True)
    turn.start()
    time.sleep(1.5)  # the command is inside its wait
    ready_by = time.monotonic() + 120  # an interpreter's start on a loaded host, not the bound under test
    while stimulus != "sh" and not ready.exists():
        assert turn.is_alive() and time.monotonic() < ready_by, ran
        time.sleep(0.02)
    shells = _windows_shell_processes()
    with _client(tmp_path) as client:
        pressed = time.monotonic()
        cancel = client.post(f"/api/tasks/{TURN_ID}/cancel", json={"stop_policy": "immediate"})
    turn.join(40)

    assert not turn.is_alive()
    assert cancel.status_code == 202 and cancel.json()["cancel_state"] == "pending", cancel.text
    assert ran["ended"] - pressed < 5, (f"the command ended {ran['ended'] - pressed:.1f}s after Stop now; "
                                        f"shells before it {shells}, after {_windows_shell_processes()}")
    assert "started" in ran["text"] and "finished" not in ran["text"]
    assert "finalize_now" in _mailbox_kinds(tmp_path) and active_intent(tmp_path, TURN_ID)
