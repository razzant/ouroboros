"""#737: host acceptance closes new starts before the requester finishes."""
from __future__ import annotations

import contextlib
import copy
import json
import queue as bus
import threading
import time
from types import SimpleNamespace

import pytest

from tests._budget_pause_exact_helpers import _install_queue



@pytest.fixture
def runtime(tmp_path, monkeypatch):
    import server
    from ouroboros import server_restart
    from ouroboros.task_results import write_task_result
    from ouroboros.tools import control_runtime
    from supervisor import workspace_preparation

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(workspace_preparation, "_CURRENT", [None])
    monkeypatch.setattr(server, "_pending_restart", {})
    if hasattr(server_restart, "_AGENT_RESTART"):
        monkeypatch.setattr(server_restart, "_AGENT_RESTART", {})
        monkeypatch.setattr(server_restart, "_AGENT_RESTART_REPLY", {})
    monkeypatch.setattr(server_restart, "_restart_requested", threading.Event())
    monkeypatch.setattr(control_runtime, "run_cmd", lambda *a, **k: "a" * 40)
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **k: 10.0)
    monkeypatch.setattr(queue, "prepare_root_billing", lambda task: None)
    monkeypatch.setattr(workers, "repo_writer_admission_closed", lambda: "")
    monkeypatch.setattr(workers, "repo_writer_task_allowed", lambda task: True)
    task = {"id": "requester", "root_task_id": "requester", "type": "task", "_attempt": 1}
    workers.RUNNING["requester"] = {"task": task, "attempt": 1, "last_heartbeat_at": time.time()}
    write_task_result(tmp_path, "requester", "running", task_attempt=1)
    events = bus.Queue()
    ctx = SimpleNamespace(repo_dir=tmp_path, drive_root=tmp_path, budget_drive_root=tmp_path,
                          task_id="requester", task_attempt=1, current_task_type="task",
                          task_metadata={}, pending_events=[], event_queue=events)
    host = SimpleNamespace(DRIVE_ROOT=tmp_path, REPO_DIR=tmp_path, RUNNING=workers.RUNNING, PENDING=workers.PENDING,
                           load_state=lambda: {}, persist_queue_snapshot=queue.persist_queue_snapshot)
    return SimpleNamespace(server=server, restart=server_restart, queue=queue, workers=workers,
                           state=state, ctx=ctx, host=host, events=events, root=tmp_path)


def accept(runtime):
    replies, done, thread = request(runtime)
    event = runtime.events.get(timeout=5)
    from ouroboros.server_liveness import drain_worker_events

    runtime.events.put(event)
    drain_worker_events(runtime.events, runtime.host, [time.monotonic(), {}, 0, None],
                        on_restart=runtime.server._handle_restart_in_supervisor)
    assert done.wait(5)
    thread.join(5)
    assert replies[0].startswith("Restart requested."), replies
    return event


def enqueue(runtime, tid, **fields):
    task = runtime.queue.enqueue_with_admission_receipt({"id": tid, "type": "task", "chat_id": 0,
        "text": tid, "root_task_id": tid, **fields})
    assert not task.get("_admission_blocked"), task
    return task


def worker(runtime, monkeypatch):
    from tests.worker_pool_support import affirm_ready

    def forbid_signal(*args, **kwargs):
        pytest.fail("fixture workers must never reach physical process termination")

    monkeypatch.setattr("supervisor.worker_pool_lifecycle.kill_worker_tree", forbid_signal)
    monkeypatch.setattr(runtime.workers, "kill_worker_tree", forbid_signal)
    delivered = []
    slot = affirm_ready(SimpleNamespace(wid=0, busy_task_id=None,
        in_q=SimpleNamespace(put=lambda task: delivered.append(copy.deepcopy(task)))))
    monkeypatch.setattr(runtime.workers, "WORKERS", {0: slot})
    monkeypatch.setenv("OUROBOROS_MAX_WORKERS", str(1))
    return slot, delivered


def request(runtime):
    from ouroboros.tools.control_runtime import _request_restart

    replies = []
    done = threading.Event()

    def call():
        try:
            replies.append(_request_restart(runtime.ctx, "finish first"))
        finally:
            done.set()

    thread = threading.Thread(target=call)
    thread.start()
    return replies, done, thread


def test_tool_waits_for_host_acceptance_before_reporting_success(runtime):
    replies, done, thread = request(runtime)
    try:
        event = runtime.events.get(timeout=2)
        assert event["type"] == "restart_request" and event["phase"] == "intent"
        assert not done.is_set(), "emitting an event is not the host's acceptance"
        runtime.server._handle_restart_in_supervisor(event, runtime.host)
        assert done.wait(5)
        assert replies[0].startswith("Restart requested."), replies
        assert not runtime.server._pending_restart, "requester finalization still owns the drain clock"
    finally:
        thread.join(10)
        assert not thread.is_alive()


def test_new_root_is_durable_and_held_while_child_and_mail_work(runtime, monkeypatch):
    from ouroboros.owner_mailbox import mailbox_holds
    from supervisor import worker_chat_lane

    accept(runtime)
    _, delivered = worker(runtime, monkeypatch)
    new = enqueue(runtime, "new-root")
    child = enqueue(runtime, "child", parent_task_id="requester", root_task_id="requester",
                    delegation_role="subagent", depth=1)
    assert runtime.restart.agent_restart_holds(new)
    assert not runtime.restart.agent_restart_holds(child)
    for task in ({**new, "parent_task_id": "requester"},
                 {**child, "root_task_id": "unrelated"}, {**child, "parent_task_id": "invented"}):
        assert runtime.restart.agent_restart_holds(task), "a parent label does not establish existing work"
    snapshot = json.loads(runtime.queue.QUEUE_SNAPSHOT_PATH.read_text())
    assert new["id"] in {row["id"] for row in snapshot["pending"]}
    model_calls = []
    monkeypatch.setattr(runtime.workers, "_get_chat_agent", lambda: model_calls.append(True))
    assert worker_chat_lane.handle_wake_direct(7, "new wake", {})["reason"] == "restart_pending"
    assert model_calls == []

    # Real mailbox delivery remains independent of the new-start gate.
    from ouroboros.owner_mailbox import write_owner_message
    assert write_owner_message(runtime.root, "Finish the current part", "requester", msg_id="owner-control")
    assert mailbox_holds(runtime.root, "requester", "owner-control")
    runtime.workers.assign_tasks()
    assert [task["id"] for task in delivered] == [child["id"]]
    assert new["id"] in {task["id"] for task in runtime.queue.PENDING}


def test_owner_turn_admitted_while_awaiting_keeps_its_child_through_the_ack(runtime, monkeypatch):
    """A turn the owner door admits before the ACK may finish before it: the ACK merges, never replaces, the
    request's started work, so that turn's queued subagent still passes while an unrelated root waits."""
    from supervisor import message_bus, worker_chat_lane as chat
    from tests.conversation_carrier_support import install_lane_spare, lane_rows

    monkeypatch.setattr(runtime.workers, "_get_chat_agent", lambda: pytest.fail("the server constructed an agent"))
    monkeypatch.setattr(runtime.workers, "send_with_budget", lambda *a, **k: None)
    monkeypatch.setattr(message_bus, "get_bridge", lambda: SimpleNamespace(send_chat_action=lambda *a, **k: None))
    install_lane_spare(runtime.workers)
    runtime.restart._AGENT_RESTART.update(request_id="r-awaiting", task_id="requester", task_attempt=1,
                                          status="awaiting", started={})
    chat.handle_chat_direct(7, "Main while awaiting")
    [main] = lane_rows(runtime.workers)
    assert runtime.restart._AGENT_RESTART["started"] == {main: main}
    runtime.workers.RUNNING.pop(main)  # it finished before the ACK
    assert runtime.restart._accept_agent_restart(runtime.host)
    child = enqueue(runtime, "late-child", parent_task_id=main, root_task_id=main, delegation_role="subagent", depth=1)
    assert not runtime.restart.agent_restart_holds(child)
    assert runtime.restart.agent_restart_holds(enqueue(runtime, "unrelated-root"))


def test_main_saved_during_the_drain_returns_once_after_the_restart(runtime, monkeypatch):
    """Only the physical drain saves an owner turn: its requester finished and the restart waits only for live work.
    The saved turn keeps its words and image, starts nothing now, and returns once under the restart's ACK."""
    from ouroboros import agent_task_pipeline as pipeline
    from supervisor.worker_chat_lane import handle_chat_direct
    from tests.test_restart_retention import _pool_events
    from tests.test_restart_saved_work import _ack, _stop_and_boot

    accept(runtime)
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *a, **k: None)
    final_events = []
    pipeline.emit_task_results(SimpleNamespace(drive_root=runtime.root, repo_dir=runtime.root), None, None,
        final_events, {**runtime.workers.RUNNING["requester"]["task"], "chat_id": 0, "text": "A"},
        "Finished A", {"rounds": 1}, {"tool_calls": [], "reasoning_notes": []}, 0, runtime.root / "logs", ctx=runtime.ctx)
    ready = final_events[-1]
    runtime.server._handle_restart_in_supervisor(ready, runtime.host)  # the requester row is still live: the drain opens
    assert runtime.restart.agent_restart_draining() and runtime.server._pending_restart
    notices = []
    monkeypatch.setattr(runtime.workers, "_get_chat_agent", lambda: pytest.fail("a drain-time turn is saved"))
    monkeypatch.setattr(runtime.workers, "send_with_budget", lambda *a, **k: notices.append(a[1]))
    handle_chat_direct(7, "Main after Restart", image_data=("cGhvdG8=", "image/png"))
    queued = runtime.queue.PENDING[-1]
    assert queued["text"] == "Main after Restart" and queued.get("image_source_ref") and "image_base64" not in queued
    assert notices[-1] == "Saved for execution after Restart."
    runtime.workers.RUNNING.pop("requester")  # the task_done half of a bounded event batch

    exits, kills = [], []
    monkeypatch.setattr(runtime.server, "_safe_restart_serialized", lambda *a, **k: (True, ""))
    monkeypatch.setattr(runtime.server, "_begin_task_teardown", lambda **k: ("cancelled", "restart"))
    monkeypatch.setattr(runtime.server, "_managed_update_pending_kwargs", lambda: {})
    monkeypatch.setattr(runtime.server, "_request_restart_exit", lambda: exits.append(True))
    runtime.host.safe_restart = lambda **k: (True, "")
    runtime.host.update_state = lambda f: f({})
    runtime.host.kill_workers = lambda **k: kills.append(k)
    runtime.server._check_pending_restart_drain(runtime.host)  # no live work is left: the restart performs
    assert exits == [True] and kills[0]["preserve_pending"] is True
    _ack(runtime.root, runtime.server._planned_delegate_restart_transaction_id)
    monkeypatch.setattr(runtime.workers, "WORKERS", {})
    _pool_events(runtime.workers, monkeypatch)
    runtime.restart._AGENT_RESTART.clear()
    runtime.queue.RETURNS_NAMED.clear()
    _stop_and_boot(runtime.queue, runtime.workers)
    _, returned_calls = worker(runtime, monkeypatch)
    assert [row["id"] for row in runtime.queue.PENDING] == [queued["id"]]
    from ouroboros.task_results import load_task_result

    card = load_task_result(runtime.root, queued["id"], strict=True)  # its whole first card, before the slot takes it
    assert (card["status"], card["host_admission"]["status"], card["description"], card["type"]) == (
        "scheduled", "accepted", "Main after Restart", queued["type"])
    assert returned_calls == []
    runtime.workers.assign_tasks()
    assert [row["id"] for row in returned_calls] == [queued["id"]]
    assert returned_calls[0]["image_source_ref"] == queued["image_source_ref"]
    assert returned_calls[0]["text"] == "Main after Restart"


def test_completion_event_gap_keeps_pending_work_then_returns_it_once(runtime, monkeypatch):
    from ouroboros import agent_task_pipeline as pipeline
    from tests.test_restart_retention import _pool_events
    from tests.test_restart_saved_work import _ack, _stop_and_boot

    accept(runtime)
    queued = enqueue(runtime, "later")
    _, delivered = worker(runtime, monkeypatch)
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *a, **k: None)
    final_events = []
    pipeline.emit_task_results(SimpleNamespace(drive_root=runtime.root, repo_dir=runtime.root), None, None,
        final_events, {**runtime.workers.RUNNING["requester"]["task"], "chat_id": 0, "text": "A"},
        "Finished A", {"rounds": 1}, {"tool_calls": [], "reasoning_notes": []}, 0, runtime.root / "logs", ctx=runtime.ctx)
    ready = final_events[-1]
    assert ready["type"] == "restart_request" and ready["phase"] == "ready"
    assert ready["request_id"] == runtime.ctx.pending_restart_request["request_id"]
    assert [event["type"] for event in final_events].index("task_done") < len(final_events) - 1
    runtime.workers.RUNNING.pop("requester")  # the task_done half of a bounded event batch
    runtime.server._check_pending_restart_drain(runtime.host)
    runtime.workers.assign_tasks()
    assert delivered == [] and queued in runtime.queue.PENDING

    # Production performer through return preparation; physical stop/checkout are stand-ins.
    exits = []
    monkeypatch.setattr(runtime.server, "_safe_restart_serialized", lambda *a, **k: (True, ""))
    monkeypatch.setattr(runtime.server, "_begin_task_teardown", lambda **k: ("cancelled", "restart"))
    monkeypatch.setattr(runtime.server, "_managed_update_pending_kwargs", lambda: {})
    monkeypatch.setattr(runtime.server, "_request_restart_exit", lambda: exits.append(True))
    runtime.host.safe_restart = lambda **k: (True, "")
    runtime.host.update_state = lambda f: f({})
    kills = []
    runtime.host.kill_workers = lambda **k: kills.append(k)
    runtime.server._handle_restart_in_supervisor(ready, runtime.host)
    assert exits == [True] and kills[0]["preserve_pending"] is True
    transaction = runtime.server._planned_delegate_restart_transaction_id
    assert transaction, "a queue-only return needs the same acknowledged transaction"
    _ack(runtime.root, transaction)
    monkeypatch.setattr(runtime.workers, "WORKERS", {})  # no physical workers in this fixture
    _pool_events(runtime.workers, monkeypatch)
    runtime.restart._AGENT_RESTART.clear()  # a new process starts without the old admission intent
    runtime.queue.RETURNS_NAMED.clear()
    _stop_and_boot(runtime.queue, runtime.workers)
    _, returned_calls = worker(runtime, monkeypatch)
    assert [row["id"] for row in runtime.queue.PENDING] == [queued["id"]]
    runtime.workers.assign_tasks()
    assert [row["id"] for row in returned_calls] == [queued["id"]]
    assert runtime.queue.PENDING == []
    assert runtime.queue.restore_pending_from_snapshot() == 0


@pytest.mark.parametrize("status", ["failed", "cancelled", "missing"])
def test_only_known_requester_failure_releases_own_hold(runtime, monkeypatch, status):
    from ouroboros.task_results import write_task_result

    intent = accept(runtime)
    enqueue(runtime, "later")
    if status != "missing":
        write_task_result(runtime.root, "requester", status, task_attempt=1)
    else:
        monkeypatch.setattr("ouroboros.task_results.load_task_result", lambda *a, **k: None)
    runtime.queue.RETURNS_NAMED["door"] = "managed_update"
    runtime.server._pending_restart.update(request_id="another-door", deadline=time.time() + 60)
    # Do not execute any physical stop during this fault case.
    monkeypatch.setattr(runtime.server, "_perform_supervisor_restart", lambda *a, **k: None)
    runtime.server._check_pending_restart_drain(runtime.host)
    assert runtime.restart.agent_restart_pending() is (status not in {"failed", "cancelled"})
    assert runtime.queue.RETURNS_NAMED == {"door": "managed_update"}
    assert runtime.server._pending_restart.get("request_id") == "another-door"
    if status in {"failed", "cancelled"}:
        runtime.server._handle_restart_in_supervisor({**intent, "phase": "ready"}, runtime.host)
        assert not runtime.restart.agent_restart_pending()


def test_lost_ack_is_explicit_and_retry_does_not_emit_again(runtime, monkeypatch):
    from ouroboros.tools import control_events, control_runtime

    monkeypatch.setattr(control_events, "_PROMOTE_CONFIRM_TIMEOUT_SEC", 0)
    first = control_runtime._request_restart(runtime.ctx, "finish first")
    assert first.startswith("RESTART_UNCONFIRMED:")
    event = runtime.events.get_nowait()
    runtime.server._handle_restart_in_supervisor(event, runtime.host)
    second = control_runtime._request_restart(runtime.ctx, "finish first")
    assert second.startswith("Restart requested.")
    assert runtime.events.empty() and not runtime.ctx.pending_events
    runtime.restart.release_agent_restart("foreign-id", "refused")
    assert runtime.restart.agent_restart_pending()


@pytest.mark.parametrize("fault", ["closed", "save_failed"])
def test_late_or_unconfirmed_intake_promises_no_execution(runtime, monkeypatch, fault):
    from supervisor import worker_chat_lane

    accept(runtime)
    calls, notices = [], []
    monkeypatch.setattr(runtime.workers, "_get_chat_agent", lambda: calls.append(True))
    monkeypatch.setattr(runtime.workers, "send_with_budget", lambda *a, **k: notices.append(a[1]))
    if fault == "closed":
        runtime.queue.name_queue_returns(runtime.queue.PENDING, "planned_restart")
    else:
        monkeypatch.setattr(runtime.queue, "publish_queue_snapshot", lambda **k: False)
        monkeypatch.setattr(runtime.restart, "agent_restart_draining", lambda: True)  # only the drain saves Main
    result = runtime.queue.enqueue_task({"id": "late", "type": "task", "text": "late", "chat_id": 0})
    assert result.get("_admission_blocked") == ("restart_intake_closed" if fault == "closed" else "restart_admission_unconfirmed")
    worker_chat_lane.handle_chat_direct(7, "late Main")
    assert not calls
    # A refused turn says so; one whose withdrawal no publication confirmed says its saving is unknown (#2799): a saved
    # copy may hold it, so its row stays queued under its admission's hold with its id, which the words name (Telegram
    # shows no details), and nothing dispatches it.
    if fault == "closed":
        assert not runtime.queue.PENDING and notices and "not accepted" in notices[-1]
        return
    from supervisor import dispatch_choice, task_admission

    [kept] = runtime.queue.PENDING
    assert kept["text"] == "late Main" and kept.get(task_admission.ADMISSION_RECEIPT_HOLD)
    assert dispatch_choice.choose(runtime.queue, 10) == []
    assert notices[-1] == f"Could not confirm that this turn was saved for after Restart (task {kept['id']})."


@pytest.mark.parametrize("fault", ["none", "unsaved", "save_raised", "removal_unconfirmed", "removal_raised", "taken", "custody",
                                   "unreadable"])
def test_durable_host_admission_answers_only_for_its_own_row(runtime, monkeypatch, fault):
    """#2799: a durable host admission publishes its row with Q free (a neighbour reads the queue meanwhile and finds
    the row held from dispatch), then writes its receipt. A True publication counts only while the row still queues
    under its own hold, outside a stop's terminal custody; the answer is admitted, refused (never admitted: its card
    read absent and a publication confirmed the withdrawal) or unknown with its id kept. An unknown receipt, or a
    withdrawal no publication confirmed (one whose publication raised included), keeps the row queued under its hold,
    as a saved copy would boot: no dispatch is granted on it, and no control seeds a card in place of its receipt. Only
    a receipt it wrote is read again later, and an absent card read then leaves it held."""
    from ouroboros.task_results import load_task_result
    from supervisor import dispatch_choice, task_admission

    q, real, seen, withdrawing = runtime.queue, runtime.queue.publish_queue_snapshot, [], []
    failing = {"unsaved": {"agent_restart_admission"}, "removal_raised": {"agent_restart_admission"},
               "removal_unconfirmed": {"agent_restart_admission", "agent_restart_admission_unconfirmed"}}

    def neighbour():
        with q._queue_lock:
            seen.append([bool(row.get(task_admission.ADMISSION_RECEIPT_HOLD))
                         for row in q.PENDING if row["id"] == "host"])

    def publish(reason=""):
        reader = threading.Thread(target=neighbour)
        reader.start()
        reader.join(5)
        assert not reader.is_alive(), "the barrier ran under Q"
        if fault == "taken" and reason == "agent_restart_admission":
            with q._queue_lock:
                q.PENDING.clear()  # a Stop took the row meanwhile
        if fault == "custody" and reason == "agent_restart_admission":
            with q._queue_lock:  # a stop's terminal custody took a copy of the row meanwhile
                q.PENDING[:] = [runtime.workers._make_terminalization_retry_task(
                    row, row["id"], reason="stopped", status="cancelled", trigger="stop") for row in q.PENDING]
        if fault == "save_raised" and reason == "agent_restart_admission":
            raise OSError("initial publication did not return")
        if fault == "removal_raised" and reason == "agent_restart_admission_unconfirmed":
            withdrawing.append(dict(q.WITHDRAWING))  # its withdrawal is decided outside the queue meanwhile
            raise TypeError("the capture could not be encoded")  # before the publication's own answer
        return False if reason in failing.get(fault, ()) else real(reason=reason)

    monkeypatch.setattr(q, "publish_queue_snapshot", publish)
    if fault == "unreadable":
        lost, write, load = [], task_admission.write_task_result, task_admission.load_task_result

        def write_lost(root, tid, *args, **kwargs):
            if kwargs.get("host_admission"):
                lost.append(tid)
                raise OSError("receipt write lost")
            return write(root, tid, *args, **kwargs)

        def load_lost(root, tid, *args, **kwargs):
            if tid in lost:
                raise OSError("receipt unreadable")
            return load(root, tid, *args, **kwargs)

        monkeypatch.setattr(task_admission, "write_task_result", write_lost)
        monkeypatch.setattr(task_admission, "load_task_result", load_lost)
    answer = q.enqueue_with_admission_receipt({"id": "host", "type": "task", "chat_id": 0, "text": "host",
                                               "root_task_id": "host"}, durable=True)
    assert seen[0] == [True], "the neighbour read the queue during the barrier and found the row held"
    path = q.QUEUE_SNAPSHOT_PATH
    saved = {row["id"] for row in json.loads(path.read_text())["pending"]} if path.exists() else set()
    queued = [row for row in q.PENDING if row["id"] == "host"]
    stored = load_task_result(runtime.root, "host") or {}
    assert task_admission.ADMISSION_RECEIPT_HOLD not in answer
    assert [row["id"] for row in dispatch_choice.choose(q, 10)] == (["host"] if fault == "none" else [])
    if fault == "none":
        assert not answer.get("_admission_blocked") and not answer.get("_admission_uncertain"), answer
        assert queued and "host" in saved and stored["host_admission"]["status"] == "accepted"
        assert task_admission.ADMISSION_RECEIPT_HOLD not in queued[0], "the hold ends with the call"
        # Its receipt is the row's whole first card: its input, kind, room and lineage (``initial_card``).
        assert (stored["type"], stored["chat_id"], stored["description"], stored["root_task_id"]) == (
            "task", 0, "host", "host")
    elif fault in ("unreadable", "removal_unconfirmed", "removal_raised"):  # neither admitted nor refused: still held
        assert answer.get("_admission_uncertain") and not answer.get("_admission_blocked"), answer
        assert queued and not stored and queued[0][task_admission.ADMISSION_RECEIPT_HOLD]
        assert ("host" in saved) is (fault == "unreadable")  # unconfirmed: a saved copy may hold it all the same
        with pytest.raises(ValueError):  # no control stands in for its receipt, and none is written
            q.ensure_control_task_result("host")
        assert load_task_result(runtime.root, "host") is None and queued[0][task_admission.ADMISSION_RECEIPT_HOLD]
        # Its withdrawal ended with the call; only a receipt it wrote is read again, and its absent card ends nothing.
        assert [list(entry) for entry in withdrawing] == ([["host"]] if fault == "removal_raised" else [])
        assert not q.WITHDRAWING and list(q.UNREAD_RECEIPTS.values()) == (["host"] if fault == "unreadable" else [])
        assert q.release_read_receipts() == [] and not q.UNREAD_RECEIPTS
        assert queued[0][task_admission.ADMISSION_RECEIPT_HOLD] and dispatch_choice.choose(q, 10) == []
    elif fault == "custody":  # that custody keeps its own record, never this receipt
        assert answer.get("_admission_blocked") == "admission_row_left_queue" and answer.get("_admission_uncertain")
        assert queued and queued[0]["_terminalization_retry"] and "host" in saved and not stored, answer
    else:
        assert answer.get("_admission_blocked") and not queued and not stored, answer
        assert bool(answer.get("_admission_never_admitted")) is (fault in ("unsaved", "save_raised")), answer
        assert bool(answer.get("_admission_uncertain")) is (fault not in ("unsaved", "save_raised")), answer
        assert "host" not in saved


@pytest.mark.parametrize("record", ["seed", "unmarked", "other_admission", "ended", "seed_unsaved"])
def test_a_durable_admission_completes_only_its_own_rows_seed(runtime, monkeypatch, record):
    """#2799: while a durable admission publishes outside Q, a control may seed its row's record
    (``ensure_control_task_result``); that seed carries this admission's token as pending, the exact proof of this
    attempt, and only it gains the accepted receipt, its own fields and status kept, once the publication is confirmed.
    Any other record under the id (one without that proof, another admission's confirmation, an ended task's), and the
    seed of an admission whose publication was not confirmed, stays as it is and is never read as absence or as a
    receipt: the row keeps its hold with its outcome unknown, nothing dispatches it, and no later control seeds it."""
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor import dispatch_choice, task_admission

    q, real, seen = runtime.queue, runtime.queue.publish_queue_snapshot, {}

    def publish(reason=""):
        landed = real(reason=reason)
        if reason == "agent_restart_admission":  # Q is free: a control or another writer reaches the id meanwhile
            if record in ("seed", "seed_unsaved"):
                q.ensure_control_task_result("host")
            else:
                write_task_result(runtime.root, "host", "completed" if record == "ended" else "scheduled", chat_id=0,
                                  result="another writer's record", **({"host_admission": {
                                      "token": "other", "status": "accepted"}} if record == "other_admission" else {}))
            seen.update(load_task_result(runtime.root, "host"))
            if record == "seed_unsaved":
                return False  # written, perhaps, but not confirmed: the row may or may not be saved
        return landed

    monkeypatch.setattr(q, "publish_queue_snapshot", publish)
    answer = q.enqueue_with_admission_receipt({"id": "host", "type": "task", "chat_id": 0, "text": "host",
                                               "root_task_id": "host"}, durable=True)
    stored, queued = load_task_result(runtime.root, "host"), [row for row in q.PENDING if row["id"] == "host"]
    saved = {row["id"] for row in json.loads(q.QUEUE_SNAPSHOT_PATH.read_text())["pending"]}
    assert queued and "host" in saved and task_admission.ADMISSION_RECEIPT_HOLD not in answer
    if record == "seed":
        assert seen["host_admission"]["status"] == "pending" and not answer.get("_admission_uncertain"), answer
        assert stored["host_admission"] == {**seen["host_admission"], "status": "accepted"}
        assert stored["status"] == "scheduled" and stored["result"] == "Task accepted and scheduled."
        assert all(stored[key] == value for key, value in seen.items() if key not in {"host_admission", "updated_at"})
        assert task_admission.ADMISSION_RECEIPT_HOLD not in queued[0], "the hold ends with the call"
        assert [row["id"] for row in dispatch_choice.choose(q, 10)] == ["host"]
    else:
        assert stored == seen, "the record another writer holds, or a seed never confirmed, is never rewritten"
        assert answer.get("_admission_uncertain") and not answer.get("_admission_blocked"), answer
        assert queued[0][task_admission.ADMISSION_RECEIPT_HOLD] and dispatch_choice.choose(q, 10) == []
        with pytest.raises(ValueError):  # its outcome left unknown: no control stands in for its receipt
            q.ensure_control_task_result("host")
        assert load_task_result(runtime.root, "host") == seen


@pytest.mark.parametrize("required", [True, False])
def test_an_admission_in_one_transaction_never_rewrites_a_record_under_its_id(runtime, required):
    """#2799: without a durable barrier the append and its receipt are one Q transaction, so a record already under the
    id is another writer's and stays as it is. A required receipt withdraws the row nobody observed as the id's
    duplicate (never admitted), not as a receipt that failed to persist; a receipt-less admission (an assisted update,
    which has its own durable fact) keeps its row as before."""
    from ouroboros.task_results import load_task_result, write_task_result

    q = runtime.queue
    write_task_result(runtime.root, "host", "scheduled", chat_id=0, result="another admission's record",
                      host_admission={"token": "other", "status": "accepted"})
    before = load_task_result(runtime.root, "host")
    answer = q.enqueue_with_admission_receipt({"id": "host", "type": "task", "chat_id": 0, "text": "host",
                                               "root_task_id": "host"}, receipt_required=required)
    queued = [row for row in q.PENDING if row["id"] == "host"]
    assert load_task_result(runtime.root, "host") == before and not answer.get("_admission_uncertain"), answer
    if required:
        assert (answer["_admission_blocked"], answer.get("_admission_never_admitted"), queued) == (
            "duplicate_task_id", True, [])
    else:
        assert not answer.get("_admission_blocked") and queued, answer


@pytest.mark.parametrize("fault", ["barrier", "receipt"])
def test_an_optional_receipt_keeps_the_former_synchronous_sequence(runtime, monkeypatch, fault):
    """#2799: the assisted update's resolver admits under its own Q with ``receipt_required=False`` and keeps the former
    sequence: ``enqueue_task``'s own durable barrier (a restart pending), whose failure is its old refusal, then the
    receipt. It is never held, never uncertain and never read again: a receipt that is lost and unreadable keeps its
    row admitted as before."""
    from supervisor import task_admission

    q, hold = runtime.queue, task_admission.ADMISSION_RECEIPT_HOLD

    def lost(*args, **kwargs):
        raise OSError("receipt lost")

    if fault == "barrier":
        runtime.restart._AGENT_RESTART["status"] = "accepted"  # a restart pending: the synchronous barrier applies
        monkeypatch.setattr(q, "publish_queue_snapshot", lambda **kwargs: False)
    else:
        monkeypatch.setattr(task_admission, "write_task_result", lost)
        monkeypatch.setattr(task_admission, "load_task_result", lost)
    with q._queue_lock:  # the resolver's own transaction
        answer = q.enqueue_with_admission_receipt({"id": "assisted", "type": "task", "chat_id": 0, "text": "resolve",
                                                   "root_task_id": "assisted"}, receipt_required=False, front=True)
    assert "_admission_uncertain" not in answer and hold not in answer and not q.UNREAD_RECEIPTS, answer
    if fault == "barrier":
        assert answer["_admission_blocked"] == "restart_admission_unconfirmed" and not q.PENDING
    else:
        [row] = q.PENDING
        assert not answer.get("_admission_blocked") and row["id"] == "assisted" and hold not in row


@pytest.mark.parametrize("required", [False, True])
def test_only_an_optional_receipt_keeps_its_own_physical_card_root(runtime, required):
    """#2799: the assisted update's resolver (its receipt optional) keeps its card's former independent root, its own
    id, while its metadata still names the earlier budget's root; a required receipt's card takes its lineage's root
    (``task_results.initial_card``)."""
    from ouroboros.task_results import load_task_result

    q = runtime.queue
    task = {"id": "resolver", "type": "task", "chat_id": 0, "text": "resolve", "metadata": {"root_task_id": "earlier"}}
    with q._queue_lock:  # the resolver's own transaction
        answer = q.enqueue_with_admission_receipt(task, receipt_required=required, front=True)
    assert not answer.get("_admission_blocked") and not answer.get("_admission_uncertain"), answer
    card = load_task_result(runtime.root, "resolver")
    assert card["host_admission"]["status"] == "accepted" and card["metadata"]["root_task_id"] == "earlier"
    assert card["root_task_id"] == ("earlier" if required else "resolver")


def test_restart_names_a_durable_admission_only_once_its_receipt_landed(runtime, monkeypatch):
    """#2799: Restart's returns (the door's list and its late supplement share one rule) name queued work by what it is.
    A durable admission's row still held for its receipt is not yet accepted, so its presence names nothing (unnamed,
    it is held after the Restart like other undecided work); a row whose receipt landed is named as before, also from a
    list taken while it was held. A row withdrawn unconfirmed keeps its hold on its object, so such a list never names
    it; only the answer leaves the hold out."""
    from ouroboros import delegate_recovery
    from supervisor import task_admission
    from supervisor.restart_retention import prepare_restart_returns

    q, write, load = runtime.queue, task_admission.write_task_result, task_admission.load_task_result
    real, listed, hold = q.publish_queue_snapshot, {}, task_admission.ADMISSION_RECEIPT_HOLD
    row = {"type": "task", "chat_id": 0, "text": "work"}

    def lost(root, tid, *args, **kwargs):
        if tid in ("held", "withdrawn") and kwargs.get("host_admission"):
            raise OSError("receipt write lost")
        return write(root, tid, *args, **kwargs)

    def unreadable(root, tid, *args, **kwargs):
        if tid == "held":
            raise OSError("receipt unreadable")
        return load(root, tid, *args, **kwargs)

    def publish(reason=""):  # a door's list taken while an admission publishes outside Q: the live rows, then held
        if reason == "agent_restart_admission":
            listed.update((task["id"], (task, bool(task.get(hold)))) for task in q.PENDING if task["id"] not in listed)
        return real(reason=reason)

    monkeypatch.setattr(task_admission, "write_task_result", lost)
    monkeypatch.setattr(task_admission, "load_task_result", unreadable)
    monkeypatch.setattr(q, "publish_queue_snapshot", publish)
    assert not q.enqueue_with_admission_receipt({**row, "id": "landed", "root_task_id": "landed"}, durable=True).get(
        "_admission_blocked")
    assert q.enqueue_with_admission_receipt({**row, "id": "held", "root_task_id": "held"}, durable=True).get(
        "_admission_uncertain")
    withdrawn = q.enqueue_with_admission_receipt({**row, "id": "withdrawn", "root_task_id": "withdrawn"}, durable=True)
    assert withdrawn["_admission_blocked"] == "scheduled_result_persist_failed" and hold not in withdrawn, withdrawn
    assert {tid: held for tid, (_task, held) in listed.items()} == {"landed": True, "held": True, "withdrawn": True}
    assert [bool(task.get(hold)) for task in q.PENDING] == [False, True] and listed["withdrawn"][0][hold]
    prepare_restart_returns(runtime.root, {}, [task for task, _held in listed.values()], transaction_id="tx-held")
    assert delegate_recovery._read_restart_transaction(runtime.root, "tx-held")["queue_ids"] == ["landed"]


@pytest.mark.parametrize("later", ["accepted", "unreadable", "busy", "absent", "seed", "other",
                                   "managed_update", "owner_restart", "planned_restart"])
def test_an_unread_receipt_ends_its_hold_only_when_its_own_accepted_receipt_reads(runtime, monkeypatch, later):
    """#2799: an ordinary host admission whose receipt write landed while its answer and readback failed is unknown, its
    row held (no worker takes it, no restart names it). The tick reads that exact receipt again off Q, never waiting on
    a busy store: only this admission's own accepted receipt on its scheduled card ends the hold, on the queued row
    itself, which is then dispatched as admitted with nothing written. A failed read (unreadable, busy) is kept for a
    later tick; an absent card, a control's pending seed or another record leaves the row held, never read again. A
    returning stop's list taken while it was held keeps it held and its receipt unread while that list stands (the
    managed update's names no door, behind its closed writer gate), so the list names nothing; a stop that gives up
    (each door's own reopening) leaves this generation to read that receipt again, and the row runs as admitted. A
    rebind of the same queue in this process (``init_queue_refs``) ends none of it: the list, the hold, the receipt."""
    from ouroboros import delegate_recovery, store, task_results
    from ouroboros.task_results import write_task_result
    from supervisor import dispatch_choice, task_admission
    from supervisor.restart_retention import prepare_restart_returns

    q, hold, write = runtime.queue, task_admission.ADMISSION_RECEIPT_HOLD, task_admission.write_task_result

    def landed_unanswered(root, tid, *args, **kwargs):
        if later != "absent":
            write(root, tid, *args, **kwargs)
        raise OSError("the receipt write's answer was lost")

    def unreadable(*args, **kwargs):
        raise OSError("receipt unreadable")

    with monkeypatch.context() as admission:
        admission.setattr(task_admission, "write_task_result", landed_unanswered)
        admission.setattr(task_admission, "load_task_result", unreadable)
        answer = q.enqueue_with_admission_receipt({"id": "host", "type": "task", "chat_id": 0, "text": "host",
                                                   "root_task_id": "host"})
    [row] = q.PENDING
    token = row[hold]
    assert answer.get("_admission_uncertain") and not answer.get("_admission_blocked") and hold not in answer
    assert q.UNREAD_RECEIPTS == {token: "host"} and dispatch_choice.choose(q, 10) == []
    if later in ("seed", "other"):
        write_task_result(runtime.root, "host", "scheduled", chat_id=0, host_admission={
            "token": token if later == "seed" else "another-admission", "status": "pending" if later == "seed" else
            "accepted"})
    door = later if later in ("managed_update", "owner_restart", "planned_restart") else ""
    if door == "managed_update":  # its writer gate closes before its door-less list (``control._stop_repo_writers``)
        runtime.workers.close_repo_writer_admission("managed_update:update")
    listed = q.name_queue_returns(q.PENDING, "" if door == "managed_update" else door) if door else []
    q.init_queue_refs(q.PENDING, q.RUNNING, q.QUEUE_SEQ_COUNTER_REF)  # a rebind in this process: all of it stands
    card, budgets = task_results.load_task_result(runtime.root, "host"), []

    def failing(*args, **kwargs):
        budgets.append(store.bounded_wait(store.STORE_WAIT_SEC))
        raise store.StoreBusy("contended", reason="contention") if later == "busy" else store.StoreError("unreadable")

    with monkeypatch.context() as reading:
        if later in ("unreadable", "busy"):
            reading.setattr(task_results, "load_task_result", failing)
        elif door:  # while the list stands nothing is read at all
            reading.setattr(task_results, "load_task_result", lambda *a, **k: pytest.fail("read under a standing list"))
        released = q.release_read_receipts()
    assert q.PENDING == [row] and q.PENDING[0] is row
    assert task_results.load_task_result(runtime.root, "host") == card, "a read decides; nothing is written"
    if later == "accepted":
        assert (card["status"], card["host_admission"]["token"], card["host_admission"]["status"]) == (
            "scheduled", token, "accepted")
        assert released == ["host"] and hold not in row and not q.UNREAD_RECEIPTS
        assert [task["id"] for task in dispatch_choice.choose(q, 10)] == ["host"]
        return
    assert released == [] and row[hold] == token and dispatch_choice.choose(q, 10) == []
    if later in ("unreadable", "busy"):
        assert budgets == [0.0] and q.UNREAD_RECEIPTS == {token: "host"}, "kept for a later tick, never waited on"
        return
    if door:  # its own receipt reads accepted, yet while the list stands its row stays held and that receipt unread
        assert (card["host_admission"]["token"], card["host_admission"]["status"]) == (token, "accepted")
        assert listed == [row] and listed[0] is row and q.UNREAD_RECEIPTS == {token: "host"}
        assert q.RETURNS_NAMED == ({} if door == "managed_update" else {"door": door})
        prepare_restart_returns(runtime.root, {}, listed, transaction_id="tx-unread")
        assert delegate_recovery._read_restart_transaction(runtime.root, "tx-unread")["queue_ids"] == []
        if door == "managed_update":  # the update gives up and work goes on (``workers.open_repo_writer_admission``)
            runtime.workers.open_repo_writer_admission()
        else:  # that door's stop raised before its exit (``server_restart``)
            q.reopen_queue_returns(door)
        assert q.release_read_receipts() == ["host"] and hold not in row and not q.UNREAD_RECEIPTS
        assert task_results.load_task_result(runtime.root, "host") == card, "a read decides; nothing is written"
        assert [task["id"] for task in dispatch_choice.choose(q, 10)] == ["host"]
        return
    assert not q.UNREAD_RECEIPTS and q.release_read_receipts() == []  # decided once, not read again


@pytest.mark.parametrize("withdrawn, ending", [(False, "stop"), (True, "stop"), (False, "returns"), (False, "")])
def test_a_durable_admission_after_the_shutdown_export_keeps_its_rollback_form(runtime, monkeypatch, withdrawn, ending):
    """#2799: a durable admission publishes outside Q, so an export can be taken while it waits and its save or
    withdrawal lands after it: the shutdown's (its stop flag set first) or a restart's ``pre_restart_exit`` (taken
    before either flag, once the restart named its returns, which refuses an admission its list missed). Like a restored
    probe's late publication it keeps that export's embedded, rollback-readable form, so the last snapshot stays one
    an older body reads, as does the mark of a row a host admission kept (by its own reason: no caller rechecks); an
    ordinary edit keeps today's, as do both beside an export no ending process took."""
    from ouroboros import runtime_limits, server_process
    from ouroboros.queue_observation import SHARED_KEY
    from supervisor import task_admission
    from supervisor.work_stop_migration import FORMAT_KEY, FORMAT_VERSION

    q, real, forms, stop = runtime.queue, runtime.queue.publish_queue_snapshot, [], threading.Event()
    monkeypatch.setattr(runtime_limits, "STOP_ADMISSION_DRAIN_SEC", 0.0)
    refused = withdrawn or ending == "returns"
    monkeypatch.setattr(server_process, "_supervisor_stop", stop)
    monkeypatch.setattr(server_process, "_restart_requested", threading.Event())

    def publish(reason=""):
        if reason == "agent_restart_admission":  # while this admission is outside Q...
            if ending == "stop":
                stop.set()  # ...the teardown begins, and the kill of every door exports first
            elif ending == "returns":  # ...a restart takes its list without it (its wait ended): it is refused
                door = threading.Thread(target=q.name_queue_returns, args=(q.PENDING, "planned_restart"))
                door.start()
                door.join(5)
            assert real(reason="pre_restart_exit" if ending == "returns" else "server_shutdown")
        landed = real(reason=reason)
        forms.append((reason, json.loads(q.QUEUE_SNAPSHOT_PATH.read_text())[FORMAT_KEY]))
        return landed

    def lost(root, tid, *args, **kwargs):
        if kwargs.get("host_admission"):
            raise OSError("receipt write lost")
        return write(root, tid, *args, **kwargs)

    monkeypatch.setattr(q, "publish_queue_snapshot", publish)
    write = task_admission.write_task_result
    if withdrawn:  # its receipt never lands: the row is withdrawn, then that withdrawal is published
        monkeypatch.setattr(task_admission, "write_task_result", lost)
    answer = q.enqueue_with_admission_receipt({"id": "host", "type": "task", "chat_id": 0, "text": "host",
                                               "root_task_id": "host"}, durable=True)
    form = 1 if ending else FORMAT_VERSION
    assert forms == [("agent_restart_admission", form)] + [("agent_restart_admission_unconfirmed", form)] * refused
    saved = json.loads(q.QUEUE_SNAPSHOT_PATH.read_text())
    assert saved[FORMAT_KEY] == form and (SHARED_KEY not in saved or not ending)
    assert ("host" in {row["id"] for row in saved["pending"]}) is (not refused)
    assert bool(answer.get("_admission_never_admitted")) is refused and not answer.get("_admission_uncertain"), answer
    assert answer.get("_admission_blocked", "") == ("restart_intake_closed" if ending == "returns" and refused
                                                    else "scheduled_result_persist_failed" if refused else "")
    for reason in ("ordinary_edit", "update_description_requested", "ordinary_edit", "deep_self_review_enqueued",
                   "ordinary_edit", "evolution_task_enqueued"):
        assert real(reason=reason)  # once an ending exported, each follows a write in the other form
        late = reason != "ordinary_edit"
        assert json.loads(q.QUEUE_SNAPSHOT_PATH.read_text())[FORMAT_KEY] == (form if late else FORMAT_VERSION), reason

def _returning_door(runtime, monkeypatch, door):
    """One returning stop's own code up to its restart transaction, never a process teardown or exit: the owner's
    Restart (``_prepare_owner_restart_returns``), the planned restart (``_finish_supervisor_restart``, its final export
    included) or the managed update (``_stop_repo_writers`` up to its returns). Returns (run, transaction id)."""
    from ouroboros.gateway import control
    from supervisor import git_ops, restart_retention
    from tests.test_configured_session_restore import InputReached

    server, host = runtime.server, runtime.host
    if door == "owner_restart":
        monkeypatch.setattr(runtime.restart, "DATA_DIR", runtime.root)
        monkeypatch.setitem(runtime.restart._LAST_RETURN_TX, "id", "tx-owner")
        return lambda: runtime.restart._prepare_owner_restart_returns(host), lambda: "tx-owner"
    if door == "planned_restart":
        monkeypatch.setattr(server, "_begin_task_teardown", lambda **k: ("cancelled", "restart"))
        monkeypatch.setattr(server, "_managed_update_pending_kwargs", lambda: {})
        monkeypatch.setattr(server, "_planned_delegate_restart_transaction_id", "")
        host.kill_workers, host.update_state = (lambda **k: None), (lambda change: change({}))
        return (lambda: runtime.restart._finish_supervisor_restart(server, host),
                lambda: server._planned_delegate_restart_transaction_id)
    named, prepare = [], restart_retention.prepare_restart_returns

    def returns_then_stop(*args, **kwargs):  # its transaction written, the update stops before any teardown
        named.append(kwargs["transaction_id"])
        prepare(*args, **kwargs)
        raise InputReached
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", runtime.root)
    for name, value in (("close_repo_writer_admission", lambda *_a: None), ("open_repo_writer_admission", lambda: None),
                        ("drain_repo_writers", lambda: []),
                        ("kill_workers_for_update", lambda **_k: pytest.fail("no process teardown"))):
        monkeypatch.setattr(runtime.workers, name, value)
    monkeypatch.setattr(control.update_progress, "advance", lambda *_a: None)
    monkeypatch.setattr(restart_retention, "capture_update_returns", lambda *_a, **_k: {"rows": {}})
    monkeypatch.setattr(restart_retention, "prepare_restart_returns", returns_then_stop)

    def run():
        with pytest.raises(InputReached):
            control._stop_repo_writers("update")
    return run, lambda: named[0]


def _next_start(runtime, monkeypatch, transaction_id="", before_slot=None):
    """The process ends and the next one starts from the real saved snapshot (no worker process): a fresh restart
    transaction once its exit is acknowledged. ``before_slot`` reads the restored state before any slot exists.
    Returns the rows a free fixture slot then receives."""
    from tests._worker_recovery_helpers import _pool_events
    from tests.test_restart_saved_work import _ack, _stop_and_boot

    if transaction_id:
        _ack(runtime.root, transaction_id)
    monkeypatch.setattr(runtime.workers, "WORKERS", {})
    _pool_events(runtime.workers, monkeypatch)
    runtime.queue.RETURNS_NAMED.clear()
    _stop_and_boot(runtime.queue, runtime.workers)
    if before_slot is not None:
        before_slot()
    _, delivered = worker(runtime, monkeypatch)
    runtime.workers.assign_tasks()
    return delivered


def test_the_owner_restart_names_its_own_queue_from_a_startup_context(runtime, monkeypatch):
    """#2799: the owner's Restart pressed while the server starts reaches its returns with a context that carries no
    queue (``server._startup_owner_command``): its list is this queue's own rows, read under Q, never a raise that
    leaves the next boot holding them."""
    from ouroboros import delegate_recovery

    runtime.workers.RUNNING.pop("requester")
    enqueue(runtime, "queued")
    monkeypatch.setattr(runtime.restart, "DATA_DIR", runtime.root)
    monkeypatch.setitem(runtime.restart._LAST_RETURN_TX, "id", "tx-startup")
    startup = SimpleNamespace(RUNNING=runtime.workers.RUNNING)  # no PENDING of its own
    runtime.restart._prepare_owner_restart_returns(startup)
    assert runtime.queue.RETURNS_NAMED == {"door": "owner_restart"}
    assert delegate_recovery._read_restart_transaction(runtime.root, "tx-startup")["queue_ids"] == ["queued"]


@pytest.mark.parametrize("door", ["owner_restart", "planned_restart", "managed_update"])
def test_a_restart_list_waits_for_a_durable_admission_already_writing(runtime, monkeypatch, door):
    """#2799: a returning stop takes its list while a durable admission (a greeting, a turn saved for the restart)
    still publishes its row outside Q. The list waits for that outcome outside Q, so the receipt lands first and the
    restart names the row: it returns once under its own id, with its words and its card. Meanwhile another card and
    the queue stay readable. A pre-existing pause stays paused. Only the owner's and the planned Restart close
    automatic admission (``RETURNS_NAMED``); the managed update names none."""
    from ouroboros import delegate_recovery, owned_shutdown, runtime_limits
    from ouroboros.task_results import load_task_result, write_task_result

    q, root = runtime.queue, runtime.root
    runtime.workers.RUNNING.pop("requester")
    monkeypatch.setattr(runtime_limits, "STOP_ADMISSION_DRAIN_SEC", 30.0)  # only the outcome ends this wait
    monkeypatch.setattr(owned_shutdown, "stop_deadline", lambda: None)
    write_task_result(root, "neighbour", "completed", result="its own card")
    paused = enqueue(runtime, "paused")
    with q._queue_lock:
        paused["_owner_hold"] = {"reason": "owner"}
    entered, release, settling = threading.Event(), threading.Event(), threading.Event()
    real_publish, real_settle = q.publish_queue_snapshot, q.settle_durable_admissions

    def publish(reason=""):
        if reason == "agent_restart_admission" and not entered.is_set():
            entered.set()  # the admission's own save, outside Q, held here
            assert release.wait(30)
        return real_publish(reason=reason)

    def settle(**kwargs):
        settling.set()
        return real_settle(**kwargs)

    monkeypatch.setattr(q, "publish_queue_snapshot", publish)
    monkeypatch.setattr(q, "settle_durable_admissions", settle)
    run_door, transaction_id = _returning_door(runtime, monkeypatch, door)
    answers = []
    admission = threading.Thread(target=lambda: answers.append(q.enqueue_with_admission_receipt(
        {"id": "saved", "type": "task", "chat_id": 0, "text": "Main after Restart", "root_task_id": "saved"},
        durable=True)))
    admission.start()
    assert entered.wait(30)
    stop = threading.Thread(target=run_door)
    stop.start()
    assert settling.wait(30)
    assert load_task_result(root, "neighbour", strict=True)["result"] == "its own card"  # before the release
    with q._queue_lock:
        assert {row["id"] for row in q.PENDING} == {"paused", "saved"}
    assert stop.is_alive() and admission.is_alive()
    release.set()
    admission.join(30)
    stop.join(30)
    assert not admission.is_alive() and not stop.is_alive()
    assert not answers[0].get("_admission_blocked") and not answers[0].get("_admission_uncertain"), answers
    transaction = delegate_recovery._read_restart_transaction(root, transaction_id())
    assert transaction["queue_ids"] == ["saved"], "named only once its receipt landed, so the list waited"
    assert q.RETURNS_NAMED == ({} if door == "managed_update" else {"door": door})
    assert q.DURABLE_ADMISSIONS == {}
    monkeypatch.setattr(q, "publish_queue_snapshot", real_publish)
    checked = []

    def card_before_the_slot():  # restored from the real snapshot: its row and its whole first card, before any slot
        card = load_task_result(root, "saved", strict=True)
        assert (card["status"], card["host_admission"]["status"], card["type"], card["chat_id"]) == (
            "scheduled", "accepted", "task", 0)
        assert (card["description"], card["root_task_id"], card.get("started_at")) == (
            "Main after Restart", "saved", None)
        with q._queue_lock:
            restored = [row for row in q.PENDING if row["id"] == "saved"]
        assert [row["text"] for row in restored] == ["Main after Restart"]
        checked.append("saved")

    delivered = _next_start(runtime, monkeypatch, transaction_id(), before_slot=card_before_the_slot)
    assert checked == ["saved"] and [row["id"] for row in delivered] == ["saved"]
    assert delivered[0]["text"] == "Main after Restart"
    card = load_task_result(root, "saved", strict=True)
    assert card["status"] == "scheduled" and card["host_admission"]["status"] == "accepted"
    kept = next(row for row in q.PENDING if row["id"] == "paused")
    assert kept["_owner_hold"] == {"reason": "owner"}


def test_a_restart_list_waits_once_for_the_writes_already_started_within_its_grace(runtime, monkeypatch):
    """#2799: a returning stop's wait sees the finite set of durable writes already started when it begins (one that
    starts meanwhile is not waited for, and the list leaves it out), never outlasts the grace a stop door began, and
    the same stop's later list gets only what remains of that one wait. Under Q or once a Panic owns termination it
    does not wait at all."""
    from ouroboros import owned_shutdown, runtime_limits, server_control

    q, grace, panic = runtime.queue, [None], [False]
    monkeypatch.setattr(q, "DURABLE_ADMISSIONS", {})  # this test's own writes and deadline, never left to the next
    monkeypatch.setattr(q, "_SETTLE_UNTIL", [0.0])
    monkeypatch.setattr(runtime_limits, "STOP_ADMISSION_DRAIN_SEC", 30.0)
    monkeypatch.setattr(owned_shutdown, "stop_deadline", lambda: grace[0])
    monkeypatch.setattr(server_control, "panic_termination_requested", lambda: panic[0])

    class Writes(threading.Condition):
        def wait(self, timeout=None):  # while the wait runs, the early write settles and a new one starts
            if q.DURABLE_ADMISSIONS.pop("early", None):
                q.DURABLE_ADMISSIONS["later"] = "writing"
            return super().wait(timeout)

    monkeypatch.setattr(q, "_DURABLE_SETTLED", Writes())
    q.DURABLE_ADMISSIONS["early"] = "writing"
    started = time.monotonic()
    assert q.settle_durable_admissions() is True and time.monotonic() - started < 5
    with q._queue_lock:
        assert q.close_durable_admissions() == ["later"] and q.DURABLE_ADMISSIONS == {"later": "missed"}
    q.DURABLE_ADMISSIONS["stuck"] = "writing"
    for limits, late in (({"grace": 0.2}, False), ({}, True), ({"panic": True}, False), ({"under_q": True}, False)):
        grace[0] = time.monotonic() + limits["grace"] if "grace" in limits else None
        panic[0] = limits.get("panic", False)
        started = time.monotonic()
        with q._queue_lock if limits.get("under_q") else contextlib.nullcontext():
            assert q.settle_durable_admissions(late=late) is False
        assert time.monotonic() - started < 5, (limits, late)  # never the 30 s a fresh wait would allow


@pytest.mark.parametrize("case, door", [("refused", "owner_restart"), ("kept", "owner_restart"), ("kept", "planned_restart"),
                                        ("kept", "managed_update"), ("required_unread", "owner_restart")])
def test_an_admission_a_restart_list_left_out_is_refused_or_kept_with_its_id(runtime, monkeypatch, case, door):
    """#2799: a durable admission still writing when a returning stop takes its list misses it (the wait ended), so
    no receipt of it lands. With no record under its id it is withdrawn and refused once that withdrawal is saved; an
    unreadable record keeps its row held under its id. So does a required receipt read back unknown, durable or not.
    A kept row is never dispatched, no restart names it, and it stays held across later ordinary starts from the real
    snapshot."""
    from ouroboros import delegate_recovery, runtime_limits
    from ouroboros.task_results import load_task_result
    from supervisor import dispatch_choice, task_admission
    from supervisor.events_budget import budget_hold_fact

    q, root = runtime.queue, runtime.root
    runtime.workers.RUNNING.pop("requester")
    monkeypatch.setattr(runtime_limits, "STOP_ADMISSION_DRAIN_SEC", 0.0)
    write, load, broken = task_admission.write_task_result, task_admission.load_task_result, [case != "refused"]

    def unreadable(drive_root, tid, *args, **kwargs):
        if tid == "saved" and broken[0]:
            raise OSError("record unreadable")
        return load(drive_root, tid, *args, **kwargs)

    def lost(drive_root, tid, *args, **kwargs):
        if tid == "saved" and broken[0] and kwargs.get("host_admission"):
            raise OSError("receipt write lost")
        return write(drive_root, tid, *args, **kwargs)

    monkeypatch.setattr(task_admission, "load_task_result", unreadable)
    monkeypatch.setattr(task_admission, "write_task_result", lost)
    run_door, transaction_id = _returning_door(runtime, monkeypatch, door)
    task = {"id": "saved", "type": "task", "chat_id": 0, "text": "Main after Restart", "root_task_id": "saved"}
    if case == "required_unread":
        answer = q.enqueue_with_admission_receipt(task)
        run_door()
    else:
        real_publish = q.publish_queue_snapshot

        def publish(reason=""):
            if reason == "agent_restart_admission":
                run_door()  # the stop takes its list while this admission writes outside Q
            return real_publish(reason=reason)

        monkeypatch.setattr(q, "publish_queue_snapshot", publish)
        answer = q.enqueue_with_admission_receipt(task, durable=True)
        monkeypatch.setattr(q, "publish_queue_snapshot", real_publish)
    assert q.DURABLE_ADMISSIONS == {}
    assert delegate_recovery._read_restart_transaction(root, transaction_id())["queue_ids"] == []
    if case == "refused":  # its withdrawal is what the saved queue now says
        saved = json.loads(q.QUEUE_SNAPSHOT_PATH.read_text(encoding="utf-8"))
        assert answer["_admission_blocked"] == "restart_intake_closed" and answer["_admission_never_admitted"]
        assert not answer.get("_admission_uncertain") and q.PENDING == []
        assert "saved" not in {row["id"] for row in saved["pending"]}
        assert load_task_result(root, "saved") is None
        return
    assert answer["_admission_uncertain"] and not answer.get("_admission_never_admitted"), answer
    assert task_admission.ADMISSION_RECEIPT_HOLD not in answer and answer["id"] == "saved"
    assert [row["id"] for row in q.PENDING] == ["saved"] and dispatch_choice.choose(q, 10) == []
    broken[0] = False  # the next starts read the store as it is
    for transaction in (transaction_id(), ""):  # the restart, then a later ordinary start
        assert _next_start(runtime, monkeypatch, transaction) == []
        assert [row["id"] for row in q.PENDING] == ["saved"] and q.PENDING[0]["text"] == "Main after Restart"
        assert budget_hold_fact(q.PENDING[0]) is not None, "a saved hold, read back from the snapshot"
        # Still unknown, never accepted: no door's restore manufactures a card for it (the owner's Restart included).
        assert load_task_result(root, "saved") is None


@pytest.mark.parametrize("boundary", ["before_marks", "after_marks"])
def test_intent_at_last_dispatch_boundary_spares_committed_handoff(runtime, monkeypatch, boundary):
    from ouroboros import owner_pause
    from supervisor import dispatch_choice, worker_assignment as assignment

    candidate = enqueue(runtime, "picked")
    slot, delivered = worker(runtime, monkeypatch)
    assert dispatch_choice.choose(runtime.queue, 10) == [candidate]
    slot.busy_task_id = candidate["id"]
    candidate["_launch_claim"] = {"token": "claim", "wid": slot.wid}
    event = {"type": "restart_request", "phase": "intent", "request_id": "boundary-proof",
             "task_id": "requester", "task_attempt": 1, "reason": "finish first"}
    if boundary == "before_marks":
        original = owner_pause.launch_admission

        @contextlib.contextmanager
        def launch(*args, **kwargs):
            with original(*args, **kwargs):
                runtime.server._handle_restart_in_supervisor(event, runtime.host)
                yield

        monkeypatch.setattr(owner_pause, "launch_admission", launch)
    else:
        original = assignment._mirror_assigned_running_status

        def mirror(task):
            original(task)
            runtime.server._handle_restart_in_supervisor(event, runtime.host)
            assert "picked" in runtime.server._live_running_task_ids(runtime.host)

        monkeypatch.setattr(assignment, "_mirror_assigned_running_status", mirror)
    outcome = assignment._launch_attempt(runtime.queue, candidate, slot, "claim", lane=True)
    assert outcome is (boundary == "after_marks")
    assert [task["id"] for task in delivered] == ([candidate["id"]] if outcome else [])
    assert candidate["admitted_dispatch"] == ("possible" if outcome else "none")


def test_ack_cannot_overtake_a_mark_write_already_in_flight(runtime, monkeypatch):
    from supervisor import task_admission
    from supervisor import worker_assignment as assignment

    candidate = enqueue(runtime, "committing")
    slot, delivered = worker(runtime, monkeypatch)
    slot.busy_task_id = candidate["id"]
    candidate["_launch_claim"] = {"token": "claim", "wid": slot.wid}
    entered, proceed = threading.Event(), threading.Event()
    original = task_admission.commit_dispatch_marks

    def commit(*a, **k):
        result = original(*a, **k)
        entered.set()
        assert proceed.wait(10)
        return result

    monkeypatch.setattr(task_admission, "commit_dispatch_marks", commit)
    launch = threading.Thread(target=lambda: assignment._launch_attempt(runtime.queue, candidate, slot, "claim", lane=True))
    launch.start()
    assert entered.wait(10)
    replies, done, requester = request(runtime)
    try:
        event = runtime.events.get(timeout=5)
        runtime.server._handle_restart_in_supervisor(event, runtime.host)
        assert not done.is_set() and runtime.restart._AGENT_RESTART["status"] == "awaiting"
        proceed.set()
        launch.join(10)
        assert not launch.is_alive() and [row["id"] for row in delivered] == [candidate["id"]]
        runtime.server._check_pending_restart_drain(runtime.host)
        assert done.wait(5) and replies[0].startswith("Restart requested.")
        assert not runtime.server._pending_restart
    finally:
        proceed.set()
        launch.join(10)
        requester.join(10)


def test_refused_restart_releases_intent_without_reopening_other_doors(runtime, monkeypatch):
    accept(runtime)
    runtime.queue.RETURNS_NAMED["door"] = "managed_update"
    monkeypatch.setattr(runtime.server, "_safe_restart_serialized", lambda *a, **k: (False, "update in progress"))
    runtime.host.safe_restart = lambda **k: pytest.fail("checkout must not run")
    runtime.server._perform_supervisor_restart(runtime.host)
    assert not runtime.restart.agent_restart_pending()
    assert runtime.queue.RETURNS_NAMED == {"door": "managed_update"}


def test_main_starts_while_a_restart_is_only_requested_and_its_subagent_is_not_held(runtime, monkeypatch):
    """BIBLE P5: another task's restart request never holds the owner's dialogue. The lane's admission and the
    Restart intake stay one transaction: a Main turn after the ACK starts, joins the request's started work, and
    its own subagent passes the hold while a new independent root still waits for the restart."""
    from supervisor import message_bus, worker_chat_lane as chat
    from tests.conversation_carrier_support import install_lane_spare, lane_rows

    notices = []
    monkeypatch.setattr(runtime.workers, "_get_chat_agent", lambda: pytest.fail("the server constructed an agent"))
    monkeypatch.setattr(runtime.workers, "send_with_budget", lambda *a, **k: notices.append((a, k)))
    monkeypatch.setattr(message_bus, "get_bridge", lambda: SimpleNamespace(send_chat_action=lambda *a, **k: None))
    install_lane_spare(runtime.workers)
    accept(runtime)
    chat.handle_chat_direct(7, "prepared Main")
    [main] = lane_rows(runtime.workers)
    assert not any(row.get("text") == "prepared Main" for row in runtime.queue.PENDING)
    assert runtime.restart._AGENT_RESTART["started"][main] == main
    child = enqueue(runtime, "main-child", parent_task_id=main, root_task_id=main, delegation_role="subagent", depth=1)
    assert not runtime.restart.agent_restart_holds(child)
    assert runtime.restart.agent_restart_holds(enqueue(runtime, "independent-root"))
    assert not any("Saved for execution" in str(args[1]) for args, _ in notices)


def test_direct_requester_must_match_its_live_attempt(runtime):
    from supervisor.active_activity import get_direct_activity_registry

    registry = get_direct_activity_registry()
    runtime.workers.RUNNING.clear()
    actor = SimpleNamespace(tools=SimpleNamespace(_ctx=runtime.ctx))
    entry = registry.register("requester", 7, actor=actor)
    entry.execution.advance("started")
    try:
        accept(runtime)
        assert not runtime.restart.agent_restart_holds({"id": "requester"})
    finally:
        registry.unregister("requester")


def test_retry_labels_grant_nothing_but_an_exact_existing_resume_keeps_its_authority(runtime, monkeypatch):
    from ouroboros import budget_pause
    from tests._budget_pause_exact_helpers import _parked

    forged = enqueue(runtime, "forged-retry", _attempt=2, timeout_retry_from="requester")
    parked, _ = _parked(runtime.root, monkeypatch, task_id="existing-paused")
    accept(runtime)
    assert runtime.restart.agent_restart_holds(forged)
    assert runtime.queue.resume_budget_paused_task(parked["id"])["ok"]
    assert not runtime.restart.agent_restart_holds(parked)
    row = budget_pause.budget_pause_row(runtime.root, parked["id"])
    budget_pause.set_budget_pause(runtime.root, parked["id"], {**row, "grant": {**row["grant"], "revoked_at": "now"}})
    assert runtime.restart.agent_restart_holds(parked), "intent grants no replacement for a revoked Resume"


def test_no_agent_intent_leaves_other_doors_with_their_existing_policies(runtime, monkeypatch):
    from supervisor import worker_chat_lane as chat

    runtime.queue.RETURNS_NAMED["door"] = "managed_update"
    admitted = enqueue(runtime, "existing-update-policy")
    assert admitted in runtime.queue.PENDING
    from supervisor import message_bus
    from tests.conversation_carrier_support import install_lane_spare, lane_rows

    monkeypatch.setattr(runtime.workers, "_get_chat_agent", lambda: pytest.fail("the server constructed an agent"))
    monkeypatch.setattr(message_bus, "get_bridge", lambda: SimpleNamespace(send_chat_action=lambda *a, **k: None))
    spare = install_lane_spare(runtime.workers)
    chat.handle_chat_direct(7, "ordinary conversation during update")
    [row] = lane_rows(runtime.workers).values()
    assert row["task"]["text"] == "ordinary conversation during update", \
        "Update's own conversation gate remains the admission authority"
    assert row["worker_id"] == spare.wid
    runtime.workers.RUNNING.pop(row["task"]["id"])


@pytest.mark.parametrize("fault", ["none", "closed", "save_failed"])
def test_task_http_consumer_reports_only_durable_admission(runtime, monkeypatch, fault):
    from starlette.testclient import TestClient

    from tests.test_ingress_chat_routing import _app

    accept(runtime)
    _, delivered = worker(runtime, monkeypatch)
    memory = runtime.root / "memory"
    memory.mkdir(exist_ok=True)
    (memory / "identity.md").write_text("fixture identity")
    monkeypatch.setattr("ouroboros.workspace_admission.bootstrap_process_path", lambda: [])
    if fault == "closed":
        runtime.queue.name_queue_returns(runtime.queue.PENDING, "planned_restart")
    elif fault == "save_failed":
        monkeypatch.setattr(runtime.queue, "publish_queue_snapshot", lambda **k: False)
    with TestClient(_app(runtime.root, runtime.root / "repo")) as client:
        result = client.post("/api/tasks", json={"description": "HTTP request B", "source": "web", "chat_id": 1})
    assert result.status_code == (200 if fault == "none" else 409), result.text
    if fault == "none":
        assert result.json()["status"] == "scheduled"
        assert any(row["id"] == result.json()["task_id"] for row in runtime.queue.PENDING)
        runtime.workers.assign_tasks()
        assert not delivered
    else:
        assert result.json()["status"] == "failed" and not runtime.queue.PENDING
        assert result.json()["admission"]["reason_code"] == (
            "restart_intake_closed" if fault == "closed" else "restart_admission_unconfirmed")


def test_unpublished_ack_and_another_attempt_never_claim_success(runtime, monkeypatch):
    from ouroboros.tools import control_events, control_runtime

    monkeypatch.setattr(control_events, "_PROMOTE_CONFIRM_TIMEOUT_SEC", 0)
    assert control_runtime._request_restart(runtime.ctx, "same").startswith("RESTART_UNCONFIRMED:")
    event = runtime.events.get_nowait()
    publish = runtime.queue.publish_queue_snapshot
    monkeypatch.setattr(runtime.queue, "publish_queue_snapshot", lambda **k: False)
    runtime.server._handle_restart_in_supervisor(event, runtime.host)
    assert runtime.restart.agent_restart_pending()
    assert control_runtime._request_restart(runtime.ctx, "same").startswith("RESTART_UNCONFIRMED:")
    assert runtime.events.empty()
    monkeypatch.setattr(runtime.queue, "publish_queue_snapshot", publish)
    publish(reason="later_host_publication")
    assert control_runtime._request_restart(runtime.ctx, "same").startswith("Restart requested.")
    runtime.server._handle_restart_in_supervisor({**event, "phase": "ready", "task_attempt": 2}, runtime.host)
    assert not runtime.server._pending_restart and runtime.restart._AGENT_RESTART["status"] == "accepted"


@pytest.mark.timeout(20)
@pytest.mark.parametrize("transport", ["live", "absent", "broken"])
def test_parallel_restart_calls_emit_once_even_on_deferred_transport(runtime, monkeypatch, transport):
    from concurrent.futures import ThreadPoolExecutor

    from ouroboros.tools import control_events

    monkeypatch.setattr(control_events, "_PROMOTE_CONFIRM_TIMEOUT_SEC", 0)
    if transport == "absent":
        runtime.ctx.event_queue = None
    elif transport in {"full", "broken"}:
        def refuse(_event):
            raise bus.Full() if transport == "full" else OSError("queue closed")

        runtime.ctx.event_queue = SimpleNamespace(put_nowait=refuse)
    start = threading.Barrier(4)

    def call(_index):
        start.wait(timeout=5)
        return control_events.request_restart_intent(runtime.ctx, "finish first")

    with ThreadPoolExecutor(max_workers=4) as callers:
        replies = list(callers.map(call, range(4)))
    event = runtime.events.get_nowait() if transport == "live" else runtime.ctx.pending_events.pop()
    assert {reply["request_id"] for reply in replies} == {event["request_id"]}
    assert {reply["status"] for reply in replies} == {"unconfirmed"}
    assert runtime.events.empty() and not runtime.ctx.pending_events
    runtime.server._handle_restart_in_supervisor(event, runtime.host)
    assert control_events.request_restart_intent(runtime.ctx, "ignored duplicate")["status"] == "accepted"
    assert runtime.events.empty() and not runtime.ctx.pending_events
    assert runtime.ctx.pending_restart_request["reason"] == "finish first"


def test_accepted_restart_survives_cold_owner_pause_resume_and_normal_finish(runtime, monkeypatch):
    from ouroboros import agent_task_pipeline as pipeline
    from ouroboros import budget_pause, owner_pause, owner_wait
    from supervisor.events_budget import install_exact_budget_pause
    from supervisor.owner_pause_control import request_owner_pause
    from tests._budget_pause_exact_helpers import _loop_ctx

    original, limits = _loop_ctx(runtime.root, "requester")
    vars(original).update(vars(runtime.ctx))
    runtime.ctx = original
    intent = accept(runtime)
    later = enqueue(runtime, "after-restart")
    assert request_owner_pause("requester", request_id="owner-pause")["ok"]
    with pytest.raises(budget_pause.BudgetPauseRequested) as parked:
        budget_pause.enter_owner_pause(limits)
    budget_pause.end_dispatch_fence("requester")
    host = SimpleNamespace(DRIVE_ROOT=runtime.root, RUNNING=runtime.workers.RUNNING,
        PENDING=runtime.workers.PENDING, WORKERS=runtime.workers.WORKERS, sort_pending=lambda: None,
        persist_queue_snapshot=runtime.queue.persist_queue_snapshot, bridge=None)
    install_exact_budget_pause(host, "requester", budget_pause.exact_pause_marker(parked.value.pause)["checkpoint"])
    assert owner_pause.read_fence(runtime.root, "requester")["state"] == owner_pause.FENCE_PAUSED
    _, dispatched = worker(runtime, monkeypatch)
    runtime.server._check_pending_restart_drain(runtime.host)
    runtime.workers.assign_tasks()
    assert dispatched == [] and runtime.restart.agent_restart_pending()
    assert not runtime.server._pending_restart, "Pause does not start the drain clock"

    assert runtime.queue.resume_budget_paused_task("requester")["ok"]
    runtime.workers.assign_tasks()
    assert [task["id"] for task in dispatched] == ["requester"]
    resumed_task = dispatched[0]
    assert resumed_task["_attempt"] == 1
    assert runtime.workers.RUNNING["requester"]["started_at"] == original.task_started_at
    assert owner_pause.read_fence(runtime.root, "requester")["state"] == owner_pause.FENCE_PAUSED
    cold, resumed_limits = _loop_ctx(runtime.root, "requester")
    cold.budget_pause_resume = resumed_task["_budget_pause_resume"]
    state = budget_pause.load_budget_pause(cold)
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *a, **k: (None, "max"))
    messages, trace, usage = [], {}, {}
    budget_pause.resume_paused_loop(resumed_limits.tools, state, messages, trace, usage, set(),
                                    budget_remaining_usd=10)
    assert owner_pause.read_fence(runtime.root, "requester")["state"] == owner_pause.FENCE_RELEASED
    assert runtime.restart.agent_restart_holds(later)
    unknown = [row for row in messages if row.get("tool_call_id") == "call_b"]
    assert len(unknown) == 1 and "UNKNOWN" in unknown[0]["content"]
    from ouroboros.tools.control_runtime import _request_restart

    cold.pending_events = []
    assert _request_restart(cold, "do not replace the saved request").startswith("Restart requested.")
    assert not cold.pending_events and cold.pending_restart_reason == "finish first"

    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *a, **k: None)
    events = []
    pipeline.emit_task_results(SimpleNamespace(drive_root=runtime.root, repo_dir=runtime.root), None, None,
        events, {**resumed_task, "chat_id": 0, "text": "A"}, "Finished A", {"rounds": 1},
        {"tool_calls": [], "reasoning_notes": []}, 0, runtime.root / "logs", ctx=cold)
    ready = [event for event in events if event["type"] == "restart_request"]
    assert len(ready) == 1, "the restored requester must finish its accepted Restart"
    assert {key: ready[0][key] for key in ("request_id", "task_id", "task_attempt")} == {
        key: intent[key] for key in ("request_id", "task_id", "task_attempt")}
    assert events.index(ready[0]) > next(i for i, event in enumerate(events) if event["type"] == "task_done")
    assert cold.pending_restart_request == original.pending_restart_request
    runtime.workers.RUNNING.pop("requester")
    restarts = []
    monkeypatch.setattr(runtime.server, "_perform_supervisor_restart", lambda *a, **k: restarts.append(k))
    runtime.server._handle_restart_in_supervisor(ready[0], runtime.host)
    assert len(restarts) == 1 and restarts[0]["restart_reason"] == "finish first"
    assert later in runtime.queue.PENDING and runtime.restart.agent_restart_holds(later)


@pytest.mark.parametrize("case", ["another_task", "legacy", "evolution"])
def test_restart_checkpoint_never_grants_a_new_restart_or_generic_evolution_finish(tmp_path, monkeypatch, case):
    from ouroboros import agent_task_pipeline as pipeline
    from ouroboros import owner_wait, working_checkpoint
    from ouroboros.tools.control_events import request_restart_intent
    from tests._budget_pause_exact_helpers import _loop_ctx

    original, limits = _loop_ctx(tmp_path, "requester")
    original.pending_events = []
    original.pending_restart_reason = "finish first"
    original.pending_restart_is_evolution = case == "evolution"
    request_restart_intent(original, "finish first", evolution=original.pending_restart_is_evolution)
    if case == "finished":
        original.pending_restart_reason = None
    working_checkpoint.save_round(limits, "post_batch")
    saved = working_checkpoint.read_working(tmp_path, "requester", 1)[1]
    if case == "legacy":
        saved.pop("restart", None)
    cold, resumed = _loop_ctx(tmp_path, "successor" if case == "another_task" else "requester",
                              attempt=2 if case == "another_attempt" else 1)
    owner_wait.restore_continuation_state(resumed.tools, saved, [], {}, {}, set())
    if case in {"finished", "evolution"}:
        assert cold.pending_restart_request == original.pending_restart_request
        assert cold.pending_restart_is_evolution is original.pending_restart_is_evolution
    else:
        assert not getattr(cold, "pending_restart_request", None)
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *a, **k: None)
    events = []
    pipeline.emit_task_results(SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path), None, None,
        events, {"id": cold.task_id, "type": "task", "chat_id": 0, "text": "A"}, "Finished A", {"rounds": 1},
        {"tool_calls": [], "reasoning_notes": []}, 0, tmp_path / "logs", ctx=cold)
    assert any(event["type"] == "task_done" for event in events)
    assert not any(event["type"] == "restart_request" for event in events)


@pytest.mark.parametrize("draining", [False, True])
def test_update_lock_open_failure_releases_only_restart_before_effects(runtime, monkeypatch, draining):
    import errno
    from pathlib import Path

    from ouroboros.server_liveness import drain_worker_events
    from ouroboros.task_results import write_task_result
    from supervisor import git_ops, worker_chat_lane
    from tests._workspace_git import restart_checkout

    runtime.host.REPO_DIR = runtime.ctx.repo_dir = restart_checkout(runtime.root, monkeypatch)
    intent = accept(runtime)
    queued = enqueue(runtime, "after-failed-restart")
    _, delivered = worker(runtime, monkeypatch)
    runtime.workers.assign_tasks()
    assert delivered == [] and runtime.restart.agent_restart_holds(queued)
    write_task_result(runtime.root, "requester", "completed", task_attempt=1)
    if not draining:
        runtime.workers.RUNNING.pop("requester")

    def unexpected_effect(*args, **kwargs):
        pytest.fail("lock acquisition failure must precede checkout, teardown and exit")

    runtime.host.safe_restart = unexpected_effect
    runtime.host.kill_workers = unexpected_effect
    monkeypatch.setattr(runtime.server, "_begin_task_teardown", unexpected_effect)
    monkeypatch.setattr(runtime.server, "_request_restart_exit", unexpected_effect)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", runtime.root)
    lock_path = runtime.root / "locks" / "managed_update.lock"
    opens, escaped = [], []
    original_open = Path.open

    def open_lock(path, *args, **kwargs):
        if path == lock_path:
            opens.append(path)
            raise OSError(errno.EMFILE, "injected lock open failure", str(path))
        return original_open(path, *args, **kwargs)

    runtime.queue.RETURNS_NAMED["another-door"] = "managed_update"
    with monkeypatch.context() as fault:
        fault.setattr(Path, "open", open_lock)
        runtime.events.put({**intent, "phase": "ready"})
        try:
            drain_worker_events(runtime.events, runtime.host, [time.monotonic(), {}, 0, None],
                                on_restart=runtime.server._handle_restart_in_supervisor)
            if draining:
                assert runtime.server._pending_restart["request_id"] == intent["request_id"]
                runtime.workers.RUNNING.pop("requester")
                runtime.server._check_pending_restart_drain(runtime.host)
        except OSError as exc:
            escaped.append(str(exc))
    assert runtime.events.empty() and opens == [lock_path]
    runtime.server._check_pending_restart_drain(runtime.host)  # the filesystem fault has cleared
    print({"escaped": escaped, "intent": runtime.restart.agent_restart_snapshot(),
           "pending_restart": runtime.server._pending_restart})
    assert not runtime.restart.agent_restart_pending(), "a consumed ready event must not leave a permanent hold"
    assert escaped == []
    receipt = json.loads(runtime.queue.QUEUE_SNAPSHOT_PATH.read_text())["restart_intent"]
    assert receipt["request_id"] == intent["request_id"] and receipt["status"] == "released"
    assert receipt["reason"] == "finish first" and receipt["refusal"] == "restart_refused"
    assert runtime.queue.RETURNS_NAMED == {"another-door": "managed_update"}
    assert not runtime.server._pending_restart
    assert not runtime.restart.agent_restart_holds(queued)
    runtime.queue.RETURNS_NAMED.clear()  # remove only the fixture's unrelated door for the dispatch proof
    runtime.workers.assign_tasks()
    assert [row["id"] for row in delivered] == [queued["id"]]
    assert queued not in runtime.queue.PENDING
    from supervisor import message_bus
    from tests.conversation_carrier_support import install_lane_spare, lane_rows

    monkeypatch.setattr(runtime.workers, "_get_chat_agent", lambda: pytest.fail("the server constructed an agent"))
    monkeypatch.setattr(message_bus, "get_bridge", lambda: SimpleNamespace(send_chat_action=lambda *a, **k: None))
    spare = install_lane_spare(runtime.workers)
    worker_chat_lane.handle_chat_direct(7, "Main after failed Restart")
    [row] = [meta for meta in lane_rows(runtime.workers).values() if meta["task"]["text"] == "Main after failed Restart"]
    assert row["worker_id"] == spare.wid  # the released intent admits Main to the lane again
    runtime.workers.RUNNING.pop(row["task"]["id"])


@pytest.mark.parametrize("phase", ["checkout", "teardown", "export"])
def test_unknown_restart_effects_keep_independent_work_held(runtime, monkeypatch, phase):
    from ouroboros.task_results import write_task_result
    from supervisor import git_ops
    from tests._workspace_git import restart_checkout

    runtime.host.REPO_DIR = runtime.ctx.repo_dir = restart_checkout(runtime.root, monkeypatch)
    intent = accept(runtime)
    queued = enqueue(runtime, "after-unknown-restart")
    _, delivered = worker(runtime, monkeypatch)
    write_task_result(runtime.root, "requester", "completed", task_attempt=1)
    runtime.workers.RUNNING.pop("requester")
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", runtime.root)
    effects = []

    def checkout(**kwargs):
        effects.append("checkout")
        if phase == "checkout":
            raise OSError("checkout effects unknown")
        return True, ""

    def kill(**kwargs):
        effects.append("teardown")
        if phase == "teardown":
            raise OSError("teardown effects unknown")

    if phase == "export":
        publish = runtime.queue.publish_queue_snapshot
        monkeypatch.setattr(runtime.queue, "publish_queue_snapshot",
                            lambda reason: False if reason == "pre_restart_exit" else publish(reason))
    runtime.host.safe_restart, runtime.host.kill_workers = checkout, kill
    monkeypatch.setattr(runtime.server, "_begin_task_teardown", lambda **k: ("cancelled", "restart"))
    monkeypatch.setattr(runtime.server, "_managed_update_pending_kwargs", lambda: {})
    monkeypatch.setattr(runtime.server, "_planned_delegate_restart_transaction_id", "")
    monkeypatch.setattr(runtime.server, "_request_restart_exit", lambda: pytest.fail("no physical exit in test"))
    with pytest.raises(OSError, match="rollback-readable" if phase == "export" else f"{phase} effects unknown"):
        runtime.server._handle_restart_in_supervisor({**intent, "phase": "ready"}, runtime.host)
    assert effects == (["checkout"] if phase == "checkout" else ["checkout", "teardown"])
    assert runtime.restart.agent_restart_snapshot()["request_id"] == intent["request_id"]
    assert runtime.restart.agent_restart_pending() and runtime.restart.agent_restart_holds(queued)
    runtime.server._check_pending_restart_drain(runtime.host)
    runtime.workers.assign_tasks()
    assert delivered == [] and queued in runtime.queue.PENDING


@pytest.mark.parametrize("receipt_status", ["unconfirmed", "refused", "ready"])
def test_restart_receipt_status_reaches_registry_and_durable_trace(runtime, monkeypatch, receipt_status):
    from ouroboros import loop_tool_execution
    from ouroboros.observability import read_call_payload
    from ouroboros.task_finalization import _prior_tool_allows_quota_continue
    from ouroboros.tools import control_events
    from ouroboros.tools.registry import ToolRegistry
    from ouroboros.tools.tool_result import LegacyTextResultAdapter

    registry = ToolRegistry(repo_dir=runtime.root, drive_root=runtime.root)
    vars(registry._ctx).update(vars(runtime.ctx))
    runtime.ctx = registry._ctx
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **k: (True, ""))
    monkeypatch.setattr(control_events, "_PROMOTE_CONFIRM_TIMEOUT_SEC", 0)
    original_put, original_adapt = runtime.events.put_nowait, LegacyTextResultAdapter.from_text
    adapted, sent = [], []

    def put(event):
        original_put(event)
        if event.get("type") != "restart_request":
            return  # the real loop also publishes tool trace events on this bus
        sent.append(event)
        if receipt_status == "unconfirmed":
            return
        if receipt_status == "refused":
            runtime.queue.RETURNS_NAMED["fixture-door"] = "managed_update"
        runtime.server._handle_restart_in_supervisor(event, runtime.host)
        if receipt_status == "released":
            runtime.restart.release_agent_restart(event["request_id"], "fixture_pre_effect_refusal")
        elif receipt_status == "ready":
            runtime.server._handle_restart_in_supervisor({**event, "phase": "ready"}, runtime.host)

    def adapt(cls, tool_name, text):
        adapted.append((tool_name, text))
        return original_adapt(tool_name, text)

    monkeypatch.setattr(runtime.events, "put_nowait", put)
    monkeypatch.setattr(LegacyTextResultAdapter, "from_text", classmethod(adapt))
    rows = [loop_tool_execution._execute_single_tool(registry,
        {"id": f"restart-{index}", "function": {"name": "request_restart",
          "arguments": json.dumps({"reason": "finish first" if index == 0 else "ignored duplicate"})}},
        runtime.root / "logs", "requester") for index in range(2)]
    assert len(sent) == 1, rows
    request_id = sent[0]["request_id"]
    ok = receipt_status in {"accepted", "ready"}
    expected_status = "ok" if ok else "unavailable" if receipt_status == "unconfirmed" else "blocked"
    print({"receipt": receipt_status, "results": [(r["tool_result"].status, r["result_meta"]) for r in rows]})
    for row in rows:
        result = row["tool_result"]
        assert result.status == expected_status
        assert row["is_error"] is not ok
        trace = {"tool": row["fn_name"], **row["result_meta"]}
        assert _prior_tool_allows_quota_continue(trace) is (receipt_status != "unconfirmed")
        if receipt_status == "unconfirmed":
            assert result.meta["operation_outcome"] == "unknown"
            without_stamp = dict(result.meta)
            without_stamp.pop("operation_outcome")
            # The old producer already recorded the unknown ACK. An absent or
            # contradictory generic outcome does not turn it into a refusal.
            for meta in (without_stamp, {**without_stamp, "operation_outcome": "completed_no_effect"}):
                assert not _prior_tool_allows_quota_continue({**trace, "tool_result_meta": meta})
        if ok:
            assert result.text == ("Restart requested. Reason (the caller's own words): \"finish first\"."
                                   if row is rows[0] else "Restart requested. The previously acknowledged request is unchanged.")
        else:
            assert result.meta["request_id"] == request_id and result.meta["restart_status"] == receipt_status
            assert request_id in result.text
        manifest, payload, _ = read_call_payload(runtime.root, task_id="requester", call_id=row["trace_ref"]["call_id"])
        assert manifest["semantic_ok"] is ok and payload["semantic_ok"] is ok
        assert payload["result_meta"]["tool_result_status"] == expected_status
    if not ok:
        assert adapted == [], "native receipt facts must reach the loop without legacy text classification"
    settled = [json.loads(line) for line in (runtime.root / "logs" / "tools.jsonl").read_text().splitlines()]
    settled = [row for row in settled if row.get("tool_call_id") in {"restart-0", "restart-1"}]
    assert len(settled) == 2 and all(row["is_error"] is not ok for row in settled)
    if not ok:
        assert all(row["tool_result_meta"]["request_id"] == request_id for row in settled)
    if receipt_status == "unconfirmed":
        assert all(row["tool_result_meta"]["operation_outcome"] == "unknown" for row in settled)


def evolution_completion(runtime, monkeypatch):
    """A reviewed cycle requesting Restart, then the real pipeline/terminal handler."""
    from ouroboros import agent_task_pipeline as pipeline
    from ouroboros.tools import control_runtime
    from supervisor import evolution_lifecycle as evolution
    from supervisor.events_evolution_done import _handle_evolution_task_done

    monkeypatch.setattr(evolution, "_STOP_LATCH", {"stopped": False})
    runtime.state.save_state({"owner_chat_id": 0, "evolution_mode_enabled": True, "evolution_owner_stopped": False})
    campaign = evolution.start_evolution_campaign("fixture cycle", source="owner")
    tx = evolution.begin_evolution_transaction("requester", cycle=1, campaign=campaign)
    assert evolution.record_evolution_commit(campaign["id"], tx["transaction_id"], "requester", "a" * 40)["ok"]
    runtime.ctx.current_task_type = "evolution"
    runtime.ctx.last_reviewed_commit_sha = "a" * 40
    runtime.ctx.task_metadata = {"evolution_transaction": tx}
    monkeypatch.setattr(control_runtime, "run_cmd", lambda args, **k: "" if "status" in args else "a" * 40)
    task = runtime.workers.RUNNING["requester"]["task"]
    task.update(type="evolution", metadata=runtime.ctx.task_metadata, chat_id=0, text="fixture cycle")
    intent = accept(runtime)
    monkeypatch.setattr(runtime.workers, "get_event_q", lambda: runtime.events)
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *a, **k: None)
    monkeypatch.setattr("ouroboros.evolution_checkpoints.append_evolution_checkpoint", lambda *a, **k: None)
    monkeypatch.setattr(evolution, "_cleanup_worktree_after_cycle",
                        lambda row, *a: row.update(cleanup_status="already_clean"))
    runtime.host.REPO_DIR = runtime.root

    def finish(status="completed", *, dispatch=False):
        if status == "completed":
            events = []
            pipeline.emit_task_results(SimpleNamespace(drive_root=runtime.root, repo_dir=runtime.root), None, None,
                events, task, "Finished cycle", {"rounds": 1}, {"tool_calls": [], "reasoning_notes": []},
                0, runtime.root / "logs", ctx=runtime.ctx)
            assert not any(row["type"] == "restart_request" for row in events), "evolution's authority owns readiness"
            terminal = next(row for row in events if row["type"] == "task_done")
        else:  # supervisor/reaper terminal: publish failure before consuming its event
            from ouroboros.task_results import write_task_result
            from ouroboros.outcomes import terminal_outcome_axes

            terminal = {"type": "task_done", "task_id": "requester", "task_type": "evolution", "status": status,
                "metadata": task["metadata"], "outcome_axes": terminal_outcome_axes(
                    lifecycle=status, execution="failed", reason_code="fixture_terminal_failure")}
            write_task_result(runtime.root, "requester", status, task_attempt=1, outcome_axes=terminal["outcome_axes"])
        _handle_evolution_task_done(runtime.host, evt=terminal, task_id="requester", task=task,
            task_done_event=terminal, outcome_axes=terminal["outcome_axes"], cost=None, rounds=1)
        if dispatch:
            from supervisor.events_task_done import _finish_task_done_dispatch
            from ouroboros.task_results import load_task_result

            _finish_task_done_dispatch(terminal, runtime.host, task_id="requester", worker_id=None,
                task=task, final_task_result=load_task_result(runtime.root, "requester"), task_done_event=terminal)
        else:
            runtime.workers.RUNNING.pop("requester")
        return terminal

    return intent, tx, finish


@pytest.mark.parametrize("decision", ["auto_off", "auto_off_unknown", "owner_stopped"])
def test_evolution_completion_without_restart_releases_exact_intent(runtime, monkeypatch, decision):
    from supervisor import evolution_lifecycle as evolution

    intent, tx, finish = evolution_completion(runtime, monkeypatch)
    queued = enqueue(runtime, "after-evolution")
    _, delivered = worker(runtime, monkeypatch)
    monkeypatch.setattr(runtime.server, "_perform_supervisor_restart", lambda *a, **k: pytest.fail("Restart refused"))
    monkeypatch.setenv("OUROBOROS_EVOLUTION_AUTO_RESTART", "false" if decision.startswith("auto_off") else "true")
    if decision == "auto_off_unknown":
        monkeypatch.setattr(evolution, "check_evolution_authority", lambda **k: {"ok": False, "reason": "state_lock_unavailable"})
    elif decision == "owner_stopped":
        runtime.state.update_state(lambda state: state.update(evolution_owner_stopped=True))
    elif decision == "no_commit":
        assert evolution.update_evolution_transaction("requester", commit_sha="", commit_receipt={})
    finish()
    runtime.server._check_pending_restart_drain(runtime.host)
    print({"decision": decision, "intent": runtime.restart.agent_restart_snapshot()})
    assert not runtime.restart.agent_restart_pending()
    receipt = json.loads(runtime.queue.QUEUE_SNAPSHOT_PATH.read_text())["restart_intent"]
    assert receipt["status"] == "released" and receipt["request_id"] == intent["request_id"]
    assert runtime.events.empty() and not runtime.server._pending_restart
    if decision.startswith("auto_off"):
        marker = json.loads((runtime.root / "state/pending_restart_verify.json").read_text())
        assert marker["evolution_claim"]["transaction_id"] == tx["transaction_id"]
        assert marker["expected_sha"] == "a" * 40 and marker["reason"] == "finish first"
    runtime.workers.assign_tasks()
    assert [row["id"] for row in delivered] == [queued["id"]]


@pytest.mark.parametrize("fault", ["stop_unknown", "marker_error", "adoption_unconfirmed"])
def test_evolution_completion_retries_unknown_decision_on_existing_restart_tick(runtime, monkeypatch, fault):
    from ouroboros import body_adoption
    from ouroboros.server_liveness import drain_worker_events
    from supervisor import evolution_lifecycle as evolution

    intent, _, finish = evolution_completion(runtime, monkeypatch)
    queued = enqueue(runtime, "after-evolution")
    _, delivered = worker(runtime, monkeypatch)
    requested = []
    monkeypatch.setenv("OUROBOROS_EVOLUTION_AUTO_RESTART", "true")
    monkeypatch.setattr(runtime.server, "_perform_supervisor_restart", lambda *a, **k: requested.append(k))
    with monkeypatch.context() as failure:
        if fault == "authority_unknown":
            failure.setattr(evolution, "check_evolution_authority", lambda **k: {"ok": False, "reason": "state_lock_unavailable"})
        elif fault == "stop_unknown":
            failure.setattr(evolution, "evolution_stop_reason", lambda *a: "panic_flag_unknown")
        elif fault == "marker_error":
            (runtime.root / "state/pending_restart_verify.json").unlink()  # the accepted intent still owns the caller's reason
            def write(*a, **k):
                raise OSError("injected evolution marker write failure")
            failure.setattr(evolution, "write_pending_restart_marker", write)
        else:
            failure.setattr(body_adoption, "authorize_for_task", lambda *a, **k: False)
        finish()
        runtime.server._check_pending_restart_drain(runtime.host)
        runtime.workers.assign_tasks()
        assert runtime.restart.agent_restart_pending() and runtime.restart.agent_restart_holds(queued)
        assert delivered == [] and runtime.events.empty() and requested == []
    runtime.server._check_pending_restart_drain(runtime.host)  # no duplicate task_done or model replay
    print({"recovered_fault": fault, "queued_restart_events": runtime.events.qsize()})
    assert not runtime.events.empty(), "a transient refusal must have an executable retry after it clears"
    event = runtime.events.get_nowait()
    assert event["request_id"] == intent["request_id"] and event["task_attempt"] == 1
    assert event["reason"] == "finish first" and event["evolution_restart"] is True
    # A successful put is not a consumed ready event. The same host-owned intent
    # remains executable if delivery was lost; duplicate delivery still performs once.
    runtime.server._check_pending_restart_drain(runtime.host)
    assert not runtime.events.empty(), "queue publication alone must not retire the ready-event retry"
    repeated = runtime.events.get_nowait()
    keys = ("request_id", "task_id", "task_attempt", "phase", "reason", "evolution_restart")
    assert {key: repeated[key] for key in keys} == {key: event[key] for key in keys}
    runtime.events.put(event)
    runtime.events.put(repeated)
    drain_worker_events(runtime.events, runtime.host, [time.monotonic(), {}, 0, None],
                        on_restart=runtime.server._handle_restart_in_supervisor)
    assert requested == [{"restart_reason": "finish first", "evolution_restart": True}]
    assert runtime.restart.agent_restart_holds(queued) and queued in runtime.queue.PENDING


def test_restart_drain_tells_the_owner_how_many_tasks_it_waits_for_and_logs_their_ids(monkeypatch, caplog, tmp_path):
    """Audit 05.11 item 8: the drain row in Main says how many tasks it waits for; their ids go to one log line."""
    import logging
    import uuid

    from ouroboros import server_restart

    monkeypatch.setattr(server_restart, "_started_restart_work", lambda: {})
    monkeypatch.setattr("ouroboros.config.get_restart_drain_max_sec", lambda: 600)
    for live, words in ((["task-b", "task-a"], "2 running tasks"), (["task-a"], "1 running task")):
        monkeypatch.setattr(server_restart, "_AGENT_RESTART", {})
        sent = []
        server = SimpleNamespace(uuid=uuid, time=time, log=server_restart.log, _pending_restart={},
                                 _live_running_task_ids=lambda ctx, live=live: list(live),
                                 _perform_supervisor_restart=lambda *a, **k: pytest.fail("the drain comes first"))
        ctx = SimpleNamespace(load_state=lambda: {"owner_chat_id": 1}, REPO_DIR=tmp_path, DRIVE_ROOT=tmp_path,
                              send_with_budget=lambda chat, text, **kwargs: sent.append(text))
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=server_restart.log.name):
            server_restart._handle_restart_in_supervisor(server, {"reason": "body update"}, ctx)
        drain = [text for text in sent if text.startswith("⏳ Restart drain:")]
        assert drain == [f"⏳ Restart drain: waiting up to 600s for {words} to finish."]
        assert not any(task in drain[0] for task in live), "no task id in the owner's feed"
        assert ", ".join(sorted(live)) in caplog.text
        assert server._pending_restart["request_id"]
