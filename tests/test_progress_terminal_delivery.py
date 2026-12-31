"""The host's task ending follows ordered progress and the answer it owes."""

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from ouroboros import agent_task_pipeline, delegate_resume, dialogue_retry, store, terminal_projection
from ouroboros.post_task_checkpoint import project_replica_task_result_fields, set_root_post_task_checkpoint
from ouroboros.project_dialogue import build_owner_message_ref
from ouroboros.task_finalization import UNREGISTERED_FINAL_DELIVERY, OWED_UNREGISTERED, register_final_answer_owed
from ouroboros.task_results import load_task_result, write_task_result
from supervisor import events_chat_delivery, message_bus, progress_delivery, queue, terminal_delivery, worker_process, workers
from supervisor.event_observation import ObservedEventQueue
from supervisor.worker_chat_lane import conversation_exception_terminal
from tests._chat_delivery import host as _host
from tests._dialogue import chat_rows, progress_rows
from tests.test_progress_delivery import _answer, _step, _sweep
from tests.test_retry_ending import _lose_running, _retry, root as _retry_root
from tests.test_telegram_notifications import _load as telegram_notifier

host = _host  # register the shared real-bus fixture without shadowing an import
retry_root = _retry_root


@pytest.fixture
def ownership(host, monkeypatch):
    """Switch only the authoritative observations, not delivery or projection."""
    owner = SimpleNamespace(serving=True, producer=False, bus=host.wire)
    monkeypatch.setattr(queue, "owns_live_queue", lambda root: owner.serving and str(root) == str(host.root))
    monkeypatch.setattr(queue, "INITIALIZED", True)
    monkeypatch.setattr(queue, "task_settlement_liveness", lambda _tid: owner.producer)
    monkeypatch.setattr(workers, "get_event_q", lambda *, create: owner.bus)
    return owner


@pytest.mark.parametrize("registration_refused", [False, True])
def test_failed_turn_waits_for_earlier_step_even_after_storage_recovers(host, ownership, monkeypatch, registration_refused):
    tid = "failed-turn"
    ref = build_owner_message_ref(chat_id=1, client_message_id="cm-error", ts="2026-01-01T00:00:00Z", text="go")
    task = {"id": tid, "type": "task", "chat_id": 1, "_attempt": 1, "_is_direct_chat": True,
            "_execution_owner": {"lane": "conversation", "task_id": tid, "task_attempt": 0},
            "_conversation_prepare": {"quiet": False},
            "metadata": {"_host_operation": True, "origin_message_ref": ref}}
    runner = SimpleNamespace(env=SimpleNamespace(drive_root=host.root, drive_path=lambda name: host.root / name))
    connector = []
    monkeypatch.setattr(message_bus, "publish_event", lambda _topic, payload: connector.append(payload))

    def failed_body(*_args):
        raise RuntimeError("synthetic unexpected failure")

    monkeypatch.setattr(worker_process, "_run_task_body", failed_body)
    assert _step(host, tid, ancestry=(tid,)) > 0
    ownership.producer = True
    register = terminal_delivery.register_pending_delivery
    observations = []

    def observe_exception_registration(root, final, **kwargs):
        # The exception path may not register before the failed result wins its store transition.
        stored = load_task_result(root, tid)
        observations.append((stored["status"], stored.get(UNREGISTERED_FINAL_DELIVERY),
                             terminal_projection.settle_terminal_projection(root, tid, task=task)))
        return register(root, final, **kwargs)

    # SQLite is writable again while P is still in its ordered retry buffer.
    with monkeypatch.context() as race, (store.name_lock(host.root, "terminal_deliveries.json.lock", timeout_sec=0)
          if registration_refused else nullcontext()), store.acquisition_budget(0):
        race.setattr(terminal_delivery, "register_pending_delivery", observe_exception_registration)
        with pytest.raises(RuntimeError, match="synthetic unexpected failure"):
            worker_process.run_worker_task(runner, task, wid=1, out_q=host.wire,
                                           repo_dir=str(host.root), drive_root=str(host.root))
    ownership.producer = False
    assert load_task_result(host.root, tid)["status"] == "failed"
    event = host.wire.get_nowait()
    assert event["system_type"] == "task_error"
    assert not events_chat_delivery._handle_send_message(event, host.ctx)
    assert host.frames == connector == [] and not any(row.get("task_id") == tid for row in chat_rows(host.root))
    did = event["delivery_id"]
    host.wire.release_delivery(did)
    assert observations == [("failed", {"task_attempt": 0, "delivery_id": did}, "deferred")]
    assert did == terminal_delivery.delivery_id_for(tid, event["text"])
    assert event["task_attempt"] == 0  # the producing attempt travels in the outbox, not a new System-row wire field
    assert event["progress_meta"]["task_terminal_status"] == "failed"
    assert event["progress_meta"]["origin_message_ref"] == ref
    assert [row["delivery_id"] for row in terminal_delivery.pending_deliveries(host.root)] == (
        [] if registration_refused else [did])

    assert dialogue_retry.drain() == 1
    assert _sweep(host) == [did]
    assert _sweep(host) == []
    events_chat_delivery._handle_send_message(dict(event), host.ctx)  # buffered copy must not send again
    assert [row["text"] for row in progress_rows(host.root)] == ["earlier step"]
    row, summary = [row for row in chat_rows(host.root) if row.get("task_id") == tid]
    assert summary["type"] == "task_summary"
    frame, = host.frames
    assert (row["text"], row["direction"], row["type"], row["chat_id"], row["delivery_id"]) == (
        event["text"], "system", "task_error", 1, did)
    assert row["origin_message_ref"] == ref and row["task_terminal_status"] == "failed"
    assert frame["content"] == event["text"] and frame["task_terminal_status"] == "failed"
    outbound, = connector
    assert (outbound["text"], outbound["role"], outbound["system_type"], outbound["task_id"]) == (
        event["text"], "system", "task_error", tid)


def test_a_quiet_conversation_failure_has_no_owed_reply(host):
    tid = "quiet-turn"
    runner = SimpleNamespace(env=SimpleNamespace(drive_root=host.root, drive_path=lambda name: host.root / name))
    assert _step(host, tid, ancestry=(tid,))
    conversation_exception_terminal(runner, {"id": tid, "chat_id": 1}, RuntimeError("quiet"),
                                    host.wire, host.root, quiet=True)
    assert load_task_result(host.root, tid)["status"] == "failed"
    assert terminal_delivery.pending_deliveries(host.root) == [] and host.wire.empty()


@pytest.mark.parametrize("executor,origin,still_busy", [
    ("worker", "model_final", False), ("inline_degraded", "host_notice", False),
    ("inline_degraded", "model_final", True),
])
def test_direct_retry_keeps_its_one_answer_when_the_synthesis_claim_is_busy(
        host, retry_root, monkeypatch, executor, origin, still_busy):
    from ouroboros import agent, post_task_checkpoint as phase
    from supervisor import events
    from tests._task_done_host import task_done_host

    env, task, _, _ = _retry(retry_root, direct_start=0)
    tid = task["id"]
    task["_execution_owner"]["executor"] = executor
    monkeypatch.setattr(agent_task_pipeline, "in_worker_process", lambda: executor == "worker")
    _lose_running(env, task, monkeypatch)
    writer, at_claim = phase.write_task_result, []

    def unavailable(*args, **kwargs):
        raise store.StoreBusy("result write", reason="contention")

    def busy(*args, **kwargs):
        if kwargs.get("root_phase_checkpoint", {}).get("post_task_synthesis") == "running":
            at_claim.append(load_task_result(host.root, tid, strict=True))
            if still_busy:
                fault.setattr("ouroboros.task_results.write_task_result", unavailable)
            raise store.StoreBusy("synthesis claim", reason="contention")
        return writer(*args, **kwargs)

    def finish(_runner, turn, _drive, endpoint, *_):
        answer = ("Harvested.", {"rounds": 1, "terminal_origin": origin}, {"tool_calls": []})
        if origin == "host_notice":
            answer = agent._task_exception_terminal(env, turn, RuntimeError("earlier failure"), env.drive_path("logs"))
        agent_task_pipeline.emit_task_results(env, None, None, [], turn, *answer, 0.0, env.drive_path("logs"),
                                              event_queue=endpoint)

    with monkeypatch.context() as fault:
        fault.setattr(phase, "write_task_result", busy)
        fault.setattr(worker_process, "_run_task_body", finish)
        worker_process.run_worker_task(SimpleNamespace(env=env), task, wid=1, out_q=host.wire,
                                       repo_dir=str(host.root), drive_root=str(host.root))
    row = load_task_result(host.root, tid, strict=True)
    assert at_claim == [row] and row["root_phase_checkpoint"]["post_task_synthesis"] == "pending_once"
    status = "completed" if origin == "model_final" else "failed"
    assert (row["status"], row["task_attempt"], row["terminal_origin"]) == (status, 2, origin)
    assert ("Harvested." if origin == "model_final" else "earlier failure") in row["result"]
    frames = [host.wire.get_nowait() for _ in range(host.wire.qsize())]
    final, = [e for e in frames if e["type"] == "send_message"]
    done, = [e for e in frames if e["type"] == "task_done"]
    assert (done["status"], done["worker_id"], done["execution_owner"]) == (status, 1, row["execution_owner"])
    assert final.get("terminal_record", final["text"]) == row["result"] and final["task_attempt"] == 2
    assert terminal_delivery.terminal_answer_receipts(host.root, tid)["owed_delivery_ids"] == [final["delivery_id"]]
    assert events_chat_delivery._handle_send_message(final, host.ctx)
    host.wire.release_delivery(final["delivery_id"])
    # The inline thread has already removed its slot. Only this event can retire RUNNING.
    sent, pushed = [], []
    ctx = task_done_host(host.root, sent, pushed)
    ctx.RUNNING[tid] = {"task": task, "worker_id": 1, "attempt": 2, "lane": "conversation"}
    if executor == "worker":
        ctx.WORKERS[1] = SimpleNamespace(busy_task_id=tid)
    monkeypatch.setattr(events, "_checkpoint_coop_roots_on_root_done", lambda *_: None)
    monkeypatch.setattr("supervisor.update_merge.abort_orphaned_assisted_tx", lambda *_: None)
    monkeypatch.setattr("supervisor.update_merge.release_assisted_writer_gate_after_task", lambda *_: None)
    events._handle_task_done(done, ctx)
    assert tid not in ctx.RUNNING and not sent
    assert not ctx.WORKERS or ctx.WORKERS[1].busy_task_id is None
    assert [e["status"] for e in pushed if e["type"] == "task_done"] == [status]
    assert load_task_result(host.root, tid, strict=True)["terminal_time"] == row["terminal_time"]
    assert [f["content"] for f in host.frames if f["type"] == "chat"] == [final["text"]]
    assert _sweep(host) == []


@pytest.mark.parametrize("held,case", [
    (False, "current"), (False, "inline"), (False, "superseded"), (False, "stop"), (False, "foreign_end"),
    (True, "current"), (True, "quiet"), (True, "inline"), (True, "superseded"),
    (True, "missing_handoff"), (True, "pause"), (True, "earlier_end"),
])
def test_direct_retry_before_running_only_the_winning_failure_can_reply(host, retry_root, monkeypatch, held, case):
    from ouroboros import deployment_extensions as deployment
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.terminal_time import task_attempt_witness
    from supervisor import worker_chat_lane

    env, task, _, prior = _retry(retry_root, direct_start=0)
    tid = task["id"]
    task["_conversation_prepare"]["quiet"] = case == "quiet"
    if case == "superseded":
        from supervisor.task_admission import record_project_dispatch_possible

        assert record_project_dispatch_possible({**task, "_attempt": 3})
    elif case == "missing_handoff":
        task.pop("_phase_generation")
    elif case == "inline":
        task["_execution_owner"]["executor"] = "inline_degraded"
    elif case == "foreign_end":
        write_task_result(host.root, tid, "completed", task_attempt=2, _terminal_observed=True,
                          execution_owner={**task["_execution_owner"], "executor": "inline_degraded"})
    elif case == "earlier_end":
        write_task_result(host.root, tid, "completed", _terminal_observed=True, result="First answer")
    elif case == "stop":
        write_task_result(host.root, tid, "cancelled", task_attempt=2, _cancel_observed=True,
                          execution_owner=task["_execution_owner"])
    elif case == "pause":
        write_task_result(host.root, tid, "interrupted", budget_pause={
            "state": "paused", "task_attempt": 2, "pause_id": "park", "source_ref": {"path": "pause"}})
    before = load_task_result(host.root, tid, strict=True)

    # The carrier's first check passed. The second, inside handle_task, refuses before the running write.
    monkeypatch.setattr(worker_chat_lane, "prepare_conversation_task", lambda _, t, *a, **kw: t.pop("_conversation_prepare"))
    monkeypatch.setattr(deployment, "hold_reason", lambda: "")
    monkeypatch.setattr(deployment, "hold_text", lambda: "Required extension unavailable.")
    error = PhysicalDispatchInterrupted(deployment.HOLD_REASON) if held else RuntimeError("early failure")
    error.before_task_start = True

    def refuse(_task):
        raise error

    runner = SimpleNamespace(env=env, handle_task=refuse)
    with (nullcontext() if case == "inline" else pytest.raises(type(error))) as caught:
        worker_process.run_worker_task(runner, task, wid=1, out_q=host.wire,
                                       repo_dir=str(host.root), drive_root=str(host.root))
    assert caught is None or caught.value is error
    row = load_task_result(host.root, tid, strict=True)
    if case not in ("current", "quiet", "inline"):
        assert row == before and host.wire.empty() and not terminal_delivery.pending_deliveries(host.root, strict=True)
        return
    assert (row["status"], row["reason_code"]) == ("failed", deployment.HOLD_REASON if held else "task_exception")
    assert row["terminal_origin"] == "host_notice"
    assert row["task_attempt"] == 2 and row["execution_owner"] == task["_execution_owner"]
    assert prior["started_at"] and row.get("started_at") is None
    assert row["terminal_time"]["attempt"] == task_attempt_witness(row)
    if case == "quiet":
        assert UNREGISTERED_FINAL_DELIVERY not in row
        assert host.wire.empty() and not terminal_delivery.pending_deliveries(host.root, strict=True)
        return
    final = host.wire.get_nowait()
    assert (final["system_type"], final["task_attempt"]) == ("task_not_started" if held else "task_error", 2)
    if case == "inline":
        done = host.wire.get_nowait()
        assert (done["type"], done["status"], done["execution_owner"]) == ("task_done", "failed", row["execution_owner"])
    assert row[UNREGISTERED_FINAL_DELIVERY] == {"task_attempt": 2, "delivery_id": final["delivery_id"]}
    assert terminal_delivery.terminal_answer_receipts(host.root, tid)["owed_delivery_ids"] == [final["delivery_id"]]
    assert events_chat_delivery._handle_send_message(final, host.ctx)
    host.wire.release_delivery(final["delivery_id"])
    assert [f["content"] for f in host.frames if f["type"] == "chat"] == [final["text"]]
    # Even an identical existing failure belongs to the first writer.
    conversation_exception_terminal(runner, task, error, host.wire, host.root)
    assert host.wire.empty() and not terminal_delivery.pending_deliveries(host.root, strict=True)


@pytest.mark.parametrize("ending", ["registered", "uninsured", "store-refused", "no-local-answer", "restart"])
def test_caught_loop_exception_records_failure_without_publishing_a_guessed_answer(host, ownership, monkeypatch, ending):
    from ouroboros import agent as agent_module, outcomes, task_continuation

    class InterruptedBeforeFinal(BaseException):
        pass

    tid = "caught-loop-exception"
    task = {"id": tid, "root_task_id": tid, "chat_id": 1, "type": "task", "_attempt": 7,
            "_is_direct_chat": True, "_skip_post_task_synthesis": True, "text": "Go", "metadata": {}}
    if ending == "no-local-answer":
        task.update(type="presence", _presence_turn=True)
    write_task_result(host.root, tid, "running", chat_id=1, task_attempt=7)
    monkeypatch.setattr(agent_module.OuroborosAgent, "_log_worker_boot_once", lambda *_: None)
    runner = agent_module.OuroborosAgent(agent_module.Env(host.root, host.root), event_queue=host.wire)
    monkeypatch.setattr(agent_module, "validate_task_authority_sources", lambda *_: None)
    monkeypatch.setattr(runner, "_emit_live_log", lambda *_, **__: None)
    monkeypatch.setattr(runner, "_start_task_heartbeat_loop", lambda *_: None)
    monkeypatch.setattr(runner, "_prepare_task_context", lambda *_: (runner.tools._ctx, [], {}))

    def run_loop(**_):
        raise RuntimeError("loop failed before choosing its terminal frame")

    before = []

    def before_final(*_, **__):
        failed = load_task_result(host.root, tid)
        before.append((failed["status"], failed["reason_code"], failed.get(UNREGISTERED_FINAL_DELIVERY),
                       terminal_projection.settle_terminal_projection(host.root, tid), host.wire.empty(),
                       [row for row in chat_rows(host.root) if row.get("task_id") == tid]))
        if ending == "restart":
            raise InterruptedBeforeFinal()

    order = []

    def result_busy(*_, **__):
        order.append("result-refused")
        raise store.StoreBusy("selected result write refused", reason="contention")

    monkeypatch.setattr(agent_module, "run_llm_loop", run_loop)
    monkeypatch.setattr(task_continuation, "capture_review_continuation_from_state", before_final)
    monkeypatch.setattr(agent_task_pipeline, "_record_task_facts", lambda *_, **__: None)
    if ending == "store-refused":
        assert _step(host, tid, ancestry=(tid,))
        monkeypatch.setattr(agent_task_pipeline, "write_task_result", result_busy)
    sent = []
    put = host.wire.put

    def observe_put(event):
        put(event)
        if event["type"] == "send_message":
            order.append("final-queued")
            sent.append((event, load_task_result(host.root, tid).get(UNREGISTERED_FINAL_DELIVERY),
                         [row["delivery_id"] for row in terminal_delivery.pending_deliveries(host.root)]))

    monkeypatch.setattr(host.wire, "put", observe_put)
    ownership.producer = True
    events = []
    if ending == "restart":
        with pytest.raises(InterruptedBeforeFinal):
            runner._handle_task_scoped(task)
        ownership.bus = ObservedEventQueue()
    else:
        with (store.name_lock(host.root, "terminal_deliveries.json.lock", timeout_sec=0)
              if ending in {"uninsured", "store-refused"} else nullcontext()), store.acquisition_budget(0):
            events = runner._handle_task_scoped(task)
    ownership.producer = False
    undecided = {"task_attempt": 7, "delivery_id": None}
    assert before == [("failed", "task_exception", undecided, "deferred", True, [])]
    stored = load_task_result(host.root, tid)
    assert stored["status"] == "failed" and stored["task_attempt"] == 7 and stored["reason_code"] == "task_exception"
    if ending == "store-refused":
        assert order == ["final-queued", "result-refused"]
    assert UNREGISTERED_FINAL_DELIVERY not in outcomes.public_task_result(stored)
    if ending in {"registered", "uninsured", "store-refused"}:
        (final, marker_at_put, owed_at_put), = sent
        did = final["delivery_id"]
        assert marker_at_put == undecided and owed_at_put == ([did] if ending == "registered" else [])
        assert stored.get(UNREGISTERED_FINAL_DELIVERY) == {
            "registered": None, "uninsured": {"task_attempt": 7, "delivery_id": did}, "store-refused": undecided,
        }[ending]
        assert final["role"] == "system" and final["task_attempt"] == 7 and host.wire.delivery_outstanding(did)
        assert terminal_projection.settle_terminal_projection(host.root, tid) == "deferred"
        if ending == "store-refused":
            queued = host.wire.get_nowait()
            assert queued["delivery_id"] == did
            assert terminal_projection.settle_terminal_projection(host.root, tid) == "deferred"  # taken, not ACKed
            with store.name_lock(host.root, "terminal_deliveries.json.lock", timeout_sec=0), store.acquisition_budget(0):
                assert not events_chat_delivery._handle_send_message(queued, host.ctx)
            host.wire.release_delivery(did)
            assert not host.wire.delivery_outstanding(did) and terminal_delivery.pending_deliveries(host.root) == []
            assert terminal_projection.settle_terminal_projection(host.root, tid) == "deferred"  # fence owns F now
            assert [row for row in chat_rows(host.root) if row.get("task_id") == tid] == []
            assert dialogue_retry.drain() == 1 and _sweep(host) == [did]
            assert _sweep(host) == []
            events_chat_delivery._handle_send_message(dict(queued), host.ctx)  # returning worker's copy
            terminal_projection.reconcile_terminal_projections(host.root)
            assert [row["text"] for row in progress_rows(host.root)] == ["earlier step"]
            answer, summary = [row for row in chat_rows(host.root) if row.get("task_id") == tid]
            assert answer["delivery_id"] == did and summary["type"] == "task_summary"
    else:
        assert not sent and all(event["type"] != "send_message" for event in events)
        assert terminal_delivery.pending_deliveries(host.root) == []
        if ending == "restart":
            successor, ownership.bus = ownership.bus, object()  # unobservable is different from an empty queue
            assert terminal_projection.settle_terminal_projection(host.root, tid) == "deferred"
            ownership.bus = successor
            successor.put(_answer(host, f"{tid}-neighbor"))  # another task's send cannot hold this summary
        assert terminal_projection.settle_terminal_projection(host.root, tid) == "settled"
        summary, = [row for row in chat_rows(host.root) if row.get("task_id") == tid]
        if ending == "no-local-answer":
            assert stored.get(UNREGISTERED_FINAL_DELIVERY) is None and "terminal_delivery" not in summary
        else:
            assert stored[UNREGISTERED_FINAL_DELIVERY] == undecided
            assert summary["terminal_delivery"]["state"] == "unknown"


def test_projection_cannot_publish_from_an_older_exception_decision(host, ownership, monkeypatch):
    tid = "deciding-exception"
    final = _answer(host, tid)
    write_task_result(host.root, tid, "failed", chat_id=1, task_attempt=7,
                      **{UNREGISTERED_FINAL_DELIVERY: {"task_attempt": 7, "delivery_id": None}})

    def complete_handoff(_tid):
        write_task_result(host.root, tid, "failed",
                          **{UNREGISTERED_FINAL_DELIVERY: {"task_attempt": 7, "delivery_id": final["delivery_id"]}})
        host.wire.put(final)
        return False  # producer is past, but the fresh result now names a queued F

    with monkeypatch.context() as during_read:
        during_read.setattr(queue, "task_settlement_liveness", complete_handoff)
        assert terminal_projection.settle_terminal_projection(host.root, tid) == "deferred"
    assert host.wire.delivery_outstanding(final["delivery_id"])
    assert terminal_projection.settle_terminal_projection(host.root, tid) == "deferred"
    assert not any(row.get("task_id") == tid for row in chat_rows(host.root))


@pytest.mark.parametrize("publication_gated", [False, True])
def test_completed_checkpoint_and_telegram_wait_for_an_unregistered_answer(host, ownership, monkeypatch, publication_gated):
    """Use the real checkpoint, terminal projection, sender and notifier; only Telegram transport is synthetic."""
    tid = "root-with-debt"
    task = {"id": tid, "root_task_id": tid, "chat_id": 1, "type": "task", "_attempt": 7,
            "_is_direct_chat": publication_gated}
    text = "the exact answer"
    did = terminal_delivery.delivery_id_for(tid, text)
    env = SimpleNamespace(drive_root=host.root, repo_dir=host.root, drive_path=lambda name: host.root / name)
    write_task_result(host.root, tid, "running", task_attempt=7, chat_id=1)
    assert _step(host, tid, ancestry=(tid,)) > 0
    nt = telegram_notifier()
    calls = []

    async def push(_api, _chat, _text, *, event, **_kw):
        calls.append(event["task_id"])
        return "sent", None

    monkeypatch.setattr(nt, "_push_notification", push)
    api = SimpleNamespace(get_state_dir=lambda: str(host.root / "state" / "skills" / "telegram-bridge"))
    state = {"notified_task_ids": []}

    def poll():
        asyncio.run(nt._check_tasks_notify(api, {"TELEGRAM_NOTIFY_TASKS": "on"}, 42, state, "en"))

    def rows():
        return [row for row in chat_rows(host.root) if row.get("task_id") == tid]

    def complete_before_put():
        assert not host.wire.delivery_outstanding(did)
        assert load_task_result(host.root, tid)[UNREGISTERED_FINAL_DELIVERY] == {"task_attempt": 7, "delivery_id": did}
        ownership.serving = False  # worker's immediate callback; its process cannot prove local absence
        checkpoint = set_root_post_task_checkpoint(env, task, "completed", event_queue=host.wire, strict=True)
        assert checkpoint["root_phase_checkpoint"]["post_task_synthesis"] == "completed"
        poll()
        assert not rows() and calls == [] and state["notified_task_ids"] == []
        ownership.serving = True
        waits = {}
        assert terminal_projection.settle_terminal_projection(host.root, tid, waits=waits) == "deferred"
        assert waits == {"on": "live_terminal_answer"}  # even the serving process sees producer, not a quiet bus

    def publication(effect, *args, wait=False, **kwargs):
        saved = effect(*args, **kwargs)
        if wait:  # canonical result has committed, but the gated producer has not performed its first live put
            complete_before_put()
        return saved

    monkeypatch.setattr(delegate_resume, "answer_publication", lambda _ctx: publication if publication_gated else None)
    monkeypatch.setattr(agent_task_pipeline, "in_worker_process", lambda: False)
    monkeypatch.setattr(agent_task_pipeline, "_run_post_task_processing_async", lambda *_a, **_kw: (
        None if publication_gated else complete_before_put()))
    pending = []
    ownership.producer = True
    with store.name_lock(host.root, "terminal_deliveries.json.lock", timeout_sec=0), store.acquisition_budget(0):
        agent_task_pipeline.emit_task_results(env, None, None, pending, task, text,
            {"terminal_origin": "model_final"}, {"tool_calls": [], "reasoning_notes": []}, 0.0, host.root / "logs",
            ctx=SimpleNamespace(), event_queue=host.wire)
        # The checkpoint closed before the first put. Both paths now leave F
        # with the returning worker; exercise the real bus at that handoff.
        assert not host.wire.delivery_outstanding(did)
        assert terminal_projection.settle_terminal_projection(host.root, tid) == "deferred"  # producer owns F
        final, = [row for row in pending if row["type"] == "send_message"]
        assert final["delivery_id"] == did
        host.wire.put(final)
        ownership.producer = False
        assert host.wire.delivery_outstanding(did)
        assert terminal_projection.settle_terminal_projection(host.root, tid) == "deferred"  # queued
        final = host.wire.get_nowait()
        assert final["delivery_id"] == did
        assert terminal_projection.settle_terminal_projection(host.root, tid) == "deferred"  # taken, not acknowledged
        assert not events_chat_delivery._handle_send_message(final, host.ctx)
        host.wire.release_delivery(did)
    assert terminal_delivery.pending_deliveries(host.root) == []
    assert not host.wire.delivery_outstanding(did)
    poll()
    assert not rows() and calls == [] and state["notified_task_ids"] == []

    # Draining P alone is insufficient: F still owns the first send, even without a durable registry row.
    assert dialogue_retry.drain() == 1
    assert terminal_projection.settle_terminal_projection(host.root, tid, event_queue=host.wire) == "deferred"
    poll()
    assert not rows() and calls == []

    assert _sweep(host) == [did]
    terminal_projection.reconcile_terminal_projections(host.root)
    answer, summary = rows()
    assert answer["delivery_id"] == did and summary["type"] == "task_summary"
    poll()
    poll()
    assert calls == [tid] and len(rows()) == 2


def test_supervisor_reexamines_a_volatile_hold_even_without_a_registry_change(host, ownership):
    tid = "volatile-answer"
    event = _answer(host, tid)
    usage = {"terminal_origin": "model_final"}
    assert _step(host, tid, ancestry=(tid,))
    with store.name_lock(host.root, "terminal_deliveries.json.lock", timeout_sec=0), store.acquisition_budget(0):
        assert register_final_answer_owed({"id": tid}, event, env_drive_root=host.root,
                                          result_usage=usage) == OWED_UNREGISTERED
        assert not events_chat_delivery._handle_send_message(event, host.ctx)
    write_task_result(host.root, tid, "completed", chat_id=1, task_attempt=7, result=event["text"],
                      **agent_task_pipeline.terminal_result_fields(usage))
    stamp = terminal_projection.delivery_registry_stamp(host.root)
    assert not terminal_projection.reconcile_terminal_projections(host.root)
    assert not any(row.get("task_id") == tid for row in chat_rows(host.root))
    # Model an actual successor's empty bus/local fence map without synthesizing a receipt or a retry.
    progress_delivery.forget(progress_delivery.delivery_key(host.root, event), event)
    ownership.bus = ObservedEventQueue()
    ownership.serving = False
    assert terminal_projection.settle_terminal_projection(host.root, tid) == "deferred"  # empty non-owner maps prove nothing
    ownership.serving = True
    assert terminal_projection.delivery_registry_stamp(host.root) == stamp
    assert terminal_projection.reconcile_terminal_projections(host.root) == 1
    summary, = [row for row in chat_rows(host.root) if row.get("task_id") == tid]
    assert summary["type"] == "task_summary" and summary["terminal_delivery"]["state"] == "unknown"
    assert not ownership.bus.delivery_outstanding(event["delivery_id"])


def test_projection_reads_fresh_registry_after_a_register_only_handoff(host, ownership, monkeypatch):
    tid = "handoff-answer"
    event = _answer(host, tid)
    usage = {"terminal_origin": "model_final"}
    assert _step(host, tid, ancestry=(tid,))
    with store.name_lock(host.root, "terminal_deliveries.json.lock", timeout_sec=0), store.acquisition_budget(0):
        assert register_final_answer_owed({"id": tid}, event, env_drive_root=host.root,
                                          result_usage=usage) == OWED_UNREGISTERED
        assert not events_chat_delivery._handle_send_message(event, host.ctx)
    write_task_result(host.root, tid, "completed", chat_id=1, task_attempt=7, result=event["text"],
                      **agent_task_pipeline.terminal_result_fields(usage))
    old = terminal_projection._delivery_disposition(host.root, tid)
    assert old["state"] == ""
    assert dialogue_retry.drain() == 1
    assert events_chat_delivery.handoff_volatile(host.root) == 0
    progress_delivery.forget(progress_delivery.delivery_key(host.root, event), event)
    assert not progress_delivery.holds_answer(host.root, event["delivery_id"])
    with monkeypatch.context() as stale:
        stale.setattr(terminal_projection, "_bound_from_snapshot", lambda _root, _tid, row: (row, old))
        waits = {}
        assert terminal_projection.settle_terminal_projection(host.root, tid, waits=waits) == "deferred"
        assert waits == {"on": "terminal_delivery"}
        assert not any(row.get("task_id") == tid for row in chat_rows(host.root))
    assert _sweep(host) == [event["delivery_id"]]
    answer, summary = [row for row in chat_rows(host.root) if row.get("task_id") == tid]
    assert answer["delivery_id"] == event["delivery_id"] and summary["type"] == "task_summary"


def test_copyback_keeps_only_the_unregistered_identity_of_its_accepted_ending(host, ownership):
    tid = "forked-answer"
    did = terminal_delivery.delivery_id_for(tid, "old answer")
    marker = {"task_attempt": 7, "delivery_id": did}
    source = {"status": "completed", "task_id": tid, "task_attempt": 7, "result": "old answer",
              UNREGISTERED_FINAL_DELIVERY: marker}
    own = {"status": "running", "task_id": tid, "task_attempt": 7}
    overlay = project_replica_task_result_fields(own, source)
    write_task_result(host.root, tid, "completed", chat_id=1, **{key: value for key, value in overlay.items()
                                                               if key not in {"status", "task_id"}})
    ownership.serving = False
    assert terminal_projection.settle_terminal_projection(host.root, tid) == "deferred"
    assert UNREGISTERED_FINAL_DELIVERY not in project_replica_task_result_fields({**own, "task_attempt": 8}, source)
    assert UNREGISTERED_FINAL_DELIVERY not in project_replica_task_result_fields({**own, "status": "cancelled"}, source)


def test_quiet_root_settles_while_another_answer_is_held(host):
    other, quiet = "other-work", "quiet-work"
    assert _step(host, other, ancestry=(other,))
    assert not events_chat_delivery._handle_send_message(_answer(host, other), host.ctx)
    assert events_chat_delivery.unsaved_deferred_delivery_count(host.root) == 1
    write_task_result(host.root, quiet, "completed", _terminal_observed=True, chat_id=1,
                      wake_silent=True, result="internal summary")
    assert terminal_projection.settle_terminal_projection(host.root, quiet, event_queue=host.wire) == "settled"
    summary, = [row for row in chat_rows(host.root) if row.get("task_id") == quiet]
    assert summary["type"] == "task_summary" and summary["quiet_effective"] is True


@pytest.mark.parametrize("fault_mode", [
    "before_register", "before_register_outbox_locked", "after_register_marker_uncleared",
    "after_unregistered_put", "after_unregistered_put_raised",
])
def test_early_loop_exception_recovers_one_error_only_when_neither_registered_nor_sent(
        host, ownership, retry_root, monkeypatch, fault_mode):
    from ouroboros import agent as agent_module, deployment_extensions as deployment
    from supervisor import worker_chat_lane

    env, task, _, _ = _retry(retry_root, direct_start=0)
    tid = task["id"]
    task["_skip_post_task_synthesis"] = True
    _lose_running(env, task, monkeypatch)
    monkeypatch.setattr(worker_chat_lane, "prepare_conversation_task", lambda _, t, *a, **kw: t.pop("_conversation_prepare"))
    monkeypatch.setattr(deployment, "hold_reason", lambda: "")
    monkeypatch.setattr(agent_module.OuroborosAgent, "_log_worker_boot_once", lambda *_: None)
    runner = agent_module.OuroborosAgent(env, event_queue=host.wire)
    monkeypatch.setattr(agent_module, "validate_task_authority_sources", lambda *_: None)
    monkeypatch.setattr(runner, "_emit_live_log", lambda *_, **__: None)
    monkeypatch.setattr(runner, "_start_task_heartbeat_loop", lambda *_: None)
    monkeypatch.setattr(runner, "_prepare_task_context", lambda *_: (runner.tools._ctx, [], {}))
    monkeypatch.setattr(runner, "handle_task", runner._handle_task_scoped)
    die = lambda msg: lambda *_, **__: (_ for _ in ()).throw(RuntimeError(msg))
    monkeypatch.setattr(agent_module, "run_llm_loop", die("loop failed before final selection"))
    if fault_mode == "after_register_marker_uncleared":
        monkeypatch.setattr(agent_task_pipeline, "_deliver_answer_first", die("died after outbox registration"))
    elif fault_mode.startswith("before_register"):
        monkeypatch.setattr(agent_task_pipeline, "prepare_terminal_send_event", die("died before outbox registration"))
    else:
        monkeypatch.setattr(agent_task_pipeline, "_task_cost_fields", die("died after live put"))
        if fault_mode == "after_unregistered_put_raised":
            real_put = host.wire.put
            offered = []

            def uncertain(item, *args, **kwargs):
                if isinstance(item, dict) and item.get("type") == "send_message":
                    offered.append(item["delivery_id"])
                    raise OSError("transport uncertain mid-put")
                return real_put(item, *args, **kwargs)

            monkeypatch.setattr(host.wire, "put", uncertain)

    locked = fault_mode not in {"before_register", "after_register_marker_uncleared"}
    with (store.name_lock(host.root, "terminal_deliveries.json.lock", timeout_sec=0)
          if locked else nullcontext()), store.acquisition_budget(0):
        worker_process.run_worker_task(runner, task, wid=1, out_q=host.wire,
                                       repo_dir=str(host.root), drive_root=str(host.root))

    frames = [host.wire.get_nowait() for _ in range(host.wire.qsize())]
    sends = [e for e in frames if e["type"] == "send_message"]
    done, = [e for e in frames if e["type"] == "task_done"]
    assert done["status"] == "failed"
    stored = load_task_result(host.root, tid, strict=True)
    if fault_mode == "after_register_marker_uncleared":
        assert sends == [] and stored.get(UNREGISTERED_FINAL_DELIVERY) is None
        owed, = terminal_delivery.pending_deliveries(host.root, strict=True)
        assert events_chat_delivery._handle_send_message({"type": "send_message", **owed}, host.ctx)
        assert terminal_projection.settle_terminal_projection(host.root, tid) == "settled"
        err_row, summary = [r for r in chat_rows(host.root) if r.get("task_id") == tid]
        assert (err_row["delivery_id"], summary["type"]) == (owed["delivery_id"], "task_summary")
        assert summary.get("terminal_delivery", {}).get("state") != "unknown"
        return
    if fault_mode == "after_unregistered_put_raised":
        assert len(offered) == 1
        assert sends == [] and terminal_delivery.pending_deliveries(host.root, strict=True) == []
        assert stored[UNREGISTERED_FINAL_DELIVERY] == {"task_attempt": 2, "delivery_id": None}
        return
    final, = sends
    assert frames.index(final) < frames.index(done) and final["task_attempt"] == 2
    expected_did = None if fault_mode == "after_unregistered_put" else final["delivery_id"]
    assert stored[UNREGISTERED_FINAL_DELIVERY] == {"task_attempt": 2, "delivery_id": expected_did}
    assert [r["delivery_id"] for r in terminal_delivery.pending_deliveries(host.root, strict=True)] == (
        [final["delivery_id"]] if fault_mode == "before_register" else [])
    assert events_chat_delivery._handle_send_message(final, host.ctx)
    host.wire.release_delivery(final["delivery_id"])
    if fault_mode == "after_unregistered_put":
        assert [r["delivery_id"] for r in chat_rows(host.root) if r.get("task_id") == tid] == [final["delivery_id"]]
        return
    assert (final["system_type"], final["role"], final["terminal_origin"]) == ("task_error", "system", "host_notice")
    assert terminal_projection.settle_terminal_projection(host.root, tid) == "settled"
    err_row, summary = [r for r in chat_rows(host.root) if r.get("task_id") == tid]
    assert (err_row["type"], err_row["delivery_id"], summary["type"]) == ("task_error", final["delivery_id"], "task_summary")
    assert summary.get("terminal_delivery", {}).get("state") != "unknown"


@pytest.mark.parametrize("case", [
    "earlier_attempt", "foreign_owner", "superseded", "stop", "unreadable_outbox", "cas_failed", "unkeyed",
])
def test_early_exception_marker_keeps_foreign_attempt_outbox_and_cas_guards(host, retry_root, monkeypatch, case):
    from supervisor.log_addressing import task_event_queue
    from supervisor.task_admission import record_project_dispatch_possible

    env, task, _, _ = _retry(retry_root, direct_start=0)
    tid = task["id"]
    undecided = {"task_attempt": 0 if case == "earlier_attempt" else 2, "delivery_id": None}
    owner = ({**task["_execution_owner"], "executor": "inline_degraded"}
             if case == "foreign_owner" else task["_execution_owner"])
    if case == "superseded":
        assert record_project_dispatch_possible({**task, "_attempt": 3})
    if case == "stop":
        write_task_result(host.root, tid, "cancelled", task_attempt=2, _cancel_observed=True,
                          execution_owner=owner, **{UNREGISTERED_FINAL_DELIVERY: undecided})
    else:
        extra = {} if case == "earlier_attempt" else {"task_attempt": 2, "execution_owner": owner}
        write_task_result(host.root, tid, "failed", reason_code="task_exception", terminal_origin="host_notice",
                          _terminal_observed=True, **extra, **{UNREGISTERED_FINAL_DELIVERY: undecided})
    if case == "unreadable_outbox":
        (host.root / "state").mkdir(parents=True, exist_ok=True)
        (host.root / "state" / "terminal_deliveries.json").write_text("{corrupt", encoding="utf-8")
    elif case == "cas_failed":
        monkeypatch.setattr("ouroboros.task_store.patch_document",
                            lambda *_, **__: (_ for _ in ()).throw(store.StoreBusy("cas busy", reason="contention")))
    before = load_task_result(host.root, tid, strict=True)
    endpoint = task_event_queue(host.wire, task)
    if case == "unkeyed":
        key = {UNREGISTERED_FINAL_DELIVERY: {"task_attempt": 2, "delivery_id": f"final:{tid}:0123456789abcdef"}}
        assert not progress_delivery.claim_early_exception_delivery(host.root, host.root, task, before, endpoint, {})
        assert not progress_delivery.claim_early_exception_delivery(
            host.root, host.root, task, {**before, "terminal_time": {**before["terminal_time"], "v": True}}, endpoint, key)
        assert load_task_result(host.root, tid, strict=True) == before and host.wire.empty()
        hidden = {**task, "chat_id": 0}
        ended = conversation_exception_terminal(SimpleNamespace(env=env), hidden, RuntimeError("late failure"),
                                                task_event_queue(host.wire, hidden), host.root)
        assert ended and ended[0]["type"] == "task_done" and host.wire.empty()
        assert UNREGISTERED_FINAL_DELIVERY not in load_task_result(host.root, tid, strict=True)
        return
    ended = conversation_exception_terminal(SimpleNamespace(env=env), task, RuntimeError("late failure"),
                                            endpoint, host.root)
    assert host.wire.empty() and load_task_result(host.root, tid, strict=True) == before
    if case in {"unreadable_outbox", "cas_failed"}:
        assert ended and ended[0]["type"] == "task_done"
        if case == "cas_failed":
            assert terminal_delivery.pending_deliveries(host.root, strict=True) == []
    else:
        assert ended is None and terminal_delivery.pending_deliveries(host.root, strict=True) == []


@pytest.mark.parametrize("case", [
    "current", "typed_deadline", "teardown", "inline", "quiet",
    "superseded", "stop", "cancel_requested", "owner_hold", "pause", "missing_handoff", "foreign_end", "earlier_end",
])
def test_direct_retry_prestart_finalize_projects_attempt_and_respects_controls(host, retry_root, monkeypatch, case):
    from ouroboros import deployment_extensions as deployment
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
    from ouroboros.task_carrier import ADMITTED_OPENING_REF
    from ouroboros.task_finalization import ended_by, owner_ended
    from ouroboros.terminal_time import task_attempt_witness, terminal_time_fact
    from supervisor import worker_chat_lane
    from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN as STOPPED, host_stop_origin
    from supervisor.task_admission import record_project_dispatch_possible

    env, task, _, prior = _retry(retry_root, direct_start=0)
    tid = task["id"]
    task["metadata"] = {**(task.get("metadata") or {}), "work_kind": "owner"}
    task["_conversation_prepare"]["quiet"] = case == "quiet"
    prior_writes = {
        "foreign_end": ("completed", dict(task_attempt=2, _terminal_observed=True,
                                          execution_owner={**task["_execution_owner"], "executor": "inline_degraded"})),
        "earlier_end": ("completed", dict(_terminal_observed=True, result="First answer")),
        "stop": ("cancelled", dict(task_attempt=2, _cancel_observed=True, execution_owner=task["_execution_owner"])),
        "cancel_requested": ("cancel_requested", {}),
        "owner_hold": ("interrupted", dict(_owner_hold={"reason": "held"})),
        "pause": ("interrupted", dict(budget_pause={"state": "paused", "task_attempt": 2,
                                                    "pause_id": "park", "source_ref": {"path": "pause"}})),
    }
    if case == "superseded":
        assert record_project_dispatch_possible({**task, "_attempt": 3})
    elif case == "missing_handoff":
        task.pop("_phase_generation")
    elif case == "inline":
        task["_execution_owner"]["executor"] = "inline_degraded"
    elif case in prior_writes:
        status, fields = prior_writes[case]
        write_task_result(host.root, tid, status, **fields)
    before = load_task_result(host.root, tid, strict=True)

    monkeypatch.setattr(worker_chat_lane, "prepare_conversation_task", lambda _, t, *a, **kw: t.pop("_conversation_prepare"))
    monkeypatch.setattr(deployment, "hold_reason", lambda: "")
    error = PhysicalDispatchInterrupted("finalize_requested")
    error.before_task_start = True
    error.control_cause = ("deadline" if case == "typed_deadline" else STOPPED if case == "teardown"
                           else REASON_OWNER_REQUESTED_FINALIZATION)
    if case == "teardown":
        error.control_origin = host_stop_origin("server_shutdown")

    runner = SimpleNamespace(env=env, handle_task=lambda _task: (_ for _ in ()).throw(error))
    with (nullcontext() if case == "inline" else pytest.raises(PhysicalDispatchInterrupted)) as caught:
        worker_process.run_worker_task(runner, task, wid=1, out_q=host.wire,
                                       repo_dir=str(host.root), drive_root=str(host.root))
    assert caught is None or caught.value is error
    row = load_task_result(host.root, tid, strict=True)
    if case not in ("current", "typed_deadline", "teardown", "inline", "quiet"):
        assert row == before and host.wire.empty() and not terminal_delivery.pending_deliveries(host.root, strict=True)
        return
    assert (row["status"], row["reason_code"]) == ("cancelled", "finalize_requested")
    assert row["task_attempt"] == 2 and row["execution_owner"] == task["_execution_owner"]
    assert prior["started_at"] and row.get("started_at") is None
    assert row["terminal_time"]["attempt"] == task_attempt_witness(row)
    assert terminal_time_fact(row)["source"] == "executor_terminal"
    assert row["origin_message_ref"] == task["origin_message_ref"] and ADMITTED_OPENING_REF not in row
    technical_or_typed = case in ("typed_deadline", "teardown")
    assert (ended_by(row), owner_ended(row)) == (("", False) if technical_or_typed else ("finalize_requested", True))
    if case == "typed_deadline":
        assert row["outcome_axes"]["execution"]["reason_code"] == "deadline"
    if case == "quiet":
        assert UNREGISTERED_FINAL_DELIVERY not in row
        assert host.wire.empty() and not terminal_delivery.pending_deliveries(host.root, strict=True)
        return
    frames = [host.wire.get_nowait() for _ in range(host.wire.qsize())]
    final, = [e for e in frames if e["type"] == "send_message"]
    assert (final["system_type"], final["task_attempt"]) == ("task_not_started", 2)
    assert [e["status"] for e in frames if e["type"] == "task_done"] == (["cancelled"] if case == "inline" else [])
    assert row[UNREGISTERED_FINAL_DELIVERY] == {"task_attempt": 2, "delivery_id": final["delivery_id"]}
    assert terminal_delivery.terminal_answer_receipts(host.root, tid)["owed_delivery_ids"] == [final["delivery_id"]]
    assert events_chat_delivery._handle_send_message(final, host.ctx)
    host.wire.release_delivery(final["delivery_id"])
    assert [f["content"] for f in host.frames if f["type"] == "chat"] == [final["text"]]
    conversation_exception_terminal(runner, task, error, host.wire, host.root)
    assert host.wire.empty() and not terminal_delivery.pending_deliveries(host.root, strict=True)
