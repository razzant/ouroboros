"""Resume grants and refused starts: preserve a root's pause and a helper's exact outcome."""
import json
import time
from types import SimpleNamespace

import pytest

from ouroboros import agent, headless, obligations
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.task_status import execution_owner_record, load_effective_task_result
from supervisor import queue, terminal_delivery, workers
from supervisor.worker_assignment import _mirror_assigned_running_status
from ouroboros import working_checkpoint as wc
from supervisor.events_budget import budget_hold_fact
from tests._budget_pause_exact_helpers import _install_queue, _loop_ctx
from tests._worker_recovery_helpers import _pool_events, _queued
from tests._chat_delivery import host as _host
from tests.test_retry_ending import TID, _emit, _retry, root as _root

root = _root
delivery_host = _host


def _granted_start(root, monkeypatch, *, split, helper=True, defer=False):
    from tests._budget_pause_exact_helpers import _install_queue, _parked

    _, state, _ = _install_queue(root, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_kw: 5.0)
    drive = headless.prepare_task_drive(root, TID, "empty") if split else root
    lineage = dict(root_task_id=TID, delegation_role="root")
    if helper:
        lineage = dict(root_task_id="parent", parent_task_id="parent", delegation_role="subagent")
        write_task_result(root, "parent", "running", root_task_id="parent", delegation_role="root")
    if split:
        lineage.update(drive_root=str(drive), budget_drive_root=str(root))
    task, _ = _parked(root, monkeypatch, task_id=TID, root_task_id=lineage["root_task_id"], extra=lineage)
    write_task_result(root, TID, "scheduled", **lineage)
    assert queue.resume_budget_paused_task(TID)["ok"]
    assert task["_budget_pause_resume"]["task_attempt"] == task["_attempt"]
    workers.PENDING.remove(task)
    task["_phase_generation"] = "resumed"
    if split:  # a missing pending_drives row alone cannot bar a live executor
        obligations.drive_started(root, task)
    _mirror_assigned_running_status(task, defer=defer)
    return agent.Env(repo_dir=root, drive_root=drive, budget_drive_root=root), task


@pytest.mark.parametrize("split,case", [(False, "own"), (True, "own"), (True, "lost_mirror"), (True, "replaced"),
                                       (True, "revoked_before_copy"), (False, "foreign"), (True, "generation"),
                                       (False, "revoked"), (False, "answer"), (True, "unmarked"),
                                       (True, "cancelled_before_copy"), (True, "refused_again"), (True, "no_handoff"),
                                       (True, "cancelled_replaced"), (True, "root_copy"), (True, "root_task")])
def test_only_the_resumed_helper_can_report_its_refused_start(root, monkeypatch, split, case):
    from ouroboros import budget_pause
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.working_checkpoint import recorded_park
    from supervisor.restart_retention import park_saved_pause
    from tests._budget_pause_exact_helpers import _loop_ctx

    env, task = _granted_start(root, monkeypatch, split=split, defer=case == "lost_mirror")
    dispatched = dict(task)
    if split:
        task["_skip_post_task_synthesis"] = True
        answer = agent._authority_source_terminal({"detail": "Opening not available."})
        if case == "cancelled_replaced":
            # The router normally skips helpers. Exercise a typed cancellation from the same producer.
            answer = (*agent.route_rules.halt_terminal({"kind": "stopped", "result": {"status": "unavailable"}}),
                      {"tool_calls": []})
            agent.mark_start_refusal(answer[1])
    else:
        answer = agent._blocked_executor_terminal({"executor_blocked_reason": "credentials_unavailable"}, task)
        agent.mark_start_refusal(answer[1])
    before = load_task_result(root, TID, strict=True)
    assert recorded_park(before, task["_attempt"]) == "budget_pause"
    if case == "foreign":
        task["_budget_pause_resume"]["grant_id"] = "another"
    if case == "generation":
        task["_budget_pause_resume"]["grant_generation"] += 1
    if case == "no_handoff":
        task.pop("_phase_generation")
    if case == "root_task":
        task.update(delegation_role="root", parent_task_id=None, root_task_id=TID)
    if case == "unmarked":  # old heuristics alone must not retire a grant
        answer[1].pop("_start_refused")
        answer[1].update(loop_evidence_unavailable=True, unavailable_reason="unavailable")
    if case == "revoked":
        pause = before["budget_pause"]
        before = write_task_result(root, TID, before["status"], budget_pause={
            **pause, "grant": {**pause["grant"], "revoked_at": 1}})
    if case in ("foreign", "revoked", "answer", "generation", "unmarked", "no_handoff", "root_task"):
        with pytest.raises(RuntimeError, match="unconsumed grant"):
            _emit(env, task, None if case == "answer" else answer)
        assert load_task_result(root, TID, strict=True) == before
        return
    text, _, events = _emit(env, task, answer)
    if case == "root_copy":
        write_task_result(env.drive_root, TID, "failed", delegation_role="root", parent_task_id=None, root_task_id=TID)
        assert headless.copy_child_task_result(root, task) == before
        assert load_task_result(root, TID, strict=True) == before
        return
    if case == "cancelled_before_copy":
        stop = write_task_result(root, TID, "cancelled", _cancel_observed=True, result="Stopped.")
        assert headless.copy_child_task_result(root, task) == stop
        assert load_effective_task_result(root, TID, materialize_artifacts=False)["result"] == "Stopped."
        return
    if case in ("replaced", "revoked_before_copy", "refused_again", "cancelled_replaced"):
        from ouroboros.task_store import patch_document

        if case == "cancelled_replaced":
            patch_document(env.drive_root, TID, lambda row: {**row, "canonical_terminal_projection_origin": "terminal_transition"})
        refusal = load_task_result(env.drive_root, TID, strict=True)
        assert refusal["status"] == ("cancelled" if case == "cancelled_replaced" else "failed")
        assert refusal["execution_handoff"] == task["_phase_generation"]
        agent.prepare_resume_drive(env, task)
        assert load_task_result(env.drive_root, TID, strict=True) == refusal  # same grant cannot reopen
        if case == "replaced":
            obligations.drive_started(root, {**task, "_phase_generation": "replacement"})
        else:
            parked = park_saved_pause(dispatched, task["_attempt"], root, pause_source="restart")
        preserved = load_task_result(root, TID, strict=True)
        assert headless.prepare_terminal_task_files(root, task)["terminal_source_present"] is False
        assert load_task_result(root, TID, strict=True) == preserved
        # The parent may ask before copy-back. A refused replica cannot settle that read either.
        effective = load_effective_task_result(root, TID, materialize_artifacts=False)
        assert effective["status"] == preserved["status"] and effective.get("result") != text
        if case == "replaced":
            parked = park_saved_pause(dispatched, task["_attempt"], root, pause_source="restart")
        assert parked and budget_pause.budget_pause_row(root, TID)["grant"]["revoked_at"]
        workers.PENDING.append(parked)
        fresh = queue.resume_budget_paused_task(TID)
        assert fresh["ok"] and fresh["grant_id"] != task["_budget_pause_resume"]["grant_id"]
        workers.PENDING.remove(parked)
        parked["_phase_generation"] = "replacement"
        obligations.drive_started(root, parked)
        _mirror_assigned_running_status(parked)
        assert headless.prepare_terminal_task_files(root, task)["terminal_source_present"] is False
        stale = {**parked, "_budget_pause_resume": {**parked["_budget_pause_resume"], "grant_id": "stale"}}
        agent.prepare_resume_drive(env, stale)
        assert load_task_result(env.drive_root, TID, strict=True) == refusal
        if case == "refused_again":  # the replacement was itself refused before its running write
            second, _, _ = _emit(env, parked, agent._authority_source_terminal({"detail": "Still unavailable."}))
            assert headless.prepare_terminal_task_files(root, parked)["terminal_source_present"]
            stored = load_task_result(root, TID, strict=True)
            assert stored["result"] == second and stored["resource_limit"]["grant_id"] == fresh["grant_id"]
            late, = stored["late_attempt_results"]
            assert json.loads(read_actor_source_bytes(root, TID, late["source_ref"])) == refusal
            return
        ctx, limit = _loop_ctx(root, TID)
        ctx.drive_root, ctx.root_task_id = env.drive_root, "parent"
        ctx.budget_pause_resume = parked["_budget_pause_resume"]
        saved = budget_pause.load_budget_pause(ctx)
        actor = SimpleNamespace(env=env, _task_started_ts=ctx.budget_pause_resume["started_at"])
        if case == "replaced":
            def unavailable(*_):
                raise OSError("archive unavailable")

            with monkeypatch.context() as fault:
                fault.setattr("ouroboros.history_retention.retain_late_result", unavailable)
                with pytest.raises(OSError, match="archive unavailable"):
                    agent.OuroborosAgent._persist_running_record(actor, parked)
            assert load_task_result(env.drive_root, TID, strict=True) == refusal
            assert budget_pause.load_budget_pause(ctx) == saved
        assert agent.OuroborosAgent._persist_running_record(actor, parked)
        reopened = load_task_result(env.drive_root, TID, strict=True)
        assert reopened["status"] == "running"
        assert not {"resource_limit", "terminal_time", "execution_handoff", "canonical_terminal_projection_origin"} & reopened.keys()
        monkeypatch.setattr("ouroboros.owner_wait.rebind_restored_route", lambda *_a, **_kw: (None, "max"))
        monkeypatch.setattr(budget_pause, "_hold_control_reason", lambda _: "test_stop")
        budget_pause.resume_paused_loop(limit.tools, saved, [], {}, {}, set(), budget_remaining_usd=5.0)
        result, _, events = _emit(env, parked)
        assert [e["status"] for e in events if e["type"] == "task_done"] == ["completed"]
        assert headless.prepare_terminal_task_files(root, parked)["terminal_source_present"]
        stored = load_task_result(root, TID, strict=True)
        assert (stored["status"], stored["result"]) == ("completed", result)
        grant = stored["budget_pause"]["grant"]
        assert grant["grant_id"] == fresh["grant_id"] and grant["consumed_at"]
        late, = stored["late_attempt_results"]
        assert json.loads(read_actor_source_bytes(root, TID, late["source_ref"])) == refusal
        assert load_effective_task_result(root, TID, materialize_artifacts=False)["result"] == result
        _, live, buffered = _emit(env, task, answer)
        assert not live and all(e["type"] == "task_done" and e["status"] == "completed" for e in buffered)
        assert load_task_result(root, TID, strict=True) == stored
        return
    if split:
        assert headless.prepare_terminal_task_files(root, task)["terminal_source_present"]
    stored = load_task_result(root, TID, strict=True)
    assert (stored["status"], stored["result"], stored["reason_code"]) == ("failed", text, answer[1]["reason_code"])
    assert not recorded_park(stored, task["_attempt"])
    assert stored["budget_pause"]["grant"] == before["budget_pause"]["grant"]
    assert stored["resource_limit"]["status"] == stored["budget_pause"]["state"] == "abandoned"
    assert [e["status"] for e in events if e["type"] == "task_done"] == ["failed"]


def test_split_result_authority_reads_only_the_issuing_body(root, monkeypatch):
    from ouroboros.post_task_checkpoint import split_result_authority

    env, task = _granted_start(root, monkeypatch, split=True)
    expected = load_task_result(root, TID, strict=True, body_only=True)
    monkeypatch.setattr("ouroboros.task_results.read_document", lambda *_a, **_kw: pytest.fail("read history and card"))
    assert split_result_authority(env, task) == expected


@pytest.mark.parametrize("case,copy_error", [
    *(pytest.param(name, False, id=name) for name in ("accepted", "restart", "revoked", "cancelled", "replacement", "consumed")),
    pytest.param("accepted", True, id="copy_error"),
    ("restart", True), ("revoked", True), ("replacement", True), ("cancelled", True),
])
def test_split_resume_notice_waits_for_its_own_copy(root, delivery_host, monkeypatch, case, copy_error):
    """A real worker return and an immediate consumer. Restart can take even an unsent queue tail."""
    from ouroboros import deployment_extensions
    from supervisor import events_chat_delivery as delivery, worker_process
    from supervisor.restart_retention import park_saved_pause

    env, task = _granted_start(root, monkeypatch, split=True)
    task["chat_id"] = 1
    dispatched = dict(task)
    runner = SimpleNamespace(env=env, memory=None, llm=None, owner_wait_callback=None)
    monkeypatch.setattr(agent, "make_agent", lambda **_: runner)
    monkeypatch.setattr(deployment_extensions, "hold_reason", lambda: deployment_extensions.HOLD_REASON)
    monkeypatch.setattr(deployment_extensions, "hold_text", lambda: "Required extension missing.")
    copy = headless.copy_child_task_result
    order, events = [], []

    if case == "consumed":
        from ouroboros import budget_pause
        from tests._budget_pause_exact_helpers import _loop_ctx

        def after_resume(current):
            ctx, limit = _loop_ctx(root, TID)
            ctx.drive_root, ctx.root_task_id = env.drive_root, "parent"
            ctx.budget_pause_resume = current["_budget_pause_resume"]
            saved = budget_pause.load_budget_pause(ctx)
            budget_pause.resume_paused_loop(limit.tools, saved, [], {}, {}, set(), budget_remaining_usd=5.0)
            failure = agent._task_exception_terminal(env, current, RuntimeError("after Resume"), env.drive_path("logs"))
            _, live, buffered = _emit(env, current, failure)
            assert not live
            return buffered

        monkeypatch.setattr(deployment_extensions, "hold_reason", lambda: "")
        monkeypatch.setattr("ouroboros.owner_wait.rebind_restored_route", lambda *_a, **_kw: (None, "max"))
        monkeypatch.setattr(budget_pause, "_hold_control_reason", lambda _: "test_stop")
        runner.handle_task = after_resume

    def race(parent, payload):
        # File preparation has already found a terminal source. The issuing transaction still decides.
        if terminal_delivery.pending_deliveries(root, strict=True):
            order.append("owed")
        order.append("copy")
        if copy_error and not events:
            raise OSError("copy unavailable")
        if case == "cancelled":
            write_task_result(root, TID, "cancelled", _cancel_observed=True, result="Stopped.")
        if case in ("revoked", "replacement"):
            parked = park_saved_pause(dispatched, task["_attempt"], root, pause_source="restart")
            if case == "replacement":
                # Same task, attempt, drive and words (hence delivery id), but a different grant and worker.
                workers.PENDING.append(parked)
                assert queue.resume_budget_paused_task(TID)["ok"]
                workers.PENDING.remove(parked)
                parked["_phase_generation"] = "new"
                obligations.drive_started(root, parked)
                _mirror_assigned_running_status(parked)
                worker_process._run_task_body(runner, parked, str(env.drive_root), None)
                copy(root, parked)
        return copy(parent, payload)

    def put(event):
        if event["type"] not in ("send_message", "task_done"):
            return
        order.append(event["type"])
        events.append(event)
        if event["type"] == "send_message":
            if copy_error and case == "restart":
                return  # lose the queued frame after recovery registered it
            if case in ("restart", "revoked"):
                delivery.retain_taken_terminal_tail(root, [event])
                delivery.handoff_volatile(root)
            else:
                delivery._handle_send_message(event, delivery_host.ctx)

    monkeypatch.setattr(headless, "copy_child_task_result", race)
    worker_process.run_worker_task(runner, task, wid=7, out_q=SimpleNamespace(put=put, put_nowait=put),
                                   repo_dir=str(root), drive_root=str(root))
    done, = [e for e in events if e["type"] == "task_done"]
    assert (done["worker_id"], done["_files_prepared_attempt"]) == (7, task["_attempt"])
    row = load_task_result(root, TID, strict=True)
    owed = terminal_delivery.pending_deliveries(root, strict=True)
    if copy_error:
        from supervisor import events_task_done, task_reaper, worker_health
        from tests._task_done_host import task_done_host

        assert not owed and not delivery_host.frames and order == ["copy", "task_done"]
        assert "_child_answer_id" not in done and row["budget_pause"]["state"] == "resume_granted"
        host = task_done_host(root, [], [])
        host.publish_queue_snapshot = queue.publish_queue_snapshot
        host.PENDING = workers.PENDING
        host.RUNNING = workers.RUNNING
        host.RUNNING[TID] = {"worker_id": 7, "task": dispatched, "attempt": task["_attempt"]}
        slot = host.WORKERS[7] = SimpleNamespace(busy_task_id=TID, proc=SimpleNamespace(is_alive=lambda: True))
        jobs = []
        monkeypatch.setattr(queue, "_ensure_reaper_started", lambda: None)
        monkeypatch.setattr(queue, "_reap_queue", SimpleNamespace(put=jobs.append))
        monkeypatch.setattr(workers, "get_event_q", lambda **_: SimpleNamespace(put=put))
        events_task_done._handle_task_done(done, host)
        job, = jobs
        assert job["kind"] == "terminal_file_recovery" and slot.busy_task_id == TID
        if case == "revoked":
            assert park_saved_pause(dispatched, task["_attempt"], root, pause_source="restart")
        worker_health._recover_terminal_files(job)
        row = load_task_result(root, TID, strict=True)
        owed = terminal_delivery.pending_deliveries(root, strict=True)
        if case == "revoked":
            assert row["budget_pause"]["grant"]["revoked_at"] and row["budget_pause"]["state"] == "paused"
            assert order == ["copy", "task_done"] and not owed and not delivery_host.frames
            assert TID not in host.RUNNING and slot.busy_task_id is None
            parked, = host.PENDING
            assert "_budget_pause_resume" not in parked
            assert parked["_budget_pause"]["checkpoint"]["pause_id"] == row["budget_pause"]["pause_id"]
            return
        assert order[:2] == ["copy", "task_done"]
        order = order[2:]
        done = events[-1]
        assert done["type"] == "task_done" and done["status"] == row["status"]
        assert (done["worker_id"], done["_files_prepared_attempt"]) == (7, task["_attempt"])
        if case == "accepted":
            # Losing the drain's read after sending the notice re-arms only the completion.
            def busy(*_a, **_kw):
                raise OSError("read unavailable")

            with monkeypatch.context() as fault:
                fault.setattr(events_task_done, "load_task_result", busy)
                events_task_done._handle_task_done(done, host)
            assert slot.busy_task_id == TID
            monkeypatch.setattr(task_reaper, "_deferred_reap_jobs", [])
            worker_health.retry_terminal_file_recoveries()
            assert len(jobs) == 2
            worker_health._recover_terminal_files(jobs.pop())
            assert events[-1]["_child_answer_id"] == done["_child_answer_id"]
            done = events[-1]
        events_task_done._handle_task_done(done, host)
        assert TID not in host.RUNNING and slot.busy_task_id is None and len(jobs) == 1
        worker_health._recover_terminal_files(job)  # a late job cannot repeat either frame
    if case in ("restart", "revoked"):
        monkeypatch.setattr(terminal_delivery, "_REPLAY_MIN_AGE_SEC", 0)
        for did in terminal_delivery.replay_pending_deliveries(root, event_queue=delivery_host.wire):
            delivery._handle_send_message(delivery_host.wire.get_nowait(), delivery_host.ctx)
            delivery_host.wire.release_delivery(did)
    if case in ("accepted", "restart", "consumed"):
        assert order == ["copy", "send_message", "task_done"] + (["task_done"] if copy_error and case == "accepted" else [])
        notice, = [e for e in events if e["type"] == "send_message"]
        if case == "consumed":
            assert row["budget_pause"]["grant"]["consumed_at"] and row["result"] == notice["terminal_record"]
        else:
            assert row["resource_limit"]["grant_id"] == task["_budget_pause_resume"]["grant_id"]
        assert done["_child_answer_id"] == notice["delivery_id"] == terminal_delivery.delivery_id_for(TID, row["result"])
        assert [e["delivery_id"] for e in owed] == ([notice["delivery_id"]] if case == "restart" else [])
        assert terminal_delivery.already_delivered(root, notice["delivery_id"])
        delivery._DELIVERED_MESSAGE_IDS.clear()  # duplicate after the in-memory receipt is gone
        delivery._handle_send_message(dict(notice), delivery_host.ctx)
        assert [f["content"] for f in delivery_host.frames if f.get("delivery_id") == notice["delivery_id"]] == [notice["text"]]
        return
    assert not owed and not delivery_host.frames and order == ["copy", "task_done"]
    assert "_child_answer_id" not in done
    if case == "cancelled":
        assert row["status"] == "cancelled" and row["result"] == "Stopped."
    elif case == "replacement":
        assert row["execution_handoff"] == "new" and row["result"] == deployment_extensions.hold_text()
        assert row["resource_limit"]["grant_id"] != task["_budget_pause_resume"]["grant_id"]
    else:
        assert row["budget_pause"]["grant"]["revoked_at"]


@pytest.mark.parametrize("helper,producer,reason", [
    (True, "deployment", "deployment_requirement_unmet"), (True, "deployment_at_entry", "deployment_requirement_unmet"),
    (True, "executor", "subagent_executor_unavailable"), (True, "authority", "authority_source_unavailable"),
    (True, "capacity", "context_capacity"), (True, "upgrade", "ollama_guard_unavailable"),
    (False, "routing", "model_routing_unreadable"), (False, "stopped", "model_routing_stopped"),
    (False, "realtime", "realtime_restart_required"), (False, "conversation", "attachment_admission_rejected"),
    (False, "upgrade", "ollama_guard_unavailable"), (False, "deployment_at_entry", "deployment_requirement_unmet"),
    (True, "retry_at_entry", "deployment_requirement_unmet"),
])
def test_exact_resume_refused_before_the_loop_keeps_its_host_outcome(root, monkeypatch, helper, producer, reason, caplog):
    from ouroboros import deployment_extensions
    from ouroboros.context_fit import MinimumViewUnfit
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.llm_ollama import OllamaUpgradeRequired
    from supervisor import worker_chat_lane, worker_process

    # Routing rules bypass helpers. A held deployment refuses even before the running write.
    if producer == "retry_at_entry":
        env, task, _, _ = _retry(root, split=True, helper=True)
    else:
        env, task = _granted_start(root, monkeypatch, split=helper, helper=helper)
    monkeypatch.setattr(agent.OuroborosAgent, "_log_worker_boot_once", lambda self: None)
    actor = agent.OuroborosAgent(env)
    monkeypatch.setattr(actor, "_start_task_heartbeat_loop", lambda *_: None)
    monkeypatch.setattr(agent, "run_llm_loop", lambda **_: pytest.fail("a refused start entered the loop"))

    def prepare(*_):
        if producer == "authority":
            return None, [], {"authority_source_unavailable": {"detail": "Missing."}}
        if producer == "realtime":
            task["metadata"] = {"execution_transport": {}}
            return None, [], {"realtime_refusal": agent.recovery_refusal(task, None)}
        assert actor._persist_running_record(task)
        if producer == "capacity":
            raise MinimumViewUnfit("Cannot fit", fixed_tokens=100, memory_tokens=10, reserve_tokens=20,
                                   window_tokens=120, ratio=1.0)
        if producer == "upgrade":
            raise OllamaUpgradeRequired("Upgrade the server.")
        if producer == "executor":
            return None, [], {"executor_blocked_reason": "credentials_unavailable"}
        halt = {"kind": "stopped" if producer == "stopped" else "unread", "result": {"status": "unavailable"}}
        return None, [], {"model_routing_halt": halt}

    if producer == "conversation":
        def refuse(*_a, **_kw):
            raise worker_chat_lane.ConversationRefusal(reason, "Not started: the attachments could not be staged")

        task.update(_conversation_prepare={"quiet": False}, _skip_post_task_synthesis=True)
        monkeypatch.setattr(worker_chat_lane, "prepare_conversation_task", refuse)
    elif reason == deployment_extensions.HOLD_REASON:
        def held(_task):
            assert producer != "deployment"
            error = PhysicalDispatchInterrupted(reason)
            error.before_task_start = True
            raise error

        monkeypatch.setattr(actor, "handle_task", held)
        monkeypatch.setattr(deployment_extensions, "hold_reason", lambda: reason if producer == "deployment" else "")
        monkeypatch.setattr(deployment_extensions, "hold_text", lambda: "Required extension missing.")
    else:
        monkeypatch.setattr(actor, "_prepare_task_context", prepare)

    def run():
        if producer == "conversation" or reason == deployment_extensions.HOLD_REASON:
            return worker_process._run_task_body(actor, task, str(env.drive_root), None)
        return actor._handle_task_scoped(task)

    if not helper:
        before = load_task_result(root, TID, strict=True)
        with pytest.raises(RuntimeError, match="unconsumed grant"):
            run()
        stored = load_task_result(root, TID, strict=True)
        assert stored["budget_pause"] == before["budget_pause"] and "terminal_time" not in stored
        assert reason in caplog.text and not terminal_delivery.pending_deliveries(root, strict=True)
        return
    if producer == "retry_at_entry":
        # Conversation preparation consumes its marker. Its exception must still reach the carrier.
        with monkeypatch.context() as lane:
            lane.setattr(worker_chat_lane, "prepare_conversation_task", lambda _, t, *a, **kw: t.pop("_conversation_prepare"))
            with pytest.raises(PhysicalDispatchInterrupted):
                worker_process._run_task_body(actor, {**task, "_conversation_prepare": {"quiet": False}}, str(env.drive_root), None)
    events = run()
    assert headless.prepare_terminal_task_files(root, task)["terminal_source_present"]
    stored = load_task_result(root, TID, strict=True)
    assert (stored["status"], stored["reason_code"], stored["terminal_origin"]) == ("failed", reason, "host_notice")
    if producer == "retry_at_entry":
        assert stored["task_attempt"] == 2 and stored["execution_owner"] == task["_execution_owner"]
    else:
        assert stored["budget_pause"]["state"] == "abandoned"
        assert stored["resource_limit"]["grant_id"] == task["_budget_pause_resume"]["grant_id"]
    assert [(e["status"], e["reason_code"]) for e in events if e["type"] == "task_done"] == [("failed", reason)]


@pytest.mark.parametrize("direct", [False, True])
def test_refused_root_resume_recovers_the_selected_answer_without_another_call(root, monkeypatch, direct):
    from ouroboros import budget_pause, delegate_resume, deployment_extensions
    from supervisor import worker_health, worker_process
    from supervisor.events_budget import install_exact_budget_pause
    from supervisor.owner_pause_control import request_owner_pause
    from tests._budget_pause_exact_helpers import _idle_worker, _install_queue, _supervisor_ctx
    from tests._delivery_candidate_shared import _run_loop
    from tests._owner_pause_ended_helpers import _resume, _tick

    tid, answer = "parent1", "Already chosen.\nNot sent yet."
    _, state, _ = _install_queue(root, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_kw: 5.0)
    task = {"id": tid, "root_task_id": tid, "type": "task", "chat_id": 2, "_attempt": 1}
    if direct:
        task.update(_is_direct_chat=True, _project_scope_none=True)
        task.pop("_attempt")
        owner = execution_owner_record(root, task, "direct")
        assert owner["task_attempt"] == 0
        write_task_result(root, tid, "running", root_task_id=tid, task_attempt=0, execution_owner=owner)
        task["_attempt"] = 1
    else:
        write_task_result(root, tid, "running", root_task_id=tid)
    workers.RUNNING[tid] = {"task": task, "worker_id": 0, "attempt": 1}
    selected = delegate_resume.selected_answer_context

    def pause(limit):
        assert request_owner_pause(tid, request_id="pause-after-answer")["ok"]
        return selected(limit)

    def configure(ctx):
        ctx.task_attempt, ctx.task_id, ctx.budget_drive_root = 1, tid, root
        ctx.owner_wait_callback = lambda *a: "owner_input"
        ctx.budget_pause_resume = task.get("_budget_pause_resume")

    def grant():
        _tick(queue)
        resumed = _resume("owner", selected=tid)
        assert resumed["ok"], resumed
        sent = []
        _idle_worker(workers, sent)
        workers.assign_tasks()
        dispatched, = sent
        return dispatched

    with monkeypatch.context() as first:
        first.setattr(delegate_resume, "selected_answer_context", pause)
        with pytest.raises(budget_pause.BudgetPauseRequested) as saved:
            _run_loop(root, first, [answer], setup_context=configure)
    budget_pause.end_dispatch_fence(tid)
    point = budget_pause.exact_pause_marker(saved.value.pause)["checkpoint"]
    assert point["resume_point"]["phase"] == "candidate"
    install_exact_budget_pause(_supervisor_ctx(root, workers, queue, [], []), tid, point)
    task = grant()
    actor = SimpleNamespace(env=agent.Env(repo_dir=root, drive_root=root, budget_drive_root=root), memory=None, llm=None)
    with monkeypatch.context() as refused:
        if direct:
            assert task["_attempt"] == task["_budget_pause_resume"]["task_attempt"] == 1
            task["_skip_post_task_synthesis"] = True
        refused.setattr(deployment_extensions, "hold_reason", lambda: deployment_extensions.HOLD_REASON)
        refused.setattr(deployment_extensions, "hold_text", lambda: "Required extension missing.")
        with pytest.raises(RuntimeError, match="unconsumed grant") as failure:
            if direct:
                _emit(actor.env, task, agent._authority_source_terminal({"detail": "Missing source."}))
            else:
                worker_process._run_task_body(actor, task, str(root), None)
        worker_process._record_task_exception(actor, task, failure.value, root)
    assert not terminal_delivery.pending_deliveries(root, strict=True)
    dead = workers.WORKERS[0]
    dead.proc.is_alive = lambda: False
    job = dict(worker=dead, task_id=tid, task=task, meta=workers.RUNNING[tid], worker_id=0, attempt=1, drive_root=str(root))
    assert worker_health._complete_exact_budget_pause_after_death(job, root, job["task"], tid, 1) == (True, True)
    parked = budget_pause.budget_pause_row(root, tid)
    assert parked["source_ref"] == point["source_ref"] and parked["grant"]["revoked_at"]
    task = grant()
    assert task["_budget_pause_resume"]["grant_id"] != parked["grant"]["grant_id"]
    monkeypatch.setattr("ouroboros.owner_wait.rebind_restored_route", lambda *_a, **_kw: (None, "max"))
    result, _, _, calls = _run_loop(root, monkeypatch, [], setup_context=configure)
    assert (result, calls) == (answer, [])


def test_same_drive_return_needs_no_split_gate_even_before_worker_exit(tmp_path, monkeypatch):
    from ouroboros import cancel_intents, confined_files, server_maintenance

    queue, _, workers = _install_queue(tmp_path, monkeypatch)
    alias = tmp_path / "here" / ".."
    (tmp_path / "here").mkdir()
    task = _queued("local", drive_root=str(alias), _attempt=2,
                   _working_recovery={"source_task_id": "local", "from_attempt": 1})
    workers.PENDING.append(task)
    assert not server_maintenance._hold_split_returns(tmp_path)
    assert "_prior_terminal_unchecked" not in task

    # A Stop before restart keeps the differently spelled address until boot can compare it off Q.
    write_task_result(tmp_path, "local", "interrupted", task_attempt=1)
    cancel_intents.request_cancel(tmp_path, "local", source="http_single", requested_by="owner", reason="Stop")
    queue.persist_queue_snapshot(reason="main_loop")
    workers.PENDING.clear()
    queue.restore_pending_from_snapshot()
    [task] = workers.PENDING
    assert task["_prior_terminal_unchecked"] == "ownership_unconfirmed"
    compare = confined_files.same_store_object

    def outside_lock(*args, **kwargs):
        assert not queue._queue_lock._is_owned()
        return compare(*args, **kwargs)

    monkeypatch.setattr(confined_files, "same_store_object", outside_lock)
    assert not server_maintenance._hold_split_returns(tmp_path)
    assert "_prior_terminal_unchecked" not in task


@pytest.mark.parametrize("case", ["exception", "unconfirmed", "unreadable", "running", "update-abort",
                                  "alias", "update-pending", "busy", "old-attempt", "old-handoff", "newer", "unknown"])
def test_split_retry_ending_precedes_the_restored_successor(tmp_path, monkeypatch, case):
    """Boot restores the queue before checking the old workers and only then recovers files."""
    from ouroboros import server_maintenance
    from supervisor.task_admission import working_resume_refusal
    from tests.worker_pool_support import worker

    displaced = case in ("old-attempt", "old-handoff")
    mirrored = displaced or case in ("newer", "unknown")
    queue, workers, task, drive, text, env = _saved_split_retry(
        tmp_path, monkeypatch, ended=not mirrored and case != "running")
    TID = task["id"]
    alias = tmp_path / "state" / ".."
    if mirrored:
        # This time the assignment mirror landed. Only the retained file belongs to a different handoff.
        write_task_result(tmp_path, TID, "running", task_attempt=2, execution_owner=task["_execution_owner"],
                          started_at=None)
        attempt = {"old-handoff": 2, "newer": 3}.get(case, 1)
        owner = execution_owner_record(tmp_path, {**task, "_attempt": attempt}, "pooled")
        write_task_result(drive, TID, "failed", task_attempt=attempt, execution_owner=owner,
                          root_phase_checkpoint={"post_task_synthesis": "pending_once", "project_result": None},
                          execution_handoff="other", result="Other ending", _terminal_observed=True)
        child = load_task_result(drive, TID, strict=True)
        if case == "unknown":
            obligations.remove(tmp_path, "pending_drives", TID)
    if case in ("update-abort", "update-pending"):
        from supervisor import restart_retention

        monkeypatch.setattr(restart_retention, "_update_returns", {})
        dead = SimpleNamespace(proc=SimpleNamespace(pid=None, is_alive=lambda: True))
        captured_root = alias if case == "update-abort" else tmp_path
        batch = restart_retention.capture_update_returns(captured_root, workers.RUNNING, {0: dead}, return_ids=[TID])
        workers.RUNNING[TID][restart_retention.RETAINED_FOR_BOOT] = True
        gate = batch["rows"][TID]
        if case == "update-pending":
            workers.RUNNING.clear()
            queue.restore_pending_from_snapshot()
            [gate] = workers.PENDING
            gate["drive_root"] = str(alias / drive.relative_to(tmp_path))
        with monkeypatch.context() as gap:
            gap.setattr(headless, "prepare_terminal_task_files", lambda *a, **kw: pytest.fail("live worker"))
            server_maintenance.check_stopped_update_returns(alias, batch)
        assert gate["_prior_terminal_unchecked"] == "ownership_unconfirmed"
        assert "_prior_terminal_unchecked" not in task  # RUNNING is serialized whole
        dead.proc.is_alive = lambda: False
        server_maintenance.check_stopped_update_returns(alias, batch)
        batch["quiesced"] = True
        with queue._queue_lock:
            assert restart_retention.recover_aborted_update(tmp_path, workers.RUNNING, workers.PENDING)
        sent = worker(None, monkeypatch)
        workers.assign_tasks()
        assert not sent and not workers.PENDING and not workers.RUNNING
        assert load_task_result(tmp_path, TID, strict=True)["result"] == text
        return
    workers.RUNNING.clear()  # crash before the outbox or checkpoint retirement
    queue.restore_pending_from_snapshot()
    [successor] = workers.PENDING
    assert successor["_attempt"] == 3 and successor["_working_recovery"]["from_attempt"] == 2
    assert budget_hold_fact(successor)["door"] == "app_stop"
    assert load_task_result(tmp_path, TID, strict=True)["task_attempt"] == (2 if mirrored else 1)
    assert working_resume_refusal(successor, tmp_path) == "saved_work_unverified"
    assert not queue.resume_budget_paused_task(TID)["ok"]
    sent = worker(None, monkeypatch)

    def recover(pids):
        return server_maintenance._run_startup_task_recovery(
            alias if case == "alias" else tmp_path, tmp_path, skip_live_data=False, prior_worker_pids=pids)

    if case in ("unknown", "newer"):
        report = recover({})
        assert TID in report["unresolved"] and report["errors"]
        assert successor["_prior_terminal_unchecked"] is True
        assert load_task_result(drive, TID, strict=True) == child
        assert not queue.resume_budget_paused_task(TID)["ok"]
        workers.assign_tasks()
        assert not sent and workers.PENDING == [successor]
        return
    if displaced or case in ("unconfirmed", "unreadable", "running", "busy"):
        from tests._store_shared import unreadable_result

        with monkeypatch.context() as gap:
            if case == "unreadable":
                unreadable_result(gap, TID, root=drive)
            if case == "busy":
                gap.setattr(workers.WORKERS[0], "busy_task_id", TID)
            if displaced:
                from ouroboros import history_retention
                retain = history_retention.retain_late_result

                def interrupt(*args, **kwargs):
                    if case == "old-attempt":
                        raise OSError("archive unavailable")
                    saved = retain(*args, **kwargs)
                    obligations.drive_started(tmp_path, {**task, "_phase_generation": "changed"})
                    return saved

                gap.setattr(history_retention, "retain_late_result", interrupt)
            gap.setattr(headless, "prepare_terminal_task_files", lambda *a, **kw: pytest.fail("premature copy"))
            report = recover(None if case in ("unconfirmed", "running") else {})
        assert TID in report["unresolved"] and report["errors"] and not report["recovered"]
        if displaced or case == "unreadable":
            assert successor["_prior_terminal_unchecked"] is True
            if displaced:
                assert load_task_result(drive, TID, strict=True) == child
        else:
            assert successor["_prior_terminal_unchecked"] == "ownership_unconfirmed"
        assert not queue.resume_budget_paused_task(TID)["ok"]
        workers.assign_tasks()
        assert not sent and workers.PENDING == [successor]
        if case == "old-handoff":
            assert obligations.members(tmp_path, "pending_drives")[TID]["handoff"] == "changed"
            obligations.drive_started(tmp_path, task)  # restore the original receipt for the clean boot
        assert obligations.members(tmp_path, "pending_drives")[TID]["handoff"] == "next"
        if case == "unreadable":  # a queued working continuation may also carry a global budget pause
            successor["_budget_pause"] = {"status": "paused_before_dispatch", "continuation": "working",
                                           "replay_safe": False, "scope": "global"}
        queue.persist_queue_snapshot(reason="main_loop")
        assert "_prior_terminal_unchecked" not in queue.QUEUE_SNAPSHOT_PATH.read_text(encoding="utf-8")
        workers.PENDING.clear()
        queue.restore_pending_from_snapshot()  # the next boot owns a saved PENDING successor
        [successor] = workers.PENDING
        if case == "unreadable":
            assert successor["_budget_pause"]["continuation"] == "working"
    report = recover({})
    assert TID in report["protected"] and not report["errors"], report
    if displaced or case == "running":
        assert not report["recovered"] and budget_hold_fact(successor)["door"] == "app_stop"
        assert not working_resume_refusal(successor, tmp_path)
        assert queue.resume_budget_paused_task(TID)["ok"]
        workers.assign_tasks()
        assert [(row["id"], row["_attempt"]) for row in sent] == [(TID, 3)]
        if displaced:
            from ouroboros.artifacts import read_actor_source_bytes

            [retry] = sent
            reopened = load_task_result(drive, TID, strict=True)
            assert not (reopened.keys() & {"root_phase_checkpoint", "execution_handoff", "started_at", "terminal_time"})
            assert agent.OuroborosAgent._persist_running_record(SimpleNamespace(env=env, _task_started_ts=time.time()), retry)
            assert load_task_result(drive, TID, strict=True)["status"] == "running"
            retry["_skip_post_task_synthesis"] = True
            text, _, _ = _emit(env, retry)
            assert headless.prepare_terminal_task_files(tmp_path, retry)["terminal_source_present"]
            ended = load_task_result(tmp_path, TID, strict=True)
            assert (ended["task_attempt"], ended["status"], ended["result"]) == (3, "completed", text)
            [late] = ended["late_attempt_results"]
            assert json.loads(read_actor_source_bytes(tmp_path, TID, late["source_ref"])) == child
    else:
        assert report["recovered"] == [TID]
        workers.assign_tasks()
        assert not sent and not workers.PENDING and not workers.RUNNING
        assert not queue.resume_budget_paused_task(TID)["ok"]
        ended = load_task_result(tmp_path, TID, strict=True)
        assert (ended["task_attempt"], ended["reason_code"], ended["result"]) == (2, "task_exception", text)
        assert ended["admitted_dispatch_attempt"] == 2 and TID not in obligations.members(tmp_path, "pending_drives")


def _stopped_again(tmp_path, monkeypatch, *, ended, question=False, named=True):
    """A wait one update returned meets the next one. Its row says waiting even before the new worker has parked again;
    if that worker ended by itself first (``ended``), only its own drive says so. This update's stop has put the row in
    the queue and has yet to look at the drive. Its receipt names the wait, unless that came too late (``named``)."""
    from ouroboros import owner_wait
    from supervisor import restart_retention, restart_returns
    from tests._budget_pause_exact_helpers import _save_warm_sleep

    queue, workers, task, drive, text, env = _saved_split_retry(tmp_path, monkeypatch, ended=False)
    tid = task["id"]
    _pool_events(workers, monkeypatch)
    assert agent.OuroborosAgent._persist_running_record(SimpleNamespace(env=env), task)
    task["_owner_wait_resume"] = {**_save_warm_sleep(tmp_path, tid, attempt=2, question=question),
                                  "restart_transaction_id": "earlier"}
    if ended:
        text, _, _ = agent._task_exception_terminal(env, task, RuntimeError("return failed"), drive / "logs")
    assert load_task_result(drive, tid, strict=True)["status"] == ("failed" if ended else "running")
    monkeypatch.setattr(restart_retention, "_update_returns", {})
    monkeypatch.setattr(restart_returns, "AWAITING_UPDATE", set())
    dead = SimpleNamespace(proc=SimpleNamespace(pid=None, is_alive=lambda: False))
    batch = restart_retention.capture_update_returns(tmp_path, workers.RUNNING, {0: dead}, return_ids=[])
    waits = owner_wait.prepare_owner_wait_handoffs(tmp_path, workers.RUNNING, "update", direct=()) if named else set()
    with monkeypatch.context() as updating:
        updating.setattr(workers, "_repo_writer_gate_reason", "managed_update")
        restart_retention.prepare_restart_returns(tmp_path, workers.RUNNING, workers.PENDING, transaction_id="update",
                                                  owner_wait_ids=waits)
    workers.kill_workers(force=True, terminal_status="interrupted", result_reason="Update.", retain_saved_work=True,
                         preserve_pending=True, preserve_running_task_ids=waits, update_return_id="update")
    [row] = workers.PENDING
    assert row["_attempt"] == 2
    return queue, workers, row, batch, drive, text


def _restored(monkeypatch, queue, workers):
    """Another process takes the queue as it was saved. What was found out in memory only does not come with it."""
    from ouroboros import delegate_recovery
    from supervisor import restart_returns

    queue.persist_queue_snapshot(reason="main_loop")
    assert "_prior_terminal_unchecked" not in queue.QUEUE_SNAPSHOT_PATH.read_text(encoding="utf-8")
    workers.PENDING.clear()
    monkeypatch.setattr(delegate_recovery, "_PROCESS_GENERATION", f"after-{delegate_recovery._PROCESS_GENERATION}")
    monkeypatch.setattr(restart_returns, "AWAITING_UPDATE", set())
    queue.restore_pending_from_snapshot()
    [row] = workers.PENDING
    assert row["_prior_terminal_unchecked"] == "ownership_unconfirmed"
    return row


def _confirmed_exit(root):
    """The launcher saw exit 42, and the finalizer confirmed the update before the queue was read again."""
    from ouroboros import delegate_recovery

    receipt = delegate_recovery._read_restart_transaction(root, "update")
    assert receipt["update_confirmed_at"] == ""
    delegate_recovery._write_restart_transaction(root, {
        **receipt, "status": "normal_exit_acknowledged", "exit_code": 42, "update_confirmed_at": "then"})


@pytest.mark.parametrize("ended", [True, False])
def test_an_update_keeps_the_ending_behind_a_wait_it_returns_again(tmp_path, monkeypatch, ended):
    """The next update's stop keeps the ending of a worker that did not live to park again and starts nobody over it."""
    from ouroboros import server_maintenance
    from tests.worker_pool_support import worker

    _, workers, row, batch, _, text = _stopped_again(tmp_path, monkeypatch, ended=ended)
    before = load_task_result(tmp_path, row["id"], strict=True)
    assert row["_owner_wait_resume"]["awaits_update"] == "update"
    assert (before["status"], before["owner_wait"]["state"]) == ("running", "waiting")
    server_maintenance.check_stopped_update_returns(tmp_path, batch)
    after = load_task_result(tmp_path, row["id"], strict=True)
    if not ended:
        assert after == before and workers.PENDING == [row] and "_prior_terminal_unchecked" not in row
        return
    assert after.get("result") == text
    sent = worker(None, monkeypatch)
    workers.assign_tasks()
    assert not sent and not workers.PENDING


def _retry_splits(queue):
    from supervisor.queue_snapshot import archive_recovery_owed, settle_archive_recovery

    assert archive_recovery_owed(queue)
    settle_archive_recovery(queue, stop_requested=lambda: False)


def test_only_the_proved_split_attempt_can_end_over_its_own_retained_sleep(tmp_path, monkeypatch):
    from ouroboros.terminal_time import split_attempt_fields
    from supervisor.restart_retention import retain_sleep_checkpoint
    from tests._budget_pause_exact_helpers import _save_warm_sleep

    _, _, task, drive, _, _ = _saved_split_retry(tmp_path, monkeypatch, ended=True)
    tid = task["id"]
    _save_warm_sleep(tmp_path, tid, attempt=2)
    pause = retain_sleep_checkpoint(tmp_path, tid, 2)
    current = load_task_result(tmp_path, tid, strict=True)
    ending = load_task_result(drive, tid, strict=True)
    assert current["task_attempt"] == 1
    assert split_attempt_fields(tmp_path, drive, None, current, ending)["task_attempt"] == 2
    assert not split_attempt_fields(tmp_path, drive, task, current, ending)  # a live executor cannot lift this pause
    for changed in ({"_owner_hold": True}, {"status": "cancel_requested"}, {"resource_limit": {"reason": "panic_hold"}},
                    {"owner_pause": {"state": "paused"}}, {"budget_pause": {**pause, "grant": {"grant_id": "held"}}},
                    {"resource_limit": {"status": "budget_hold", "reason": "owner"}},
                    {"budget_pause": {**pause, "reason": "owner"}}, {"budget_pause": {**pause, "task_attempt": 3}},
                    {"owner_wait": {**current["owner_wait"], "wait_id": "another"}}):
        assert not split_attempt_fields(tmp_path, drive, None, {**current, **changed}, ending)
    assert not split_attempt_fields(tmp_path, drive, None, current, {**ending, "execution_handoff": "another"})
    assert not split_attempt_fields(tmp_path, drive, None, current, {**ending, "drive_root": str(tmp_path)})


@pytest.mark.parametrize(("unread", "hold"), [
    ("split", "saved_sleep_recovery"), ("owner", "owner_restart_hold"), ("replica", "panic_hold")])
def test_archive_retries_a_missed_assignment_under_the_saved_sleep(tmp_path, monkeypatch, unread, hold):
    """The worker ended before its start was mirrored. Only the inner drive comparison fails on both passes."""
    import os
    from ouroboros import server_maintenance, terminal_time
    from ouroboros.task_store import patch_document
    from supervisor import restart_returns
    from supervisor.restart_retention import park_saved_pause
    from tests._budget_pause_exact_helpers import _save_warm_sleep

    q, pool, task, drive, text, _ = _saved_split_retry(tmp_path, monkeypatch, ended=True)
    tid = task["id"]
    _save_warm_sleep(tmp_path, tid, attempt=2)
    parked = park_saved_pause(task, 2, tmp_path, pause_source="restart", sleep_hold_reason=hold)
    pool.RUNNING.clear()
    pool.PENDING.append(parked)
    monkeypatch.setattr(restart_returns, "AWAITING_UPDATE", set())
    current = load_task_result(tmp_path, tid, strict=True)
    assert current["task_attempt"] == 1 and current["resource_limit"]["reason"] == hold
    # Give the replica its own spelling so the earlier queue and receipt comparisons still succeed.
    replica_path = str(drive) + os.sep + "."
    if unread == "replica":
        patch_document(drive, tid, lambda row: {**row, "drive_root": replica_path})
    pair = {"split": (drive, tmp_path), "owner": (str(tmp_path.resolve()), tmp_path),
            "replica": (replica_path, drive)}[unread]
    same_drive = terminal_time.same_drive
    failures = []

    def missing(recorded, root):
        if (recorded, root) != pair:
            return same_drive(recorded, root)
        failures.append(q._queue_lock._is_owned())
        return None

    returns = server_maintenance._hold_split_returns(tmp_path)
    report = {"recovered": [], "unresolved": [], "errors": []}
    with monkeypatch.context() as gap:
        gap.setattr(terminal_time, "same_drive", missing)
        server_maintenance._check_split_returns(tmp_path, returns, report)
        assert report["unresolved"] == [tid] and failures
        before = len(failures)
        _retry_splits(q)
        assert len(failures) > before and not any(failures)
        assert restart_returns.split_check_owed(parked) and budget_hold_fact(parked)["reason"] == hold
        assert load_task_result(tmp_path, tid, strict=True) == current
    _retry_splits(q)
    result = load_task_result(tmp_path, tid, strict=True)
    assert (result["task_attempt"], result["result"]) == (2, text)
    assert not pool.RUNNING and not restart_returns.split_check_owed(parked)


@pytest.mark.parametrize("change", ["generation", "row", "removed"])
def test_an_old_drive_read_cannot_clear_a_newer_gate(tmp_path, monkeypatch, change):
    from ouroboros import server_maintenance
    from supervisor import ended_work_helpers, queue_snapshot
    from tests._store_shared import unreadable_result

    queue, workers, row, batch, drive, _ = _stopped_again(tmp_path, monkeypatch, ended=False)
    disk = unreadable_result(monkeypatch, row["id"], root=drive)
    server_maintenance.check_stopped_update_returns(tmp_path, batch)
    disk["on"] = False
    stopped, read, checked = [], ended_work_helpers.recover_split_ending, []

    def during(root, task):
        assert read(root, task) is None
        checked.append(queue._queue_lock._is_owned())
        with queue._queue_lock:
            if change == "generation":
                stopped.append(True)
            elif change == "removed":
                workers.PENDING.remove(row)
            else:
                row["priority"] = 17

    monkeypatch.setattr(ended_work_helpers, "recover_split_ending", during)
    queue_snapshot.settle_archive_recovery(queue, stop_requested=lambda: bool(stopped))
    assert checked == [False] and row["_prior_terminal_unchecked"] is True
    assert workers.PENDING == ([] if change == "removed" else [row])


@pytest.mark.parametrize("boot,retry", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("ended", [True, False])
def test_split_wait_deadline_needs_verified_absence(tmp_path, monkeypatch, boot, retry, ended):
    """The deadline passes before the first drive check. Even an old reaper marker must keep the prior winner."""
    import queue as stdqueue
    from ouroboros import server_maintenance
    from supervisor import queue_timeouts
    from supervisor.restart_returns import settle_update_waits
    from tests._store_shared import unreadable_result

    queue, workers, row, batch, drive, text = _stopped_again(tmp_path, monkeypatch, ended=ended)
    tid, jobs = row["id"], stdqueue.Queue()
    monkeypatch.setattr(queue, "_ensure_reaper_started", lambda: None)
    monkeypatch.setattr(queue, "_reap_queue", jobs)
    monkeypatch.setattr(queue_timeouts, "_pending_deadline_jobs", {})
    assert row["_prior_terminal_unchecked"] == "ownership_unconfirmed"
    if retry:
        row.update(workers._make_terminalization_retry_task(
            row, tid, reason="Elapsed before dispatch", status="failed", trigger="deadline"))
    if boot:
        _confirmed_exit(tmp_path)
        row = _restored(monkeypatch, queue, workers)
    row["deadline_at"] = "2000-01-01T00:00:00Z"
    disk = unreadable_result(monkeypatch, tid, root=drive)

    def still_held():
        assert not queue_timeouts.pending_deadline_expirable(row)
        queue.enforce_task_timeouts()
        assert jobs.empty() and bool(row.get("_terminalization_retry")) == retry
        assert load_task_result(tmp_path, tid, strict=True)["status"] == "running"

    still_held()
    if boot:
        server_maintenance._run_startup_task_recovery(tmp_path, tmp_path, skip_live_data=False, prior_worker_pids={})
    else:
        server_maintenance.check_stopped_update_returns(tmp_path, batch)
        batch["quiesced"] = True
        assert workers.open_repo_writer_admission_after_update_abort()
    assert row["_prior_terminal_unchecked"] is True
    _retry_splits(queue)
    still_held()
    disk["on"] = False
    _retry_splits(queue)
    settle_update_waits(queue)  # the drive answered just after this tick's deadline pass
    queue.enforce_task_timeouts()
    if not ended or retry:
        queue_timeouts._reap_pending_deadline(jobs.get_nowait())
    stored = load_task_result(tmp_path, tid, strict=True)
    assert stored["reason_code"] == ("task_exception" if ended else "deadline")
    assert not ended or stored["result"] == text
    assert jobs.empty() and not workers.RUNNING


@pytest.mark.parametrize("case,ended", [
    *((case, ended) for case in ("unread at the stop", "the stop was cut short", "a question", "read at the start")
      for ended in (True, False)), ("a busy publisher", True), ("locked read", True), ("drive identity", True)])
def test_a_start_looks_for_the_ending_an_updates_stop_did_not_see(tmp_path, monkeypatch, case, ended):
    """The stop could not read that worker's drive, or was cut short before it looked. The saved queue cannot say so:
    the next start looks itself, and the archive duty retries an unanswered read. An ending it finds is published, and
    nobody starts over it. A helper that was still at work goes on once, in the wait it was in, as the same attempt."""
    from ouroboros import server_maintenance
    from tests._store_shared import unreadable_result
    from tests.worker_pool_support import worker

    queue, workers, row, batch, drive, text = _stopped_again(
        tmp_path, monkeypatch, ended=ended, question=case == "a question")
    tid, wait_id = row["id"], row["_owner_wait_resume"]["wait_id"]
    disk = unreadable_result(monkeypatch, tid, root=drive)
    if case == "unread at the stop":
        server_maintenance.check_stopped_update_returns(tmp_path, batch)
        assert row["_prior_terminal_unchecked"] is True
    _confirmed_exit(tmp_path)
    row = _restored(monkeypatch, queue, workers)
    sent = worker(None, monkeypatch)
    disk["on"] = case not in ("read at the start", "a busy publisher", "locked read", "drive identity")
    with monkeypatch.context() as gap:
        failures = []
        if case in ("a busy publisher", "locked read"):
            import errno
            from ouroboros.task_custody import CustodyBusy, holds_task_custody_lock

            def locked(root, name, **kwargs):
                if root == drive and name == tid and holds_task_custody_lock(tmp_path, tid):
                    failures.append(queue._queue_lock._is_owned())
                    if case == "a busy publisher":
                        raise CustodyBusy("another publisher has it")
                    raise OSError(errno.EIO, "second read")
                return load_task_result(root, name, **kwargs)

            gap.setattr(headless, "load_task_result", locked)
        elif case == "drive identity":
            from ouroboros.terminal_time import same_drive

            def missing_identity(recorded, root):
                if (recorded, root) != (str(drive), drive):
                    return same_drive(recorded, root)
                failures.append(queue._queue_lock._is_owned())
                return None

            gap.setattr("ouroboros.terminal_time.same_drive", missing_identity)
        report = server_maintenance._run_startup_task_recovery(
            tmp_path, tmp_path, skip_live_data=False, prior_worker_pids={})
        if case == "read at the start":
            assert report["recovered"] == [tid] * ended and not report["errors"], report
        else:
            assert tid in report["unresolved"], report
            if case == "drive identity":
                assert failures == [False]
            _retry_splits(queue)
            if case in ("a busy publisher", "locked read", "drive identity"):
                assert failures == [False, False]
            with monkeypatch.context() as tick:
                tick.setattr("supervisor.ended_work_helpers.recover_split_ending",
                             lambda *_a: pytest.fail("drive recovery on assignment"))
                workers.assign_tasks()
            assert not sent and workers.PENDING == [row] and row["_prior_terminal_unchecked"] is True
            assert budget_hold_fact(row) is None, "it is asked again, not given up to Resume"
    disk["on"] = False
    if case != "read at the start":
        _retry_splits(queue)
    for _ in range(2):
        workers.assign_tasks()
    assert [(start["id"], start["_attempt"], start["_owner_wait_resume"]["wait_id"]) for start in sent] == (
        [] if ended else [(tid, 2, wait_id)])
    assert not workers.PENDING
    if ended:
        stored = load_task_result(tmp_path, tid, strict=True)
        assert (stored["task_attempt"], stored["result"]) == (2, text) and not workers.RUNNING


@pytest.mark.parametrize("case,ended", [("unread", True), ("unread", False), ("unproven exit", True),
                                        ("unproven exit", False), ("a later start's ending", False)])
def test_resume_starts_nobody_over_an_ending_that_was_not_read(tmp_path, monkeypatch, case, ended):
    """A sleep the update came too late to name waits for my human, and so does one whose worker may have ended and
    this start can never tell. Resume is refused until that is known: the duty that reads the drive, or the next start
    with proof of the exit, publishes the ending or leaves the sleep to Resume."""
    from ouroboros import server_maintenance
    from tests._store_shared import unreadable_result
    from tests.worker_pool_support import worker

    queue, workers, row, _, drive, text = _stopped_again(tmp_path, monkeypatch, ended=ended, named=case != "unread")
    tid = row["id"]
    if case == "a later start's ending":  # nothing here proves that start, so its ending is neither taken nor lost
        write_task_result(drive, tid, "failed", task_attempt=3, execution_handoff="other", result="Other ending",
                          execution_owner=execution_owner_record(tmp_path, {**row, "_attempt": 3}, "pooled"),
                          _terminal_observed=True)
    _confirmed_exit(tmp_path)
    _restored(monkeypatch, queue, workers)
    sent = worker(None, monkeypatch)
    disk = unreadable_result(monkeypatch, tid, root=drive)
    disk["on"] = case == "unread"

    def recover(pids):
        return server_maintenance._run_startup_task_recovery(
            tmp_path, tmp_path, skip_live_data=False, prior_worker_pids=pids)

    assert tid in recover(None if case == "unproven exit" else {})["unresolved"]
    if case != "unproven exit":
        _retry_splits(queue)
    for _ in range(2):
        workers.assign_tasks()
    [row] = workers.PENDING
    assert not sent and row["_attempt"] == 2 and budget_hold_fact(row)["reason"] == "saved_sleep_recovery"
    assert queue.resume_budget_paused_task(tid)["error"] == "saved_work_unverified"
    disk["on"] = False
    if case == "unproven exit":
        _restored(monkeypatch, queue, workers)
        assert not (report := recover({}))["errors"], report
    if case == "unread":
        _retry_splits(queue)
    workers.assign_tasks()
    if case == "a later start's ending":
        assert workers.PENDING and queue.resume_budget_paused_task(tid)["error"] == "saved_work_unverified"
    elif ended:
        assert load_task_result(tmp_path, tid, strict=True)["result"] == text and not workers.PENDING
    else:
        assert not sent and queue.resume_budget_paused_task(tid)["ok"]
    workers.assign_tasks()
    resumed = not ended and case != "a later start's ending"
    assert [(start["id"], start["_attempt"]) for start in sent] == [(tid, 2)] * resumed


@pytest.mark.parametrize("case", ["stamped", "legacy", "possible_only", "equal", "unnumbered"])
def test_retire_older_split_ending_preserves_original_fanout_fields(root, case):
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.history_retention import retire_displaced_split_ending
    from ouroboros.task_store import patch_document, read_document
    from supervisor.ended_work_helpers import recover_split_ending

    env, task, first, _ = _retry(root, split=True, mirror=case != "possible_only")
    drive = env.drive_root
    successor = {**task, "_attempt": 3, "_working_recovery": {"source_task_id": TID, "from_attempt": 2}}
    debt = obligations.members(root, "pending_drives")[TID]
    if case != "stamped":  # the previous release recorded the drive and launch but no owner here
        del debt["execution_owner"]
        obligations.add(root, "pending_drives", TID, debt)
    seen = {"equal": 2, "unnumbered": None}.get(case, 1)
    producer = task if seen == 2 else first
    write_task_result(drive, TID, "failed", task_attempt=seen, _terminal_observed=True,
                      execution_owner=producer["_execution_owner"] if seen else None,
                      result="Earlier ending", **({"execution_handoff": "first"} if case == "stamped" else {}))
    for path in (root, drive):
        patch_document(path, TID, lambda row: {**row, "swarm_efficiency": {
            "wave_count": 2, "inter_wave_latency_sec_total": 4.5}})
    prior = read_document(drive, TID)
    source = load_task_result(drive, TID, strict=True)
    assert source["swarm_efficiency"] == {"fanout_count": 2, "fanout_interval_sec_total": 4.5}
    current = load_task_result(root, TID, strict=True)
    if case in ("possible_only", "equal", "unnumbered"):
        assert not retire_displaced_split_ending(root, drive, successor, current, source, debt)
        assert read_document(drive, TID) == prior and load_task_result(root, TID, strict=True) == current
        return
    assert recover_split_ending(root, successor) is None
    assert load_task_result(drive, TID)["status"] == "running"
    [kept] = load_task_result(root, TID)["late_attempt_results"]
    assert json.loads(read_actor_source_bytes(root, TID, kept["source_ref"])) == prior


def _saved_split_retry(tmp_path, monkeypatch, *, ended):
    from ouroboros import server_maintenance, task_results
    from supervisor.task_admission import record_project_dispatch_possible

    queue, _, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path)
    monkeypatch.setattr(server_maintenance, "DATA_DIR", tmp_path)
    TID = "saved-split"
    drive = headless.prepare_task_drive(tmp_path, TID, "empty")
    env = agent.Env(repo_dir=tmp_path, drive_root=drive, budget_drive_root=tmp_path)
    task = _queued(TID, root_task_id=TID, delegation_role="root", _project_scope_none=True,
                   drive_root=str(drive), budget_drive_root=str(tmp_path))
    # The previous start survives on the issuing drive. The retry's dispatch landed,
    # but neither its assignment mirror nor the worker's new start reached that drive.
    write_task_result(tmp_path, TID, "interrupted", task_attempt=1, started_at="2026-01-01T00:00:00Z",
                      execution_owner=execution_owner_record(tmp_path, task, "pooled"), **task_results.initial_card(task))
    task.update(_attempt=2, _phase_generation="next", admitted_dispatch="possible")
    assert record_project_dispatch_possible(task)
    obligations.drive_started(tmp_path, task)
    task["_execution_owner"] = execution_owner_record(tmp_path, task, "pooled")
    write_task_result(drive, TID, "running", task_attempt=2, execution_owner=task["_execution_owner"],
                      started_at="2026-01-01T00:01:00Z", **task_results.initial_card(task))
    ctx, limit = _loop_ctx(tmp_path, TID, attempt=2)
    ctx.drive_root = env.drive_root
    assert wc.save_round(limit, "pre_effect")
    workers.RUNNING[TID] = {"task": task, "attempt": 2, "worker_id": 0}
    queue.persist_queue_snapshot(reason="main_loop")
    text = None
    if ended:
        text, _, _ = agent._task_exception_terminal(env, task, RuntimeError("loop failed"), env.drive_root / "logs")
        child = load_task_result(env.drive_root, TID, strict=True)
        assert child["status"] == "failed" and child["execution_handoff"] == "next"
        assert not wc.final_answer_registered(tmp_path, TID, strict=True)
    return queue, workers, task, drive, text, env


@pytest.mark.parametrize("case", ["ended", "unreadable", "only-handoff", "running", "empty", "wrong-handoff"])
def test_watchdog_stop_after_running_snapshot_lost_its_split_successor(tmp_path, monkeypatch, case):
    """Stop predates restoration. The first boot cannot check the old pool and publishes an empty queue."""
    from ouroboros import cancel_intents, server_maintenance
    from ouroboros.terminal_projection import settle_terminal_projection
    from supervisor import task_lifecycle
    from tests._post_task_synthesis import _close, _move, _rows
    from tests._store_shared import delete_result, unreadable_result

    ended = case not in {"empty", "running"}
    queue, workers, task, drive, text, _ = _saved_split_retry(tmp_path, monkeypatch, ended=ended)
    tid = task["id"]
    events = _pool_events(workers, monkeypatch)
    monkeypatch.setattr("ouroboros.agent_task_pipeline.recover_pending_root_post_task_synthesis", lambda *a, **kw: 0)
    if case == "empty":
        assert delete_result(drive, tid)
    if case == "only-handoff":
        write_task_result(tmp_path, tid, "interrupted", drive_root=None)
    if case == "wrong-handoff":
        write_task_result(drive, tid, "failed", execution_handoff="unconfirmed")
    request = cancel_intents.request_cancel(tmp_path, tid, source="http_single", requested_by="owner", reason="Stop")
    before = load_task_result(tmp_path, tid, strict=True)
    child = load_task_result(drive, tid, strict=True)
    debt = obligations.members(tmp_path, "pending_drives")[tid]
    assert not before.get("child_drive_root") and before["task_attempt"] == 1 and debt["handoff"] == "next"
    if case == "only-handoff":
        assert not before.get("drive_root")
    workers.RUNNING.clear()
    assert queue.restore_pending_from_snapshot() == 0
    assert not workers.PENDING
    assert queue.persist_queue_snapshot(reason="startup")

    def sweep():
        return task_lifecycle.sweep_cancel_intents(now=time.time() + 60)

    def still_owed():
        assert sweep() == {tid: queue.CANCEL_FAILED}
        intent = cancel_intents.active_intent(tmp_path, tid, strict=True)
        assert intent["state"] == "requested" and intent["request_id"] == request["request_id"]
        assert load_task_result(tmp_path, tid, strict=True) == before
        assert obligations.members(tmp_path, "pending_drives")[tid] == debt
        assert not any(event["type"] == "task_done" for event in events)

    with monkeypatch.context() as gap:
        gap.setattr(headless, "prepare_terminal_task_files", lambda *a, **kw: pytest.fail("old pool unchecked"))
        still_owed()  # between restore and the prior-worker decision
        report = server_maintenance._run_startup_task_recovery(
            tmp_path, tmp_path, skip_live_data=False, prior_worker_pids=None)
        assert "prior_worker_ownership_unconfirmed" in report["errors"]
        still_owed()
    assert load_task_result(drive, tid, strict=True) == child
    queue.init(tmp_path, restore_owed=True)
    assert queue.restore_pending_from_snapshot() == 0 and not workers.PENDING
    if ended:
        _move(tmp_path, tid)  # the journal follows the binding at publication
    gap = unreadable_result(monkeypatch, tid, root=drive)
    gap["on"] = case in {"unreadable", "only-handoff"}
    report = server_maintenance._run_startup_task_recovery(
        tmp_path / "state" / "..", tmp_path, skip_live_data=False, prior_worker_pids={})
    assert report["prior_workers_ended"]
    if case == "empty":  # A later boot must not inherit that proof.
        queue.init(tmp_path, restore_owed=True)
        assert queue.restore_pending_from_snapshot() == 0
        still_owed()
        server_maintenance._run_startup_task_recovery(
            tmp_path, tmp_path, skip_live_data=False, prior_worker_pids={})
    if case == "wrong-handoff" or gap["on"]:
        still_owed()
        gap["on"] = False
        if case == "wrong-handoff":
            assert load_task_result(drive, tid, strict=True) == child
            return
    assert sweep() == {tid: queue.CANCEL_ALREADY_SETTLED if ended else queue.CANCEL_CANCELLED}
    assert not sweep() and not cancel_intents.active_intent(tmp_path, tid, strict=True)
    row = load_task_result(tmp_path, tid, strict=True)
    if ended:
        assert (row["task_attempt"], row["reason_code"], row["result"]) == (2, "task_exception", text)
        assert row["execution_owner"] == child["execution_owner"] and row["execution_handoff"] == "next"
        assert "cancel_origin" not in row and tid not in obligations.members(tmp_path, "pending_drives")
        _close(tmp_path, tid)  # synthetic phase completion, no model or worker
        for _ in range(2):
            settle_terminal_projection(tmp_path, tid)
        assert [(entry["task_id"], entry["kind"]) for entry in _rows()] == [(tid, "blocked")]
    else:
        assert row["status"] == "cancelled" and row["cancel_origin"]["request_id"] == request["request_id"]


def _boot_to_store(root, monkeypatch, *, before_ready=None):
    """Enter lifespan on a fake app. Optionally take its real providerless callback off the boot thread."""
    import asyncio
    from threading import Event

    import server

    class AtStore(Exception):
        pass

    def published(drive, **kw):
        assert drive == root
        if before_ready is None:
            raise AtStore

    callbacks = []

    def registered(drive, dialogue, after_extensions):
        assert drive == root
        callbacks.append(after_extensions)
        raise AtStore

    async def enter():
        async with server.lifespan(SimpleNamespace(state=SimpleNamespace(drive_root=root))):
            pytest.fail("started serving")

    with monkeypatch.context() as boot:
        def idle(*args, **kwargs):
            pass

        for name in ("_extensions_ready", "_supervisor_ready", "_supervisor_init_done"):
            boot.setattr(server, name, Event())
        for name in ("_body_stop", "_event_loop", "_dialogue_bridge", "_supervisor_error", "_bootstrap_ok"):
            boot.setattr(server, name, None)
        boot.setattr(server, "BOOT", SimpleNamespace(reset=idle))
        boot.setattr(server.display_projections, "reopen", idle)
        boot.setattr(server, "admit_data_root", idle)
        boot.setattr(server.server_boot, "begin_settings_tier_boot", idle)
        boot.setattr(server.server_boot, "prepare_process_scope", idle)
        boot.setattr(server, "start_ws_heartbeat", idle)
        boot.setattr(server.server_boot, "hold_interrupted_reset", idle)
        boot.setattr(server, "start_settings", lambda _: ({}, ""))
        boot.setattr(server, "apply_runtime_provider_defaults", lambda s: (s, False, []))
        boot.setattr(server, "_apply_settings_to_env", idle)
        boot.setattr(server.served_ui, "apply", idle)
        boot.setattr("ouroboros.config.initialize_runtime_mode_baseline", idle)
        boot.setattr(server, "needs_local_model_autostart", idle)
        boot.setattr("ouroboros.gateway.history_reader.begin_generation", idle)
        boot.setattr(server.store_switch, "start", published)
        if before_ready is not None:
            for name in ("_exit_signalled", "_supervisor_stop"):
                boot.setattr(server, name, Event())
            boot.setattr(server, "_boot_stopping", lambda: False)
            boot.setattr(server, "REPO_DIR", root)
            boot.setattr(server, "bind_body_lifespan", lambda *a, **kw: idle)
            boot.setattr(server, "has_startup_ready_provider", lambda _: False)
            boot.setattr(server, "_start_supervisor_if_needed", lambda _: pytest.fail("started a supervisor"))
            boot.setattr(server, "_await_extensions_ready", lambda _: True)
            boot.setattr(server, "_startup_worker_pids", lambda _: {})
            boot.setattr(server.server_boot, "recover_dialogue", idle)
            boot.setattr("ouroboros.gateway.update_progress.finalizer_started", idle)
            boot.setattr("supervisor.update_merge.set_assisted_admission_generation", idle)
            boot.setattr(server.store_switch, "when_ready", registered)
        with pytest.raises(AtStore):
            asyncio.run(enter())
        if before_ready is not None:
            [after_extensions] = callbacks
            before_ready(after_extensions)
            hold = queue.prior_pool(root).providerless_hold
            assert hold()
            boot.setattr(server, "_supervisor_starts", server._supervisor_starts + 1)
            assert not hold()  # Settings took over this very callback's boot.


def _http_stop(root, key, action_id=""):
    import asyncio
    from unittest.mock import AsyncMock
    from ouroboros.gateway.tasks import api_task_cancel

    body = json.dumps({"stop_action_id": action_id}).encode() if action_id else b""
    call = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(drive_root=root)),
                           path_params={"task_id": key}, body=AsyncMock(return_value=body),
                           json=AsyncMock(return_value=json.loads(body) if body else {}))
    return asyncio.run(api_task_cancel(call))


def _first_stop_read_failure(root, monkeypatch, tid, drive, stop, active, case):
    from unittest.mock import Mock

    from ouroboros import cancel_intents as ci, store
    from supervisor.task_ownership import TaskOwnershipRead

    before = load_task_result(root, tid, strict=True)

    def before_ready(ready):
        if case == "first-handoff-busy":
            # The missing start mirror leaves the physical assignment as our only placement proof.
            debt = obligations.members(root, "pending_drives")[tid]
            read_row, lost = store.Txn.get_row, []

            def busy_handoff(txn, set_name, identity):
                if set_name == "pending_drives" and identity == tid:
                    lost.append(identity)
                    raise store.StoreBusy("handoff read busy")
                return read_row(txn, set_name, identity)

            with monkeypatch.context() as gap:
                gap.setattr(store.Txn, "get_row", busy_handoff)
                refused = stop(tid)
            assert refused.status_code == 503 and json.loads(refused.body)["reason_code"] == "cancel_intent_write_failed"
            assert lost == [tid] and not active()
            assert load_task_result(root, tid, strict=True) == before
            assert obligations.members(root, "pending_drives")[tid] == debt
            # Fail the placement comparison, not prior_pool's check of the server's own root.
            from ouroboros.terminal_time import same_drive

            compared = []

            def unreadable_identity(recorded, compared_root):
                if str(recorded) != str(drive) or str(compared_root) != str(root):
                    return same_drive(recorded, compared_root)
                compared.append((recorded, compared_root))
                return None

            with monkeypatch.context() as gap:
                gap.setattr("ouroboros.terminal_time.same_drive", unreadable_identity)
                refused = stop(tid)
            assert refused.status_code == 503 and json.loads(refused.body)["reason_code"] == "cancel_intent_write_failed"
            assert len(compared) == 1
            assert not active()
            assert load_task_result(root, tid, strict=True) == before
            assert obligations.members(root, "pending_drives")[tid] == debt
        faults = []
        owner, name = (ci, "active_intent") if case == "first-projection" else (TaskOwnershipRead, "load")
        read, original = getattr(owner, name), ci.active_intent

        def busy(*args, **kwargs):
            accepted = original(root, tid, strict=True)
            if not accepted or faults:
                return read(*args, **kwargs)
            faults.append(accepted)
            raise store.StoreError("first read after accepting Stop")

        with monkeypatch.context() as gap:
            gap.setattr(owner, name, busy)
            response = stop(tid)
        assert response.status_code == 202
        pending = active()
        assert faults == [pending]
        assert pending["state"] == "requested" and pending["request_id"] == json.loads(response.body)["request_id"]
        assert pending[ci.SPLIT_EXIT_WAIT] == pending["generation"] == 1
        assert load_task_result(root, tid, strict=True) == before
        # The same read failure on a local task grants no providerless retry.
        write_task_result(root, "local", "scheduled", drive_root=str(root))
        with monkeypatch.context() as gap:
            gap.setattr(TaskOwnershipRead, "load", Mock(side_effect=store.StoreError("busy")))
            assert stop("local").status_code == 202
        ordinary = active("local")
        assert ci.SPLIT_EXIT_WAIT not in ordinary and ordinary["generation"] == 0
        ready()  # the callback actually registered by server.lifespan, with no supervisor tick
        assert active("local") == ordinary and load_task_result(root, "local", strict=True)["status"] == "scheduled"
        assert not active()
        assert load_task_result(root, tid, strict=True)["cancel_origin"]["request_id"] == pending["request_id"]

    _boot_to_store(root, monkeypatch, before_ready=before_ready)


def _overlap_stops(root, monkeypatch, tid, drive, stop, active, recover):
    """Both drivers enter custody before either claims. The slower one returns after the boot retry."""
    from ouroboros import cancel_intents as ci
    from tests._store_shared import unreadable_result

    # An earlier quiet pass left an ordinary, unmarked request. Neither press
    # may turn that earlier custody decision into a fresh generation-zero wait.
    intent = ci.request_cancel(root, tid, source="http_single")
    assert queue.drive_cancel_intent_scope(tid, deliver=False) == queue.CANCEL_FAILED
    ordinary = active()
    assert ordinary["generation"] == 1 and ci.SPLIT_EXIT_WAIT not in ordinary
    claim, seen, releases, replies = ci.claim_intent, [], [], []

    def delayed(*args, **kwargs):
        seen.append(active())
        if len(seen) == 1:
            replies.append(stop(tid, "overlap"))
            releases.append(active())
            unreadable_result(gap, tid, root=drive)
            recover(exited=True)
            releases.append(active())
        return claim(*args, **kwargs)

    with monkeypatch.context() as gap:
        gap.setattr(ci, "claim_intent", delayed)
        replies.append(stop(tid, "overlap"))
    assert [r.status_code for r in replies] == [202, 202]
    assert {json.loads(r.body)["request_id"] for r in replies} == {intent["request_id"]}
    first, second, boot = seen
    assert first == second and ci.SPLIT_EXIT_WAIT not in first
    marked, retried = releases
    assert boot == marked and marked[ci.SPLIT_EXIT_WAIT] == marked["generation"] == 2
    assert retried[ci.SPLIT_EXIT_WAIT] == retried["generation"] == 3 and retried["state"] == "requested"
    assert active() == retried  # the delayed ordinary claim could have erased the wait here
    _boot_to_store(root, monkeypatch)
    assert recover(exited=True)["prior_workers_ended"] and not active()
    assert load_task_result(root, tid, strict=True)["cancel_origin"]["request_id"] == intent["request_id"]


def _stop_across_exit(root, monkeypatch, tid, stop, active, events, case):
    """Order the first HTTP read against the one handoff from the real providerless boot."""
    from ouroboros import cancel_intents as ci, store
    from supervisor import cancel_publication, task_ownership

    resume, published, reads = cancel_publication.resume_split_stops, [], []
    owner, method = (ci, "active_intent") if case == "exit-projection" else (task_ownership.TaskOwnershipRead, "load")
    read, original, update = getattr(owner, method), ci.active_intent, ci.update_json_locked

    def handoff(q, prior_exit, holding):
        pool = q.prior_pool(root)
        assert prior_exit is pool.ended and prior_exit.is_set() and pool.providerless_hold is None

        def publish():
            published.append(prior_exit)
            resume(q, prior_exit, holding)

        def before_rename(path, mutate, **kwargs):
            def writing(current):
                written = mutate(current)
                if not published:
                    publish()  # boot still sees the previous projection
                return written

            return update(path, writing, **kwargs)

        def first_read(reader, key, **kwargs):
            if key == tid and not reads and (row := original(root, tid, strict=True)):
                reads.append(row)
                if case == "exit-claimed":
                    publish()  # the callback takes this very generation before the read fails
                if case != "exit-ready":
                    raise store.StoreError("first Stop read after exit")
            return read(reader, key, **kwargs)

        if case == "exit-ready":
            publish()
        with monkeypatch.context() as gap:
            if case in ("exit-rename", "exit-projection"):
                gap.setattr(ci, "update_json_locked", before_rename)
            gap.setattr(owner, method, first_read)
            response = stop(tid)
        first = reads[0]
        if case == "exit-ready":
            assert first["generation"] == 0 and ci.SPLIT_EXIT_WAIT not in first
        else:
            assert first[ci.SPLIT_EXIT_WAIT] == first["generation"] == 1
        if case == "exit-wait":
            assert response.status_code == 202 and active() == first and not events
            assert json.loads(response.body)["request_id"] == first["request_id"]
            publish()
        elif case == "exit-claimed":
            assert response.status_code == 404  # the concurrent handler settled it
        else:
            assert response.status_code == 200
        assert not active()
        assert load_task_result(root, tid, strict=True)["cancel_origin"]["request_id"] == first["request_id"]

    monkeypatch.setattr(cancel_publication, "resume_split_stops", handoff)
    _boot_to_store(root, monkeypatch, before_ready=lambda ready: ready())
    assert published == [queue.prior_worker_exit(root)]
    assert [event["task_id"] for event in events if event["type"] == "task_done"] == [tid]


@pytest.mark.parametrize("case", ["providerless", "in-flight", "providerless-answer", "settings", "widened",
                                  "first-read", "first-projection", "first-handoff", "first-handoff-busy", "overlap",
                                  "exit-wait", "exit-rename", "exit-projection", "exit-claimed", "exit-ready",
                                  "late-answer", "standalone", "reboot", "reboot-answer", "reclaimed", "pool",
                                  "replay", "repress-new-key", "repress-no-key",
                                  "ready-answer", "miss-answer", "readback-answer",
                                  "miss-readback-answer", "fast-answer",
                                  "read", "read-answer", "crash", "registration", "registration-answer",
                                  "registration-binding"])
def test_http_stop_before_queue_init_waits_for_prior_split_exit(root, monkeypatch, request, case):
    from functools import partial
    from unittest.mock import Mock
    from ouroboros import cancel_intents, queue_observation, server_maintenance
    from supervisor.cancel_publication import resume_split_stops
    from tests._post_task_synthesis import _move
    from tests._store_shared import unreadable_result

    q, pool, task, drive, _, env = _saved_split_retry(root, monkeypatch, ended=False)
    request.addfinalizer(lambda: q.inherit_worker_pool(restoring=False))
    tid = task["id"]
    if case.startswith("first-handoff"):
        write_task_result(root, tid, "interrupted", drive_root=None)
    else:
        assert agent.OuroborosAgent._persist_running_record(SimpleNamespace(env=env), task)
    before = load_task_result(root, tid, strict=True)
    if case.startswith("first-handoff"):
        assert not before.get("child_drive_root") and not before.get("drive_root")
    else:
        assert (before["status"], before["child_drive_root"]) == ("running", str(drive))
    debt = obligations.members(root, "pending_drives")[tid]
    pool.RUNNING.clear()
    events = _pool_events(pool, monkeypatch)
    monkeypatch.setattr("ouroboros.server_boot.resume_peer_replies", lambda _: None)
    monkeypatch.setattr("ouroboros.server_boot.start_held_boot_stops", lambda *_: None)
    monkeypatch.setattr("supervisor.worker_pool_lifecycle.kill_worker_tree", lambda *a, **kw: pytest.fail("worker kill"))
    monkeypatch.setattr("ouroboros.platform_layer.pid_is_alive", lambda pid: True)
    monkeypatch.setattr("ouroboros.delegate_custody_reconcile.reconcile_task_runs", lambda *a, **kw: [])
    monkeypatch.setattr("ouroboros.delegate_custody.reconcile_task_runs", lambda *a, **kw: [])
    monkeypatch.setattr("ouroboros.agent_task_pipeline.recover_pending_root_post_task_synthesis", lambda *a, **kw: 0)
    monkeypatch.setattr(q, "INITIALIZED", False)
    monkeypatch.setattr(q, "OWNER_PID", None)
    monkeypatch.setattr(q, "QUEUE_PUBLICATION", None)
    repeat_ids = {"replay": "click-1", "repress-new-key": "click-2", "repress-no-key": ""}

    stop = partial(_http_stop, root)

    def active(key=tid):
        return cancel_intents.active_intent(root, key, strict=True)

    def recover(*, exited, hold=lambda: True):
        # Exercise the real prior-worker decision with no OS lookup or signal.
        with monkeypatch.context() as probe:
            probe.setattr("ouroboros.process_custody.measured_identity_mismatch", lambda _: {})
            probe.setattr("ouroboros.owned_shutdown._exit_proven", lambda pid: exited)
            return server_maintenance._run_startup_task_recovery(
                root, root, skip_live_data=False, prior_worker_pids={777: {"pid": 777}}, providerless_hold=hold)

    snapshot = q.QUEUE_SNAPSHOT_PATH.read_bytes()
    def attached_bus(*, create=True):
        if create and case not in ("late-answer", "fast-answer", "standalone"):
            pytest.fail("a providerless Stop must not start an event bus")
        if case == "registration-binding":
            raise RuntimeError("event bus not attached")
        return SimpleNamespace(put=events.append)

    monkeypatch.setattr(pool, "get_event_q", attached_bus)
    if case.startswith(("first-", "exit-")):
        if case.startswith("exit-"):
            _stop_across_exit(root, monkeypatch, tid, stop, active, events, case)
        else:
            _first_stop_read_failure(root, monkeypatch, tid, drive, stop, active, case)
        assert not q.INITIALIZED and q.QUEUE_SNAPSHOT_PATH.read_bytes() == snapshot
        return
    _boot_to_store(root, monkeypatch)
    assert not q.INITIALIZED and not q.owns_live_queue(root)
    if case == "standalone":
        q.init(root)
        assert stop(tid).status_code == 200
        assert load_task_result(root, tid)["status"] == "cancelled"
        return
    if case == "overlap":
        _overlap_stops(root, monkeypatch, tid, drive, stop, active, recover)
        assert q.QUEUE_SNAPSHOT_PATH.read_bytes() == snapshot
        return
    if case == "in-flight":
        # Boot confirms exit after the first driver saw the gap but before it returned the claim.
        release, crossed = cancel_intents.release_claim, []

        def confirm_then_release(*args, **kwargs):
            claim = active()
            assert claim["state"] == "claimed" and not crossed
            assert recover(exited=True)["prior_workers_ended"]
            assert active() == claim
            assert load_task_result(root, tid, strict=True) == before
            crossed.append(claim["request_id"])
            return release(*args, **kwargs)

        monkeypatch.setattr(cancel_intents, "release_claim", confirm_then_release)
        assert stop(tid).status_code == 200  # this time the same call can report the settlement
        assert crossed == [load_task_result(root, tid, strict=True)["cancel_origin"]["request_id"]]
        assert not active()
        assert q.QUEUE_SNAPSHOT_PATH.read_bytes() == snapshot
        return

    response = stop(tid, "click-1" if case in repeat_ids else "")
    reply = json.loads(response.body)
    assert response.status_code == 202 and reply["cancel_state"] == "pending", reply
    request_id = reply["request_id"]
    pending = active()
    assert pending["request_id"] == request_id and pending["state"] == "requested"
    assert pending[cancel_intents.SPLIT_EXIT_WAIT] == pending["generation"]
    stale = {"generation": "old", "_queue_alive": {"generation": "old", "prior_workers_ended": True}}
    assert queue_observation.prior_workers_ended(root, stale) is False
    assert load_task_result(root, tid, strict=True) == before and obligations.members(root, "pending_drives")[tid] == debt
    assert not any(e["type"] == "task_done" for e in events)
    if case in ("settings", "widened", "reclaimed", "pool"):
        claim, changed = cancel_intents.claim_intent, []

        def before_claim(*args, **kwargs):
            # Change the boot, scope or claimant just before the claim write.
            changed.append(case)
            if case == "pool":
                queue_observation.bind_prior_pool(root)
            if case == "widened":
                cancel_intents.request_cancel(root, tid, source="http_cascade", scope=cancel_intents.SCOPE_CASCADE)
            if case == "reclaimed":
                # Even another handoff for the same request belongs to a new generation.
                other = claim(root, tid, owner="cancel_task_custody", only_if=lambda row: row == pending)
                assert cancel_intents.SPLIT_EXIT_WAIT not in other
                assert cancel_intents.release_claim(
                    root, tid, request_id=request_id, expected_generation=other["generation"],
                    waiting_for=cancel_intents.SPLIT_EXIT_WAIT, error=pending["last_error"])
            return claim(*args, **kwargs)

        monkeypatch.setattr(cancel_intents, "claim_intent", before_claim)
        recover(exited=True, hold=lambda: "settings" not in changed)
        current = active()
        assert changed == [case] and current["request_id"] == request_id
        assert current["scope"] == ("cascade" if case == "widened" else "single")
        assert current["generation"] == pending["generation"] + int(case == "reclaimed")
        assert current["state"] == "requested"
        assert load_task_result(root, tid, strict=True) == before and not events
        return
    fault = case.removesuffix("-answer")
    answer = fault != case
    if case == "registration-binding":
        fault = "registration"
    if fault in ("ready", "miss", "readback", "miss-readback", "fast"):
        from ouroboros import delegate_terminal, store, task_results

        miss = fault in ("miss", "miss-readback")
        fail_read = fault in ("readback", "miss-readback", "fast")
        text, _, _ = _emit(env, task)
        _move(root, tid)
        assert delegate_terminal.record_terminal_reconciliation(root, tid, {
            "task_id": tid, "audit_status": "ok", "open_run_ids": ["old-run"], "unreconciled": ["old-run"]})
        if fault == "fast":  # the initialized queue's ordinary Stop sees the adopted answer too
            q.init(root, restore_owed=True)
            assert q.restore_pending_from_snapshot() == 0
            assert recover(exited=True, hold=None)["recovered"] == [tid]
        refresh, read = delegate_terminal.refresh_terminal_reconciliation, task_results.read_document
        observed, failed = [], []

        def reconcile(path, key, **kw):
            if key != tid or kw.get("trigger") != "kill_path_clear":
                return refresh(path, key, **kw)
            row = load_task_result(root, tid, strict=True)
            observed.append((active()["state"], row["result"], row["delegate_terminal_reconciliation"]["open_run_ids"]))
            changed = refresh(path, key, **kw)
            if fail_read:
                gap.setattr(task_results, "read_document", fail_once)
            return changed

        def fail_once(path, key, **kw):
            if path == root and key == tid and not failed:
                failed.append(key)
                raise store.StoreError("canonical result busy after reconciliation")
            return read(path, key, **kw)

        with monkeypatch.context() as gap:
            gap.setattr(delegate_terminal, "refresh_terminal_reconciliation", reconcile)
            if miss:  # leave copy-back to Stop itself
                gap.setattr(headless, "prepare_terminal_task_files", Mock(side_effect=OSError("startup busy")))
            if fault == "fast":
                assert q.drive_cancel_intent_scope(tid) == q.CANCEL_FAILED
            else:
                report = recover(exited=True)
                assert report["recovered"] == ([] if miss else [tid])
        assert observed == [("claimed", text, ["old-run"])]
        assert load_task_result(root, tid, strict=True)["delegate_terminal_reconciliation"]["open_run_ids"] == []
        if fail_read:
            assert failed == [tid] and not terminal_delivery.pending_deliveries(root, strict=True)
            assert not any(e["type"] == "send_message" for e in events)
            released = active()
            assert released["state"] == "requested" and released["request_id"] == request_id
            if fault == "fast":
                assert q.drive_cancel_intent_scope(tid) == q.CANCEL_ALREADY_SETTLED
            else:
                assert released[cancel_intents.SPLIT_EXIT_WAIT] == released["generation"]
                _boot_to_store(root, monkeypatch)
                assert recover(exited=True)["prior_workers_ended"]
        owed, = terminal_delivery.pending_deliveries(root, strict=True)
        sent, = [e for e in events if e["type"] == "send_message"]
        for event in (owed, sent):
            assert event["delivery_id"] == terminal_delivery.delivery_id_for(tid, text)
            assert event["text"] == text and not event.get("terminal_custody_notice")
    elif fault != "late":
        interrupted = fault in ("read", "crash", "registration") or case in repeat_ids
        if fault == "reboot":
            # A quiet claimant takes a marked wait but cannot pass it on to boot.
            other_drive = headless.prepare_task_drive(root, "quiet", "empty")
            write_task_result(root, "quiet", "running", child_drive_root=str(other_drive))
            assert stop("quiet").status_code == 202 and cancel_intents.SPLIT_EXIT_WAIT in active("quiet")
            assert q.drive_cancel_intent_scope("quiet", deliver=False) == q.CANCEL_FAILED
            quiet = active("quiet")
            assert quiet["state"] == "requested" and quiet["last_error"] == pending["last_error"]
            assert cancel_intents.SPLIT_EXIT_WAIT not in quiet
        if answer:
            text, _, _ = _emit(env, task)
            before = load_task_result(root, tid, strict=True)
        with monkeypatch.context() as gap:
            if case == "crash":
                # The claim has just reached disk. Its caller never receives it.
                gap.setattr(cancel_intents, "_record_press", Mock(side_effect=OSError("lost the claim receipt")))
            elif fault == "registration":
                _move(root, tid)  # this hidden task now owes a real Project notice
                gap.setattr(terminal_delivery, "register_pending_delivery", lambda *a, **kw: False)
            elif fault == "read" or case in repeat_ids:
                unreadable_result(gap, tid, root=drive)  # both boot copy-back and Stop's own strict read
            elif fault == "reboot":
                gap.setattr(queue_observation, "read_saved_queue",
                            lambda *a, **kw: queue_observation.SavedQueue("unreadable", {}))
            else:
                gap.setattr("supervisor.queue_snapshot._RESTORE_FAILED", {str(q.QUEUE_SNAPSHOT_PATH.absolute()): "apply"})
            report = recover(exited=True)
            if case in repeat_ids:
                first = active()
                assert first["state"] == "requested" and first["request_id"] == request_id
                assert first["generation"] == pending["generation"] + 1
                assert first[cancel_intents.SPLIT_EXIT_WAIT] == first["generation"]
                replay = stop(tid, repeat_ids[case])
                assert replay.status_code == 202 and json.loads(replay.body)["request_id"] == request_id
        assert queue_observation.prior_workers_ended(root) is interrupted
        observed = active()
        if case in repeat_ids:
            # A new press replaces the follow-up control, but keeps the same single Stop.
            assert observed["scope"] == "single" and observed[cancel_intents.SPLIT_EXIT_WAIT] == observed["generation"]
            control = observed["followup_stop"]
            if case == "replay":
                assert control == pending["followup_stop"]
            else:
                assert control["control_id"] != pending["followup_stop"]["control_id"]
                assert len(control["action_receipts"]) == (2 if case == "repress-new-key" else 1)
        if interrupted:
            assert observed["request_id"] == request_id
            assert observed["generation"] == pending["generation"] + (2 if case in repeat_ids else 1)
            assert observed["state"] == ("claimed" if case == "crash" else "requested")
            if case == "crash":
                resume_split_stops(q, q.prior_worker_exit(root), lambda: True)
                assert active() == observed  # the same live server still owns this claim
                monkeypatch.setattr("ouroboros.process_custody._SESSION_ID", "replacement-server")
        else:
            assert "startup_ownership_unconfirmed: RuntimeError" in report["errors"] and observed == pending
        if fault == "registration":
            assert load_task_result(root, tid)["status"] == ("completed" if answer else "cancelled")
            assert not terminal_delivery.pending_deliveries(root, strict=True)
        else:
            assert load_task_result(root, tid, strict=True) == before and not events
        if fault == "reboot" or interrupted:
            first = q.prior_pool(root)
            _boot_to_store(root, monkeypatch)
            assert q.prior_pool(root) is not first and queue_observation.prior_workers_ended(root) is False
            assert active() == observed
        if case == "registration-binding":
            # First boot lost registration; second boot cannot prove where the receipt belongs.
            from ouroboros.projects_registry import project_chat_for_task
            from tests._bindings import break_bindings, heal_bindings

            room = project_chat_for_task(root, tid, strict=True)
            assert room and not load_task_result(root, tid, strict=True).get("chat_id")
            break_bindings(root)
            assert recover(exited=True)["prior_workers_ended"]
            retry = active()
            assert retry and retry["request_id"] == request_id and retry["state"] == "requested"
            assert retry[cancel_intents.SPLIT_EXIT_WAIT] == retry["generation"] == observed["generation"] + 1
            assert not events and not terminal_delivery.pending_deliveries(root, strict=True)
            heal_bindings(root)
            _boot_to_store(root, monkeypatch)
        assert recover(exited=True)["prior_workers_ended"]
        assert queue_observation.prior_workers_ended(root) is True
        if case in repeat_ids:
            assert load_task_result(root, tid, strict=True)["followup_stop"] == observed["followup_stop"]
        if fault == "reboot":
            assert active("quiet") == quiet
            assert load_task_result(root, "quiet", strict=True)["status"] == "running"
        if fault == "registration":
            owed, = terminal_delivery.pending_deliveries(root, strict=True)
            expected = terminal_delivery.delivery_id_for(tid, text) if answer else f"cancel:{tid}:{request_id}"
            assert owed["delivery_id"] == expected
            if case == "registration-binding":
                assert owed["chat_id"] == room and not events
        cancelled = [e["task_id"] for e in events if e["type"] == "task_done" and e["status"] == "cancelled"]
        assert cancelled == ([] if answer or case == "registration-binding" else [tid])
        assert not pool.PENDING and not pool.RUNNING and not active()
        assert observed[cancel_intents.SPLIT_EXIT_WAIT] == observed["generation"]
        assert not q.INITIALIZED and q.QUEUE_SNAPSHOT_PATH.read_bytes() == snapshot
        _boot_to_store(root, monkeypatch)
        assert queue_observation.prior_workers_ended(root) is False
    else:
        write_task_result(root, "local", "scheduled")
        assert stop("local").status_code == 200  # no separate producer
        assert "prior_worker_ownership_unconfirmed" in recover(exited=False)["errors"]
        assert q.drive_cancel_intent_scope(tid) == q.CANCEL_FAILED
        text, _, _ = _emit(env, task)
        q.init(root, restore_owed=True)
        assert q.restore_pending_from_snapshot() == 0
        recover(exited=True, hold=lambda: False)  # a late providerless callback cannot certify its successor
        assert q.drive_cancel_intent_scope(tid) == q.CANCEL_FAILED
        assert active()["request_id"] == request_id
        assert recover(exited=True, hold=None)["recovered"] == [tid]
        assert q.drive_cancel_intent_scope(tid) == q.CANCEL_ALREADY_SETTLED
    saved = load_task_result(root, tid, strict=True)
    if answer:
        assert (saved["status"], saved["result"]) == ("completed", text)
        assert "cancel_origin" not in saved
    else:
        assert (saved["status"], saved["cancel_origin"]["request_id"]) == ("cancelled", request_id)
        assert saved["cancel_origin"]["requested_at"] == pending["requested_at"]
    assert not active()


def test_watchdog_stop_after_running_snapshot_with_current_child_drive(root, monkeypatch):
    """The retry published its start. Its worker may still save an answer after restore."""
    from ouroboros import cancel_intents, server_maintenance
    from supervisor import task_lifecycle

    q, pool, task, drive, _, env = _saved_split_retry(root, monkeypatch, ended=False)
    tid = task["id"]
    events = _pool_events(pool, monkeypatch)
    monkeypatch.setattr("ouroboros.agent_task_pipeline.recover_pending_root_post_task_synthesis", lambda *a, **kw: 0)
    assert agent.OuroborosAgent._persist_running_record(SimpleNamespace(env=env), task)
    before = load_task_result(root, tid, strict=True)
    assert (before["status"], before["task_attempt"], before["child_drive_root"]) == ("running", 2, str(drive))
    debt = obligations.members(root, "pending_drives")[tid]
    request = cancel_intents.request_cancel(root, tid, source="http_single", requested_by="owner", reason="Stop")
    pool.RUNNING.clear()
    assert q.restore_pending_from_snapshot() == 0 and not pool.PENDING
    assert q.persist_queue_snapshot(reason="startup")
    report = server_maintenance._run_startup_task_recovery(root, root, skip_live_data=False, prior_worker_pids=None)
    assert "prior_worker_ownership_unconfirmed" in report["errors"]
    assert load_task_result(drive, tid, strict=True)["status"] == "running"
    with monkeypatch.context() as alias:
        # Stop reaches the same installation under another spelling than the saved queue.
        alias.setattr(q, "DRIVE_ROOT", root / "state" / "..")
        alias.setattr(headless, "adopt_child_drive", lambda *a, **kw: pytest.fail("old worker still owns the drive"))
        assert task_lifecycle.sweep_cancel_intents(now=time.time() + 60) == {tid: q.CANCEL_FAILED}
    assert cancel_intents.active_intent(root, tid, strict=True)["request_id"] == request["request_id"]
    assert load_task_result(root, tid, strict=True) == before
    assert obligations.members(root, "pending_drives")[tid] == debt
    assert not any(event["type"] == "task_done" for event in events)

    text, _, _ = _emit(env, task)  # the old worker finishes before its exit is confirmed
    assert load_task_result(drive, tid, strict=True)["execution_handoff"] == debt["handoff"]
    q.init(root, restore_owed=True)
    assert q.restore_pending_from_snapshot() == 0
    report = server_maintenance._run_startup_task_recovery(root, root, skip_live_data=False, prior_worker_pids={})
    assert report["prior_workers_ended"] and report["recovered"] == [tid]
    assert task_lifecycle.sweep_cancel_intents(now=time.time() + 60) == {tid: q.CANCEL_ALREADY_SETTLED}
    row = load_task_result(root, tid, strict=True)
    assert (row["status"], row["task_attempt"], row["result"]) == ("completed", 2, text)
    assert "cancel_origin" not in row and tid not in obligations.members(root, "pending_drives")
    assert not cancel_intents.active_intent(root, tid, strict=True)


@pytest.mark.parametrize("case", ["single", "cascade", "empty", "adopted"])
def test_stop_in_restore_window_keeps_prior_split_ending(tmp_path, monkeypatch, case):
    """An already visible return must survive Stop even before startup:task_recovery begins."""
    from ouroboros import cancel_intents, server_maintenance
    from supervisor.ended_work_helpers import recover_split_ending
    from tests._store_shared import delete_result, remove_store_tree

    queue, workers, task, drive, text, _ = _saved_split_retry(tmp_path, monkeypatch, ended=case != "empty")
    tid = task["id"]
    events = _pool_events(workers, monkeypatch)
    workers.RUNNING.clear()
    queue.restore_pending_from_snapshot()
    if case == "cascade":  # A second restart begins with PENDING, not RUNNING.
        queue.persist_queue_snapshot(reason="startup")
        workers.PENDING.clear()
        queue.restore_pending_from_snapshot()
    [pending] = workers.PENDING
    assert pending["_prior_terminal_unchecked"] == "ownership_unconfirmed"
    assert not queue.resume_budget_paused_task(tid)["ok"]
    scope = cancel_intents.SCOPE_CASCADE if case == "cascade" else cancel_intents.SCOPE_SINGLE
    request = cancel_intents.request_cancel(tmp_path, tid, scope=scope, source="http_" + scope, reason="Stop")
    before = load_task_result(tmp_path, tid, strict=True)
    with monkeypatch.context() as gap:
        gap.setattr(headless, "prepare_terminal_task_files", lambda *a, **kw: pytest.fail("premature adoption"))
        assert queue.drive_cancel_intent_scope(tid) == queue.CANCEL_FAILED
    assert workers.PENDING == [pending] and load_task_result(tmp_path, tid, strict=True) == before
    assert not any(event["type"] == "task_done" for event in events)
    assert cancel_intents.active_intent(tmp_path, tid, strict=True)["request_id"] == request["request_id"]
    if case == "empty":
        assert delete_result(drive, tid)
    if case == "adopted":
        assert not headless.prepare_terminal_task_files(tmp_path, task)["error"]
        remove_store_tree(drive)
    report = server_maintenance._run_startup_task_recovery(
        tmp_path, tmp_path, skip_live_data=False, prior_worker_pids={})
    if case == "adopted":
        assert recover_split_ending(tmp_path, pending)["result"] == text
    assert report["recovered"] == ([] if case == "empty" else [tid])
    outcome = queue.drive_cancel_intent_scope(tid, deliver=False)
    assert outcome == (queue.CANCEL_CANCELLED if case in {"empty", "cascade"} else queue.CANCEL_ALREADY_SETTLED)
    assert not workers.PENDING and not cancel_intents.active_intent(tmp_path, tid, strict=True)
    row = load_task_result(tmp_path, tid, strict=True)
    if case == "empty":
        assert row["status"] == "cancelled" and row["cancel_origin"]["request_id"] == request["request_id"]
    else:
        assert (row["status"], row["task_attempt"], row["result"]) == ("failed", 2, text)


def test_foreign_split_return_reports_the_hold_once_before_assignment(tmp_path, monkeypatch):
    from ouroboros import install_identity, server_maintenance
    from supervisor import workspace_preparation
    from tests.worker_pool_support import worker

    foreign = tmp_path / "other-install"
    with install_identity.acting_as(foreign):
        install_identity.initialize_install()
    queue, workers, task, _, _, _ = _saved_split_retry(tmp_path, monkeypatch, ended=False)
    workers.RUNNING.clear()
    queue.restore_pending_from_snapshot()
    [pending] = workers.PENDING
    pending["drive_root"] = str(foreign)
    sent = worker(None, monkeypatch)
    submitted = []
    generation = SimpleNamespace(closed=lambda: False, launches_closed=lambda **kw: False,
                                 submit=lambda job, lane: submitted.append((job, lane)) or True)
    monkeypatch.setattr(workspace_preparation, "current_generation", lambda: generation)
    report = server_maintenance._run_startup_task_recovery(
        tmp_path, tmp_path, skip_live_data=False, prior_worker_pids={})
    tid = task["id"]
    assert tid in report["unresolved"] and pending["_prior_terminal_unchecked"]
    [(disclose, lane)] = submitted
    assert lane == workspace_preparation.ADMISSION_LANE
    disclose()
    assert load_task_result(tmp_path, tid, strict=True)["reason_code"] == "foreign_install_root"
    workers.assign_tasks()
    assert not sent and len(submitted) == 1 and workers.PENDING == [pending]


@pytest.mark.parametrize("case", ["ended", "read-retry", "live", "unknown", "unknown-absent",
                                  "busy-slot", "missing-echo", "running", "absent"])
def test_stop_before_restart_checks_the_split_attempt_that_ran(tmp_path, monkeypatch, case):
    """Stop a held successor before another Restart can finish the interrupted file check."""
    from ouroboros import cancel_intents, server_maintenance
    from supervisor import task_lifecycle, worker_pool_lifecycle
    from tests._store_shared import delete_result, unreadable_result
    from tests.worker_pool_support import worker

    unknown = case in {"unknown", "unknown-absent"}
    absent = case in {"absent", "unknown-absent"}
    queue, workers, task, drive, text, _ = _saved_split_retry(tmp_path, monkeypatch, ended=not absent and case != "running")
    tid = task["id"]
    workers.RUNNING.clear()
    queue.restore_pending_from_snapshot()
    [successor] = workers.PENDING
    assert successor["_attempt"] == 3 and successor["_working_recovery"]["from_attempt"] == 2
    sent = worker(None, monkeypatch)
    events = _pool_events(workers, monkeypatch)
    for module in (workers, worker_pool_lifecycle):
        monkeypatch.setattr(module, "kill_worker_tree", lambda *a, **kw: pytest.fail("unexpected signal"))
    pids = None if unknown else {}
    if case == "live":
        pids = {777: {"pid": 777, "purpose": "worker:0"}}
        monkeypatch.setattr(server_maintenance, "_prior_worker_ended", lambda row: False)
    if absent:
        assert delete_result(drive, tid)
    child = load_task_result(drive, tid, strict=True)
    gap = unreadable_result(monkeypatch, tid, root=drive)
    report = server_maintenance._run_startup_task_recovery(
        tmp_path, tmp_path, skip_live_data=False, prior_worker_pids=pids)
    assert report["errors"] and successor["_prior_terminal_unchecked"]
    gap["on"] = case == "read-retry"
    if case == "busy-slot":
        workers.WORKERS[0].busy_task_id = tid
    if case == "missing-echo":
        write_task_result(drive, tid, "failed", execution_handoff=None)
    request = cancel_intents.request_cancel(tmp_path, tid, source="http_single", requested_by="owner", reason="Stop")
    before = load_task_result(tmp_path, tid, strict=True)
    assert before["task_attempt"] == 1 and before["admitted_dispatch_attempt"] == 2
    with monkeypatch.context() as probe:
        if unknown or case in {"live", "busy-slot"}:
            probe.setattr(headless, "prepare_terminal_task_files", lambda *a, **kw: pytest.fail("unconfirmed exit"))
        outcome = queue.drive_cancel_intent_scope(tid)
    if unknown or case in {"live", "busy-slot", "missing-echo", "read-retry"}:
        assert outcome == queue.CANCEL_FAILED and workers.PENDING == [successor]
        intent = cancel_intents.active_intent(tmp_path, tid, strict=True)
        assert intent["state"] == "requested" and intent["request_id"] == request["request_id"]
        assert load_task_result(tmp_path, tid, strict=True) == before
        assert tid in obligations.members(tmp_path, "pending_drives")
        assert not sent and not any(event["type"] == "task_done" for event in events)
        if unknown:
            def restart():
                queue.persist_queue_snapshot(reason="main_loop")
                workers.PENDING.clear()
                queue.restore_pending_from_snapshot()
                queue.persist_queue_snapshot(reason="startup")

            monkeypatch.setattr("ouroboros.agent_task_pipeline._run_post_task_processing_async",
                                lambda *a, **k: pytest.fail("started synthesis while Stop owns the queued task"))
            debt = obligations.members(tmp_path, "pending_drives")[tid]
            assert not before.get("child_drive_root") and debt["handoff"] == "next"
            restart()  # The Stop survived, but this boot still cannot prove the old worker exited.
            report = server_maintenance._run_startup_task_recovery(
                tmp_path, tmp_path, skip_live_data=False, prior_worker_pids=None)
            outcome = queue.drive_cancel_intent_scope(tid, deliver=False)
            assert outcome == queue.CANCEL_FAILED
            assert tid in report["unresolved"] and not report["recovered"]
            assert cancel_intents.active_intent(tmp_path, tid, strict=True)["request_id"] == request["request_id"]
            assert obligations.members(tmp_path, "pending_drives")[tid] == debt
            assert load_task_result(tmp_path, tid, strict=True)["status"] == before["status"]
            assert load_task_result(drive, tid, strict=True) == child
            workers.assign_tasks()
            [held] = workers.PENDING
            assert held["_prior_terminal_unchecked"] == "ownership_unconfirmed"
            assert not sent and not any(event["type"] == "task_done" for event in events)

            restart()  # Only this boot can check for a natural ending before Stop settles.
            report = server_maintenance._run_startup_task_recovery(
                tmp_path, tmp_path, skip_live_data=False, prior_worker_pids={})
            assert tid in report["protected"] and report["recovered"] == ([] if absent else [tid])
            if not absent:
                assert load_task_result(tmp_path, tid, strict=True)["result"] == text
            assert cancel_intents.active_intent(tmp_path, tid, strict=True)["request_id"] == request["request_id"]
            workers.assign_tasks()  # The Stop still owns the row even if the file check found no ending.
            assert not sent and not workers.RUNNING
            outcome = queue.drive_cancel_intent_scope(tid, deliver=False)
        elif case in {"read-retry", "busy-slot"}:
            gap["on"] = False
            workers.WORKERS[0].busy_task_id = None
            outcome = task_lifecycle.sweep_cancel_intents(now=time.time() + 60)[tid]
        else:
            return
    row = load_task_result(tmp_path, tid, strict=True)
    if case == "running" or absent:
        assert outcome == queue.CANCEL_CANCELLED and row["status"] == "cancelled"
        assert row["cancel_origin"]["request_id"] == request["request_id"]
    else:
        assert outcome == queue.CANCEL_ALREADY_SETTLED
        assert (row["status"], row["reason_code"], row["result"]) == ("failed", "task_exception", text)
        assert row["task_attempt"] == 2 and row["execution_handoff"] == "next"
        assert row["execution_owner"] == child["execution_owner"]
        # The issuing drive missed the retry's start, so it cannot date the ending on that attempt.
        assert row["terminal_time"]["source"] == "unknown" and tid not in obligations.members(tmp_path, "pending_drives")
    # A Stop that finds an already recovered result has no new ending to announce.
    endings = [] if case == "unknown" else [row["status"]]
    assert [e["status"] for e in events if e["type"] == "task_done"] == endings
    assert not cancel_intents.active_intent(tmp_path, tid, strict=True)
    if unknown or case == "running" or absent:
        from ouroboros.startup_task_files import recover_terminal_task_files

        for _ in range(2):
            assert not recover_terminal_task_files(tmp_path, set())["errors"]
            assert tid not in task_lifecycle.sweep_cancel_intents(now=time.time() + 60)
            settled = load_task_result(tmp_path, tid, strict=True)
            for key in ("task_attempt", "execution_owner", "status", "result", "reason_code", "cancel_origin", "terminal_time"):
                assert settled.get(key) == row.get(key)
            assert [e["status"] for e in events if e["type"] == "task_done"] == endings
    workers.assign_tasks()
    assert not sent and not workers.PENDING and not workers.RUNNING


@pytest.mark.parametrize("case", ["providerless", "snapshot-missed", "copied", "prepared", "revoked", "displaced", "private"])
def test_split_resume_notice_survives_loss_of_worker_events(root, delivery_host, monkeypatch, case):
    """Lose the buffer before the bus sees anything, on either side of the issuing drive's acceptance."""
    from ouroboros import deployment_extensions, projects_registry as projects, server_maintenance
    from ouroboros.context_fit import MinimumViewUnfit
    from supervisor import events_chat_delivery, worker_process

    env, task = _granted_start(root, monkeypatch, split=True)
    monkeypatch.setattr(server_maintenance, "DATA_DIR", root)
    monkeypatch.setattr(terminal_delivery, "_REPLAY_MIN_AGE_SEC", 0)
    task.update(chat_id=1, _skip_post_task_synthesis=True)
    write_task_result(root, TID, "running", chat_id=1)
    if case == "private":
        task["metadata"] = {"presence": {}}  # the host refusal produces only a silent Presence result
    if case != "snapshot-missed":
        workers.RUNNING[TID] = {"task": task, "attempt": task["_attempt"], "worker_id": 0}
    assert queue.publish_queue_snapshot(reason="main_loop")

    # The wire phrase is shorter than the record. Rebuilding a notice from result would expose its details.
    answer = agent._start_refusal_terminal(MinimumViewUnfit(
        "Cannot fit", fixed_tokens=100, memory_tokens=10, reserve_tokens=20, window_tokens=120, ratio=1.0))
    agent.mark_start_refusal(answer[1])
    text, events, sent = answer[0], [], []

    def refuse(current):
        _, live, buffered = _emit(env, current, answer)
        assert not live and not terminal_delivery.pending_deliveries(root, strict=True)
        events.extend(buffered)
        return buffered

    class Interrupted(BaseException):
        pass

    seam = "copy_child_task_result" if case == "copied" else "prepare_terminal_task_files"
    original = getattr(headless, seam)

    def interrupt(*args, **kwargs):
        if case in ("copied", "prepared"):
            original(*args, **kwargs)
        raise Interrupted

    runner = SimpleNamespace(env=env, owner_wait_callback=None, handle_task=refuse)
    with monkeypatch.context() as fault, pytest.raises(Interrupted):
        fault.setattr(agent, "make_agent", lambda **_: runner)
        fault.setattr(deployment_extensions, "hold_reason", lambda: "")
        fault.setattr(headless, seam, interrupt)
        worker_process.run_worker_task(runner, task, wid=0, out_q=SimpleNamespace(put=sent.append, put_nowait=sent.append),
                                       repo_dir=str(root), drive_root=str(root))
    assert not any(e["type"] in ("send_message", "task_done") for e in sent)
    messages = [e for e in events if e["type"] == "send_message"]
    if case == "private":
        assert not messages and any(e.get("outcome") == "silent" for e in events)
    else:
        notice, = messages
        done, = [e for e in events if e["type"] == "task_done"]
        assert notice["terminal_record"] == text != notice["text"]
        assert notice["delivery_id"] == done["_child_answer_id"] == terminal_delivery.delivery_id_for(TID, text)

    if case in ("copied", "prepared"):
        assert load_task_result(root, TID, strict=True)["result"] == text
        assert (TID in obligations.members(root, "pending_drives")) == (case == "copied")
    elif case == "displaced":
        obligations.drive_started(root, {**task, "_phase_generation": "next"})

    workers.RUNNING.clear()
    providerless = case in ("providerless", "displaced", "private")
    if providerless:
        monkeypatch.setattr(queue, "INITIALIZED", False)
    else:
        queue.restore_pending_from_snapshot()
        queue.persist_queue_snapshot(reason="startup")
    def restart():
        return server_maintenance._run_startup_task_recovery(
            root, root, skip_live_data=False, prior_worker_pids={}, providerless_hold=(lambda: True) if providerless else None)

    report = restart()
    row = load_task_result(root, TID, strict=True)
    if case == "revoked":
        assert TID in report["protected"] and row["budget_pause"]["grant"]["revoked_at"]
    elif case == "displaced":
        assert TID in report["unresolved"] and row["budget_pause"]["state"] == "resume_granted"
    else:
        assert (row["status"], row["result"], row["budget_pause"]["state"]) == ("failed", text, "abandoned"), report
        assert row["resource_limit"]["grant_id"] == task["_budget_pause_resume"]["grant_id"]
        assert TID not in obligations.members(root, "pending_drives")

    assert not restart()["errors"]
    # The next serving generation can only replay durable debt. A move after acceptance changes the destination.
    monkeypatch.setattr(queue, "INITIALIZED", True)
    room = projects.create_project(root, "garden")
    projects.bind_task_to_project(root, "parent", "garden", origin={"absent": "system"})
    replay = terminal_delivery.replay_pending_deliveries
    replayed = replay(root, event_queue=delivery_host.wire)
    if case in ("revoked", "displaced", "private"):
        assert not replayed and not terminal_delivery.pending_deliveries(root, strict=True)
        return
    assert replayed == [notice["delivery_id"]], report
    event = delivery_host.wire.get_nowait()
    assert event["text"] == notice["text"] and event["progress_meta"]["notice"] == notice["progress_meta"]["notice"]
    events_chat_delivery._handle_send_message(event, delivery_host.ctx)
    delivery_host.wire.release_delivery(event["delivery_id"])
    assert terminal_delivery.already_delivered(root, notice["delivery_id"])
    monkeypatch.setattr(queue, "INITIALIZED", not providerless)
    assert not restart()["errors"]
    monkeypatch.setattr(queue, "INITIALIZED", True)
    assert not replay(root, event_queue=delivery_host.wire)
    assert [(f["chat_id"], f["content"]) for f in delivery_host.frames if f.get("delivery_id") == notice["delivery_id"]] == [
        (room["chat_id"], notice["text"])]


@pytest.mark.parametrize("ended,stop_first", [
    pytest.param(True, False, id="split-exception"),
    pytest.param(False, False, id="no-ending"),
    pytest.param(True, True, id="split-exception-stop-first"),
    pytest.param(False, True, id="no-ending-stop-first"),
])
def test_parent_stop_checks_the_split_drive_before_cancelling_a_restored_helper(root, monkeypatch, ended, stop_first):
    from ouroboros import cancel_intents, server_maintenance
    from supervisor import worker_pool_lifecycle
    from tests._store_shared import unreadable_result
    from tests.test_retry_ending import _lose_running
    from tests.worker_pool_support import worker

    _install_queue(root, monkeypatch)
    monkeypatch.setattr(server_maintenance, "DATA_DIR", root)
    monkeypatch.setattr("ouroboros.server_boot.resume_peer_replies", lambda _: None)
    monkeypatch.setattr("ouroboros.delegate_custody_reconcile.stop_tree_runs", lambda *a, **kw: [])
    monkeypatch.setattr("ouroboros.delegate_custody.reconcile_task_runs", lambda *a, **kw: [])
    for module in (workers, worker_pool_lifecycle):
        monkeypatch.setattr(module, "kill_worker_tree", lambda *a, **kw: pytest.fail("unexpected signal"))
    monkeypatch.setattr(workers, "_audit_delegate_terminal_custody", lambda *a, **kw: None)
    monkeypatch.setattr(workers, "_LAST_WORKER_EXIT_CENSUS", None)
    monkeypatch.setattr(workers, "remember_launch_groups", lambda *a, **kw: None)
    monkeypatch.setattr(workers, "_tear_down_slots", lambda slots: pytest.fail("unexpected worker") if slots else None)
    monkeypatch.setattr("ouroboros.agent_task_pipeline.recover_pending_root_post_task_synthesis", lambda *a, **kw: 0)
    env, child, _, prior = _retry(root, split=True, helper=True)
    _lose_running(env, child, monkeypatch)  # only the separate drive saw attempt 2 start
    parent_id = child["parent_task_id"]
    parent = _queued(parent_id, root_task_id=parent_id, delegation_role="root", admitted_dispatch="possible")
    write_task_result(root, parent_id, "running", root_task_id=parent_id, task_attempt=1)
    for wid, task in enumerate((parent, child)):
        tid, attempt = task["id"], task["_attempt"]
        ctx, limit = _loop_ctx(root, tid, attempt=attempt)
        ctx.root_task_id = parent_id
        if task is child:
            ctx.drive_root = env.drive_root
        assert wc.save_round(limit, "pre_effect")
        workers.RUNNING[tid] = {"task": task, "attempt": attempt, "worker_id": wid}
    assert queue.persist_queue_snapshot(reason="main_loop")
    if ended:
        text, _, _ = agent._task_exception_terminal(env, child, RuntimeError("loop failed"), env.drive_root / "logs")
    workers.RUNNING.clear()
    assert queue.restore_pending_from_snapshot() == 2
    assert queue.persist_queue_snapshot(reason="startup")
    stop = cancel_intents.request_cancel(root, parent_id, scope=cancel_intents.SCOPE_CASCADE,
                                         source="http_cascade", requested_by="owner", reason="Stop")

    events = _pool_events(workers, monkeypatch)
    for restored in (0, 1):  # first create the cancellation marker, then restore the marker itself
        workers.PENDING.clear()
        assert queue.restore_pending_from_snapshot() == restored
        [held] = workers.PENDING
        assert held["id"] == TID and held["_working_recovery"]["from_attempt"] == 2
        assert held["_terminalization_retry"]["trigger"] == "pending_parent_interrupted"
        assert held["_prior_terminal_unchecked"] == "ownership_unconfirmed"
        assert cancel_intents.active_intent(root, TID, strict=True) is None
        assert queue.cancel_task_custody(TID, cascade_claim=stop, deliver=False) == queue.CANCEL_FAILED
        assert not workers.WORKERS
        assert workers.kill_workers(preserve_pending=True, startup=True, reconcile_review_custody=False)
        assert workers.PENDING == [held] and not events

    def recover(pids):
        return server_maintenance._run_startup_task_recovery(root, root, skip_live_data=False, prior_worker_pids=pids)

    sent = worker(None, monkeypatch)
    monkeypatch.setattr(workers, "get_event_q", lambda **kw: SimpleNamespace(put=events.append))
    workers.assign_tasks()
    assert workers.PENDING == [held] and not sent and not events
    assert "prior_worker_ownership_unconfirmed" in recover(None)["errors"]
    with monkeypatch.context() as gap:
        unreadable_result(gap, TID, root=env.drive_root)
        assert TID in recover({})["unresolved"] and held["_prior_terminal_unchecked"] is True
        workers.assign_tasks()  # exit alone still cannot settle the retry
        assert workers.PENDING == [held] and not sent and not events
    assert load_task_result(root, TID, strict=True)["task_attempt"] == 1
    assert recover({})["recovered"] == ([TID] if ended else [])
    assert not queue.resume_budget_paused_task(TID)["ok"]
    if stop_first:
        assert queue.drive_cancel_intent_scope(parent_id) == queue.CANCEL_CANCELLED
        parent_row = load_task_result(root, parent_id, strict=True)
        assert (parent_row["status"], parent_row["cancel_origin"]["request_id"]) == ("cancelled", stop["request_id"])
        assert not cancel_intents.active_intents(root, strict=True)
    workers.assign_tasks()
    assert not sent and not workers.PENDING and not workers.RUNNING
    row = load_task_result(root, TID, strict=True)
    expected = [(TID, row["status"])]
    if stop_first:
        expected.append((parent_id, "cancelled"))
        assert queue.drive_cancel_intent_scope(parent_id) == queue.CANCEL_ALREADY_SETTLED
        workers.assign_tasks()
    assert sorted((e["task_id"], e["status"]) for e in events if e["type"] == "task_done") == sorted(expected)
    if ended:
        assert (row["status"], row["reason_code"], row["result"]) == ("failed", "task_exception", text)
        assert (row["task_attempt"], row["execution_handoff"]) == (2, "next")
        assert row["execution_owner"] == child["_execution_owner"]
        assert "cancel_origin" not in row and TID not in obligations.members(root, "pending_drives")
    else:
        assert row["status"] == "cancelled" and row["execution_owner"] == prior["execution_owner"]
