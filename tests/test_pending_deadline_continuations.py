"""Real continuation producers must expire in queue without another worker start."""
from __future__ import annotations

import queue as stdqueue
from types import SimpleNamespace

import pytest

from ouroboros.task_results import load_task_result, write_task_result
from supervisor import queue, workers
from tests._budget_pause_exact_helpers import _parked
from tests._store_shared import unreadable_result
from tests.test_swarm_host_admission import host  # noqa: F401
from tests.test_owner_wait_restart import restart_case  # noqa: F401
from tests.worker_pool_support import affirm_ready



@pytest.fixture
def expiry(monkeypatch):
    from supervisor import queue_timeouts

    jobs, frames = stdqueue.Queue(), []
    monkeypatch.setattr(queue, "_ensure_reaper_started", lambda: None)
    monkeypatch.setattr(queue, "_reap_queue", jobs)
    monkeypatch.setattr(queue_timeouts, "_pending_deadline_jobs", {})
    monkeypatch.setattr(workers, "get_event_q", lambda: SimpleNamespace(put=frames.append))
    monkeypatch.setattr(queue, "load_state", lambda: {})
    monkeypatch.setattr(workers, "load_state", lambda: {})
    monkeypatch.setattr("supervisor.state.budget_remaining", lambda *_a, **_k: 5)
    monkeypatch.setattr("supervisor.worker_owner_wait.grant_warm_returns", lambda: None)

    def reap():
        while not jobs.empty():
            job = jobs.get_nowait()
            assert job["kind"] == "pending_deadline"
            queue_timeouts._reap_pending_deadline(job)
            jobs.task_done()

    def mark(task):
        task["deadline_at"] = "2000-01-01T00:00:00Z"
        queue.enforce_task_timeouts()
        assert task["_terminalization_retry"]["trigger"] == "deadline"
        assert jobs.qsize() == 1

    return SimpleNamespace(jobs=jobs, frames=frames, reap=reap, mark=mark)


def _exact(host, monkeypatch, *, recovered=False):  # noqa: F811
    from tests.test_project_hold_recovery import accepted, worker

    admitted = accepted(host, host.root.parent, tid="exact")
    if recovered:
        from ouroboros import budget_pause, working_checkpoint
        from supervisor.events_budget import install_exact_budget_pause
        from tests._budget_pause_exact_helpers import _loop_ctx, _fast_hold, _quiet_external
        from tests.test_retained_work_recovery import _saved

        _saved(host.root, admitted["id"], 1)
        admitted.update(_attempt=2, _working_recovery=working_checkpoint.prepare_recovery(
            host.root, admitted["id"], from_attempt=1, cause="worker_crash"))
        write_task_result(host.root, admitted["id"], "interrupted", task_attempt=1,
                          admitted_dispatch="possible", admitted_dispatch_attempt=1)
        events = workers.get_event_q()
        sent = worker(host, monkeypatch)
        monkeypatch.setattr(workers, "get_event_q", lambda: events)
        workers.assign_tasks()
        assert len(sent) == 1 and queue.RUNNING[admitted["id"]]["task"]["_working_recovery"]
        ctx, loop = _loop_ctx(host.root, admitted["id"], attempt=2)
        _fast_hold(monkeypatch, budget_pause)
        _quiet_external(monkeypatch, budget_pause)
        with pytest.raises(budget_pause.BudgetPauseRequested) as raised:
            budget_pause.request_pause(loop, rail=budget_pause.RAIL_GLOBAL_EXHAUSTED,
                                       scope="global", reason_text="money gone", root_task_id=admitted["id"])
        budget_pause.end_dispatch_fence(admitted["id"])
        install_exact_budget_pause(workers, admitted["id"],
                                   budget_pause.exact_pause_marker(raised.value.pause)["checkpoint"])
        [task] = queue.PENDING
        assert task["_working_recovery"] == admitted["_working_recovery"]
    else:
        host.pending.remove(admitted)
        task, _ = _parked(host.root, monkeypatch, task_id="exact", extra={**admitted, "execution_timeout_sec": 900})
    assert queue.resume_budget_paused_task(task["id"])["ok"]
    events = workers.get_event_q()
    sent = worker(host, monkeypatch)
    monkeypatch.setattr(workers, "get_event_q", lambda: events)
    # A real assignment lookup outage attaches the Project verification hold.
    unknown = unreadable_result(monkeypatch, task["id"])
    workers.assign_tasks()
    unknown["on"] = False
    assert not sent
    workers.WORKERS.clear()
    assert task.get("_project_admission_restore_hold"), task
    return task


@pytest.mark.parametrize(("recovered", "entry"), [
    pytest.param(False, "tick", id='first-run-tick'),
    pytest.param(True, "assignment", id='working-recovery-assignment'),
])
def test_exact_resume_wait_expires_without_worker_dispatch(host, expiry, monkeypatch, entry, recovered):  # noqa: F811
    task = _exact(host, monkeypatch, recovered=recovered)
    sent = []
    workers.WORKERS[0] = affirm_ready(SimpleNamespace(wid=0, busy_task_id=None, reaping=False,
                                         in_q=SimpleNamespace(put=sent.append)))
    task["deadline_at"] = "2000-01-01T00:00:00Z"
    queue.enforce_task_timeouts() if entry == "tick" else workers.assign_tasks()
    workers.assign_tasks()  # reserve a marker made by Project revalidation
    expiry.reap()
    assert not sent and not queue.PENDING and not queue.RUNNING and not host.attempts
    assert load_task_result(host.root, task["id"])["reason_code"] == "deadline"
    assert [e["status"] for e in expiry.frames if e.get("type") == "task_done"] == ["failed"]


@pytest.mark.parametrize(("during", "change"), [
    pytest.param(False, "pause", id='before-reap-pause'),
    pytest.param(False, "completed", id='before-reap-completed'),
    pytest.param(False, "unreadable", id='before-reap-unreadable'),
    pytest.param(False, "selected_source", id='before-reap-selected_source'),
    pytest.param(True, "stop", id='during-custody-stop'),
    pytest.param(True, "live", id='during-custody-live'),
    pytest.param(True, "revoked", id='during-custody-revoked'),
    pytest.param(True, "selected_grant", id='during-custody-selected_grant'),
    pytest.param(True, "selected_attempt", id='during-custody-selected_attempt'),
])
def test_exact_grant_authority_is_rechecked_after_mark(host, expiry, monkeypatch, change, during):  # noqa: F811
    from supervisor.owner_pause_control import request_owner_pause
    from supervisor.queue_transitions import revoke_exact_budget_resume
    from ouroboros.cancel_intents import request_cancel

    task = _exact(host, monkeypatch, recovered=True)
    expiry.mark(task)

    def alter(*_a, **_k):
        if change == "pause":
            assert request_owner_pause(task["id"], request_id="after-mark")["ok"]
        elif change == "stop":
            request_cancel(host.root, task["id"], source="test", reason="Stop after marking")
        elif change == "live":
            queue.RUNNING[task["id"]] = {"task": task}
        elif change == "completed":
            write_task_result(host.root, task["id"], "completed", result="Saved answer")
        elif change == "revoked":
            revoke_exact_budget_resume(task, "budget_exhausted_before_dispatch")
        elif change == "unreadable":
            unreadable_result(monkeypatch, task["id"])
        elif change == "selected_grant":
            task["_budget_pause_resume"]["grant_id"] = "foreign-grant"
        elif change == "selected_source":
            row = load_task_result(host.root, task["id"])["budget_pause"]
            write_task_result(host.root, task["id"], "running", budget_pause={
                **row, "source_ref": {**row["source_ref"], "sha256": "0" * 64}})
        else:
            task["_attempt"] += 1

    if during:
        monkeypatch.setattr(workers, "_audit_delegate_terminal_custody", alter)
    else:
        alter()
    expiry.reap()
    assert not host.attempts
    if change == "completed":
        assert not queue.PENDING
        assert load_task_result(host.root, task["id"])["result"] == "Saved answer"
        assert [e["status"] for e in expiry.frames if e.get("type") == "task_done"] == ["completed"]
    else:
        assert queue.PENDING == [task] and not expiry.frames
        if change != "unreadable":
            assert load_task_result(host.root, task["id"]).get("reason_code") != "deadline"


def test_aborted_update_saved_successor_expires_without_dispatch(tmp_path, monkeypatch, expiry):
    from tests.test_update_abort_retention import _system, _assert_returned

    # The real respawn caches ``_system``'s fake multiprocessing context in ``workers._CTX``;
    # restore that global at teardown so later tests get the real context again.
    monkeypatch.setattr(workers, "_CTX", None)
    system = _system(tmp_path, monkeypatch)
    # _system rebinds queues, but leaves the deadline reaper and its reservation intact.
    system.saved()
    assert system.control._quiesce_repo_writers("auto_merge") == []
    system.control._respawn_workers_after_failed_update()
    task = _assert_returned(system, tmp_path)
    expiry.mark(task)
    workers.assign_tasks()
    expiry.reap()
    assert not queue.PENDING and not queue.RUNNING
    assert all(commands.empty() for commands in system.launches)
    assert load_task_result(tmp_path, task["id"])["reason_code"] == "deadline"


@pytest.mark.parametrize("authority", ["valid", "spent", "transaction_unreadable"])
def test_owner_wait_restoration_uses_its_existing_settlement_owner(restart_case, expiry, monkeypatch, authority):  # noqa: F811
    from ouroboros import owner_wait, delegate_recovery
    from tests.test_owner_wait_restart import first_cleanup, acknowledge

    case = restart_case
    task = first_cleanup(case)
    acknowledge(case, monkeypatch, "launcher")
    task["_project_admission_restore_hold"] = {"reason": "project_routing_fence_lookup_failed"}
    if authority == "spent":
        owner_wait.set_owner_wait(case.root, case.task_id, {**case.wait, "state": "resumed"}, case.wait["wait_id"])
    elif authority == "source_unreadable":
        monkeypatch.setattr(owner_wait, "read_actor_source_bytes", lambda *_a: (_ for _ in ()).throw(OSError("unreadable source")))
    elif authority == "transaction_unreadable":
        delegate_recovery._restart_transaction_path(case.root, case.transaction_id).write_text("{torn")
    task["deadline_at"] = "2000-01-01T00:00:00Z"
    workers.assign_tasks()
    queue.enforce_task_timeouts()
    expiry.reap()
    result = load_task_result(case.root, case.task_id)
    if authority == "valid":
        assert not queue.PENDING and result["reason_code"] == "deadline"
    elif authority == "spent":
        from ouroboros.cancel_intents import has_active_intent

        assert result["status"] == "cancelled" or has_active_intent(case.root, case.task_id, strict=True)
        assert result.get("reason_code") != "deadline"
    else:
        assert queue.PENDING == [task] and not task.get("_terminalization_retry")
        assert result["status"] == "running" and not expiry.frames


@pytest.mark.parametrize("change", ["none", "foreign_transaction", "unreadable_result"])
def test_assisted_resume_checks_current_transaction_before_expiry(host, expiry, monkeypatch, change):  # noqa: F811
    from supervisor import update_merge
    from supervisor.terminal_delivery import pending_deliveries
    from tests._bindings import break_bindings, heal_bindings
    from tests.test_project_authority_outages import _resolver, _acknowledged_resolver_restart

    monkeypatch.setattr(workers, "ensure_worker_pool_started", lambda **_kw: True)
    tx = _resolver(host.root)
    [task] = queue.PENDING
    assert queue.persist_queue_snapshot()
    _acknowledged_resolver_restart(host.root, queue.PENDING)
    write_task_result(host.root, task["id"], "scheduled", admitted_dispatch="possible")
    break_bindings(host.root)
    queue.PENDING.clear()
    assert queue.restore_pending_from_snapshot() == 1
    assert update_merge.enqueue_assisted_resolution_task(tx) == task["id"]
    [task] = queue.PENDING
    assert task["_managed_update_resume"] and task["_project_admission_restore_hold"]
    expiry.mark(task)
    if change == "foreign_transaction":
        update_merge.write_update_tx({**tx, "target_sha": "different"})
    elif change == "unreadable_result":
        unreadable_result(monkeypatch, task["id"])
    expiry.reap()
    assert not queue.RUNNING and not host.attempts
    if change == "none":
        # The deadline settles while the bindings cannot be read: its answer is owed at the task's own chat as its
        # unbound address (``terminal_delivery.send_address``), and the send seam's strict room read holds it owed
        # until the bindings name its room (``message_bus.send_with_budget``).
        assert not queue.PENDING
        assert load_task_result(host.root, task["id"])["reason_code"] == "deadline"
        assert [row["task_id"] for row in pending_deliveries(host.root)] == [task["id"]]
    else:
        assert queue.PENDING == [task] and not expiry.frames
    heal_bindings(host.root)


def test_spent_owner_wait_after_mark_retains_custody_until_its_owner_settles(restart_case, expiry, monkeypatch):  # noqa: F811
    from ouroboros import owner_wait
    from tests.test_owner_wait_restart import first_cleanup, acknowledge

    case = restart_case
    task = first_cleanup(case)
    acknowledge(case, monkeypatch, "launcher")
    expiry.mark(task)
    # Use the existing writer to test stale-mark handling. This does not assert
    # a stopped predecessor can reach its warm-wait return after acknowledged exit.
    owner_wait.set_owner_wait(case.root, case.task_id, {**case.wait, "state": "resumed"}, case.wait["wait_id"])
    expiry.reap()
    assert queue.PENDING == [task] and not expiry.frames
    write_task_result(case.root, case.task_id, "completed", result="Settled by the wait owner")
    queue.enforce_task_timeouts()
    expiry.reap()
    assert not queue.PENDING
    assert load_task_result(case.root, case.task_id)["result"] == "Settled by the wait owner"


def test_owner_restart_never_started_hold_also_respects_calendar_expiry(host, expiry):  # noqa: F811
    from supervisor.events_budget import HOLD_OWNER_RESTART, budget_hold_fact
    from tests.test_restart_retention import RESTART_REASON

    task = queue.enqueue_task({"id": "restart-held", "type": "task", "chat_id": 1, "text": "Still queued"})
    queue.ensure_control_task_result(task["id"])
    workers.WORKERS.clear()
    assert workers.kill_workers(force=True, terminal_status="cancelled", result_reason=RESTART_REASON,
                                reconcile_delegate_custody=False, hold_never_started=True,
                                archive_service_logs=False)
    [task] = queue.PENDING
    assert budget_hold_fact(task)["reason"] == HOLD_OWNER_RESTART
    expiry.mark(task)
    expiry.reap()
    assert not queue.PENDING and not queue.RUNNING and not host.attempts
    assert load_task_result(host.root, task["id"])["reason_code"] == "deadline"


@pytest.mark.parametrize("edge", ["after-mark", "preflight-read", "racing-reaper", "no-commit", "unanswered",
                                   "foreign-mark", "stop-before-reap", "pause-before-reap",
                                   "lost-slot", "lost-slot-replaced", "lost-unreadable", "lost-before-projector",
                                   "lost-after-projector", "lost-then-expired", "lost-then-healthy",
                                   "lost-then-pause", "lost-then-pause-after-mark", "lost-then-pause-during-reap",
                                   "lost-then-respawn-failed", "lost-then-dispatched-elsewhere"])
def test_app_stop_helper_deadline_crossing_after_final_mark_reaches_its_reaper(tmp_path, monkeypatch, expiry, edge):
    import datetime as dt
    import time

    from ouroboros.tools import join_ledger
    from supervisor import events_budget as eb, task_admission, worker_assignment, workspace_preparation as prep
    from tests.test_current_stop_readers import _app_stop_tree, _bridge, _root_ctx, _wake_app_stop_root, _worker

    tree = _app_stop_tree(tmp_path, monkeypatch, already_asleep=True)
    actor = _root_ctx(tmp_path)
    actor.model_wait_context.task = _wake_app_stop_root(tree, tmp_path, monkeypatch)
    [helper] = [row for row in workers.PENDING if row["id"] == "helper-a"]
    clock = [time.time()]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    helper["deadline_at"] = dt.datetime.fromtimestamp(clock[0] + 30, dt.timezone.utc).isoformat()
    events, outcomes = [], []
    actor.event_queue = SimpleNamespace(put_nowait=events.append)
    monkeypatch.setattr(join_ledger, "_record_child_decision_beacon", lambda *_a, **_k: None)
    assert "Resume requested" in join_ledger._resume_child_task(actor, helper["id"])
    eb._handle_budget_resume_child(events.pop(), _bridge(tree, outcomes))
    assert outcomes[-1]["ok"], outcomes
    prior = load_task_result(tmp_path, helper["id"], strict=True)

    if edge == "preflight-read":
        real_read, refused_read = task_admission._working_resume_granted, []

        def unreadable_once(row, root, **kwargs):
            if row is helper and not refused_read:
                refused_read.append(True)
                raise OSError("single failed pre-mark deadline read")
            return real_read(row, root, **kwargs)

        monkeypatch.setattr(task_admission, "_working_resume_granted", unreadable_once)

    lost_slot = edge.startswith("lost-")
    later = edge.startswith("lost-then-")
    redispatched = edge in {"lost-then-healthy", "lost-then-dispatched-elsewhere"}
    no_commit = edge in {"no-commit", "lost-before-projector", "lost-after-projector"}
    marks, proposed, real_mark = [], [], worker_assignment._mark_launch_row

    def cross_deadline(row, projections):
        marked = real_mark(row, projections)
        if row is helper and marked and not redispatched:
            claim = load_task_result(tmp_path, helper["id"], strict=True)
            assert claim["status"] == "scheduled" and claim["admitted_dispatch_attempt"] == helper["_attempt"]
            marks.append(claim["admitted_dispatch_mark"])
            clock[0] += 31
        return marked

    monkeypatch.setattr(worker_assignment, "_mark_launch_row", cross_deadline)
    monkeypatch.setattr(workers, "get_event_q", lambda: SimpleNamespace(put=expiry.frames.append))
    count = len(tree.sent)
    _worker(tree, 1)
    raced = lost_slot or edge in {"racing-reaper", "no-commit", "unanswered"}
    earlier_job = None
    dead_job = None
    unreadable = None
    if raced:
        import threading

        entered, proceed = threading.Event(), threading.Event()
        real_commit = task_admission.commit_dispatch_marks
        if edge in {"lost-before-projector", "lost-after-projector"}:
            real_write = task_admission.write_task_result

            def lose_commit_reply(root, tid, status, **kwargs):
                if tid == helper["id"] and kwargs.get("_field_projector"):
                    if edge == "lost-before-projector":
                        raise OSError("write outcome unavailable before the projector")

                    def no_write(_txn, _current, document):
                        proposed.append(document["admitted_dispatch_mark"])
                        return None  # real store rejects the candidate after the projector built it

                    kwargs["_last_word"] = no_write
                return real_write(root, tid, status, **kwargs)

            monkeypatch.setattr(task_admission, "write_task_result", lose_commit_reply)

        def delayed_commit(row, projections):
            nonlocal unreadable
            if row is not helper:
                return real_commit(row, projections)
            assert not queue._queue_lock._is_owned()
            entered.set()
            assert proceed.wait(10)
            if edge == "no-commit":
                return False  # the write is known not to have happened; reaper's initial proof still holds
            outcome = real_commit(row, projections)
            if no_commit:
                assert outcome is None
                return outcome
            assert outcome is True
            marks.append(load_task_result(tmp_path, helper["id"], strict=True)["admitted_dispatch_mark"])
            if edge == "lost-unreadable":
                unreadable = unreadable_result(monkeypatch, helper["id"], root=tmp_path)
            return None if edge in {"unanswered", "lost-unreadable"} else outcome

        monkeypatch.setattr(task_admission, "commit_dispatch_marks", delayed_commit)
        monkeypatch.setattr(prep, "_CURRENT", [None])
        generation = prep.start_generation()
        try:
            workers.assign_tasks()
            assert entered.wait(10) and workers.WORKERS[1].busy_task_id == helper["id"]
            if not later:
                clock[0] += 31
                queue.enforce_task_timeouts()
                earlier = helper["_terminalization_retry"]
                assert earlier["trigger"] == "deadline" and "unsubmitted_launch" not in earlier
                assert expiry.jobs.qsize() == 1
                if edge == "lost-slot":
                    from supervisor.queue_timeouts import _pending_deadline_jobs

                    earlier_job = _pending_deadline_jobs[id(helper)]  # already owns the exact marker
                else:
                    if edge == "lost-slot-replaced":
                        _worker(tree, 1)  # a free replacement does not retire the still-writing claim
                    expiry.reap()  # the reaper relinquishes its reservation while the launch owns the slot
            assert any(row is helper for row in queue.PENDING)
            assert not any(frame.get("task_id") == helper["id"] for frame in expiry.frames)
            if lost_slot and edge != "lost-slot-replaced":
                monkeypatch.setattr(workers.WORKERS[1].proc, "is_alive", lambda: False)
            if edge in {"lost-then-respawn-failed", "lost-then-dispatched-elsewhere"}:
                from supervisor import worker_health

                dead = workers.WORKERS[1]
                monkeypatch.setattr(dead.proc, "exitcode", 1, raising=False)
                monkeypatch.setattr(worker_health, "_DEATHS_RECORDED", {})
                with queue._queue_lock:
                    workers._ensure_workers_healthy_locked(queue)
                dead_job = expiry.jobs.get_nowait()
                assert dead.reaping and dead_job["worker"] is dead
                assert dead_job["kind"] == "confirmed_dead_worker" and dead_job["task_id"] == helper["id"]
                assert dead_job["meta"] is None  # this slot held a reservation, never a RUNNING task
        finally:
            proceed.set()
            try:
                assert generation.wait_idle(10)
                if redispatched:
                    assert not tree.sent[count:] and helper["id"] not in workers.RUNNING
                    assert "_terminalization_retry" not in helper and worker_assignment._unsent(helper) is not None
                    _worker(tree, 2 if dead_job else 1)
                    workers.assign_tasks()
                    assert generation.wait_idle(10)
            finally:
                prep.close_generation(generation)
        if not later:
            assert helper["_terminalization_retry"] is earlier
    else:
        workers.assign_tasks()
    assert len(marks) == (0 if no_commit else 1)
    if redispatched:
        assert [row["id"] for row in tree.sent[count:]] == [helper["id"]]
        assert helper["id"] in workers.RUNNING and worker_assignment._unsent(helper) is None
        stored = load_task_result(tmp_path, helper["id"], strict=True)
        assert stored["admitted_dispatch_mark"] == marks[0]  # same mark, not another commit
        if dead_job:
            _reap_old_slot_after_dispatch(monkeypatch, expiry, dead_job, lambda wid: _worker(tree, wid))
            assert [row["id"] for row in tree.sent[count:]] == [helper["id"]]
            assert load_task_result(tmp_path, helper["id"], strict=True) == stored
        return
    assert not tree.sent[count:] and helper["id"] not in workers.RUNNING
    if dead_job is not None:
        from supervisor import task_reaper, worker_health

        attempts = []

        def refuse_spawn(wid, *, expected_worker):
            assert expected_worker is dead and wid == dead.wid
            attempts.append(wid)
            raise OSError("test: replacement did not start")

        monkeypatch.setattr(workers, "respawn_worker", refuse_spawn)
        monkeypatch.setattr(workers, "_reconcile_confirmed_dead_review_owner", lambda *_: None)
        monkeypatch.setattr(task_reaper, "_RESPAWN_REFUSALS", {})
        worker_health.recover_confirmed_dead_worker(dead_job)
        expiry.jobs.task_done()
        assert attempts == [dead.wid] and workers.WORKERS[dead.wid] is dead and not dead.reaping
    else:
        assert workers.WORKERS[1].busy_task_id is None
    if edge.startswith("lost-then-pause"):
        _pause_after_lost_slot(tmp_path, monkeypatch, expiry, helper, clock, edge)
        assert not tree.sent[count:]
        return
    if later:
        assert "_terminalization_retry" not in helper and worker_assignment._unsent(helper) is not None
        clock[0] += 31
        queue.enforce_task_timeouts()  # no replacement worker needed to see the late expiry
    if edge != "lost-before-projector":
        assert worker_assignment._unsent(helper) is None
    marker = helper["_terminalization_retry"]
    assert marker["trigger"] == "deadline" and not eb.budget_hold_fact(helper)
    if marks:
        proof = marker["unsubmitted_launch"]
        assert proof["task_attempt"] == helper["_attempt"] and proof["source"] == helper["_working_recovery"]
        assert proof["dispatch_mark"] == marks[0]
    elif edge == "lost-after-projector":
        from ouroboros.queue_observation import load_queue_document

        assert len(proposed) == 1 and proposed[0] != prior.get("admitted_dispatch_mark")
        assert marker["unsubmitted_launch"]["dispatch_mark"] == proposed[0]
        assert queue.publish_queue_snapshot(reason="deadline-witness-test") is True
        [saved] = [entry["task"] for entry in load_queue_document(tmp_path)["pending"]
                   if entry["task"].get("id") == helper["id"]]
        assert saved["_terminalization_retry"] == marker and "_launch_claim" not in saved
    else:
        assert "unsubmitted_launch" not in marker
    if edge == "foreign-mark":
        write_task_result(tmp_path, helper["id"], "scheduled", admitted_dispatch_mark="not-this-launch")
    queue.enforce_task_timeouts()
    assert expiry.jobs.qsize() == 1  # the queue submits this exact no-put decision, not another launch
    if earlier_job is not None:
        assert _pending_deadline_jobs[id(helper)] is earlier_job and earlier_job["marker"] is marker
    if unreadable is not None:
        expiry.reap()
        assert any(row is helper for row in queue.PENDING) and helper["_terminalization_retry"] is marker
        assert not any(frame.get("task_id") == helper["id"] for frame in expiry.frames)
        unreadable["on"] = False
        queue.enforce_task_timeouts()
        assert expiry.jobs.qsize() == 1
    if edge == "stop-before-reap":
        from ouroboros.cancel_intents import request_cancel

        request_cancel(tmp_path, helper["id"], source="test", reason="Stop after deadline proof")
    elif edge == "pause-before-reap":
        from supervisor.owner_pause_control import request_owner_pause

        assert request_owner_pause("root-1", request_id="pause-after-deadline-proof")["ok"]
    expiry.reap()
    final = load_task_result(tmp_path, helper["id"], strict=True)
    if edge in {"foreign-mark", "stop-before-reap", "pause-before-reap"}:
        assert final.get("reason_code") != "deadline" and final["admitted_dispatch"] == "possible"
        if edge == "foreign-mark":
            assert any(row is helper for row in queue.PENDING) and final["status"] == "scheduled"
        assert not tree.sent[count:]
        return
    assert final["status"] == "failed" and final["reason_code"] == "deadline"
    if no_commit:
        # A queued predecessor can have a queue witness only; do not invent a store mark for it.
        keys = ("admitted_dispatch", "admitted_dispatch_attempt", "admitted_dispatch_mark")
        assert {k: final[k] for k in keys if k in final} == {k: prior[k] for k in keys if k in prior}
    else:
        assert final["admitted_dispatch"] == "possible" and final["admitted_dispatch_mark"] == marks[0]
    assert [row["id"] for row in workers.PENDING] == ["helper-b"] and not tree.sent[count:]


def _reap_old_slot_after_dispatch(monkeypatch, expiry, job, install_worker):
    from ouroboros import presence_carrier
    from supervisor import task_reaper, worker_health

    old, task_id = job["worker"], job["task_id"]
    active, live = workers.WORKERS[2], workers.RUNNING[task_id]
    assert old is workers.WORKERS[1] and old.busy_task_id is None and old.reaping
    assert live["worker_id"] == 2 and active.busy_task_id == task_id
    attempts, review_owners = [], []

    def replace(wid, *, expected_worker):
        assert wid == 1 and expected_worker is old
        attempts.append(expected_worker)
        if len(attempts) == 1:
            raise OSError("test: replacement did not start")
        with queue._queue_lock:
            assert workers.WORKERS[wid] is expected_worker
            install_worker(wid)

    def unexpected_presence(*_args):
        pytest.fail("an unsubmitted reservation never admitted a Presence turn")

    monkeypatch.setattr(workers, "respawn_worker", replace)
    monkeypatch.setattr(workers, "_reconcile_confirmed_dead_review_owner", review_owners.append)
    monkeypatch.setattr(task_reaper, "_RESPAWN_REFUSALS", {})
    monkeypatch.setattr(presence_carrier, "settle_ended_turn", unexpected_presence)
    worker_health.recover_confirmed_dead_worker(job)
    expiry.jobs.task_done()
    assert attempts == [old] and workers.WORKERS[1] is old and not old.reaping
    with queue._queue_lock:
        workers._ensure_workers_healthy_locked(queue)
    retry = expiry.jobs.get_nowait()
    assert retry["worker"] is old and retry["task_id"] == ""
    worker_health.recover_confirmed_dead_worker(retry)
    expiry.jobs.task_done()
    replacement = workers.WORKERS[1]
    assert replacement is not old and attempts == [old, old]
    # Slot-number reuse must not let the old job act, even if its replacement also died.
    monkeypatch.setattr(replacement.proc, "is_alive", lambda: False)
    worker_health.recover_confirmed_dead_worker(job)
    assert review_owners == [old.proc.pid, old.proc.pid] and workers.WORKERS[1] is replacement
    assert workers.WORKERS[2] is active and active.busy_task_id == task_id and active.proc.is_alive()
    assert workers.RUNNING[task_id] is live


def _pause_after_lost_slot(root, monkeypatch, expiry, helper, clock, edge):
    """An expired leaf keeps the same Close and parent reminder when Pause supersedes the launch."""
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.owner_wait import set_owner_wait
    from supervisor import expired_park_close as close, owner_pause_control as pause, workspace_preparation as prep

    task_id, root_id = helper["id"], helper["root_task_id"]

    def settle_pause():
        assert pause.request_owner_pause(root_id, request_id="pause-lost-slot")["ok"]
        workers.RUNNING[root_id]["owner_wait"] = set_owner_wait(
            root, root_id, {"state": "waiting", "reason": "owner_pause"})
        assert pause.refresh_owner_pause_tree(root_id) == "paused"

    if edge != "lost-then-pause":
        clock[0] += 31
        queue.enforce_task_timeouts()
        assert helper["_terminalization_retry"]["unsubmitted_launch"] and expiry.jobs.qsize() == 1
        if edge == "lost-then-pause-during-reap":
            monkeypatch.setattr(workers, "_audit_delegate_terminal_custody", lambda *_: settle_pause())
        else:
            settle_pause()
        expiry.reap()
    else:
        settle_pause()
        parked = close.observe(queue, task_id)
        assert parked["limit"] > clock[0] and not parked.get("offer")
        clock[0] += 31
    offer = close.observe(queue, task_id)["offer"]
    assert (offer["action"], offer["scope"], offer["target"]) == ("close", "single", task_id)
    if edge != "lost-then-pause-during-reap":  # keep that path as a readable-result control
        stored = load_task_result(root, task_id, strict=True)
        with queue._queue_lock:
            with monkeypatch.context() as fault:
                unreadable_result(fault, task_id, root=root)
                assert workers._drop_cancelled_pending()
            workers._retry_terminalization_pending_for_assignment(queue)
        assert any(row is helper for row in queue.PENDING)
        assert load_task_result(root, task_id, strict=True) == stored
        assert close.observe(queue, task_id)["offer"] == offer

    reminders = []
    generation = SimpleNamespace(launches_closed=lambda: False, submit=lambda job, lane: reminders.append(job) or True)
    monkeypatch.setattr(prep, "current_generation", lambda: generation)
    queue.enforce_task_timeouts()
    assert expiry.jobs.empty() and close.observe(queue, task_id)["offer"] == offer
    [remind] = reminders
    remind()  # actual reminder delivery to the selected parent, not just invocation of the observer
    queue.enforce_task_timeouts()
    assert reminders == [remind]  # no duplicate reminder on the next pass
    [message] = [entry for entry in drain_owner_entries(root, root_id) if entry["msg_id"].startswith("expired-park:")]
    assert message["msg_id"] == f"expired-park:{offer['close_expired']}"
    assert load_task_result(root, task_id, strict=True)["status"] == "scheduled"
    assert close.request_close(queue, task_id, offer["close_expired"], parent_id=root_id)["ok"]
