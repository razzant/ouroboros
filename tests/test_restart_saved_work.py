"""Who continues saved work after a stop depends on the stop (#1563, owner 2026-10-08).

A UI Restart / planned restart / managed update RETURNS active work and the
formerly runnable queue — but only under its fresh, acknowledged restart
transaction. Quit, a crash, Panic and an unacknowledged restart HOLD the same
saved work for an explicit Resume. Accepted work never expires; earlier holds
and a Stop are never lifted. Driven through the real kill, snapshot and boot
restore, and the real Resume selection.
"""
from __future__ import annotations

import json
import time

import pytest

from ouroboros import working_checkpoint as wc
from ouroboros.task_results import STATUS_RUNNING, STATUS_SCHEDULED, load_task_result, write_task_result
from ouroboros.work_stop import INTERRUPTED_SELECTION, continuation_refusal, interrupted_selection
from supervisor.events_budget import HOLD_SAVED_WORK, budget_hold_fact
from tests._budget_pause_exact_helpers import _install_queue, _loop_ctx
from tests._restart_saved_work_helpers import _ack, _stop_and_boot
from tests._worker_recovery_helpers import _crash, _pool_events, _queued
from tests.worker_pool_support import affirm_ready


def _working_run(root, workers, task_id, *, attempt=1, parent=""):
    write_task_result(root, task_id, STATUS_RUNNING, chat_id=0, root_task_id=parent or task_id)
    _ctx, limit = _loop_ctx(root, task_id, attempt=attempt)
    wc.save_round(limit, "pre_effect")
    workers.RUNNING[task_id] = {"task": {"id": task_id, "type": "task", "chat_id": 0, "_attempt": attempt,
                                         "root_task_id": parent or task_id,
                                         **({"parent_task_id": parent} if parent else {})},
                                "worker_id": len(workers.RUNNING), "attempt": attempt}


def _plain_run(root, workers, task_id):
    write_task_result(root, task_id, STATUS_RUNNING, chat_id=0)
    workers.RUNNING[task_id] = {"task": {"id": task_id, "type": "task", "chat_id": 0, "root_task_id": task_id},
                                "worker_id": 9, "attempt": 1}


@pytest.mark.parametrize("promised", ["task_ids", "return_ids", "none"])
def test_refused_return_reports_planned_and_saved_promises(tmp_path, monkeypatch, promised):
    from supervisor.restart_retention import recover_saved_running

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _plain_run(tmp_path, workers, "unsaved")
    assert recover_saved_running(workers.RUNNING.values(), tmp_path,
        transaction={promised: ["unsaved"]}, cause="restart") == []
    path = tmp_path / "logs/supervisor.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    refused = [row for row in rows if row.get("type") == "restart_return_refused"]
    assert bool(refused) is (promised != "none")
    if refused:
        assert refused[-1]["refused"] == {"unsaved": "no_usable_recovery_source"}


@pytest.mark.parametrize("age_sec", [0, 7 * 86400], ids=["fresh", "week-old"])
def test_quit_keeps_running_work_and_all_accepted_queue_held_for_resume(tmp_path, monkeypatch, age_sec):
    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _working_run(tmp_path, workers, "saved-root")
    _working_run(tmp_path, workers, "saved-child", parent="saved-root")
    _plain_run(tmp_path, workers, "unsaved")
    write_task_result(tmp_path, "queued", STATUS_SCHEDULED, chat_id=0)
    workers.PENDING.append(_queued("queued", root_task_id="queued"))

    _stop_and_boot(queue, workers, age_sec=age_sec)

    rows = {row["id"]: row for row in workers.PENDING}
    assert set(rows) == {"saved-root", "saved-child", "queued"}
    for task_id in ("saved-root", "saved-child", "queued"):
        hold = budget_hold_fact(rows[task_id])
        assert hold and hold["reason"] == HOLD_SAVED_WORK and hold["door"] == "app_stop"
        assert load_task_result(tmp_path, task_id)["status"] == STATUS_SCHEDULED
    handoff = rows["saved-root"]["_working_recovery"]
    assert handoff["from_attempt"] == 1 and rows["saved-root"]["_attempt"] == 2 and handoff["cause"] == "app_stop"
    assert "_working_recovery" not in rows["queued"], "a never-started row starts, it does not continue"
    # Work with nothing saved keeps the old path (cancelled, Continue offered), never a silent resume.
    from ouroboros.cancel_intents import has_active_intent

    assert load_task_result(tmp_path, "unsaved")["status"] == "cancelled"
    assert not has_active_intent(tmp_path, "saved-root", strict=True)

    # Only the owner's Resume releases it, under the same id.
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    assert queue.resume_budget_paused_task("saved-root")["ok"]
    assert budget_hold_fact(rows["saved-root"]) is None
    assert rows["saved-root"]["_working_recovery"]["source_ref"], "it continues its frozen state"
    assert queue.resume_budget_paused_task("queued")["ok"]
    assert budget_hold_fact(rows["queued"]) is None


RESUMED = "resumed-child"


def _ended_work(root):
    """The work the helper served is over: its root completed on its own."""
    write_task_result(root, "ended-parent", "running", chat_id=0, root_task_id="ended-parent", delegation_role="root")
    write_task_result(root, "ended-parent", "completed", result="done")


def _resume_and_run(root, queue, state, workers, monkeypatch):
    """The owner's Resume of the held helper, the real assignment pass to one inert pooled worker, and the dispatched
    attempt's loop: it takes what it was handed (its exact grant, else its saved working state) and saves its own work.
    Only that worker's inert handle can be killed; no operating-system PID is used."""
    import queue as stdqueue

    from ouroboros import budget_pause
    from supervisor import worker_pool_lifecycle
    from tests.test_budget_pause_lineage import _consume
    from tests.test_owner_wait_restart import InertProcess

    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    assert queue.resume_budget_paused_task(RESUMED)["ok"]
    commands, proc = stdqueue.Queue(), InertProcess()
    workers.WORKERS[0] = affirm_ready(workers.Worker(0, proc, commands))
    monkeypatch.setattr(workers, "repo_writer_task_allowed", lambda _task: True)

    def kill_inert(pid, **_kwargs):
        assert pid == proc.pid
        proc.terminate()

    monkeypatch.setattr(workers, "kill_worker_tree", kill_inert)
    monkeypatch.setattr(worker_pool_lifecycle, "kill_worker_tree", kill_inert)
    workers.assign_tasks()
    launched = commands.get_nowait()
    assert launched["id"] == RESUMED and RESUMED in workers.RUNNING
    ctx, limit = _loop_ctx(root, RESUMED, attempt=launched["_attempt"])
    ctx.root_task_id = "ended-parent"
    if isinstance(launched.get("_budget_pause_resume"), dict):
        _consume(monkeypatch, ctx, limit, launched["_budget_pause_resume"])
        assert budget_pause.budget_pause_row(root, RESUMED)["grant"]["consumed_at"]
    else:
        assert wc.load_recovery(ctx, launched["_working_recovery"])
        wc.consume_recovery(ctx, launched["_working_recovery"])
    wc.save_round(limit, "pre_effect")
    return launched, limit


def _resumed_helper_of_ended_work(root, queue, state, workers, monkeypatch, *, door):
    """A helper of work that ended, running on the owner's explicit Resume when the application stops: of its exact
    budget Pause (``grant``), or of the saved-work hold an earlier stop left it in (``saved``). Nothing is stamped."""
    from tests._budget_pause_exact_helpers import _parked

    _ended_work(root)
    lineage = {"parent_task_id": "ended-parent", "delegation_role": "subagent"}
    if door == "grant":
        _parked(root, monkeypatch, task_id=RESUMED, root_task_id="ended-parent", extra=lineage)
    else:
        _working_run(root, workers, RESUMED, parent="ended-parent")
        workers.RUNNING[RESUMED]["task"].update(lineage)
        _stop_and_boot(queue, workers)  # its work saved, held for Resume; the owner's Resume comes before any sweep
    return _resume_and_run(root, queue, state, workers, monkeypatch)


def _kept_resume(root, row, door, attempt):
    """The accepted Resume the boot hold over ``attempt``'s saved work still answers to, read where each door keeps it."""
    from ouroboros import budget_pause

    assert row["_working_recovery"]["source_task_id"] == RESUMED and row["_working_recovery"]["from_attempt"] == attempt
    if door == "saved":
        assert interrupted_selection(row)["selected_by"] == "owner"
    else:  # the consumed grant on its durable pause, the selection carrier gone with the exact handoff
        assert interrupted_selection(row) == {}
        assert budget_pause.budget_pause_row(root, RESUMED)["state"] == budget_pause.STATE_RESUMED


@pytest.mark.parametrize("door", ["grant", "saved"])
@pytest.mark.parametrize("intent", ["none", "stale_closure", "owner_stop_joined"])
def test_a_helper_whose_resume_won_survives_stop_boot_and_the_next_sweep(tmp_path, monkeypatch, intent, door):
    """#3047: the app stopped while a resumed helper of ended work ran; its boot hold is no abandoned park."""
    from ouroboros import cancel_intents as ci
    from supervisor.ended_work_helpers import WORK_FINISHED, close_abandoned_helpers
    from supervisor.task_lifecycle import sweep_cancel_intents

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    launched, _limit = _resumed_helper_of_ended_work(tmp_path, queue, state, workers, monkeypatch, door=door)
    if intent != "none":  # minted while the row still read parked, before custody saw the Resume's worker
        ci.request_cancel(tmp_path, RESUMED, source=WORK_FINISHED, reason="the work it helped has ended")
    if intent == "owner_stop_joined":
        ci.request_cancel(tmp_path, RESUMED, source="http_single", reason="Stop", requested_by="owner")

    _stop_and_boot(queue, workers)
    assert close_abandoned_helpers() == []
    outcomes = sweep_cancel_intents(now=time.time() + 3600)

    row = load_task_result(tmp_path, RESUMED)
    returned = next((task for task in workers.PENDING if task["id"] == RESUMED), None)
    assert not ci.active_intent(tmp_path, RESUMED)
    if intent == "owner_stop_joined":
        assert row["status"] == "cancelled" and returned is None and row["followup_stop"]  # the joined Stop, carried out
        return
    assert outcomes == ({} if intent == "none" else {RESUMED: "not_found"})
    assert row["status"] == STATUS_SCHEDULED
    assert returned["_working_recovery"]["source_ref"] and budget_hold_fact(returned)["reason"] == HOLD_SAVED_WORK
    _kept_resume(tmp_path, returned, door, launched["_attempt"])
    assert close_abandoned_helpers() == [] and sweep_cancel_intents(now=time.time() + 7200) == {}  # not just one tick
    _stop_and_boot(queue, workers)  # held, it waits through a further stop and boot as well
    returned = next(task for task in workers.PENDING if task["id"] == RESUMED)
    assert close_abandoned_helpers() == [] and sweep_cancel_intents(now=time.time() + 7200) == {}
    assert queue.resume_budget_paused_task(RESUMED)["ok"] and budget_hold_fact(returned) is None


def test_a_saved_work_resume_stopped_before_its_dispatch_is_not_abandoned(tmp_path, monkeypatch):
    """The owner resumed the held helper and the application stopped again before any worker took it: restore holds
    that accepted row for Resume again, and the selection its hold replaced stays beside the same saved source."""
    from supervisor.ended_work_helpers import close_abandoned_helpers
    from supervisor.task_lifecycle import sweep_cancel_intents

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _ended_work(tmp_path)
    _working_run(tmp_path, workers, RESUMED, parent="ended-parent")
    workers.RUNNING[RESUMED]["task"]["delegation_role"] = "subagent"
    _stop_and_boot(queue, workers)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    assert queue.resume_budget_paused_task(RESUMED)["ok"]
    _stop_and_boot(queue, workers)
    returned = next(task for task in workers.PENDING if task["id"] == RESUMED)
    assert budget_hold_fact(returned)["reason"] == HOLD_SAVED_WORK
    assert close_abandoned_helpers() == [] and sweep_cancel_intents(now=time.time() + 3600) == {}
    assert load_task_result(tmp_path, RESUMED)["status"] == STATUS_SCHEDULED
    assert returned["_working_recovery"]["from_attempt"] == 1 and interrupted_selection(returned)["selected_by"] == "owner"


def test_a_stop_hold_without_its_attempts_resume_still_closes_with_the_ended_work(tmp_path, monkeypatch):
    """A helper that was only running when its work ended, which nobody resumed, supplies no accepted work."""
    from supervisor.ended_work_helpers import WORK_FINISHED, close_abandoned_helpers
    from supervisor.task_lifecycle import sweep_cancel_intents

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _ended_work(tmp_path)
    _working_run(tmp_path, workers, RESUMED, parent="ended-parent")
    workers.RUNNING[RESUMED]["task"]["delegation_role"] = "subagent"
    _stop_and_boot(queue, workers)
    held = next(t for t in workers.PENDING if t["id"] == RESUMED)
    assert budget_hold_fact(held)["reason"] == HOLD_SAVED_WORK and interrupted_selection(held) == {}

    assert close_abandoned_helpers() == [RESUMED]
    assert sweep_cancel_intents(now=time.time() + 3600) == {RESUMED: "cancelled"}
    row = load_task_result(tmp_path, RESUMED)
    assert row["status"] == "cancelled" and row["cancel_origin"]["source"] == WORK_FINISHED
    assert row["pause_at_close"]["_budget_pause_hold"]["reason"] == HOLD_SAVED_WORK


def test_a_grant_consumed_by_a_later_attempt_than_the_saved_work_is_no_accepted_work(tmp_path, monkeypatch):
    """The consumed grant answers only for the attempt whose saved work the stop interrupted. The real grant-door
    Resume, dispatch and consumption, then the one stamped field changed (the grant now read as a later attempt's):
    that supplies no accepted work, so the helper closes with its ended work (the clause's negative control)."""
    from ouroboros import budget_pause
    from supervisor.ended_work_helpers import WORK_FINISHED, close_abandoned_helpers
    from supervisor.task_lifecycle import sweep_cancel_intents

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    launched, _limit = _resumed_helper_of_ended_work(tmp_path, queue, state, workers, monkeypatch, door="grant")
    consumed = budget_pause.budget_pause_row(tmp_path, RESUMED)
    assert 0 < consumed["task_attempt"] <= launched["_attempt"] and consumed["grant"]["consumed_at"]
    budget_pause.set_budget_pause(tmp_path, RESUMED, {**consumed, "task_attempt": launched["_attempt"] + 6})
    _stop_and_boot(queue, workers)
    held = next(task for task in workers.PENDING if task["id"] == RESUMED)
    assert budget_hold_fact(held)["reason"] == HOLD_SAVED_WORK and interrupted_selection(held) == {}

    assert close_abandoned_helpers() == [RESUMED]
    assert sweep_cancel_intents(now=time.time() + 3600) == {RESUMED: "cancelled"}
    row = load_task_result(tmp_path, RESUMED)
    assert row["status"] == "cancelled" and row["cancel_origin"]["source"] == WORK_FINISHED


@pytest.mark.parametrize("door", ["grant", "saved"])
def test_a_newer_pause_of_the_resumed_attempt_ends_its_consumed_resume(tmp_path, monkeypatch, door):
    """The owner's Resume was consumed (its exact grant, or its saved-work selection, which the park copies along),
    then the same attempt paused again for money (the loop's real pause and the supervisor's park): that newer Pause
    waits for its own Resume, so after the next stop the helper closes with its ended work, its newer pause kept
    beside the closed result."""
    from ouroboros import budget_pause
    from supervisor.ended_work_helpers import WORK_FINISHED, close_abandoned_helpers
    from supervisor.events_budget import install_exact_budget_pause
    from supervisor.task_lifecycle import sweep_cancel_intents
    from tests._budget_pause_exact_helpers import _fast_hold, _quiet_external, _supervisor_ctx

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _launched, limit = _resumed_helper_of_ended_work(tmp_path, queue, state, workers, monkeypatch, door=door)
    resumed = budget_pause.budget_pause_row(tmp_path, RESUMED)
    _fast_hold(monkeypatch, budget_pause)
    _quiet_external(monkeypatch, budget_pause)
    with pytest.raises(budget_pause.BudgetPauseRequested):
        budget_pause.request_pause(limit, rail=budget_pause.RAIL_GLOBAL_EXHAUSTED, scope="global",
                                   reason_text="money gone again", root_task_id="ended-parent")
    budget_pause.end_dispatch_fence(RESUMED)
    newer = budget_pause.budget_pause_row(tmp_path, RESUMED)
    assert newer["pause_id"] != resumed.get("pause_id")
    install_exact_budget_pause(_supervisor_ctx(tmp_path, workers, queue, [], []), RESUMED,
                               budget_pause.exact_pause_marker(newer)["checkpoint"])
    _stop_and_boot(queue, workers)

    assert close_abandoned_helpers() == [RESUMED]
    assert sweep_cancel_intents(now=time.time() + 3600) == {RESUMED: "cancelled"}
    row = load_task_result(tmp_path, RESUMED)
    assert row["status"] == "cancelled" and row["cancel_origin"]["source"] == WORK_FINISHED
    assert row["pause_at_close"]["_budget_pause"]["checkpoint"]["pause_id"] == newer["pause_id"]


@pytest.mark.parametrize("door", ["grant", "saved"])
@pytest.mark.parametrize("joined_stop", [False, True])
@pytest.mark.parametrize("stale_closure", [False, True])
def test_a_resumed_helpers_later_stop_is_not_a_new_abandonment(tmp_path, monkeypatch, joined_stop, stale_closure, door):
    """The selected work continues through its boot hold; a second application stop does not cancel that decision.
    The owner's second Resume selects the saved-work hold; the real assignment and loop take it up before that stop."""
    from ouroboros.cancel_intents import request_cancel
    from supervisor.ended_work_helpers import WORK_FINISHED, close_abandoned_helpers
    from supervisor.task_lifecycle import sweep_cancel_intents

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _resumed_helper_of_ended_work(tmp_path, queue, state, workers, monkeypatch, door=door)
    _stop_and_boot(queue, workers)
    assert close_abandoned_helpers() == []
    launched, _limit = _resume_and_run(tmp_path, queue, state, workers, monkeypatch)
    if stale_closure:
        request_cancel(tmp_path, RESUMED, source=WORK_FINISHED)
    if joined_stop:
        request_cancel(tmp_path, RESUMED, source="http_single", requested_by="owner")
    _stop_and_boot(queue, workers)
    assert close_abandoned_helpers() == []
    sweep_cancel_intents(now=time.time() + 3600)
    row = load_task_result(tmp_path, RESUMED)
    assert row["status"] == ("cancelled" if joined_stop else STATUS_SCHEDULED)
    assert close_abandoned_helpers() == []
    if not joined_stop:
        returned = next(task for task in workers.PENDING if task["id"] == RESUMED)
        _kept_resume(tmp_path, returned, "saved", launched["_attempt"])  # the newest Resume is the selection


def test_a_saved_child_of_an_unsaved_interrupted_parent_is_never_held_alone(tmp_path, monkeypatch):
    """Invariant 19 stands: saved work never revives a child whose parent was interrupted."""
    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _plain_run(tmp_path, workers, "unsaved-root")
    _working_run(tmp_path, workers, "saved-child", parent="unsaved-root")
    _stop_and_boot(queue, workers)
    assert "saved-child" not in {row["id"] for row in workers.PENDING if not row.get("_terminalization_retry")}
    assert load_task_result(tmp_path, "unsaved-root")["status"] == "cancelled"


def test_a_fresh_acknowledged_restart_returns_work_and_queue_once(tmp_path, monkeypatch):
    from ouroboros.delegate_recovery import restart_queue_source
    from supervisor.restart_retention import prepare_restart_returns

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _working_run(tmp_path, workers, "saved-root")
    write_task_result(tmp_path, "queued", STATUS_SCHEDULED, chat_id=0)
    workers.PENDING.append(_queued("queued", root_task_id="queued"))
    returning = prepare_restart_returns(tmp_path, workers.RUNNING, workers.PENDING, transaction_id="tx-restart")
    assert returning == {"saved-root"}
    _ack(tmp_path, "tx-restart")

    _stop_and_boot(queue, workers, age_sec=3600)

    rows = {row["id"]: row for row in workers.PENDING}
    assert set(rows) == {"saved-root", "queued"}
    assert budget_hold_fact(rows["saved-root"]) is None and budget_hold_fact(rows["queued"]) is None
    assert rows["saved-root"]["_working_recovery"]["cause"] == "restart"
    assert restart_queue_source(tmp_path) == {}, "a later stop can never reuse this Restart"

    # A later Quit holds the same kind of work again.
    for task_id in list(rows):
        workers.PENDING.remove(rows[task_id])
    _working_run(tmp_path, workers, "later-run")
    _stop_and_boot(queue, workers)
    assert budget_hold_fact(next(r for r in workers.PENDING if r["id"] == "later-run"))["reason"] == HOLD_SAVED_WORK


@pytest.mark.parametrize("behavior", ["once", "persistent", "stop"])
@pytest.mark.parametrize(("site", "failure"), [
    ("result-1", "os-error"), ("result-1", "store-busy"), ("result-1", "store-error"),
    ("result-2", "store-busy"), ("result-3", "os-error"), ("rolling", "os-error"), ("pause", "store-error"),
])
def test_named_running_result_read_gap_never_becomes_cancellation(tmp_path, monkeypatch, site, failure, behavior):
    from ouroboros import artifacts, budget_pause, delegate_recovery as dr, task_results
    from ouroboros.cancel_intents import has_active_intent
    from ouroboros.store import StoreBusy, StoreError
    from supervisor import queue_snapshot, restart_retention as rr

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _working_run(tmp_path, workers, "named-running")
    _raw, checkpoint = wc.read_working(tmp_path, "named-running", 1)
    _plain_run(tmp_path, workers, "proven-unsaved")
    tx = "named-running-restart"
    assert rr.prepare_restart_returns(tmp_path, workers.RUNNING, [], transaction_id=tx) == {"named-running"}
    assert queue.persist_queue_snapshot(reason="pre_restart_exit") is True
    before = queue.QUEUE_SNAPSHOT_PATH.read_bytes()
    _ack(tmp_path, tx)
    monkeypatch.setenv(dr._RECEIVER_ENV, "")
    monkeypatch.delenv(dr.PLANNED_RESTART_TRANSACTION_ENV, raising=False)
    dr.receive_restart_return(tmp_path)
    before_receipt = dr._read_restart_transaction(tmp_path, tx)
    workers.RUNNING.clear()
    queue_snapshot._RESTORED.clear()
    queue.init(tmp_path, restore_owed=True)

    original_read, recover = task_results.load_task_result, rr.recover_saved_running
    failed_reads, waits, terminalized, freezes, result_reads = [], [], [], [], []
    failure_class = {"os-error": OSError, "store-busy": StoreBusy, "store-error": StoreError}[failure]

    def gap():
        if behavior != "once" or not failed_reads:
            assert not queue._queue_lock._is_owned()
            failed_reads.append(site)
            raise failure_class(*((13, "Permission denied", str(tmp_path / "the-work")) if failure == "os-error" else ("fixture: unread",)))

    def read(root, task_id, **kwargs):
        if task_id == "named-running" and site.startswith("result-"):
            assert kwargs["strict"]
            result_reads.append(task_id)
            # First classification, then the park read in _recovery_source,
            # then the independent park recheck after reading the rolling file.
            if len(result_reads) >= int(site[-1]):
                gap()
        return original_read(root, task_id, **kwargs)

    def with_gap(original):
        def observe(root, task_id, *args, **kwargs):
            if task_id == "named-running":
                gap()
            return original(root, task_id, *args, **kwargs)
        return observe

    store_source = artifacts.store_actor_source_bytes

    def freeze(root, task_id, **kwargs):
        if task_id == "named-running" and kwargs["source_id"].startswith("working-"):
            freezes.append(kwargs["source_id"])
        return store_source(root, task_id, **kwargs)

    def recover_with_gap(*args, **kwargs):
        # The pause, the cancellation fence and the later pending admission use their real readers.
        with monkeypatch.context() as fault:
            fault.setattr(task_results, "load_task_result", read)
            fault.setattr(artifacts, "store_actor_source_bytes", freeze)
            if site == "rolling":
                fault.setattr(wc, "read_working", with_gap(wc.read_working))
            elif site == "pause":
                fault.setattr(budget_pause, "budget_pause_row", with_gap(budget_pause.budget_pause_row))
            return recover(*args, **kwargs)

    def waiting(code, detail):
        assert not queue._queue_lock._is_owned()
        waits.append(code)
        return not stopped()

    def stopped():
        return behavior == "stop" and "saved_work" in waits

    monkeypatch.setattr(rr, "recover_saved_running", recover_with_gap)
    if behavior == "persistent":
        # The start stops, by #5136; its words name the one work and send nobody to put a backup in the whole queue's place.
        with pytest.raises(RuntimeError, match="saved about one work .named-running. could not be read .*queue is whole") as ended:
            queue.restore_pending_from_snapshot(waiting=waiting, terminalized=terminalized)
        cause = "Permission denied" if failure == "os-error" else failure_class.__name__  # and no path: /api/health shows these words to anybody
        assert f"({cause})" in str(ended.value) and str(tmp_path) not in str(ended.value) and "backup" not in str(ended.value)
    else:
        assert queue.restore_pending_from_snapshot(waiting=waiting, terminalized=terminalized,
                                                  stop_requested=stopped) == (1 if behavior == "once" else None)
    assert waits == ["read", "saved_work"]  # the one work waits; the queue itself was read
    assert len(failed_reads) == (2 if behavior == "persistent" else 1)
    assert not has_active_intent(tmp_path, "named-running", strict=True)
    receipt = dr._read_restart_transaction(tmp_path, tx)
    assert len(freezes) == (1 if behavior == "once" or site == "pause" else 0)
    if behavior == "once":
        [saved] = workers.PENDING
        assert (saved["id"], saved["_attempt"], budget_hold_fact(saved)) == ("named-running", 2, None)
        ctx, _limit = _loop_ctx(tmp_path, saved["id"], attempt=2)
        restored = wc.load_recovery(ctx, saved["_working_recovery"])
        assert restored["working"] == checkpoint["working"] and restored["messages"] == checkpoint["messages"]
        assert terminalized == ["proven-unsaved"] and receipt["returns_restored_at"]
    else:
        assert not workers.PENDING and not terminalized and receipt == before_receipt
        assert queue.QUEUE_SNAPSHOT_PATH.read_bytes() == before
        assert queue_snapshot.saved_queue_undecided()


@pytest.mark.parametrize("modern", [False, True], ids=["legacy-fresh", "modern-stale"])
@pytest.mark.parametrize("persistent", [False, True], ids=["transient", "persistent"])
def test_named_running_survives_late_result_read_gap(tmp_path, monkeypatch, modern, persistent):
    from ouroboros import delegate_recovery as dr, task_results
    from supervisor import queue_snapshot as qs, restart_retention as rr

    queue, _, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    tid, tx = "late-source", "late-source-restart"
    _working_run(tmp_path, workers, tid)
    task = workers.RUNNING[tid]["task"]
    if modern:
        task.update(_project_scope_none=True, admitted_dispatch="possible")
        write_task_result(tmp_path, tid, STATUS_RUNNING, task_attempt=1, admitted_dispatch="possible",
                          admitted_dispatch_attempt=1, admitted_dispatch_mark="0123456789ab")
    _, old = wc.read_working(tmp_path, tid, 1)
    assert rr.prepare_restart_returns(tmp_path, workers.RUNNING, [], transaction_id=tx) == {tid}
    assert queue.persist_queue_snapshot(reason="pre_restart_exit") is True
    path = queue.QUEUE_SNAPSHOT_PATH
    if modern:
        # A current snapshot takes its age from the matching publisher certificate.
        certificate = path.with_name("queue.alive")
        stamp = json.loads(certificate.read_text(encoding="utf-8"))
        assert stamp["generation"] == json.loads(path.read_text(encoding="utf-8"))["generation"]
        stamp["ts"] = "2000-01-01T00:00:00+00:00"
        certificate.write_text(json.dumps(stamp), encoding="utf-8")
    before = path.read_bytes()
    _ack(tmp_path, tx)
    monkeypatch.setenv(dr._RECEIVER_ENV, "")
    monkeypatch.delenv(dr.PLANNED_RESTART_TRANSACTION_ENV, raising=False)
    dr.receive_restart_return(tmp_path)
    receipt = dr._read_restart_transaction(tmp_path, tx)
    workers.RUNNING.clear()
    qs._RESTORED.clear()
    queue.init(tmp_path, restore_owed=True)

    restore, read, faulted = qs._restore_retained, task_results.load_task_result, []

    def late_read(root, task_id, **kwargs):
        if task_id == tid and kwargs.get("strict") and queue._queue_lock._is_owned() and (persistent or not faulted):
            faulted.append(task_id)
            raise OSError("fixture: late result read unavailable")
        return read(root, task_id, **kwargs)

    def late_restore(rows, *args, **kwargs):
        row = next(t for t in rows if t["id"] == tid)
        assert row["_attempt"] == 2 and row["_working_recovery"]["source_ref"]
        assert not row.get("project_id") and "_project_admission" not in row
        assert not row.get("_project_admission_restore_hold")
        assert not row.get("_budget_pause_hold") and not row.get("_owner_wait_resume")
        with monkeypatch.context() as late:
            late.setattr(task_results, "load_task_result", late_read)
            return restore(rows, *args, **kwargs)

    monkeypatch.setattr(qs, "_restore_retained", late_restore)
    if persistent:
        with pytest.raises(RuntimeError, match=f"saved about one work .{tid}. could not be read"):
            queue.restore_pending_from_snapshot(waiting=lambda *_: True)
        assert faulted == [tid, tid] and path.read_bytes() == before and not workers.PENDING
        assert dr._read_restart_transaction(tmp_path, tx) == receipt and qs.saved_queue_undecided()
        return
    restored = queue.restore_pending_from_snapshot(waiting=lambda *_: True)
    with queue._queue_lock:
        assert workers._drop_cancelled_pending()
        ended, unresolved = workers._retry_terminalization_pending()
    assert faulted == [tid]
    assert (ended, unresolved) == ([], [])
    assert restored == 1 and dr._read_restart_transaction(tmp_path, tx)["returns_restored_at"]
    [saved] = workers.PENDING
    assert (saved["id"], saved["_attempt"], budget_hold_fact(saved)) == (tid, 2, None)
    ctx, _ = _loop_ctx(tmp_path, tid, attempt=2)
    resumed = wc.load_recovery(ctx, saved["_working_recovery"])
    assert (resumed["working"], resumed["messages"]) == (old["working"], old["messages"])


def test_an_unacknowledged_restart_holds_like_a_crash(tmp_path, monkeypatch):
    from supervisor.restart_retention import prepare_restart_returns

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _working_run(tmp_path, workers, "saved-root")
    prepare_restart_returns(tmp_path, workers.RUNNING, workers.PENDING, transaction_id="tx-aborted")
    _stop_and_boot(queue, workers)  # the exit was never acknowledged
    assert budget_hold_fact(workers.PENDING[0])["reason"] == HOLD_SAVED_WORK


@pytest.mark.parametrize("restart", [False, True], ids=["quit", "acknowledged-restart"])
def test_saved_successor_keeps_frozen_source_across_another_crash_before_dispatch(tmp_path, monkeypatch, restart):
    from supervisor.restart_retention import prepare_restart_returns

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _working_run(tmp_path, workers, "saved-root")
    if restart:
        prepare_restart_returns(tmp_path, workers.RUNNING, workers.PENDING, transaction_id="first-restart")
        _ack(tmp_path, "first-restart")
    _stop_and_boot(queue, workers)
    [first] = workers.PENDING
    source = dict(first["_working_recovery"])
    assert first["_attempt"] == 2

    # Restore itself writes the pending snapshot; another application crash can
    # happen before that successor ever reaches a worker or consumes its source.
    workers.PENDING.clear()
    assert queue.restore_pending_from_snapshot() == 1
    [again] = workers.PENDING
    assert again["_working_recovery"] == source
    assert again["_attempt"] == 2, "an unstarted successor consumes no new attempt"
    assert budget_hold_fact(again)["reason"] == HOLD_SAVED_WORK
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    assert queue.resume_budget_paused_task("saved-root")["ok"]
    assert again["_working_recovery"] == source
    ctx, _limit = _loop_ctx(tmp_path, "saved-root", attempt=2)
    assert wc.load_recovery(ctx, source)["working"]["boundary"] == "pre_effect"


@pytest.mark.parametrize(("door", "origin"), [
    ("restart", "restarted"),
    ("quit", "resumed"),
    ("crash", "crash_retry"),
    ("panic", "restarted"),
])
def test_runnable_saved_successor_waiting_for_capacity_follows_the_next_stop(tmp_path, monkeypatch, origin, door):
    """A pending successor still owns saved work; another stop does not buy an attempt."""
    import queue as stdqueue

    from supervisor.restart_retention import prepare_restart_returns
    from tests.test_owner_wait_restart import InertProcess

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _working_run(tmp_path, workers, "saved-root")
    if origin == "crash_retry":  # the one automatic retry left: same id, continuing saved work
        _crash(queue, workers, monkeypatch, "saved-root")
    else:
        if origin == "restarted":
            prepare_restart_returns(tmp_path, workers.RUNNING, workers.PENDING, transaction_id="first-restart")
            _ack(tmp_path, "first-restart")
        _stop_and_boot(queue, workers)
    [successor] = workers.PENDING
    if origin == "resumed":
        monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
        assert queue.resume_budget_paused_task("saved-root")["ok"]
    assert budget_hold_fact(successor) is None
    assert successor["_attempt"] == 2
    handoff = dict(successor["_working_recovery"])

    if door in {"restart", "panic"}:
        from ouroboros import delegate_recovery

        prepare_restart_returns(tmp_path, workers.RUNNING, workers.PENDING, transaction_id="second-restart")
        transaction = delegate_recovery._read_restart_transaction(tmp_path, "second-restart")
        assert transaction["queue_ids"] == ["saved-root"]
        _ack(tmp_path, "second-restart")
    if door == "panic":
        (tmp_path / "state" / "panic_stop.flag").write_text("panic", encoding="utf-8")
    if door == "crash":
        queue.persist_queue_snapshot(reason="main_loop")
        workers.PENDING.clear()
        queue.restore_pending_from_snapshot()
    else:
        _stop_and_boot(queue, workers)
    [restored] = workers.PENDING
    kept = {key: value for key, value in restored["_working_recovery"].items() if key != INTERRUPTED_SELECTION}
    assert restored["_attempt"] == 2 and kept == handoff  # the same frozen source
    # a Resume this stop interrupted before its dispatch stays beside that source (#3047)
    assert bool(interrupted_selection(restored)) == (origin == "resumed" and door == "quit")
    ctx, _limit = _loop_ctx(tmp_path, "saved-root", attempt=2)
    assert wc.load_recovery(ctx, handoff)["working"]["boundary"] == "pre_effect"
    commands = stdqueue.Queue()
    workers.WORKERS[0] = affirm_ready(workers.Worker(0, InertProcess(), commands))
    monkeypatch.setattr(workers, "repo_writer_task_allowed", lambda _task: True)
    workers.assign_tasks()
    if door == "restart":
        sent = commands.get_nowait()
        assert sent["id"] == "saved-root" and sent["_working_recovery"] == handoff
        assert commands.empty() and set(workers.RUNNING) == {"saved-root"}
        assert not workers.PENDING
    else:
        assert commands.empty() and not workers.RUNNING
        assert budget_hold_fact(restored)["reason"] == HOLD_SAVED_WORK


@pytest.mark.parametrize("control", ["prior_hold", "stop", "bad_source"])
def test_restart_does_not_return_a_saved_successor_without_current_admission(tmp_path, monkeypatch, control):
    import queue as stdqueue

    from ouroboros import delegate_recovery
    from ouroboros.cancel_intents import request_cancel
    from supervisor.events_budget import HOLD_OWNER_RESTART, hold_budget_row
    from supervisor.restart_retention import prepare_restart_returns
    from tests.test_owner_wait_restart import InertProcess

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _working_run(tmp_path, workers, "saved-root")
    prepare_restart_returns(tmp_path, workers.RUNNING, workers.PENDING, transaction_id="initial")
    _ack(tmp_path, "initial")
    _stop_and_boot(queue, workers)
    [successor] = workers.PENDING
    if control == "prior_hold":
        hold_budget_row(successor, reason=HOLD_OWNER_RESTART, result_root=tmp_path)
    elif control == "owner_hold":
        successor["_owner_hold"] = {"reason": "owner_selection"}
    elif control == "stop":
        request_cancel(tmp_path, "saved-root", reason="owner stop", source="owner", requested_by="owner")
    elif control == "bad_source":
        from tests._source_store_helpers import corrupt_retained_source

        source = successor["_working_recovery"]["source_ref"]
        corrupt_retained_source(tmp_path, "saved-root", source, b"broken")
    else:
        write_task_result(tmp_path, "saved-root", "running", admitted_dispatch="possible",
                          admitted_dispatch_attempt=2, task_attempt=2)
    prepare_restart_returns(tmp_path, workers.RUNNING, workers.PENDING, transaction_id="controlled")
    assert delegate_recovery._read_restart_transaction(tmp_path, "controlled")["queue_ids"] == []
    _ack(tmp_path, "controlled")
    _stop_and_boot(queue, workers)
    commands = stdqueue.Queue()
    workers.WORKERS[0] = affirm_ready(workers.Worker(0, InertProcess(), commands))
    workers.assign_tasks()
    assert commands.empty() and not workers.RUNNING
    if control == "prior_hold":
        assert budget_hold_fact(workers.PENDING[0])["reason"] == HOLD_OWNER_RESTART
    if control == "stop":
        assert not any(row["id"] == "saved-root" for row in workers.PENDING)


def test_a_panic_after_an_acknowledged_restart_returns_nothing_by_itself(tmp_path, monkeypatch):
    """Panic wins over a fresh return transaction and over an owner Restart's flag."""
    from supervisor.restart_retention import prepare_restart_returns

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _working_run(tmp_path, workers, "saved-root")
    write_task_result(tmp_path, "queued", STATUS_SCHEDULED, chat_id=0)
    workers.PENDING.append(_queued("queued", root_task_id="queued"))
    assert prepare_restart_returns(tmp_path, workers.RUNNING, workers.PENDING, transaction_id="tx-r") == {"saved-root"}
    _ack(tmp_path, "tx-r")
    (tmp_path / "state").mkdir(exist_ok=True)
    (tmp_path / "state" / "owner_restart_no_resume.flag").write_text("owner_restart", encoding="utf-8")
    (tmp_path / "state" / "panic_stop.flag").write_text("panic", encoding="utf-8")
    _stop_and_boot(queue, workers)
    rows = {row["id"]: row for row in workers.PENDING}
    assert set(rows) == {"saved-root", "queued"}
    assert budget_hold_fact(rows["saved-root"])["door"] == "panic"
    assert budget_hold_fact(rows["queued"]) is not None, "the queue waits for Resume too"


@pytest.mark.parametrize("behavior", ["once", "away", "persistent", "damaged", "stop"])
def test_a_start_asks_again_before_it_gives_up_the_work_a_crash_interrupted(tmp_path, monkeypatch, behavior):
    """One refused look at the record of answers cancelled hours of saved work. A start asks again, for half a minute
    in all; a damaged record is no passing failure, and a stop meanwhile decides nothing."""
    from types import SimpleNamespace

    from ouroboros import terminal_outbox
    from ouroboros.cancel_intents import has_active_intent
    from ouroboros.utils import JsonDamaged
    from supervisor import queue_snapshot, restart_retention, restart_returns, terminal_delivery

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _working_run(tmp_path, workers, "saved-root")
    queue.persist_queue_snapshot(reason="main_loop")
    before = queue.QUEUE_SNAPSHOT_PATH.read_bytes()
    workers.RUNNING.clear()
    clock, waits, refused, real = [1000.0], [], [], terminal_delivery._read_registry
    monkeypatch.setattr(restart_returns, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def read_registry(root):
        if behavior not in ("once", "away") or not refused:
            refused.append(behavior)
            raise JsonDamaged("cut") if behavior == "damaged" else FileNotFoundError(2, "its volume is away") if (
                behavior == "away") else PermissionError(13, "refused just now")
        return real(root)

    def stopped():
        return behavior == "stop" and "saved_work" in waits

    def waiting(code, _detail):
        waits.append(code)
        clock[0] += 8 if code == "saved_work" else 0
        return not stopped()

    for owner in (terminal_outbox, terminal_delivery):
        monkeypatch.setattr(owner, "_read_registry", read_registry)
    if behavior == "persistent":  # an update that gives up asks under the queue lock: one look there
        rows, looks = json.loads(before)["running"], []
        with monkeypatch.context() as patch:
            patch.setattr("ouroboros.task_results.load_task_result", lambda *_a, **_k: looks.append(1) or read_registry(tmp_path))
            assert restart_retention.recover_saved_running(rows, tmp_path, transaction={}, cause="update_aborted") == []
        assert looks == [1]
    restored = queue.restore_pending_from_snapshot(waiting=waiting, terminalized=(terminalized := []), stop_requested=stopped)
    assert waits == ["read"] + ["saved_work"] * {"once": 1, "away": 1, "persistent": 4, "damaged": 0, "stop": 1}[behavior]
    given_up = behavior in ("persistent", "damaged")
    assert terminalized == (["saved-root"] if given_up else [])
    assert has_active_intent(tmp_path, "saved-root", strict=True) is given_up
    if behavior in ("once", "away"):
        [saved] = workers.PENDING
        assert saved["_working_recovery"]["source_task_id"] == "saved-root"
        assert budget_hold_fact(saved)["reason"] == HOLD_SAVED_WORK
    elif behavior == "stop":
        assert restored is None and queue.QUEUE_SNAPSHOT_PATH.read_bytes() == before
        assert queue_snapshot.saved_queue_undecided()


def test_a_crash_with_no_teardown_still_recovers_from_the_last_snapshot(tmp_path, monkeypatch):
    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _working_run(tmp_path, workers, "saved-root")
    write_task_result(tmp_path, "queued", STATUS_SCHEDULED, chat_id=0)
    workers.PENDING.append(_queued("queued", root_task_id="queued"))
    queue.persist_queue_snapshot(reason="main_loop")  # the last tick before the crash; no kill ran
    workers.RUNNING.clear()
    workers.PENDING.clear()
    queue.restore_pending_from_snapshot()
    rows = {row["id"]: row for row in workers.PENDING}
    assert set(rows) == {"saved-root", "queued"}
    assert all(budget_hold_fact(row)["reason"] == HOLD_SAVED_WORK for row in rows.values())


@pytest.mark.parametrize(("return_path", "barrier"), [
    ("pending-leaf", "send_message"), ("running-leaf", "task_done"), ("aborted-update", "task_done"),
])
def test_legacy_return_keeps_nested_progress_before_ancestor_delivery(tmp_path, monkeypatch, return_path, barrier):
    from types import SimpleNamespace

    from supervisor import log_addressing, restart_retention
    from supervisor.event_observation import PROGRESS_ANCESTORS_FIELD, ObservedEventQueue

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(log_addressing, "_TASK_ENDPOINTS", {})
    for depth, (tid, parent) in enumerate((("R", ""), ("A", "R"), ("B", "A"), ("C", "B"))):
        row = _queued(tid, root_task_id="R", parent_task_id=parent, depth=depth,
                      delegation_role="subagent" if parent else "root")
        if return_path == "pending-leaf" and tid == "B":
            row[PROGRESS_ANCESTORS_FIELD] = ["A", "R"]  # a recorded chain keeps its own bytes
        queued = return_path == "pending-leaf" and tid == "C"
        write_task_result(tmp_path, tid, STATUS_SCHEDULED if queued else STATUS_RUNNING,
                          chat_id=0, root_task_id="R", parent_task_id=parent)
        if queued:
            workers.PENDING.append(row)
        else:
            ctx, limit = _loop_ctx(tmp_path, tid)
            ctx.root_task_id, ctx.task_metadata = "R", row
            wc.save_round(limit, "pre_effect")
            workers.RUNNING[tid] = {"task": row, "attempt": 1, "worker_id": depth}
    sibling = _queued("sibling", root_task_id="R", parent_task_id="R", depth=1, delegation_role="subagent")
    write_task_result(tmp_path, "sibling", STATUS_SCHEDULED, chat_id=0, root_task_id="R", parent_task_id="R")
    workers.PENDING.append(sibling)

    if return_path == "aborted-update":
        monkeypatch.setattr(restart_retention, "_update_returns", {})
        dead = SimpleNamespace(proc=SimpleNamespace(is_alive=lambda: False))
        captured = restart_retention.capture_update_returns(tmp_path, workers.RUNNING, dict.fromkeys(range(4), dead),
                                                           return_ids=workers.RUNNING)
        captured["quiesced"] = True  # old worker exit is proven by the inert process handles
        for meta in workers.RUNNING.values():
            meta[restart_retention.RETAINED_FOR_BOOT] = True
        with queue._queue_lock:
            assert restart_retention.recover_aborted_update(tmp_path, workers.RUNNING, workers.PENDING)
    else:
        assert queue.persist_queue_snapshot(reason="main_loop") is True
        saved = json.loads(queue.QUEUE_SNAPSHOT_PATH.read_bytes())
        [leaf] = [row["task"] for lane in ("pending", "running") for row in saved[lane] if row["id"] == "C"]
        assert PROGRESS_ANCESTORS_FIELD not in leaf
        workers.RUNNING.clear()
        workers.PENDING.clear()
        assert queue.restore_pending_from_snapshot() == 5

    restored = {task["id"]: task for task in workers.PENDING}
    bus = ObservedEventQueue()
    endpoints = {tid: log_addressing.task_event_queue(bus, restored[tid]) for tid in ("B", "C", "sibling")}

    def step(tid, text):
        task = restored[tid]
        endpoints[tid].put({"type": "send_message", "is_progress": True, "task_id": tid, "text": text,
                            "chat_id": task["chat_id"], "progress_meta": {
                                "parent_task_id": task["parent_task_id"], "root_task_id": task["root_task_id"]}})

    step("sibling", "same root and chat, different subtree")
    step("B", "middle step")
    step("C", "early leaf step")
    bus.put({"type": barrier, "task_id": "A", "chat_id": 0, "text": "delivery from A"})
    step("C", "late leaf step")
    assert [event["text"] for event, *_ in bus.drain(3)] == ["middle step", "early leaf step", "delivery from A"]
    assert [event["text"] for event, *_ in bus.drain(2)] == ["same root and chat, different subtree", "late leaf step"]
    assert restored["C"]["parent_task_id"] == "B" and restored["C"]["root_task_id"] == "R"
    if return_path == "pending-leaf":
        assert restored["B"][PROGRESS_ANCESTORS_FIELD] == ["A", "R"]
    if return_path != "aborted-update":
        assert budget_hold_fact(restored["C"])["reason"] == HOLD_SAVED_WORK


def test_panic_holds_and_a_stop_or_an_earlier_hold_is_never_lifted(tmp_path, monkeypatch):
    from ouroboros.cancel_intents import request_cancel
    from supervisor.events_budget import HOLD_OWNER_RESTART, hold_budget_row

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _working_run(tmp_path, workers, "saved-root")
    _working_run(tmp_path, workers, "stopped-root")
    request_cancel(tmp_path, "stopped-root", reason="owner stop", source="owner", requested_by="owner")
    write_task_result(tmp_path, "held-before", STATUS_SCHEDULED, chat_id=0)
    held = _queued("held-before", root_task_id="held-before")
    hold_budget_row(held, reason=HOLD_OWNER_RESTART, result_root=tmp_path)
    workers.PENDING.append(held)
    queue.persist_queue_snapshot(reason="main_loop")
    (tmp_path / "state" / "panic_stop.flag").write_text("panic", encoding="utf-8")
    workers.RUNNING.clear()
    workers.PENDING[:] = []
    queue.restore_pending_from_snapshot()
    rows = {row["id"]: row for row in workers.PENDING}
    assert budget_hold_fact(rows["saved-root"])["door"] == "panic"
    assert "stopped-root" not in rows, "Stop wins over saved work"
    assert budget_hold_fact(rows["held-before"])["reason"] == HOLD_OWNER_RESTART


def test_an_owner_restart_returns_its_named_work_instead_of_cancelling_it(tmp_path, monkeypatch):
    from ouroboros import server_restart
    from ouroboros.cancel_intents import has_active_intent

    # This fixture owns one restart generation; do not leak its notice facts
    # into later tests that replace the stop owner with an inert callback.
    monkeypatch.setattr(server_restart, "_LAST_RETURNING", set())
    monkeypatch.setattr(server_restart, "_LAST_RETURN_TX", {"id": ""})
    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _working_run(tmp_path, workers, "saved-root")
    _plain_run(tmp_path, workers, "unsaved")
    from tests._work_stop_helpers import live_restart
    transaction = live_restart(tmp_path, monkeypatch)
    monkeypatch.setattr(server_restart, "_LAST_RETURN_TX", {"id": transaction["transaction_id"]})
    monkeypatch.setattr(server_restart, "DATA_DIR", tmp_path)
    monkeypatch.setattr(server_restart, "_stop_owned_daemon", lambda *_a, **_k: None)
    monkeypatch.setattr("ouroboros.delegate_custody.reconcile_orphaned_runs", lambda *_a, **_k: None)
    monkeypatch.setattr("ouroboros.owned_shutdown.stop_owned_work", lambda *_a, **_k: None)
    ctx = type("Ctx", (), {"RUNNING": workers.RUNNING, "PENDING": workers.PENDING,
                           "kill_workers": staticmethod(workers.kill_workers)})()
    stopped = server_restart._stop_owned_work(ctx)
    assert stopped == ["unsaved"] and server_restart._LAST_RETURNING == {"saved-root"}
    assert has_active_intent(tmp_path, "unsaved", strict=True)
    assert not has_active_intent(tmp_path, "saved-root", strict=True)
    assert "saved-root" in workers.RUNNING, "kept for the next boot, never terminalized"
    assert load_task_result(tmp_path, "saved-root")["status"] == STATUS_RUNNING


def test_a_warm_owner_pause_park_becomes_the_exact_cold_pause_its_tree_resumes(tmp_path, monkeypatch):
    from ouroboros import budget_pause, owner_pause
    from ouroboros.owner_wait import checkpoint_owner_wait, set_owner_wait

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    write_task_result(tmp_path, "root", STATUS_RUNNING, chat_id=0)
    fence, _ = owner_pause.install_fence(tmp_path, "root", request_id="pause")
    ctx, limit = _loop_ctx(tmp_path, "root")
    wait = checkpoint_owner_wait(ctx, limit.messages, {}, {}, 4, [], set(),
                                 pause={"fence_id": fence["fence_id"], "generation": 1, "root_task_id": "root",
                                        "detached_reviews": [], "external_runs": {"runs": [], "custody_read": "ok"}})
    set_owner_wait(tmp_path, "root", {**wait, "state": "waiting"})
    workers.RUNNING["root"] = {"task": {"id": "root", "type": "task", "chat_id": 0, "root_task_id": "root"},
                               "worker_id": 0, "attempt": 1}
    workers.kill_workers(force=True, terminal_status="cancelled", result_reason="Server shutdown.",
                         stop_source="server_shutdown", retain_saved_work=True)
    row = budget_pause.budget_pause_row(tmp_path, "root")
    assert row["reason"] == "owner" and row["rail"] == "owner_pause" and row["state"] == "paused"
    assert row["owner_fence_id"] == fence["fence_id"] and row["settlement"] == "settled"
    assert load_task_result(tmp_path, "root")["owner_wait"]["state"] == "retained"
    parked = next(task for task in workers.PENDING if task["id"] == "root")
    assert parked["_budget_pause"]["reason"] == "owner"


class _Proc:
    def __init__(self, pid):
        self.pid, self.alive = pid, True

    def is_alive(self):
        return self.alive

    def join(self, timeout=None):
        pass


def test_a_managed_update_window_never_times_out_the_saved_work_it_returns(tmp_path, monkeypatch):
    """``kill_workers_for_update`` returns mid-process: apply, smoke or the assisted
    resolver keep the tick running until the restart. A kept row has no live attempt,
    on a vacant slot or one the resolver reuses, so the timeout rail never asks it to
    finalize, reaps or retries it; live work keeps idle and deadline, and a Stop is
    never kept. The acknowledged update then returns both under their own ids."""
    import datetime
    import queue as stdqueue
    from types import SimpleNamespace

    from ouroboros.cancel_intents import request_cancel
    from ouroboros.owner_mailbox import _mailbox_path, mailbox_lines
    from supervisor import queue_timeouts, worker_pool_lifecycle
    from supervisor.restart_retention import RETAINED_FOR_BOOT, prepare_restart_returns

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    procs, reaps, clock = {}, stdqueue.Queue(), [time.time()]
    t0 = clock[0]
    monkeypatch.setattr(workers, "_WORKER_POOL_DISABLED_REASON", "")
    for module in (workers, worker_pool_lifecycle):
        monkeypatch.setattr(module, "kill_worker_tree", lambda pid, **_k: setattr(procs[pid], "alive", False))
    monkeypatch.setattr(workers, "respawn_worker", lambda *_a, **_k: None)
    monkeypatch.setattr(queue, "_reap_queue", reaps)
    monkeypatch.setattr(queue, "_ensure_reaper_started", lambda: None)
    monkeypatch.setattr(queue, "FINALIZATION_GRACE_SEC", 120)
    monkeypatch.setattr(queue, "get_task_idle_timeout_sec", lambda: 1920)  # the window this timeline was written for
    monkeypatch.setattr(queue_timeouts, "time", SimpleNamespace(time=lambda: clock[0]))

    def run(task_id, wid, *, progress_at, **task):
        if task_id not in workers.RUNNING:
            write_task_result(tmp_path, task_id, STATUS_RUNNING, chat_id=0)
            workers.RUNNING[task_id] = {"task": {"id": task_id, "type": "task", "chat_id": 0,
                                                 "root_task_id": task_id, **task}, "worker_id": wid, "attempt": 1}
        procs[60000 + wid] = _Proc(60000 + wid)
        workers.WORKERS[wid] = workers.Worker(wid, procs[60000 + wid], stdqueue.Queue(), busy_task_id=task_id)
        workers.RUNNING[task_id].update(started_at=t0 - 1500, last_progress_at=progress_at, last_heartbeat_at=t0)

    def controls(task_id):
        path = _mailbox_path(tmp_path, task_id)
        return [json.loads(line).get("kind") for line in mailbox_lines(path.read_text(encoding="utf-8"))] if path.exists() else []

    for task_id in ("saved-a", "saved-b", "stopped"):  # slots 0, 1, 2; 25 min into a long tool call
        _working_run(tmp_path, workers, task_id)
        run(task_id, workers.RUNNING[task_id]["worker_id"], progress_at=t0 - 1500)
    request_cancel(tmp_path, "stopped", reason="owner stop", source="owner", requested_by="owner")
    prepare_restart_returns(tmp_path, workers.RUNNING, list(workers.PENDING), transaction_id="tx-update")
    assert workers.kill_workers_for_update(result_reason="Managed update.", terminal_status="interrupted") == []
    assert {task_id: meta.get(RETAINED_FOR_BOOT) for task_id, meta in workers.RUNNING.items()} == {
        "saved-a": True, "saved-b": True}, "a Stop is never kept"
    assert not workers.WORKERS

    # The assisted resolver reuses slot 0; another live run has an explicit deadline.
    run("resolver", 0, progress_at=t0 - 1500)
    deadline = datetime.datetime.fromtimestamp(t0 + 600, datetime.timezone.utc).isoformat()
    run("deadline-run", 3, progress_at=t0, deadline_at=deadline)
    asked, reaped = {}, []
    for step in range(9):  # apply, smoke and resolver review well past idle window + grace
        clock[0] = t0 + 300 * step
        queue.enforce_task_timeouts()
        for task_id, meta in workers.RUNNING.items():
            if meta.get("finalization_reason") and task_id not in asked:
                asked[task_id] = (meta["finalization_reason"], controls(task_id))
        while not reaps.empty():
            job = reaps.get_nowait()
            reaped.append(job["task_id"])
            queue._reap_timed_out_task(job)

    assert asked == {"deadline-run": ("deadline", ["finalize_now"])}
    assert reaped == ["deadline-run"]
    assert workers.RUNNING["resolver"]["silence_attention"]["state"] == "pending_attention"
    assert load_task_result(tmp_path, "deadline-run")["reason_code"] == "deadline"
    for task_id in ("saved-a", "saved-b"):
        assert workers.RUNNING[task_id].get("finalization_requested_at") is None
        assert load_task_result(tmp_path, task_id)["status"] == STATUS_RUNNING
        assert "finalize_now" not in controls(task_id), "nothing tells the returned attempt to finish"

    _ack(tmp_path, "tx-update")
    queue.persist_queue_snapshot(reason="main_loop")  # the last tick before the update's restart
    workers.PENDING[:] = []
    workers.RUNNING.clear()
    workers.WORKERS.clear()
    queue.restore_pending_from_snapshot()
    rows = {row["id"]: row for row in workers.PENDING}
    for task_id in ("saved-a", "saved-b"):
        assert budget_hold_fact(rows[task_id]) is None and rows[task_id]["_attempt"] == 2
        assert rows[task_id]["_working_recovery"]["cause"] == "restart"


_SAVED_QUEUE_TIMES = {"ordinary": "2026-09-29T08:00:00+00:00", "held": "2026-10-05T09:30:00+00:00",
                      "saved-run": "2026-10-11T11:15:28.500000+00:00", "nested": "2026-10-11T02:44:00+00:00"}


def test_a_stop_keeps_each_saved_queue_time_through_restore_and_its_readers(tmp_path, monkeypatch):
    """#1805: the snapshot keeps ``queued_at`` on its outer row and restore carries it back
    on every return path (ordinary, Project-held, saved running work), across a second
    restore too; a row that kept none stays unknown, and only a new task is stamped now."""
    import datetime

    from ouroboros import server_routing_context as routing
    from ouroboros.gateway.state import _chat_activities_snapshot_safe
    from tests.test_project_routing_v664 import _ctx

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _working_run(tmp_path, workers, "saved-run")
    workers.RUNNING["saved-run"]["task"]["queued_at"] = _SAVED_QUEUE_TIMES["saved-run"]
    for task_id in ("ordinary", "held", "nested", "legacy"):
        write_task_result(tmp_path, task_id, STATUS_SCHEDULED, chat_id=0)
    workers.PENDING += [
        _queued("ordinary", root_task_id="ordinary", queued_at=_SAVED_QUEUE_TIMES["ordinary"]),
        _queued("held", root_task_id="held", queued_at=_SAVED_QUEUE_TIMES["held"], _project_admission_restore_hold={
            "reason": "project_routing_fence_lookup_failed", "detail": "verify the Project first"}),
        _queued("nested", root_task_id="nested", queued_at=_SAVED_QUEUE_TIMES["nested"]),
        _queued("legacy", root_task_id="legacy", queued_at=_SAVED_QUEUE_TIMES["ordinary"]),
    ]
    workers.kill_workers(force=True, terminal_status="cancelled", result_reason="Server shutdown.",
                         stop_source="server_shutdown", retain_saved_work=True)
    snap = json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    saved = {row["id"]: row for row in snap["pending"]}
    assert saved["ordinary"]["queued_at"] == _SAVED_QUEUE_TIMES["ordinary"], "serialized on the outer row"
    # An older writer kept the time only inside its task; another row kept it nowhere.
    saved["nested"].pop("queued_at")
    saved["nested"]["task"]["queued_at"] = _SAVED_QUEUE_TIMES["nested"]
    saved["legacy"].pop("queued_at")
    saved["legacy"]["task"].pop("queued_at", None)
    queue.QUEUE_SNAPSHOT_PATH.write_text(json.dumps(snap), encoding="utf-8")
    workers.PENDING[:] = []
    workers.RUNNING.clear()
    queue.restore_pending_from_snapshot()

    expected = {**{key: value for key, value in _SAVED_QUEUE_TIMES.items()}, "legacy": None}
    rows = {row["id"]: row for row in workers.PENDING}
    assert {task_id: rows[task_id]["queued_at"] for task_id in expected} == expected
    assert rows["held"]["_project_admission_restore_hold"] and rows["saved-run"]["_working_recovery"]

    def epoch(value):
        return datetime.datetime.fromisoformat(value).timestamp() if value else 0.0

    census = {row["activity_id"]: row["started_at"] for row in _chat_activities_snapshot_safe(tmp_path, direct_turns=[])}
    assert {task_id: census[task_id] for task_id in expected} == {
        task_id: epoch(value) for task_id, value in expected.items()}, "an unknown age is never this boot's"
    roots = {row["task_id"]: row["started_at"] for row in routing.addressable_roots(
        _ctx(tmp_path, pending=list(workers.PENDING))).rows()}
    assert {task_id: roots[task_id] for task_id in expected} == expected

    workers.PENDING.clear()  # the restore published its own snapshot; a second crash reads it back
    queue.restore_pending_from_snapshot()
    assert {row["id"]: row["queued_at"] for row in workers.PENDING} == expected

    before = datetime.datetime.now(datetime.timezone.utc)
    write_task_result(tmp_path, "new", STATUS_SCHEDULED, chat_id=0)
    fresh = queue.enqueue_task(_queued("new", root_task_id="new", queued_at=_SAVED_QUEUE_TIMES["ordinary"]))
    assert datetime.datetime.fromisoformat(fresh["queued_at"]) >= before, "a new admission is stamped now"


@pytest.mark.parametrize(("outer", "nested", "expected"), [
    ({"queued_at": "2026-10-01T00:00:00+00:00"}, "2026-01-01T00:00:00+00:00", "2026-10-01T00:00:00+00:00"),
    ({"queued_at": None}, "2026-01-01T00:00:00+00:00", None),
    ({}, "2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00"),
    ({}, None, None),
    ({"queued_at": True}, None, None),
    ({"queued_at": float("nan")}, None, None),
    ({"queued_at": float("inf")}, None, None),
    ({"queued_at": 0}, None, None),
    ({"queued_at": ""}, "2026-01-01T00:00:00+00:00", None),
    ({"queued_at": ["2026-10-01"]}, None, None),
], ids=["outer", "explicit-null", "nested-fallback", "absent", "bool", "nan", "inf",
        "zero", "blank", "not-a-time"])
def test_the_saved_row_decoder_reads_the_outer_queue_time_first(outer, nested, expected):
    """The outer value decides; only its absence falls back to a nested copy; nothing is guessed."""
    from supervisor.queue_snapshot import _saved_pending_task
    from supervisor.task_admission import restore_terminalization_retry

    task = {"id": "t", **({"queued_at": nested} if nested else {})}
    decoded = _saved_pending_task({"id": "t", **outer, "task": task})
    assert decoded["queued_at"] == expected and task.get("queued_at") == nested
    pending: list = []
    retry = restore_terminalization_retry({**decoded, "_terminalization_retry": {"status": "cancelled"}},
                                          pending=pending, running={}, queue_seq_counter_ref={"value": 0},
                                          sort_pending=lambda: None)
    assert retry["queued_at"] == expected, "a shutdown-custody row keeps the saved time or its unknown"


# R1 #1805 (``direct_pause.retain_direct_hold`` stamping a numeric ``queued_at`` on a failed inline park's
# hold) is retired with the in-process park: a direct turn is a conversation-lane RUNNING row whose pause
# the supervisor parks like any carried task's, so no hold of that kind is minted here any more.


def _schedule_born(root, workers, task_id):
    """A running work a schedule started: its row and its receipt say the occurrence was handed to a worker."""
    occurrence = {"schedule_id": "daily-review", "token": "occ-1", "dispatch": "possible"}
    task = workers.RUNNING[task_id]["task"]
    task.update(metadata={"schedule_occurrence": occurrence}, admitted_dispatch="possible")
    write_task_result(root, task_id, STATUS_RUNNING, chat_id=0, admitted_dispatch="possible", schedule_admission={
        "token": "occ-1", "schedule_id": "daily-review", "dispatch": "possible", "task": {"id": task_id}})


@pytest.mark.parametrize("case, failures", [
    ("unlaunched", 0), ("unlaunched", 1), ("unlaunched", 2),
    ("already-launched", 0), ("already-launched", 1),
    ("foreign-receipt", 0), ("foreign-receipt", 1),
])
def test_a_named_schedule_born_continuation_returns_by_itself(tmp_path, monkeypatch, case, failures):
    """#3192: once a scheduled work ran, its receipt says ``possible``; that is no evidence against returning the saved
    step an acknowledged restart named, so it returns and is sent once, from its saved step. The other direction: a
    named continuation whose next attempt is already recorded as launched, or whose receipt is not its own, is held,
    never sent again. An unreadable receipt does not decide that work's return."""
    import queue as stdqueue

    from ouroboros import delegate_recovery as dr, task_results
    from ouroboros.store import StoreBusy
    from supervisor import queue_snapshot, schedule_occurrence
    from supervisor.restart_retention import prepare_restart_returns
    from supervisor.schedule_occurrence import restore_verdict
    from tests.test_owner_wait_restart import InertProcess

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _working_run(tmp_path, workers, "digest")
    _schedule_born(tmp_path, workers, "digest")
    assert prepare_restart_returns(tmp_path, workers.RUNNING, workers.PENDING, transaction_id="tx-update") == {"digest"}
    _ack(tmp_path, "tx-update")
    if case == "already-launched":  # a launcher stamped the successor's attempt before the stop's restore read it
        write_task_result(tmp_path, "digest", STATUS_RUNNING, chat_id=0, admitted_dispatch_attempt=2)
    if case == "foreign-receipt":  # the receipt names another occurrence: the run's provenance is unknown
        write_task_result(tmp_path, "digest", STATUS_RUNNING, chat_id=0, schedule_admission={
            "token": "occ-other", "schedule_id": "daily-review", "dispatch": "possible", "task": {"id": "digest"}})

    restore, read_receipt = queue.restore_pending_from_snapshot, schedule_occurrence._restore_reading
    original_read, faults, waits = task_results.load_task_result, [], []

    def read(root, task_id, **kwargs):
        if task_id == "digest" and len(faults) < failures:
            assert kwargs["strict"] and not queue._queue_lock._is_owned()
            faults.append(task_id)
            raise StoreBusy("fixture: selected schedule receipt is temporarily unreadable")
        return original_read(root, task_id, **kwargs)

    def read_with_gap(task, *args, **kwargs):
        with monkeypatch.context() as gap:
            gap.setattr(task_results, "load_task_result", read)
            return read_receipt(task, *args, **kwargs)

    def boot():
        if not failures:
            return restore()
        before = queue.QUEUE_SNAPSHOT_PATH.read_bytes()
        monkeypatch.setenv(dr._RECEIVER_ENV, "")
        monkeypatch.delenv(dr.PLANNED_RESTART_TRANSACTION_ENV, raising=False)
        dr.receive_restart_return(tmp_path)
        receipt = dr._read_restart_transaction(tmp_path, "tx-update")

        def waiting(code, _detail):
            assert not queue._queue_lock._is_owned()
            waits.append(code)
            return True

        with monkeypatch.context() as gap:
            gap.setattr(schedule_occurrence, "_restore_reading", read_with_gap)
            if failures == 1:
                return restore(waiting=waiting)
            with pytest.raises(RuntimeError, match="saved about one work .digest. could not be read"):
                restore(waiting=waiting)
        assert not workers.PENDING and not workers.RUNNING
        assert queue_snapshot.saved_queue_undecided() and queue.QUEUE_SNAPSHOT_PATH.read_bytes() == before
        assert dr._read_restart_transaction(tmp_path, "tx-update") == receipt

    with monkeypatch.context() as seam:
        seam.setattr(queue, "restore_pending_from_snapshot", boot)
        _stop_and_boot(queue, workers)
    assert faults == ["digest"] * failures
    if failures:
        assert waits.count("saved_work") == 1
    if failures == 2:
        return  # a failed application is not replayed within this waiting generation
    [row] = workers.PENDING
    assert restore_verdict(row) != "replay", "the schedule's receipt still says the work ran"
    commands = stdqueue.Queue()
    workers.WORKERS[0] = affirm_ready(workers.Worker(0, InertProcess(), commands))
    monkeypatch.setattr(workers, "repo_writer_task_allowed", lambda _task: True)
    workers.assign_tasks()
    if case != "unlaunched":
        assert commands.empty() and not workers.RUNNING
        held = continuation_refusal(row) or budget_hold_fact(row)
        assert held["reason"] == "dispatch_outcome_unknown", held
        assert held["refusal_basis"] == ("dispatch_unconfirmed" if case == "already-launched" else
                                         "schedule_receipt_unverified")
        return
    assert budget_hold_fact(row) is None
    sent = commands.get_nowait()
    assert (sent["id"], sent["_attempt"], sent["_working_recovery"]["cause"]) == ("digest", 2, "restart")
    assert commands.empty() and set(workers.RUNNING) == {"digest"} and not workers.PENDING


@pytest.mark.parametrize("proof", ["unlaunched", "launched", "unreadable"])
def test_the_continuation_proof_is_the_saved_steps_unlaunched_attempt(monkeypatch, caplog, proof):
    """The proof a door names a queued continuation by and a named one returns past a schedule's ``possible`` by
    (#3192): its saved step's next attempt never launched. A launched attempt or a read that fails proves nothing."""
    from supervisor import task_admission
    from supervisor.restart_retention import continues_saved_step

    def refusal(_task, _root):
        if proof == "unreadable":
            raise OSError("result unreadable")
        return "" if proof == "unlaunched" else "dispatch_unconfirmed"

    monkeypatch.setattr(task_admission, "working_resume_refusal", refusal)
    assert continues_saved_step({"id": "digest", "_working_recovery": {}}, "/drive") is (proof == "unlaunched")
    assert ("could not be proven" in caplog.text) is (proof == "unreadable")
    assert continues_saved_step({"id": "digest"}, "/drive") is False  # no saved step: nothing to continue


def test_a_late_naming_that_fails_names_nothing_and_does_not_raise(monkeypatch, caplog):
    """The late step runs inside a door's stop: a failure is logged and leaves the door's own names to the next boot,
    never an exception into the door (an update would take it for its own abort)."""
    from types import SimpleNamespace

    from supervisor import restart_retention

    def unreadable(_root):
        raise OSError("restart transaction unreadable")
    monkeypatch.setattr(restart_retention, "_txn", lambda: SimpleNamespace(active_restart_transaction=unreadable))
    assert restart_retention.name_late_returns("/drive", "tx-update") == set()
    assert "Naming late work into restart tx-update did not finish" in caplog.text


@pytest.mark.parametrize("door_named", [True, False], ids=["named-at-the-stop", "not-named"])
def test_work_that_arrived_after_the_returns_were_named_returns_with_them(tmp_path, monkeypatch, door_named):
    """#3192, 13.11: an update named its returns, then a running parent started a helper before the stop reached
    its workers. Named into the same transaction once the workers are down (``name_late_returns``), a saved running
    helper and a queued one return by themselves beside their parent; the earlier names stay. Not named (another
    door's transaction is no authority), they are held for Resume as before."""
    from ouroboros import delegate_recovery
    from supervisor.restart_retention import name_late_returns, prepare_restart_returns

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _working_run(tmp_path, workers, "parent")
    assert prepare_restart_returns(tmp_path, workers.RUNNING, workers.PENDING, transaction_id="tx-update") == {"parent"}
    _working_run(tmp_path, workers, "late-run", parent="parent")
    write_task_result(tmp_path, "late-queued", STATUS_SCHEDULED, chat_id=0)
    workers.PENDING.append(_queued("late-queued", root_task_id="parent", parent_task_id="parent"))
    workers.kill_workers(force=True, terminal_status="cancelled", result_reason="Server update.",
                         stop_source="server_shutdown", retain_saved_work=True, preserve_pending=True)
    named = name_late_returns(tmp_path, "tx-update" if door_named else "another-door")
    transaction = delegate_recovery._read_restart_transaction(tmp_path, "tx-update")
    late = {"late-run", "late-queued"}
    assert named == ({"late-run"} if door_named else set())
    assert (set(transaction["return_ids"]), set(transaction["queue_ids"])) == (
        ({"parent", "late-run"}, {"late-queued"}) if door_named else ({"parent"}, set()))
    _ack(tmp_path, "tx-update")
    assert name_late_returns(tmp_path, "tx-update") == set(), "an acknowledged transaction is never extended"

    workers.PENDING[:] = []
    workers.RUNNING.clear()
    queue.restore_pending_from_snapshot()
    rows = {row["id"]: row for row in workers.PENDING}
    assert set(rows) == {"parent"} | late and budget_hold_fact(rows["parent"]) is None
    for task_id in late:
        hold = budget_hold_fact(rows[task_id])
        assert (hold is None) if door_named else hold["reason"] == HOLD_SAVED_WORK, (task_id, hold)


@pytest.mark.parametrize("before", ["restart", "quit_and_resume", "a_crash_and_a_restart"])
def test_a_work_that_came_back_still_has_its_one_crash_retry(tmp_path, monkeypatch, before):
    """A return raises the attempt, and no process has died: the first crash after it goes on from the saved state. The
    second crash ends the work, also when a Restart stood between the two and the retry was still waiting in the queue."""
    import queue as stdqueue

    from supervisor import task_reaper, worker_health
    from supervisor.restart_retention import prepare_restart_returns
    from tests._worker_recovery_helpers import _make_worker
    from tests.test_owner_wait_restart import InertProcess

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    jobs = stdqueue.Queue()
    for owner, name, value in (
            (task_reaper, "reap_queue", jobs), (queue, "_reap_queue", jobs), (queue, "_ensure_reaper_started", lambda: None),
            (workers, "respawn_worker", lambda *_a, **_k: None), (workers, "send_with_budget", lambda *_a, **_k: None),
            (workers, "_LAST_SPAWN_TIME", 0), (workers, "QUEUE_MAX_RETRIES", 1),
            (workers, "_reconcile_confirmed_dead_review_owner", lambda *_a: None),
            (workers, "reconstruct_task_cost", lambda *_a, **_k: {}), (workers, "repo_writer_task_allowed", lambda _task: True),
            (state, "budget_remaining", lambda *_a, **_k: 5.0)):
        monkeypatch.setattr(owner, name, value)

    def crashes():
        wid = int(workers.RUNNING["long"]["worker_id"])
        workers.WORKERS[wid] = _make_worker(wid=wid, busy_task_id="long", exitcode=-9)
        workers.ensure_workers_healthy()
        worker_health.recover_confirmed_dead_worker(jobs.get_nowait())

    def comes_back(by):
        if by == "restart":
            prepare_restart_returns(tmp_path, workers.RUNNING, workers.PENDING, transaction_id="tx-1")
            _ack(tmp_path, "tx-1")
        _stop_and_boot(queue, workers)
        if by == "quit":
            assert queue.resume_budget_paused_task("long")["ok"]

    def goes_on():
        workers.WORKERS.clear()
        workers.WORKERS[0] = affirm_ready(workers.Worker(0, InertProcess(), stdqueue.Queue()))
        workers.assign_tasks()
        launched = workers.RUNNING["long"]["task"]
        ctx, limit = _loop_ctx(tmp_path, "long", attempt=launched["_attempt"])
        assert wc.load_recovery(ctx, launched["_working_recovery"])
        wc.consume_recovery(ctx, launched["_working_recovery"])
        wc.save_round(limit, "pre_effect")

    _working_run(tmp_path, workers, "long")
    if before == "a_crash_and_a_restart":
        crashes()
        comes_back("restart")
    else:
        comes_back("restart" if before == "restart" else "quit")
        goes_on()
        crashes()
    assert [row["id"] for row in workers.PENDING] == ["long"], load_task_result(tmp_path, "long")
    goes_on()
    crashes()
    ended = load_task_result(tmp_path, "long")
    assert (ended["status"], ended["reason_code"]) == ("failed", "worker_crash_retry_exhausted") and not workers.PENDING
    assert "after 2 crash(es)" in ended["result"]
