"""Exact mid-run budget pause, supervisor side (#1196): the park of the SAME
task id, its completion after a worker death, the owner-granted Resume and
its revocation, the loop-side consumption of a grant and the Q10 planning
threshold refresh. The loop-side pause and HOLD tests are in
``test_budget_pause_exact``; the shared fixtures live in
``tests._budget_pause_exact_helpers``.
"""

from __future__ import annotations

import datetime as dt
import json
import pathlib
import time
from types import SimpleNamespace

import pytest

from tests._budget_pause_exact_helpers import (
    _charge_elsewhere, _daily_wake_pause, _install_queue, _loop_ctx, _observe_allowance_reads, _parked, _pause,
    _running_row, _supervisor_ctx, _wake_http_app,
)
from tests.worker_pool_support import affirm_ready


# --------------------------------------------------------------------------- supervisor: park

@pytest.mark.parametrize("reason,rail,code,stale_hold", [
    ("budget", "global_exhausted", "budget_paused", False), ("owner", "owner_pause", "owner_paused", False),
    ("sleep", "model_sleep", "model_sleeping", False),
    pytest.param("budget", "global_exhausted", "budget_paused", True, id="stale-restart-card"),
])
def test_exact_pause_event_parks_same_task_id_and_confirms_row(tmp_path, monkeypatch, reason, rail, code, stale_hold):
    from ouroboros import budget_pause
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor.events import _handle_budget_pause

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    ctx, _limit, pause = _pause(tmp_path, monkeypatch, scope="root")
    pause.update(reason=reason, rail=rail)
    budget_pause.set_budget_pause(tmp_path, ctx.task_id, pause, expected_pause_id=pause["pause_id"])
    budget_pause.end_dispatch_fence(ctx.task_id)
    task = {"id": ctx.task_id, "type": "task", "chat_id": 3, "root_task_id": ctx.task_id, "_attempt": 1}
    worker = SimpleNamespace(busy_task_id=ctx.task_id)
    workers.RUNNING[ctx.task_id] = {"task": task, "worker_id": 0, "attempt": 1}
    workers.WORKERS[0] = worker
    persisted, pushed = [], []
    sctx = _supervisor_ctx(tmp_path, workers, queue, persisted, pushed)
    if stale_hold:
        # The running result still displays the previous hold; the task is no longer held.
        write_task_result(tmp_path, ctx.task_id, "running",
                          resource_limit={"status": "budget_hold", "reason": "owner_restart"})

    event = budget_pause.pause_event(task, pause)
    assert event["resource_limit"]["exact_continuation"] is True
    _handle_budget_pause({**event, "worker_id": 0}, sctx)

    assert workers.RUNNING == {} and worker.busy_task_id is None
    marker = workers.PENDING[0]["_budget_pause"]
    assert marker["exact_continuation"] is True and marker["checkpoint"]["pause_id"] == pause["pause_id"]
    assert marker["fence_id"] and queue.BUDGET_ROOT_FENCES[ctx.task_id]["status"] == "paused"
    assert budget_pause.budget_pause_row(tmp_path, ctx.task_id)["state"] == budget_pause.STATE_PAUSED
    assert persisted == ["budget_pause_exact_continuation"]
    assert pushed[0]["type"] == "budget_scope_paused" and pushed[0]["pause_id"] == pause["pause_id"]
    assert "checkpoint" not in pushed[0]
    assert not {"owner_visible", "toast_once"}.intersection(pushed[0])
    result = load_task_result(tmp_path, ctx.task_id)
    assert result["reason_code"] == code
    assert result["status"] == "scheduled" and result["cost_final"] is False
    assert result["resource_limit"] == marker and pushed[0].get("status") != "budget_hold"
    if reason == "sleep":
        assert pushed[0]["pause_reason"] == "sleep" and pushed[0]["rail"] == "model_sleep"
        assert "sleeping" in result["result"] and "selected wake condition" in result["result"]
        assert "budget" not in result["result"] and "explicit Resume" not in result["result"]
    else:
        assert "an explicit Resume continues the same task" in result["result"]
        assert ("(budget)" if reason == "budget" else "(Pause)") in result["result"]
    # The queue predicate already reads the marker: no false "queued".
    from supervisor.queue_transitions import budget_pause_fact

    assert budget_pause_fact(workers.PENDING[0])["exact_continuation"] is True


def test_late_park_confirmation_never_regresses_a_live_grant(tmp_path, monkeypatch):
    """F1: the park confirmation is a compare-and-set on the pause AND its state.

    The park's row reading is taken before the queue transition; a writer that
    moved the row on in between (an owner Resume granting it) must not be
    overwritten by a late ``paused`` carrying the stale grant-less row, and the
    owner-facing projection must not be rewritten to say paused either. The
    supervisor publishes the anomaly as itself instead of a false pause.
    """
    from ouroboros import budget_pause
    from ouroboros.task_results import load_task_result
    from ouroboros.utils import iter_jsonl_objects, set_log_sink
    from supervisor.events import _handle_budget_pause, make_server_log_sink

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    ctx, _limit, pause = _pause(tmp_path, monkeypatch, task_id="late-1")
    budget_pause.end_dispatch_fence("late-1")
    task = {"id": "late-1", "type": "task", "chat_id": 0, "root_task_id": "late-1", "_attempt": 1}
    workers.RUNNING["late-1"] = {"task": task, "worker_id": 0, "attempt": 1}
    workers.WORKERS[0] = SimpleNamespace(busy_task_id="late-1")
    row = budget_pause.budget_pause_row(tmp_path, "late-1")
    grant = {"grant_id": "g-live", "single_use": True, "generation": 1}
    persisted, pushed = [], []
    sctx = _supervisor_ctx(tmp_path, workers, queue, persisted, pushed)

    def _snapshot_then_grant(reason=""):
        # A writer this queue lock does not cover moves the row on mid-park.
        budget_pause.set_budget_pause(
            tmp_path, "late-1", {**row, "state": budget_pause.STATE_RESUME_GRANTED,
                                 "grant": grant, "resume_generation": 1},
            expected_pause_id=str(row["pause_id"]))
        persisted.append(reason)
        return True

    sctx.persist_queue_snapshot = _snapshot_then_grant
    set_log_sink(make_server_log_sink(sctx.bridge, tmp_path, running=workers.RUNNING))
    try:
        _handle_budget_pause({**budget_pause.pause_event(task, pause), "worker_id": 0}, sctx)
    finally:
        set_log_sink(None)

    # The park itself still happened: the SAME task id is parked, never dropped.
    assert workers.RUNNING == {} and workers.PENDING[0]["id"] == "late-1"
    after = budget_pause.budget_pause_row(tmp_path, "late-1")
    assert after["state"] == budget_pause.STATE_RESUME_GRANTED
    assert after["grant"]["grant_id"] == "g-live"  # the live grant is intact
    assert "paused_confirmed_at" not in after
    (frame,) = [event for event in pushed if event["type"] == "budget_pause_park_superseded"]
    assert not {"owner_visible", "toast_once"}.intersection(frame)
    assert frame["park_state"] == budget_pause.STATE_RESUME_GRANTED
    assert [event for event in iter_jsonl_objects(tmp_path / "logs" / "events.jsonl")
            if event.get("type") == frame["type"]] == [frame]
    # The owner-facing status projection belongs to the newer writer, not to us.
    assert load_task_result(tmp_path, "late-1", strict=True).get("reason_code") != "budget_paused"


def test_exact_pause_event_without_durable_row_is_refused(tmp_path, monkeypatch):
    from supervisor.events import _handle_budget_pause

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _running_row(tmp_path, "ghost")
    workers.RUNNING["ghost"] = {"task": {"id": "ghost", "type": "task"}, "worker_id": 0, "attempt": 1}
    sctx = _supervisor_ctx(tmp_path, workers, queue, [], [])
    with pytest.raises(ValueError):
        _handle_budget_pause({"type": "budget_pause", "task_id": "ghost", "worker_id": 0,
                              "resource_limit": {"exact_continuation": True,
                                                 "checkpoint": {"pause_id": "nope"}}}, sctx)
    assert "ghost" in workers.RUNNING  # nothing moved without a record


def test_a_pause_leaves_the_slot_of_a_worker_that_died_after_it_to_the_reaper(tmp_path, monkeypatch):
    """The process ended right after it sent its pause, and the health look reserved its slot first. Let go here as well,
    the slot had no owner left: the reaper's job knows it by its task, and nobody replaced the process."""
    from ouroboros import budget_pause
    from supervisor import worker_health
    from supervisor.events import _handle_budget_pause

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    ctx, _limit, pause = _pause(tmp_path, monkeypatch, scope="root")
    budget_pause.end_dispatch_fence(ctx.task_id)
    task = {"id": ctx.task_id, "type": "task", "chat_id": 3, "root_task_id": ctx.task_id, "_attempt": 1}
    worker = SimpleNamespace(busy_task_id=ctx.task_id, reaping=True, proc=SimpleNamespace(is_alive=lambda: False))
    meta = workers.RUNNING[ctx.task_id] = {"task": task, "worker_id": 0, "attempt": 1}
    workers.WORKERS[0] = worker
    job = {"worker": worker, "worker_id": 0, "task_id": ctx.task_id, "meta": meta, "task": dict(task), "attempt": 1,
           "drive_root": str(workers.DRIVE_ROOT)}
    _handle_budget_pause({**budget_pause.pause_event(task, pause), "worker_id": 0},
                         _supervisor_ctx(tmp_path, workers, queue, [], []))
    assert workers.RUNNING == {} and workers.PENDING[0]["id"] == ctx.task_id
    assert worker.busy_task_id == ctx.task_id and worker_health._ending_left_the_dead_slot(job)


def test_worker_death_during_pausing_completes_the_park_not_a_retry(tmp_path, monkeypatch):
    from ouroboros import budget_pause
    from supervisor import worker_health

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    ctx, _limit, pause = _pause(tmp_path, monkeypatch)
    budget_pause.end_dispatch_fence(ctx.task_id)
    task = {"id": ctx.task_id, "type": "task", "_attempt": 1, "budget_drive_root": str(tmp_path)}
    meta = {"task": task, "worker_id": 0, "attempt": 1}
    workers.RUNNING[ctx.task_id] = meta
    workers.WORKERS[0] = SimpleNamespace(busy_task_id=ctx.task_id)
    monkeypatch.setattr(worker_health, "_dead_job_is_current", lambda job: True)
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda reason="": True)
    job = {"worker": workers.WORKERS[0], "task_id": ctx.task_id, "task": task, "meta": meta,
           "worker_id": 0, "exitcode": 1, "drive_root": str(tmp_path)}
    assert worker_health._complete_exact_budget_pause_after_death(job, tmp_path, task, ctx.task_id, 1) == (True, True)
    assert workers.RUNNING == {} and workers.PENDING[0]["_budget_pause"]["exact_continuation"] is True
    assert budget_pause.budget_pause_row(tmp_path, ctx.task_id)["pause_source"] == "worker_death_during_pausing"
    # A different attempt (a retry that never saw the checkpoint) is neither
    # adopted nor fenced by this attempt's evidence.
    assert worker_health._complete_exact_budget_pause_after_death(job, tmp_path, task, ctx.task_id, 2) == (False, False)


@pytest.mark.parametrize("reason,replay", [
    ("contention", False), ("uninspectable", False), ("contention", True),
    ("store-error", False), ("store-error", True), ("os-error", False), ("os-error", True),
])
def test_worker_death_holding_an_unconsumed_grant_reparks_instead_of_terminalizing(
        tmp_path, monkeypatch, reason, replay):
    """F4: a grant nothing consumed is revoked and the SAME task id returns to its
    exact pause. The loop writes ``consumed_at`` before any new effect, so an
    unconsumed grant proves the continuation never started — a refused
    continuation load kills the worker exactly here, and the saved pause must
    survive it. A CONSUMED grant is ordinary crash custody and never reopened."""
    from ouroboros import budget_pause
    from ouroboros.store import StoreBusy, StoreError
    from supervisor import worker_health
    from supervisor.task_reaper import TerminalFileRecoveryPending

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    task, _row = _parked(tmp_path, monkeypatch, task_id="death-1")
    assert queue.resume_budget_paused_task("death-1")["ok"] is True
    grant_id = task["_budget_pause_resume"]["grant_id"]
    # Dispatched, then the worker dies before the loop could consume the grant.
    workers.PENDING.remove(task)
    meta = {"task": task, "worker_id": 0, "attempt": 1}
    workers.RUNNING["death-1"] = meta
    workers.WORKERS[0] = SimpleNamespace(busy_task_id="death-1")
    monkeypatch.setattr(worker_health, "_dead_job_is_current", lambda job: True)
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda reason="": True)
    job = {"worker": workers.WORKERS[0], "task_id": "death-1", "task": dict(task), "meta": meta,
           "worker_id": 0, "exitcode": 1, "drive_root": str(tmp_path)}

    def recover():
        return worker_health._complete_exact_budget_pause_after_death(job, tmp_path, job["task"], "death-1", 1)

    read = budget_pause.budget_pause_row
    with monkeypatch.context() as busy:
        def blocked(*args):
            if replay and "_budget_pause_resume" in job["task"]:
                return read(*args)  # let revocation land, then block the park's read and the next pass
            if reason == "store-error":
                raise StoreError("pause read unavailable")
            if reason == "os-error":
                raise OSError("pause lock unavailable")
            raise StoreBusy("pause read", reason=reason)

        busy.setattr(budget_pause, "budget_pause_row", blocked)
        if replay:
            with pytest.raises(TerminalFileRecoveryPending):
                recover()
            assert "_budget_pause_resume" not in job["task"] and job["task"]["_budget_pause"]["exact_continuation"]
        with pytest.raises(TerminalFileRecoveryPending):
            recover()
    assert workers.RUNNING["death-1"] is meta and not workers.PENDING
    assert recover() == (True, True)
    assert workers.RUNNING == {}
    parked = workers.PENDING[0]
    assert parked["id"] == "death-1" and parked["_budget_pause"]["exact_continuation"] is True
    assert "_budget_pause_resume" not in parked  # the spent handoff left with the park
    row = budget_pause.budget_pause_row(tmp_path, "death-1")
    assert row["state"] == budget_pause.STATE_PAUSED
    assert row["grant"]["grant_id"] == grant_id
    assert row["grant"]["revoke_reason"] == "worker_death_before_consumption"
    assert row["pause_source"] == ("worker_death_during_pausing" if replay else "worker_death_before_grant_consumed")
    events = map(json.loads, (tmp_path / "logs/events.jsonl").read_text(encoding="utf-8").splitlines())
    assert [e["grant_id"] for e in events if e.get("type") == "budget_resume_grant_revoked"] == [grant_id]
    # The owner may Resume the same id again; the dead grant is dead for good.
    ctx, _limit = _loop_ctx(tmp_path, "death-1")
    with pytest.raises(ValueError):
        budget_pause.load_budget_pause(ctx, {"pause_id": row["pause_id"], "grant_id": grant_id})
    assert queue.resume_budget_paused_task("death-1")["ok"] is True


def test_worker_death_with_a_lost_pause_store_still_fences_retry(tmp_path, monkeypatch):
    from ouroboros import budget_pause
    from ouroboros.store import StoreLost
    from supervisor.worker_health import _complete_exact_budget_pause_after_death

    def lost(*args):
        raise StoreLost("missing beside its completed stamp")

    monkeypatch.setattr(budget_pause, "budget_pause_row", lost)
    task = {"id": "lost", "_budget_pause_resume": {"pause_id": "p", "grant_id": "g"}}
    assert _complete_exact_budget_pause_after_death({}, tmp_path, task, "lost", 1) == (False, True)


def test_worker_death_after_a_consumed_grant_is_not_reopened(tmp_path, monkeypatch):
    """The other half of F4: a consumed grant means the task RAN. Its death keeps
    the ordinary custody path — the pause is not re-armed over running work."""
    from ouroboros import budget_pause
    from supervisor import worker_health

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    task, _row = _parked(tmp_path, monkeypatch, task_id="death-2")
    assert queue.resume_budget_paused_task("death-2")["ok"] is True
    granted = budget_pause.budget_pause_row(tmp_path, "death-2")
    consumed = {**dict(granted["grant"]), "consumed_at": time.time()}
    budget_pause.set_budget_pause(
        tmp_path, "death-2", {**granted, "state": budget_pause.STATE_RESUMED, "grant": consumed},
        expected_pause_id=str(granted["pause_id"]),
        expected_state=budget_pause.STATE_RESUME_GRANTED,
        expected_grant_id=str(granted["grant"]["grant_id"]))
    workers.PENDING.remove(task)
    meta = {"task": task, "worker_id": 0, "attempt": 1}
    workers.RUNNING["death-2"] = meta
    workers.WORKERS[0] = SimpleNamespace(busy_task_id="death-2")
    monkeypatch.setattr(worker_health, "_dead_job_is_current", lambda job: True)
    job = {"worker": workers.WORKERS[0], "task_id": "death-2", "task": dict(task), "meta": meta,
           "worker_id": 0, "exitcode": 1, "drive_root": str(tmp_path)}
    # Not re-armed, but the consumed grant still fences the ordinary crash retry.
    assert worker_health._complete_exact_budget_pause_after_death(job, tmp_path, task, "death-2", 1) == (False, True)
    assert "death-2" in workers.RUNNING and workers.PENDING == []
    after = budget_pause.budget_pause_row(tmp_path, "death-2")
    assert after["state"] == budget_pause.STATE_RESUMED and not after["grant"].get("revoked_at")


# --------------------------------------------------------------------------- supervisor: resume

def test_a_reached_limit_refuses_resume_only_for_work_that_needs_paid_admission(tmp_path, monkeypatch):
    """Every Resume asks the one question of what it starts, a money pause's too (#5062): a $0 route's pauses resume
    at the reached limit and a paid one stays refused. A supervisor-loop caller answers ``tariff_reading`` while a
    cold tariff is read off its thread; the owner's own door reads it on its request's thread."""
    from types import SimpleNamespace
    from ouroboros.control_actor import owner_door
    from supervisor import budget_resume
    from tests._usage_store_testing import FREE_TARIFFS, fresh_tariff_reads

    tariffs = fresh_tariff_reads(monkeypatch, FREE_TARIFFS)
    q = SimpleNamespace(load_state=lambda: pytest.fail("a Resume reads no state file"), DRIVE_ROOT=tmp_path)
    zero = lambda *_a, **_k: 0.0  # noqa: E731
    monkeypatch.setattr("ouroboros.settings_setup_contract.resolve_total_budget_usd", lambda: 0.0)  # spent
    monkeypatch.setenv("OUROBOROS_MODEL", "claudexor::codex=gpt-6-astra")
    assert budget_resume._global_money_refusal(q, zero, [{"id": "t"}], tmp_path) is None
    assert budget_resume._global_money_refusal(q, zero, [], tmp_path) is None  # it starts nothing that needs money
    monkeypatch.setenv("OUROBOROS_MODEL", "openai::gpt-5.2")  # an API route no catalog prices
    assert budget_resume._global_money_refusal(q, zero, [{"id": "t"}], tmp_path)["error"] == "budget_still_exhausted"
    monkeypatch.setenv("OUROBOROS_MODEL", "vendor/free-model")
    tariffs.gate.clear()
    assert budget_resume._global_money_refusal(q, zero, [{"id": "t"}], tmp_path)["error"] == "tariff_reading"
    tariffs.gate.set()
    assert tariffs.settled() and budget_resume._global_money_refusal(q, zero, [{"id": "t"}], tmp_path) is None
    monkeypatch.setenv("OUROBOROS_MODEL", "vendor/paid-model")
    with owner_door("api_task_resume"):
        assert budget_resume._global_money_refusal(q, zero, [{"id": "t"}], tmp_path)["error"] == "budget_still_exhausted"
    assert [(model, thread == "pricing-warm") for model, thread, _q in tariffs.reads] == [
        ("vendor/free-model", True), ("vendor/paid-model", False)]


@pytest.mark.parametrize("spent", ["payer", "supervisor_root"])
def test_a_resume_reads_the_money_of_its_payer_root(tmp_path, monkeypatch, spent):
    """A grant charges its payer (the task's ``budget_drive_root``: the grant's ``result_root``), so its Resume reads
    that ledger, never the supervisor's own root: spent there, a paid route stays refused; spent only on the
    supervisor's root, it resumes."""
    from ouroboros import usage_store
    from supervisor import budget_resume, state
    from tests._usage_store_testing import fresh_tariff_reads

    payer, own = tmp_path / "payer", tmp_path / "supervisor"
    for root in (payer, own):
        (root / "state").mkdir(parents=True)
        usage_store.migrate_from_journal(root)
    monkeypatch.setattr(state, "DRIVE_ROOT", own)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(own))
    monkeypatch.setattr("ouroboros.config.SETTINGS_PATH", tmp_path / "settings.json")  # none saved: the env answers
    monkeypatch.setenv("TOTAL_BUDGET", "5")
    monkeypatch.setenv("OUROBOROS_MODEL", "openai::gpt-5.2")  # an API route no catalog prices: paid
    fresh_tariff_reads(monkeypatch)
    _charge_elsewhere(payer if spent == "payer" else own, 5.0)
    q = SimpleNamespace(load_state=lambda: pytest.fail("a Resume reads no state file"), DRIVE_ROOT=own)
    task = {"id": "t", "budget_drive_root": str(payer)}
    refusal = budget_resume._global_money_refusal(q, state.budget_remaining, [task], payer)
    assert (refusal or {}).get("error") == ("budget_still_exhausted" if spent == "payer" else None)


def _roots(tmp_path, monkeypatch, model):
    """A supervisor whose own data root is ``own`` and a payer root beside it (a split-root row's
    ``budget_drive_root``), a $5 total budget from the environment and ``model`` as Main."""
    from ouroboros import usage_store

    own = tmp_path / "supervisor"
    payer = own / "payer"
    payer.mkdir(parents=True)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(own))
    queue, _state, workers = _install_queue(own, monkeypatch)
    monkeypatch.setattr("ouroboros.config.SETTINGS_PATH", own / "settings.json")  # none saved: the env answers
    monkeypatch.setenv("TOTAL_BUDGET", "5")
    monkeypatch.setenv("OUROBOROS_MODEL", model)
    monkeypatch.setenv("USE_LOCAL_MAIN", "")
    for root in (own, payer):
        (root / "state").mkdir(exist_ok=True)
        usage_store.migrate_from_journal(root)
    return queue, workers, own, payer


def _named(payer, carried):
    """A row's payer as its producer names it: on the row, or only in its metadata (``usage_origin.payer_root``)."""
    named = {"budget_drive_root": str(payer)}
    return named if carried == "row" else {"metadata": named}


def _two_roots(tmp_path, monkeypatch, model, carried="row"):
    """``_roots`` and the payer's exact pause of a row naming that payer as ``carried`` says."""
    queue, workers, own, payer = _roots(tmp_path, monkeypatch, model)
    task, _row = _parked(payer, monkeypatch, extra=_named(payer, carried))
    return queue, workers, own, payer, task


def _restored_at_start(monkeypatch, drive, task):
    """The saved continuation a pooled worker on ``drive`` restores as it starts ``task``: its context's first read
    (``agent._load_start_continuation`` in ``OuroborosAgent._prepare_task_context``), the start stopped right after."""
    from ouroboros import agent

    real, restored = agent._load_start_continuation, []

    class Restored(Exception):
        pass

    def read(ctx, row):
        restored.append(real(ctx, row))
        raise Restored

    monkeypatch.setattr(agent, "_load_start_continuation", read)
    worker = SimpleNamespace(env=agent.Env(repo_dir=drive, drive_root=drive))
    with pytest.raises(Restored):
        agent.OuroborosAgent._prepare_task_context(worker, task, authority_refusal={})
    return restored[0]


@pytest.mark.parametrize("carried", ["row", "metadata"])
@pytest.mark.parametrize("spent", ["payer", "supervisor_root"])
def test_an_exact_resume_reads_a_tariff_only_where_its_payer_is_spent(tmp_path, monkeypatch, spent, carried):
    """B2 (#5062): the owner's exact Resume reads, off the queue lock and on its request's thread, the tariff of what it
    starts only at its payer's reached limit, the ledger its grant decides on: a $0 route spent on the payer is granted
    at the first press from that read, never answered ``tariff_reading``; a funded payer reads no tariff, whatever the
    supervisor's own root has spent. P1: a payer the row names only in its metadata is the same payer, as its worker
    reads it: the Resume finds its saved pause and its money there."""
    import threading

    from ouroboros.control_actor import owner_door
    from tests._usage_store_testing import FREE_TARIFFS, fresh_tariff_reads

    queue, _workers, own, payer, task = _two_roots(tmp_path, monkeypatch, "vendor/free-model", carried)
    _charge_elsewhere(payer if spent == "payer" else own, 5)
    tariffs = fresh_tariff_reads(monkeypatch, FREE_TARIFFS)
    with owner_door("api_task_resume"):
        answer = queue.resume_budget_paused_task(task["id"])
    assert tariffs.settled()
    assert answer.get("ok") is True, answer
    assert [(model, thread) for model, thread, _q in tariffs.reads] == (
        [("vendor/free-model", threading.current_thread().name)] if spent == "payer" else [])


@pytest.mark.parametrize("carried", ["row", "metadata"])
@pytest.mark.parametrize("spent", ["supervisor_root", "payer_after_grant"])
def test_the_queue_decides_a_granted_resume_on_its_payer_root(tmp_path, monkeypatch, spent, carried):
    """B3 (#5062): the queue's at-limit pass decides each row on its own payer root: an exact Resume granted on a funded
    payer keeps its grant through assignment though the supervisor's own root is spent, and a payer whose money is
    spent after the grant returns it to its exact pause though the supervisor's root is funded. P1: the same for a
    payer the row names only in its metadata (the grant, the pass and the revocation read one payer), and the worker
    that receives the dispatched row restores the saved task from that payer's checkpoint in either form."""
    from ouroboros import budget_pause
    from ouroboros.control_actor import owner_door
    from tests._budget_pause_exact_helpers import _idle_worker
    from tests._usage_store_testing import FREE_TARIFFS, fresh_tariff_reads

    queue, workers, own, payer, task = _two_roots(tmp_path, monkeypatch, "vendor/paid-model", carried)
    if spent == "supervisor_root":
        _charge_elsewhere(own, 5)
    tariffs = fresh_tariff_reads(monkeypatch, FREE_TARIFFS)
    with owner_door("api_task_resume"):
        assert queue.resume_budget_paused_task(task["id"]).get("ok") is True
    if spent == "payer_after_grant":
        _charge_elsewhere(payer, 5)
    sent = []
    _idle_worker(workers, sent)
    for _ in range(2):  # a cold tariff is warmed by the first tick and answers the second
        workers.assign_tasks()
        assert tariffs.settled()
    pause = budget_pause.budget_pause_row(payer, task["id"])
    if spent == "supervisor_root":
        assert pause["state"] in (budget_pause.STATE_RESUME_GRANTED, budget_pause.STATE_RESUMED), pause
        dispatched, = (row for row in sent if row.get("id") == task["id"])
        restored = _restored_at_start(monkeypatch, own, dispatched)  # a pooled worker on the supervisor's own drive
        assert (restored["task_id"], restored["pause_id"]) == (task["id"], pause["pause_id"])
    else:
        assert pause["state"] == budget_pause.STATE_PAUSED, pause
        assert (pause.get("grant") or {}).get("revoke_reason") == "budget_exhausted_before_dispatch", pause


@pytest.mark.parametrize("carried", ["row", "metadata"])
@pytest.mark.parametrize("spent", ["payer", "supervisor_root"])
def test_a_queued_row_is_decided_on_its_payer_however_its_producer_names_it(tmp_path, monkeypatch, spent, carried):
    """P1 (#5062): the queue reads a row's payer as its worker does (``usage_origin.payer_root``: the row's
    ``budget_drive_root``, else its metadata's), so a paid row is decided on that payer's ledger in either form: spent
    only on the supervisor's own root, it is dispatched; spent on its payer, it is paused before dispatch on that
    payer's record, and the owner's Resume releases it on that same record, nothing written to the supervisor's root."""
    from ouroboros.control_actor import owner_door
    from ouroboros.task_results import load_task_result
    from tests._budget_pause_exact_helpers import _idle_worker
    from tests._usage_store_testing import FREE_TARIFFS, fresh_tariff_reads

    queue, workers, own, payer = _roots(tmp_path, monkeypatch, "vendor/paid-model")
    _charge_elsewhere(payer if spent == "payer" else own, 5)
    tariffs = fresh_tariff_reads(monkeypatch, FREE_TARIFFS)
    row = {"id": "split", "type": "task", "chat_id": 0, "admitted_dispatch": "none", "priority": 1,
           **_named(payer, carried)}
    workers.PENDING.append(row)
    sent = []
    _idle_worker(workers, sent)
    for _ in range(2):  # a cold tariff is warmed by the first tick and answers the second
        workers.assign_tasks()
        assert tariffs.settled()
    if spent == "supervisor_root":
        assert [task["id"] for task in sent] == ["split"] and workers.PENDING == []
        return
    assert sent == [] and row["_budget_pause"]["status"] == "paused_before_dispatch"
    assert load_task_result(payer, "split")["resource_limit"]["status"] == "paused_before_dispatch"
    with owner_door("api_task_resume"):
        assert queue.resume_budget_paused_task("split").get("ok") is True
    assert load_task_result(payer, "split")["resource_limit"]["status"] == "resumed"
    assert load_task_result(own, "split") is None, "the supervisor's own root holds none of this row's money"


@pytest.mark.parametrize("carried", ["row", "metadata"])
@pytest.mark.parametrize("spent", ["payer", "supervisor_root"])
def test_the_one_question_about_a_row_with_no_root_reads_its_payer(tmp_path, monkeypatch, spent, carried):
    """P1 (#5062): ``usage_admission.needs_paid_admission`` asked about a task row without a root reads that row's payer
    as every door does (``usage_origin.payer_root``: the row's, else its metadata's): spent there, a paid route needs
    paid admission; spent only on the process's own root, it does not."""
    from ouroboros.usage_admission import needs_paid_admission
    from tests._usage_store_testing import fresh_tariff_reads

    _queue, _workers, own, payer = _roots(tmp_path, monkeypatch, "openai::gpt-5.2")  # no catalog prices it: paid
    fresh_tariff_reads(monkeypatch)
    _charge_elsewhere(payer if spent == "payer" else own, 5)
    assert needs_paid_admission({"id": "t", "type": "task", **_named(payer, carried)}) is (spent == "payer")


@pytest.mark.parametrize("ledger", ["readable", "held"])
def test_a_payer_whose_ledger_cannot_answer_holds_back_only_its_own_rows(tmp_path, monkeypatch, caplog, ledger):
    """P2 (#5062): the tick's pre-pass asks each payer root apart: an exclusive writer held on another payer's ledger
    leaves only that payer's row waiting (unanswered, never paused) while the row the pool pays beside it is
    dispatched, and that payer's read on the supervisor loop is bounded by the display wait, never by the exact read's
    deadline; the next tick against the same held ledger says so at debug only (one warning per root and error in
    this process); with that ledger readable both rows run and nothing is said."""
    import logging
    from ouroboros import usage_admission, usage_store
    from supervisor import worker_assignment
    from tests._store_journal_shared import exclusive_hold

    _queue, workers, _own, payer = _roots(tmp_path, monkeypatch, "vendor/paid-model")
    monkeypatch.setattr(usage_admission, "USAGE_LOCK_TIMEOUT_SEC", 8.0)  # long enough to tell a wait to it apart
    monkeypatch.setattr(worker_assignment, "_UNANSWERED_LOGGED", set())
    for task_id, named in (("pool", {}), ("split", _named(payer, "row"))):
        workers.PENDING.append({"id": task_id, "type": "task", "chat_id": 0, "admitted_dispatch": "none",
                                "priority": 1, **named})
    sent = []
    for wid in (0, 1):
        workers.WORKERS[wid] = affirm_ready(SimpleNamespace(wid=wid, busy_task_id=None, reaping=False,
                                                            in_q=SimpleNamespace(put=lambda t: sent.append(dict(t)))))
    hold = exclusive_hold(payer / usage_store.STORE_REL) if ledger == "held" else None
    try:
        with caplog.at_level(logging.DEBUG, logger=worker_assignment.__name__):
            started = time.monotonic()
            workers.assign_tasks()
            elapsed = time.monotonic() - started
            if hold is not None:
                workers.assign_tasks()  # the next tick, the same ledger still held
    finally:
        if hold is not None:
            hold.rollback()
            hold.close()
    dispatched = [task["id"] for task in sent if task.get("id")]  # an idle surplus slot gets a quiescence probe
    said = [record.levelno for record in caplog.records if "Queued rows paying from" in record.getMessage()]
    if ledger == "readable":
        assert sorted(dispatched) == ["pool", "split"] and said == []
        return
    assert dispatched == ["pool"] and elapsed < 4.0, (sent, elapsed)
    [waiting] = workers.PENDING
    assert waiting["id"] == "split" and "_budget_pause" not in waiting
    assert said == [logging.WARNING, logging.DEBUG], [record.getMessage() for record in caplog.records]


def test_the_pass_warns_once_per_payer_and_error_whatever_wait_a_lock_measured(tmp_path, monkeypatch, caplog):
    """P2 (#5062): the pass's warning for a payer whose ledger did not answer is kept once per root and error, a lock
    by its kind: two ticks whose contention differs only in the wait the busy store measured warn once, then at debug,
    while two other errors of one type on that root are two errors and warn each."""
    import logging
    from ouroboros import usage_admission
    from ouroboros.usage_ledger import UsageAccountingError, UsageLockUnavailable
    from supervisor import worker_assignment

    _queue, workers, _own, payer = _roots(tmp_path, monkeypatch, "vendor/paid-model")
    monkeypatch.setattr(worker_assignment, "_UNANSWERED_LOGGED", set())
    workers.PENDING.append({"id": "split", "type": "task", "chat_id": 0, "priority": 1, **_named(payer, "row")})
    busy = "usage store busy: database is locked [acquire: elapsed {} s, busy_timeout 0.25 s]"  # usage_store._typed
    errors = [UsageLockUnavailable(busy.format(wait), reason="contention") for wait in ("0.251", "0.263")]
    errors += [UsageAccountingError(f"usage store unavailable: {cause}") for cause in ("permission denied", "I/O")]

    def unanswered(works, *, root, read, wait=None):
        raise errors.pop(0)

    monkeypatch.setattr(usage_admission, "global_limit_refusals", unanswered)
    with caplog.at_level(logging.DEBUG, logger=worker_assignment.__name__):
        for _ in range(4):
            assert worker_assignment._price_queue_at_limit(5.0) is True  # the pool's own root has room: no read of it
    said = [record.levelno for record in caplog.records if "Queued rows paying from" in record.getMessage()]
    assert errors == [] and said == [logging.WARNING, logging.DEBUG, logging.WARNING, logging.WARNING], said


def test_a_funded_pools_pass_builds_no_path_and_reads_nothing_for_the_rows_it_pays(tmp_path, monkeypatch):
    """P2 (#5062): with the pool's own root funded the tick's pre-pass walks the queued rows that pool pays (naming no
    payer, or naming its root, on the row or in metadata) building no path for any of them and reading no ledger, as
    the pass before split payers did; a row naming another payer is still asked, on that payer's root."""
    import pathlib as paths

    from ouroboros import usage_admission
    from supervisor import worker_assignment

    _queue, workers, own, payer = _roots(tmp_path, monkeypatch, "vendor/paid-model")
    workers.PENDING.extend([{"id": f"pool-{index}", "type": "task"} for index in range(40)]
                           + [{"id": f"named-{carried}", **_named(own, carried)} for carried in ("row", "metadata")])
    made, asked, real = [], [], paths.Path

    def path(*parts):
        made.append(parts)
        return real(*parts)

    def question(works, *, root, read, wait=None):
        asked.append((real(root), sorted(works)))
        return dict.fromkeys(works, False)

    monkeypatch.setattr(worker_assignment, "pathlib", SimpleNamespace(Path=path))
    monkeypatch.setattr(usage_admission, "global_limit_refusals", question)
    assert worker_assignment._price_queue_at_limit(5.0) is True
    assert asked == [] and len(made) <= 1, made  # the pool's own root, once a pass
    workers.PENDING.append({"id": "split", "type": "task", **_named(payer, "row")})
    assert worker_assignment._price_queue_at_limit(5.0) is True
    assert asked == [(payer, ["split"])] and worker_assignment._PAID_AT_LIMIT == {"split": False}


def test_resume_refuses_while_money_is_still_exhausted(tmp_path, monkeypatch):
    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setenv("OUROBOROS_MODEL", "openai::gpt-5.2")  # a paid route: unknown price on an API provider
    monkeypatch.setattr("ouroboros.settings_setup_contract.resolve_total_budget_usd", lambda: 0.0)
    task, _row = _parked(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 0.0)
    result = queue.resume_budget_paused_task(task["id"])
    assert result["error"] == "budget_still_exhausted"
    assert "_budget_pause" in workers.PENDING[0] and "_budget_pause_resume" not in workers.PENDING[0]


def test_global_checkpoint_requires_tree_budget_before_accepting_a_lost_start(tmp_path, monkeypatch):
    from ouroboros import delegate_custody as custody
    from ouroboros.task_store import patch_document
    from tests._owner_pause_ended_helpers import _pending, _resume

    _, state, _ = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_kw: 5.0)
    task, _ = _parked(tmp_path, monkeypatch, task_id="global-root", scope="global")
    tid = task["id"]
    _pending(tmp_path, tid, "lost", tree=tid)
    choice, = _resume("mind", selected=tid)["acceptable_unknown"]
    patch_document(tmp_path, tid, lambda r: {**r, "billing_group": {
        "billing_group_id": tid, "billing_group_limit_usd": 0.0}})
    refusal = _resume("mind", [choice], selected=tid)
    assert refusal["error"] == "root_hard_cap_exhausted"
    assert not custody.invocation_record(tmp_path, "lost").get("resume_decisions")
    assert "_budget_pause_resume" not in task
    patch_document(tmp_path, tid, lambda r: {**r, "billing_group": {
        "billing_group_id": tid, "billing_group_limit_usd": None}})
    assert _resume("mind", [choice], selected=tid)["ok"]


def test_resume_refuses_cancel_intent_and_paused_root(tmp_path, monkeypatch):
    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)

    task, _row = _parked(tmp_path, monkeypatch)
    from ouroboros import cancel_intents

    real = cancel_intents.active_intent
    ordinary = {"source": "agent_tool", "request_id": "ci_stop", "task_id": task["id"]}
    monkeypatch.setattr(cancel_intents, "active_intent", lambda _r, tid, **_k: ordinary if tid == task["id"] else None)
    assert queue.resume_budget_paused_task(task["id"])["error"] == "cancel_intent_active"
    monkeypatch.setattr(cancel_intents, "active_intent", real)

    workers.PENDING[:] = []
    root, _r = _parked(tmp_path, monkeypatch, task_id="root-1", scope="root")
    child, _c = _parked(tmp_path, monkeypatch, task_id="child-1", root_task_id="root-1")
    refused = queue.resume_budget_paused_task("child-1")
    assert refused["error"] == "root_still_paused" and refused["action"] == "resume_root_first"


def test_root_resume_mints_single_use_grant_and_only_makes_children_eligible(tmp_path, monkeypatch):
    from ouroboros import budget_pause

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    root, root_row = _parked(tmp_path, monkeypatch, task_id="root-2", scope="root")
    child, _c = _parked(tmp_path, monkeypatch, task_id="child-2", root_task_id="root-2")
    # Backdate the pause so the paused interval is measurable and separate.
    budget_pause.set_budget_pause(tmp_path, "root-2", {**budget_pause.budget_pause_row(tmp_path, "root-2"),
                                                         "paused_at": time.time() - 30.0})

    granted = queue.resume_budget_paused_task("root-2")
    assert granted["ok"] is True and granted["exact_continuation"] is True
    assert granted["eligible_descendants"] == ["child-2"]
    assert granted["paused_duration_sec"] >= 29
    assert "root-2" not in queue.BUDGET_ROOT_FENCES
    handoff = root["_budget_pause_resume"]
    assert handoff["grant_id"] == granted["grant_id"] and handoff["pause"]["exact_continuation"] is True
    assert handoff["started_at"] == root_row["started_at"]  # never moved
    row = budget_pause.budget_pause_row(tmp_path, "root-2")
    assert row["state"] == budget_pause.STATE_RESUME_GRANTED and row["grant"]["single_use"] is True
    # The child stayed paused: eligibility is not release.
    assert "_budget_pause" in child and "_budget_pause_resume" not in child
    # Second grant for the same pause is refused while a queue carrier holds it
    # (single use). A stale carrier WITHOUT the handoff (crash between the durable
    # grant and the snapshot) is the orphan case, covered in
    # tests/test_budget_pause_astra_a882.py: it is revoked and re-granted.
    second = queue.resume_budget_paused_task("root-2")
    assert second["ok"] is False and second["error"] == "task_not_budget_paused"
    assert budget_pause.budget_pause_row(tmp_path, "root-2")["grant"]["grant_id"] == granted["grant_id"]
    # Now the child may be selected explicitly (Q9) under the resumed root.
    assert queue.resume_budget_paused_task("child-2")["ok"] is True


def test_owner_resume_renews_only_the_same_wake_and_consumption_keeps_its_new_ceiling(tmp_path, monkeypatch):
    from starlette.testclient import TestClient

    from ouroboros import budget_pause, owner_wait, task_pacing, usage_accounting as ua
    from ouroboros.consciousness_allowance import allowance_window, resumed_allowance
    from ouroboros.task_results import load_task_result
    from ouroboros.usage_admission import optional_paid_dispatch_allowed

    queue, task, metadata = _daily_wake_pause(tmp_path, monkeypatch)
    # $17 of $22 in the rolling window after this recorded charge; $4 belongs to this wake's tree.
    _charge_elsewhere(tmp_path, 2.0)
    reads = _observe_allowance_reads(monkeypatch)
    allowance = "OUROBOROS_CONSCIOUSNESS_DAILY_USD"
    route = "/api/tasks/own-wake/resume"
    with TestClient(_wake_http_app(tmp_path)) as client:
        assert client.post("/api/settings", json={allowance: 15, "TOTAL_BUDGET": 20}).status_code == 200
        before = client.get("/api/consciousness").json()
        assert before["live_wake_hold"]["resume_additional_usd"] == 0.0
        reads.clear()
        assert client.post("/api/settings", json={allowance: 22}).status_code == 200
        panel = client.get("/api/consciousness")
        assert panel.status_code == 200
        shown = panel.json()
        assert (shown["status"], shown["live_wake_task_id"], shown["unknown_unmetered"]) == ("wake_paused", "own-wake", 1)
        assert (shown["spent_24h_usd"], shown["daily_usd"]) == (17.0, 22.0)
        hold = dict(shown["live_wake_hold"])
        assert dt.datetime.fromisoformat(hold.pop("started_at")).tzinfo, "the wake's own start, kept by its pause row"
        assert hold == {"cause": "allowance", "ceiling_usd": 4.0, "resume_additional_usd": 5.0, "resume_available_usd": 3.0}
        assert "_budget_pause_resume" not in task and queue.PENDING == [task], "saving does not Resume"
        response = client.post(route, json={})
        assert response.status_code == 200
        assert response.json()["consciousness_resume"] == {"additional_usd": 5.0, "available_now_usd": 3.0}
        assert reads == [(True, False), (False, False)], "the card reads stale-tolerantly, the grant strictly, both off Q"
        assert client.post(route, json={}).status_code == 409
    assert not resumed_allowance(load_task_result(tmp_path, "own-wake")), "an unconsumed grant is not recovery authority"

    ctx, _ = _loop_ctx(tmp_path, "own-wake")
    ctx.budget_pause_resume = task["_budget_pause_resume"]
    ctx.task_metadata = metadata
    state_blob = budget_pause.load_budget_pause(ctx)
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a, **_k: (None, "max"))
    messages, usage = [], {}
    with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="own-wake", root_task_id="own-wake",
                                      category="consciousness", consciousness_cause="own",
                                      root_cost_ceiling_usd=4.0, root_limit_usd=20.0)):
        _, _, _, _, round_idx, _ = budget_pause.resume_paused_loop(
            SimpleNamespace(_ctx=ctx), state_blob, messages, {}, usage, set(), budget_remaining_usd=100.0)
        assert round_idx == 4 and usage["cost"] == 1.25
        # $1.25 on this actor + $2.75 on its child + $5 granted: the $3 the total budget leaves is no part of the ceiling.
        assert ctx._cost_ceiling.ceiling_usd == 9.0
        assert "$5.00" in messages[-1]["content"] and "total budget leaves $3.00" in messages[-1]["content"]
        assert ua.current_usage_scope().root_cost_ceiling_usd == 4.0
        assert optional_paid_dispatch_allowed(ctx), "the consumed renewal supersedes the scope's stale $4 producer cap"
        with monkeypatch.context() as control:
            control.setattr("ouroboros.consciousness_allowance.get_consciousness_daily_usd", lambda: 17.0)
            assert not optional_paid_dispatch_allowed(ctx), "the $9 wake ceiling does not lift the daily allowance"
        with monkeypatch.context() as control:
            control.setattr("ouroboros.settings_setup_contract.resolve_total_budget_usd", lambda: 17.0)
            assert not optional_paid_dispatch_allowed(ctx), "the $9 wake ceiling does not lift the global cap"
        assert task_pacing.restore_cost_ceiling(ctx, state_blob.get("cost_ceiling")).ceiling_usd == 9.0
    assert allowance_window(tmp_path)["settled_usd"] == 17.0
    assert resumed_allowance(load_task_result(tmp_path, "own-wake")) == {
        "additional_usd": 5.0, "ceiling_usd": 9.0, "source": "allowance"}, "the record keeps the cumulative projection only"
    assert queue.PENDING == [task] and task["id"] == "own-wake"


def test_owner_resume_renews_a_child_first_allowance_without_releasing_the_child(tmp_path, monkeypatch):
    from ouroboros import budget_pause
    from ouroboros.gateway.tasks import api_task_resume
    from tests.test_continue_blocker_diagnostics import _http

    _queue, root, _metadata = _daily_wake_pause(tmp_path, monkeypatch, scope="root")
    child, _ = _parked(tmp_path, monkeypatch, task_id="first-helper", root_task_id=root["id"], scope="root")
    borrowed = budget_pause.budget_pause_row(tmp_path, child["id"])
    borrowed.update(rail=budget_pause.RAIL_GRACEFUL_CEILING, cost_ceiling={
        "state": "active", "ceiling_usd": 4.0, "root_cap_usd": 20.0, "basis": "root_resolved_ceiling"})
    budget_pause.set_budget_pause(tmp_path, child["id"], borrowed)
    child["_budget_pause"].update(rail=borrowed["rail"])
    pause = budget_pause.budget_pause_row(tmp_path, root["id"])
    pause["rail"] = root["_budget_pause"]["rail"] = budget_pause.RAIL_DISPATCH_REFUSED
    budget_pause.set_budget_pause(tmp_path, root["id"], pause)

    status, receipt = _http(api_task_resume, root["id"])
    assert status == 200 and receipt["consciousness_resume"] == {"additional_usd": 7.0, "available_now_usd": 7.0}
    assert child["_budget_pause"] and "_budget_pause_resume" not in child


@pytest.mark.parametrize("case,error", [("spent", "consciousness_allowance_exhausted"),
    ("unavailable", "consciousness_allowance_unknown"), ("off", "consciousness_disabled"),
    ("both", "root_hard_cap_exhausted"), ("wallet", "budget_still_exhausted")])
def test_owner_resume_leaves_the_wake_parked_without_authorized_room(tmp_path, monkeypatch, case, error):
    from tests._usage_store_testing import fresh_tariff_reads

    fresh_tariff_reads(monkeypatch)  # #5062: a door at the spent limit reads this test's own empty catalog

    from ouroboros import budget_pause, consciousness_allowance
    from ouroboros.gateway.tasks import api_task_resume
    from ouroboros.pause_notices import RESUME_REFUSAL_WORDS
    from tests.test_continue_blocker_diagnostics import _http

    queue, task, _ = _daily_wake_pause(tmp_path, monkeypatch, source="both" if case == "both" else "allowance",
                                     cap=4.0 if case == "both" else 20.0)
    if case == "spent":
        monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "15")
    elif case == "unavailable":
        def unreadable_window(*_args, **_kwargs):
            raise OSError("rolling-window read unavailable")

        monkeypatch.setattr(consciousness_allowance, "_window_rows", unreadable_window)
    elif case == "off":
        monkeypatch.setattr(queue, "load_state", lambda: {"bg_consciousness_enabled": False})
    elif case == "wallet":
        monkeypatch.setenv("TOTAL_BUDGET", "15")
    status, refusal = _http(api_task_resume, "own-wake")
    assert (status, refusal["error"]) == (409, error)
    # The real 409 carries the one sentence every door says (``work_stop.resume_outcome`` from ``RESUME_REFUSAL_WORDS``).
    assert refusal["message"] == f"Resume refused: {RESUME_REFUSAL_WORDS[error]}"
    assert "_budget_pause_resume" not in task and "grant" not in budget_pause.budget_pause_row(tmp_path, "own-wake")


@pytest.mark.parametrize("at_daily_stop", [True, False])
def test_a_pause_that_moved_since_it_was_observed_is_never_extended_by_the_observation(tmp_path, monkeypatch, at_daily_stop):
    """A recognized daily stop under an older locator answers ``selection_authority_changed`` (read again), never the
    older observation; a newer pause that is not that stop is an ordinary Resume no money forecast refuses."""
    from ouroboros import budget_pause
    from ouroboros.gateway.tasks import api_task_resume
    from tests.test_continue_blocker_diagnostics import _http

    _queue, task, _metadata = _daily_wake_pause(tmp_path, monkeypatch)
    row = budget_pause.budget_pause_row(tmp_path, "own-wake")
    ceiling = {**row["cost_ceiling"], **({} if at_daily_stop else {"ceiling_usd": 5.5})}
    budget_pause.set_budget_pause(tmp_path, "own-wake", {**row, "pause_id": "pause-newer", "cost_ceiling": ceiling})
    status, answer = _http(api_task_resume, "own-wake")
    if at_daily_stop:
        assert (status, answer["error"]) == (409, "selection_authority_changed") and "_budget_pause_resume" not in task
        status, answer = _http(api_task_resume, "own-wake")  # the locator now follows the durable pause
        assert status == 200 and answer["consciousness_resume"]["additional_usd"] == 7.0
    else:
        assert status == 200 and "consciousness_resume" not in answer
    assert budget_pause.budget_pause_row(tmp_path, "own-wake")["grant"]["pause_id"] == "pause-newer"


@pytest.mark.parametrize("daily,total,additional,available", [
    ("22", "100", 7.0, 7.0),  # the total budget leaves more than the room
    ("22", "18", 7.0, 3.0),   # a $15 ledger leaves $3, without changing the allowance's room
    ("22", "15", None, 0.0),  # total budget spent, never the allowance spent
    ("22", None, None, None),  # unreadable ledger: neither is claimed
    ("15", "100", 0.0, None)])  # the allowance itself spent
def test_the_card_names_the_allowances_room_and_what_the_total_budget_leaves_of_it(
        tmp_path, monkeypatch, daily, total, additional, available):
    from ouroboros import usage_store
    from ouroboros.consciousness_hold import held_wake_cause

    _daily_wake_pause(tmp_path, monkeypatch)
    reads = _observe_allowance_reads(monkeypatch)
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", daily)
    if total is None:
        def unreadable(*_args, **_kwargs):
            raise OSError("usage store unavailable")

        monkeypatch.setattr(usage_store, "read", unreadable)
    else:
        monkeypatch.setenv("TOTAL_BUDGET", total)
    assert "resume_additional_usd" not in held_wake_cause(tmp_path, "own-wake") and not reads, "no window, no read"
    # A window another read took, disagreeing with the ledger: the card's room never comes from it.
    hold = held_wake_cause(tmp_path, "own-wake", window={"status": "available", "limit_usd": 22.0, "remaining_usd": 99.0})
    assert reads == [(True, False)] and hold["cause"] == "allowance" and hold["ceiling_usd"] == 4.0
    assert (hold["resume_additional_usd"], hold.get("resume_available_usd")) == (additional, available)

def test_the_notice_names_the_room_in_amounts_however_small_and_never_a_launch_number_it_cannot_know():
    from ouroboros.budget_pause import _ceiling_words

    own = {"reason": "own_wake_allowance", "ceiling_usd": 4.0}
    assert "$0.0040" in _ceiling_words({**own, "additional_usd": 0.004}), "a sub-cent room is an amount, not $0.00"
    narrower = _ceiling_words({**own, "additional_usd": 5.0, "available_now_usd": 3.0})
    assert "$5.00" in narrower and "$3.00" in narrower
    for same in (5.0, 9.0, None, "3", float("nan")):  # no narrower, or a value that proves nothing
        assert "total budget" not in _ceiling_words({**own, "additional_usd": 5.0, "available_now_usd": same})
    kept = _ceiling_words({"reason": "producer_allowance_not_expanded", "ceiling_usd": 9.0})
    assert "$9.00" in kept and "launched" not in kept, "the current ceiling, equal to or moved from the launch one"
    assert _ceiling_words({"reason": "hard_rail"}) == ""


def test_root_grant_refuses_a_cached_tree_snapshot_and_admits_a_fresh_read(tmp_path, monkeypatch):
    """Negative then positive: a ROOT-scope grant reads the tree ledger NOW. A
    0-age cached snapshot beside a read that just failed refuses typed
    (``root_accounting_unavailable``); a working ledger admits, and spend at
    the actual root cap still refuses (``root_hard_cap_exhausted``)."""
    from starlette.testclient import TestClient

    from ouroboros import usage_accounting, usage_store
    from ouroboros.task_store import patch_document
    from ouroboros.usage_admission import task_money_snapshot

    queue, state, _workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    monkeypatch.setenv("TOTAL_BUDGET", "100")

    def pin_cap(task_id: str, limit: float = 10.0):
        binding = {"billing_group_id": task_id, "billing_group_limit_usd": limit,
                   "billing_group_limit_source": "initial_task_admission", "billing_group_limit_revision": "r1"}
        patch_document(tmp_path, task_id, lambda row: {**row, "billing_group": binding})
        return usage_accounting.UsageScope(drive_root=tmp_path, task_id=task_id, root_task_id=task_id,
                                           root_limit_usd=limit, source="test", **binding)

    task, _row = _parked(tmp_path, monkeypatch, task_id="strict-root", scope="root")
    open_scope = pin_cap("strict-root", 10.0)
    # #1487: a $25 unresolved bound beside $1 of known spend is exposure, not spending.
    with usage_accounting.usage_scope(open_scope):
        settled = usage_accounting.reserve_attempt(usage_accounting.AttemptRequest(
            model="m", provider="openai", reservation_usd=1.0))
        usage_accounting.mark_dispatched(settled)
        usage_accounting.settle_attempt(settled, {"prompt_tokens": 1}, cost_usd=1.0, cost_final=True)
        unresolved = usage_accounting.reserve_attempt(usage_accounting.AttemptRequest(
            model="m", provider="openai", reservation_usd=25.0))
        usage_accounting.mark_dispatched(unresolved)
        usage_accounting.settle_attempt(unresolved, {}, cost_usd=None, cost_final=False)
    usage_accounting._stash_root_accounting("strict-root", {"settled_usd": 1.0, "accounted_usd": 1.0}, 10.0)
    with TestClient(_wake_http_app(tmp_path)) as client, monkeypatch.context() as fault:
        fault.setattr(usage_store, "read", lambda *_a, **_k: (_ for _ in ()).throw(OSError("ledger unavailable")))
        response = client.post("/api/tasks/strict-root/resume")
    refused = response.json()
    assert response.status_code == 503 and refused["resume_refused"] is True
    assert refused["error"] == "root_accounting_unavailable" and refused["action"] == "retry_or_cancel"
    assert "cost accounting could not be read" in refused["message"]
    assert "_budget_pause" in task and "_budget_pause_resume" not in task

    spent_task, _spent_row = _parked(tmp_path, monkeypatch, task_id="strict-root-spent", scope="root")
    with usage_accounting.usage_scope(pin_cap("strict-root-spent", 10.0)):
        at_cap = usage_accounting.reserve_attempt(usage_accounting.AttemptRequest(
            model="m", provider="openai", reservation_usd=10.0))
        usage_accounting.mark_dispatched(at_cap)
        usage_accounting.settle_attempt(at_cap, {"prompt_tokens": 1}, cost_usd=10.0, cost_final=True)
    with TestClient(_wake_http_app(tmp_path)) as client:
        response = client.post("/api/tasks/strict-root-spent/resume")
    assert response.status_code == 409 and response.json()["error"] == "root_hard_cap_exhausted"
    assert "resume_refused" not in response.json()
    assert "_budget_pause" in spent_task and "_budget_pause_resume" not in spent_task

    snap = task_money_snapshot(tmp_path, task, "strict-root")
    assert snap["settled_usd"] == pytest.approx(1.0) and snap["accounted_usd"] == pytest.approx(26.0)
    assert queue.resume_budget_paused_task("strict-root")["ok"] is True
    assert "_budget_pause_resume" in task


def test_grant_is_revoked_when_money_vanishes_before_dispatch(tmp_path, monkeypatch):
    from ouroboros import budget_pause
    from supervisor.budget_resume import revoke_exact_budget_resume

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    task, _row = _parked(tmp_path, monkeypatch, task_id="revoke-1")
    assert queue.resume_budget_paused_task("revoke-1")["ok"] is True
    assert task["_budget_pause_resume"]["grant_generation"] == 1
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 0.0)
    monkeypatch.setattr("ouroboros.usage_admission.global_limit_refusals",  # the tick's answer: its route pays
                        lambda works, **_k: dict.fromkeys(works, True))
    sent = []
    workers.WORKERS[0] = affirm_ready(SimpleNamespace(wid=0, busy_task_id=None, reaping=False,
                                         in_q=SimpleNamespace(put=lambda t: sent.append(t))))
    workers.assign_tasks()
    assert sent == []
    assert task.get("_budget_pause", {}).get("exact_continuation") is True
    assert "_budget_pause_resume" not in task
    row = budget_pause.budget_pause_row(tmp_path, "revoke-1")
    assert row["state"] == budget_pause.STATE_PAUSED and row["grant"]["revoke_reason"] == "budget_exhausted_before_dispatch"
    assert revoke_exact_budget_resume(task, "again") is False  # nothing granted now
    # A stale copy of the revoked handoff can never revive the continuation.
    ctx, _limit = _loop_ctx(tmp_path, "revoke-1")
    with pytest.raises(ValueError):
        budget_pause.load_budget_pause(ctx, {"pause_id": row["pause_id"], "grant_id": row["grant"]["grant_id"]})


def test_granted_task_dispatches_with_original_started_at_and_paused_carrier(tmp_path, monkeypatch):
    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    task, row = _parked(tmp_path, monkeypatch, task_id="dispatch-1")
    assert queue.resume_budget_paused_task("dispatch-1")["ok"] is True
    sent = []
    workers.WORKERS[0] = affirm_ready(SimpleNamespace(wid=0, busy_task_id=None, reaping=False,
                                         in_q=SimpleNamespace(put=lambda t: sent.append(dict(t)))))
    workers.assign_tasks()
    assert [t["id"] for t in sent] == ["dispatch-1"]
    meta = workers.RUNNING["dispatch-1"]
    assert meta["started_at"] == pytest.approx(float(row["started_at"]))
    assert meta["budget_paused_sec"] > 0
    assert sent[0]["_budget_pause_resume"]["grant_id"]


def test_paused_row_survives_stale_snapshot_restore_without_waking(tmp_path, monkeypatch):
    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    task, _row = _parked(tmp_path, monkeypatch, task_id="stale-1")
    queue.persist_queue_snapshot(reason="test")
    workers.PENDING[:] = []
    snap_path = queue.QUEUE_SNAPSHOT_PATH
    snap = json.loads(snap_path.read_text())
    snap["ts"] = "2000-01-01T00:00:00+00:00"  # far older than any freshness window
    snap_path.write_text(json.dumps(snap))
    assert queue.restore_pending_from_snapshot() == 1
    assert workers.PENDING[0]["id"] == "stale-1"
    assert workers.PENDING[0]["_budget_pause"]["exact_continuation"] is True  # still paused, not dispatched


def test_restore_returns_undispatched_grant_to_its_pause(tmp_path, monkeypatch):
    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    task, _row = _parked(tmp_path, monkeypatch, task_id="restart-grant")
    assert queue.resume_budget_paused_task("restart-grant")["ok"] is True
    queue.persist_queue_snapshot(reason="test")
    workers.PENDING[:] = []
    assert queue.restore_pending_from_snapshot() == 1
    restored = workers.PENDING[0]
    assert "_budget_pause_resume" not in restored and restored["_budget_pause"]["exact_continuation"] is True


# --------------------------------------------------------------------------- loop-side resume

def test_resume_consumes_grant_restores_cognition_and_never_reexecutes(tmp_path, monkeypatch):
    from ouroboros import budget_pause, owner_wait

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    from tests import _budget_pause_exact_helpers as helpers
    original_ctx = helpers._loop_ctx

    def with_sent_disclosure(*args, **kwargs):
        context, limits = original_ctx(*args, **kwargs)
        limits.accumulated_usage["request_wire"] = {"applied_effort": "low", "original_requested_effort": "high"}
        return context, limits

    monkeypatch.setattr(helpers, "_loop_ctx", with_sent_disclosure)
    task, row = _parked(tmp_path, monkeypatch, task_id="loop-1")
    assert queue.resume_budget_paused_task("loop-1")["ok"] is True
    handoff = task["_budget_pause_resume"]
    ctx, _limit = _loop_ctx(tmp_path, "loop-1")
    ctx.budget_pause_resume = handoff
    tools = SimpleNamespace(_ctx=ctx)
    state_blob = budget_pause.load_budget_pause(ctx)
    assert state_blob["pause_id"] == row["pause_id"]
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a, **_k: (None, "max"))
    messages, trace, usage, seen = [], {}, {}, set()
    model, effort, use_local, mode, round_idx, plan = budget_pause.resume_paused_loop(
        tools, state_blob, messages, trace, usage, seen, budget_remaining_usd=5.0)
    assert (model, round_idx, mode) == ("m", 4, "max")
    assert effort == "high"  # restored original preference, independent of old wire disclosures
    assert usage["request_wire"]["applied_effort"] == "low"
    assert usage["cost"] == 1.25 and "execution_status" not in usage
    # The unanswered call is closed as UNKNOWN, not re-run, not declared un-run.
    unknown = [m for m in messages if m.get("role") == "tool" and m.get("tool_call_id") == "call_b"]
    assert len(unknown) == 1 and "UNKNOWN" in unknown[0]["content"] and "NOT re-executed" in unknown[0]["content"]
    notice = messages[-1]["content"]
    assert "budget pause" in notice
    # Custody is re-observed FRESH at the grant (owner Q8) and that reading rides the
    # row: the disclosure names it, never the pause-time summary. This drive holds no
    # delegated run at Resume time, so the pause row's stale "run-1" must NOT resurface.
    assert "Delegated runs this task holds (re-observed at this Resume):\n- none" in notice
    assert "run-1" not in notice
    assert "never start a second writer" not in notice, "nothing runs, so there is no writer to keep clear of"
    fresh = budget_pause.budget_pause_row(tmp_path, "loop-1")["external_runs"]
    assert fresh["custody_read"] == "ok" and fresh["runs"] == []
    consumed = budget_pause.budget_pause_row(tmp_path, "loop-1")
    assert consumed["state"] == budget_pause.STATE_RESUMED and consumed["grant"]["consumed_at"]
    assert not budget_pause.dispatch_fenced("loop-1")
    # A hard rail keeps both wrap-up reservations; only a graceful rail relaxes (Q10).
    assert ctx._budget_resume_last_fit_relaxed is False
    assert usage["budget_pause_resume"]["last_fit_relaxed"] is False
    assert usage["budget_pause_resume"]["grant_generation"] == 1
    # The grant is single-use: a second load refuses.
    with pytest.raises(ValueError):
        budget_pause.load_budget_pause(ctx, handoff)


def test_resume_labels_a_pause_time_run_list_as_not_re_observed(tmp_path, monkeypatch):
    """The other branch of the same disclosure: when the row carries no fresh reading,
    the checkpoint's pause-time copy is disclosed and NAMED as un-re-observed history —
    a stale list must never read as a current one."""
    from ouroboros import budget_pause, owner_wait

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    task, row = _parked(tmp_path, monkeypatch, task_id="loop-2")
    assert queue.resume_budget_paused_task("loop-2")["ok"] is True
    ctx, _limit = _loop_ctx(tmp_path, "loop-2")
    ctx.budget_pause_resume = task["_budget_pause_resume"]
    state_blob = budget_pause.load_budget_pause(ctx)
    # Drop the grant's fresh observation, keeping the checkpoint's pause-time copy.
    state_blob["_pause_row"] = {k: v for k, v in state_blob["_pause_row"].items()
                               if k != "external_runs"}
    state_blob["external_runs"] = {"runs": [{"run_id": "run-1", "state": "stop_requested",
                                            "stop_outcome": "requested"}]}
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a, **_k: (None, "max"))
    messages = []
    budget_pause.resume_paused_loop(SimpleNamespace(_ctx=ctx), state_blob, messages, {}, {}, set(),
                                   budget_remaining_usd=5.0)
    notice = messages[-1]["content"]
    assert "(as recorded at the pause, NOT re-observed)" in notice
    assert ("run-1: stop_requested (stop outcome: requested); it may still be running; never start a second writer over it"
            in notice)


def test_load_refuses_foreign_or_missing_grant(tmp_path, monkeypatch):
    from ouroboros import budget_pause

    ctx, _limit, pause = _pause(tmp_path, monkeypatch, task_id="grant-1")
    budget_pause.end_dispatch_fence("grant-1")
    with pytest.raises(ValueError):
        budget_pause.load_budget_pause(ctx, {"pause_id": pause["pause_id"], "grant_id": "forged"})


def test_graceful_rail_refreshes_planning_threshold_within_authorized_money(tmp_path, monkeypatch):
    from ouroboros import budget_pause, task_pacing
    from ouroboros import loop_budget

    ctx, _limit = _loop_ctx(tmp_path)
    ctx._cost_ceiling = task_pacing.CostCeiling(state="active", ceiling_usd=7.0, root_cap_usd=10.0,
                                                planning_margin_usd=3.0, basis="root_cap_minus_margin")
    ctx._accumulated_usage = {"cost": 8.0}
    # Every number is read from the AUTHORITATIVE ledger at Resume time: a fresh
    # wallet observation and a fresh, undegraded root-accounting read.
    monkeypatch.setattr(loop_budget, "_wrapup_global_remaining", lambda: 100.0)
    monkeypatch.setattr(loop_budget, "_loop_tree_accounting",
                        lambda **_k: {"settled_usd": 8.0, "accounted_usd": 8.0, "age_sec": 0.0})
    monkeypatch.setattr(task_pacing, "resolve_budget_profile", lambda _c: {"cost_hard_stop_pct": 50})
    disclosure = budget_pause._refresh_planning_threshold(ctx, budget_remaining_usd=100.0)
    assert disclosure["refreshed"] is True
    # The wallet is the ledger projection, never the dispatch-time number.
    assert disclosure["wallet_basis"] == "ledger_projection"
    assert disclosure["global_remaining_usd"] == 100.0
    # This tree read carries no cap of its own, so the start-of-task cap stands and
    # its provenance is disclosed rather than assumed.
    assert disclosure["root_cap_usd"] == 10.0 and disclosure["root_cap_basis"] == "start_of_task"
    # min(cap - spent = 2, 50% of global remaining = 50) added on top of spend: no immediate re-pause.
    assert ctx._cost_ceiling.ceiling_usd == pytest.approx(10.0)
    assert ctx._cost_ceiling.root_cap_usd == 10.0 and ctx._cost_ceiling.basis.startswith("owner_resume_refresh")
    # The hard tree cap is untouched by the refresh: spend AT the cap leaves no
    # authorized room, and the owner's explicit act cannot invent any.
    ctx._accumulated_usage = {"cost": 10.0}
    monkeypatch.setattr(loop_budget, "_loop_tree_accounting",
                        lambda **_k: {"settled_usd": 10.0, "accounted_usd": 10.0, "age_sec": 0.0})
    spent = budget_pause._refresh_planning_threshold(ctx, budget_remaining_usd=100.0)
    assert spent["refreshed"] is False and spent["reason"] == "no_authorized_room"


def test_resume_refresh_follows_a_mid_run_cap_raise_on_a_disabled_ceiling(tmp_path, monkeypatch):
    """#4267 area C: Q10 keeps an ordinary work's ceiling disarmed on Resume, but the
    hard cap it started under may since have moved — an amendment raises it, a late
    billing correction lowers it; one fresh observation in either direction, the stop
    itself never re-arms; an unknown ceiling keeps its gap (P1)."""
    from ouroboros import budget_pause, loop_budget, task_pacing

    ctx, _limit = _loop_ctx(tmp_path)
    ctx._cost_ceiling = task_pacing.CostCeiling(state=task_pacing.COST_CEILING_DISABLED,
                                                 root_cap_usd=10.0, basis="no_default_cost_stop")
    monkeypatch.setattr(loop_budget, "_loop_tree_accounting",
                        lambda **_k: {"settled_usd": 11.0, "accounted_usd": 11.0,
                                      "root_limit_usd": 15.0, "age_sec": 0.0})
    disclosure = budget_pause._refresh_planning_threshold(ctx, budget_remaining_usd=100.0)
    assert disclosure == {"refreshed": False, "reason": "no_ceiling",
                          "ceiling_state": task_pacing.COST_CEILING_DISABLED,
                          "ceiling_basis": "no_default_cost_stop"}
    assert ctx._cost_ceiling.state == task_pacing.COST_CEILING_DISABLED
    assert ctx._cost_ceiling.root_cap_usd == 15.0 and ctx._cost_ceiling.ceiling_usd is None
    # A cap first recorded after start is seen; an observation without a limit changes nothing.
    ctx._cost_ceiling = task_pacing.CostCeiling(state=task_pacing.COST_CEILING_DISABLED,
                                                 root_cap_usd=None, basis="no_finite_budget")
    budget_pause._refresh_planning_threshold(ctx, budget_remaining_usd=100.0)
    assert ctx._cost_ceiling.root_cap_usd == 15.0
    monkeypatch.setattr(loop_budget, "_loop_tree_accounting",
                        lambda **_k: {"settled_usd": 11.0, "accounted_usd": 11.0})
    ctx._cost_ceiling = task_pacing.CostCeiling(state=task_pacing.COST_CEILING_DISABLED,
                                                 root_cap_usd=10.0, basis="no_default_cost_stop")
    budget_pause._refresh_planning_threshold(ctx, budget_remaining_usd=100.0)
    assert ctx._cost_ceiling.root_cap_usd == 10.0
    # A late billing correction lowers the effective cap: the fresh figure wins in either
    # direction, the stop itself never re-arms (Q10, #4267 area C).
    monkeypatch.setattr(loop_budget, "_loop_tree_accounting",
                        lambda **_k: {"settled_usd": 11.0, "accounted_usd": 11.0,
                                      "root_limit_usd": 8.0, "age_sec": 0.0})
    budget_pause._refresh_planning_threshold(ctx, budget_remaining_usd=100.0)
    assert ctx._cost_ceiling.root_cap_usd == 8.0 and ctx._cost_ceiling.ceiling_usd is None
    # An unknown ceiling never takes a number from the observation: the gap stays a gap.
    ctx._cost_ceiling = task_pacing.CostCeiling(state=task_pacing.COST_CEILING_UNKNOWN,
                                                 root_cap_usd=None, basis="resolution_error")
    budget_pause._refresh_planning_threshold(ctx, budget_remaining_usd=100.0)
    assert ctx._cost_ceiling.root_cap_usd is None


def test_threshold_refresh_refuses_every_unknown_or_stale_money_fact(tmp_path, monkeypatch):
    """Negative (owner Q10): unknown money is NOT room. A wallet the ledger cannot
    answer, a degraded or stale tree read and unknown tree spend each REFUSE the
    refresh, and the dispatch-time number is only ever DISCLOSED, never spent."""
    from ouroboros import budget_pause, loop_budget, task_pacing

    ctx, _limit = _loop_ctx(tmp_path)

    def _ceiling():
        return task_pacing.CostCeiling(state="active", ceiling_usd=7.0, root_cap_usd=10.0,
                                       planning_margin_usd=3.0, basis="root_cap_minus_margin")

    monkeypatch.setattr(task_pacing, "resolve_budget_profile", lambda _c: {"cost_hard_stop_pct": 50})
    # No ceiling at all: there is no threshold to move.
    ctx._cost_ceiling = None
    assert budget_pause._refresh_planning_threshold(ctx, budget_remaining_usd=100.0) == {
        "refreshed": False, "reason": "no_ceiling"}
    # The ledger cannot answer the wallet: the dispatch-time value is DISCLOSED only.
    ctx._cost_ceiling = _ceiling()
    ctx._accumulated_usage = {"cost": 8.0}
    monkeypatch.setattr(loop_budget, "_wrapup_global_remaining", lambda: None)
    monkeypatch.setattr(loop_budget, "_loop_tree_accounting",
                        lambda **_k: {"settled_usd": 8.0, "accounted_usd": 8.0, "age_sec": 0.0})
    assert budget_pause._refresh_planning_threshold(ctx, budget_remaining_usd=100.0) == {
        "refreshed": False, "reason": "wallet_unavailable", "wallet_basis": "ledger_unavailable",
        "dispatch_time_remaining_usd": 100.0}
    assert ctx._cost_ceiling.ceiling_usd == 7.0  # the paused threshold is untouched
    # With a fresh wallet, every unusable TREE read still refuses.
    monkeypatch.setattr(loop_budget, "_wrapup_global_remaining", lambda: 100.0)
    for tree, reason in (
        (None, "tree_spend_unavailable"),
        ({"settled_usd": 8.0, "accounted_usd": 8.0, "age_sec": 0.0, "integrity_degraded": True}, "tree_accounting_degraded"),
        ({"settled_usd": None, "accounted_usd": None, "age_sec": 0.0}, "tree_spend_unknown"),
    ):
        ctx._cost_ceiling = _ceiling()
        monkeypatch.setattr(loop_budget, "_loop_tree_accounting", lambda _t=tree, **_k: _t)
        refused = budget_pause._refresh_planning_threshold(ctx, budget_remaining_usd=100.0)
        assert refused["refreshed"] is False and refused["reason"] == reason
        assert ctx._cost_ceiling.ceiling_usd == 7.0


def test_threshold_refresh_reads_the_ledger_now_never_a_cached_snapshot(tmp_path, monkeypatch):
    """Negative then positive (owner Q10): the tree read is STRICT. A root snapshot
    cached a moment ago (an earlier display refresh, a reservation) is not room
    when the ledger cannot answer NOW; the same call with a working ledger reads
    the fresh number and moves the threshold within it."""
    from ouroboros import budget_pause, loop_budget, task_pacing, usage_accounting
    from ouroboros.usage_accounting import UsageScope, usage_scope

    ctx, _limit = _loop_ctx(tmp_path)
    ctx._cost_ceiling = task_pacing.CostCeiling(state="active", ceiling_usd=7.0, root_cap_usd=10.0,
                                                planning_margin_usd=3.0, basis="root_cap_minus_margin")
    ctx._accumulated_usage = {"cost": 8.0}
    monkeypatch.setattr(task_pacing, "resolve_budget_profile", lambda _c: {"cost_hard_stop_pct": 50})
    monkeypatch.setattr(loop_budget, "_wrapup_global_remaining", lambda: 100.0)
    usage_accounting._stash_root_accounting("q10-root", {"settled_usd": 8.0, "accounted_usd": 8.0}, 10.0)  # fresh, 0-age display cache
    monkeypatch.setattr(usage_accounting, "usage_projection",
                        lambda *_a, **_k: (_ for _ in ()).throw(OSError("ledger unavailable")))
    with usage_scope(UsageScope(drive_root=tmp_path, task_id="q10-task", root_task_id="q10-root")):
        refused = budget_pause._refresh_planning_threshold(ctx, budget_remaining_usd=100.0)
        assert refused == {"refreshed": False, "reason": "tree_spend_unavailable", "wallet_basis": "ledger_projection"}
        assert ctx._cost_ceiling.ceiling_usd == 7.0
        monkeypatch.setattr(usage_accounting, "usage_projection",
                            lambda *_a, **_k: {"settled_usd": 8.0, "accounted_usd": 8.0, "limit_usd": 10.0})
        granted = budget_pause._refresh_planning_threshold(ctx, budget_remaining_usd=100.0)
    assert granted["refreshed"] is True and granted["root_cap_basis"] == "root_accounting"
    assert ctx._cost_ceiling.ceiling_usd == pytest.approx(10.0)


# --------------------------------------------------------------------------- gateway / UI facts

def test_state_phase_budget_pausing_reads_the_durable_row(tmp_path, monkeypatch):
    from ouroboros import budget_pause
    from ouroboros.work_stop import row_pausing

    ctx, _limit, _pause_row = _pause(tmp_path, monkeypatch, task_id="phase-1")
    budget_pause.end_dispatch_fence("phase-1")
    row = {"_attempt": 1, "budget_drive_root": str(tmp_path)}
    assert row_pausing(tmp_path, row, "phase-1") is True
    assert row_pausing(tmp_path, {"_attempt": 2}, "phase-1") is False
    assert row_pausing(tmp_path, {"_attempt": 1}, "absent") is False


def test_resume_child_tool_only_targets_own_children(monkeypatch):
    from ouroboros.tools import join_ledger

    ctx = SimpleNamespace(task_id="parent-1", task_metadata={})
    monkeypatch.setattr(join_ledger, "_status_drive_root", lambda _c: pathlib.Path("/tmp"))
    monkeypatch.setattr(join_ledger, "_is_own_child", lambda _c, _r, tid, **_kw: tid == "child-x")
    monkeypatch.setattr(join_ledger, "_publish_tool_result", lambda _c, result: result.text)
    monkeypatch.setattr(join_ledger, "_record_child_decision_beacon", lambda *_a, **_k: None)
    emitted = []
    monkeypatch.setattr("ouroboros.tools.control_events._emit_control_event",
                        lambda _c, evt: (emitted.append(evt) or "live"))
    assert "not a child" in join_ledger._resume_child_task(ctx, "stranger-1", "why")
    text = join_ledger._resume_child_task(ctx, "child-x", "still needed")
    assert "Resume requested" in text and "REQUEST" in text
    assert emitted[0]["type"] == "budget_resume_child" and emitted[0]["requested_by"] == "parent-1"


def test_resume_child_task_is_policy_covered_and_exposed_beside_its_own_family():
    """F7: the Q9 selection verb was registered but named nowhere else — it fell
    through to the default LLM safety check, was invisible in the round-one
    envelope and to delegated children (who must select their OWN paused
    children), and was not withheld from a consciousness wake at Observe, which
    may not start work. It is declared beside ``cancel_task``, the verb whose
    authority it mirrors; the supervisor still re-checks lineage and the root's
    live grant, so no owner authority is widened."""
    from ouroboros import safety
    from ouroboros import tool_capabilities as caps
    from ouroboros.consciousness_authority import disabled_tools_for
    from ouroboros.tools import join_ledger

    assert any(entry.name == "resume_child_task" for entry in join_ledger.get_tools())
    assert safety.TOOL_POLICY["resume_child_task"] == safety.POLICY_SKIP
    for names in (caps.LOCAL_READONLY_SUBAGENT_TOOL_NAMES,
                  caps.ACTING_SUBAGENT_TOOL_NAMES):
        assert "cancel_task" in names  # the family it belongs to
        assert "resume_child_task" in names
    # It STARTS work, so an Observe-level wake does without it (В10').
    assert "resume_child_task" in caps.OBSERVE_WORLD_MUTATION_TOOLS
    assert "resume_child_task" in disabled_tools_for("observe")
    assert "resume_child_task" not in disabled_tools_for("full")


# --------------------------------------------------------------------------- consumption publication holds

def _granted_loop(tmp_path, monkeypatch, task_id):
    from ouroboros import budget_pause, owner_wait

    queue, state, _workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    task, row = _parked(tmp_path, monkeypatch, task_id=task_id)
    assert queue.resume_budget_paused_task(task_id)["ok"] is True
    ctx, _limit = _loop_ctx(tmp_path, task_id)
    ctx.budget_pause_resume = task["_budget_pause_resume"]
    state_blob = budget_pause.load_budget_pause(ctx)
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a, **_k: (None, "max"))
    return budget_pause, ctx, state_blob, row


def test_failed_grant_consumption_publication_holds_then_consumes_never_terminalizes(tmp_path, monkeypatch):
    """#1196 review finding 2: a raise from the state=resumed/consumed_at write used
    to leave ``resume_paused_loop`` on the generic loop exception path and end in
    FAILED (``_task_exception_terminal``). A publication that fails HOLDS — typed,
    nonterminal, retrying the SAME compare-and-set — and consumes once it lands."""
    budget_pause, ctx, state_blob, _row = _granted_loop(tmp_path, monkeypatch, "consume-hold")
    real = budget_pause.set_budget_pause
    failures = {"left": 2}

    def flaky(*args, **kwargs):
        if failures["left"] > 0:
            failures["left"] -= 1
            raise OSError("disk full")
        return real(*args, **kwargs)

    monkeypatch.setattr(budget_pause, "set_budget_pause", flaky)
    published = []
    monkeypatch.setattr(budget_pause, "_publish_hold", lambda _ctx, hold: published.append(dict(hold)))
    usage = {}
    budget_pause.resume_paused_loop(SimpleNamespace(_ctx=ctx), state_blob, [], {}, usage, set(),
                                   budget_remaining_usd=5.0)
    consumed = budget_pause.budget_pause_row(tmp_path, "consume-hold")
    assert consumed["state"] == budget_pause.STATE_RESUMED and consumed["grant"]["consumed_at"]
    assert "budget_pause_hold" not in usage and "execution_status" not in usage
    assert [hold["hold_reason"] for hold in published] == [budget_pause.HOLD_GRANT_CONSUMPTION_UNWRITABLE]
    assert published[0]["state"] == budget_pause.STATE_RESUME_GRANTED and "OSError" in published[0]["error"]


def test_grant_consumption_hold_ended_by_control_retains_the_grant_and_checkpoint(tmp_path, monkeypatch):
    from ouroboros.model_wait import ModelWaitInterrupted
    from tests._budget_pause_exact_helpers import _controls

    budget_pause, ctx, state_blob, row = _granted_loop(tmp_path, monkeypatch, "consume-stop")

    def unwritable(*_args, **_kwargs):
        raise OSError("read-only drive")

    monkeypatch.setattr(budget_pause, "set_budget_pause", unwritable)
    monkeypatch.setattr(budget_pause, "_hold_control_reason", _controls("", "deadline"))
    usage = {}
    with pytest.raises(ModelWaitInterrupted) as raised:
        budget_pause.resume_paused_loop(SimpleNamespace(_ctx=ctx), state_blob, [], {}, usage, set(),
                                       budget_remaining_usd=5.0)
    assert raised.value.control_reason == "deadline"
    durable = budget_pause.budget_pause_row(tmp_path, "consume-stop")
    grant = state_blob["_pause_row"]["grant"]
    # Grant and checkpoint identities are exactly what the row carried: nothing consumed, nothing rewritten.
    assert durable["state"] == budget_pause.STATE_RESUME_GRANTED
    assert durable["grant"]["grant_id"] == grant["grant_id"] and not durable["grant"].get("consumed_at")
    assert durable["source_ref"] == row["source_ref"] and durable["pause_id"] == row["pause_id"]
    assert usage["budget_pause_hold"]["hold_reason"] == budget_pause.HOLD_GRANT_CONSUMPTION_UNWRITABLE
    assert usage["budget_pause_hold"]["ended_by"] == "deadline"
    assert usage["exact_pause_unavailable"] == "hold_ended_by_control"


def test_grant_consumption_over_a_revoked_grant_reparks_under_the_live_pause(tmp_path, monkeypatch):
    budget_pause, ctx, state_blob, row = _granted_loop(tmp_path, monkeypatch, "consume-revoked")
    live = budget_pause.budget_pause_row(tmp_path, "consume-revoked")
    budget_pause.set_budget_pause(tmp_path, "consume-revoked", {
        **live, "state": budget_pause.STATE_PAUSED, "grant": {**live["grant"], "revoked_at": time.time()}})
    usage = {}
    with pytest.raises(budget_pause.BudgetPauseRequested) as raised:
        budget_pause.resume_paused_loop(SimpleNamespace(_ctx=ctx), state_blob, [], {}, usage, set(),
                                       budget_remaining_usd=5.0)
    assert raised.value.pause["pause_id"] == row["pause_id"]
    assert raised.value.pause["state"] == budget_pause.STATE_PAUSED and "budget_pause_hold" not in usage


@pytest.mark.parametrize("stamp", ["", "not-a-timestamp"])
def test_paused_row_survives_a_snapshot_with_an_invalid_timestamp_while_ordinary_rows_do_not(
        tmp_path, monkeypatch, stamp):
    """#1196 review finding 6: a readable snapshot with valid paused rows but a
    missing/invalid ``ts`` returned zero before ``_retain_snapshot_pending`` ran,
    so no paused carrier was restored and Resume answered task_not_pending over
    an intact durable checkpoint. Timestamp validity gates ORDINARY rows only."""
    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _parked(tmp_path, monkeypatch, task_id="ts-paused")
    workers.PENDING.append({"id": "ts-ordinary", "type": "task", "chat_id": 0, "_attempt": 1, "text": "x"})
    queue.persist_queue_snapshot(reason="test")
    workers.PENDING[:] = []
    alive = queue.QUEUE_SNAPSHOT_PATH.with_name("queue.alive")
    snap = json.loads(alive.read_text(encoding="utf-8"))
    if stamp:
        snap["ts"] = stamp
    else:
        snap.pop("ts", None)
    alive.write_text(json.dumps(snap), encoding="utf-8")
    assert queue.restore_pending_from_snapshot() == 1
    assert [task["id"] for task in workers.PENDING] == ["ts-paused"]
    assert workers.PENDING[0]["_budget_pause"]["exact_continuation"] is True  # retained, not woken
    rows = [json.loads(line) for line in (tmp_path / "logs" / "supervisor.jsonl").read_text().splitlines()]
    assert any(row["type"] == "queue_restore_snapshot_timestamp_invalid" for row in rows)


# --------------------------------------------------------------------------- public status plane

def test_public_status_of_a_paused_forked_root_is_the_pause_not_the_replicas_running(tmp_path, monkeypatch):
    """S30's public red (#1196): a forked root's worker mirror (its child drive's
    ``running`` row, blank cost planes) was overlaid on the canonical ``scheduled``
    row, and the queue merge preferred ``running`` over the PENDING carrier. The
    canonical row carrying a LIVE pause owns its lifecycle and accounting planes
    (the park writes the ledger-derived cost fields onto it), and a PENDING row
    parked under a ``_budget_pause`` marker is never ``running``."""
    from ouroboros import budget_pause
    from ouroboros.task_results import STATUS_RUNNING, STATUS_SCHEDULED, load_task_result, write_task_result
    from ouroboros.task_status import load_effective_task_result
    from supervisor.events import _handle_budget_pause

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    child_drive = tmp_path / "state" / "headless_tasks" / "forked-1" / "data"
    # The canonical row of a forked root names its child drive (agent.py binds it at start).
    write_task_result(tmp_path, "forked-1", STATUS_RUNNING, child_drive_root=str(child_drive),
                      budget_drive_root=str(tmp_path), result="Task is running.")
    _ctx, _limit, pause = _pause(tmp_path, monkeypatch, task_id="forked-1")
    budget_pause.end_dispatch_fence("forked-1")
    task = {"id": "forked-1", "type": "task", "chat_id": 0, "root_task_id": "forked-1", "_attempt": 1,
            "budget_drive_root": str(tmp_path), "child_drive_root": str(child_drive)}
    workers.RUNNING["forked-1"] = {"task": task, "worker_id": 0, "attempt": 1}
    workers.WORKERS[0] = SimpleNamespace(busy_task_id="forked-1")
    sctx = _supervisor_ctx(tmp_path, workers, queue, [], [])
    sctx.persist_queue_snapshot = queue.persist_queue_snapshot  # the REAL snapshot: the reader opens it
    _handle_budget_pause({**budget_pause.pause_event(task, pause), "worker_id": 0}, sctx)
    workers.WORKERS.clear()
    # The worker's pre-pause mirror on the child drive: still ``running``, blank cost planes.
    write_task_result(child_drive, "forked-1", STATUS_RUNNING, result="Task is running.",
                      total_rounds=None, accounted_upper_bound_usd=None)
    authority = load_task_result(tmp_path, "forked-1")
    assert authority["status"] == STATUS_SCHEDULED and authority["reason_code"] == budget_pause.REASON_CODE
    # Written at the park from the ledger: an int, never the mirror's None.
    assert authority["total_rounds"] == 0 and authority["cost_accounting_status"] == "available"
    assert load_task_result(child_drive, "forked-1")["status"] == STATUS_RUNNING  # the mirror IS stale
    for materialize in (False, True):
        effective = load_effective_task_result(tmp_path, "forked-1", materialize_artifacts=materialize)
        assert effective["status"] == STATUS_SCHEDULED, (materialize, effective["status"])
        assert effective["reason_code"] == budget_pause.REASON_CODE
        assert effective["resource_limit"]["status"] == budget_pause.STATUS_PAUSED_EXACT
        assert effective["total_rounds"] == 0 and effective["cost_accounting_status"] == "available"
        assert effective["budget_pause"]["state"] == budget_pause.STATE_PAUSED
        assert "paused exactly" in effective["result"]
    # The queue merge alone (the window between the persisted snapshot and the
    # status write, or a stale ``running`` authority mirror): the PENDING carrier
    # under its ``_budget_pause`` marker is not running.
    write_task_result(tmp_path, "forked-1", STATUS_RUNNING)  # forward progress, not a blocked regression
    assert load_task_result(tmp_path, "forked-1")["status"] == STATUS_RUNNING
    assert load_effective_task_result(tmp_path, "forked-1", materialize_artifacts=False)["status"] == STATUS_SCHEDULED
    # Terminal still wins over the carrier, as before.
    from ouroboros.task_status import _merge_queue_status

    assert _merge_queue_status("completed", "scheduled", workers.PENDING[0]) == "completed"
    assert _merge_queue_status("running", "scheduled", {"id": "plain"}) == "running"  # the requeue race, unchanged
    # Astra run-e0bb1ca3487c A2/A3: only a TYPED marker (bool exact_continuation)
    # is a pause; {} or a truthy string is malformed metadata, not a pause.
    for malformed in ({"_budget_pause": {}}, {"_budget_pause": {"exact_continuation": "false"}},
                      {"_budget_pause": "paused"}):
        assert _merge_queue_status("running", "scheduled", {"id": "x", **malformed}) == "running", malformed
    assert _merge_queue_status("running", "scheduled", {"id": "x", "_budget_pause": {"exact_continuation": False}}) == "scheduled"
    from supervisor.queue_snapshot import _exact_pause_row

    assert _exact_pause_row({"_budget_pause": {"exact_continuation": True}})
    assert not _exact_pause_row({"_budget_pause": {"exact_continuation": "false"}})
    assert not _exact_pause_row({"_budget_pause": {"exact_continuation": 1}})
    # Astra C1: a replica that already reached a TERMINAL status is the child's
    # real outcome; a canonical pause the copyback has not yet cleared never
    # hides it (only the stale nonterminal ``running`` mirror yields).
    write_task_result(tmp_path, "forked-1", STATUS_SCHEDULED, reason_code=budget_pause.REASON_CODE)
    write_task_result(child_drive, "forked-1", "completed", result="FINAL ANSWER: done", error="")
    effective = load_effective_task_result(tmp_path, "forked-1", materialize_artifacts=False)
    assert effective["status"] == "completed" and effective["result"] == "FINAL ANSWER: done"


def test_park_publishes_an_unavailable_cost_projection_over_stale_amounts(tmp_path, monkeypatch):
    """Astra run-e0bb1ca3487c A4: a failed ledger reconstruction returns the
    explicit unavailable projection; the park publishes it too, so an older
    ``available`` amount cannot survive the failed refresh merged in."""
    from ouroboros import budget_pause
    from ouroboros.task_results import STATUS_RUNNING, load_task_result, write_task_result
    from supervisor import events_budget
    from supervisor.events import _handle_budget_pause

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    write_task_result(tmp_path, "stale-1", STATUS_RUNNING, budget_drive_root=str(tmp_path),
                      accounted_upper_bound_usd=7.5, total_rounds=9, cost_accounting_status="available")
    _ctx, _limit, pause = _pause(tmp_path, monkeypatch, task_id="stale-1")
    budget_pause.end_dispatch_fence("stale-1")
    from supervisor import state as sup_state

    def _broken(task_id, fields=False, drive_root=None):
        assert fields
        return {"cost_accounting_status": "unavailable", "cost_final": False,
                "cost_accounting_error": "ledger_unavailable", "accounted_upper_bound_usd": None,
                "total_rounds": None, "ledger_integrity_degraded": True}

    monkeypatch.setattr(sup_state, "reconstruct_task_cost", _broken)
    task = {"id": "stale-1", "type": "task", "chat_id": 0, "root_task_id": "stale-1", "_attempt": 1,
            "budget_drive_root": str(tmp_path)}
    workers.RUNNING["stale-1"] = {"task": task, "worker_id": 0, "attempt": 1}
    workers.WORKERS[0] = SimpleNamespace(busy_task_id="stale-1")
    sctx = _supervisor_ctx(tmp_path, workers, queue, [], [])
    _handle_budget_pause({**budget_pause.pause_event(task, pause), "worker_id": 0}, sctx)
    workers.WORKERS.clear()
    row = load_task_result(tmp_path, "stale-1")
    assert row["reason_code"] == budget_pause.REASON_CODE, events_budget
    assert row["cost_accounting_status"] == "unavailable"
    assert row["accounted_upper_bound_usd"] is None and row["total_rounds"] is None


# --------------------------------------------------------------------------- shutdown: the pause survives the epoch

SERVER_SHUTDOWN_REASON = ("Server shut down (external stop/restart signal) before this task "
                          "finished; the task was interrupted, not a worker crash.")


def _shutdown_pool(workers, monkeypatch):
    """Bind the pool's terminal ``task_done`` bus to a list (no real event queue)."""
    events: list = []
    monkeypatch.setattr(workers, "_EVENT_Q_SHUTDOWN", False, raising=False)
    monkeypatch.setattr(workers, "get_event_q", lambda: SimpleNamespace(put=events.append), raising=False)
    return events


def test_graceful_shutdown_leaves_an_exact_pause_carrier_and_its_row_untouched(tmp_path, monkeypatch):
    """The lifespan teardown's ``kill_workers`` (no ``preserve_pending`` outside a
    managed update) drains PENDING and cancels every row as interrupted work. An
    exact mid-run pause is saved work of the same id, not interrupted work: its
    carrier stays PENDING with its marker, its durable row stays ``paused``, no
    task_done is published, the final snapshot still carries it, and the next
    boot parks the same id again, unheld (#1196: a pause survives the epoch)."""
    from ouroboros import budget_pause
    from ouroboros.task_results import STATUS_CANCELLED, STATUS_SCHEDULED, load_task_result, write_task_result
    from supervisor.events_budget import budget_hold_fact

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    events = _shutdown_pool(workers, monkeypatch)
    carrier, _row = _parked(tmp_path, monkeypatch, task_id="epoch-paused")
    write_task_result(tmp_path, "epoch-paused", STATUS_SCHEDULED, reason_code=budget_pause.REASON_CODE)
    write_task_result(tmp_path, "epoch-plain", STATUS_SCHEDULED)
    workers.PENDING.append({"id": "epoch-plain", "type": "task", "chat_id": 0, "_attempt": 1, "text": "x"})

    workers.kill_workers(force=True, terminal_status="cancelled", result_reason=SERVER_SHUTDOWN_REASON)

    assert [row["id"] for row in workers.PENDING] == ["epoch-paused"]
    kept = workers.PENDING[0]
    assert kept["_budget_pause"]["exact_continuation"] is True and not kept.get("_terminalization_retry")
    row = load_task_result(tmp_path, "epoch-paused")
    assert row["status"] == STATUS_SCHEDULED and row["budget_pause"]["state"] == budget_pause.STATE_PAUSED
    assert row["budget_pause"]["pause_id"] == carrier["_budget_pause"]["checkpoint"]["pause_id"]
    assert [e["task_id"] for e in events if e.get("type") == "task_done"] == ["epoch-plain"]
    assert load_task_result(tmp_path, "epoch-plain")["status"] == STATUS_CANCELLED
    snap = json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text())
    assert [r["id"] for r in snap["pending"]] == ["epoch-paused"] and snap["running"] == []
    assert snap["pending"][0]["task"]["_budget_pause"]["exact_continuation"] is True
    rows = [json.loads(line) for line in (tmp_path / "logs" / "supervisor.jsonl").read_text().splitlines()]
    cleanup = [r for r in rows if r["type"] == "zombie_prevention_cleanup"][-1]
    assert cleanup["drained_pending"] == ["epoch-plain"] and cleanup["retained_budget_paused"] == ["epoch-paused"]
    # The next boot: the restore re-validates the durable authority and parks the same id, unheld.
    workers.PENDING[:] = []
    assert queue.restore_pending_from_snapshot() == 1
    restored = workers.PENDING[0]
    assert restored["id"] == "epoch-paused" and restored["_budget_pause"]["exact_continuation"] is True
    assert budget_hold_fact(restored) is None
    assert load_task_result(tmp_path, "epoch-paused")["budget_pause"]["state"] == budget_pause.STATE_PAUSED


def test_planned_shutdown_keeps_a_paused_child_of_an_interrupted_root_and_drops_its_unstarted_sibling(
        tmp_path, monkeypatch):
    """``kill_workers(preserve_pending=True)`` cancels the never-started children of
    an interrupted root (``pending_parent_interrupted``). A child parked under its
    exact pause is saved work, not a child that did not start: it stays."""
    from ouroboros import budget_pause
    from ouroboros.task_results import STATUS_CANCELLED, STATUS_RUNNING, STATUS_SCHEDULED, load_task_result, write_task_result

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    events = _shutdown_pool(workers, monkeypatch)
    write_task_result(tmp_path, "root-live", STATUS_RUNNING, chat_id=0)
    workers.RUNNING["root-live"] = {"task": {"id": "root-live", "type": "task", "chat_id": 0,
                                             "root_task_id": "root-live"}, "worker_id": 0, "attempt": 1}
    _parked(tmp_path, monkeypatch, task_id="child-paused", root_task_id="root-live",
            extra={"parent_task_id": "root-live", "delegation_role": "subagent"})
    write_task_result(tmp_path, "child-fresh", STATUS_SCHEDULED, chat_id=0)
    workers.PENDING.append({"id": "child-fresh", "type": "task", "chat_id": 0, "_attempt": 1, "text": "x",
                            "parent_task_id": "root-live", "root_task_id": "root-live"})

    workers.kill_workers(force=True, terminal_status="cancelled", result_reason=SERVER_SHUTDOWN_REASON,
                         preserve_pending=True)

    assert [row["id"] for row in workers.PENDING] == ["child-paused"]
    assert workers.PENDING[0]["_budget_pause"]["exact_continuation"] is True
    assert not workers.PENDING[0].get("_terminalization_retry")
    assert load_task_result(tmp_path, "root-live")["status"] == STATUS_CANCELLED
    assert load_task_result(tmp_path, "child-fresh")["status"] == STATUS_CANCELLED
    assert load_task_result(tmp_path, "child-paused")["budget_pause"]["state"] == budget_pause.STATE_PAUSED
    assert sorted(e["task_id"] for e in events if e.get("type") == "task_done") == ["child-fresh", "root-live"]


def test_unplanned_stop_restore_keeps_a_paused_child_of_a_fenced_root_and_marks_its_unstarted_sibling(
        tmp_path, monkeypatch):
    """The unplanned door (#1104): restore fences the snapshot's RUNNING root and
    hands its never-started PENDING children the ``pending_parent_interrupted``
    marker. The paused child keeps its exact marker instead, unmarked and unheld."""
    from ouroboros.task_results import STATUS_RUNNING, write_task_result
    from supervisor.events_budget import budget_hold_fact

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    write_task_result(tmp_path, "root-live", STATUS_RUNNING, chat_id=0)
    _parked(tmp_path, monkeypatch, task_id="child-paused", root_task_id="root-live",
            extra={"parent_task_id": "root-live", "delegation_role": "subagent"})
    write_task_result(tmp_path, "child-fresh", "scheduled", chat_id=0)
    workers.PENDING.append({"id": "child-fresh", "type": "task", "chat_id": 0, "_attempt": 1, "text": "x",
                            "parent_task_id": "root-live", "root_task_id": "root-live"})
    queue.persist_queue_snapshot(reason="test")
    snap = json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text())
    snap["running"] = [{"id": "root-live", "task": {"id": "root-live", "chat_id": 0}}]
    queue.QUEUE_SNAPSHOT_PATH.write_text(json.dumps(snap))
    workers.PENDING[:] = []

    fenced: list = []
    assert queue.restore_pending_from_snapshot(terminalized=fenced) == 1
    assert fenced == ["root-live"]
    by_id = {str(row["id"]): row for row in workers.PENDING}
    assert set(by_id) == {"child-paused", "child-fresh"}
    assert by_id["child-fresh"]["_terminalization_retry"]["trigger"] == "pending_parent_interrupted"
    paused = by_id["child-paused"]
    assert paused["_budget_pause"]["exact_continuation"] is True
    # (the snapshot whitelist round-trips the key as None; a marker is a dict)
    assert not paused.get("_terminalization_retry") and budget_hold_fact(paused) is None
    rows = [json.loads(line) for line in (tmp_path / "logs" / "supervisor.jsonl").read_text().splitlines()]
    restored = [row for row in rows if row["type"] == "queue_restored_from_snapshot"][-1]
    assert restored["pending_parent_interrupted"] == ["child-fresh"]


def test_exact_resume_observes_a_known_sleep_and_decides_on_the_same_facts(tmp_path, monkeypatch):
    """Every saved reason is observed at Resume, a known sleep included. Whether the observation also
    asks unconfirmed runs to stop (``request_stop``) changes none of the facts the grant decides on:
    the fence it was read under, the money refusal of an ordinary start and the start's own row."""
    from ouroboros import budget_pause, owner_pause
    from supervisor import budget_resume, continuation_admission

    start = {"run_id": "", "state": "requested", "stop_outcome": "pending_invocation_unbound",
             "ordinary_start": {"choice_id": "delegate_start:root/child/inv"}}
    observed = []

    def observe(root, task_id, **kwargs):
        observed.append((task_id, kwargs.pop("request_stop")))
        return {"custody_read": "ok", "runs": [dict(start)]}

    monkeypatch.setattr(budget_pause, "observe_task_runs", observe)
    monkeypatch.setattr(owner_pause, "read_fence", lambda *_a, **_kw: {})
    monkeypatch.setattr(continuation_admission, "action_writers", lambda *_a, **_kw: [])
    monkeypatch.setattr(budget_resume, "_root_money_refusal", lambda *_a: {"ok": False, "error": "root_budget"})
    facts = {}
    for reason in ("budget", "sleep"):
        task = {"id": "child", "root_task_id": "root", "_budget_pause": {"reason": reason}}
        facts[reason], refusal = budget_resume.observe_exact_resume(None, task, "child", tmp_path, gaps=[])
        assert refusal is None
    assert [task_id for task_id, _stop in observed] == ["child", "child"], "a known sleep is still observed"
    assert facts["sleep"] == facts["budget"] == {
        "custody_read": "ok", "runs": [start], "resume_fence_id": "",
        "start_money_refusal": {"ok": False, "error": "root_budget"}}


def test_archive_locator_needs_freshness_and_durable_dispatch():
    """A stale archive locator cannot override a running mirror, and a fresh one still
    supersedes the dead predecessor's mirror; only the current attempt's durable
    dispatch evidence makes the running result win."""
    from ouroboros.task_status import _merge_queue_status

    row = {"id": "t", "_attempt": 2,
           "_working_recovery": {"unavailable_rolling_sha256": "abc"}}
    assert _merge_queue_status("running", "scheduled", row,
                               queue_fresh=False, current_task={}) == "running"
    assert _merge_queue_status("running", "scheduled", row, queue_fresh=True,
                               current_task={"task_attempt": 1, "admitted_dispatch_attempt": 1}) == "scheduled"
    assert _merge_queue_status("running", "scheduled", row, queue_fresh=True,
                               current_task={"task_attempt": 2, "admitted_dispatch_attempt": 2}) == "running"


def test_exact_resume_verifies_refreshed_pause_ref_off_lock_and_never_reads_under_queue_lock(tmp_path, monkeypatch):
    """Stale queued marker -> newer durable pause verifies off-Q; mid-race rotation refuses off-read."""
    from ouroboros import artifacts, budget_pause, owner_pause
    from ouroboros.control_actor import owner_door
    from supervisor import budget_resume, continuation_admission
    from tests._budget_pause_exact_helpers import _idle_worker

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(owner_pause, "read_fence", lambda *_a, **_kw: {})
    monkeypatch.setattr(continuation_admission, "action_writers", lambda *_a, **_kw: [])
    _idle_worker(workers, [])

    tid = "pause-refresh"
    task, row1 = _parked(tmp_path, monkeypatch, task_id=tid, scope="global")
    ref2 = artifacts.store_actor_source_bytes(tmp_path, tid, category="context_checkpoints", source_id="p2", data=b'{"step":2}', extension="json")
    row2 = {**row1, "pause_id": "pause-2", "pause_generation": int(row1.get("pause_generation") or 1) + 1, "source_ref": ref2}
    budget_pause.set_budget_pause(tmp_path, tid, row2)

    lock_reads = []
    real_read = artifacts.read_actor_source_bytes

    def spy_read(*args, **kwargs):
        lock_reads.append(queue._queue_lock._is_owned())
        return real_read(*args, **kwargs)

    monkeypatch.setattr(artifacts, "read_actor_source_bytes", spy_read)
    with owner_door("api_task_resume"):
        res = queue.resume_budget_paused_task(tid)
    assert res["ok"] is True and lock_reads and not any(lock_reads)

    # Rotate to pause-3 during observe_exact_resume -> must refuse selection_authority_changed with 0 lock reads.
    task_b, row_b1 = _parked(tmp_path, monkeypatch, task_id="pause-rot", scope="global")
    ref_b3 = artifacts.store_actor_source_bytes(tmp_path, "pause-rot", category="context_checkpoints", source_id="p3", data=b'{"step":3}', extension="json")
    row_b3 = {**row_b1, "pause_id": "pause-3", "pause_generation": int(row_b1.get("pause_generation") or 1) + 2, "source_ref": ref_b3}
    real_obs = budget_resume.observe_exact_resume
    rot_reads = []

    def rotate_during_obs(*args, **kwargs):
        out = real_obs(*args, **kwargs)
        budget_pause.set_budget_pause(tmp_path, "pause-rot", row_b3)
        return out

    monkeypatch.setattr(budget_resume, "observe_exact_resume", rotate_during_obs)
    monkeypatch.setattr(artifacts, "read_actor_source_bytes", lambda *a, **kw: rot_reads.append(queue._queue_lock._is_owned()) or real_read(*a, **kw))
    with owner_door("api_task_resume"):
        res_rot = queue.resume_budget_paused_task("pause-rot")
    assert res_rot["ok"] is False and res_rot["error"] == "selection_authority_changed"
    assert rot_reads and not any(rot_reads)


def test_observe_exact_resume_prefers_nested_checkpoint_pause_id(tmp_path, monkeypatch):
    """Nested checkpoint.pause_id takes precedence over stale outer pause_id."""
    from ouroboros import artifacts, budget_pause, owner_pause
    from supervisor import budget_resume, continuation_admission

    monkeypatch.setattr(owner_pause, "read_fence", lambda *_a, **_kw: {})
    monkeypatch.setattr(budget_pause, "observe_task_runs", lambda *_a, **_kw: {"runs": []})
    monkeypatch.setattr(continuation_admission, "action_writers", lambda *_a, **_kw: [])
    tid = "pause-nested-id"
    ref = artifacts.store_actor_source_bytes(tmp_path, tid, category="context_checkpoints", source_id="nested", data=b"{}", extension="json")
    task = {
        "id": tid, "root_task_id": tid,
        "_budget_pause": {
            "pause_id": "outer-stale-id", "reason": "budget",
            "checkpoint": {"pause_id": "inner-fresh-id", "source_ref": ref},
        },
    }
    ext, refusal = budget_resume.observe_exact_resume(None, task, tid, tmp_path, gaps=[])
    assert refusal is None and ext is not None
    assert ext["verified_source_ref"] == [("inner-fresh-id", ref, True)]
