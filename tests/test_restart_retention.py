"""Batch4 (owner 7A): what a stop retains, through the REAL consumers.

One predicate (``supervisor/restart_retention.py``) is shared by the owner
Restart's cancel census, ``kill_workers``'s running and pending handling, the
snapshot restore and the boot-marker consumer. These tests drive those
consumers themselves — never the predicate alone — so a census that skips a
paused id while the kill still terminalizes it, or a restore that re-queues a
held row as dispatchable work, fails here.
"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from tests._budget_pause_exact_helpers import _install_queue, _parked, _pause
from tests._worker_recovery_helpers import _pool_events, _queued

RESTART_REASON = "Owner restart stopped this task before process restart."


def _done_ids(events):
    return sorted(e["task_id"] for e in events if e.get("type") == "task_done")


def _supervisor_rows(root):
    path = root / "logs" / "supervisor.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.mark.parametrize("door", ["panic", "owner_restart"])
def test_a_checkpoint_before_park_survives_every_door_as_the_same_paused_task(tmp_path, monkeypatch, door):
    """The worker stored the continuation and wrote ``pausing`` + source, then the
    stop came before the supervisor handled the park event: the row is still
    RUNNING. Panic's kill (no new prerequisite: the workers are already dead
    when this runs) parks it under its exact marker instead of terminalizing
    it — no ``task_done``, no cancelled status — and the next boot keeps it."""
    from ouroboros import budget_pause
    from ouroboros.task_results import STATUS_CANCELLED, load_task_result

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    events = _pool_events(workers, monkeypatch)
    ctx, _limit, pause = _pause(tmp_path, monkeypatch, task_id="saved-run")
    budget_pause.end_dispatch_fence(ctx.task_id)
    assert budget_pause.budget_pause_row(tmp_path, "saved-run")["state"] == budget_pause.STATE_PAUSING
    workers.RUNNING["saved-run"] = {"task": {"id": "saved-run", "type": "task", "chat_id": 0,
                                             "root_task_id": "saved-run"}, "worker_id": 0, "attempt": 1}
    workers.RUNNING["plain-run"] = {"task": {"id": "plain-run", "type": "task", "chat_id": 0,
                                             "root_task_id": "plain-run"}, "worker_id": 1, "attempt": 1}

    from tests._work_stop_helpers import live_panic, live_restart
    (live_panic if door == "panic" else live_restart)(tmp_path, monkeypatch)
    assert workers.kill_workers(force=True, archive_service_logs=False, reconcile_delegate_custody=False,
                                stop_source=door, retain_saved_work=door == "owner_restart")

    assert workers.RUNNING == {}
    assert [row["id"] for row in workers.PENDING] == ["saved-run"]
    parked = workers.PENDING[0]
    assert parked["_budget_pause"]["exact_continuation"] is True
    assert parked["_budget_pause"]["checkpoint"]["pause_id"] == pause["pause_id"]
    row = load_task_result(tmp_path, "saved-run")
    assert row["status"] != STATUS_CANCELLED
    assert row["budget_pause"]["state"] == budget_pause.STATE_PAUSED
    assert row["budget_pause"]["pause_source"] == "stopped_during_pausing"
    assert _done_ids(events) == ["plain-run"]
    cleanup = [r for r in _supervisor_rows(tmp_path) if r["type"] == "zombie_prevention_cleanup"][-1]
    assert cleanup["retained_budget_paused"] == ["saved-run"]
    # The next boot re-validates the durable authority and keeps the same id, unwoken.
    workers.PENDING[:] = []
    assert queue.restore_pending_from_snapshot() == 1
    assert workers.PENDING[0]["id"] == "saved-run" and workers.PENDING[0]["_budget_pause"]["exact_continuation"]


def test_an_explicit_stop_outranks_a_saved_pause_and_request_only_pause_is_interrupted(tmp_path, monkeypatch):
    """Stop wins over a stored checkpoint; a ``pausing`` row without a source is
    pause INTENT only — both are ordinary interrupted work, never a paused task."""
    from ouroboros import budget_pause
    from ouroboros.cancel_intents import request_cancel
    from ouroboros.task_results import STATUS_CANCELLED, STATUS_RUNNING, load_task_result, write_task_result
    from supervisor.restart_retention import PAUSE_REQUEST_ONLY, pause_retention

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    events = _pool_events(workers, monkeypatch)
    ctx, _limit, _pause_row = _pause(tmp_path, monkeypatch, task_id="stopped-saved")
    budget_pause.end_dispatch_fence(ctx.task_id)
    request_cancel(tmp_path, "stopped-saved", reason="owner stop", source="owner", requested_by="owner")
    write_task_result(tmp_path, "intent-only", STATUS_RUNNING)
    budget_pause.set_budget_pause(tmp_path, "intent-only", {
        "pause_id": "p-intent", "state": budget_pause.STATE_PAUSING, "reason": "budget",
        "task_attempt": 1, "source_ref": None})
    assert pause_retention(tmp_path, "intent-only", 1) == PAUSE_REQUEST_ONLY
    for task_id in ("stopped-saved", "intent-only"):
        workers.RUNNING[task_id] = {"task": {"id": task_id, "type": "task", "chat_id": 0,
                                             "root_task_id": task_id}, "worker_id": 0, "attempt": 1}

    workers.kill_workers(force=True, terminal_status="cancelled", result_reason=RESTART_REASON,
                         hold_never_started=True)

    assert workers.PENDING == [] and workers.RUNNING == {}
    assert load_task_result(tmp_path, "stopped-saved")["status"] == STATUS_CANCELLED
    assert load_task_result(tmp_path, "intent-only")["status"] == STATUS_CANCELLED
    assert _done_ids(events) == ["intent-only", "stopped-saved"]


def test_owner_restart_holds_the_never_started_queue_and_keeps_it_through_later_doors(tmp_path, monkeypatch):
    """Owner 7A: a never-started independent root keeps its id under a typed
    Restart hold; a never-started child remains held without adoption. A retry
    of work that already ran keeps the ordinary cancellation. The lifespan
    teardown's second kill (no hold flag) and a stale-snapshot boot keep the
    held row; only an explicit Resume releases it — same id, still unstarted."""
    from ouroboros.task_results import (
        STATUS_CANCELLED, STATUS_RUNNING, STATUS_SCHEDULED, load_task_result, write_task_result,
    )
    from supervisor.events_budget import HOLD_OWNER_RESTART, budget_hold_fact

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    events = _pool_events(workers, monkeypatch)
    write_task_result(tmp_path, "root-live", STATUS_RUNNING, chat_id=0)
    workers.RUNNING["root-live"] = {"task": {"id": "root-live", "type": "task", "chat_id": 0,
                                             "root_task_id": "root-live"}, "worker_id": 0, "attempt": 1}
    for task_id in ("child-of-live", "queued-root", "retry-row"):
        write_task_result(tmp_path, task_id, STATUS_SCHEDULED, chat_id=0)
    workers.PENDING.extend([
        _queued("child-of-live", parent_task_id="root-live", root_task_id="root-live"),
        _queued("queued-root", root_task_id="queued-root"),
        _queued("retry-row", root_task_id="retry-row", _attempt=2),
    ])

    workers.kill_workers(force=True, terminal_status="cancelled", result_reason=RESTART_REASON,
                         reconcile_delegate_custody=False, hold_never_started=True)

    assert [row["id"] for row in workers.PENDING] == ["child-of-live", "queued-root"]
    held = workers.PENDING[1]
    hold = budget_hold_fact(held)
    assert hold is not None and hold["reason"] == HOLD_OWNER_RESTART and hold["release"] == "resume"
    projected = load_task_result(tmp_path, "queued-root")
    assert projected["status"] == STATUS_SCHEDULED and projected["reason_code"] == HOLD_OWNER_RESTART
    for task_id in ("root-live", "retry-row"):
        assert load_task_result(tmp_path, task_id)["status"] == STATUS_CANCELLED
    assert _done_ids(events) == ["retry-row", "root-live"]
    cleanup = [r for r in _supervisor_rows(tmp_path) if r["type"] == "zombie_prevention_cleanup"][-1]
    assert cleanup["held_for_owner_restart"] == ["child-of-live", "queued-root"]

    # The lifespan teardown's own kill (no hold flag): the held row survives.
    workers.kill_workers(force=True, terminal_status="cancelled", result_reason=RESTART_REASON)
    assert [row["id"] for row in workers.PENDING] == ["child-of-live", "queued-root"]
    assert load_task_result(tmp_path, "queued-root")["status"] == STATUS_SCHEDULED

    # A boot long after the stop: the held row is retained at ANY snapshot age.
    snap = json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text())
    snap["ts"] = "2000-01-01T00:00:00+00:00"
    queue.QUEUE_SNAPSHOT_PATH.write_text(json.dumps(snap))
    workers.PENDING[:] = []
    assert queue.restore_pending_from_snapshot() == 2
    restored = next(t for t in workers.PENDING if t["id"] == "queued-root")
    assert restored["id"] == "queued-root" and budget_hold_fact(restored)["reason"] == HOLD_OWNER_RESTART

    # Only the owner's explicit Resume releases it: same id, zero dispatches.
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    outcome = queue.resume_budget_paused_task("queued-root")
    assert outcome["ok"] is True and outcome["task_id"] == "queued-root"
    assert budget_hold_fact(restored) is None
    assert restored["_resume_selection"]["selected_by"] == "owner"


def test_a_queued_unused_resume_grant_returns_to_its_pause_instead_of_being_cancelled(tmp_path, monkeypatch):
    """A Resume grant minted but never dispatched is not running work: the stop
    revokes it back to the exact pause (the next Resume mints a fresh one).
    Before this, the drain saw no ``_budget_pause`` marker and cancelled it."""
    from ouroboros import budget_pause
    from ouroboros.task_results import STATUS_CANCELLED, load_task_result

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    task, _row = _parked(tmp_path, monkeypatch, task_id="granted")
    assert queue.resume_budget_paused_task("granted")["ok"] is True
    grant_id = task["_budget_pause_resume"]["grant_id"]

    workers.kill_workers(force=True, terminal_status="cancelled", result_reason=RESTART_REASON,
                         hold_never_started=True)

    assert [row["id"] for row in workers.PENDING] == ["granted"]
    kept = workers.PENDING[0]
    assert kept["_budget_pause"]["exact_continuation"] is True and "_budget_pause_resume" not in kept
    row = load_task_result(tmp_path, "granted")
    assert row["status"] != STATUS_CANCELLED
    assert row["budget_pause"]["state"] == budget_pause.STATE_PAUSED
    assert row["budget_pause"]["grant"]["grant_id"] == grant_id
    assert row["budget_pause"]["grant"]["revoke_reason"] == "restart_before_dispatch"


def test_a_revocation_that_cannot_be_written_stays_held_through_the_restart(tmp_path, monkeypatch):
    """The unused grant's revocation write fails at the owner Restart: the row is
    neither cancelled nor dispatchable — it keeps its exact pause under a typed
    hold, the durable grant is untouched, and the next Resume is refused."""
    from ouroboros import budget_pause
    from ouroboros.task_results import STATUS_CANCELLED, load_task_result
    from supervisor.events_budget import HOLD_RESTART_REVOCATION_UNWRITTEN
    from ouroboros.work_stop import continuation_refusal

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    events = _pool_events(workers, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    _parked(tmp_path, monkeypatch, task_id="unwritten")
    assert queue.resume_budget_paused_task("unwritten")["ok"] is True

    def refuse(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(budget_pause, "set_budget_pause", refuse)
    workers.kill_workers(force=True, terminal_status="cancelled", result_reason=RESTART_REASON,
                         hold_never_started=True)

    assert [row["id"] for row in workers.PENDING] == ["unwritten"] and _done_ids(events) == []
    kept = workers.PENDING[0]
    assert kept["_budget_pause"]["exact_continuation"] is True
    assert continuation_refusal(kept)["reason"] == HOLD_RESTART_REVOCATION_UNWRITTEN
    row = load_task_result(tmp_path, "unwritten")
    assert row["status"] != STATUS_CANCELLED
    assert row["budget_pause"]["state"] == budget_pause.STATE_RESUME_GRANTED, "nothing was written over it"
    assert queue.resume_budget_paused_task("unwritten")["ok"] is False


def test_the_restart_census_skips_saved_pauses_including_a_direct_actor(tmp_path, monkeypatch):
    """A cancel intent minted for a saved pause would outrank it at restore; the
    census the owner Restart cancels from therefore excludes every saved pause,
    a still-registered direct actor's included."""
    from ouroboros import budget_pause, server_restart
    from supervisor import active_activity

    _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(server_restart, "DATA_DIR", tmp_path)
    for task_id in ("pooled-saved", "direct-saved"):
        ctx, _limit, _row = _pause(tmp_path, monkeypatch, task_id=task_id)
        budget_pause.end_dispatch_fence(ctx.task_id)
    monkeypatch.setattr(active_activity, "get_direct_activity_registry", lambda: SimpleNamespace(
        snapshot=lambda: [{"activity_id": "direct-saved"}, {"activity_id": "direct-live"}]))
    ctx = SimpleNamespace(RUNNING={"pooled-saved": {}, "pooled-live": {}})

    assert server_restart._owned_live_task_ids(ctx) == ["pooled-live", "direct-live"]


def test_owner_restart_passes_the_hold_only_through_its_own_kill(tmp_path, monkeypatch):
    """Owner 2026-10-08 (quiz d2f7532b): the owner Restart's stop keeps saved work and
    the queue for the next boot (its transaction names what returns) instead of
    asking ``kill_workers`` to hold never-started rows; an existing hold stays and
    the transport notice still names what was held."""
    from ouroboros import cancel_intents, server_restart
    from ouroboros import delegate_custody as custody
    from supervisor.events_budget import HOLD_OWNER_RESTART

    from tests._work_stop_helpers import live_restart
    transaction = live_restart(tmp_path, monkeypatch)
    monkeypatch.setattr(server_restart, "_LAST_RETURN_TX", {"id": transaction["transaction_id"]})
    monkeypatch.setattr(cancel_intents, "request_cancel", lambda *a, **k: {})
    monkeypatch.setattr(custody, "reconcile_orphaned_runs", lambda *a, **k: [])
    monkeypatch.setattr(server_restart, "_stop_owned_daemon", lambda label: None)
    monkeypatch.setattr(server_restart, "_managed_update_pending_kwargs", lambda: {})
    kills: list = []
    pending = [{"id": "held-1", "_budget_pause_hold": {"reason": HOLD_OWNER_RESTART, "selected": False}}]
    ctx = SimpleNamespace(RUNNING={}, PENDING=pending, kill_workers=lambda **kw: kills.append(kw) or True)

    server_restart._stop_owned_work(ctx)

    assert kills and kills[0]["retain_saved_work"] is True and kills[0]["preserve_pending"] is True
    assert "hold_never_started" not in kills[0]
    assert kills[0]["reconcile_delegate_custody"] is False
    assert server_restart._owner_restart_held_count(ctx) == 1


def test_boot_holds_the_restored_queue_before_the_restart_marker_is_consumed(tmp_path, monkeypatch):
    """If the stop could not write its final snapshot, the boot restores an older
    queue without the per-row holds. While the owner-Restart marker is still
    present, every never-started row restored takes the hold, and the marker is
    consumed only after the queue carrying those holds is durably persisted."""
    from supervisor import worker_chat_lane
    from supervisor.events_budget import HOLD_OWNER_RESTART, budget_hold_fact

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    from ouroboros.task_results import STATUS_SCHEDULED, write_task_result

    write_task_result(tmp_path, "older-row", STATUS_SCHEDULED, chat_id=0)
    workers.PENDING.append(_queued("older-row", root_task_id="older-row"))
    queue.persist_queue_snapshot(reason="before_stop")
    workers.PENDING[:] = []
    flag = tmp_path / "state" / "owner_restart_no_resume.flag"
    flag.parent.mkdir(parents=True, exist_ok=True)
    flag.write_text("owner_restart", encoding="utf-8")
    (tmp_path / "state" / "panic_stop.flag").write_text("owner_restart_no_resume", encoding="utf-8")

    assert queue.restore_pending_from_snapshot() == 1
    assert budget_hold_fact(workers.PENDING[0])["reason"] == HOLD_OWNER_RESTART

    monkeypatch.setattr(worker_chat_lane, "_pool", lambda: workers)
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda reason="": False)
    worker_chat_lane.auto_resume_after_restart()
    from ouroboros.delegate_recovery import pending_owner_restart
    assert pending_owner_restart(tmp_path), "the translated door stays until its holds are durable"

    persisted: list = []
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda reason="": persisted.append(reason) or True)
    worker_chat_lane.auto_resume_after_restart()
    assert persisted == ["owner_restart_holds"] and not flag.exists()
    assert (tmp_path / "state" / "panic_stop.flag").read_bytes() == b""  # the old byte's file, emptied in place


def test_panic_adds_no_prerequisite_before_the_kill(tmp_path, monkeypatch):
    """Retention reads the durable pause only AFTER every worker was signalled:
    Panic's kill is not delayed by parking, persistence or quiescence."""
    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    order: list = []
    from supervisor import restart_retention

    real_park = restart_retention.park_saved_pause
    monkeypatch.setattr(restart_retention, "park_saved_pause",
                        lambda *a, **k: order.append("park") or real_park(*a, **k))
    monkeypatch.setattr(workers, "kill_worker_tree", lambda pid, **_k: order.append("kill"))
    monkeypatch.setattr(workers, "_kill_survivors", lambda *_slots: None)
    proc = SimpleNamespace(pid=4242, is_alive=lambda: "kill" not in order, join=lambda timeout=None: None,
                           terminate=lambda: None)
    workers.WORKERS[0] = SimpleNamespace(wid=0, proc=proc, busy_task_id="t-run")
    workers.RUNNING["t-run"] = {"task": {"id": "t-run", "type": "task", "chat_id": 0}, "worker_id": 0,
                                "attempt": 1, "started_at": time.time()}

    workers.kill_workers(force=True, archive_service_logs=False, reconcile_delegate_custody=False)

    assert order[0] == "kill" and order.index("kill") < order.index("park")


@pytest.mark.parametrize("scratchpad", [None, "# Scratchpad\n- (empty)\n", "# Scratchpad\n- finish the report\n"])
def test_only_the_planned_restart_record_triggers_the_boot_auto_resume(tmp_path, monkeypatch, scratchpad):
    """A ``launcher_start`` line in the log tail is not evidence of unfinished
    work; ``pending_restart_verify.json`` stays the one real trigger."""
    import threading

    from supervisor import worker_chat_lane

    (tmp_path / "logs").mkdir()
    (tmp_path / "state").mkdir()
    (tmp_path / "memory").mkdir()
    if scratchpad is not None:
        (tmp_path / "memory" / "scratchpad.md").write_text(scratchpad, encoding="utf-8")
    (tmp_path / "logs" / "supervisor.jsonl").write_text(json.dumps({"type": "launcher_start"}) + "\n",
                                                        encoding="utf-8")
    pool = SimpleNamespace(DRIVE_ROOT=tmp_path, load_state=lambda: {"owner_chat_id": 7}, PENDING=[],
                           chat_turn_liveness=lambda: False)
    monkeypatch.setattr(worker_chat_lane, "_pool", lambda: pool)
    monkeypatch.setattr(worker_chat_lane.time, "sleep", lambda _s: None)
    woke, gate = threading.Event(), [True]
    monkeypatch.setattr(worker_chat_lane, "handle_chat_direct",
                        lambda *_a, **_k: woke.set() or {"task": {"id": "resume-1"}})
    monkeypatch.setattr(worker_chat_lane, "owner_conversation_gate_open", lambda: gate[0])

    worker_chat_lane.auto_resume_after_restart()
    assert not woke.wait(0.2), "a log-tail launcher line alone never auto-resumes"

    (tmp_path / "state" / "pending_restart_verify.json").write_text("{}", encoding="utf-8")
    gate[0] = False
    worker_chat_lane.auto_resume_after_restart()
    assert not woke.wait(0.2), "a closed update door would save words nobody typed as my human's"
    gate[0] = True
    worker_chat_lane.auto_resume_after_restart()
    assert woke.wait(5), "the planned restart's verify record works independently of scratchpad content"
    [row] = [row for row in _supervisor_rows(tmp_path) if row["type"] == "auto_resume_triggered"]
    assert row["trigger"] == "planned_restart" and row["task_id"] == "resume-1"


# --- owner 2A (2026-11-06): one recovery turn for the mind after a Fault boot ---

FAULT_ENDED_AT = "2026-01-01T00:00:00+00:00"  # before any row this test writes


def _fault_boot(tmp_path, monkeypatch, *, cause="bus_lost", chat=7, live=False, generation="g-prev", refuse=False,
                posted=None):
    """A boot whose previous generation's shutdown entry carries ``cause`` (and ``generation``, the id that died):
    the real queue module as the pool, a known owner chat (unless ``chat`` is None), the lane's liveness and
    admission stubbed (it asks the real owner-conversation gate first, as the lane does; ``refuse``: the lane answers
    None; toggle ``handle_chat_direct.refuse``), Main's host rows recorded in ``posted``."""
    from ouroboros import owned_shutdown
    from supervisor import message_bus, worker_chat_lane

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    (tmp_path / "logs").mkdir(exist_ok=True)
    (tmp_path / "state").mkdir(exist_ok=True)
    monkeypatch.setattr(workers, "load_state", lambda: {"owner_chat_id": chat} if chat is not None else {})
    monkeypatch.setattr(owned_shutdown._GENERATION_STOP, "previous",
                        {"cause": cause, "entered_at": FAULT_ENDED_AT, "generation": generation} if cause else {})
    monkeypatch.setattr(worker_chat_lane, "conversation_turn_live", lambda: live)
    rows = posted if posted is not None else []
    for owner in (message_bus, workers):
        monkeypatch.setattr(owner, "send_with_budget",
                            lambda chat_id, text, **kw: rows.append((chat_id, text, kw.get("system_type"))))
    turns = []

    def admit(chat_id, text, image_data=None, **_kw):
        turns.append((chat_id, text))
        if admit.refuse or not worker_chat_lane.owner_conversation_admitted(chat_id):
            return None
        return {"task": {"id": f"turn-{len(turns)}"}, "worker_id": None}

    admit.refuse = refuse
    monkeypatch.setattr(worker_chat_lane, "handle_chat_direct", admit)
    return queue, workers, turns


def _recovery_record(tmp_path):
    path = tmp_path / "state" / "core_loss_recovery.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def test_a_fault_boot_starts_one_recovery_turn_with_the_facts_bounded_by_the_previous_turns_result(tmp_path, monkeypatch):
    """The Fault door (ARCHITECTURE §9), owner 2A. After a ``bus_lost``/``loop_failed`` entry the boot admits ONE turn
    through the auto-resume seam with facts only: the cause, when the previous generation ended, the tasks held with
    saved state and the interrupted roots cancelled without a saved point (``server_shutdown`` or this start's restore
    fence, Continue-eligible; an owner Stop or Restart and a child are not listed; unreadable rows are unknown), and the owner's one decision (the mind resumes or continues and tells
    once). Its task id rides the ``auto_resume_triggered`` row (``trigger: core_lost``) and the durable record
    ``state/core_loss_recovery.json`` with the generation that admitted it, so rotation cannot lose it. Bound by a
    fact: when the generation that just died is the one that admitted the turn and that turn is not terminal, the boot
    starts none (and says so); the journal may be gone (rotated) without changing that; once terminal, the next one
    starts. A planned-restart verify record beside the fault adds no second turn."""
    from ouroboros import owned_shutdown
    from ouroboros.delegate_recovery import _PROCESS_GENERATION
    from supervisor import worker_chat_lane
    from supervisor.events_budget import HOLD_SAVED_WORK, hold_budget_row
    from ouroboros.task_results import write_task_result

    queue, workers, turns = _fault_boot(tmp_path, monkeypatch)
    held = {"id": "held-1", "chat_id": 7, "type": "task"}
    held["_budget_pause_hold"] = hold_budget_row(held, reason=HOLD_SAVED_WORK)
    earlier_quit = {"id": "held-by-an-earlier-quit", "chat_id": 7, "type": "task"}  # held before this fault's entry
    earlier_quit["_budget_pause_hold"] = {**hold_budget_row(earlier_quit, reason=HOLD_SAVED_WORK),
                                          "held_at": "2025-12-31T00:00:00+00:00"}
    workers.PENDING.extend([held, earlier_quit, {"id": "plain-queued", "chat_id": 7, "type": "task"}])
    write_task_result(tmp_path, "root-cut", "cancelled", root_task_id="root-cut",
                      cancel_origin={"source": "server_shutdown", "reason": "fault"})
    write_task_result(tmp_path, "child-cut", "cancelled", root_task_id="root-cut", parent_task_id="root-cut",
                      cancel_origin={"source": "server_shutdown", "reason": "fault"})
    write_task_result(tmp_path, "root-stopped", "cancelled", root_task_id="root-stopped",
                      cancel_origin={"source": "owner_stop", "reason": "owner"})
    # This start's restore fence (queue_snapshot: snapshot_restore + server_shutdown) is the stop's cancel too;
    # an owner Restart's cancel is the owner's (it shares TECHNICAL_CANCEL_SOURCES), and a finished row is not cut.
    write_task_result(tmp_path, "root-fenced", "cancelled", root_task_id="root-fenced",
                      cancel_origin={"source": "snapshot_restore", "reason": "server_shutdown"})
    write_task_result(tmp_path, "root-owner-restart", "cancelled", root_task_id="root-owner-restart",
                      cancel_origin={"source": "owner_restart", "reason": "server_shutdown"})
    write_task_result(tmp_path, "root-done", "completed", root_task_id="root-done", result="done",
                      cancel_origin={"source": "snapshot_restore", "reason": "server_shutdown"})
    (tmp_path / "state" / "pending_restart_verify.json").write_text("{}", encoding="utf-8")

    worker_chat_lane.auto_resume_after_restart()

    assert len(turns) == 1 and turns[0][0] == 7
    text = turns[0][1]
    assert text.startswith("[recovery after a server fault] The previous server generation ended at " + FAULT_ENDED_AT)
    assert "its event-bus process exited" in text and "restarted itself with the same code" in text
    assert "Tasks held with their saved state (Resume continues each from that state): held-1." in text
    assert "cancelled by the stop and open to Continue: root-cut, root-fenced." in text
    assert "Being cancelled now by this start's restore (Continue is decided per root once its cancel " \
        "settles): none." in text
    assert "root-stopped" not in text and "child-cut" not in text and "plain-queued" not in text
    assert "root-owner-restart" not in text and "root-done" not in text
    assert "held-by-an-earlier-quit" not in text, "a hold older than this fault's entry is not this fault's work"
    assert "You decide what to resume or continue, with your Resume and Continue tools, and tell the owner once." in text
    assert "[auto-resume after restart]" not in text, "the planned-restart turn is not a second turn beside the fault's"
    [row] = [row for row in _supervisor_rows(tmp_path) if row["type"] == "auto_resume_triggered"]
    assert row["trigger"] == "core_lost" and row["task_id"] == "turn-1" and row["cause"] == "bus_lost"
    assert row["ended_at"] == FAULT_ENDED_AT and row["held"] == ["held-1"]
    assert row["cancelled"] == ["root-cut", "root-fenced"]
    record = _recovery_record(tmp_path)
    assert record == {"schema_version": 1, "task_id": "turn-1", "generation": _PROCESS_GENERATION, "cause": "bus_lost",
                      "admitted_at": record["admitted_at"]}

    # Bound by a fact, not a counter: THIS generation dies by a fault while its recovery turn is open, so the
    # next boot starts none; the journal's rows are not what decides (rotated away here).
    write_task_result(tmp_path, "turn-1", "running", chat_id=7)
    monkeypatch.setattr(owned_shutdown._GENERATION_STOP, "previous",
                        {"cause": "bus_lost", "entered_at": FAULT_ENDED_AT, "generation": _PROCESS_GENERATION})
    (tmp_path / "logs" / "supervisor.jsonl").unlink()
    worker_chat_lane.auto_resume_after_restart()
    assert len(turns) == 1
    skipped = [row for row in _supervisor_rows(tmp_path) if row["type"] == "auto_resume_skipped"]
    assert skipped == [skipped[0]] and skipped[0]["reason"] == "previous_recovery_turn_open"
    assert skipped[0]["task_id"] == "turn-1" and _recovery_record(tmp_path) == record
    # Once it is terminal the bound lifts: the next fault boot gets its own turn, and the record names it.
    write_task_result(tmp_path, "turn-1", "completed", chat_id=7, result="told the owner")
    worker_chat_lane.auto_resume_after_restart()
    assert len(turns) == 2 and "its event-bus process exited" in turns[1][1]
    assert _recovery_record(tmp_path)["task_id"] == "turn-2"
    # Unreadable cancelled rows are unknown, never "none" (P1).
    from ouroboros import task_results

    write_task_result(tmp_path, "turn-2", "completed", chat_id=7, result="told the owner")
    monkeypatch.setattr(task_results, "list_task_results", lambda *_a, **_k: (_ for _ in ()).throw(OSError("gone")))
    worker_chat_lane.auto_resume_after_restart()
    assert "no saved point: unknown, the cancelled rows or cancel intents could not be read." in turns[2][1]


def test_a_fault_boot_names_the_roots_this_starts_restore_is_cancelling(tmp_path, monkeypatch):
    """The real start path: a root still RUNNING in the saved queue is fenced by the real
    ``restore_pending_from_snapshot`` with a cancel INTENT (the watchdog settles it on a later tick), so the turn
    composed next names it as being cancelled now, never a false "none". A cancel of an earlier start (its own
    time before this stop) is not this stop's even when its row was written since; a cut root that is past its hard
    limit or already continued is named as not open to Continue. Once the watchdog settles the intent, the next
    turn lists the root as cancelled and open to Continue."""
    from ouroboros.cancel_intents import active_intent
    from ouroboros.task_results import write_task_result
    from supervisor import worker_chat_lane
    from supervisor.task_lifecycle import sweep_cancel_intents

    queue, workers, turns = _fault_boot(tmp_path, monkeypatch)
    task = {"id": "root-live", "type": "task", "chat_id": 7, "root_task_id": "root-live", "text": "work"}
    write_task_result(tmp_path, "root-live", "running", chat_id=7, root_task_id="root-live")
    workers.RUNNING["root-live"] = {"task": task, "worker_id": 0, "attempt": 1}
    early = {"source": "snapshot_restore", "reason": "server_shutdown", "requested_at": "2025-12-01T00:00:00+00:00"}
    write_task_result(tmp_path, "root-earlier-start", "cancelled", root_task_id="root-earlier-start",
                      cancel_origin=early)  # written now, cancelled by an earlier start
    write_task_result(tmp_path, "root-done-before", "cancelled", root_task_id="root-done-before",
                      cancel_origin={"source": "server_shutdown", "reason": "fault"},
                      continued_by={"successor_task_id": "s-1", "state": "admitted"})
    assert queue.persist_queue_snapshot(reason="restart")
    with queue._queue_lock:
        workers.PENDING.clear()
        workers.RUNNING.clear()
    fenced = []
    queue.restore_pending_from_snapshot(terminalized=fenced)
    assert fenced == ["root-live"] and active_intent(tmp_path, "root-live")["source"] == "snapshot_restore"

    # One cancelling root whose own row cannot be read is that root's unknown; the lists already read stay.
    from ouroboros import task_results

    real_load = task_results.load_task_result
    monkeypatch.setattr(task_results, "load_task_result", lambda root, task_id, *a, **k: (
        (_ for _ in ()).throw(OSError("row unreadable")) if task_id == "root-live" else real_load(root, task_id, *a, **k)))
    worker_chat_lane.auto_resume_after_restart()
    monkeypatch.setattr(task_results, "load_task_result", real_load)
    first = turns[0][1]
    assert "their rows could not be read (root and Continue unknown): root-live." in first
    assert "Cancelled by the stop but not open to Continue: root-done-before (already_continued)." in first
    assert "unknown, the cancelled rows" not in first
    write_task_result(tmp_path, "turn-1", "completed", chat_id=7, result="told the owner")

    worker_chat_lane.auto_resume_after_restart()
    text = turns[1][1]
    assert "Being cancelled now by this start's restore (Continue is decided per root once its cancel settles): " \
        "root-live." in text
    assert "open to Continue: none." in text and "root-earlier-start" not in text
    assert "Cancelled by the stop but not open to Continue: root-done-before (already_continued)." in text
    rows = [row for row in _supervisor_rows(tmp_path) if row["type"] == "auto_resume_triggered"]
    assert rows[0]["unknown"] == ["root-live"] and rows[0]["cancelling"] == []
    assert rows[1]["cancelling"] == ["root-live"] and rows[1]["cancelled"] == [] and rows[1]["unknown"] == []

    assert sweep_cancel_intents(now=time.time() + 3600)["root-live"] == "cancelled"
    write_task_result(tmp_path, "turn-2", "completed", chat_id=7, result="told the owner")
    worker_chat_lane.auto_resume_after_restart()
    assert "cancelled by the stop and open to Continue: root-live." in turns[2][1]
    assert "Being cancelled now by this start's restore (Continue is decided per root once its cancel settles): " \
        "none." in turns[2][1]


def test_a_fault_boot_of_another_generation_gets_its_own_turn_and_lists_a_held_earlier_one(tmp_path, monkeypatch):
    """The other direction of the bound: the record names the generation that admitted the turn;
    a fault boot after ANY other generation gets its own turn even while that earlier turn's result is open (the
    earlier turn, held with saved work, is then among the held ids the new turn lists). A record that cannot be
    read binds nothing either. No counter, no timer."""
    from ouroboros.task_results import write_task_result
    from ouroboros.utils import atomic_write_json
    from supervisor import worker_chat_lane
    from supervisor.events_budget import HOLD_SAVED_WORK, hold_budget_row

    _queue, workers, turns = _fault_boot(tmp_path, monkeypatch, generation="g-prev")
    atomic_write_json(tmp_path / "state" / "core_loss_recovery.json",
                      {"schema_version": 1, "task_id": "turn-earlier", "generation": "g-older", "cause": "bus_lost",
                       "admitted_at": FAULT_ENDED_AT})
    write_task_result(tmp_path, "turn-earlier", "running", chat_id=7)
    earlier = {"id": "turn-earlier", "chat_id": 7, "type": "task"}
    earlier["_budget_pause_hold"] = hold_budget_row(earlier, reason=HOLD_SAVED_WORK)
    workers.PENDING.append(earlier)

    worker_chat_lane.auto_resume_after_restart()
    assert len(turns) == 1 and "Tasks held with their saved state (Resume continues each from that state): turn-earlier." in turns[0][1]
    [row] = [row for row in _supervisor_rows(tmp_path) if row["type"] == "auto_resume_triggered"]
    assert row["held"] == ["turn-earlier"] and _recovery_record(tmp_path)["task_id"] == "turn-1"
    assert not [row for row in _supervisor_rows(tmp_path) if row["type"] == "auto_resume_skipped"]

    (tmp_path / "state" / "core_loss_recovery.json").write_text("{not json", encoding="utf-8")
    worker_chat_lane.auto_resume_after_restart()
    assert len(turns) == 2 and _recovery_record(tmp_path)["task_id"] == "turn-2"


def test_a_refused_recovery_admission_is_not_a_consumed_turn(tmp_path, monkeypatch):
    """Owner 2A beside the System-row rule (docs/DESIGN.md "Chat authorship and System rows"). The repository-writer
    gate of a managed update is asked before the admission: while it is closed the lane is not called, so Main gets
    no lock notice asking the owner to resend a message they never sent; with the gate open the lane may still
    refuse. Either way no turn ran, so no record is written as the bound; Main gets ONE short row in owner words
    (no ids, nothing written for the mind) and the facts go to the ``auto_resume_skipped`` journal row. The other
    direction: the next fault boot, of the same died generation even, admits its own turn and records it."""
    from ouroboros import server_process
    from ouroboros.task_results import write_task_result
    from supervisor import worker_chat_lane
    from supervisor.events_budget import HOLD_SAVED_WORK, hold_budget_row

    posted = []
    _queue, workers, turns = _fault_boot(tmp_path, monkeypatch, posted=posted)
    held = {"id": "held-1", "chat_id": 7, "type": "task"}
    held["_budget_pause_hold"] = hold_budget_row(held, reason=HOLD_SAVED_WORK)
    workers.PENDING.append(held)
    write_task_result(tmp_path, "root-cut", "cancelled", root_task_id="root-cut",
                      cancel_origin={"source": "server_shutdown", "reason": "fault"})
    monkeypatch.setattr(workers, "_repo_writer_gate_reason", "managed update")
    worker_chat_lane.auto_resume_after_restart()
    row = "♻️ Ouroboros did not start its recovery turn after the fault; tasks with saved work wait for Resume."
    assert posted == [(7, row, "startup_notice")], "one owner row, no lock notice for a message never sent"
    assert turns == [] and _recovery_record(tmp_path) is None, "a closed gate is not asked to admit"
    # No "yet": nothing in this generation schedules a later turn, so the row promises none.
    assert server_process.recovery_refused_row([]) == "♻️ Ouroboros did not start its recovery turn after the fault."
    skipped = [r for r in _supervisor_rows(tmp_path) if r["type"].startswith("auto_resume_")]
    assert [(r["type"], r["reason"], r["cause"], r["ended_at"], r["held"], r["cancelled"]) for r in skipped] == [
        ("auto_resume_skipped", "repo_writer_gate_closed", "bus_lost", FAULT_ENDED_AT, ["held-1"], ["root-cut"])]

    monkeypatch.setattr(workers, "_repo_writer_gate_reason", "")
    worker_chat_lane.handle_chat_direct.refuse = True  # the gate is open; the lane refuses
    worker_chat_lane.auto_resume_after_restart()
    assert len(turns) == 1 and _recovery_record(tmp_path) is None and posted[1:] == [(7, row, "startup_notice")]
    assert [r["reason"] for r in _supervisor_rows(tmp_path) if r["type"] == "auto_resume_skipped"][1:] == [
        "admission_refused"]

    worker_chat_lane.handle_chat_direct.refuse = False
    worker_chat_lane.auto_resume_after_restart()
    assert len(turns) == 2 and len(posted) == 2 and _recovery_record(tmp_path)["task_id"] == "turn-2"
    assert [row["type"] for row in _supervisor_rows(tmp_path) if row["type"].startswith("auto_resume_")] == [
        "auto_resume_skipped", "auto_resume_skipped", "auto_resume_triggered"]


@pytest.mark.parametrize("cause", ["launcher_quit", "launcher_gone", "external_signal", "restart_requested",
                                   "owner_restart", "panic", ""])
def test_quit_panic_owner_restart_and_planned_restart_boots_start_no_recovery_turn(tmp_path, monkeypatch, cause):
    """Only the Fault door's causes start the recovery turn; every other previous entry (or none) starts nothing
    through this seam, and the planned-restart resume keeps its own trigger."""
    from supervisor import worker_chat_lane

    _queue, _workers, turns = _fault_boot(tmp_path, monkeypatch, cause=cause)
    worker_chat_lane.auto_resume_after_restart()
    assert turns == []
    assert not [row for row in _supervisor_rows(tmp_path) if row["type"] in ("auto_resume_triggered", "auto_resume_skipped")]


@pytest.mark.parametrize("chat,live,reason", [(None, False, ""), (7, True, "conversation_turn_live")],
                         ids=["owner chat unknown", "a conversation turn is live"])
def test_a_fault_boot_without_a_known_owner_chat_or_with_a_live_turn_starts_none(tmp_path, monkeypatch, chat, live, reason):
    """The seam's own preconditions hold for the recovery turn too: an unknown owner chat admits nothing (and
    records nothing: #1307); a live conversation turn at boot is the owner's and the recovery turn yields,
    recording why."""
    from supervisor import worker_chat_lane

    _queue, _workers, turns = _fault_boot(tmp_path, monkeypatch, chat=chat, live=live)
    worker_chat_lane.auto_resume_after_restart()
    assert turns == []
    rows = [row for row in _supervisor_rows(tmp_path) if row["type"] in ("auto_resume_triggered", "auto_resume_skipped")]
    assert [row.get("reason", "") for row in rows] == ([reason] if reason else [])


# --- Batch4 F1: the stop door's typed cause reaches the owner's Continue ---

def _running_root(root, workers, task_id, *, worker_id=0):
    from ouroboros.task_results import STATUS_RUNNING, write_task_result

    write_task_result(root, task_id, STATUS_RUNNING, chat_id=7, root_task_id=task_id, title=task_id,
                      origin_message_text=f"owner words for {task_id}",
                      origin_message_ref={"chat_id": 7, "client_message_id": f"m-{task_id}"},
                      billing_group={"billing_group_id": task_id, "billing_group_limit_usd": 20.0,
                                     "billing_group_limit_source": "initial_task_admission",
                                     "billing_group_limit_revision": "admission-1"})
    workers.RUNNING[task_id] = {"task": {"id": task_id, "type": "task", "chat_id": 7, "root_task_id": task_id},
                                "worker_id": worker_id, "attempt": 1}


def _restart_door(tmp_path, monkeypatch, workers):
    """The owner Restart's REAL stop (``server_restart._stop_owned_work``): the real
    cancel intents and the real ``kill_workers``; only the daemon/custody legs are inert."""
    from ouroboros import server_restart
    from ouroboros import delegate_custody as custody

    from tests._work_stop_helpers import live_restart
    transaction = live_restart(tmp_path, monkeypatch)
    monkeypatch.setattr(server_restart, "_LAST_RETURN_TX", {"id": transaction["transaction_id"]})
    monkeypatch.setattr(custody, "reconcile_orphaned_runs", lambda *a, **k: [])
    monkeypatch.setattr(server_restart, "_stop_owned_daemon", lambda label: None)
    monkeypatch.setattr(server_restart, "_managed_update_pending_kwargs", lambda: {})
    ctx = SimpleNamespace(RUNNING=workers.RUNNING, PENDING=workers.PENDING, kill_workers=workers.kill_workers)
    return server_restart._stop_owned_work(ctx)


@pytest.mark.parametrize("consumed, site", [
    (False, "census_without_saved_pauses"), (True, "census_without_saved_pauses"), (True, "park_saved_running_rows"),
], ids=["unused", "consumed", "consumed-at-park"])
def test_manual_restart_census_read_gap_during_exact_resume(tmp_path, monkeypatch, consumed, site):
    """The working checkpoint can already exist on either side of grant consumption."""
    from ouroboros import budget_pause as bp, server_restart, working_checkpoint
    from ouroboros.cancel_intents import has_active_intent
    from supervisor import restart_retention
    from tests._budget_pause_exact_helpers import _loop_ctx

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_kw: 5.0)
    monkeypatch.setattr(server_restart, "end_task_runs", lambda *a, **kw: None)
    tid = "resuming"
    task, pause = _parked(tmp_path, monkeypatch, task_id=tid)
    grant = queue.resume_budget_paused_task(tid)
    assert grant["ok"]
    workers.RUNNING[tid] = {"task": workers.PENDING.pop(), "worker_id": 0, "attempt": 1}
    _running_root(tmp_path, workers, "stale", worker_id=1)
    workers.RUNNING["stale"]["task"]["_budget_pause_resume"] = {
        "task_attempt": 2, "pause_id": "another", "grant_id": "another"}
    ctx, limit = _loop_ctx(tmp_path, tid)
    ctx.budget_pause_resume = task["_budget_pause_resume"]
    saved = bp.load_budget_pause(ctx)
    if consumed:
        monkeypatch.setattr("ouroboros.owner_wait.rebind_restored_route", lambda *_a, **_kw: (None, "max"))
        monkeypatch.setattr(bp, "_hold_control_reason", lambda _ctx: "test_stop")
        bp.resume_paused_loop(limit.tools, saved, [], {}, {}, set(), budget_remaining_usd=5.0)
    else:
        working_checkpoint.save_resumed(limit.tools, saved, saved["messages"], {}, {}, set())

    stage, failures = getattr(restart_retention, site), []

    def unreadable(root, task_id):
        failures.append(task_id)
        raise OSError(f"pause temporarily unreadable during {site}")

    def interrupted(*args, **kwargs):
        with monkeypatch.context() as gap:
            gap.setattr(bp, "budget_pause_row", unreadable)
            return stage(*args, **kwargs)

    monkeypatch.setattr(restart_retention, site, interrupted)
    assert _restart_door(tmp_path, monkeypatch, workers) == ["stale"]
    assert set(failures) == {tid, "stale"} and not has_active_intent(tmp_path, tid, strict=True)
    assert server_restart._LAST_RETURNING == ({tid} if consumed else set())
    point = bp.budget_pause_row(tmp_path, tid)
    assert point["pause_id"] == pause["pause_id"] and point["grant"]["grant_id"] == grant["grant_id"]
    if consumed:
        assert point["grant"]["consumed_at"] and not point["grant"].get("revoked_at")
        assert tid in workers.RUNNING and not workers.PENDING
    else:
        assert point["state"] == bp.STATE_PAUSED and point["grant"]["revoked_at"]
        workers.PENDING.clear()
        assert queue.restore_pending_from_snapshot() == 1
        [parked] = workers.PENDING
        assert parked["id"] == tid and not parked.get("_budget_pause_resume")
        assert parked["_budget_pause"]["checkpoint"]["source_ref"] == pause["source_ref"]


@pytest.mark.parametrize("gap", ["once", "persistent", "stop"])
def test_manual_restart_park_read_gap_before_save_resumed(tmp_path, monkeypatch, gap):
    """The census saw the grant. Its worker has neither published RUNNING nor saved the resumed step."""
    from ouroboros import budget_pause as bp, server_restart, working_checkpoint
    from ouroboros.cancel_intents import has_active_intent, request_cancel
    from ouroboros.task_results import load_task_result
    from ouroboros.work_stop import continuation_refusal
    from supervisor import restart_retention
    from supervisor.events_budget import HOLD_RECORD_UNREADABLE_AT_REVOKE
    from tests._work_stop_helpers import act_at

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    events = _pool_events(workers, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_kw: 5.0)
    tid = "resuming"
    _, pause = _parked(tmp_path, monkeypatch, task_id=tid)
    grant = queue.resume_budget_paused_task(tid)
    assert grant["ok"] and not working_checkpoint.checkpoint_path(tmp_path, tid, 1).exists()
    assert load_task_result(tmp_path, tid, strict=True)["status"] == "scheduled"
    workers.RUNNING[tid] = {"task": workers.PENDING.pop(), "worker_id": 0, "attempt": 1}
    read, failures = bp.budget_pause_row, []

    def interrupted(root, task_id):
        if failures and gap != "persistent":
            return read(root, task_id)
        failures.append(task_id)
        raise OSError("pause unreadable at worker shutdown")

    with monkeypatch.context() as stop:
        def after_census():
            if gap == "stop":
                request_cancel(tmp_path, tid, reason="owner stop", source="owner", requested_by="owner")
            stop.setattr(bp, "budget_pause_row", interrupted)

        stop.setattr(server_restart, "end_task_runs", lambda *a, **kw: None)
        act_at(stop, restart_retention, "park_saved_running_rows", after_census)
        assert _restart_door(tmp_path, stop, workers) == [] and not server_restart._LAST_RETURNING
    assert set(failures) == {tid} and not workers.RUNNING
    result = load_task_result(tmp_path, tid, strict=True)
    if gap == "stop":
        assert result["status"] == "cancelled" and result["cancel_origin"]["source"] == "owner"
        assert not workers.PENDING
        return
    assert result["status"] == "scheduled" and not _done_ids(events) and not has_active_intent(tmp_path, tid, strict=True)
    assert result["budget_pause"]["grant"]["grant_id"] == grant["grant_id"]
    workers.PENDING.clear()
    assert queue.restore_pending_from_snapshot() == 1
    [parked] = workers.PENDING
    assert parked["id"] == tid and not parked.get("_budget_pause_resume")
    assert parked["_budget_pause"]["checkpoint"]["source_ref"] == pause["source_ref"]
    if gap == "persistent":
        refusal = continuation_refusal(parked)
        assert (refusal["reason"], refusal["grant_id"]) == (HOLD_RECORD_UNREADABLE_AT_REVOKE, grant["grant_id"])
        assert result["budget_pause"]["state"] == bp.STATE_RESUME_GRANTED
    else:
        assert result["budget_pause"]["state"] == bp.STATE_PAUSED and result["budget_pause"]["grant"]["revoked_at"]
    fresh = queue.resume_budget_paused_task(tid)
    assert fresh["ok"] and fresh["grant_id"] != grant["grant_id"]


@pytest.mark.parametrize("gap", ["none", "at-census", "at-park", "all", "stop"])
def test_deferred_reaper_repark_survives_manual_restart_read_gaps(tmp_path, monkeypatch, gap):
    """After a dead worker's unused grant is revoked on the reaper's copy and parking defers,
    RUNNING keeps the exact pause locator through manual-Restart read gaps while Stop still wins."""
    from ouroboros import budget_pause as bp, server_restart, working_checkpoint
    from ouroboros.cancel_intents import request_cancel
    from ouroboros.task_results import load_task_result
    from supervisor import restart_retention as rr, worker_health as health
    from supervisor.task_reaper import TerminalFileRecoveryPending
    from tests._worker_recovery_helpers import InertProcess

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_kw: 5.0)
    monkeypatch.setattr(server_restart, "end_task_runs", lambda *_a, **_kw: None)
    tid = "resuming"
    task, pause = _parked(tmp_path, monkeypatch, task_id=tid, scope="root")
    grant = queue.resume_budget_paused_task(tid)
    assert grant["ok"] and tid not in queue.BUDGET_ROOT_FENCES
    assert not working_checkpoint.checkpoint_path(tmp_path, tid, 1).exists()
    meta = workers.RUNNING[tid] = {"task": workers.PENDING.pop(), "worker_id": 0, "attempt": 1}
    w = SimpleNamespace(busy_task_id=tid, proc=InertProcess())
    w.proc.terminate()
    workers.WORKERS[0] = w
    job = {"worker": w, "task_id": tid, "task": dict(task), "meta": meta, "worker_id": 0,
           "attempt": 1, "exitcode": 1, "drive_root": str(tmp_path)}
    read = bp.budget_pause_row

    def blocked(root, task_id):
        if "_budget_pause_resume" in job["task"]:
            return read(root, task_id)
        raise OSError("pause lock unavailable")

    with monkeypatch.context() as reaper_gap:
        reaper_gap.setattr(bp, "budget_pause_row", blocked)
        with pytest.raises(TerminalFileRecoveryPending):
            health._complete_exact_budget_pause_after_death(job, tmp_path, job["task"], tid, 1)
    assert read(tmp_path, tid)["grant"]["revoked_at"] and job["task"]["_budget_pause"]["exact_continuation"]
    assert meta["task"]["_budget_pause"]["exact_continuation"] and tid in queue.BUDGET_ROOT_FENCES
    assert workers.RUNNING[tid] is meta and not workers.PENDING
    workers.WORKERS.clear()  # only the inert handle, no OS signal is needed

    def gap_in(fn):
        def wrapper(*args, **kwargs):
            with monkeypatch.context() as inner:
                inner.setattr(bp, "budget_pause_row", blocked)
                return fn(*args, **kwargs)

        return wrapper

    if gap in ("all", "at-census"):
        monkeypatch.setattr(rr, "census_without_saved_pauses", gap_in(rr.census_without_saved_pauses))
    if gap in ("all", "at-park", "stop"):
        monkeypatch.setattr(rr, "park_saved_running_rows", gap_in(rr.park_saved_running_rows))
    if gap == "stop":
        request_cancel(tmp_path, tid, reason="owner stop", source="owner", requested_by="owner")
    markers = [key for key in meta["task"] if key.startswith("_budget_pause")]
    with monkeypatch.context() as restart:
        stopped = _restart_door(tmp_path, restart, workers)
    result = load_task_result(tmp_path, tid, strict=True)
    if gap == "stop":
        assert stopped == [tid] and result["status"] == "cancelled" and result["cancel_origin"]["source"] == "owner"
        assert not workers.PENDING
        return
    assert not stopped and result["status"] == "scheduled" and len(workers.PENDING) == 1, (
        stopped, result["status"], len(workers.PENDING), markers)
    workers.PENDING.clear()
    queue.BUDGET_ROOT_FENCES.clear()
    assert queue.restore_pending_from_snapshot() == 1
    [back] = workers.PENDING
    assert not back.get("_budget_pause_resume") and tid in queue.BUDGET_ROOT_FENCES
    assert back["_budget_pause"]["checkpoint"]["source_ref"] == pause["source_ref"]
    new = queue.resume_budget_paused_task(tid)
    assert new["ok"] and new["grant_id"] != grant["grant_id"], new


def _planned_restart_door(tmp_path, monkeypatch, *, checkout=(True, "fixture checkout landed")):
    """The agent's planned restart as its drain performs it (``server._perform_supervisor_restart``): the
    composition root's own teardown; every effect an inert recording double (admission, the checkout, the
    waits and handoffs, the queue, the returns, the pool, the snapshot, the exit request). Returns the door's
    steps in order. Nothing here stops a process, writes a store or exits."""
    import server
    from ouroboros import body_adoption, delegate_recovery, owner_wait, server_restart
    from supervisor import evolution_lifecycle, queue, restart_retention, workers
    from supervisor import workspace_preparation as admission

    steps = []
    monkeypatch.setattr(admission, "pause_admission", lambda timeout=None: steps.append(("pause_admission",)) or True)
    monkeypatch.setattr(body_adoption, "bind_restart", lambda restart, *_a: restart)
    monkeypatch.setattr(server, "_safe_restart_serialized", lambda restart, **kw: restart(**kw))
    monkeypatch.setattr(server, "_managed_update_pending_kwargs", lambda: {})
    monkeypatch.setattr(server, "_planned_delegate_restart_transaction_id", "")
    monkeypatch.setattr(server, "_request_restart_exit", lambda: steps.append(("exit",)))
    monkeypatch.setattr(server_restart, "release_agent_restart", lambda *_a: None)  # a refused checkout's legs
    monkeypatch.setattr(evolution_lifecycle, "disable_evolution_projection", lambda: None)
    monkeypatch.setattr(evolution_lifecycle, "pause_evolution_campaign", lambda *_a: None)
    monkeypatch.setattr(owner_wait, "prepare_owner_wait_handoffs", lambda *_a: steps.append(("owner_waits",)) or set())
    monkeypatch.setattr(delegate_recovery, "prepare_planned_restart_handoffs",
                        lambda *_a, **_k: steps.append(("delegate_handoffs",)) or set())
    monkeypatch.setattr(workers, "direct_chat_turns", lambda: [])
    monkeypatch.setattr(queue, "name_queue_returns",
                        lambda pending, door, *, update_return_id: steps.append(("read_queue", door)) or pending)
    monkeypatch.setattr(restart_retention, "prepare_restart_returns",
                        lambda *_a, transaction_id, **_k: steps.append(("name_returns", transaction_id)))
    monkeypatch.setattr(restart_retention, "name_late_returns",
                        lambda _root, named: steps.append(("late_returns", named)))
    monkeypatch.setattr(queue, "publish_queue_snapshot", lambda reason: steps.append(("snapshot", reason)) or True)
    monkeypatch.setattr(queue, "reopen_queue_returns", lambda door: steps.append(("reopen_returns", door)))
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, REPO_DIR=tmp_path, RUNNING={}, PENDING=[], load_state=dict,
                          update_state=lambda change: change({}),
                          safe_restart=lambda **kw: steps.append(("checkout", kw)) or checkout,
                          kill_workers=lambda **kw: steps.append(("kill_workers", kw)))
    server._perform_supervisor_restart(ctx)
    return steps


def test_the_owner_restart_records_its_cause_so_continue_is_offered_and_an_earlier_stop_stays_a_stop(
        tmp_path, monkeypatch):
    """F1: the Restart door's kill used to write a bare ``cancelled`` (no origin), so
    every root it interrupted refused Continue as ``interruption_cause_unrecorded``.
    The door now carries its typed cause through the existing failure writer; an owner
    Stop requested before the Restart keeps its own cause (never overwritten)."""
    from ouroboros.cancel_intents import request_cancel
    from ouroboros.owner_continue import continuation_eligibility
    from ouroboros.task_results import STATUS_CANCELLED, load_task_result
    from supervisor.continuation_admission import admit_continuation

    _install_queue(tmp_path, monkeypatch)
    from supervisor import workers
    events = _pool_events(workers, monkeypatch)
    _running_root(tmp_path, workers, "restart-root")
    _running_root(tmp_path, workers, "stopped-root", worker_id=1)
    request_cancel(tmp_path, "stopped-root", reason="Stop now", source="http_single", requested_by="owner",
                   requested_stop_policy="immediate")

    assert sorted(_restart_door(tmp_path, monkeypatch, workers)) == ["restart-root", "stopped-root"]

    restarted = load_task_result(tmp_path, "restart-root")
    assert restarted["status"] == STATUS_CANCELLED
    assert restarted["cancel_origin"]["source"] == "owner_restart"
    assert restarted["cancel_origin"]["requested_by"] == "owner"
    assert continuation_eligibility(restarted, "restart-root") == {
        "eligible": True, "cause": "owner_restart", "refusal": ""}
    stopped = load_task_result(tmp_path, "stopped-root")
    assert stopped["cancel_origin"]["source"] == "http_single", "the earlier Stop outranks the Restart"
    assert continuation_eligibility(stopped, "stopped-root")["refusal"] == "stopped_by_owner"
    assert _done_ids(events) == ["restart-root", "stopped-root"]

    admitted = admit_continuation("restart-root", action_nonce="restart-press-0001")
    assert admitted["ok"] is True and admitted["held"] is False, admitted
    assert admit_continuation("stopped-root", action_nonce="stopped-press-0001")["error"] == "stopped_by_owner"


def test_a_graceful_shutdown_records_its_cause_and_panic_records_none(tmp_path, monkeypatch):
    """The graceful doors (planned restart, SIGTERM teardown, the hung-restart
    cleanup) pass ``server_shutdown``: a technical interruption. Panic's exact
    call passes nothing, so its kill stays ineligible."""
    import inspect

    import server
    from ouroboros.owner_continue import continuation_eligibility
    from ouroboros.server_restart import _shutdown_task_cleanup_args
    from ouroboros.task_results import load_task_result

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _running_root(tmp_path, workers, "graceful-root")
    status, reason = _shutdown_task_cleanup_args(restart_requested=False)
    workers.kill_workers(force=True, terminal_status=status, result_reason=reason, stop_source="server_shutdown")
    graceful = load_task_result(tmp_path, "graceful-root")
    assert graceful["status"] == "cancelled"
    assert graceful["cancel_origin"] == {"source": "server_shutdown", "reason": reason}
    assert continuation_eligibility(graceful, "graceful-root")["eligible"] is True

    _running_root(tmp_path, workers, "panic-root")
    workers.kill_workers(force=True, archive_service_logs=False, reconcile_delegate_custody=False)  # Panic
    panicked = load_task_result(tmp_path, "panic-root")
    assert panicked["status"] == "failed" and "cancel_origin" not in panicked
    assert continuation_eligibility(panicked, "panic-root")["refusal"] == "interruption_cause_unrecorded"

    # Every graceful kill door of the composition root passes the typed cause: the planned restart's
    # one kill as it runs (inert doubles), the server's teardown and hung-restart cleanup by their source.
    restart_status, restart_reason = _shutdown_task_cleanup_args(restart_requested=True)
    planned = [step[1] for step in _planned_restart_door(tmp_path, monkeypatch) if step[0] == "kill_workers"]
    assert [(kill["terminal_status"], kill["result_reason"], kill["stop_source"]) for kill in planned] == [
        (restart_status, restart_reason, "server_shutdown")]
    for door in (server.lifespan, server._emergency_process_cleanup):
        source = inspect.getsource(door)
        kills = source.count("terminal_status=cleanup_status")
        assert kills and source.count('stop_source="server_shutdown"') == kills, door.__name__


def test_an_unreadable_intent_store_records_no_cause_and_a_retried_write_keeps_the_doors(tmp_path, monkeypatch):
    """No cause is better than a guessed one: an unreadable cancel-intent store could
    hide an owner Stop, so the write carries no origin (Continue stays refused). A
    kill whose terminal write failed keeps the door's cause in its retry custody."""
    from ouroboros import task_results
    from ouroboros.owner_continue import continuation_eligibility
    from ouroboros.task_results import load_task_result

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _running_root(tmp_path, workers, "unknown-cause")
    (tmp_path / "state" / "cancel_intents.json").write_text("{not json", encoding="utf-8")
    workers.kill_workers(force=True, terminal_status="cancelled", result_reason=RESTART_REASON,
                         stop_source="owner_restart")
    unknown = load_task_result(tmp_path, "unknown-cause")
    assert unknown["status"] == "cancelled" and "cancel_origin" not in unknown
    assert continuation_eligibility(unknown, "unknown-cause")["refusal"] == "interruption_cause_unrecorded"
    (tmp_path / "state" / "cancel_intents.json").unlink()

    _running_root(tmp_path, workers, "retried-root")
    real_write = task_results.write_task_result
    failures = {"left": 2}  # the kill's own write, then the in-kill retry of its custody marker

    def failing_once(root, task_id, status, **fields):
        if task_id == "retried-root" and status == "cancelled" and failures["left"]:
            failures["left"] -= 1
            raise OSError("disk full")
        return real_write(root, task_id, status, **fields)

    monkeypatch.setattr(task_results, "write_task_result", failing_once)
    workers.kill_workers(force=True, terminal_status="cancelled", result_reason=RESTART_REASON,
                         stop_source="owner_restart")
    assert failures["left"] == 0
    retained = next(row for row in workers.PENDING if row["id"] == "retried-root")
    assert workers._terminalization_retry_spec(retained)["stop_source"] == "owner_restart"
    assert load_task_result(tmp_path, "retried-root")["status"] == "running"
    assert workers._settle_terminalization_retry_task(retained) is True
    retried = load_task_result(tmp_path, "retried-root")
    assert retried["status"] == "cancelled" and retried["cancel_origin"]["source"] == "owner_restart"


@pytest.mark.parametrize("ending", ["resume", "stop", "panic"])
def test_a_package_keeps_a_checkouts_started_evolution_cycles_for_that_checkout(tmp_path, monkeypatch, ending):
    """#6067: checkout, then package, then checkout over one data folder. The package gives a worker none of the
    checkout's cycles and ends only the one that never started; a paused one, one a restart returned to run and one
    whose first launch was given back keep their ids, until the checkout goes on with them or a Stop ends them."""
    from ouroboros import budget_pause, working_checkpoint
    from ouroboros.gateway.state import _raw_work_facts
    from ouroboros.gateway.work_status import CHECKOUT_WAIT, classify_member
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.work_stop import restored_row_class
    from supervisor import evolution_lifecycle
    from supervisor.restart_retention import prepare_restart_returns
    from tests._budget_pause_exact_helpers import _idle_worker, _loop_ctx
    from tests._restart_saved_work_helpers import _ack, _stop_and_boot
    from tests._work_stop_helpers import live_panic

    packaged = [False]
    monkeypatch.setattr(evolution_lifecycle, "packaged_body", lambda *_a: packaged[0])
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    monkeypatch.setattr(workers, "_evolution_assignment_error", lambda _row: "")  # its campaign still stands
    monkeypatch.setattr(workers, "repo_writer_task_allowed", lambda _task: True)
    sent, kept = [], {"paused", "returned", "given-back"}
    ids = lambda: {row["id"] for row in workers.PENDING}

    _parked(tmp_path, monkeypatch, task_id="paused", extra={"type": "evolution", "admitted_dispatch": "possible"})
    write_task_result(tmp_path, "returned", "running", chat_id=0, root_task_id="returned")
    working_checkpoint.save_round(_loop_ctx(tmp_path, "returned")[1], "pre_effect")
    workers.RUNNING["returned"] = {"task": _queued("returned", type="evolution", root_task_id="returned",
                                                   admitted_dispatch="possible"), "worker_id": 1, "attempt": 1}
    for task_id, fields in (("given-back", {"_attempt": 2}), ("unstarted", {})):
        write_task_result(tmp_path, task_id, "scheduled", chat_id=0)
        workers.PENDING.append(_queued(task_id, **{"type": "evolution", "root_task_id": task_id, **fields,
                                                   "admitted_dispatch": "none"}))
    prepare_restart_returns(tmp_path, workers.RUNNING, workers.PENDING, transaction_id="to-package")
    _ack(tmp_path, "to-package")

    packaged[0] = True
    _stop_and_boot(queue, workers)
    assert ids() == kept | {"unstarted"}
    returned = next(row for row in workers.PENDING if row["id"] == "returned")
    assert returned["_working_recovery"]["source_ref"] and "_budget_pause_hold" not in returned, "free to run, but here"
    for _pass in range(2):
        _idle_worker(workers, sent)
        workers.assign_tasks()
        assert ids() == kept and not sent and not workers.RUNNING
    assert load_task_result(tmp_path, "unstarted")["status"] == "cancelled"
    assert "cancelled" not in {load_task_result(tmp_path, task_id)["status"] for task_id in kept}
    rows = {row["id"]: dict(row) for row in workers.PENDING}
    assert {task_id: restored_row_class(tmp_path, row, queue.BUDGET_ROOT_FENCES) for task_id, row in rows.items()} == {
        "paused": "paused", "returned": "not_starting", "given-back": "not_starting"}
    [waits] = classify_member({"activity_id": "returned", "phase": "queued"},
                              _raw_work_facts(rows["returned"], pending=True))["reasons"]
    assert waits["text"] == CHECKOUT_WAIT
    for task_id in sorted(kept):  # Resume here would answer yes and leave the cycle queued with no pause to lift
        refused = queue.resume_budget_paused_task(task_id)
        assert (refused["ok"], refused["error"]) == (False, "evolution_packaged_body"), task_id
        assert "source checkout" in refused["message"]
    assert {row["id"]: row for row in workers.PENDING} == rows
    assert budget_pause.budget_pause_row(tmp_path, "paused")["state"] == budget_pause.STATE_PAUSED

    if ending == "stop":
        assert set(queue.stop_evolution_tasks("owner stop")["cancelled"]) == kept
        queue.persist_queue_snapshot(reason="evolve_off")
    workers.WORKERS.clear()
    if ending == "panic":
        live_panic(tmp_path, monkeypatch)
        assert workers.kill_workers(force=True, stop_source="panic", archive_service_logs=False,
                                    reconcile_delegate_custody=False, retain_saved_work=True)
    packaged[0] = False
    _stop_and_boot(queue, workers)
    assert ids() == (set() if ending == "stop" else kept)
    _idle_worker(workers, sent)
    workers.assign_tasks()
    assert not sent, "each waits for the Resume its last stop asks for"
    if ending != "resume":
        return
    assert budget_pause.budget_pause_row(tmp_path, "paused")["state"] == budget_pause.STATE_PAUSED
    for task_id in ("returned", "paused"):
        assert queue.resume_budget_paused_task(task_id)["ok"], task_id
        _idle_worker(workers, sent)
        workers.assign_tasks()
        assert sent.pop()["id"] == task_id and task_id in workers.RUNNING
        workers.RUNNING.clear()
