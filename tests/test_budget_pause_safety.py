"""Pause-generation, persistence-failure and control regressions at real consumers."""

import copy
import json
from types import SimpleNamespace

import pytest

from tests._budget_pause_exact_helpers import _install_queue, _loop_ctx, _parked, _supervisor_ctx
from tests._source_store_helpers import corrupt_retained_source, delete_retained_source
from tests.test_budget_pause_holds import _fenced_member, _idle_worker



@pytest.mark.parametrize("saved_pause,selected", [(True, True), (True, False), (False, False)])
def test_new_saved_pause_does_not_rearm_historic_selected_panic(tmp_path, monkeypatch, saved_pause, selected):
    from supervisor.events_budget import BUDGET_HOLD_KEY, HOLD_PANIC
    from ouroboros import budget_pause
    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    task, _ = _parked(tmp_path, monkeypatch, task_id="root", scope="root")
    if not saved_pause:
        task.pop("_budget_pause")
    if selected:
        task["_resume_selection"] = {"selected_by": "owner", "fence_id": "older-fence", "root_task_id": "root"}
    else:
        task[BUDGET_HOLD_KEY] = {"reason": HOLD_PANIC, "root_task_id": "root"}
    before = copy.deepcopy(task)
    saved = budget_pause.budget_pause_row(tmp_path, "root")
    sent = []
    _idle_worker(workers, sent)
    workers.assign_tasks()
    assert not sent
    assert budget_pause.budget_pause_row(tmp_path, "root") == saved
    if saved_pause or not selected:
        assert task.get(BUDGET_HOLD_KEY) == before.get(BUDGET_HOLD_KEY)
        assert task.get("_resume_selection") == before.get("_resume_selection")
        assert task.get("_budget_pause") == before.get("_budget_pause")
    else:
        assert BUDGET_HOLD_KEY not in task and "_resume_selection" not in task


@pytest.mark.parametrize("late_carrier", ["none", "before_assignment", "before_root_resume"])
def test_new_root_pause_invalidates_child_selection_until_selected_again(tmp_path, monkeypatch, late_carrier):
    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    root, _ = _parked(tmp_path, monkeypatch, task_id="root", scope="root")
    child, _ = _parked(tmp_path, monkeypatch, task_id="child", root_task_id="root")
    sibling = _fenced_member(workers, "sibling", "root")
    first = queue.resume_budget_paused_task("root")
    assert first["ok"] and queue.resume_budget_paused_task("child", selected_by="root")["ok"]
    assert queue.resume_budget_paused_task("sibling", selected_by="root")["ok"]
    old_child = copy.deepcopy(child)
    workers.PENDING.remove(root)  # root ran, then paused for a second time
    root2, _ = _parked(tmp_path, monkeypatch, task_id="root", scope="root")
    assert "_budget_pause_resume" not in child and "_budget_pause" in child
    assert "_budget_pause_hold" in sibling and "_resume_selection" not in sibling
    if late_carrier != "none":
        child.clear()
        child.update(old_child)  # a stale queue carrier cannot bypass either consumer
    sent = []
    _idle_worker(workers, sent)
    if late_carrier != "before_root_resume":
        workers.assign_tasks()
        assert sent == []
    second = queue.resume_budget_paused_task("root")
    assert second["ok"] and second["grant_id"] != first["grant_id"]
    workers.assign_tasks()
    assert [row["id"] for row in sent] == ["root"]
    workers.WORKERS[0].busy_task_id = None
    workers.assign_tasks()
    assert [row["id"] for row in sent] == ["root"]  # root Resume only made children eligible
    assert queue.resume_budget_paused_task("child", selected_by="root")["ok"]
    workers.assign_tasks()
    assert [row["id"] for row in sent] == ["root", "child"]
    assert sent[-1]["_budget_pause_resume"]["root_grant_id"] == second["grant_id"]
    assert "_budget_pause_hold" in sibling and "_resume_selection" not in sibling


def test_assignment_rechecks_root_grant_even_when_no_fence_is_left(tmp_path, monkeypatch):
    from ouroboros import budget_pause

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    root, _ = _parked(tmp_path, monkeypatch, task_id="root", scope="root")
    child, _ = _parked(tmp_path, monkeypatch, task_id="child", root_task_id="root")
    assert queue.resume_budget_paused_task("root")["ok"]
    assert queue.resume_budget_paused_task("child", selected_by="root")["ok"]
    workers.PENDING.remove(root)
    row = budget_pause.budget_pause_row(tmp_path, "root")
    row["grant"]["grant_id"] = "new-root-grant"
    row["resume_generation"] += 1
    budget_pause.set_budget_pause(tmp_path, "root", row)
    sent = []
    _idle_worker(workers, sent)
    workers.assign_tasks()
    assert sent == [] and "_budget_pause_resume" not in child
    assert queue.resume_budget_paused_task("child", selected_by="root")["ok"]
    workers.assign_tasks()
    assert [task["id"] for task in sent] == ["child"]


@pytest.mark.parametrize("marker", [False, True])
def test_legacy_root_resume_selects_only_root_then_one_child(tmp_path, monkeypatch, marker):
    from supervisor.events_budget import _set_root_budget_pause_locked

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    root = _fenced_member(workers, "root", "root")
    root.pop("parent_task_id")
    _fenced_member(workers, "child", "root")
    sibling = _fenced_member(workers, "sibling", "root")
    fence = _set_root_budget_pause_locked("root", {})
    if marker:
        root["_budget_pause"] = {**fence, "physical_calls": 0, "replay_safe": True}
    assert queue.resume_budget_paused_task("root")["ok"]
    assert queue.BUDGET_ROOT_FENCES["root"] == fence
    sent = []
    _idle_worker(workers, sent)
    workers.assign_tasks()
    assert [task["id"] for task in sent] == ["root"]
    assert queue.resume_budget_paused_task("child", selected_by="root")["ok"]
    workers.WORKERS[0].busy_task_id = None
    workers.assign_tasks()
    assert [task["id"] for task in sent] == ["root", "child"] and sibling in workers.PENDING
    # A subsequent pause creates a new fence even though the legacy latch stayed up.
    assert _set_root_budget_pause_locked("root", {})["fence_id"] != fence["fence_id"]


def _dead_granted_task(tmp_path, monkeypatch, *, extra=None):
    from supervisor import worker_health

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    task, row = _parked(tmp_path, monkeypatch, task_id="dead", extra=extra)
    assert queue.resume_budget_paused_task("dead")["ok"]
    _idle_worker(workers, [])
    workers.assign_tasks()
    monkeypatch.setattr(worker_health, "_dead_job_is_current", lambda _job: True)
    monkeypatch.setattr(workers, "send_with_budget", lambda *_a, **_k: None)
    job = {"worker": workers.WORKERS[0], "worker_id": 0, "task_id": "dead", "task": task,
           "meta": workers.RUNNING["dead"], "exitcode": 1, "drive_root": str(tmp_path)}
    return queue, workers, job, row


@pytest.mark.parametrize("snapshot_ok", [True, False])
def test_dead_unconsumed_grant_keeps_exact_hold_when_revocation_stores_fail(tmp_path, monkeypatch, snapshot_ok):
    from ouroboros import budget_pause
    from ouroboros.work_stop import continuation_refusal
    from supervisor import events_budget, worker_health

    queue, workers, job, row = _dead_granted_task(tmp_path, monkeypatch)
    original_grant = copy.deepcopy(job["task"]["_budget_pause_resume"])
    writer, snapshot = budget_pause.set_budget_pause, queue.persist_queue_snapshot
    monkeypatch.setattr(budget_pause, "set_budget_pause", lambda *_a, **_k: (_ for _ in ()).throw(OSError("disk full")))
    monkeypatch.setattr(events_budget, "write_task_result", lambda *_a, **_k: (_ for _ in ()).throw(OSError("disk full")))
    if not snapshot_ok:
        monkeypatch.setattr(queue, "persist_queue_snapshot", lambda **_k: False)
    terminals = []
    monkeypatch.setattr(workers, "_emit_task_done_terminal", lambda *_a, **_k: terminals.append(True))
    worker_health._recover_crashed_task_without_terminal(job, queue)
    assert terminals == [] and not workers.RUNNING
    held = workers.PENDING[0]
    hold = continuation_refusal(held)
    assert hold["grant_id"] == original_grant["grant_id"] and hold["pause_id"] == row["pause_id"]
    assert hold["snapshot_persisted"] is snapshot_ok and "_budget_pause_resume" not in held
    assert held["_budget_pause"]["checkpoint"]["source_ref"] == row["source_ref"]
    sent = []
    _idle_worker(workers, sent)
    workers.assign_tasks()
    assert sent == []
    monkeypatch.setattr(budget_pause, "set_budget_pause", writer)
    monkeypatch.setattr(queue, "persist_queue_snapshot", snapshot)
    assert queue.resume_budget_paused_task("dead")["ok"]
    workers.assign_tasks()
    assert [task["id"] for task in sent] == ["dead"]


@pytest.mark.parametrize("source", ["absent", "truncated_part"])
def test_consumed_grant_without_new_working_source_is_never_reexecuted(tmp_path, monkeypatch, source):
    from ouroboros import budget_pause, delegate_recovery, working_checkpoint as wc
    from ouroboros.shared_values import token_digests
    from ouroboros.task_results import load_task_result
    from supervisor import worker_health

    queue, workers, job, _ = _dead_granted_task(tmp_path, monkeypatch, extra={"execution_timeout_sec": 600})
    ctx, _ = _loop_ctx(tmp_path, "dead")
    handoff = job["task"]["_budget_pause_resume"]
    # The real consumption owner marks the grant before any subsequent effect.
    saved = budget_pause.load_budget_pause(ctx, handoff)
    from ouroboros import owner_wait

    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a, **_k: (None, "max"))
    budget_pause.resume_paused_loop(SimpleNamespace(_ctx=ctx), saved, [], {}, {}, set(),
                                    budget_remaining_usd=5.0)
    spent = budget_pause.budget_pause_row(tmp_path, "dead")
    assert spent["state"] == budget_pause.STATE_RESUMED and spent["grant"]["consumed_at"]
    if source == "absent":
        wc.discard(tmp_path, "dead", ctx.task_attempt)
    else:
        # The rolling file still names the part. Only its first two bytes survived in the task's call container.
        from ouroboros import task_source_store as tss
        from ouroboros.observability import _store_bodies, call_body_name
        from tests._source_store_helpers import delete_source

        digest = token_digests(wc.checkpoint_path(tmp_path, "dead", 1).read_bytes())[0]
        name, container = call_body_name(digest, "json"), tss.call_container_path(tmp_path, "dead")
        part = tss.get_source_bytes(tmp_path, "dead", name, container_path=container)
        assert part and delete_source(tmp_path, "dead", name, container_path=container)
        _store_bodies(tmp_path, "dead", {name: part[:2]})
    # A delayed reaper must close the clock at the observed death: 112 - 100 - 3 = 9 seconds.
    job["meta"].update(started_at=100.0, budget_paused_sec=3.0, model_wait_quota_clock={}, sleep_parked_at=None)
    job["observed_dead_at"] = 112.0
    monkeypatch.setattr(delegate_recovery, "reconcile_unrecoverable_task", lambda *_a, **_k: None)
    monkeypatch.setattr(queue, "enqueue_task", lambda *_a, **_k: pytest.fail("completed effects replayed"))
    terminals = []
    monkeypatch.setattr(workers, "_emit_task_done_terminal", lambda *_a, **kw: terminals.append(kw))
    worker_health._recover_crashed_task_without_terminal(job, queue)
    assert not workers.PENDING and not workers.RUNNING and len(terminals) == 1
    result = load_task_result(tmp_path, "dead", strict=True)
    assert result["status"] == "failed" and result["reason_code"] == "worker_crash_budget_pausing"
    assert result["outcome_axes"]["execution"]["status"] == "infra_failed"
    assert result["execution_consumed"] == {"attempt": 1, "sec": 9.0}
    assert terminals[0]["reason_code"] == result["reason_code"]
    assert budget_pause.budget_pause_row(tmp_path, "dead") == spent


def _died_while_pausing(tmp_path, workers, task_id, wid):
    """A budgeted task (600 s) whose worker died at a fixed clock while its pause was still pausing, before the pause
    had a source and with no working state saved: the confirmed-dead job its reaper receives. Fictitious data."""
    from ouroboros import budget_pause
    from ouroboros.task_results import write_task_result
    from tests._worker_recovery_helpers import _make_worker

    task = {"id": task_id, "type": "task", "chat_id": 0, "text": task_id, "_attempt": 1, "execution_timeout_sec": 600}
    write_task_result(tmp_path, task_id, "running", task_attempt=1, admitted_dispatch_attempt=1)
    budget_pause.set_budget_pause(tmp_path, task_id, {
        "pause_id": f"{task_id}-seed", "state": budget_pause.STATE_PAUSING, "reason": "budget", "task_attempt": 1,
        "source_ref": None})
    worker = _make_worker(wid=wid, busy_task_id=task_id, exitcode=1)
    meta = {"task": task, "attempt": 1, "worker_id": wid, "started_at": 100.0, "budget_paused_sec": 3.0,
            "model_wait_quota_clock": {}, "sleep_parked_at": None}
    workers.WORKERS[wid], workers.RUNNING[task_id] = worker, meta
    return {"kind": "confirmed_dead_worker", "worker_id": wid, "worker": worker, "task_id": task_id, "meta": meta,
            "task": dict(task), "attempt": 1, "exitcode": 1, "drive_root": str(tmp_path), "observed_dead_at": 112.0}


@pytest.mark.parametrize("new_wait", [False, True], ids=["absent", "parked_while_deciding"])
def test_a_lost_pause_a_death_left_settling_ends_as_the_immediate_crash_terminal(tmp_path, monkeypatch, new_wait):
    """#3814: a worker that died while its budget pause was pausing ends alike whether its archive answers at once or
    only later. At once, the reaper finds no working state and writes ``worker_crash_budget_pausing``. Later, the
    archive cannot answer at the death, the attempt waits as a settling row, and the archive recovery pass, reading the
    same absence long after, writes the same fields and toast with the execution clock closed at the recorded death
    (112 - 100 - 3 = 9 of the 600 seconds), the row withdrawn before its ``task_done``. Sends, cost and runs are
    inert."""
    from ouroboros import delegate_recovery
    from ouroboros import evidence_packs as packs
    from ouroboros import working_checkpoint as wc
    from ouroboros.task_results import load_task_result
    from supervisor import worker_health
    from supervisor.restart_retention import settling_pause
    from tests.test_execution_timeout_carry import _archive_recovery

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    sent, done = [], []
    monkeypatch.setattr(workers, "send_with_budget", lambda *a, **k: sent.append((a, k)))
    monkeypatch.setattr(workers, "_emit_task_done_terminal",
                        lambda *a, **k: done.append((a[1:], k, [row["id"] for row in queue.PENDING])))
    monkeypatch.setattr(workers, "reconstruct_task_cost",
                        lambda *_a, **_k: {"cost_accounting_status": "unavailable", "cost_final": False})
    monkeypatch.setattr(delegate_recovery, "reconcile_unrecoverable_task", lambda *_a, **_k: None)
    at_once = _died_while_pausing(tmp_path, workers, "crash-at-once", 0)
    worker_health._recover_crashed_task_without_terminal(at_once, queue)

    def unanswered(*_a, **_k):
        raise packs.EvidenceUnavailable("evidence_unavailable: the index cannot answer now", reason="busy")

    later = _died_while_pausing(tmp_path, workers, "crash-on-read", 1)
    with monkeypatch.context() as busy:
        busy.setattr(wc, "_recovery_bytes", unanswered)
        worker_health._recover_crashed_task_without_terminal(later, queue)
    [row] = queue.PENDING
    closed = {"execution_consumed": {"sec": 9.0, "attempt": 1}}
    assert settling_pause(row)["crash"] == {"exitcode": 1, "closed": closed} and len(sent) == len(done) == 1
    assert load_task_result(tmp_path, "crash-on-read", strict=True)["status"] == "running"
    if new_wait:
        from ouroboros.artifacts import store_actor_source_bytes
        from ouroboros.task_results import write_task_result

        ref = store_actor_source_bytes(tmp_path, "crash-on-read", category="context_checkpoints", source_id="owner-wait-w1",
                                      data=b'{"task_id":"crash-on-read","task_attempt":1,"wait_id":"w1"}', extension="json")
        wait = {"wait_id": "w1", "state": "waiting", "task_attempt": 1, "source_ref": ref}

        def cost_after_park(*_a, **_k):  # the ordinary park is saved after the first read, before the terminal CAS
            write_task_result(tmp_path, "crash-on-read", "running", owner_wait=wait)
            return {"cost_accounting_status": "unavailable", "cost_final": False}

        monkeypatch.setattr(workers, "reconstruct_task_cost", cost_after_park)
    _archive_recovery(queue)  # long after the death: the same absence, read by the duty
    if new_wait:
        stored = load_task_result(tmp_path, "crash-on-read", strict=True)
        assert (stored["status"], stored["owner_wait"]) == ("running", wait) and len(done) == len(sent) == 1
        return
    assert not queue.PENDING and not workers.RUNNING
    assert done[0][2] == done[1][2] == []  # each row left the queue before its task_done

    def ended(task_id, entries):
        stored = load_task_result(tmp_path, task_id, strict=True)
        fields = {key: stored.get(key) for key in ("status", "reason_code", "result", "outcome_axes", "crash_signal",
                                                   "crash_exitcode", "status_reconciled_from", "execution_consumed",
                                                   "cost_accounting_status", "cost_final")}
        return fields, json.loads(json.dumps(entries, default=str).replace(task_id, "<id>"))

    immediate = ended("crash-at-once", [sent[0], done[0]])
    assert (immediate[0]["status"], immediate[0]["reason_code"], immediate[0]["execution_consumed"]) == (
        "failed", "worker_crash_budget_pausing", closed["execution_consumed"])
    assert ended("crash-on-read", [sent[1], done[1]]) == immediate
    settled = [json.loads(line) for line in (tmp_path / "logs" / "supervisor.jsonl").read_text().splitlines()
               if '"archive_recovery_pause_settled"' in line]
    assert [(entry["task_id"], entry["outcome"]) for entry in settled] == [
        ("crash-on-read", "worker_crash_budget_pausing")]


@pytest.mark.parametrize(("source_state", "fences"), [
    ("intact", "budget"),
    ("missing", "acceptance"),
    ("corrupt", "both"),
])
def test_invalid_fences_retain_exact_source_locators(tmp_path, monkeypatch, fences, source_state):
    from ouroboros.work_stop import continuation_refusal

    queue, _, workers = _install_queue(tmp_path, monkeypatch)
    task, row = _parked(tmp_path, monkeypatch, task_id="saved")
    if source_state == "missing":
        delete_retained_source(tmp_path, "saved", row["source_ref"])
    elif source_state == "corrupt":
        corrupt_retained_source(tmp_path, "saved", row["source_ref"], b"broken checkpoint")
    queue.persist_queue_snapshot(reason="test")
    snapshot = json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text())
    for field, name in (("budget_root_fences", "budget"), ("acceptance_fences", "acceptance")):
        if fences in {name, "both"}:
            snapshot[field] = [{"status": "active"}]
    queue.QUEUE_SNAPSHOT_PATH.write_text(json.dumps(snapshot))
    workers.PENDING.clear()
    assert queue.restore_pending_from_snapshot() == 1
    held = workers.PENDING[0]
    assert held["_budget_pause"]["checkpoint"] == task["_budget_pause"]["checkpoint"]
    assert continuation_refusal(held) and held["_budget_pause"]["checkpoint"]["source_ref"] == row["source_ref"]
    sent = []
    _idle_worker(workers, sent)
    workers.assign_tasks()
    assert sent == []
    if source_state != "intact":
        assert not queue.resume_budget_paused_task("saved")["ok"]


@pytest.mark.parametrize("surface,key", [("handoff", "grant_id"),
                                          ("row", "pause_id"), ("grant", "grant_id")])
def test_empty_resume_identity_cannot_match_or_overwrite(tmp_path, monkeypatch, surface, key):
    from ouroboros import budget_pause
    from ouroboros import task_results
    from ouroboros.work_stop import continuation_refusal
    from supervisor.budget_resume import revoke_exact_budget_resume

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    task, _ = _parked(tmp_path, monkeypatch, task_id="malformed")
    assert queue.resume_budget_paused_task("malformed")["ok"]
    row = budget_pause.budget_pause_row(tmp_path, "malformed")
    if surface == "handoff":
        task["_budget_pause_resume"][key] = ""
    else:
        (row if surface == "row" else row["grant"])[key] = ""
    monkeypatch.setattr(budget_pause, "budget_pause_row", lambda *_a: copy.deepcopy(row))
    writes = []
    monkeypatch.setattr(budget_pause, "set_budget_pause", lambda *_a, **_k: writes.append(True))
    assert revoke_exact_budget_resume(task, "restart_before_dispatch") is False
    assert not writes and "_budget_pause_resume" not in task and continuation_refusal(task)
    sent = []
    _idle_worker(workers, sent)
    workers.assign_tasks()
    assert sent == [] and not writes
    if surface != "handoff":
        # Resume independently reads the durable result, not the revoker's cached row.
        read = task_results.load_task_result
        monkeypatch.setattr(task_results, "load_task_result", lambda root, tid, **kw:
            {**read(root, tid, **kw), "budget_pause": row} if tid == "malformed" else read(root, tid, **kw))
        assert not queue.resume_budget_paused_task("malformed")["ok"] and not writes
    else:
        # A damaged handoff cannot permanently veto a fresh, valid durable source.
        assert queue.resume_budget_paused_task("malformed")["ok"] and len(writes) == 2


def test_resume_tool_selects_root_grandchild_and_parent_child_but_no_other_tree(tmp_path, monkeypatch):
    from ouroboros.task_results import STATUS_SCHEDULED, write_task_result
    from ouroboros.tools import control_events, join_ledger
    from supervisor.events_budget import _handle_budget_resume_child

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    _parked(tmp_path, monkeypatch, task_id="root", scope="root")
    _parked(tmp_path, monkeypatch, task_id="grand", root_task_id="root",
            extra={"parent_task_id": "middle", "delegation_role": "subagent"})
    for tid, parent, root in (("middle", "root", "root"), ("grand", "middle", "root"),
                              ("foreign", "other", "other")):
        write_task_result(tmp_path, tid, STATUS_SCHEDULED, parent_task_id=parent,
                          root_task_id=root, delegation_role="subagent")
    events = []
    monkeypatch.setattr(control_events, "_emit_control_event", lambda _ctx, evt: events.append(evt) or "live")
    monkeypatch.setattr(join_ledger, "_record_child_decision_beacon", lambda *_a, **_k: None)
    ctx = SimpleNamespace(task_id="root", drive_root=tmp_path, task_metadata={})
    assert "Resume requested" in join_ledger._resume_child_task(ctx, "grand")
    assert "not a child" in join_ledger._resume_child_task(ctx, "foreign")
    assert "not a child" in join_ledger._resume_child_task(ctx, "unknown")
    ctx.task_id = "middle"
    assert "Resume requested" in join_ledger._resume_child_task(ctx, "grand")
    assert "not a child" in join_ledger._resume_child_task(ctx, "root")
    assert queue.resume_budget_paused_task("root")["ok"]
    outcomes = []
    _handle_budget_resume_child(events[0], _supervisor_ctx(tmp_path, workers, queue, [], outcomes))
    assert outcomes[-1]["ok"] is True


@pytest.mark.parametrize("control", ["panic", "stop"])
def test_hold_reads_controls_from_canonical_budget_root(tmp_path, monkeypatch, control):
    from ouroboros import budget_pause, model_wait
    from ouroboros.cancel_intents import request_cancel

    queue, _, _ = _install_queue(tmp_path, monkeypatch)
    ctx, _ = _loop_ctx(tmp_path / "execution", "split")
    ctx.budget_drive_root = tmp_path
    monkeypatch.setattr(model_wait, "current_model_wait", lambda: None)
    assert budget_pause._hold_control_reason(ctx) == ""
    if control == "panic":
        monkeypatch.setattr(model_wait, "current_model_wait",
                            lambda: SimpleNamespace(control_reason=lambda: "panic"))
    else:
        request_cancel(tmp_path, "split", reason="owner_stopped", source="test")
    assert budget_pause._hold_control_reason(ctx) == ("panic" if control == "panic" else "cancelled")


def test_failed_finite_lifetime_read_refuses_delegation_without_reset(tmp_path, monkeypatch):
    from ouroboros import config, model_wait
    from ouroboros.tools import delegate

    monkeypatch.setattr(config, "get_task_abs_ceiling_sec", lambda: 100.0)
    ctx = SimpleNamespace(task_id="bounded", task_started_at=1.0)
    waiter = SimpleNamespace(task_id="bounded", execution_window_remaining=lambda: (_ for _ in ()).throw(OSError("unknown")))
    monkeypatch.setattr(model_wait, "current_model_wait", lambda: waiter)
    assert delegate.bounded_max_seconds(ctx, 20).refusal_code == "task_lifetime_unknown"
    waiter.execution_window_remaining = lambda: 8.5
    result = delegate.bounded_max_seconds(ctx, 20)
    assert not result.refusal_code and result.seconds == 8


def test_a_lane_turns_exact_pause_is_parked_by_the_supervisor_from_its_row(tmp_path, monkeypatch):
    """A direct turn is a conversation-lane RUNNING row: its carrier's body returns the pause event, the
    supervisor parks the SAME id (RUNNING -> PENDING) exactly as for any carried task -- one path, so no
    duplicate park -- and the owner's Resume continues it. (The in-process park and its failure path are
    gone with the server-thread lane: the ordinary path is the only one.)"""
    from ouroboros import budget_pause
    from supervisor import message_bus, worker_process
    from tests._budget_pause_exact_helpers import _fast_hold, _quiet_external
    from tests.conversation_carrier_support import lane_row, park_lane_pause

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    ctx, limit = _loop_ctx(tmp_path, "direct", direct=True)
    ctx.current_chat_id = 7
    _fast_hold(monkeypatch, budget_pause)
    _quiet_external(monkeypatch, budget_pause)
    with pytest.raises(budget_pause.BudgetPauseRequested) as raised:
        budget_pause.request_pause(limit, rail=budget_pause.RAIL_GLOBAL_EXHAUSTED,
                                   scope="global", reason_text="budget")
    task = {"id": "direct", "type": "task", "chat_id": 7, "text": "work",
            "project_id": "fixture", "_is_direct_chat": True, "_attempt": 1}
    slot = lane_row(workers, task)
    events = []
    monkeypatch.setattr(message_bus, "get_bridge", lambda: SimpleNamespace(push_log=lambda _evt: None))
    agent = SimpleNamespace(handle_task=lambda _task: [budget_pause.pause_event(task, raised.value.pause)])
    assert budget_pause.dispatch_fenced("direct")
    try:
        worker_process.run_worker_task(agent, dict(workers.RUNNING["direct"]["task"]), wid=slot.wid,
                                       out_q=SimpleNamespace(put=events.append), repo_dir=str(tmp_path),
                                       drive_root=str(tmp_path))
        # The carrier emits the pause once, addressed by its slot (beside the start phase any carried task reports).
        [event] = [row for row in events if row["type"] != "direct_turn_phase"]
        assert event["type"] == "budget_pause" and event["_is_direct_chat"] is True and event["worker_id"] == slot.wid
        park_lane_pause(event)
        assert workers.PENDING[0]["id"] == "direct" and workers.PENDING[0]["_budget_pause"]
        assert not workers.RUNNING and slot.busy_task_id is None
        assert queue.resume_budget_paused_task("direct")["ok"]
    finally:
        budget_pause.end_dispatch_fence("direct")


def _bare_loop(tmp_path, monkeypatch):
    """The lightest real ``run_llm_loop`` driver: a bare registry, review off, no model."""
    from ouroboros import loop as loop_mod
    from ouroboros.tools.registry import ToolRegistry

    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.setattr(loop_mod, "call_llm_with_retry",
                        lambda *_a, **_k: pytest.fail("a control-ended hold buys no model call"))
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    return loop_mod, registry


def _run(loop_mod, registry, tmp_path, task_id):
    import queue as queue_mod

    return loop_mod.run_llm_loop(
        messages=[{"role": "user", "content": "go"}], tools=registry,
        llm=SimpleNamespace(default_model=lambda: "test-model"), drive_logs=tmp_path,
        emit_progress=lambda _text, *, incident=None: None, incoming_messages=queue_mod.Queue(),
        task_id=task_id, drive_root=tmp_path)


def test_hold_ended_by_deadline_outside_the_model_call_is_a_truthful_terminal(tmp_path, monkeypatch):
    """A budget-pause HOLD ended by the task's own deadline raises ``ModelWaitInterrupted``
    from the budget tails, OUTSIDE the model-call try. The loop rejoins the same
    control rails a live wait uses — a no-call ``deadline_local`` terminal — instead
    of surfacing a generic task exception (``infra_failed``/``task_exception``)."""
    from ouroboros.model_wait import ModelWaitInterrupted

    loop_mod, registry = _bare_loop(tmp_path, monkeypatch)
    # The pre-round exit (soft landing -> request_pause -> hold) is where the hold lives.
    monkeypatch.setattr(loop_mod, "_maybe_early_finalize",
                        lambda *_a, **_k: (_ for _ in ()).throw(ModelWaitInterrupted("deadline")))
    text, usage, trace = _run(loop_mod, registry, tmp_path, "hold-deadline")
    assert usage["execution_status"] == "failed" and usage["reason_code"] == "deadline_local"
    assert trace["forced_finalization"]["control_reason"] == "deadline"
    assert isinstance(text, str) and text


def test_an_interruption_the_model_call_rail_already_routed_is_not_routed_twice(tmp_path, monkeypatch):
    """The outer rail is for holds only: a Stop the model-call handler re-raised (the
    supervisor owns its settlement) keeps propagating with its evidence, and the
    control handler runs exactly once for it."""
    from ouroboros.model_wait import ModelWaitInterrupted

    loop_mod, registry = _bare_loop(tmp_path, monkeypatch)
    monkeypatch.setattr(loop_mod, "_call_round_model",
                        lambda _call: (_ for _ in ()).throw(ModelWaitInterrupted("cancelled")))
    real = loop_mod._handle_model_wait_control
    routed = []

    def counting(ctx, error, **kw):
        routed.append(error.control_reason)
        return real(ctx, error, **kw)

    monkeypatch.setattr(loop_mod, "_handle_model_wait_control", counting)
    with pytest.raises(ModelWaitInterrupted) as raised:
        _run(loop_mod, registry, tmp_path, "stop-once")
    assert routed == ["cancelled"] and raised.value.control_rails_seen is True
    assert isinstance(getattr(raised.value, "_ouroboros_loop_usage", None), dict)


def test_a_zero_dispatch_selection_is_rechecked_against_the_live_root_grant_at_dispatch(tmp_path, monkeypatch):
    """#1196 review finding 4: a child carrying a SELECTED ``_budget_pause_hold``
    (no exact grant handoff) returned True from ``budget_resume_dispatch_allowed``
    immediately, so after a global-scope re-pause of its root — which raises no
    new fence — it dispatched on the old selection. Both carriers are now bound
    to the root grant they were selected under; a stale one returns to an
    UNSELECTED hold and is re-bound and re-selectable under the next root Resume."""
    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    root, _ = _parked(tmp_path, monkeypatch, task_id="root", scope="root")
    sibling = _fenced_member(workers, "sibling", "root")
    first = queue.resume_budget_paused_task("root")
    assert first["ok"] and queue.resume_budget_paused_task("sibling", selected_by="root")["ok"]
    assert "_resume_selection" in sibling and "_budget_pause_hold" not in sibling
    assert sibling["_resume_selection"]["root_grant_id"] == first["grant_id"]
    workers.PENDING.remove(root)  # the root ran on, then paused AGAIN under global scope: no new fence
    _parked(tmp_path, monkeypatch, task_id="root", scope="global")
    assert "root" not in queue.BUDGET_ROOT_FENCES
    sent = []
    _idle_worker(workers, sent)
    workers.assign_tasks()
    assert sent == [] and "_budget_pause_hold" in sibling and "_resume_selection" not in sibling
    assert sibling["_budget_pause_hold"]["detail"] == "root_resume_generation_stale"
    second = queue.resume_budget_paused_task("root")
    assert second["ok"] and second["grant_id"] != first["grant_id"]
    workers.assign_tasks()
    assert [task["id"] for task in sent] == ["root"]  # the root Resume made the sibling eligible only
    assert queue.resume_budget_paused_task("sibling", selected_by="root")["ok"]
    workers.WORKERS[0].busy_task_id = None
    workers.assign_tasks()
    assert [task["id"] for task in sent] == ["root", "sibling"]
    assert sent[-1]["_resume_selection"]["root_grant_id"] == second["grant_id"]


def test_a_hold_ended_by_control_inside_the_refused_dispatch_rail_is_a_truthful_terminal(tmp_path, monkeypatch):
    """#1196 review finding 7: ``_handle_budget_exceeded`` runs INSIDE the loop's
    ``except BudgetExceeded`` clause; a hold it entered through ``request_pause``
    that a deadline ended raised ``ModelWaitInterrupted`` past the sibling
    ``except Exception`` and reached task_exception. It now rejoins the common
    control rails: a no-call ``deadline_local`` terminal, no model call."""
    from ouroboros import budget_pause, usage_accounting
    from ouroboros.model_wait import ModelWaitInterrupted

    loop_mod, registry = _bare_loop(tmp_path, monkeypatch)
    monkeypatch.setattr(loop_mod, "_call_round_model", lambda _call: (_ for _ in ()).throw(
        usage_accounting.BudgetExceeded("global model budget exhausted", limit_scope="global")))
    monkeypatch.setattr(usage_accounting, "usage_breakdown", lambda *_a, **_k: {"physical_calls": 3})
    monkeypatch.setattr(budget_pause, "request_pause",
                        lambda *_a, **_k: (_ for _ in ()).throw(ModelWaitInterrupted("deadline")))
    text, usage, trace = _run(loop_mod, registry, tmp_path, "hold-budget-rail")
    assert usage["execution_status"] == "failed" and usage["reason_code"] == "deadline_local"
    assert trace["forced_finalization"]["control_reason"] == "deadline"
    assert isinstance(text, str) and text


def test_consumed_resume_crash_retries_current_working_source_without_old_grant(tmp_path, monkeypatch):
    from ouroboros import budget_pause, owner_wait, working_checkpoint as wc
    from supervisor import worker_health

    queue, workers, job, _ = _dead_granted_task(tmp_path, monkeypatch)
    monkeypatch.setattr(worker_health, "_dead_job_is_current", lambda j: workers.RUNNING.get("dead") is j["meta"])
    ctx, limit = _loop_ctx(tmp_path, "dead")
    old = copy.deepcopy(job["task"]["_budget_pause_resume"])
    saved = budget_pause.load_budget_pause(ctx, old)
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a, **_k: (None, "max"))
    budget_pause.resume_paused_loop(SimpleNamespace(_ctx=ctx), saved, [], {}, {}, set(), budget_remaining_usd=5.0)
    # A newer batch owns an unfinished effect. Recovery must keep its UNKNOWN closure.
    limit.messages.append({"role": "user", "content": "new work after Resume"})
    wc.save_round(limit, "pre_effect")
    before = budget_pause.budget_pause_row(tmp_path, "dead")
    worker_health._recover_crashed_task_without_terminal(job, queue)
    [retry] = workers.PENDING
    assert retry["id"] == "dead" and retry["_attempt"] == 2 and not workers.RUNNING
    assert "_budget_pause_resume" not in retry and "_budget_pause" not in retry
    assert budget_pause.budget_pause_row(tmp_path, "dead") == before
    with pytest.raises(ValueError, match="no live single-use grant"):
        budget_pause.load_budget_pause(ctx, old)
    restored = wc.load_recovery(ctx, retry["_working_recovery"])
    assert restored["working"]["boundary"] == "pre_effect"
    assert restored["working"]["pending_tool_call_ids"] == ["call_b"]
    assert any(row.get("content") == "new work after Resume" for row in restored["messages"])
    from tests.test_budget_pause_holds import _idle_worker
    sent = []
    _idle_worker(workers, sent)
    workers.assign_tasks()
    assert [task["id"] for task in sent] == ["dead"]
    assert sent[0]["_working_recovery"] == retry["_working_recovery"]
    from ouroboros import loop
    from tests.test_loop_transport_wait import _loop_kwargs
    from tests.test_working_checkpoint import _registry

    registry = _registry(tmp_path, monkeypatch, "dead", 2)
    registry._ctx.working_recovery = retry["_working_recovery"]
    monkeypatch.setattr(registry, "execute_result", lambda *_a, **_k: pytest.fail("UNKNOWN effect replayed"))
    seen = []

    def dispatch(call, disposition, **kwargs):
        seen.extend(call.messages)
        return {"role": "assistant", "content": "Continued new work", "tool_calls": []}, 0.0

    monkeypatch.setattr(loop, "_dispatch_round_model", dispatch)
    kwargs = {**_loop_kwargs(tmp_path, registry, [], llm=SimpleNamespace(default_model=lambda: "m")), "task_id": "dead"}  # the checkpoint ran on Main
    result, _usage, _trace = loop.run_llm_loop(**kwargs)
    assert result == "Continued new work"
    assert any(row.get("content") == "done a" for row in seen)
    unknown = next(row for row in seen if row.get("tool_call_id") == "call_b")
    assert "UNKNOWN" in unknown["content"] and "NOT re-executed" in unknown["content"]


@pytest.mark.parametrize("path", ["warm", "released", "healthy", "cold", "technical",
                                  "technical_launch", "technical_launch_permission", "technical_search"])
def test_safety_pause_does_not_end_the_loop_or_replay_a_tool(tmp_path, monkeypatch, path):
    from ouroboros import budget_pause, owner_pause, owner_quiz, owner_wait, review_pause, safety, working_checkpoint
    from ouroboros.llm_messages import project_wire_messages
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.post_task_synthesis import task_tool_metrics
    from ouroboros.task_results import write_task_result
    from ouroboros.tool_result_record import read_tool_result_record
    from ouroboros.tools.tool_result import ToolResult
    from supervisor.events_budget import install_exact_budget_pause
    from tests.test_working_checkpoint import _registry

    loop, registry = _bare_loop(tmp_path, monkeypatch)
    task_id = registry._ctx.task_id = "safety-pause"
    registry._ctx.task_attempt = 1
    registry._ctx.owner_wait_callback = lambda *_: None
    technical = path.startswith("technical")
    search_blocked = path == "technical_search"
    cold = technical or path == "cold"
    reason = {
        "technical": "owner_pause_authority_unreadable",
        "technical_launch": "owner_launch_authority_unavailable",
        "technical_launch_permission": "owner_launch_authority_unavailable:permission",
        "technical_search": "dispatch_fence_unreadable",
    }.get(path, "owner_pause")
    if cold:
        registry = _registry(tmp_path, monkeypatch, task_id, 1)
        queue, state, workers = _install_queue(tmp_path, monkeypatch)
        monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_kw: 5.0)
        task = {"id": task_id, "type": "task", "root_task_id": task_id, "chat_id": 1, "_attempt": 1}
        workers.RUNNING[task_id] = {"task": task, "attempt": 1}
    write_task_result(tmp_path, task_id, "running")
    owner_quiz.record_asked(tmp_path, task_id, quiz_id="q1", question="Which path?", options=[],
                            wait_for_answer=False, chat_id=1)
    called = []
    acted = []
    parks = []
    reads = []
    names = (("read_file", "list_files", "web_search", "peek_task") if search_blocked else
             ("read_file", "list_files", "write_file", "search_code"))
    calls = [{"id": str(i), "type": "function", "function": {
        "name": name, "arguments": json.dumps({"query": "synthetic"} if name == "web_search" else {})}}
        for i, name in enumerate(names)]
    search_admissions = []
    if search_blocked:
        from ouroboros import llm, queue_observation
        from ouroboros.tools import search
        from ouroboros.usage_accounting import ControlAuthorityUnavailable

        # A real paid search leg, but no transport, credential resolution, or fallback search.
        monkeypatch.setattr(search, "resolve_web_search_route", lambda **_: {
            "source": "auto", "unavailable": [], "legs": [
                {"source": "openrouter", "backend": "openrouter_server_tool", "model": "test/search"},
                {"source": "ddgs", "backend": "ddgs", "model": ""},
            ],
        })
        monkeypatch.setattr(search, "_search_target", lambda *_: {"provider": "openrouter", "api_key": "synthetic-key"})
        monkeypatch.setattr(search, "_web_search_ddgs", lambda *_: pytest.fail("paid refusal entered fallback"))
        monkeypatch.setattr(queue_observation, "dispatch_probe", lambda *_: {
            "generation": "repaired", "budget_root_fences": [], "members": {}})

        def unreadable_admission(**kwargs):
            search_admissions.append(kwargs["query"])
            raise ControlAuthorityUnavailable("synthetic dispatch-fence read fault", cause=reason)

        monkeypatch.setattr(llm, "openrouter_web_search_server_tool", unreadable_admission)

    def judge_chat(**_):
        if path == "healthy":
            return {"content": "synthetic assessment"}, {}
        if path in {"warm", "cold"}:
            owner_pause.install_fence(tmp_path, task_id, request_id="bench-pause")
        error = ModelWaitInterrupted(reason, role="safety")
        if not technical:
            error.receiver_abandoned = True
            error.ledger_attempt_ids = ["synthetic-safety-attempt"]
        raise error

    def tool(name, args):
        called.append(name)
        if name == "web_search":
            search._web_search(registry._ctx, **args)
            pytest.fail("an unreadable authority returned an ordinary search result")
        if name == "write_file":
            # Exercise the ordinary Safety caller, with no actual provider or side effect.
            msg, _ = safety._safety_model_call(
                client=SimpleNamespace(chat=judge_chat), ctx=registry._ctx, tool_name=name,
                light_model="test-model", use_local=False, call_type="safety_assessment",
                user_prompt="Can I write a test note?", on_usage=lambda _usage: None,
                account="", processing="standard", attempts_limit=1, latch=False)
            assert msg["content"] == "synthetic assessment"
            acted.append(name)
        return ToolResult(status="ok", code="OK", text=f"{name} finished exactly once",
                          meta={"operation_outcome": "completed_no_effect"} if name == "write_file" else {})

    def park(limit, _ctx, *, fence, **_):
        parks.append(fence["fence_id"])
        # Read the fallback a fresh worker can find if this warm wait loses its process
        # before its own wait source is published. The Python stack is not evidence here.
        _, saved = working_checkpoint.read_working(tmp_path, task_id, _ctx.task_attempt)
        assert saved["working"]["boundary"] == "post_batch"
        assert not saved["working"]["pending_tool_call_ids"]
        recorded = {row["tool_call_id"]: row["content"] for row in saved["messages"] if row["role"] == "tool"}
        assert list(recorded) == ["0", "1", "2", "3"]
        assert "read_file finished exactly once" in recorded["0"]
        assert "list_files finished exactly once" in recorded["1"]
        assert "effect may have happened" in recorded["2"] and "NOT STARTED" in recorded["3"]
        assert owner_quiz.quiz_states(tmp_path, task_id)["q1"]["state"] == "open"
        assert not any(r["role"] == "assistant" and r.get("content") == "finished" for r in limit.messages)
        owner_pause.release_fence(tmp_path, task_id, reason="owner_resume")
        return "control:owner_resume"

    def main(call):
        assert len(reads) < 2
        if cold and reads:
            assert call.tools._ctx is not registry._ctx
            assert owner_quiz.quiz_states(tmp_path, task_id)["q1"]["state"] == "open"
        reads.append(list(call.messages))
        msg = ({"role": "assistant", "content": None, "tool_calls": calls} if len(reads) == 1
               else {"role": "assistant", "content": "finished"})
        return msg, 0.0, call.active_context_mode

    monkeypatch.setattr(loop, "_call_round_model", main)
    monkeypatch.setattr(registry, "execute_result", tool)
    if cold:
        # This is a new loop and registry, not a resumed Python stack. The
        # supervisor issues the grant from the paused row and assigns that row.
        monkeypatch.setattr(review_pause, "live_detached_operations", lambda _: [])
        try:
            with pytest.raises(budget_pause.BudgetPauseRequested) as paused:
                _run(loop, registry, tmp_path, task_id)
        finally:
            budget_pause.end_dispatch_fence(task_id)
        assert len(reads) == 1 and not acted
        assert paused.value.pause["resume_point"]["unanswered_tool_call_ids"] == []
        if technical:
            assert paused.value.pause["rail"] == budget_pause.RAIL_CONTROL_AUTHORITY
            assert paused.value.pause["cause"] == reason
            assert paused.value.pause["resume_policy"] == "authority_readable"
        assert owner_quiz.quiz_states(tmp_path, task_id)["q1"]["state"] == "open"
        fixture = _supervisor_ctx(tmp_path, workers, queue, [], [])
        install_exact_budget_pause(fixture, task_id, budget_pause.exact_pause_marker(paused.value.pause)["checkpoint"])
        assert not workers.RUNNING
        parked_state = budget_pause.budget_pause_row(tmp_path, task_id)["state"]
        if technical:
            # The injected read failure ended with the interrupted call. At confirmation the supervisor
            # rechecks the now-readable source and grants the saved attempt without an owner press.
            assert parked_state == "resume_granted"
        else:
            assert parked_state == "paused"
            assert queue.resume_budget_paused_task(task_id)["ok"]
        sent = []
        _idle_worker(workers, sent)
        workers.assign_tasks()
        [resumed] = sent
        assert resumed["id"] == task_id
        restored = _registry(tmp_path, monkeypatch, task_id, resumed["_attempt"])
        restored._ctx.budget_pause_resume = resumed["_budget_pause_resume"]
        monkeypatch.setattr(restored, "execute_result", lambda *_: pytest.fail("tool replayed after cold Resume"))
        result, usage, _trace = _run(loop, restored, tmp_path, task_id)
        assert budget_pause.budget_pause_row(tmp_path, task_id)["state"] == "resumed"
    else:
        monkeypatch.setattr(review_pause, "live_detached_operations", lambda _: ["synthetic-review"])
        monkeypatch.setattr(owner_wait, "park_owner_pause_warm", park)
        monkeypatch.setattr(owner_wait, "consume_warm_resume", lambda *_a: True)  # one that raises is asked again for ever
        result, usage, _trace = _run(loop, registry, tmp_path, task_id)
    assert len(parks) == (1 if path == "warm" else 0)
    assert result == "finished"
    records = [read_tool_result_record(row) for row in reads[1] if row["role"] == "tool"]
    assert [record["state"] for record in records] == ["recorded"] * 3 + [
        "recorded" if path == "healthy" else "not_started"]
    if path != "healthy":
        interrupted, unreached = records[2:]
        assert interrupted["invocation"]["tool_call_id"] == "2"
        assert interrupted["facts"]["status"] == ("host_error" if technical else "interrupted")
        assert interrupted["facts"].get("invocation_not_started") is not True
        assert unreached["tool_call_id"] == "3"
        assert "invocation" not in unreached and "trace_ref" not in unreached
        assert unreached["facts"].get("control_reason") == (None if technical else reason)
        assert unreached["facts"]["is_error"] is False
    expected = names if path == "healthy" else names[:3]
    assert [r.get("tool") for r in records] == [*expected, *([None] if path != "healthy" else [])]
    assert [row["tool_call_id"] for row in _trace["tool_calls"]] == [str(i) for i in range(len(expected))]
    activity = usage["_pacing_tool_activity"]
    metrics = task_tool_metrics(_trace)
    assert {k: row["calls"] for k, row in activity.items()} == metrics["tool_call_counts"] == dict.fromkeys(expected, 1)
    assert sum(row["error_calls"] for row in activity.values()) == metrics["tool_errors"] == int(technical)
    latest = project_wire_messages(reads[1])
    start = next(i for i, r in enumerate(latest) if r.get("tool_calls")) + 1
    assert [row.get("tool_call_id") for row in latest[start:start + 4]] == ["0", "1", "2", "3"]
    assert "read_file finished exactly once" in latest[start]["content"]
    assert "list_files finished exactly once" in latest[start + 1]["content"]
    assert sorted(called) == sorted(names if path == "healthy" else names[:3])
    assert acted == (["write_file"] if path == "healthy" else [])
    assert search_admissions == (["synthetic"] if search_blocked else [])
    if path != "healthy":
        assert len(reads) == 2
        assert "effect may have happened" in latest[start + 2]["content"]
        left = "ControlAuthorityUnavailable" if search_blocked else reason
        assert f"NOT STARTED: {left}" in latest[start + 3]["content"]
        if not technical:
            assert usage["ledger_attempt_ids"] == ["synthetic-safety-attempt"]


@pytest.mark.parametrize("producer", ["launch", "billing"])
def test_a_raw_authority_refusal_after_a_written_file_parks_the_whole_batch_and_resumes_once(
        tmp_path, monkeypatch, producer):
    """Real producers refuse a paid search leg with a RAW exception after an
    earlier call of the same batch wrote a file: ``owner_pause.submit_model`` turns a launch lock refused for a
    physical reason into ``_PhysicalSendNotStarted(owner_launch_authority_unavailable)``, and
    ``usage_admission.task_billing_fields`` turns a strict result-store read fault into
    ``BillingAuthorityUnavailable(kind="unreadable")``. The exact technical pause keeps the written result, the
    refused call says its effect may have happened and the call it never reached says NOT STARTED; the automatic
    Resume shows all three to the model, and nothing is sent or written again."""
    from ouroboros import (
        budget_pause,
        llm,
        owner_pause,
        platform_layer,
        queue_observation,
        review_pause,
        task_results,
        usage_admission,
    )
    from ouroboros.llm_messages import project_wire_messages
    from ouroboros.tools import search
    from ouroboros.tools.tool_result import ToolResult
    from supervisor.events_budget import install_exact_budget_pause
    from tests.test_working_checkpoint import _registry

    loop, _ = _bare_loop(tmp_path, monkeypatch)
    task_id = "raw-authority"
    registry = _registry(tmp_path, monkeypatch, task_id, 1)
    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_kw: 5.0)
    workers.RUNNING[task_id] = {"task": {"id": task_id, "type": "task", "root_task_id": task_id, "chat_id": 1,
                                         "_attempt": 1}, "attempt": 1}
    task_results.write_task_result(tmp_path, task_id, "running")
    written, called, sends, reads = tmp_path / "note.txt", [], [], []
    monkeypatch.setattr(search, "resolve_web_search_route", lambda **_: {"source": "auto", "unavailable": [], "legs": [
        {"source": "openrouter", "backend": "openrouter_server_tool", "model": "test/search"},
        {"source": "ddgs", "backend": "ddgs", "model": ""}]})
    monkeypatch.setattr(search, "_search_target", lambda *_: {"provider": "openrouter", "api_key": "synthetic-key"})
    monkeypatch.setattr(search, "_web_search_ddgs", lambda *_: pytest.fail("a refused paid leg entered the fallback"))
    monkeypatch.setattr(queue_observation, "dispatch_probe", lambda *_: {
        "generation": "repaired", "budget_root_fences": [], "members": {}})

    def refused_send(**kwargs):
        sends.append(kwargs["query"])
        with monkeypatch.context() as fault:  # the local fault lasts for this one send only
            if producer == "launch":
                def refused_lock(_path, *, outcome, **_):
                    outcome["reason"] = "permission"  # no lock and no contention: a physical refusal

                fault.setattr(platform_layer, "acquire_exclusive_file_lock", refused_lock)
                owner_pause.submit_model(SimpleNamespace(scope=registry._ctx, attempt_id="synthetic-attempt"),
                                         lambda *_: pytest.fail("a refused launch was submitted"), lambda: None)
            else:
                def unreadable(*_a, **_k):
                    raise OSError("synthetic result-store read fault")

                fault.setattr(task_results, "load_task_result", unreadable)
                usage_admission.task_billing_fields({"id": task_id}, task_id, None, tmp_path)
        pytest.fail("the injected fault did not refuse the send")

    monkeypatch.setattr(llm, "openrouter_web_search_server_tool", refused_send)

    def tool(name, args):
        called.append(name)
        if name == "write_file":
            written.write_text((written.read_text() if written.exists() else "") + "line\n")
            return ToolResult(status="ok", code="OK", text="write_file wrote note.txt exactly once")
        search._web_search(registry._ctx, **args)
        pytest.fail(f"{name} returned an ordinary result after a refused send")

    calls = [{"id": str(i), "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
             for i, (name, args) in enumerate((("write_file", {}), ("web_search", {"query": "synthetic"}),
                                               ("peek_task", {})))]

    def main(call):
        reads.append(list(call.messages))
        return ({"role": "assistant", "content": None, "tool_calls": calls} if len(reads) == 1
                else {"role": "assistant", "content": "finished"}), 0.0, call.active_context_mode

    monkeypatch.setattr(loop, "_call_round_model", main)
    monkeypatch.setattr(registry, "execute_result", tool)
    monkeypatch.setattr(review_pause, "live_detached_operations", lambda _: [])
    try:
        with pytest.raises(budget_pause.BudgetPauseRequested) as paused:
            _run(loop, registry, tmp_path, task_id)
    finally:
        budget_pause.end_dispatch_fence(task_id)
    pause = paused.value.pause
    assert (pause["rail"], pause["cause"], pause["resume_policy"]) == (
        (budget_pause.RAIL_CONTROL_AUTHORITY, "owner_launch_authority_unavailable", "authority_readable")
        if producer == "launch" else (budget_pause.RAIL_BILLING_AUTHORITY, "read_failed:OSError", "authority_readable"))
    assert pause["resume_point"]["unanswered_tool_call_ids"] == []  # every call of the batch has its answer
    assert (called, sends, written.read_text(), len(reads)) == (["write_file", "web_search"], ["synthetic"], "line\n", 1)
    install_exact_budget_pause(_supervisor_ctx(tmp_path, workers, queue, [], []), task_id,
                               budget_pause.exact_pause_marker(pause)["checkpoint"])
    assert budget_pause.budget_pause_row(tmp_path, task_id)["state"] == "resume_granted"  # the fault ended
    sent = []
    _idle_worker(workers, sent)
    workers.assign_tasks()
    [resumed] = sent
    restored = _registry(tmp_path, monkeypatch, task_id, resumed["_attempt"])
    restored._ctx.budget_pause_resume = resumed["_budget_pause_resume"]
    monkeypatch.setattr(restored, "execute_result", lambda *_: pytest.fail("a tool replayed after Resume"))
    result, _usage, _trace = _run(loop, restored, tmp_path, task_id)
    assert result == "finished" and budget_pause.budget_pause_row(tmp_path, task_id)["state"] == "resumed"
    latest = project_wire_messages(reads[1])
    start = next(i for i, row in enumerate(latest) if row.get("tool_calls")) + 1
    answers = latest[start:start + 3]
    assert [row.get("tool_call_id") for row in answers] == ["0", "1", "2"]
    assert "write_file wrote note.txt exactly once" in answers[0]["content"]
    assert "effect may have happened" in answers[1]["content"] and "NOT STARTED" in answers[2]["content"]
    # The resumed turns (an ordinary pre-delivery reminder about the written file may add one) start nothing again.
    assert (called, sends, written.read_text()) == (["write_file", "web_search"], ["synthetic"], "line\n")


@pytest.mark.parametrize("reason", ["cancelled", "panic"])
def test_ending_control_does_not_enter_the_tool_batch_pause_rail(monkeypatch, reason):
    from ouroboros.model_wait import ModelWaitInterrupted

    from ouroboros import loop, loop_tool_execution

    error = ModelWaitInterrupted(reason)

    monkeypatch.setattr(loop_tool_execution, "execute_tool_batch", lambda *_a: ([{}], error))
    monkeypatch.setattr(loop_tool_execution, "process_tool_results",
                        lambda *_a, **_kw: pytest.fail("Stop/Panic must not wait on result projection"))
    monkeypatch.setattr(loop, "_handle_model_wait_control",
                        lambda *_a, **_kw: pytest.fail("Stop/Panic must not wait on the tool-batch park"))
    limit = SimpleNamespace(drive_logs=None, task_id="test", messages=[], llm_trace={}, emit_progress=None,
                            tool_schemas=[], accumulated_usage={}, round_idx=1)
    with pytest.raises(ModelWaitInterrupted) as interrupted_batch:
        loop._dispatch_tool_batch(limit, SimpleNamespace(_ctx=object()), [], None, None)
    assert interrupted_batch.value is error


@pytest.mark.parametrize("raw_stop", [False, True], ids=["typed-stop", "raw-stop"])
@pytest.mark.parametrize("park", ["control", "launch", "billing"])
def test_observed_stop_in_a_sibling_wins_over_the_batch_authority_park(tmp_path, monkeypatch, park, raw_stop):
    """A park the batch would keep, typed or as its raw producer raised it, never outranks a Stop a sibling already
    raised, typed or raw: the Stop leaves at once, before any result is projected."""
    from threading import Barrier

    from ouroboros import loop_tool_execution
    from ouroboros.llm_attempt import _PhysicalSendNotStarted
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.usage_accounting import BillingAuthorityUnavailable, ControlAuthorityUnavailable

    loop, registry = _bare_loop(tmp_path, monkeypatch)
    ready = Barrier(2, timeout=3)
    stopped = _PhysicalSendNotStarted("cancelled") if raw_stop else ModelWaitInterrupted("cancelled")
    parked = {"control": ControlAuthorityUnavailable("synthetic authority fault", cause="dispatch_fence_unreadable"),
              "launch": _PhysicalSendNotStarted("owner_launch_authority_unavailable"),
              "billing": BillingAuthorityUnavailable("synthetic billing read fault", kind="unreadable",
                                                     cause="read_failed:OSError")}[park]
    calls = [{"id": name, "type": "function", "function": {"name": name, "arguments": "{}"}}
             for name in ("read_file", "knowledge_read")]

    def execute(_tools, tc, *_args):
        ready.wait()  # actual same segment; both outcomes exist before collection ends
        raise parked if tc["id"] == "read_file" else stopped

    monkeypatch.setattr(loop_tool_execution, "_execute_with_timeout", execute)
    monkeypatch.setattr(loop_tool_execution, "process_tool_results",
                        lambda *_a, **_kw: pytest.fail("the Stop joined the technical pause projection"))
    limit = SimpleNamespace(drive_logs=tmp_path, task_id="synthetic", messages=[], llm_trace={}, emit_progress=None,
                            tool_schemas=[], accumulated_usage={}, round_idx=1)
    with pytest.raises(ModelWaitInterrupted) as result:
        loop._dispatch_tool_batch(limit, registry, calls, None, None)
    assert result.value.control_reason == "cancelled"
    assert result.value is stopped or result.value.previous_error is stopped


@pytest.mark.parametrize("reason", ["busy", "damaged"])
def test_consumed_resume_crash_waits_while_its_working_state_cannot_be_located(tmp_path, monkeypatch, reason):
    """#3814: after a consumed Resume the working state is the only continuation. An index that is held or awaits
    its rebuild leaves the dead attempt in the reaper's custody (``TerminalFileRecoveryPending``), never an
    ``infra_failed`` terminal; the replay after the index answers continues that exact state."""
    from ouroboros import budget_pause, evidence_packs, owner_wait, working_checkpoint as wc
    from supervisor import worker_health
    from supervisor.task_reaper import TerminalFileRecoveryPending

    queue, workers, job, _ = _dead_granted_task(tmp_path, monkeypatch)
    monkeypatch.setattr(worker_health, "_dead_job_is_current", lambda j: workers.RUNNING.get("dead") is j["meta"])
    ctx, limit = _loop_ctx(tmp_path, "dead")
    saved = budget_pause.load_budget_pause(ctx, copy.deepcopy(job["task"]["_budget_pause_resume"]))
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a, **_k: (None, "max"))
    budget_pause.resume_paused_loop(SimpleNamespace(_ctx=ctx), saved, [], {}, {}, set(), budget_remaining_usd=5.0)
    limit.messages.append({"role": "user", "content": "new work after Resume"})
    wc.save_round(limit, "pre_effect")
    before = budget_pause.budget_pause_row(tmp_path, "dead")
    terminals = []
    monkeypatch.setattr(workers, "_emit_task_done_terminal", lambda *_a, **_k: terminals.append(True))
    with monkeypatch.context() as unanswering:
        unanswering.setattr(wc, "prepare_recovery", lambda *_a, **_k: (_ for _ in ()).throw(
            evidence_packs.EvidenceUnavailable("evidence_unavailable: the index cannot answer now", reason=reason)))
        with pytest.raises(TerminalFileRecoveryPending, match=rf"cannot be located now \({reason}\)"):
            worker_health._recover_crashed_task_without_terminal(job, queue)
    assert terminals == [] and "dead" in workers.RUNNING and "dead" not in {t["id"] for t in workers.PENDING}
    assert budget_pause.budget_pause_row(tmp_path, "dead") == before
    worker_health._recover_crashed_task_without_terminal(job, queue)
    [retry] = workers.PENDING
    assert (retry["id"], retry["_attempt"], terminals) == ("dead", 2, [])
    assert wc.load_recovery(ctx, retry["_working_recovery"])["working"]["boundary"] == "pre_effect"
