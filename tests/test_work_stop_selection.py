"""Released stops never regain authority through a Q9 selection.

S4's complete return path uses the real pause, grant, consumption, checkpoint,
restart and assignment owners. Cognition and physical workers use suite doubles.
"""
from contextlib import nullcontext
import copy
import json
from types import SimpleNamespace

import pytest

from ouroboros import budget_pause as bp, working_checkpoint as wc
from ouroboros.control_actor import mind_control, owner_door
from ouroboros.work_stop import SELECTION_KEY, reason_policy, stop_record
from supervisor import events_budget as eb
from supervisor.owner_pause_control import request_owner_pause
from tests._budget_pause_exact_helpers import _install_queue, _loop_ctx
from tests._queue_state import gateway as _gateway
from tests.test_budget_pause_holds import _idle_worker
from tests.test_budget_pause_lineage_restore import _consume, _restart
from tests.test_model_sleep import _cold_park
from tests.test_restart_retention import _pool_events
from tests.worker_pool_support import affirm_ready


gateway = _gateway


def _released_panic_running(root, monkeypatch):
    q, state, workers = _install_queue(root, monkeypatch)
    _pool_events(workers, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **k: 5.0)
    _cold_park(root, monkeypatch, workers, wake_after_sec=3600)
    assert q.persist_queue_snapshot(reason="before_panic")
    workers.PENDING.clear()
    flag = root / "state" / "panic_stop.flag"
    flag.write_text("panic")
    assert q.restore_pending_from_snapshot() == 1
    [task] = workers.PENDING
    assert eb.budget_hold_fact(task)["reason"] == eb.HOLD_PANIC
    flag.unlink()  # the boot consumer removes it after publishing its holds
    with mind_control("mind", "resume"):
        assert q.resume_budget_paused_task("sleeper")["error"] == "panic_requires_owner_resume"
    with owner_door("fixture"):
        resumed = q.resume_budget_paused_task("sleeper")
    assert resumed["ok"] and resumed["released_hold"] == eb.HOLD_PANIC
    assert eb.BUDGET_HOLD_KEY not in task
    sent = []
    _idle_worker(workers, sent)
    workers.assign_tasks()
    assert [row["id"] for row in sent] == ["sleeper"]
    meta = workers.RUNNING["sleeper"]
    ctx, limit = _loop_ctx(root, "sleeper", attempt=meta["attempt"])
    _consume(monkeypatch, ctx, limit, meta["task"]["_budget_pause_resume"])
    exact = bp.budget_pause_row(root, "sleeper")
    assert exact["state"] == bp.STATE_RESUMED and exact["grant"]["consumed_at"]
    wc.save_round(limit, "post_batch")
    return q, workers, exact


@pytest.mark.parametrize("dispatch_room", [True, False], ids=["paid-slot", "money-gone-before-slot"])
def test_owner_panic_selection_of_a_saved_checkpoint(gateway, monkeypatch, dispatch_room):
    from ouroboros.owner_pause import launch_lock
    from ouroboros.task_results import write_task_result
    from ouroboros.work_stop import panic_hold_id
    from supervisor import budget_resume
    from ouroboros.usage_admission import needs_paid_admission
    from tests._budget_pause_exact_helpers import _fast_hold, _quiet_external

    root = gateway.root
    q, state, workers = _install_queue(root, monkeypatch)
    _pool_events(workers, monkeypatch)
    task_id = "paid-exact"
    selected = {"id": task_id, "root_task_id": task_id, "type": "task", "chat_id": 1, "_attempt": 1,
                "execution_timeout_sec": 600, "metadata": {"model": "openrouter::openai/gpt-5.2"}}
    write_task_result(root, task_id, "running", root_task_id=task_id, chat_id=1)
    _, limit = _loop_ctx(root, task_id)
    _fast_hold(monkeypatch, bp)
    _quiet_external(monkeypatch, bp)
    with pytest.raises(bp.BudgetPauseRequested) as parked:
        bp.request_pause(limit, rail=bp.RAIL_BILLING_AUTHORITY, scope="task",
                         reason_text="Fixture ledger was unavailable.")
    bp.end_dispatch_fence(task_id)
    # This queue represents a manual launch after Panic; no stop or boot runs in the test.
    checkpoint = bp.set_budget_pause(root, task_id, {**parked.value.pause, "state": bp.STATE_PAUSED})
    selected["_budget_pause"] = bp.exact_pause_marker(checkpoint)
    eb.hold_budget_row(selected, reason=eb.HOLD_PANIC)
    sibling = {"id": "other-hold", "root_task_id": "other-hold", "type": "task", "chat_id": 1, "_attempt": 1}
    write_task_result(root, sibling["id"], "scheduled", root_task_id=sibling["id"], chat_id=1)
    eb.hold_budget_row(sibling, reason=eb.HOLD_OWNER_RESTART)
    q.PENDING.extend((selected, sibling))
    saved_sibling = copy.deepcopy(sibling)
    with monkeypatch.context() as spent:  # at a reached limit its route needs paid admission (no catalog answers)
        spent.setattr("ouroboros.settings_setup_contract.resolve_total_budget_usd", lambda: 0.0)
        from tests._usage_store_testing import fresh_tariff_reads

        fresh_tariff_reads(spent)  # this test's own empty caches, never another test's rows or the network
        assert needs_paid_admission(selected)
    token = panic_hold_id(selected)
    assert token
    reads = []

    def observe_money(kind):
        assert not q._queue_lock._is_owned()
        with launch_lock(root, task_id, wait=False):
            reads.append(kind)

    def global_money(_state, *, strict, allow_stale, drive_root):
        assert strict and not allow_stale and drive_root == root  # the payer's own ledger
        observe_money("global")
        return 5.0

    def tree_money(disk, task, tree):
        assert (disk, task["id"], tree) == (root, task_id, task_id)
        observe_money("tree")
        return None

    url = f"/api/tasks/{task_id}/resume"
    body = {"expected_panic_hold_id": token}
    with monkeypatch.context() as press:
        press.setattr(state, "budget_remaining", global_money)
        press.setattr(budget_resume, "_root_money_refusal", tree_money)
        response = gateway.client.post(url, json=body)
        assert response.status_code == 200 and response.json()["exact_continuation"], response.text
        assert sorted(reads) == ["global", "tree"]
        assert not workers.RUNNING and sibling == saved_sibling
        current = bp.budget_pause_row(root, task_id)
        grant = current["grant"]
        assert current["state"] == bp.STATE_RESUME_GRANTED and grant["single_use"]
        assert grant["by"]["actor"] == "owner" and grant["by"]["door"] == "api_task_resume"
        assert grant["grant_id"] == response.json()["grant_id"]
        handoff = selected["_budget_pause_resume"]
        for key in ("pause_id", "pause_generation", "task_attempt", "source_ref", "resume_point", "started_at"):
            assert handoff[key] == checkpoint[key] == current[key]
        assert selected["execution_timeout_sec"] == 600 and eb.BUDGET_HOLD_KEY not in selected
        repeated = gateway.client.post(url, json=body)
        assert repeated.status_code == 409 and repeated.json()["error"] == "panic_selection_changed"
        assert bp.budget_pause_row(root, task_id)["grant"] == grant
        assert sorted(reads) == ["global", "tree"]

    # Worker assignment runs its own paid gate; the owner's grant is not a reservation.
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_kw: 5.0 if dispatch_room else 0.0)
    monkeypatch.setattr("ouroboros.usage_admission.global_limit_refusals",  # the tick's off-Q answer: its route pays
                        lambda works, **_k: dict.fromkeys(works, not dispatch_room))
    sent = []
    _idle_worker(workers, sent)
    workers.assign_tasks()
    assert sibling in q.PENDING and eb.budget_hold_fact(sibling) == eb.budget_hold_fact(saved_sibling)
    if dispatch_room:
        assert [row["id"] for row in sent] == [task_id]
        ctx, _ = _loop_ctx(root, task_id, attempt=workers.RUNNING[task_id]["attempt"])
        saved = bp.load_budget_pause(ctx, sent[0]["_budget_pause_resume"])
        assert saved["pause_id"] == checkpoint["pause_id"] and saved["messages"] == limit.messages
    else:
        assert not sent and not workers.RUNNING
        restored = bp.budget_pause_row(root, task_id)
        assert restored["state"] == bp.STATE_PAUSED and restored["source_ref"] == checkpoint["source_ref"]
        assert restored["grant"]["revoke_reason"] == "budget_exhausted_before_dispatch"
        assert selected["_budget_pause"]["checkpoint"]["pause_id"] == checkpoint["pause_id"]
        assert "_budget_pause_resume" not in selected


@pytest.mark.parametrize("actor", ["owner", "mind"])
def test_released_panic_cannot_return_after_pause_before_park_and_ack_restart(tmp_path, monkeypatch, actor):
    from tests.test_work_projection_pause_producers import _works

    q, workers, exact = _released_panic_running(tmp_path, monkeypatch)
    with mind_control("other-mind", ""):
        paused = request_owner_pause("sleeper", request_id="pause-before-park")
    assert paused["ok"] and paused["state"] == "requested"
    _restart(q, workers, monkeypatch)
    [back] = [row for row in workers.PENDING if row["id"] == "sleeper"]
    assert "_budget_pause" not in back and "_budget_pause_resume" not in back
    assert eb.BUDGET_HOLD_KEY not in back and "reason" not in back[SELECTION_KEY]
    assert eb.budget_resume_dispatch_allowed(q, back) is False
    for worker in workers.WORKERS.values():
        worker.busy_task_id = None
    workers.assign_tasks()
    assert SELECTION_KEY not in back and eb.budget_hold_fact(back) is None
    assert not workers.RUNNING, "a new Pause still vetoes dispatch"
    assert "Ouroboros paused it" in json.dumps(_works(tmp_path))
    with mind_control("other-mind", "continue after the update") if actor == "mind" else nullcontext():
        resumed = q.resume_budget_paused_task("sleeper")
    assert resumed["ok"], resumed
    assert eb.BUDGET_HOLD_KEY not in back
    assert bp.budget_pause_row(tmp_path, "sleeper")["grant"] == exact["grant"], "the spent grant is not reissued"
    workers.assign_tasks()
    assert "sleeper" in workers.RUNNING


@pytest.mark.parametrize("failed_publish", [False, True])
def test_two_root_resumes_invalidate_child_selection_without_copying_its_stop(tmp_path, monkeypatch, failed_publish):
    from tests.test_root_resume_selection_survival import _hold_root, _world

    q, workers, _sent = _world(tmp_path, monkeypatch, "saved")
    assert q.resume_budget_paused_task("first", selected_by="saved-root")["ok"]
    child = next(row for row in q.PENDING if row["id"] == "first")
    old = copy.deepcopy(child[SELECTION_KEY])
    assert eb.BUDGET_HOLD_KEY not in child
    root = _hold_root(tmp_path, q, workers)
    if failed_publish:
        before = copy.deepcopy(q.PENDING)
        persist = q.persist_queue_snapshot
        with monkeypatch.context() as failed:
            failed.setattr(q, "persist_queue_snapshot", lambda **kw: False
                           if kw.get("reason") == "budget_hold_selected" else persist(**kw))
            assert q.resume_budget_paused_task("saved-root")["error"] == "snapshot_not_persisted"
        assert q.PENDING == before, "a failed publication restores both the hold and child token"
    assert q.resume_budget_paused_task("saved-root")["ok"]
    current = root[SELECTION_KEY]
    assert current["root_grant_id"] != old["root_grant_id"]
    assert SELECTION_KEY not in child
    hold = eb.budget_hold_fact(child)
    assert hold["reason"] == eb.HOLD_ROOT_FENCE_LIFTED
    assert "cause" not in hold
    assert hold["root_grant_id"] == current["root_grant_id"]
    assert q.resume_budget_paused_task("first", selected_by="saved-root")["ok"]
    assert eb.budget_resume_dispatch_allowed(q, child) is True
    assert eb.budget_hold_fact(next(row for row in q.PENDING if row["id"] == "second")), "no fan-out"


def test_failed_exact_root_resume_preserves_the_owners_existing_child_choice(tmp_path, monkeypatch):
    from tests._budget_pause_exact_helpers import _parked
    from tests.test_budget_pause_holds import _fenced_member

    q, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **k: 5.0)
    _parked(tmp_path, monkeypatch, task_id="root", scope="root")
    child = _fenced_member(workers, "child", "root")
    assert q.resume_budget_paused_task("child")["ok"]
    selected = copy.deepcopy(child[SELECTION_KEY])
    assert eb.budget_resume_dispatch_allowed(q, child) is True
    persist = q.persist_queue_snapshot
    with monkeypatch.context() as failed:
        failed.setattr(q, "persist_queue_snapshot", lambda **kw: False
                       if kw.get("reason") == "budget_exact_resume_granted" else persist(**kw))
        assert q.resume_budget_paused_task("root")["error"] == "snapshot_not_persisted"
    assert child.get(SELECTION_KEY) == selected
    assert eb.budget_hold_fact(child) is None
    assert eb.budget_resume_dispatch_allowed(q, child) is True
    assert q.resume_budget_paused_task("root")["ok"]
    assert eb.budget_resume_dispatch_allowed(q, child) is False
    sent = []
    _idle_worker(workers, sent)
    workers.WORKERS[1] = affirm_ready(SimpleNamespace(wid=1, busy_task_id=None, reaping=False, in_q=SimpleNamespace(
        put=lambda t: sent.append(dict(t)) if t.get("type") != "worker_quiescence" else None)))
    workers.assign_tasks()  # a pass that reaches the child decides its choice: superseded, it is held, not sent
    assert [row["id"] for row in sent] == ["root"]
    assert SELECTION_KEY not in child
    assert eb.budget_hold_fact(child)["reason"] == eb.HOLD_ROOT_FENCE_LIFTED
    assert q.resume_budget_paused_task("child", selected_by="root")["ok"]


@pytest.mark.parametrize("waits", [
    "behind-it", "nominated", "marked-by-it", "for-a-choice", "another-parks", "new-latch", "new-stop"])
def test_a_latch_lifted_while_a_childs_resume_is_read_refuses_nothing_a_new_one_does(tmp_path, monkeypatch, waits):
    """The root's accepted Resume lifts the tree's money latch and leaves the child a wait for a choice: the one this
    press makes. ``nominated``: the root's lands on the second reading, after the press put its own wait on the row.
    ``another-parks``: a member parking later under the same latch only moves its date."""
    from ouroboros.cancel_intents import request_cancel
    from supervisor import queue_transitions
    from tests._budget_pause_exact_helpers import _parked
    from tests._work_stop_helpers import act_at
    from tests.test_budget_pause_holds import _fenced_member

    q, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **k: 5.0)
    _parked(tmp_path, monkeypatch, task_id="root", scope="root")
    child, answers = _fenced_member(workers, "child", "root"), []
    if waits == "marked-by-it":
        child["_budget_pause"] = {**q.BUDGET_ROOT_FENCES["root"], "status": "paused_before_dispatch",
                                  "replay_safe": True, "physical_calls": 0}
    elif waits == "for-a-choice":
        eb.hold_budget_row(child, reason=eb.HOLD_ROOT_FENCE_LIFTED, extra={
            "root_task_id": "root", "root_grant_id": "earlier", "root_resume_generation": 1})

    def meanwhile():
        if waits == "new-latch":
            eb._set_root_budget_pause_locked("root", {"fence_id": "next", "scope": "root"})
        elif waits == "new-stop":
            assert request_cancel(tmp_path, "root", reason="Stop")
        elif waits == "another-parks":
            eb.latch_root_park_locked({"scope": "root", "root_task_id": "root", "paused_at": "later"}, "")
        else:
            answers.append(q.resume_budget_paused_task("root"))

    def at_the_next_reading(act):
        act_at(monkeypatch, queue_transitions, "pending_member_replay_safe", act, after=True)

    at_the_next_reading((lambda: at_the_next_reading(meanwhile)) if waits == "nominated" else meanwhile)
    answers.append(q.resume_budget_paused_task("child"))
    if waits in {"new-latch", "new-stop"}:
        assert answers[0]["error"] == "selection_authority_changed" and SELECTION_KEY not in child, answers
        return
    started = ["child"] if waits == "another-parks" else ["child", "root"]
    assert [answer["ok"] for answer in answers] == [True] * len(started), answers
    assert child[SELECTION_KEY].get("root_grant_id") == answers[0].get("grant_id")
    sent = []
    _idle_worker(workers, sent)
    for _ in range(2):
        workers.WORKERS[0].busy_task_id = None
        workers.assign_tasks()
    assert sorted(row["id"] for row in sent) == started


@pytest.mark.parametrize("marked", [False, True], ids=["behind-it", "marked-by-it"])
@pytest.mark.parametrize(("first", "held_at", "stop"), [
    ("root", "read", ""), ("child", "read", ""), ("child", "nominated", ""), ("child", "reread", ""),
    ("child", "read", "owner"), ("child", "read", "money")])
def test_a_root_and_its_helper_pressed_together_both_resume(tmp_path, monkeypatch, first, held_at, stop, marked):
    """Both never started and stand behind one money latch. The root's own accepted Resume holds its row while it is
    read once more: that wait for its own choice changes nothing for the helper pressed beside it. A real ``stop`` of
    the tree, a new owner Pause or money latch, landing while the root waits so refuses both. The root's hold lands
    just before each of the helper's three comparisons (``held_at``): once it is first read, nominated for its own
    choice, and read again."""
    import threading

    from supervisor import queue_transitions
    from tests.test_budget_pause_holds import _fenced_member

    q, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **k: 5.0)
    latch = dict(eb._set_root_budget_pause_locked("root", {"scope": "root", "root_task_id": "root"}))
    rows = {tid: _fenced_member(workers, tid, "root") for tid in ("root", "child")}
    rows["root"].pop("parent_task_id")
    if marked:
        for row in rows.values():
            row["_budget_pause"] = {**latch, "status": "paused_before_dispatch", "replay_safe": True,
                                    "physical_calls": 0}
    answers, looks, waits = {}, {"root": 0, "child": 0}, []
    child_read, root_holds = threading.Event(), threading.Event()
    real, observe = queue_transitions.pending_member_replay_safe, eb.observe_held_budget_selection

    def press(tid):
        answers[tid] = q.resume_budget_paused_task(tid)

    helper = threading.Thread(target=press, args=("child",), daemon=True)

    def helper_waits():  # what it compares next is read; the root's hold is not there yet
        child_read.set()
        waits.append(root_holds.wait(20))

    def observed(queue, tid, picked=None):
        if (tid, picked, held_at) == ("child", None, "nominated"):
            helper_waits()
        return observe(queue, tid, picked)

    def read(queue, member):
        answer, tid = real(queue, member), member["id"]
        looks[tid] += 1
        if (tid, looks[tid]) == ("child", {"read": 1, "reread": 2}.get(held_at)):
            helper_waits()
        elif (tid, looks[tid]) == ("root", 1) and first == "root":
            helper.start()
            waits.append(child_read.wait(20))
        elif (tid, looks[tid]) == ("root", 2):
            assert eb.budget_hold_fact(rows["root"])["reason"] == eb.HOLD_ROOT_FENCE_MEMBER_SELECTION
            if stop == "owner":
                assert request_owner_pause("root", request_id="beside-both")["ok"]
            elif stop == "money":
                eb._set_root_budget_pause_locked("root", {"fence_id": "next", "scope": "root", "root_task_id": "root"})
            root_holds.set()
            helper.join(20)
        return answer

    monkeypatch.setattr(queue_transitions, "pending_member_replay_safe", read)
    monkeypatch.setattr(eb, "observe_held_budget_selection", observed)
    if first == "child":
        helper.start()
        assert child_read.wait(20)
    press("root")
    helper.join(20)
    assert not helper.is_alive() and all(waits)
    refused = "selection_authority_changed" if stop else ""
    assert [answers[tid].get("error", "") for tid in ("root", "child")] == [refused, refused], answers
    assert stop or q.BUDGET_ROOT_FENCES["root"] == latch, "a choice of one row lifts no latch"
    sent = []
    _idle_worker(workers, sent)
    for _ in range(3):
        workers.WORKERS[0].busy_task_id = None
        workers.assign_tasks()
    assert sorted(row["id"] for row in sent) == ([] if stop else ["child", "root"])


def test_a_held_rows_authority_takes_other_works_rows_only_for_a_writer_census(tmp_path, monkeypatch):
    """Without one it holds no other work's row and reads the latches by key, never the whole map; finding the root's
    own row still looks through the queue."""
    from tests.test_budget_pause_holds import _fenced_member

    class NotWalked(dict):
        def _walked(self):
            raise AssertionError("every entry was taken into the authority")

        __iter__ = keys = items = values = _walked

    q, _state, workers = _install_queue(tmp_path, monkeypatch)
    for root in ("root", "other", "third"):
        eb._set_root_budget_pause_locked(root, {"scope": "root", "root_task_id": root})
    child = _fenced_member(workers, "child", "root")
    _fenced_member(workers, "late", "other")
    with monkeypatch.context() as walked:
        for name in ("BUDGET_ROOT_FENCES", "RUNNING"):
            walked.setattr(q, name, NotWalked(getattr(q, name)))
        with q._queue_lock:
            alone = eb._held_selection_authority(q, child)
    assert alone["rows"] == [] and set(alone["fences"]) == {"root"}
    child["metadata"] = {"continuation": {"predecessor_task_id": "other"}}
    with q._queue_lock:
        after_other = eb._held_selection_authority(q, child)
    assert set(after_other["fences"]) == {"root", "other"}
    assert [[row["id"] for row in rows] for rows in after_other["rows"]] == [["late"], []]


def test_panic_sleep_child_after_two_root_resumes_keeps_its_own_pause(tmp_path, monkeypatch):
    from ouroboros import model_sleep
    from tests._budget_pause_exact_helpers import _fast_hold, _quiet_external
    from tests.test_restart_saved_work import _stop_and_boot, _working_run

    q, state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **k: 5.0)
    _working_run(tmp_path, workers, "root")
    _working_run(tmp_path, workers, "child", parent="root")
    ctx, limit = _loop_ctx(tmp_path, "child")
    ctx.root_task_id = "root"
    ctx.task_metadata = {"parent_task_id": "root", "root_task_id": "root"}
    _fast_hold(monkeypatch, bp)
    _quiet_external(monkeypatch, bp)
    monkeypatch.setattr(model_sleep, "cold_blockers", lambda *a, **k: [])
    ctx._model_sleep = {"sleep_id": "cold-child", "mode": "cold", **model_sleep.selectors(ctx, wake_after_sec=3600)}
    with pytest.raises(bp.BudgetPauseRequested) as parked:
        bp.enter_cold_sleep(limit)
    bp.end_dispatch_fence("child")
    sup = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING=workers.RUNNING, PENDING=workers.PENDING,
                          WORKERS=workers.WORKERS, sort_pending=q.sort_pending,
                          persist_queue_snapshot=q.persist_queue_snapshot, bridge=None)
    eb.install_exact_budget_pause(sup, "child", bp.exact_pause_marker(parked.value.pause)["checkpoint"])
    assert q.persist_queue_snapshot(reason="before-panic")
    flag = tmp_path / "state" / "panic_stop.flag"
    flag.write_text("panic")
    assert _stop_and_boot(q, workers) == 2
    flag.unlink()
    child = next(row for row in q.PENDING if row["id"] == "child")
    assert eb.budget_hold_fact(child)["reason"] == eb.HOLD_PANIC
    with owner_door("fixture"):
        assert q.resume_budget_paused_task("child")["ok"]
    assert eb.BUDGET_HOLD_KEY not in child
    # Quit before the child's dispatch revokes that unused exact grant.
    assert _stop_and_boot(q, workers) == 2
    with owner_door("fixture"):
        assert q.resume_budget_paused_task("root")["ok"]
    sent = []
    _idle_worker(workers, sent)
    workers.assign_tasks()
    assert [row["id"] for row in sent] == ["root"]
    ctx, limit = _loop_ctx(tmp_path, "root", attempt=workers.RUNNING["root"]["attempt"])
    wc.save_round(limit, "post_batch")
    workers.WORKERS.clear()  # physical workers are doubles; preserve their RUNNING records for the stop owner
    assert _stop_and_boot(q, workers) == 2
    assert q.resume_budget_paused_task("root")["ok"]
    child = next(row for row in q.PENDING if row["id"] == "child")
    assert child["_budget_pause"]["reason"] == "sleep"
    assert (eb.budget_hold_fact(child) or {}).get("reason") != eb.HOLD_PANIC
    with mind_control("root", "choose the child again"):
        resumed = q.resume_budget_paused_task("child", selected_by="root")
    assert resumed["ok"], resumed
    assert bp.budget_pause_row(tmp_path, "child")["grant"]["by"]["text"] == "choose the child again"


def test_mind_resume_text_never_becomes_the_next_stop_reason(tmp_path, monkeypatch):
    from tests.test_saved_root_resume_grant import _saved_tree

    q, workers, rows = _saved_tree(tmp_path, monkeypatch)
    prose = "Continue the earlier request after the update"
    with mind_control("another-root", prose):
        assert q.resume_budget_paused_task("saved-root")["ok"]
    selected = rows["saved-root"][SELECTION_KEY]
    assert selected["selected_by"] == "owner", "the existing Q9 door is independent of the actor"
    assert selected["by"]["text"] == prose and selected["by"]["actor"] == "ouroboros"
    assert "reason" not in selected
    assert q.resume_budget_paused_task("first", selected_by="saved-root")["ok"]
    sent = []
    _idle_worker(workers, sent)
    workers.assign_tasks()
    assert sent[0]["id"] == "saved-root"
    with mind_control("another-root", "pause before update"):
        assert request_owner_pause("saved-root", request_id="new-pause")["ok"]
    workers.assign_tasks()
    assert eb.budget_hold_fact(rows["first"])["reason"] == eb.HOLD_ROOT_FENCE_LIFTED
    assert "cause" not in eb.budget_hold_fact(rows["first"])
    assert SELECTION_KEY not in rows["first"]


@pytest.mark.parametrize("kind", ["exact", "warm"])
def test_mind_attribution_on_a_grant_preserves_its_q9_door(tmp_path, monkeypatch, kind):
    from ouroboros.owner_pause import read_fence
    from tests.test_root_resume_selection_survival import _world, _exact_root, _warm_root

    q, workers, _sent = _world(tmp_path, monkeypatch, "saved")
    with mind_control("another-mind", "resume the work"):
        (_exact_root if kind == "exact" else _warm_root)(tmp_path, monkeypatch, q, workers)
    grant = (bp.budget_pause_row(tmp_path, "saved-root")["grant"] if kind == "exact"
             else read_fence(tmp_path, "saved-root")["resume_grant"])
    assert grant["by"]["actor"] == "ouroboros" and grant["by"]["text"] == "resume the work"
    assert grant["selected_by"] == "owner" and "reason" not in grant
    assert q.resume_budget_paused_task("first", selected_by="saved-root")["ok"]


@pytest.mark.parametrize("door", [True, False])
def test_a_grant_names_the_owner_only_through_the_owners_own_resume_door(tmp_path, monkeypatch, door):
    """A cold Resume's notice names who granted it: the owner's own door names the owner; an unbound call (the
    host's own act) names nobody, never the owner by default."""
    from ouroboros.control_actor import owner_door
    from tests.test_root_resume_selection_survival import _world, _exact_root

    q, workers, _sent = _world(tmp_path, monkeypatch, "saved")
    with owner_door("api_task_resume") if door else nullcontext():
        _exact_root(tmp_path, monkeypatch, q, workers)
    grant = bp.budget_pause_row(tmp_path, "saved-root")["grant"]
    if door:
        assert grant["by"]["actor"] == "owner" and grant["by"]["door"] == "api_task_resume"
    else:
        assert grant["by"] == {}
    assert grant["selected_by"] == "owner", "the Q9 door stays independent of who asked"


def test_money_gate_reads_selection_from_dispatch_on_every_send(tmp_path, monkeypatch):
    from tests.test_budget_pause_holds import _fenced_member
    from ouroboros.task_results import write_task_result
    from ouroboros.usage_accounting import AttemptRequest, BudgetExceeded, UsageScope, reserve_attempt, usage_scope

    q, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **k: 5.0)
    root = _fenced_member(workers, "root", "root")
    root.pop("parent_task_id")
    write_task_result(tmp_path, "root", "scheduled", root_task_id="root")
    fence = eb._set_root_budget_pause_locked("root", {"scope": "root", "root_task_id": "root"})
    chosen = _fenced_member(workers, "chosen", "root")
    _fenced_member(workers, "other", "root")
    assert q.resume_budget_paused_task("chosen")["ok"]
    dispatch = json.loads((tmp_path / "state" / "queue_dispatch.json").read_text())
    assert dispatch["members"]["chosen"][SELECTION_KEY] == {"fence_id": fence["fence_id"]}
    assert eb.BUDGET_HOLD_KEY not in dispatch["members"]["chosen"]
    with usage_scope(UsageScope(drive_root=tmp_path, task_id="chosen", root_task_id="root", global_limit_usd=100.0)):
        for _ in range(2):
            assert reserve_attempt(AttemptRequest(model="fixture", provider="openai", reservation_usd=1.0)).attempt_id
        eb._set_root_budget_pause_locked("root", {"fence_id": "next", "scope": "root"})
        assert q.persist_queue_snapshot(reason="next-pause")
        with pytest.raises(BudgetExceeded):
            reserve_attempt(AttemptRequest(model="fixture", provider="openai", reservation_usd=1.0))
    assert SELECTION_KEY not in chosen


@pytest.mark.parametrize("reason,release", [
    ("saved_work_hold", "resume"), ("owner_restart_hold", "resume"), ("panic_hold", "owner"),
])
def test_hold_builder_keeps_release_and_attribution_separate(reason, release):
    by = {"actor": "ouroboros", "task_id": "mind", "text": "explanation", "at": "T"}
    held = stop_record(reason, held_at="T", by=by, binding={"root_task_id": "root"})
    assert held["reason"] == reason and held["release"] == release
    assert held["by"] == by and "text" not in held and "selected" not in held
    assert reason_policy(reason)["ui_code"]
