"""Full-qualification regressions through real admission and Pause consumers."""
from types import SimpleNamespace

import pytest

from tests._budget_pause_exact_helpers import _install_queue
from tests.test_batch4_repair_compositions import _running
from tests.test_owner_pause import _owner_park
from tests.worker_pool_support import affirm_ready



def _park(root, monkeypatch, queue, workers):
    from ouroboros import budget_pause
    from supervisor.events_budget import install_exact_budget_pause
    from supervisor.owner_pause_control import request_owner_pause

    assert request_owner_pause("root", request_id="qualified-pause")["ok"]
    row = _owner_park(root, monkeypatch, "root", [], root="root")
    ctx = SimpleNamespace(DRIVE_ROOT=root, RUNNING=workers.RUNNING, PENDING=workers.PENDING,
                          WORKERS=workers.WORKERS, sort_pending=lambda: None,
                          persist_queue_snapshot=queue.persist_queue_snapshot, bridge=None)
    install_exact_budget_pause(ctx, "root", budget_pause.exact_pause_marker(row)["checkpoint"])
    return row


def test_custody_becoming_unreadable_after_paused_state_refuses_resume(tmp_path, monkeypatch):
    from ouroboros import process_custody, owner_pause

    queue, _, workers = _install_queue(tmp_path, monkeypatch)
    _running(tmp_path, workers)
    _park(tmp_path, monkeypatch, queue, workers)
    assert owner_pause.read_fence(tmp_path, "root")["state"] == "paused"
    path = process_custody.ledger_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"corrupt":\n', encoding="utf-8")
    refused = queue.resume_budget_paused_task("root")
    assert refused["error"] == "owner_pause_effects_unsettled"
    assert any(row["kind"] == "process_custody_unreadable" for row in refused["blockers"])
    assert "its custody record could not be read" in refused["message"]
    assert "acceptable_unknown" not in refused
    assert "root" in queue.BUDGET_ROOT_FENCES


@pytest.mark.parametrize("stage", ["observation", "assignment", "consumption"])
def test_exact_resume_never_opens_a_replacement_owner_fence(tmp_path, monkeypatch, stage):
    from ouroboros import budget_pause, owner_pause
    from ouroboros.model_wait import ModelWaitInterrupted
    from tests._budget_pause_exact_helpers import _loop_ctx
    from supervisor import continuation_admission

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_kw: 5.0)
    _running(tmp_path, workers)
    _park(tmp_path, monkeypatch, queue, workers)
    replacement = []
    def replace_fence():
        with owner_pause.launch_lock(tmp_path, "root"):
            owner_pause.release_fence(tmp_path, "root", reason="prior generation released")
        fence, created = owner_pause.install_fence(tmp_path, "root", request_id="replacement")
        assert created
        replacement.append(fence)
    if stage == "observation":
        observe = continuation_admission.conflicting_writers
        def observe_then_replace(*args, **kwargs):
            result = observe(*args, **kwargs)
            replace_fence()
            return result
        monkeypatch.setattr(continuation_admission, "conflicting_writers", observe_then_replace)
        assert queue.resume_budget_paused_task("root")["error"] == "selection_authority_changed"
    else:
        assert queue.resume_budget_paused_task("root")["ok"]
        sent = []
        workers.WORKERS[0] = affirm_ready(SimpleNamespace(wid=0, busy_task_id=None, reaping=False,
                                            in_q=SimpleNamespace(put=lambda task: sent.append(dict(task)))))
        if stage == "assignment":
            replace_fence()
        workers.assign_tasks()
        if stage == "assignment":
            assert not sent
        else:
            assert [task["id"] for task in sent] == ["root"]
            ctx, limit = _loop_ctx(tmp_path, "root")
            ctx.budget_pause_resume = sent[0]["_budget_pause_resume"]
            saved = budget_pause.load_budget_pause(ctx)
            replace_fence()
            monkeypatch.setattr("ouroboros.owner_wait.restore_continuation_state", lambda *_a, **_kw: None)
            monkeypatch.setattr("ouroboros.owner_wait.rebind_restored_route", lambda *_a, **_kw: (None, "max"))
            monkeypatch.setattr(budget_pause, "_hold_control_reason", lambda _ctx: "stop")
            usage = {}
            with pytest.raises(ModelWaitInterrupted):
                budget_pause.resume_paused_loop(limit.tools, saved, list(limit.messages), {}, usage, set(),
                                                budget_remaining_usd=5.0)
            assert usage["budget_pause_hold"]["error"] == "ValueError: owner_pause_fence_changed"
    assert owner_pause.read_fence(tmp_path, "root") == replacement[0]


@pytest.mark.parametrize("crossing", ["before-door", "before-reading", "repeat-before-reading", "after-first-look",
                                      "repeat-after-first-look", "after-failed-look", "reopened-after-failed-look",
                                      "after-list-look"])
def test_exact_resume_leaves_a_pause_pressed_after_the_request_began(tmp_path, monkeypatch, crossing):
    """The Resume lifts only the Pause its first look at the tree saw. A look that failed saw none, so the Pause that
    is closed by the time the door opens is not lifted either, nor is the stop left behind one that opened again
    meanwhile; a general (list) Resume looks before it asks."""
    from ouroboros import budget_pause, delegate_resume, owner_pause
    from ouroboros.gateway.task_pause import api_task_pause
    from ouroboros.gateway.tasks import api_task_resume
    from supervisor import budget_resume, events_mind_controls
    from tests._budget_pause_exact_helpers import _idle_worker, _parked
    from tests._work_stop_helpers import act_at
    from tests.test_continue_blocker_diagnostics import _http

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_kw: 5.0)
    repeat, moment = crossing.startswith("repeat-"), crossing.removeprefix("repeat-").removeprefix("reopened-")
    reopened = crossing.startswith("reopened-")
    if repeat:
        _running(tmp_path, workers)
        _park(tmp_path, monkeypatch, queue, workers)
    else:
        _parked(tmp_path, monkeypatch, task_id="root")
    [row] = workers.PENDING
    assert row["_budget_pause"]["exact_continuation"]
    prior = owner_pause.read_fence(tmp_path, "root") or {}
    presses = []

    def press():
        assert not queue._queue_lock._is_owned()
        presses.append(_http(api_task_pause, "root", {"request_id": "newer-owner-pause", "actor": "owner"}))
        if reopened:
            owner_pause.release_fence(tmp_path, "root", reason="owner_resume")
            queue.BUDGET_ROOT_FENCES.pop("root", None)

    if moment == "after-failed-look":
        look = owner_pause.asked_pause

        def unanswered(*_args, **_kwargs):
            raise OSError("the store did not answer")

        def failed_look(*args, **kwargs):
            with monkeypatch.context() as busy:
                busy.setattr(owner_pause, "read_fence", unanswered)
                return look(*args, **kwargs)

        monkeypatch.setattr(owner_pause, "asked_pause", failed_look)
    act_at(monkeypatch, *{
        # resume_asked has returned; the addressed Resume has not entered its door.
        "before-door": (delegate_resume, "with_resume_decisions"),
        "after-failed-look": (delegate_resume, "with_resume_decisions"),
        "before-reading": (budget_resume, "observe_exact_resume"),
        "after-first-look": (owner_pause, "read_fence"),
        "after-list-look": (events_mind_controls, "_kept_pause")}[moment],
        press, after=moment in {"after-first-look", "after-list-look"})
    if moment == "after-list-look":
        response = events_mind_controls._apply({"action": "resume_task", "task_id": "root", "actor_task_id": "coordinator",
                                                "action_nonce": "resume-all", "general": True, "list_call": "resume-all"})
    else:
        status, response = _http(api_task_resume, "root")
        assert status == (503 if moment == "after-failed-look" else 409), response
    [(pause_status, pause)] = presses
    assert pause_status in {200, 202} and pause["ok"], pause
    fence = owner_pause.read_fence(tmp_path, "root")
    if repeat:
        assert pause["fence_id"] == prior["fence_id"] and pause["duplicate"]
    assert (response["error"], response["message"]) == (
        ("owner_pause_custody_unreadable",
         "Resume refused: The current stop or permission to resume could not be verified. Try again later.")
        if moment == "after-failed-look" else
        ("selection_authority_changed", "Resume refused: This request could not be verified against the task's current "
         "state. Check the task again and use the options it shows now.")), response
    assert owner_pause.fence_closed(fence) is not reopened
    assert fence["fence_id"] == pause["fence_id"] and not fence.get("resume_grant")
    assert "newer-owner-pause" in fence["requests"]
    assert budget_pause.budget_pause_row(tmp_path, "root")["state"] == budget_pause.STATE_PAUSED
    assert "_budget_pause_resume" not in row
    sent = []
    _idle_worker(workers, sent)
    workers.assign_tasks()
    assert not sent


def test_a_press_that_joins_a_pause_while_its_resume_is_granted_outlives_that_resume(tmp_path, monkeypatch):
    """The durable half of a second press (``install_fence``, which waits for no queue lock) lands between the grant's
    last look at the Pause and its record. The grant names the presses it answers, so its use lifts no later one."""
    from ouroboros import owner_pause
    from supervisor import budget_resume
    from tests._budget_pause_exact_helpers import _idle_worker, _loop_ctx
    from tests._work_stop_helpers import act_at
    from tests.test_budget_pause_lineage_restore import _consume

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_kw: 5.0)
    _running(tmp_path, workers)
    _park(tmp_path, monkeypatch, queue, workers)
    paused = owner_pause.read_fence(tmp_path, "root")

    def join():
        assert queue._queue_lock._is_owned()
        fence, created = owner_pause.install_fence(tmp_path, "root", request_id="joins")
        assert not created and fence["fence_id"] == paused["fence_id"]

    act_at(monkeypatch, budget_resume, "_exact_custody_refusal", join, after=True)
    assert queue.resume_budget_paused_task("root")["ok"]
    sent = []
    _idle_worker(workers, sent)
    workers.assign_tasks()
    [started] = sent
    ctx, limit = _loop_ctx(tmp_path, "root", attempt=started["_attempt"])
    _consume(monkeypatch, ctx, limit, started["_budget_pause_resume"])
    fence = owner_pause.read_fence(tmp_path, "root")
    assert set(fence["requests"]) == {*paused["requests"], "joins"} and fence["fence_id"] == paused["fence_id"]
    assert owner_pause.fence_closed(owner_pause.member_fence(ctx)), "the resumed root parks at its next safe boundary"
