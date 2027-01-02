"""#5887: four press orders that still went wrong after #5886, plus two small ones.

1. A subagent resumed under the fence being lifted keeps its grant when its
   task resumes; a grant from an older fence is still revoked.
2. A subagent already resumed under an answered task's Pause no longer holds
   a sibling's Resume or the tree's.
3. A Pause whose durable fence landed still answers accepted when the queue
   row's hold changed while the fence was being written.
4. A mind Resume carries the Pause it saw when asked: a Pause pressed after
   the call refuses the queued event, and an unreadable capture refuses too.
Small: an empty-control attempt never erases a sayable refusal; an answered
root's member Resume says to use Resume on the main task first.
"""

import json
from types import SimpleNamespace

import pytest

from tests._budget_pause_exact_helpers import _install_queue, _parked
from tests._owner_pause_ended_helpers import _live_tree


# --- Case 1 -----------------------------------------------------------------

def test_child_granted_under_lifted_fence_survives_root_resume(tmp_path, monkeypatch):
    from supervisor import events_budget as eb

    q, _state, workers = _install_queue(tmp_path, monkeypatch)
    child, _row = _parked(tmp_path, monkeypatch, task_id="child", root_task_id="root", scope="global",
                          extra={"parent_task_id": "root", "delegation_role": "subagent"})
    fence = eb._set_root_budget_pause_locked("root", {"scope": "root", "root_task_id": "root",
                                                      "reason": "budget", "fence_id": "fence-1"})
    assert q.BUDGET_ROOT_FENCES["root"]["fence_id"] == "fence-1"
    # Owner-direct Resume of the subagent under the standing root latch.
    result = q.resume_budget_paused_task("child")
    assert result["ok"], result
    assert child["_budget_pause_resume"]["root_fence_id"] == "fence-1"

    # The root's Resume lifts the latch and runs the descendant pass.
    q.BUDGET_ROOT_FENCES.pop("root")
    grant = {"grant_id": "root-grant", "generation": 2, "root_resume_basis": eb.resume_basis("root", {}, {})}
    held, _markers, _rebound = eb.hold_root_resume_descendants(
        q, "root", {"fence_id": "fence-1", "cause": "budget"}, grant, actor_id="root")
    assert "child" not in held, held
    assert "_budget_pause_hold" not in child
    handoff = child["_budget_pause_resume"]
    assert handoff["root_fence_id"] == "" and handoff["root_grant_id"] == "root-grant"
    assert handoff["root_resume_generation"] == 2
    assert eb.budget_resume_dispatch_allowed(q, child) is True


def test_child_granted_under_older_fence_is_still_revoked_by_root_resume(tmp_path, monkeypatch):
    from supervisor import events_budget as eb

    q, _state, workers = _install_queue(tmp_path, monkeypatch)
    child, _row = _parked(tmp_path, monkeypatch, task_id="child", root_task_id="root", scope="global",
                          extra={"parent_task_id": "root", "delegation_role": "subagent"})
    eb._set_root_budget_pause_locked("root", {"scope": "root", "root_task_id": "root",
                                              "reason": "budget", "fence_id": "fence-1"})
    assert q.resume_budget_paused_task("child")["ok"]
    assert child["_budget_pause_resume"]["root_fence_id"] == "fence-1"
    q.BUDGET_ROOT_FENCES.pop("root")
    grant = {"grant_id": "root-grant", "generation": 2, "root_resume_basis": eb.resume_basis("root", {}, {})}
    # Lifting a DIFFERENT fence than the one the child was granted under.
    eb.hold_root_resume_descendants(q, "root", {"fence_id": "other-fence", "cause": "budget"},
                                    grant, actor_id="root")
    assert "_budget_pause_resume" not in child, "an older fence's grant is not preserved"


def test_dispatch_basis_ignores_grant_change_but_not_new_pause(tmp_path, monkeypatch):
    from supervisor import events_budget as eb

    q, _state, workers = _install_queue(tmp_path, monkeypatch)
    child, _row = _parked(tmp_path, monkeypatch, task_id="child", root_task_id="root", scope="global",
                          extra={"parent_task_id": "root", "delegation_role": "subagent"})
    eb._set_root_budget_pause_locked("root", {"scope": "root", "root_task_id": "root",
                                              "reason": "budget", "fence_id": "fence-1"})
    assert q.resume_budget_paused_task("child")["ok"]
    q.BUDGET_ROOT_FENCES.pop("root")
    grant = {"grant_id": "root-grant", "generation": 2, "root_resume_basis": eb.resume_basis("root", {}, {})}
    eb.hold_root_resume_descendants(q, "root", {"fence_id": "fence-1", "cause": "budget"}, grant, actor_id="root")
    assert eb.budget_resume_dispatch_allowed(q, child) is True
    # A newer stop (different pause_id in the basis) still defeats the choice.
    handoff = child["_budget_pause_resume"]
    handoff["root_resume_basis"] = {**handoff["root_resume_basis"],
                                    "budget": {**handoff["root_resume_basis"]["budget"], "pause_id": "new-pause"}}
    assert eb.budget_resume_dispatch_allowed(q, child) is False


# --- Case 2 -----------------------------------------------------------------

def test_resumed_member_no_longer_blocks_sibling_census(tmp_path, monkeypatch):
    from ouroboros import owner_pause
    from ouroboros.task_results import STATUS_COMPLETED, STATUS_RUNNING, write_task_result
    from supervisor.tree_census import conflicting_writers

    q, _state, workers = _install_queue(tmp_path, monkeypatch)
    write_task_result(tmp_path, "root", STATUS_COMPLETED, root_task_id="root", result="done")
    write_task_result(tmp_path, "sel", STATUS_RUNNING, root_task_id="root", parent_task_id="root",
                      delegation_role="subagent")
    write_task_result(tmp_path, "warm", STATUS_RUNNING, root_task_id="root", parent_task_id="root",
                      delegation_role="subagent")
    write_task_result(tmp_path, "other", STATUS_RUNNING, root_task_id="root", parent_task_id="root",
                      delegation_role="subagent")
    fence, _created = owner_pause.install_fence(tmp_path, "root", request_id="press-1", late_work=True)
    owner_pause.set_fence_state(tmp_path, "root", fence_id=fence["fence_id"],
                                state=owner_pause.FENCE_REQUESTED,
                                selected_members={"warm": {"grant_id": "g-warm", "selected_at": "t"}})
    q.BUDGET_ROOT_FENCES["root"] = {"root_task_id": "root", "fence_id": fence["fence_id"],
                                    "cause": "owner_pause", "status": "paused"}
    # Queued, selected under this fence (a selection carrier).
    q.PENDING.append({"id": "sel", "type": "task", "chat_id": 0, "root_task_id": "root",
                      "parent_task_id": "root", "delegation_role": "subagent",
                      "_resume_selection": {"fence_id": fence["fence_id"], "selected_by": "ouroboros"}})
    # Running, selected only durably (warm child).
    workers.RUNNING["warm"] = {"task": {"id": "warm", "type": "task", "chat_id": 0, "root_task_id": "root",
                                        "parent_task_id": "root", "delegation_role": "subagent"},
                               "worker_id": 1, "attempt": 1}
    # Running, never selected: still a writer.
    workers.RUNNING["other"] = {"task": {"id": "other", "type": "task", "chat_id": 0, "root_task_id": "root",
                                         "parent_task_id": "root", "delegation_role": "subagent"},
                                "worker_id": 2, "attempt": 1}
    blockers = conflicting_writers(q, "root", drive_root=tmp_path, owner_pause_fence_id=fence["fence_id"])
    assert not [b for b in blockers if b.get("task_id") in {"sel", "warm"}], blockers
    assert {"kind": "running_member", "task_id": "other"} in blockers, blockers


# --- Case 3 -----------------------------------------------------------------

def test_pause_accepted_when_hold_changes_while_fence_lands(tmp_path, monkeypatch):
    from ouroboros import owner_pause
    from ouroboros.work_stop import stop_record
    from supervisor.owner_pause_control import request_owner_pause

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _live_tree(tmp_path, workers)
    root_task = workers.RUNNING["root-1"]["task"]
    original = stop_record("saved_work_hold", held_at="2026-10-16T08:00:00+00:00",
                           by={"actor": "host", "task_id": "", "text": "", "at": "2026-10-16T08:00:00+00:00"})
    root_task["_budget_pause_hold"] = original
    newer = stop_record("saved_work_hold", held_at="2026-10-16T08:00:05+00:00",
                        by={"actor": "host", "task_id": "", "text": "", "at": "2026-10-16T08:00:05+00:00"})
    real_install = owner_pause.install_fence

    def install_then_update(*args, **kwargs):
        fence, created = real_install(*args, **kwargs)
        # An update/restart re-parks the row between the fence landing and
        # the queue-latch phase.
        workers.RUNNING["root-1"]["task"]["_budget_pause_hold"] = newer
        return fence, created

    monkeypatch.setattr(owner_pause, "install_fence", install_then_update)
    ack = request_owner_pause("root-1", request_id="press-1")
    assert ack["ok"] is True, ack
    assert queue.BUDGET_ROOT_FENCES["root-1"]["fence_id"] == ack["fence_id"]
    assert owner_pause.fence_closed(owner_pause.read_fence(tmp_path, "root-1"))
    assert workers.RUNNING["root-1"]["task"]["_budget_pause_hold"] == newer, "the newer hold is not erased"


# --- Case 4 -----------------------------------------------------------------

def test_mind_resume_captures_pause_at_call_time(tmp_path, monkeypatch):
    from ouroboros import owner_pause
    from ouroboros.task_results import write_task_result
    from ouroboros.tool_call_log import invocation_scope
    from ouroboros.tools.control_mind import _resume_task

    write_task_result(tmp_path, "target", "running", root_task_id="target")
    fence, _created = owner_pause.install_fence(tmp_path, "target", request_id="p1")
    emitted = []
    ctx = SimpleNamespace(task_id="mind-root", drive_root=tmp_path, pending_events=emitted, event_queue=None)
    with invocation_scope({"tool_call_id": "call-1"}):
        reply = json.loads(_resume_task(ctx, "target", "resume it"))
    assert reply["ok"] and len(emitted) == 1, reply
    event = emitted[0]
    assert event["asked_pause_unreadable"] is False
    assert event["asked_pause"][0][2]["fence_id"] == fence["fence_id"]
    assert set(event["asked_pause"][0][2].get("requests") or ()) == {"p1"}


def test_queued_mind_resume_uses_captured_pause_not_a_later_one(tmp_path, monkeypatch):
    from ouroboros import owner_pause
    from ouroboros.task_results import write_task_result
    from ouroboros.tool_call_log import invocation_scope
    from ouroboros.tools.control_mind import _resume_task
    from supervisor import events_mind_controls

    write_task_result(tmp_path, "target", "running", root_task_id="target")
    owner_pause.install_fence(tmp_path, "target", request_id="p1")
    emitted = []
    ctx = SimpleNamespace(task_id="mind-root", drive_root=tmp_path, pending_events=emitted, event_queue=None)
    with invocation_scope({"tool_call_id": "call-1"}):
        assert json.loads(_resume_task(ctx, "target", "resume it"))["ok"]
    event = emitted[0]
    # A second press joins the same fence after the call: the queued Resume
    # must answer for p1 alone, not adopt the later press.
    owner_pause.install_fence(tmp_path, "target", request_id="p2")
    seen = {}

    def fake_resume(task_id, *, asked=None, **kwargs):
        seen["asked"] = asked
        return {"ok": True, "task_id": task_id}

    import supervisor.queue_transitions as qt
    monkeypatch.setattr(qt, "resume_budget_paused_task", fake_resume)
    outcome = events_mind_controls._apply(event)
    assert outcome["ok"] is True, outcome
    captured = next(fence for (_d, tree), fence in seen["asked"].items() if tree == "target")
    assert set(captured.get("requests") or ()) == {"p1"}, captured


def test_queued_mind_resume_with_unreadable_capture_refuses(tmp_path, monkeypatch):
    from supervisor import events_mind_controls

    calls = []
    import supervisor.queue_transitions as qt
    monkeypatch.setattr(qt, "resume_budget_paused_task", lambda *a, **k: calls.append((a, k)) or {"ok": True})
    outcome = events_mind_controls._apply(
        {"action": "resume_task", "task_id": "target", "actor_task_id": "mind-root",
         "action_nonce": "n1", "reason": "go", "asked_pause": [], "asked_pause_unreadable": True})
    assert outcome == {"ok": False, "error": "owner_pause_custody_unreadable"}, outcome
    assert calls == []


# --- Small ones -------------------------------------------------------------

def test_empty_control_attempt_never_erases_sayable_refusal(tmp_path, monkeypatch):
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.work_stop import ATTEMPT_KEY, _keep_attempt, attempt_record

    write_task_result(tmp_path, "t", "scheduled", root_task_id="t")
    prior = attempt_record({"ok": False, "error": "x", "message": "Resume refused: x"},
                           at="2026-10-16T08:00:00+00:00", answered_at="2026-10-16T08:00:01+00:00",
                           by={"actor": "owner"}, control={"cause": "pause", "fence_id": "f1"})
    assert _keep_attempt(tmp_path, "t", prior)
    assert (load_task_result(tmp_path, "t") or {}).get(ATTEMPT_KEY) == prior
    empty = attempt_record({"ok": False, "error": "y", "message": "Resume refused: y"},
                           at="2026-10-16T08:00:02+00:00", answered_at="2026-10-16T08:00:03+00:00",
                           by={"actor": "owner"}, control={})
    assert _keep_attempt(tmp_path, "t", empty) is False
    assert (load_task_result(tmp_path, "t") or {}).get(ATTEMPT_KEY) == prior


def test_answered_root_resume_words_point_to_main_task(tmp_path):
    from ouroboros.task_results import write_task_result
    from ouroboros.work_stop import resume_outcome, root_is_terminal

    write_task_result(tmp_path, "done", "completed", root_task_id="done", result="ok")
    write_task_result(tmp_path, "live", "running", root_task_id="live")
    assert root_is_terminal(tmp_path, "done") is True
    assert root_is_terminal(tmp_path, "live") is False
    assert root_is_terminal(tmp_path, "absent") is False
    outcome = resume_outcome({"ok": False, "error": "root_still_paused",
                              "root_task_id": "done", "action": "resume_root_first"})
    assert "use Resume on it first" in outcome["message"], outcome
