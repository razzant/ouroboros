"""What a stopped task had changed is saved before its card says "stopped", whichever door the Stop came through (F6).

A running task's Stop and the host's own closure looked at the folder; a Stop of a parked task, of a task whose worker
was gone, and the queue's own drop before assignment did not, and the edits were in no result. Real queue, real cancel
intents and a real Git folder; no capture is mocked except the one made to fail.
"""

from __future__ import annotations

import subprocess
import time
from types import SimpleNamespace

import pytest

from ouroboros import cancel_intents as ci
from ouroboros.headless import task_artifacts_dir
from ouroboros.task_results import load_task_result, write_task_result
from tests._budget_pause_exact_helpers import _parked
from tests.test_ended_work_helpers import _helper_repository, env as _env

env = _env  # the fixture by its own name: an import that reappears as a parameter is a redefinition to the linter
TASK = "solo"


def _folder(tmp_path_factory):
    """A task's own folder with one edit nobody handed in, and what its rows say of it."""
    workspace = _helper_repository(tmp_path_factory)
    base = subprocess.run(["git", "-C", str(workspace), "rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()
    (workspace / "note.txt").write_text("base\nsaved by the task\n", encoding="utf-8")
    return {"workspace_root": str(workspace), "workspace_mode": "external", "metadata": {
        "workspace_root": str(workspace), "workspace_mode": "external", "workspace_preflight": {"git": {"head": base}}}}


def _stop(env, scope="single", **fields):
    ci.request_cancel(env.root, TASK, **{"source": "http_single", "requested_by": "owner", **fields},
                      **({"scope": ci.SCOPE_CASCADE} if scope == "tree" else {}))


def _patch(env):
    return "".join(path.read_text(encoding="utf-8") for path in task_artifacts_dir(env.root, TASK).rglob("*.patch"))


@pytest.mark.parametrize("door", ["stop", "tree", "assignment_pass", "while_the_pass_asks_for_money"])
def test_a_parked_tasks_stop_saves_its_edits_first(env, tmp_path_factory, monkeypatch, door):
    fields = _folder(tmp_path_factory)
    row, _pause = _parked(env.root, env.monkeypatch, task_id=TASK,
                          extra={**fields, "chat_id": 7, "admitted_dispatch": "possible"})
    write_task_result(env.root, TASK, "scheduled", root_task_id=TASK, chat_id=7, **fields)
    if door == "while_the_pass_asks_for_money":  # a reached limit does not end the row before its Stop does
        from ouroboros import usage_admission
        from supervisor import state
        from supervisor.worker_assignment import _assign_before_capacity

        def refused(rows, **_kwargs):
            _stop(env)
            return dict.fromkeys(rows, True)

        row.pop("_budget_pause")
        monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 0.0)
        monkeypatch.setattr(usage_admission, "global_limit_refusals", refused)
        _assign_before_capacity()
        assert load_task_result(env.root, TASK)["status"] == "scheduled" and env.workers.PENDING == [row]
    else:
        _stop(env, door)
    if door == "assignment_pass":  # a parent's Stop is written first and wakes its custody later: the tick is earlier
        from supervisor.worker_assignment import _candidate_ineligible

        row.pop("_budget_pause")  # a continuation about to run, not a row a hold keeps out of the choice anyway
        with env.q._queue_lock:
            assert env.workers._drop_cancelled_pending() is True
        assert [task["id"] for task in env.workers.PENDING] == [TASK] and ci.active_intent(env.root, TASK)
        assert _candidate_ineligible(env.q, row, 5.0, set()) is True
    env.q.drive_cancel_intent_scope(TASK)
    ended = load_task_result(env.root, TASK)
    assert (ended["status"], ended["artifact_status"]) == ("cancelled", "ready_with_changes"), ended
    assert "saved by the task" in _patch(env)
    assert not env.workers.PENDING and not ci.active_intent(env.root, TASK)
    assert ended["artifact_attribution"] == "shared_unproven"  # whose edits they are stays unproven, and said so


@pytest.mark.parametrize("stop", ["over_the_tree", "wrap_up_over_the_tree", "while_its_history_is_read",
                                  "unread_a_second_time", "over_the_parent_alone"])
def test_a_spent_limit_writes_no_end_over_a_stop_that_is_on_its_way(env, tmp_path_factory, monkeypatch, stop):
    """A helper that ran waits in the queue with no saved state, the money is gone, and its parent's whole work was
    stopped a moment ago: the pass that asks for money met the helper before the Stop did, and its edits were in no
    result. A Wrap up of the whole work stops its helpers too, a Stop may come while the pass still counts, and one whose
    second reading fails is still a Stop. One of the parent alone leaves the helper to the money."""
    from ouroboros import usage_admission
    from supervisor import state
    from supervisor.worker_assignment import _assign_before_capacity

    fields, family = _folder(tmp_path_factory), {"root_task_id": "lead", "parent_task_id": "lead", "delegation_role": "subagent"}
    row, _pause = _parked(env.root, env.monkeypatch, task_id=TASK,
                          extra={**fields, **family, "chat_id": 7, "admitted_dispatch": "possible"})
    row.pop("_budget_pause")
    write_task_result(env.root, "lead", "running", root_task_id="lead", chat_id=7)
    write_task_result(env.root, TASK, "scheduled", chat_id=7, **family, **fields)
    target = TASK if stop == "unread_a_second_time" else "lead"

    def press():
        ci.request_cancel(env.root, target, source="http_cascade", requested_by="owner",
                          **({"scope": ci.SCOPE_CASCADE} if "tree" in stop or "history" in stop else {}),
                          **({"requested_stop_policy": ci.STOP_POLICY_FINALIZE} if "wrap_up" in stop else {}))

    if stop == "while_its_history_is_read":
        counted = env.workers.reconstruct_task_cost
        monkeypatch.setattr(env.workers, "reconstruct_task_cost", lambda *a, **k: (press(), counted(*a, **k))[1])
    else:
        press()
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 0.0)
    monkeypatch.setattr(usage_admission, "global_limit_refusals", lambda rows, **_k: dict.fromkeys(rows, True))
    with monkeypatch.context() as failing:
        path, read, seen = ci._intents_path_read(env.root), type(env.root).read_text, []

        def second_look_fails(self, *args, **kwargs):
            if self == path:
                seen.append(self)
                if stop == "unread_a_second_time" and len(seen) == 2:
                    raise PermissionError("fixture: locked for a moment")
            return read(self, *args, **kwargs)

        failing.setattr(type(env.root), "read_text", second_look_fails)
        _assign_before_capacity()
    waiting = load_task_result(env.root, TASK)
    if stop == "over_the_parent_alone":
        assert (waiting["status"], waiting["reason_code"], env.workers.PENDING) == ("failed", "budget_exhausted", [])
        return
    assert waiting["status"] == "scheduled" and env.workers.PENDING == [row], waiting
    if "wrap_up" in stop:
        return  # its own rail stops the helpers and lets the parent finish
    env.q.drive_cancel_intent_scope(target)
    ended = load_task_result(env.root, TASK)
    assert (ended["status"], ended["artifact_status"]) == ("cancelled", "ready_with_changes"), ended
    assert "saved by the task" in _patch(env) and not env.workers.PENDING


def test_a_task_that_never_ran_stops_at_once_and_shows_nobodys_edits_as_its_own(env, tmp_path_factory, monkeypatch):
    import ouroboros.headless as headless
    from ouroboros.task_store import delete_document

    monkeypatch.setattr(headless, "finalize_task_artifacts", lambda *_a, **_k: pytest.fail("nothing ran here"))
    fields = _folder(tmp_path_factory)
    row = {"id": TASK, "type": "task", "chat_id": 7, "root_task_id": TASK, "_attempt": 1, "admitted_dispatch": "none", **fields}
    for door in ("stop", "assignment_pass", "no_queue_row"):
        write_task_result(env.root, TASK, "scheduled", root_task_id=TASK, chat_id=7, **fields)
        env.workers.PENDING[:] = [] if door == "no_queue_row" else [dict(row)]
        _stop(env)
        if door == "assignment_pass":  # it leaves the row to the same custody as every other door
            with env.q._queue_lock:
                assert env.workers._drop_cancelled_pending() is True and env.workers.STOP_OWED == {TASK}
        env.q.drive_cancel_intent_scope(TASK)
        ended = load_task_result(env.root, TASK)
        assert ended["status"] == "cancelled" and ended.get("artifact_status") in (None, "", "missing"), (door, ended)
        assert not env.workers.PENDING and not ci.active_intent(env.root, TASK)
        delete_document(env.root, TASK)


_HANDED_IN = {"content": "Let me hand it in.", "tool_calls": [{"id": "c1", "type": "function", "function": {
    "name": "finish_task", "arguments": '{"action": "finish", "answer": "Half of the page is written."}'}}]}
_KEPT_TO_ITSELF = {"content": "A note to myself.", "tool_calls": [{"id": "c1", "type": "function", "function": {
    "name": "finish_task", "arguments": '{"action": "finish", "silent": true, "answer": "Half of the page is written."}'}}]}


@pytest.mark.parametrize("fields,lead,message", [
    ({"source": "snapshot_restore", "reason": "server_shutdown"}, "", {"content": "Half of the page is written."}),
    ({}, "", {"content": "Half of the page is written."}), ({}, "lead", {"content": "Half of the page is written."}),
    ({}, "lead", _HANDED_IN), ({}, "", _KEPT_TO_ITSELF)], ids=[
        "the-restart-closes-it", "my-human-stops-it", "a-helper", "a-ready-answer-that-waited", "a-silent-finish"])
def test_a_running_task_whose_worker_is_gone_keeps_its_edits_and_its_last_text(env, tmp_path_factory, fields, lead, message):
    from ouroboros.observability import persist_call, preserved_salvage_path

    folder = _folder(tmp_path_factory)
    if lead:
        write_task_result(env.root, lead, "running", root_task_id=lead, chat_id=7)
    write_task_result(env.root, TASK, "running", root_task_id=lead or TASK, chat_id=7, started_at="2026-12-24T10:00:00+00:00",
                      task_attempt=1, **({"parent_task_id": lead, "delegation_role": "subagent"} if lead else {}), **folder)
    persist_call(env.root, task_id=TASK, call_id="llm_0_response", call_type="llm_response",
                 payload={"message": {"content": "An earlier thought."}})
    persist_call(env.root, task_id=TASK, call_id="llm_1_response", call_type="llm_response", payload={"message": message})
    _stop(env, **fields)
    env.q.drive_cancel_intent_scope(TASK)
    ended = load_task_result(env.root, TASK)
    assert (ended["status"], ended["artifact_status"]) == ("cancelled", "ready_with_changes"), ended
    assert "saved by the task" in _patch(env)
    if message is _KEPT_TO_ITSELF:  # what it chose not to say is said by nobody, and no older thought stands in for it
        assert "Half" not in ended["result"] and "thought" not in ended["result"] and "myself" not in ended["result"]
        assert not preserved_salvage_path(env.root, TASK)
        return
    # A helper's draft goes to nobody's chat: its parent reads it on this row or not at all.
    assert "Half of the page is written." in ended["result"] and preserved_salvage_path(env.root, TASK)


@pytest.mark.parametrize("place", ["parked", "worker_gone"])
def test_a_stop_lands_when_the_look_fails_and_says_the_files_failed(env, tmp_path_factory, monkeypatch, place):
    import ouroboros.headless as headless

    def broken(*_args, **_kwargs):
        raise OSError("fixture: the disk is full")

    monkeypatch.setattr(headless, "finalize_task_artifacts", broken)
    fields = _folder(tmp_path_factory)
    if place == "parked":
        _parked(env.root, env.monkeypatch, task_id=TASK, extra={**fields, "chat_id": 7, "admitted_dispatch": "possible"})
    debt = {"native_capture_pending": {"its-session": {"effect": "unknown"}}} if place == "parked" else {}
    write_task_result(env.root, TASK, "scheduled" if place == "parked" else "running", root_task_id=TASK, chat_id=7,
                      **debt, **fields)
    _stop(env)
    env.q.drive_cancel_intent_scope(TASK)
    ended = load_task_result(env.root, TASK)
    assert (ended["status"], ended["artifact_status"]) == ("cancelled", "failed"), ended
    assert not ended.get("native_capture_pending")  # nobody captures for a cancelled task: the debt only held its copy on disk
    assert "could not be saved when it was stopped" in ended["artifact_error"] and not ci.active_intent(env.root, TASK)
    assert ended["workspace_capture_gap"] == "not_saved_at_stop"  # the card's Files row says it


def test_a_restore_that_refuses_a_task_that_ran_keeps_its_edits_and_its_last_text(env, tmp_path_factory):
    """The queue's restore ends a child of a root that entered acceptance review by itself, with no Stop."""
    from ouroboros.observability import persist_call
    from supervisor.ended_work_helpers import cancelled_after_look

    fields = _folder(tmp_path_factory)
    write_task_result(env.root, TASK, "scheduled", root_task_id=TASK, chat_id=7, **fields)
    row = {"id": TASK, "chat_id": 7, "admitted_dispatch": "possible", **fields}
    persist_call(env.root, task_id=TASK, call_id="llm_1_response", call_type="llm_response",
                 payload={"message": {"content": "Half of the page is written."}})
    write_task_result(env.root, TASK, "cancelled", **cancelled_after_look(env.q, row, TASK, result="Not restored."))
    ended = load_task_result(env.root, TASK)
    assert ended["result"].startswith("Not restored.") and "Half of the page is written." in ended["result"]
    assert ended["artifact_status"] == "ready_with_changes"
    assert "saved by the task" in _patch(env)


def test_a_shared_folder_is_not_read_while_a_session_of_the_task_still_writes_there(env, tmp_path_factory, monkeypatch):
    """The session did not end in time: half of an edit under "ready" is worse than the reason and the folder itself."""
    from ouroboros import claudexor_daemon, delegate_custody as custody, delegate_directory
    from supervisor import ended_work_helpers
    from tests._delegated_transport_shared import _LiveRunStub

    fields = _folder(tmp_path_factory)
    where = fields["workspace_root"]
    write_task_result(env.root, TASK, "scheduled", root_task_id=TASK, chat_id=7, **fields)
    assert custody.record_started(env.root, custody.RunCustody(
        run_id="its-session", task_id=TASK, route_id="r", invocation_id="start", root_task_id=TASK,
        execution_root=where, target_root=where, resource_ref=delegate_directory.in_place_ref()))
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda: _LiveRunStub("its-session"))
    monkeypatch.setattr(ended_work_helpers, "_SESSION_END_POLLS", (0.0, 0.0))
    _parked(env.root, env.monkeypatch, task_id=TASK, extra={**fields, "chat_id": 7, "admitted_dispatch": "possible"})
    _stop(env)
    env.q.drive_cancel_intent_scope(TASK)
    ended = load_task_result(env.root, TASK)
    assert (ended["status"], ended["artifact_status"]) == ("cancelled", "missing") and not _patch(env), ended
    assert "still in the folder" in ended["artifact_error"] and ended["workspace_capture_gap"] == "not_saved_at_stop"


@pytest.mark.parametrize("scene", ["own_copy", "same_folder", "order_to_the_tree_failed"])
def test_a_session_that_ends_a_moment_after_the_order_is_no_open_session_on_the_card(env, tmp_path_factory, monkeypatch, scene):
    """An engine takes the order at once and ends the session a little later, so a Stop looks again before it closes the
    card. One that works in the task's own folder is waited for, also when the one order to the whole work failed."""
    from ouroboros import claudexor_daemon, delegate_custody as custody, delegate_custody_reconcile, delegate_directory
    from supervisor import ended_work_helpers
    from tests._delegated_transport_shared import _LiveRunStub

    class Engine(_LiveRunStub):
        def handshake(self, **_kw):
            self.state = "cancelled" if self.cancels else "running"
            return {}

    engine, fields = Engine("its-session"), _folder(tmp_path_factory)
    own_copy = scene == "own_copy"
    where = str(tmp_path_factory.mktemp("copy")) if own_copy else fields["workspace_root"]
    write_task_result(env.root, TASK, "scheduled", root_task_id=TASK, chat_id=7, **fields)
    assert custody.record_started(env.root, custody.RunCustody(
        run_id="its-session", task_id=TASK, route_id="r", invocation_id="start", root_task_id=TASK, execution_root=where,
        target_root=fields["workspace_root"], resource_ref={} if own_copy else delegate_directory.in_place_ref()))
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda: engine)
    monkeypatch.setattr(ended_work_helpers, "_SESSION_END_POLLS", (0.0, 0.0))
    if scene == "order_to_the_tree_failed":
        real, failed = delegate_custody_reconcile.stop_tree_runs, []
        monkeypatch.setattr(delegate_custody_reconcile, "stop_tree_runs", lambda *a, **k: (
            real(*a, **k) if failed else failed.append("once") or (_ for _ in ()).throw(RuntimeError("fixture: a busy store"))))
    _parked(env.root, env.monkeypatch, task_id=TASK, extra={**fields, "chat_id": 7, "admitted_dispatch": "possible"})
    _stop(env, "tree" if scene == "order_to_the_tree_failed" else "single")
    env.q.drive_cancel_intent_scope(TASK)
    ended = load_task_result(env.root, TASK)
    assert (ended["status"], ended["artifact_status"]) == ("cancelled", "ready_with_changes"), ended
    assert len(engine.cancels) == 1 and not ended.get("delegated_runs_unreconciled"), ended


@pytest.mark.parametrize("scope", ["single", "tree"])
def test_a_stop_asks_an_engine_that_does_not_answer_twice_however_many_sessions(env, tmp_path_factory, monkeypatch, scope):
    """A question to a hung engine costs a minute, and that is when a Stop is pressed: one before the first folder is
    looked at, for every session of the work, and one at the end. No end is confirmed; each card says so."""
    from ouroboros import claudexor_daemon, delegate_custody as custody, delegate_directory
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    fields, asked = _folder(tmp_path_factory), []
    lineage = {"root_task_id": TASK, "parent_task_id": TASK, "delegation_role": "subagent", "depth": 1, "chat_id": 7}
    _parked(env.root, env.monkeypatch, task_id=TASK, extra={**fields, "chat_id": 7, "admitted_dispatch": "possible"})
    members = {TASK: {"root_task_id": TASK, "chat_id": 7}, **({"one": lineage, "two": lineage} if scope == "tree" else {})}
    for member, rows in members.items():
        write_task_result(env.root, member, "scheduled", **rows, **fields)
        if member != TASK:
            env.workers.PENDING.append({"id": member, "type": "task", "admitted_dispatch": "possible", **rows, **fields})
        assert custody.record_started(env.root, custody.RunCustody(
            run_id=f"run-{member}", task_id=member, route_id="r", invocation_id=f"start-{member}", root_task_id=TASK,
            execution_root=fields["workspace_root"], target_root=fields["workspace_root"],
            resource_ref=delegate_directory.in_place_ref()))

    def silent():
        asked.append("engine")
        raise ClaudexorUnavailable("daemon_unreachable", "no answer")

    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", silent)
    _stop(env, scope)
    env.q.drive_cancel_intent_scope(TASK)
    assert len(asked) == 2
    for member in members:
        ended = load_task_result(env.root, member)
        assert ended["status"] == "cancelled" and "still in the folder" in ended["artifact_error"], (member, ended)


@pytest.mark.parametrize("claim,done,expected", [
    ({"request_id": "ci_1"}, (), ["helper", "lead", "(their sessions)", "deeper", "parked"]),
    (None, ("lead",), ["helper", "deeper", "parked"])], ids=["stop", "wrap-up"])
def test_a_stop_of_the_whole_work_ends_what_runs_before_it_looks_at_what_is_parked(env, monkeypatch, claim, done, expected):
    """A folder can take half a minute to save; the running root, and the sessions of those parked, would go on working
    and spending meanwhile. A Wrap up lets the root finish: its own sessions go on, and only its helpers are stopped."""
    from supervisor import task_lifecycle

    def row(task_id, parent="", depth=0):
        return {"id": task_id, "type": "task", "chat_id": 7, "root_task_id": "lead", "parent_task_id": parent, "depth": depth}

    env.workers.PENDING[:] = [row("parked", "lead", 1), row("deeper", "parked", 2)]
    env.workers.RUNNING.update({"lead": {"task": row("lead")}, "helper": {"task": row("helper", "lead", 1)}})
    order = []
    monkeypatch.setattr(env.q, "cancel_task_custody", lambda task_id, **_k: order.append(task_id) or env.q.CANCEL_CANCELLED)
    monkeypatch.setattr(task_lifecycle, "_stop_open_tree_runs", lambda *_a: order.append("(their sessions)") or [])
    task_lifecycle._cancel_subtree_sweep(env.q, "lead", already=set(done), cascade_claim=claim)
    assert order == expected


@pytest.mark.parametrize("own_stop", [False, True], ids=["with-the-tree", "stopped-itself-a-moment-before"])
def test_a_second_pass_waits_for_a_helper_that_is_still_being_saved(env, tmp_path_factory, monkeypatch, own_stop):
    """The running root ends first. The watchdog then saw nobody alive and told the tree's one summary, for good, with the
    helper "running" and unsaved, while its folder was still being read."""
    from supervisor import ended_work_helpers, task_lifecycle, task_reaper
    from supervisor.cancel_publication import CascadeObservation

    lead = {"id": "lead", "type": "task", "chat_id": 7, "root_task_id": "lead", "admitted_dispatch": "possible"}
    helper = {**lead, "id": TASK, "parent_task_id": "lead", "delegation_role": "subagent", "depth": 1, **_folder(tmp_path_factory)}
    for row in (lead, helper):
        write_task_result(env.root, row["id"], "running", task_attempt=1, **{key: row[key] for key in row if key != "id"})
    dead = SimpleNamespace(pid=None, is_alive=lambda: False, join=lambda **_k: None)
    monkeypatch.setattr(task_reaper, "_respawn_after_reap", lambda *_a, **_k: env.workers.WORKERS.clear())
    env.workers.WORKERS[1] = env.workers.Worker(1, dead, None, busy_task_id="lead")
    env.workers.RUNNING["lead"] = {"worker_id": 1, "task": lead}
    env.workers.PENDING.append(helper)
    save, passes = ended_work_helpers.save_before_stop, []

    def interrupted(q, task, task_id, **kwargs):
        if task_id == TASK:
            passes.append(task_lifecycle.sweep_cancel_intents(now=time.time() + 60))
            pressed_again = CascadeObservation()
            assert env.q.drive_cancel_intent_scope("lead", observation=pressed_again) == env.q.CANCEL_FAILED
            assert pressed_again.episode  # a named wait, never "the stop did nothing" in Logs
            assert ci.active_intent(env.root, "lead") and "cancel_receipt" not in load_task_result(env.root, "lead")
        return save(q, task, task_id, **kwargs)

    monkeypatch.setattr(ended_work_helpers, "save_before_stop", interrupted)
    if own_stop:
        _stop(env)
    ci.request_cancel(env.root, "lead", scope=ci.SCOPE_CASCADE, source="http_cascade", requested_by="owner")
    assert env.q.cancel_task_by_id("lead") is True and passes == [{"lead": env.q.CANCEL_FAILED}]
    told = load_task_result(env.root, "lead")["cancel_receipt"]["children"]
    assert [(child["task_id"], child["outcome"]) for child in told] == [(TASK, "cancelled")]
    assert "saved by the task" in _patch(env) and not ci.active_intents(env.root)


def test_a_helper_another_pass_is_saving_is_a_named_wait(env, monkeypatch):
    """A Stop of two sleeping helpers takes longer than the watchdog waits, and its pass takes the second one. The press
    that was refused there wrote "the stop did nothing" in Logs, while both were being stopped."""
    from supervisor.cancel_publication import CascadeObservation

    lead = {"id": "lead", "type": "task", "chat_id": 7, "root_task_id": "lead", "admitted_dispatch": "none", "_attempt": 1}
    helper = {**lead, "id": TASK, "parent_task_id": "lead", "delegation_role": "subagent", "depth": 1}
    for row in (lead, helper):
        write_task_result(env.root, row["id"], "scheduled", **{key: row[key] for key in row if key not in ("id", "_attempt")})
    env.workers.PENDING[:] = [lead, helper]
    ci.request_cancel(env.root, "lead", scope=ci.SCOPE_CASCADE, source="http_cascade", requested_by="owner")
    ci.request_cancel(env.root, TASK, source="cascade_descendant", requested_by="lead")
    assert not ci.claim_intent(env.root, TASK, owner="the watchdog's pass").get("claim_refused")
    custody = env.q.cancel_task_custody

    def refused(task_id, **kwargs):
        if task_id != TASK:
            return custody(task_id, **kwargs)
        env.workers.PENDING[:] = [row for row in env.workers.PENDING if row["id"] != TASK]  # taken out to be saved
        return env.q.CANCEL_FAILED

    monkeypatch.setattr(env.q, "cancel_task_custody", refused)
    press = CascadeObservation()
    assert env.q.drive_cancel_intent_scope("lead", observation=press) == env.q.CANCEL_FAILED and press.episode
