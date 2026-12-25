"""A work whose own limit is spent sends out no new delegated session (``delegate_start_claims.spent_work_refusal``).

A session on a subscription reserves no money, so the limit that stops every model call of the work never saw it: a
helper of a spent work still went out for hours, and its own next model call then paused it with the answer unread.
The question over the real ledger first, then the real start against a fake engine, and the real worker body.
"""

from __future__ import annotations

import pytest

from ouroboros import delegate_custody as custody, usage_accounting as ua
from ouroboros.delegate_start_claims import spent_work_refusal
from tests._delegated_transport_shared import (  # noqa: F401 -- the transport fixture is autouse
    _delegating, _lost_start, _owned_gateway_uses_each_test_transport, _select_transport_access, _start)
from tests.test_work_cost_cap import _raise, _scope, _spend, _work, data_root as _data_root

data_root = _data_root  # the fixture by its own name: an import that reappears as a parameter is a redefinition


def test_the_works_own_limit_decides_a_new_session_and_a_raise_lets_it_go(data_root, monkeypatch):
    _work(data_root, "work-a")
    helper = _scope(data_root, "helper-a", "work-a", "work-a")
    _spend(helper, 9.0)
    with ua.usage_scope(helper):
        assert spent_work_refusal(data_root, "helper-a") == {}
    _spend(helper, 1.0)
    with ua.usage_scope(helper), pytest.raises(ua.BudgetExceeded, match="exhausted for (group )?work-a") as spent:
        spent_work_refusal(data_root, "helper-a")
    assert (spent.value.limit_scope, spent.value.root_task_id) == ("root", "work-a")
    # The installation's total budget pays for no subscription; an independent work beside keeps its own limit.
    monkeypatch.setenv("TOTAL_BUDGET", "1")
    _work(data_root, "work-b")
    with ua.usage_scope(_scope(data_root, "helper-b", "work-b", "work-b")):
        assert spent_work_refusal(data_root, "helper-b") == {}
    assert _raise(data_root, "work-a", 15.0)["ok"]
    with ua.usage_scope(helper):
        assert spent_work_refusal(data_root, "helper-a") == {}


def test_an_unreadable_ledger_is_named_unreadable_never_spent_and_never_room(data_root, monkeypatch):
    from ouroboros import usage_store

    _work(data_root, "work-a")
    helper = _scope(data_root, "helper-a", "work-a", "work-a")
    _spend(helper, 1.0)

    def broken(*_args, **_kwargs):
        raise ua.UsageLedgerCorrupt("fixture: the store cannot be read")

    with ua.usage_scope(helper), monkeypatch.context() as failing:
        failing.setattr(usage_store, "read", broken)
        refusal = spent_work_refusal(data_root, "helper-a")
    assert (refusal["reason"], refusal["billing_authority"]) == ("billing_authority_unavailable", "unreadable")
    assert "budget limit" not in refusal["detail"]


def test_a_spent_start_leaves_before_it_prepares_anything(tmp_path, monkeypatch):
    """One response asked for a file and for a session: the file's result stays, and the start says nothing was sent."""
    from ouroboros import subagent_runtime
    from ouroboros.loop_tool_execution import StatefulToolExecutor, handle_tool_calls
    from tests._helper_owner_words_shared import _session_row, _settings

    registry, engine = _delegating(tmp_path, monkeypatch)
    reader = _settings({**_session_row("reader", target="some-route=weak-model", effort=""), "access": "readonly"})
    monkeypatch.setattr(subagent_runtime, "runtime_subagent_settings", lambda **_kw: reader)
    helper = str(registry._ctx.task_id)
    _work(tmp_path, helper)
    scope = _scope(tmp_path, helper, helper, helper)
    _spend(scope, 10.0)
    (tmp_path / "logs").mkdir(exist_ok=True)
    (tmp_path / "note.txt").write_text("what the note says", encoding="utf-8")
    calls = [{"id": name, "type": "function", "function": {"name": name, "arguments": arguments}} for name, arguments in (
        ("read_file", '{"path": "note.txt"}'),
        ("delegate_start", '{"subagent_id": "reader", "prompt": "Summarize the layout."}'))]
    answers = []
    with ua.usage_scope(scope), pytest.raises(ua.BudgetExceeded):
        handle_tool_calls(calls, registry, tmp_path / "logs", helper, StatefulToolExecutor(), answers, {"tool_calls": []},
                          lambda _text: None)
    assert [row["tool_call_id"] for row in answers] == ["read_file", "delegate_start"]
    assert "what the note says" in answers[0]["content"] and "nothing it owns was sent" in answers[1]["content"], answers
    assert engine.creates == [] and not list(custody.custody_rows(tmp_path))  # no copy, no request, no failed start
    assert _raise(tmp_path, helper, 15.0)["ok"]
    with ua.usage_scope(scope):
        assert _start(registry)["status"] == "started" and len(engine.creates) == 1


def test_a_start_already_sent_is_found_again_although_the_limit_is_spent_since(tmp_path, monkeypatch):
    registry, engine, token = _lost_start(tmp_path, monkeypatch)
    helper = str(registry._ctx.task_id)
    _work(tmp_path, helper)
    scope = _scope(tmp_path, helper, helper, helper)
    _spend(scope, 10.0)
    with ua.usage_scope(scope):
        found = _start(registry, retry_of=token)
    assert found["status"] == "started" and found["run_id"], found


@pytest.mark.parametrize("calls_known", [True, False])
def test_a_helper_of_a_spent_work_pauses_before_its_session_and_goes_out_after_a_raise(tmp_path, monkeypatch, calls_known):
    """Through the worker body: no session goes out and the helper's own first model call meets the same limit, so its
    loop takes the pause it took before: safe to start again, or, where a damaged ledger row makes the count of its
    calls unknown for good, the exact one. A refusal that ended the body here would close such a helper instead."""
    from ouroboros import agent as agent_module, claudexor_daemon, subagents, usage_store
    import ouroboros.subagent_runtime as runtime
    from tests._delegated_transport_shared import Engine
    from tests.test_model_slot_role_model import _enqueue_through_supervisor

    monkeypatch.setenv("OUROBOROS_MODEL", "provider::main")
    monkeypatch.setattr(agent_module.OuroborosAgent, "_log_worker_boot_once", lambda self: None)
    monkeypatch.setattr("ouroboros.agent.build_llm_messages", lambda **_kw: ([], {}))
    rounds = []

    def first_call(**kw):
        rounds.append(str(kw["tools"]._ctx._configured_startup_wake))
        if calls_known:  # an unknown count is the loop's own exact pause, which never comes back here as this refusal
            ua.reserve_attempt(ua.AttemptRequest(model="provider/main", provider="provider", reservation_usd=0.0))
        return "the session is out", {}, {"reasoning_notes": [], "tool_calls": []}
    monkeypatch.setattr(agent_module, "run_llm_loop", first_call)
    monkeypatch.setattr(runtime, "current_subagent_alternatives", lambda _exclude: [])
    pinned = _enqueue_through_supervisor(tmp_path / "sched", monkeypatch, executor="harness")
    monkeypatch.setattr(subagents, "route_health", lambda *_a, **_k: ("", ""))
    repo, drive = tmp_path / "repo", tmp_path / "drive"
    repo.mkdir(), drive.mkdir()
    engine = Engine(repo)
    _select_transport_access(monkeypatch, "readonly")
    monkeypatch.setenv("OUROBOROS_SUBAGENT_HARNESS", "some-route=weak-model:low")
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", engine.gateway)
    pinned.update({"id": "helper-a", "root_task_id": "work-a", "parent_task_id": "work-a", "chat_id": 1,
                   "drive_root": str(drive), "budget_drive_root": str(drive)})
    _work(drive, "work-a")
    _spend(_scope(drive, "work-a", "work-a", "work-a"), 10.0)
    if not calls_known:
        (drive / usage_store.QUARANTINE_REL).write_text("{}\n", encoding="utf-8")

    def body():
        agent = agent_module.OuroborosAgent(agent_module.Env(repo_dir=repo, drive_root=drive))
        agent.tools.available_tools = lambda: ["delegate_start", "delegate_wait", "delegate_cancel"]
        with ua.usage_scope(_scope(drive, "helper-a", "work-a", "work-a")):
            return agent._handle_task_scoped(dict(pinned))

    events = body()
    assert engine.creates == [] and len(rounds) == 1
    assert "configured_session_startup_fault" in rounds[0] and "exhausted for" in rounds[0]
    if not calls_known:
        assert not [event for event in events if event["type"] in ("budget_pause", "budget_root_fence")]
        return
    [paused] = [event for event in events if event["type"] == "budget_pause"]
    limit = paused["resource_limit"]
    assert (limit["scope"], limit["root_task_id"], limit["replay_safe"]) == ("root", "work-a", True)
    assert _raise(drive, "work-a", 15.0)["ok"]
    body()
    assert len(engine.creates) == 1 and "configured_session_started" in rounds[1]


@pytest.mark.parametrize("who,scope,restart", [
    ("root", "global", ""), ("root", "root", ""), ("helper", "root", ""),
    ("root", "global", "while_paused"), ("helper", "root", "while_paused"), ("root", "global", "after_resume"),
    ("root", "global", "unread_once")])
def test_a_body_stopped_before_its_first_call_is_sent_out_again_by_resume(tmp_path, monkeypatch, who, scope, restart):
    """The queue's half: the body had the task (its row says ``possible``), reported no model call, and the same task
    goes out again once the limit allows, also when the application restarted in between, or the proof did not read at one
    pass over a limit reached again. A body that did call a model is never replayed from its start, and the proof ends
    with the next launch."""
    from ouroboros import usage_admission
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor import task_admission
    from supervisor.events import _handle_budget_pause
    from supervisor.task_admission import prestart_returned_unsent
    from tests._budget_pause_exact_helpers import _idle_worker, _install_queue, _supervisor_ctx
    from tests.test_restart_retention import _pool_events

    monkeypatch.setenv("TOTAL_BUDGET", "1000")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 50.0)
    sent = []
    _idle_worker(workers, sent)
    _work(tmp_path, "work-a")
    lineage = {"root_task_id": "work-a", **({} if who == "root" else {
        "parent_task_id": "work-a", "delegation_role": "subagent"})}
    task_id = "work-a" if who == "root" else "helper-a"
    write_task_result(tmp_path, task_id, "running" if who == "root" else "scheduled", chat_id=0, **lineage)
    workers.PENDING.append({"id": task_id, "type": "task", "chat_id": 0, "_attempt": 1, "text": "build it",
                            "admitted_dispatch": "none", "_project_scope_none": True, **lineage})
    workers.assign_tasks()
    assert [task["id"] for task in sent] == [task_id]
    assert workers.RUNNING[task_id]["task"]["admitted_dispatch"] == "possible"
    _handle_budget_pause({"type": "budget_pause", "task_id": task_id, "worker_id": 0, "root_task_id": "work-a",
                          "resource_limit": {"status": "paused_before_dispatch", "scope": scope, "root_task_id": "work-a",
                                             "physical_calls": 0, "replay_safe": True, "auto_resume": False,
                                             "resume_policy": "manual_same_generation"}},
                         _supervisor_ctx(tmp_path, workers, queue, [], []))
    assert workers.PENDING[0]["_budget_pause"]["scope"] == scope and not workers.RUNNING

    def restarted():
        assert queue.persist_queue_snapshot(reason="test")
        workers.PENDING[:] = []
        assert queue.restore_pending_from_snapshot() == 1

    if restart == "while_paused":
        restarted()
    resumed = queue.resume_budget_paused_task(task_id)
    assert resumed["ok"] is True, resumed
    if restart == "after_resume":  # what was not sent yet waits for its human again, and can still go
        restarted()
        resumed = queue.resume_budget_paused_task(task_id)
        assert resumed["ok"] is True, resumed
    if restart == "unread_once":
        reads, stored_row = [], task_admission._stored_row

        def unread_once(task):
            reads.append(task["id"])
            if len(reads) == 1:
                raise OSError("fixture: the stored result did not read")
            return stored_row(task)

        monkeypatch.setattr(task_admission, "_stored_row", unread_once)
        monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 0.0)
        monkeypatch.setattr(usage_admission, "global_limit_refusals", lambda rows, **_k: dict.fromkeys(rows, True))
        workers.assign_tasks()
        assert reads == [task_id] and "_budget_pause" not in workers.PENDING[0]  # undecided: neither held nor failed
        workers.assign_tasks()
        assert workers.PENDING[0]["_budget_pause"]["replay_safe"] is True
        monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 50.0)
        resumed = queue.resume_budget_paused_task(task_id)
        assert resumed["ok"] is True, resumed
    row, stored = workers.PENDING[0], load_task_result(tmp_path, task_id)
    assert prestart_returned_unsent(row, stored)["dispatch_mark"] == stored["admitted_dispatch_mark"]
    # A start written since, even under the same mark, may be a body at work: it proves nothing any more.
    assert prestart_returned_unsent(row, {**stored, "started_at": "2026-12-25T00:00:00+00:00"}) == {}
    _idle_worker(workers, sent)
    workers.assign_tasks()
    assert [task["id"] for task in sent] == [task_id, task_id]
    assert load_task_result(tmp_path, task_id)["status"] in ("scheduled", "running", "requested")
    assert prestart_returned_unsent(workers.RUNNING[task_id]["task"]) == {}
