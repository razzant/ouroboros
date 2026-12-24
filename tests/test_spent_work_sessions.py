"""A work whose own limit is spent sends out no new delegated session (``usage_admission.refuse_spent_work``).

A session on a subscription reserves no money, so the limit that stops every model call of the work never saw it: a
helper of a spent work still went out for hours, and its own next model call then paused it with the answer unread.
The real ledger and the real claim first, then the real start against a fake engine, and the real worker body.
"""

from __future__ import annotations

import pytest

from ouroboros import delegate_custody as custody, usage_accounting as ua
from ouroboros.delegate_custody_current import task_snapshot
from ouroboros.delegate_start_claims import claimed_start_request
from tests._delegated_transport_shared import (  # noqa: F401 -- the transport fixture is autouse
    _delegating, _owned_gateway_uses_each_test_transport, _select_transport_access, _start)
from tests.test_work_cost_cap import _raise, _scope, _spend, _work, data_root as _data_root

data_root = _data_root  # the fixture by its own name: an import that reappears as a parameter is a redefinition


def _claim(root, task_id, invocation_id, *, first_start=True, root_id="work-a"):
    return claimed_start_request(root, first_start=first_start, task_id=task_id, root_task_id=root_id,
                                 invocation_id=invocation_id, request={"prompt": "check the build"},
                                 idempotency_key=invocation_id)


def _pending(root, task_id):
    return [row["invocation_id"] for row in task_snapshot(root, task_id)["pending"]]


def test_the_works_own_limit_decides_a_new_session_and_a_raise_lets_it_go(data_root, monkeypatch):
    _work(data_root, "work-a")
    helper = _scope(data_root, "helper-a", "work-a", "work-a")
    _spend(helper, 9.0)
    with ua.usage_scope(helper):
        assert _claim(data_root, "helper-a", "with-room") == (True, {})
    _spend(helper, 1.0)
    with ua.usage_scope(helper):
        with pytest.raises(ua.BudgetExceeded, match="exhausted for (group )?work-a") as spent:
            _claim(data_root, "helper-a", "spent")
        assert (spent.value.limit_scope, spent.value.root_task_id) == ("root", "work-a")
        assert _pending(data_root, "helper-a") == ["with-room"]  # refused before its START row, so before any POST
        # A start already on record may be running: asking the engine for it again starts nothing new.
        assert _claim(data_root, "helper-a", "with-room", first_start=False) == (True, {})
    # The installation's total budget pays for no subscription; an independent work beside keeps its own limit.
    monkeypatch.setenv("TOTAL_BUDGET", "1")
    _work(data_root, "work-b")
    with ua.usage_scope(_scope(data_root, "helper-b", "work-b", "work-b")):
        assert _claim(data_root, "helper-b", "neighbour", root_id="work-b") == (True, {})
    assert _raise(data_root, "work-a", 15.0)["ok"]
    with ua.usage_scope(helper):
        assert _claim(data_root, "helper-a", "after-raise") == (True, {})


def test_an_unreadable_ledger_is_named_unreadable_never_spent_and_never_room(data_root, monkeypatch):
    from ouroboros import usage_store

    _work(data_root, "work-a")
    helper = _scope(data_root, "helper-a", "work-a", "work-a")
    _spend(helper, 1.0)

    def broken(*_args, **_kwargs):
        raise ua.UsageLedgerCorrupt("fixture: the store cannot be read")

    with ua.usage_scope(helper), monkeypatch.context() as failing:
        failing.setattr(usage_store, "read", broken)
        landed, refusal = _claim(data_root, "helper-a", "unread")
    assert (landed, refusal["reason"], refusal["billing_authority"]) == (
        False, "billing_authority_unavailable", "unreadable")
    assert "budget limit" not in refusal["detail"] and _pending(data_root, "helper-a") == []


def test_a_spent_start_sends_nothing_and_blames_no_helper(tmp_path, monkeypatch):
    from ouroboros.subagent_history import subagent_last_delegation

    registry, engine = _delegating(tmp_path, monkeypatch)
    scope = ua.UsageScope(drive_root=tmp_path, task_id="t-family", root_task_id="t-family", source="test",
                          root_limit_usd=1.0, root_limit_source="settings")
    _spend(scope, 1.0)
    with ua.usage_scope(scope), pytest.raises(ua.BudgetExceeded):
        _start(registry)
    assert engine.creates == [] and _pending(tmp_path, "t-family") == []
    [closed] = [row for row in custody.custody_rows(tmp_path) if row["type"] == custody.START_FAILED]
    assert closed["definite"] is True and subagent_last_delegation(tmp_path) == {}
    with ua.usage_scope(ua.replace(scope, root_limit_usd=2.0)):
        assert _start(registry)["status"] == "started" and len(engine.creates) == 1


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
        rounds.append(str(kw["messages"]))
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


@pytest.mark.parametrize("who,scope", [("root", "global"), ("root", "root"), ("helper", "root")])
def test_a_body_stopped_before_its_first_call_is_sent_out_again_by_resume(tmp_path, monkeypatch, who, scope):
    """The queue's half: the body had the task (its row says ``possible``), reported no model call, and the same task
    goes out again once the limit allows. A body that did call a model is never replayed from its start."""
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor.events import _handle_budget_pause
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
                            "admitted_dispatch": "none", **lineage})
    workers.assign_tasks()
    assert [task["id"] for task in sent] == [task_id]
    assert workers.RUNNING[task_id]["task"]["admitted_dispatch"] == "possible"
    _handle_budget_pause({"type": "budget_pause", "task_id": task_id, "worker_id": 0, "root_task_id": "work-a",
                          "resource_limit": {"status": "paused_before_dispatch", "scope": scope, "root_task_id": "work-a",
                                             "physical_calls": 0, "replay_safe": True, "auto_resume": False,
                                             "resume_policy": "manual_same_generation"}},
                         _supervisor_ctx(tmp_path, workers, queue, [], []))
    assert workers.PENDING[0]["_budget_pause"]["scope"] == scope and not workers.RUNNING
    resumed = queue.resume_budget_paused_task(task_id)
    assert resumed["ok"] is True, resumed
    _idle_worker(workers, sent)
    workers.assign_tasks()
    assert [task["id"] for task in sent] == [task_id, task_id]
    assert load_task_result(tmp_path, task_id)["status"] in ("scheduled", "running", "requested")
