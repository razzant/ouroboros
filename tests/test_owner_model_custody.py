"""The durable work primary wins over mail order, stale workers and saved routes."""
from __future__ import annotations

import copy
import json
import queue
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros.gateway.task_model import api_task_model
from ouroboros.model_slots import task_model_binding
from ouroboros.model_wait import TaskModelWait
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros import lead_fact, loop, owner_wait, route_choice
from ouroboros.tools.registry import ToolRegistry
from tests._budget_pause_exact_helpers import _install_queue
from tests._model_wait_retry import assert_model_wait_retried, retry_model_wait
from tests._task_settings_helpers import isolated_runtime, save_owner  # noqa: F401

A, B, C = "openai::a", "openai::b", "openai::c"


@pytest.fixture
def host(isolated_runtime, monkeypatch):  # noqa: F811
    q, _state, workers = _install_queue(isolated_runtime, monkeypatch)
    save_owner({"OUROBOROS_MODEL": A})
    app = Starlette(routes=[Route("/api/tasks/{task_id}/model", api_task_model, methods=["POST"])])
    app.state.drive_root = isolated_runtime
    with TestClient(app) as client:
        yield isolated_runtime, q, workers, client


def queued(host, **fields):
    root, _q, workers, _client = host
    task = {"id": "work", "type": "task", "chat_id": 7, "root_task_id": "work",
            "metadata": {"lead": {"source": "main"}}, **fields}
    workers.PENDING.append(task)
    write_task_result(root, "work", "scheduled", **{key: value for key, value in task.items() if key != "id"})
    return task


def act(host, action="set", *, request_id="press", task_id="work", **fields):
    return host[3].post(f"/api/tasks/{task_id}/model", json={"request_id": request_id, "action": action, **fields})


def test_queued_set_persists_the_primary_and_exact_retry_receipt(host):
    task = queued(host)
    response = act(host, model=B, use_local=True)
    assert response.status_code == 200, response.text
    expected = {"model": B, "use_local": True, "basis": "owner"}
    assert response.json() == {"ok": True, "task_id": "work", "applied": "at_start", "lead": expected}  # the declared fields only
    saved_receipt = load_task_result(host[0], "work")["owner_model"]["receipts"]["press"]  # the decision's own time stays in the record
    assert isinstance(saved_receipt["decided_at"], str) and saved_receipt["decided_at"]
    assert task["metadata"]["lead"] == load_task_result(host[0], "work")["metadata"]["lead"] == {
        "source": "owner", "model": B, "use_local": True}
    saved = copy.deepcopy(task)
    assert act(host, model=C).json() == response.json()
    assert task == saved
    preferences = json.loads((host[0] / "state/ui_preferences.json").read_text(encoding="utf-8"))
    assert preferences["model_recents"][0] == {"model": B, "use_local": True}


def test_queued_follow_keeps_a_reference_and_an_unlisted_model_is_accepted(host):
    task = queued(host)
    assert act(host, model="vendor/new-unlisted-model").status_code == 200
    followed = act(host, "follow", request_id="follow")
    assert followed.status_code == 200
    assert task["metadata"]["lead"] == {"source": "main", "chosen": True}
    from ouroboros.lead_fact import project_lead
    save_owner({"OUROBOROS_MODEL": C})
    assert project_lead(task=task, queued=True) == {"model": C, "use_local": False, "basis": "main"}


def test_model_endpoint_admits_off_the_server_loop_and_validates_before_storage(host, monkeypatch):
    import asyncio
    from ouroboros.gateway import task_model

    queued(host)
    request, threads = task_model.request_model, []
    def admission(*args, **kwargs):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            threads.append("worker")
        else:
            threads.append("server loop")
        return request(*args, **kwargs)
    monkeypatch.setattr(task_model, "request_model", admission)
    assert act(host, model="").status_code == 400 and not threads
    assert act(host, model=B).status_code == 200
    assert threads == ["worker"]


def test_an_older_retry_cannot_undo_a_later_press(host):
    task = queued(host)
    first = act(host, model=B, request_id="first")
    assert act(host, model=C, request_id="second").status_code == 200
    saved = copy.deepcopy(task)
    assert act(host, model=A, request_id="first").json() == first.json()
    assert task == saved and task["metadata"]["lead"]["model"] == C


@pytest.mark.parametrize("body", [
    {"model": ""}, {"model": "a\nb"}, {"model": B, "use_local": "yes"},
    {"model": "claudexor::codex=unlisted", "use_local": True}, {"model": B, "text": "hi"},
])
def test_invalid_model_writes_nothing(host, body):
    task = queued(host)
    before = copy.deepcopy(load_task_result(host[0], "work"))
    response = act(host, **body)
    assert response.status_code == 400 and response.json()["reason_code"] == "task_model_invalid"
    assert load_task_result(host[0], "work") == before
    assert task["metadata"]["lead"] == {"source": "main"}


@pytest.mark.parametrize("action", ["return", "wait", "keep"])
def test_fallback_exits_refuse_a_queued_work(host, action):
    queued(host)
    response = act(host, action)
    assert response.status_code == 409 and response.json()["reason_code"] == "model_action_state"


@pytest.mark.parametrize("fields,code", [
    ({"parent_task_id": "parent", "root_task_id": "parent", "delegation_role": "subagent"}, "not_a_root_task"),
    ({"metadata": {"execution_transport": "live_call"}}, "live_call_model_unsupported"),
    ({"_presence_turn": True, "execution_owner": {"kind": "presence", "executor": "inline_call"}}, "live_call_model_unsupported"),
])
def test_non_roots_and_live_calls_are_refused(host, fields, code):
    queued(host, **fields)
    response = act(host, model=B)
    assert response.status_code == 409 and response.json()["reason_code"] == code


def test_unknown_finished_and_non_durable_turns_are_refused(host, monkeypatch):
    from ouroboros import remote_recipients

    monkeypatch.setattr(remote_recipients, "judge_work_switch", lambda *a, **kw: pytest.fail("asked for consent"))
    assert act(host, model=B).json()["reason_code"] == "task_not_live"
    task = queued(host)
    write_task_result(host[0], "work", "completed")
    assert act(host, model=B).json()["reason_code"] == "task_not_live"
    task["id"] = "direct"
    task["root_task_id"] = "direct"
    assert act(host, task_id="direct", model=B).json()["reason_code"] == "model_control_unavailable"


def running(host, **fields):
    task = queued(host, **fields)
    host[2].PENDING.remove(task)
    host[2].RUNNING["work"] = {"task": task, "attempt": 1, "lead": {"model": A, "use_local": False, "basis": "main"}}
    write_task_result(host[0], "work", "running")
    return task


def _fallback_card(host, model=B):
    running(host)
    live = host[2].RUNNING["work"]
    shown = {"model": model, "use_local": False, "role": "fallback:0"}
    live["lead"] = {**shown, "basis": "fallback", "primary": live["lead"]}
    return live, shown


def test_fallback_condition_is_optional_and_only_describes_the_routes_on_the_card(host):
    from ouroboros.gateway.schema import contract_document

    contract = contract_document()
    request = contract["schemas"]["TaskModelRequest"]
    guard = request["properties"]["if_fallback"]
    assert "if_fallback" not in request["required"] and set(guard["required"]) == {"model", "use_local"}
    primary = guard["properties"]["primary"]
    assert set(primary["required"]) == {"model", "use_local"} and primary["properties"]["basis"] == {"type": "string"}
    lead = contract["schemas"]["TaskModelResponse"]["properties"]["lead"]
    assert primary == lead["properties"]["retry_target"]
    route = next(r for r in contract["http"] if r["path"] == "/api/tasks/{task_id}/model" and r["method"] == "POST")
    assert set(route["responses"]["409"]["schemas"]) == {"TaskModelRecipientRefusal", "TaskModelSuccessor", "ErrorResponse"}
    live, shown = _fallback_card(host)
    target = live["lead"]["primary"]
    before = load_task_result(host[0], "work")
    for action, value in (
        ("follow", shown), ("keep", None), ("keep", {"model": B}), ("keep", {**shown, "use_local": 1}),
        ("keep", {**shown, "role": " "}), ("keep", {**shown, "model": ""}), ("keep", {**shown, "recipient": {}}),
        ("keep", {**shown, "primary": {"model": A, "use_local": False}}), ("wait", shown),
        ("return", {**shown, "primary": {"model": A}}), ("wait", {**shown, "primary": {**target, "basis": " "}}),
        ("wait", {**shown, "primary": {**target, "basis": None}}), ("return", {**shown, "primary": {**target, "own": True}}),
    ):
        reply = act(host, action, if_fallback=value)
        assert reply.status_code == 400 and reply.json()["reason_code"] == "task_model_invalid", reply.text
    assert load_task_result(host[0], "work") == before
    legacy = act(host, "keep")
    assert legacy.status_code == 200 and legacy.json()["lead"]["model"] == B
    live["lead"] = {**live["lead"], "model": C}
    assert act(host, "keep").json() == legacy.json()
    assert live["task"]["metadata"]["lead"]["model"] == B


@pytest.mark.parametrize("receipt", ["first", "unsaved", "saved"])
def test_keep_checks_the_displayed_executor_at_the_writer_even_without_a_preview(host, monkeypatch, receipt):
    """Exercise the writer directly so an older HTTP schema can't mask the effect of another executor taking over."""
    from ouroboros import owner_model

    live, shown = _fallback_card(host)
    body = {"action": "keep", "request_id": "press", "if_fallback": shown}
    if receipt == "unsaved":
        from ouroboros import task_store
        from ouroboros.store import StoreBusy

        with monkeypatch.context() as locked:
            locked.setattr(task_store, "patch_document", _busy_writer)
            with pytest.raises(StoreBusy):
                owner_model.request("work", body)
    elif receipt == "saved":
        original = owner_model.request("work", body)
    live["lead"] = {**live["lead"], "model": C}  # only the executor changed, even the chain row is the same
    if receipt == "saved":
        assert owner_model.request("work", body) == original
        assert load_task_result(host[0], "work")["metadata"]["lead"]["model"] == B
    else:
        with pytest.raises(owner_model.ModelActRefused) as refusal:
            owner_model.request("work", body)
        assert (refusal.value.status, refusal.value.code) == (409, "model_action_state")
        assert "owner_model" not in load_task_result(host[0], "work")
    owner_model.request("work", {**body, "request_id": "fresh", "if_fallback": {**shown, "model": C}})
    assert load_task_result(host[0], "work")["metadata"]["lead"]["model"] == C


def _busy_writer(*args, **kwargs):
    from ouroboros.store import StoreBusy

    raise StoreBusy("writer is busy", reason="contention")


def test_keep_rechecks_the_executor_if_it_changes_during_the_write(host, monkeypatch):
    from ouroboros import remote_recipients

    live, shown = _fallback_card(host)

    def after_route_check(*args, **kwargs):
        live["lead"]["model"] = C
        return ""

    monkeypatch.setattr(remote_recipients, "work_choice_refusal", after_route_check)
    reply = act(host, "keep", if_fallback=shown)
    assert live["lead"]["model"] == C
    assert reply.status_code == 409 and reply.json()["reason_code"] == "model_action_state", reply.text
    assert "owner_model" not in load_task_result(host[0], "work")


@pytest.mark.parametrize("change", [{"model": C}, {"use_local": True}, {"role": "fallback:1"}],
                         ids=["model", "local", "role"])
def test_stale_first_keep_never_asks_for_a_different_route(host, monkeypatch, change):
    from ouroboros import remote_recipients

    live, shown = _fallback_card(host)
    before = load_task_result(host[0], "work")
    live["lead"] = {**live["lead"], **change}
    monkeypatch.setattr(remote_recipients, "judge_work_switch", lambda *a, **kw: pytest.fail("asked for consent"))
    refused = act(host, "keep", if_fallback=shown)
    assert refused.status_code == 409 and refused.json()["reason_code"] == "model_action_state", refused.text
    assert "recipients" not in refused.json() and load_task_result(host[0], "work") == before


@pytest.mark.parametrize("action", ["keep", "wait", "return"])
def test_unsaved_fallback_retry_refuses_a_new_executor_until_a_fresh_press(host, monkeypatch, action):
    from ouroboros import owner_mailbox, task_store

    live, shown = _fallback_card(host)
    if action != "keep":
        shown["primary"] = {"model": A, "use_local": False}
    before = load_task_result(host[0], "work")
    mail = []
    monkeypatch.setattr(owner_mailbox, "write_owner_message", lambda *a, **kw: mail.append(kw) or True)

    with monkeypatch.context() as locked:
        locked.setattr(task_store, "patch_document", _busy_writer)
        refused = act(host, action, if_fallback=shown)
    assert refused.status_code == 503 and refused.json()["reason_code"] == "model_control_busy", refused.text
    live["lead"] = {**live["lead"], "model": C}
    retry = act(host, action, if_fallback=shown)
    assert retry.status_code == 409 and retry.json()["reason_code"] == "model_action_state", retry.text
    assert not mail and load_task_result(host[0], "work") == before and "owner_model" not in live["task"]
    current = {**shown, "model": C}
    fresh = act(host, action, request_id="fresh", if_fallback=current)
    assert fresh.status_code == 200 and fresh.json()["lead"]["model"] == C, fresh.text
    assert fresh.json()["lead"]["pending"]["model"] == (C if action == "keep" else A)
    assert set(live["task"]["owner_model"]["receipts"]) == {"fresh"}
    assert len(mail) == 1 and mail[0]["msg_id"] == "owner_model:fresh" and "host_carried" not in mail[0]
    # A reply lost after commit rejoins its receipt, even if the acting model changed again.
    live["lead"] = {**live["lead"], "model": B}
    assert act(host, action, request_id="fresh", if_fallback=current).json() == fresh.json()
    assert set(live["task"]["owner_model"]["receipts"]) == {"fresh"}


@pytest.mark.parametrize("action", ["wait", "return"])
def test_retrying_the_primary_checks_the_target_even_on_the_same_fallback(host, action):
    live, shown = _fallback_card(host)
    shown["primary"] = {"model": A, "use_local": False}
    assert act(host, model=C, request_id="new-primary").status_code == 200
    assert live["lead"]["model"] == B and live["lead"]["primary"]["model"] == A  # call still in flight
    refused = act(host, action, if_fallback=shown)
    assert refused.status_code == 409 and refused.json()["reason_code"] == "model_action_state", refused.text
    assert load_task_result(host[0], "work")["owner_model"]["request_id"] == "new-primary"


@pytest.mark.parametrize("action", ["wait", "return"])
def test_unsaved_fallback_retry_checks_the_shown_basis_on_the_same_model(host, monkeypatch, action):
    from ouroboros import task_store
    from ouroboros.model_slots import route_binding
    from ouroboros.owner_model import recorded_primary

    model = "claudexor::codex=example"
    save_owner({"OUROBOROS_MODEL": model, "OUROBOROS_MODEL_ACCOUNTS": json.dumps({"main": "home"})})
    live, fallback = _fallback_card(host)
    main = live["lead"]["primary"] = {"model": model, "use_local": False, "basis": "main"}
    shown = {**fallback, "primary": main}
    assert route_binding(**recorded_primary(live["task"])) == (model, False, "home")
    with monkeypatch.context() as locked:
        locked.setattr(task_store, "patch_document", _busy_writer)
        lost = act(host, action, if_fallback=shown)
    assert lost.status_code == 503 and lost.json()["reason_code"] == "model_control_busy", lost.text

    # A Set in another window has landed while the same fallback call is still in flight.
    picked = act(host, model=model, request_id="set").json()["lead"]
    assert picked["primary"] == main and picked["retry_target"] == {**main, "basis": "owner"}
    assert route_binding(**recorded_primary(live["task"])) == (model, False, "")
    before = load_task_result(host[0], "work")
    retry = act(host, action, if_fallback=shown)
    assert retry.status_code == 409 and retry.json()["reason_code"] == "model_action_state", retry.text
    assert load_task_result(host[0], "work") == before

    current = {**fallback, "primary": picked["retry_target"]}
    saved = act(host, action, request_id="fresh", if_fallback=current)
    assert saved.status_code == 200 and saved.json()["lead"]["retry_target"] == current["primary"], saved.text
    legacy = {**fallback, "primary": {"model": model, "use_local": False}}
    old = act(host, action, request_id="legacy", if_fallback=legacy)
    assert old.status_code == 200 and old.json()["lead"]["retry_target"] == current["primary"], old.text
    assert "retry_target" not in act(host, "follow", request_id="follow").json()["lead"]
    assert act(host, action, request_id="legacy", if_fallback=legacy).json() == old.json()
    assert act(host, action, request_id="fresh", if_fallback=current).json() == saved.json()
    assert act(host, action, request_id="fresh", if_fallback=shown).json()["reason_code"] == "model_request_conflict"
    assert act(host, action, request_id="stale", if_fallback=current).json()["reason_code"] == "model_action_state"
    assert act(host, action, request_id="main", if_fallback=shown).status_code == 200


@pytest.mark.parametrize("changed", ["target", "applied"])
def test_return_rechecks_the_target_and_binding_at_commit(host, monkeypatch, changed):
    from ouroboros import remote_recipients

    live, shown = _fallback_card(host)
    shown["primary"] = {"model": C, "use_local": False}
    live["lead"]["retry_target"] = {**shown["primary"], "basis": "wait_card"}
    before = load_task_result(host[0], "work")

    def moved(*args, **kwargs):
        if changed == "target":
            live["lead"]["retry_target"]["model"] = A
        else:
            live["_lead_request_id"] = "newly-applied"
        return ""

    monkeypatch.setattr(remote_recipients, "work_choice_refusal", moved)
    reply = act(host, "return", if_fallback=shown)
    assert reply.status_code == 409 and reply.json()["reason_code"] == "model_action_state", reply.text
    assert load_task_result(host[0], "work") == before


def test_remote_keep_confirmation_and_saved_retry_stay_with_the_original_executor(host, monkeypatch):
    from ouroboros import owner_mailbox, remote_recipients
    from tests._remote_recipient_fixtures import THERE, THERE_TOO, _settings, _who

    save_owner(_settings(main=A))
    live, shown = _fallback_card(host, THERE)
    preview = act(host, "keep", if_fallback=shown)
    assert preview.status_code == 409 and preview.json()["reason_code"] == remote_recipients.UNCONFIRMED
    answer = {"fingerprint": preview.json()["recipients"]["fingerprint"]}
    invalid = act(host, "keep", if_fallback=shown, recipient_confirmation={"fingerprint": "invalid"})
    assert invalid.status_code == 400 and invalid.json()["reason_code"] == "recipient_confirmation_invalid"
    files = act(host, "keep", if_fallback=shown, recipient_confirmation={**answer, "media_scope": "work"})
    assert files.status_code == 400 and files.json()["reason_code"] == "task_model_invalid"
    live["lead"] = {**live["lead"], "model": THERE_TOO}  # same engine, source and chain row
    refused = act(host, "keep", if_fallback=shown, recipient_confirmation=answer)
    assert refused.status_code == 409 and refused.json()["reason_code"] == "model_action_state", refused.text
    assert "owner_model" not in load_task_result(host[0], "work")
    live["lead"] = {**live["lead"], "model": THERE}
    with monkeypatch.context() as failed:
        failed.setattr(owner_mailbox, "write_owner_message", lambda *a, **kw: False)
        saved = act(host, "keep", if_fallback=shown, recipient_confirmation=answer)
    assert saved.status_code == 503 and saved.json()["reason_code"] == "model_wake_failed", saved.text
    row = load_task_result(host[0], "work")
    assert row["metadata"]["lead"] == {"source": "owner", "model": THERE, "use_local": False,
                                        "recipient": {**_who(), "purpose": "work"}}
    receipt = row["owner_model"]["receipts"]["press"]
    assert answer["fingerprint"] not in json.dumps(receipt)
    live["lead"] = {**live["lead"], "model": THERE_TOO}
    assert act(host, model=C, request_id="new-choice").status_code == 200
    before = load_task_result(host[0], "work")
    monkeypatch.setattr(remote_recipients, "judge_work_switch", lambda *a, **kw: pytest.fail("asked for consent"))
    monkeypatch.setattr(owner_mailbox, "write_owner_message", lambda *a, **kw: pytest.fail("woke the new choice"))
    retry = act(host, "keep", if_fallback=shown)
    assert retry.status_code == 200 and retry.json() == {
        "ok": True, "task_id": "work", "applied": "next_step", "lead": receipt["lead"]}
    assert retry.json()["lead"]["model"] == THERE
    for altered in ({"if_fallback": {**shown, "model": THERE_TOO}}, {}):
        conflict = act(host, "keep", **altered)
        assert conflict.status_code == 409 and conflict.json()["reason_code"] == "model_request_conflict"
    assert load_task_result(host[0], "work") == before and live["task"]["metadata"]["lead"]["model"] == C


def turn(host, monkeypatch, metadata=None):
    tools = ToolRegistry(repo_dir=host[0], drive_root=host[0])
    ctx = tools._ctx
    ctx.task_id, ctx.task_attempt, ctx.task_metadata = "work", 1, copy.deepcopy(metadata or {"lead": {"source": "main"}})
    ctx.budget_drive_root, ctx.event_queue = host[0], queue.Queue()
    route_choice.bind_task_route(ctx, ctx.task_metadata, presence=False)
    loop._reset_turn_state(ctx)
    ctx.active_model, ctx.active_use_local, ctx.active_effort = A, False, "medium"
    ctx.primary_route, ctx.route_choice = {"model": A, "use_local": False, "role": "main"}, route_choice.following("main")
    monkeypatch.setattr(loop, "_rebind_context_fit_plan", lambda plan, *_args, **_kwargs: (plan, "max"))
    return tools, ctx


def drain_and_apply(host, tools, ctx, seen=None):
    messages = []
    controls = loop._drain_incoming_messages(messages, queue.Queue(), host[0], "work", ctx.event_queue,
                                            set() if seen is None else seen, owner_ctx=ctx)
    from ouroboros.loop_routes import after_mail
    limit = SimpleNamespace(tools=tools, messages=messages, active_model=ctx.active_model,
        active_use_local=ctx.active_use_local, active_effort=ctx.active_effort, tool_schemas=[], llm=None,
        accumulated_usage={})
    after_mail(limit, None, "max", "max", controls)
    assert not messages  # typed control never enters the owner's words or a dialogue row
    return controls


def test_tool_tail_and_mail_without_an_act_keep_the_pending_route_until_a_fresh_round(host, monkeypatch):
    from ouroboros.loop_routes import after_mail, bind_round_route

    tools, ctx = turn(host, monkeypatch)
    ctx.active_model_override = B
    ctx.active_use_local_override = True
    ctx.active_effort_override = "high"
    plan = SimpleNamespace(model_role="lead")
    monkeypatch.setattr(loop, "_rebind_context_fit_plan", lambda *_args, **_kwargs: (plan, "low"))
    old_route = (A, False, "medium")
    assert bind_round_route(tools, [], old_route, None, "max", "max", [], pending_tool_budget=True) == (
        *old_route, None, "max")
    limit = SimpleNamespace(tools=tools, active_model=ctx.active_model,
                            active_use_local=ctx.active_use_local, active_effort=ctx.active_effort)
    assert after_mail(limit, None, "max", "max", {}) == (*old_route, None, "max")
    assert ctx.active_model_override == B and ctx.active_effort_override == "high"
    assert ctx.event_queue.empty()

    assert bind_round_route(tools, [], old_route, None, "max", "max", []) == (B, True, "high", plan, "low")
    assert (ctx.active_model, ctx.active_use_local, ctx.active_effort) == (B, True, "high")
    assert ctx.context_fit_plan is plan and ctx.active_context_mode == "low"
    assert ctx.active_model_override is None and ctx.active_effort_override is None
    events = list(ctx.event_queue.queue)
    assert len(events) == 1 and events[0]["type"] == "work_lead"
    assert events[0]["lead"]["model"] == B and events[0]["lead"]["use_local"] is True


def test_reversed_mail_applies_the_later_durable_decision_once(host, monkeypatch):
    from ouroboros import owner_mailbox
    running(host)
    tools, ctx = turn(host, monkeypatch)
    write, delayed = owner_mailbox.write_owner_message, []
    monkeypatch.setattr(owner_mailbox, "write_owner_message", lambda *args, **kw: delayed.append((args, kw)) or True)
    first = act(host, model=B, request_id="first")
    second = act(host, model=C, request_id="second")
    assert first.status_code == second.status_code == 200
    assert second.json()["lead"] == {"model": A, "use_local": False, "basis": "main",
                                     "pending": {"model": C, "use_local": False, "basis": "owner"}}
    assert ctx.active_model == A  # admission never touches the running call
    for args, kwargs in reversed(delayed):
        assert write(*args, **kwargs)
    drain_and_apply(host, tools, ctx)
    assert ctx.active_model == ctx.primary_route["model"] == ctx.task_model_override == C
    assert ctx.route_choice == route_choice.explicit("owner") and ctx._owner_model_applied_id == "second"
    assert len([e for e in ctx.event_queue.queue if e["type"] == "work_lead"]) == 1
    assert not drain_and_apply(host, tools, ctx).get("owner_model")


@pytest.mark.parametrize("at_start", [False, True])
def test_the_next_call_uses_the_act_after_a_drain_or_from_a_stale_saved_queue(host, monkeypatch, at_start):
    from tests.test_unknown_fallback_first import _RouteLLM
    from tests.test_completion_selection import finish
    from ouroboros import usage_accounting as ua

    task = queued(host) if at_start else running(host)
    tools, ctx = turn(host, monkeypatch)
    llm = _RouteLLM(host[0])
    original_chat, original_drain, presses = llm.chat, loop._drain_incoming_messages, []
    if at_start:
        presses.append(act(host, model=B))
        assert presses[0].json()["applied"] == "at_start"
        host[2].PENDING.remove(task)
        host[2].RUNNING["work"] = {"task": task, "attempt": 1}
        write_task_result(host[0], "work", "running")
    def draining(*args, **kwargs):
        if not presses:
            presses.append(act(host, model=B))
        return original_drain(*args, **kwargs)
    def chat(**kwargs):
        _message, usage = original_chat(**kwargs)
        return finish("done"), usage
    monkeypatch.setattr(loop, "_drain_incoming_messages", draining)
    llm.chat = chat
    with ua.usage_scope(ua.UsageScope(drive_root=host[0], task_id="work", root_task_id="work", global_limit_usd=100)):
        text, _usage, _trace = loop.run_llm_loop(
            messages=[{"role": "user", "content": "go"}], tools=tools, llm=llm, drive_logs=host[0],
            emit_progress=lambda *a, **kw: None, incoming_messages=queue.Queue(),
            task_id="work", drive_root=host[0], event_queue=ctx.event_queue)
    assert presses[0].status_code == 200
    assert text == "done" and [model for model, _messages in llm.sent] == [B]
    assert ctx.primary_route == {"model": B, "use_local": False, "role": "lead"}
    assert ctx.task_metadata.get("model_role") != "lead"
    assert "My human" in str(llm.sent[0][1])


@pytest.mark.parametrize("checkpoint_after", [False, True])
def test_resume_after_ack_uses_the_durable_primary_with_or_without_a_new_checkpoint(host, monkeypatch, checkpoint_after):
    from ouroboros.owner_model import primary_action

    running(host)
    tools, ctx = turn(host, monkeypatch)
    ctx.active_model = C
    lead_fact.adopt_fallback(ctx, False, {}, "fallback:0")
    primary_action(ctx, "return")
    assert ctx._lead_return_from["model"] == C
    def save():
        return json.loads(json.dumps(owner_wait.continuation_state(ctx, [], {}, {}, 3, [], set())))
    old = save()
    assert act(host, model=B).status_code == 200
    drain_and_apply(host, tools, ctx)
    state = save() if checkpoint_after else old
    fresh_tools, fresh = turn(host, monkeypatch)
    owner_wait.restore_continuation_state(fresh_tools, state, [], {}, {}, set())
    from ouroboros.loop_routes import _apply_round_route_overrides
    model, local, *_ = _apply_round_route_overrides(fresh, fresh_tools, [],
        (fresh.active_model, fresh.active_use_local, "medium"), None, "max", "max", [])
    assert (model, local) == (B, False)
    assert fresh.primary_route["model"] == B and fresh.task_model_override == B
    assert fresh.route_choice == route_choice.explicit("owner")
    assert fresh._lead_return_from is None
    assert lead_fact.lead_fact(fresh) == {"model": B, "use_local": False, "basis": "owner"}
    assert not drain_and_apply(host, fresh_tools, fresh).get("owner_model")  # ACK already survived


@pytest.mark.parametrize("newer_primary", [False, True])
def test_resume_orders_primary_acts_after_saved_wait_card_choices(host, monkeypatch, newer_primary):
    task = running(host)
    tools, ctx = turn(host, monkeypatch)
    assert act(host, model=B).status_code == 200
    drain_and_apply(host, tools, ctx)
    ctx.model_wait_context = TaskModelWait(task=task, drive_root=host[0], event_queue=queue.Queue(), worker_slot_held=True)
    chosen = {"model": C, "use_local": False, "model_account_override": "chosen-account"}
    ctx.model_wait_context.overrides["lead"] = chosen
    ctx.active_model, ctx.route_choice = C, route_choice.explicit("wait_card")
    saved = json.loads(json.dumps(owner_wait.continuation_state(ctx, [], {}, {}, 3, [], set())))
    if newer_primary:
        assert act(host, model=A, request_id="later").status_code == 200

    fresh = _resume_with_wait_card(host, monkeypatch, task, saved)
    assert fresh.active_model == (A if newer_primary else C)
    assert fresh.model_wait_context.overrides == ({} if newer_primary else {"lead": chosen})
    assert task_model_binding({"task_metadata": fresh.task_metadata},
                              overrides=fresh.model_wait_context.overrides) == (
                                  "lead", "" if newer_primary else "chosen-account")


def _resume_with_wait_card(host, monkeypatch, task, saved):
    from ouroboros.agent import _restore_saved_clocks
    from ouroboros.loop_routes import bind_round_route

    fresh_tools, fresh = turn(host, monkeypatch, task["metadata"])
    fresh.model_wait_context = TaskModelWait(task=task, drive_root=host[0], event_queue=queue.Queue(), worker_slot_held=True)
    fresh.task_started_at = None
    _restore_saved_clocks(fresh, task, saved)
    # The agent restores wait choices before the loop opens and restores its transcript.
    loop._reset_turn_state(fresh)
    route_choice.initial_round_route(fresh, None, "medium")
    owner_wait.restore_continuation_state(fresh_tools, saved, [], {}, {}, set())
    bind_round_route(fresh_tools, [], (fresh.active_model, fresh.active_use_local, "medium"),
                     None, "max", "max", [])
    return fresh


@pytest.mark.parametrize("case", ["repeat-wait", "legacy-wait", "set-then-wait"])
def test_wait_retries_the_card_unless_it_carries_a_new_primary(host, monkeypatch, case):
    from ouroboros.task_store import patch_document

    replace = case == "set-then-wait"
    task = running(host)
    tools, ctx = turn(host, monkeypatch)
    assert act(host, model=A).status_code == 200
    drain_and_apply(host, tools, ctx)
    ctx.model_wait_context = TaskModelWait(task=task, drive_root=host[0], event_queue=queue.Queue(), worker_slot_held=True)
    ctx.model_wait_context.overrides["lead"] = {"model": B, "use_local": False}
    ctx.active_model = C
    lead_fact.adopt_fallback(ctx, False, {"failure_code": "quota"}, "fallback:0")
    live = host[2].RUNNING["work"]
    live.update(lead=ctx._lead_last_sent, _lead_request_id=ctx._owner_model_applied_id)
    if not replace:
        assert act(host, "wait", request_id="first").json()["lead"]["pending"]["model"] == B
        drain_and_apply(host, tools, ctx)
        live.update(lead=ctx._lead_last_sent, _lead_request_id=ctx._owner_model_applied_id)
        assert ctx.active_model == B and live["lead"]["model"] == C
    saved = json.loads(json.dumps(owner_wait.continuation_state(ctx, [], {}, {}, 3, [], set())))
    target = "openai::d" if replace else B
    if replace:
        picked = act(host, model=target, request_id="new").json()["lead"]
        assert picked["retry_target"]["model"] == picked["pending"]["model"] == target
    elif case == "legacy-wait":
        old = copy.deepcopy(task["owner_model"])
        old["receipts"]["first"].pop("_primary_request_id")
        patch_document(host[0], "work", lambda row: {**row, "owner_model": old})
    shown = {"model": C, "use_local": False, "role": "fallback:0",
             "primary": {"model": target, "use_local": False}}
    receipt = act(host, "wait", request_id="again", if_fallback=shown).json()["lead"]
    assert receipt == lead_fact.project_lead(live["lead"], {**task, "_lead_request_id": live["_lead_request_id"]})
    assert receipt["retry_target"]["model"] == receipt["pending"]["model"] == target
    drain_and_apply(host, tools, ctx)
    for worker in (ctx, _resume_with_wait_card(host, monkeypatch, task, saved)):
        assert worker.active_model == target and worker.route_wait_on_primary
        assert ("lead" in worker.model_wait_context.overrides) is not replace
        assert worker._lead_last_sent["retry_target"]["model"] == target
        assert worker._lead_last_sent["basis"] == "fallback" and worker._lead_last_sent["primary"]["model"] == A


@pytest.mark.parametrize("action", ["wait", "return"])
def test_second_exit_retries_a_switch_on_the_held_primary_before_its_answer(host, monkeypatch, action):
    from ouroboros import owner_model
    from ouroboros.loop_routes import owner_switch
    from supervisor.events import _handle_work_lead

    task = running(host)
    tools, ctx = turn(host, monkeypatch)
    ctx.model_wait_context = TaskModelWait(task=task, drive_root=host[0], event_queue=ctx.event_queue, worker_slot_held=True)
    ctx.active_model = C
    lead_fact.adopt_fallback(ctx, False, {"failure_code": "quota"}, "fallback:0")
    live = host[2].RUNNING["work"]

    def deliver():
        for event in list(ctx.event_queue.queue):
            if event.get("type") == "work_lead":
                _handle_work_lead(event, host[2])

    deliver()
    departure = live["lead"]
    first = act(host, "wait", request_id="first").json()
    assert first["lead"]["pending"]["model"] == A
    drain_and_apply(host, tools, ctx)
    assert ctx.active_model == A and ctx.route_wait_on_primary
    ctx.model_wait_context.overrides["main"] = {"model": B, "use_local": False, "model_account_override": ""}
    owner_switch(ctx, {}, "main", ctx.model_wait_context, None)
    deliver()
    retry = {"model": B, "use_local": False, "basis": "wait_card"}
    assert live["lead"] == {**departure, "retry_target": retry}
    assert owner_model.primary_target(ctx) == (B, False, "main")
    shown = {"model": C, "use_local": False, "role": "fallback:0"}
    stale = {**shown, "primary": {"model": A, "use_local": False}}
    current = {**shown, "primary": {"model": B, "use_local": False}}
    refused = act(host, action, request_id="stale", if_fallback=stale)
    assert refused.status_code == 409 and refused.json()["reason_code"] == "model_action_state"
    accepted = act(host, action, request_id="again", if_fallback=current)
    assert accepted.status_code == 200 and accepted.json()["lead"] == {
        **live["lead"], "pending": {"model": B, "use_local": False}}
    assert "_primary_request_id" not in accepted.json() and "_fallback" not in accepted.json()
    assert act(host, action, request_id="again", if_fallback=current).json() == accepted.json()
    for altered in ({}, {"if_fallback": stale}):
        conflict = act(host, action, request_id="again", **altered)
        assert conflict.status_code == 409 and conflict.json()["reason_code"] == "model_request_conflict"
    assert act(host, "wait", request_id="first").json() == first
    drain_and_apply(host, tools, ctx)
    assert ctx.active_model == B and ctx.route_wait_on_primary is (action == "wait")
    assert ctx._lead_last_sent == live["lead"]


@pytest.mark.parametrize("legacy", [False, True])
def test_cold_set_then_wait_keeps_the_departed_chooser_or_an_honest_gap(host, monkeypatch, legacy):
    span = "Choose A. " * 110
    task = running(host, metadata={"lead": {"source": "owner_words", "model": A, "use_local": False, "cited": span}})
    tools, ctx = turn(host, monkeypatch, task["metadata"])
    route_choice.initial_round_route(ctx, None, "medium")
    ctx.active_model = C
    lead_fact.adopt_fallback(ctx, False, {"failure_code": "quota"}, "fallback:0")
    departure = host[2].RUNNING["work"]["lead"] = ctx._lead_last_sent
    assert departure["primary"] == {"model": A, "use_local": False, "basis": "owner_words",
                                    "cited": {"text": span[:lead_fact.MAX_CITED_CHARS], "clipped": True}}
    saved = json.loads(json.dumps(owner_wait.continuation_state(ctx, [], {}, {}, 3, [], set())))
    if legacy:
        saved["route"]["_lead_episode"].pop("primary")
    target = {"model": "openai::d", "use_local": False, "basis": "owner"}
    for receipt in (act(host, model=target["model"]), act(host, "wait", request_id="wait")):
        assert receipt.json()["lead"] == {**departure, "pending": target, "retry_target": target}
    drain_and_apply(host, tools, ctx)
    assert ctx._lead_last_sent == {**departure, "retry_target": target}
    cold = _resume_with_wait_card(host, monkeypatch, task, saved)
    assert cold.active_model == ctx.active_model == target["model"] and cold.route_wait_on_primary
    old = {"model": A, "use_local": False, "basis": "unknown"} if legacy else departure["primary"]
    assert cold._lead_last_sent == {**ctx._lead_last_sent, "primary": old}
    live = host[2].RUNNING["work"]
    live.update(lead=cold._lead_last_sent, _lead_request_id=cold._owner_model_applied_id)
    again = act(host, "return", request_id="repeat").json()["lead"]
    assert again["primary"] == old and again["retry_target"] == target


def _set_before_bind(host, monkeypatch, model, *, own=False):
    from ouroboros.tools.control_runtime import _switch_model

    old = {"source": "owner_words", "model": A, "use_local": False, "cited": "First choice."}
    task = running(host, metadata={"lead": {"source": "main"} if own else old})
    tools, ctx = turn(host, monkeypatch, task["metadata"])
    route_choice.initial_round_route(ctx, None, "medium")
    ctx.active_model = C
    lead_fact.adopt_fallback(ctx, False, {"failure_code": "quota"}, "fallback:0")
    host[2].RUNNING["work"]["lead"] = ctx._lead_last_sent
    span = ("Another choice 🙂 " * 70).strip()
    ctx._owner_directives = [{"source": "owner_mailbox", "content": span}]
    with monkeypatch.context() as mp:
        if own:
            mp.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
        bus = ctx.event_queue
        _supervised(host, ctx)
        result = _switch_model(ctx, model, **({"primary": "set"} if own else {"owner_words": span}))
        ctx.event_queue = bus
    receipt = json.loads(result.splitlines()[0])
    assert receipt["ok"] and ctx.active_model == C and ctx.active_model_override == model
    return task, tools, ctx, receipt, span


@pytest.mark.parametrize("model", [A, B])
def test_wait_after_tool_batch_keeps_the_departure_until_the_requested_primary_answers(host, monkeypatch, model):
    from ouroboros import owner_model
    from ouroboros.loop_routes import bind_round_route
    from ouroboros.primary_route_observation import record_round_route_result

    task, tools, ctx, _, span = _set_before_bind(host, monkeypatch, model)
    departure = ctx._lead_last_sent
    saved = json.loads(json.dumps(owner_wait.continuation_state(ctx, [], {}, {}, 3, [], set())))
    assert act(host, "wait", request_id="hold").status_code == 200
    assert owner_model.apply_current(ctx)
    bind_round_route(tools, [], (C, False, "medium"), None, "max", "max", [])
    cold = _resume_with_wait_card(host, monkeypatch, task, saved)
    for worker in (ctx, cold):
        assert worker.active_model == model and worker.route_wait_on_primary
        held = worker._lead_last_sent
        assert held.get("retry_target", held.get("primary", {})).get("model") == model
        assert {k: v for k, v in held.items() if k != "retry_target"} == departure
        call = SimpleNamespace(tools=SimpleNamespace(_ctx=worker), active_model=model,
                               active_use_local=False, accumulated_usage={})
        record_round_route_result(call, "lead", accepted=False)
        assert lead_fact.lead_fact(worker) == held
        record_round_route_result(call, "lead", accepted=True)
        assert worker._lead_last_sent == {"model": model, "use_local": False, "basis": "owner_words",
                                          "cited": {"text": span[:lead_fact.MAX_CITED_CHARS], "clipped": True}}


def test_reselecting_the_departed_primary_keeps_both_citations_on_receipt_replay(host, monkeypatch):
    task, _, ctx, receipt, span = _set_before_bind(host, monkeypatch, A)
    request_id = task["owner_model"]["request_id"]
    pending = {"model": A, "use_local": False, "basis": "owner_words",
               "cited": {"text": span[:lead_fact.MAX_CITED_CHARS], "clipped": True}}
    wait = act(host, "wait", request_id="hold").json()
    assert act(host, model=B, request_id="later").status_code == 200
    assert act(host, model=A, request_id=request_id).json()["lead"] == receipt["lead"]
    assert act(host, "wait", request_id="hold").json() == wait
    for result in (receipt, wait):
        assert result["lead"]["primary"] == ctx._lead_last_sent["primary"]
        assert result["lead"]["pending"] == pending
        assert "_primary_request_id" not in result
    assert task["metadata"]["lead"]["model"] == B


@pytest.mark.parametrize("action", ["return", "wait"])
def test_exit_carries_an_unbound_own_primary_without_turning_it_into_an_owner_choice(host, monkeypatch, action):
    from ouroboros import owner_model
    from ouroboros.gateway.state import _chat_activities_snapshot_safe
    from ouroboros.gateway.work_projection import works_snapshot

    task, _, ctx, _, _ = _set_before_bind(host, monkeypatch, B, own=True)
    shown = {"model": C, "use_local": False, "role": "fallback:0",
             "primary": {"model": B, "use_local": False}}
    response = act(host, action, request_id="retry", if_fallback=shown).json()
    assert task["owner_model"]["own"] is True
    assert "_primary_request_id" not in response and "_fallback" not in response
    raw, owners = {}, []
    _chat_activities_snapshot_safe(host[0], work_facts=raw, decision_owners=owners)
    [work] = works_snapshot(host[0], owners, raw)["works"]
    assert response["lead"] == work["lead"]
    assert response["lead"]["retry_target"] == {"model": B, "use_local": False, "basis": "mind"}
    assert response["lead"]["pending"]["own"] is True
    assert not owner_model.primary_choice_id(task["owner_model"])
    assert owner_model.apply_current(ctx) and ctx.active_model_override == B


def test_same_name_set_binds_the_work_before_main_moves_even_through_wait(host, monkeypatch):
    from ouroboros.owner_model import primary_target

    task = running(host)
    tools, ctx = turn(host, monkeypatch)
    ctx.active_model = C
    lead_fact.adopt_fallback(ctx, False, {"failure_code": "quota"}, "fallback:0")
    live = host[2].RUNNING["work"]
    departure = live["lead"] = ctx._lead_last_sent
    own = {"model": A, "use_local": False, "basis": "owner"}
    before = act(host, model=A).json()["lead"]
    assert before == {**departure, "retry_target": own, "pending": own}
    save_owner({"OUROBOROS_MODEL": B, "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"main": "fast"}})
    assert lead_fact.project_lead(departure, task) == act(host, "wait", request_id="hold").json()["lead"] == before
    assert act(host, "processing", processing="", request_id="default").json()["processing"]["resolved"] == ""
    drain_and_apply(host, tools, ctx)
    assert primary_target(ctx) == (A, False, "lead") and ctx.active_model == A
    assert ctx._lead_last_sent == {**departure, "retry_target": own}
    live.update(lead=ctx._lead_last_sent, _lead_request_id=ctx._owner_model_applied_id)
    again = act(host, "return", request_id="again").json()["lead"]
    assert again["retry_target"] == own and again["pending"]["model"] == A
    assert act(host, "processing", processing="", request_id="again-default").json()["processing"]["resolved"] == ""


@pytest.mark.parametrize("source", ["owner_words", "mind", "wait_card"])
def test_same_model_set_projects_the_new_work_chooser(host, monkeypatch, source):
    opening = {"source": "main"} if source == "wait_card" else {
        "source": source, "model": A, "use_local": False, "cited": "Choose A."}
    task = running(host, metadata={"lead": opening})
    tools, ctx = turn(host, monkeypatch, task["metadata"])
    route_choice.initial_round_route(ctx, None, "medium")
    if source == "wait_card":
        ctx.route_choice = route_choice.explicit("wait_card")
    current = host[2].RUNNING["work"]["lead"] = lead_fact.lead_fact(ctx)
    if source == "wait_card":
        assert current == {"model": A, "use_local": False, "basis": "owner", "cause": "wait_card"}
    new = {"model": A, "use_local": False, "basis": "owner"}
    assert act(host, model=A).json()["lead"] == {**current, "pending": new}
    drain_and_apply(host, tools, ctx)
    assert ctx._lead_last_sent == new


def test_stale_worker_results_keep_the_host_primary_and_follow_choice(host):
    task = queued(host, metadata={"lead": {"source": "room", "model": A, "use_local": False}, "model_role": "consciousness"})
    stale = copy.deepcopy(task)
    assert act(host, model=B).status_code == 200
    write_task_result(host[0], "work", "running", metadata=stale["metadata"], owner_model={"request_id": "stale"})
    assert load_task_result(host[0], "work")["metadata"]["lead"]["model"] == B
    assert load_task_result(host[0], "work")["metadata"]["model_role"] == "consciousness"
    assert act(host, "follow", request_id="follow").status_code == 200
    write_task_result(host[0], "work", "completed", metadata=stale["metadata"])
    saved = load_task_result(host[0], "work")
    assert saved["metadata"]["lead"] == {"source": "main", "chosen": True} and saved["metadata"]["model_role"] == "consciousness"
    assert task_model_binding({"task_metadata": saved["metadata"]})[0] == "main"
    assert saved["owner_model"]["request_id"] == "follow"


@pytest.mark.parametrize("action", ["return", "wait"])
def test_follow_then_retry_keeps_the_manual_primary_over_rules_on_restore_and_continue(host, monkeypatch, action):
    from ouroboros import owner_model, route_rules
    from ouroboros.task_store import patch_document

    task = running(host)
    history = {"status": "selected", "model": "test-local", "reason": "Originally routed here"}
    old = {"lead": {"source": "rules", "model": "test-local", "use_local": True},
           route_rules.APPROVAL_KEY: "old-approval", route_rules.INTENT_KEY: {"decided": "selected", "local_only": True}}
    task["metadata"] = copy.deepcopy(old)
    patch_document(host[0], "work", lambda row: {**row, "metadata": task["metadata"],
        route_rules.RESULT_KEY: history, route_rules.LOCAL_KEY: True})
    assert act(host, "follow", request_id="explicit-follow").status_code == 200
    host[2].RUNNING["work"]["lead"] = {"model": B, "use_local": False, "basis": "fallback"}
    assert act(host, action).status_code == 200
    # The old worker can still finish from the input it held before Follow. It cannot restore the earlier rule.
    write_task_result(host[0], "work", "running", metadata=old, **{route_rules.LOCAL_KEY: True})
    saved = load_task_result(host[0], "work")
    assert saved["metadata"]["lead"] == {"source": "main", "chosen": True}
    assert saved[route_rules.RESULT_KEY] == history
    assert route_rules.LOCAL_KEY not in saved and route_rules.APPROVAL_KEY not in saved["metadata"]
    assert owner_model.primary_choice_id(saved["owner_model"]) == "explicit-follow"
    assert route_rules.carried(saved) == {}  # later Continue doesn't relaunch the old rules or inherit local-only

    # A cold or lagging loop can read the latest Return/Wait before seeing the earlier Follow.
    _, frozen = turn(host, monkeypatch, metadata=old)
    assert owner_model.restore_current(frozen)
    assert frozen.primary_route == {"model": A, "use_local": False, "role": "main"}
    assert route_rules.APPROVAL_KEY not in frozen.task_metadata and not route_rules.here_only(frozen)


def test_keep_changes_the_primary_and_follow_rejoins_main(host, monkeypatch):
    from ouroboros.loop_model_call import _route_candidates
    from ouroboros.owner_model import primary_action
    running(host)
    tools, ctx = turn(host, monkeypatch)
    ctx.active_model = C
    lead_fact.adopt_fallback(ctx, False, {"failure_code": "quota"}, "fallback:0")
    host[2].RUNNING["work"]["lead"] = lead_fact.lead_fact(ctx)
    primary_action(ctx, "return")
    assert ctx._lead_return_from["model"] == C
    ctx.model_wait_context = SimpleNamespace(overrides={"lead": {"model": "obsolete"}})
    assert act(host, "keep").status_code == 200
    drain_and_apply(host, tools, ctx)
    assert ctx.primary_route["model"] == ctx.active_model == C
    assert "lead" not in ctx.model_wait_context.overrides
    assert lead_fact.lead_fact(ctx) == {"model": C, "use_local": False, "basis": "owner"}
    assert ctx._lead_return_from is None
    save_owner({"OUROBOROS_MODEL": B})
    ctx.active_model = A
    lead_fact.adopt_fallback(ctx, False, {}, "fallback:0")
    primary_action(ctx, "wait")
    assert ctx._lead_return_from["model"] == A
    candidates = _route_candidates(ctx, A, False, "fallback:0", None)
    assert any(row[0] == C and row[3] for row in candidates)
    assert all(row[0] != B for row in candidates)
    assert act(host, "follow", request_id="follow").status_code == 200
    drain_and_apply(host, tools, ctx)
    assert ctx.active_model == B and ctx.route_choice == route_choice.following("main")
    assert ctx._lead_return_from is None and lead_fact.lead_fact(ctx)["basis"] == "main"
    save_owner({"OUROBOROS_MODEL": A})
    assert route_choice.round_route(ctx, None, (B, False)) == (A, False)


@pytest.mark.parametrize("action, told", [
    ("set", f"set this work's primary: {B}"), ("keep", f"set this work's primary: {C}"), ("follow", f"set this work to follow Main: {A}"),
    ("return", f"requested a return to this work's primary: {B}"), ("wait", f"requested waiting for this work's primary: {B}")])
def test_my_humans_own_press_is_told_as_theirs_over_a_primary_i_chose_on_their_words(host, monkeypatch, action, told):
    """The carrier may still cite the words of that earlier choice, so the act itself says whose it is."""
    lead = {"lead": {"source": "owner_words", "model": B, "use_local": False, "cited": "Use B."}}
    running(host, metadata=lead)
    tools, ctx = turn(host, monkeypatch, lead)
    ctx.active_model = C
    lead_fact.adopt_fallback(ctx, False, {"failure_code": "quota"}, "fallback:0")
    host[2].RUNNING["work"]["lead"] = lead_fact.lead_fact(ctx)
    assert act(host, action, **({"model": B} if action == "set" else {})).status_code == 200
    drain_and_apply(host, tools, ctx)
    assert ctx._route_facts_pending == f"[ROUTE FACTS] My human {told}."


@pytest.mark.parametrize("action", ["return", "wait"])
def test_owner_fallback_exits_use_the_same_return_and_wait_as_the_tool(host, monkeypatch, action):
    from ouroboros.tools.control_runtime import _switch_model

    running(host)
    tools, ctx = turn(host, monkeypatch)
    ctx.active_model = B
    lead_fact.adopt_fallback(ctx, False, {}, "fallback:0")
    host[2].RUNNING["work"]["lead"] = lead_fact.lead_fact(ctx)
    _other_tools, other = turn(host, monkeypatch)
    other.active_model = B
    assert "primary route" in _switch_model(other, primary=action)
    response = act(host, action)
    assert response.status_code == 200
    assert response.json()["lead"] == {**lead_fact.lead_fact(ctx), "pending": {"model": A, "use_local": False}}
    drain_and_apply(host, tools, ctx)
    assert ctx.active_model == other.active_model_override == A
    assert ctx.route_wait_on_primary is (action == "wait")
    assert ctx.route_choice == other.route_choice
    assert lead_fact.lead_fact(ctx)["basis"] == "fallback"  # the primary has not answered yet
    from ouroboros.primary_route_observation import record_round_route_result
    call = SimpleNamespace(tools=tools, active_model=A, active_use_local=False, accumulated_usage={})
    record_round_route_result(call, "main", accepted=True)
    assert lead_fact.lead_fact(ctx)["basis"] == "main"


@pytest.mark.parametrize("target", [B, A])
def test_return_preserves_the_role_of_a_carrierless_primary(host, monkeypatch, target):
    task = running(host)
    task["metadata"] = {"model_role": "consciousness"}
    from ouroboros.task_store import patch_document
    patch_document(host[0], "work", lambda row: {**row, "metadata": task["metadata"]})
    save_owner({"OUROBOROS_MODEL": A, "OUROBOROS_MODEL_CONSCIOUSNESS": B})
    tools, ctx = turn(host, monkeypatch, task["metadata"])
    ctx.primary_route = {"model": B, "use_local": False, "role": "consciousness"}
    ctx.active_model = C
    lead_fact.adopt_fallback(ctx, False, {}, "fallback:0")
    host[2].RUNNING["work"]["lead"] = lead_fact.lead_fact(ctx)
    save_owner({"OUROBOROS_MODEL": A, "OUROBOROS_MODEL_CONSCIOUSNESS": target})
    before = lead_fact.project_lead(ctx._lead_last_sent, task)
    response = act(host, "return")
    assert response.status_code == 200
    assert response.json()["lead"] == {**before, "pending": {"model": target, "use_local": False}}
    assert lead_fact.project_lead(ctx._lead_last_sent, task) == response.json()["lead"]
    drain_and_apply(host, tools, ctx)
    assert ctx.active_model == target and ctx.primary_route["role"] == "consciousness"
    assert ctx.route_choice == route_choice.following("consciousness")


@pytest.mark.parametrize("action", ["return", "wait"])
def test_cold_return_publishes_fallback_until_an_accepted_primary_reply(host, monkeypatch, action):
    from ouroboros.loop_routes import bind_round_route
    from ouroboros.primary_route_observation import record_round_route_result

    running(host)
    _, ctx = turn(host, monkeypatch)
    ctx.active_model = B
    lead_fact.adopt_fallback(ctx, False, {"failure_code": "quota"}, "fallback:0")
    fallback = lead_fact.lead_fact(ctx)
    host[2].RUNNING["work"]["lead"] = fallback
    saved = json.loads(json.dumps(owner_wait.continuation_state(ctx, [], {}, {}, 3, [], set())))
    assert act(host, action).status_code == 200
    tools, fresh = turn(host, monkeypatch)
    owner_wait.restore_continuation_state(tools, saved, [], {}, {}, set())
    assert fresh._lead_last_sent is None  # a new process owes the first publication
    bind_round_route(tools, [], (fresh.active_model, fresh.active_use_local, "medium"),
                     None, "max", "max", [])
    assert fresh.route_wait_on_primary is (action == "wait")
    assert list(fresh.event_queue.queue)[0]["lead"] == fallback
    call = SimpleNamespace(tools=tools, active_model=A, active_use_local=False, accumulated_usage={})
    record_round_route_result(call, "main", accepted=False)
    assert lead_fact.lead_fact(fresh) == fallback
    record_round_route_result(call, "main", accepted=True)
    assert lead_fact.lead_fact(fresh) == {"model": A, "use_local": False, "basis": "main"}


@pytest.mark.parametrize("target", [B, "anthropic/claude-sonnet-4"])
def test_cold_retarget_uses_shared_reasoning_handover(host, monkeypatch, target):
    from ouroboros.llm import LLMClient
    from ouroboros.loop_routes import bind_round_route

    running(host)
    _, ctx = turn(host, monkeypatch)
    before = [{"role": "assistant", "content": "Prior answer", "reasoning_details": [
        {"type": "reasoning.encrypted", "data": "old-route-private-bytes", "id": "r1"}]}]
    saved = json.loads(json.dumps(owner_wait.continuation_state(ctx, before, {}, {}, 3, [], set())))
    assert act(host, model=target).status_code == 200
    tools, fresh = turn(host, monkeypatch)
    messages = []
    owner_wait.restore_continuation_state(tools, saved, messages, {}, {}, set())
    bind_round_route(tools, messages, (fresh.active_model, fresh.active_use_local, "medium"),
                     None, "max", "max", [])
    assert fresh.active_model == target
    assert messages == LLMClient.sanitize_reasoning_on_model_switch(copy.deepcopy(before), A, target)
    assert (messages == before) is (target == B)


def test_a_recent_model_write_failure_can_be_retried_without_changing_the_primary(host, monkeypatch):
    from ouroboros.gateway import ui_preferences

    task = queued(host)
    write = ui_preferences.record_model_recent
    def unavailable(*args, **kwargs):
        raise OSError("test preferences unavailable")
    monkeypatch.setattr(ui_preferences, "record_model_recent", unavailable)
    assert act(host, model=B).json()["reason_code"] == "model_recents_pending"
    monkeypatch.setattr(ui_preferences, "record_model_recent", write)
    assert act(host, model=C).status_code == 200
    assert task["metadata"]["lead"]["model"] == B
    prefs = json.loads((host[0] / "state/ui_preferences.json").read_text(encoding="utf-8"))
    assert prefs["model_recents"][0]["model"] == B


@pytest.mark.parametrize("action", ["return", "wait", "keep"])
def test_fallback_exits_refuse_a_running_primary(host, action):
    running(host)
    response = act(host, action)
    assert response.status_code == 409 and response.json()["reason_code"] == "model_action_state"


@pytest.mark.parametrize("newer_act", [False, True])
def test_storage_never_holds_the_queue_lock_and_recents_ack_only_its_own_act(host, monkeypatch, newer_act):
    from ouroboros import owner_model, task_store
    from ouroboros.gateway import ui_preferences

    queued(host)
    q = host[1]
    patch, record = task_store.patch_document, ui_preferences.record_model_recent
    locks = []
    def patched(*args, **kwargs):
        locks.append(q._queue_lock._is_owned())
        return patch(*args, **kwargs)
    def recent(root, model, local):
        assert not q._queue_lock._is_owned()
        if model == C:
            raise OSError("second suggestion still owed")
        if newer_act:
            with pytest.raises(owner_model.ModelActRefused, match="model recents pending"):
                owner_model.admit("work", {"request_id": "second", "action": "set", "model": C})
        return record(root, model, local)
    monkeypatch.setattr(task_store, "patch_document", patched)
    monkeypatch.setattr(ui_preferences, "record_model_recent", recent)
    first = act(host, model=B)
    assert first.status_code == 200
    assert locks == ([False, False, False] if newer_act else [False, False])
    stored = load_task_result(host[0], "work")
    assert stored["owner_model"]["recent_recorded"] is (not newer_act)
    assert stored["metadata"]["lead"]["model"] == (C if newer_act else B)
    monkeypatch.setattr(ui_preferences, "record_model_recent", record)
    assert act(host, model=A).json() == first.json()
    stored = load_task_result(host[0], "work")
    assert stored["owner_model"]["recent_recorded"] is True
    assert stored["metadata"]["lead"]["model"] == (C if newer_act else B)


def test_continue_and_the_finishing_pipeline_keep_the_new_carrier(host, monkeypatch):
    from ouroboros.agent_task_pipeline import _store_task_result
    from tests.test_continue_work_identity import _successor

    task = running(host)
    stale = copy.deepcopy(task)
    assert act(host, model=B).status_code == 200
    env = SimpleNamespace(drive_root=host[0], repo_dir=host[0], drive_path=lambda rel: host[0] / rel)
    _store_task_result(env, stale, "Done.", {"rounds": 1, "cost": 0}, {"tool_calls": [], "reasoning_notes": []})
    stored = load_task_result(host[0], "work")
    assert stored["status"] == "completed" and stored["metadata"]["lead"]["model"] == B
    successor = _successor(host[0], "work")
    assert successor["metadata"]["lead"] == stored["metadata"]["lead"]


@pytest.mark.parametrize("path", ["/api/tasks/work/model", "/api/owner/chat-model", "/api/tasks/work/%6dodel"])
def test_the_agent_browser_cannot_press_owner_model_controls(host, monkeypatch, path):
    from ouroboros import browser_policy

    monkeypatch.setattr(browser_policy, "browser_url_block_reason", lambda *a, **k: "")
    monkeypatch.setattr(browser_policy, "runtime_service_kind", lambda *a: "main")
    request = SimpleNamespace(method="POST", url="http://example.invalid" + path)
    assert "BROWSER_OWNER_CONTROL_BLOCKED" in browser_policy.browser_request_block_reason(
        request, None, restricted=False, runtime_mode="standard")
    assert browser_policy.browser_request_block_reason(request, None, restricted=False, runtime_mode="cyber_pro") == ""
    request.method = "GET"
    assert browser_policy.browser_request_block_reason(request, None, restricted=False, runtime_mode="standard") == ""
    # The owner's HTTP ingress is separate from the agent browser guard.
    queued(host)
    assert act(host, model=B).status_code == 200


def test_model_control_and_pending_share_the_census_and_work_projection(host, monkeypatch):
    from ouroboros.gateway.state import _chat_activities_snapshot_safe
    from ouroboros.gateway.work_projection import works_snapshot
    from supervisor.events import _handle_work_lead
    from ouroboros.server_routing_context import addressable_roots

    running(host)
    tools, ctx = turn(host, monkeypatch)
    def snapshot():
        raw, owners = {}, []
        [activity] = _chat_activities_snapshot_safe(host[0], work_facts=raw, decision_owners=owners)
        [work] = works_snapshot(host[0], owners, raw)["works"]
        [manifest] = addressable_roots(host[1]).rows()
        assert activity["lead"] == work["lead"] == manifest["lead"]
        return work
    assert {"action": "model", "target": "work"} in snapshot()["controls"]
    assert act(host, model=B).status_code == 200
    assert snapshot()["lead"]["pending"] == {"model": B, "use_local": False, "basis": "owner"}
    drain_and_apply(host, tools, ctx)
    for event in list(ctx.event_queue.queue):
        _handle_work_lead(event, host[1])
    assert snapshot()["lead"] == {"model": B, "use_local": False, "basis": "owner"}
    ctx.active_model = C
    lead_fact.adopt_fallback(ctx, False, {}, "fallback:0")
    _handle_work_lead(list(ctx.event_queue.queue)[-1], host[1])
    assert snapshot()["lead"]["basis"] == "fallback" and "pending" not in snapshot()["lead"]


def test_a_lost_wake_is_healed_by_the_same_id_without_changing_its_decision(host, monkeypatch):
    from ouroboros import owner_mailbox

    running(host)
    tools, ctx = turn(host, monkeypatch)
    real_write = owner_mailbox.write_owner_message
    monkeypatch.setattr(owner_mailbox, "write_owner_message", lambda *a, **k: False)
    response = act(host, model=B)
    assert response.status_code == 503 and response.json()["reason_code"] == "model_wake_failed"
    assert load_task_result(host[0], "work")["metadata"]["lead"]["model"] == B
    monkeypatch.setattr(owner_mailbox, "write_owner_message", real_write)
    assert act(host, model=C).status_code == 200
    drain_and_apply(host, tools, ctx)
    assert ctx.active_model == B
    assert json.loads((host[0] / "state/ui_preferences.json").read_text(encoding="utf-8"))["model_recents"][0]["model"] == B


def test_owner_model_wakes_a_refused_call_wait_but_never_interrupts_a_sent_call(host, monkeypatch):
    from ouroboros.model_wait import ModelWaitInterrupted, TaskModelWait
    from ouroboros.owner_model import waiting_wake

    task = running(host)
    tools, ctx = turn(host, monkeypatch)
    waiter = TaskModelWait(task=task, drive_root=host[0], event_queue=queue.Queue(),
                           worker_slot_held=True, owner_control=lambda: None)
    waiter.tool_context = ctx
    assert waiting_wake(waiter) is None
    assert act(host, model=B).status_code == 200
    assert waiter.control_reason() is None  # the physical sender's polling reader stays quiet
    with waiter.register_reprepare("main", lambda values: values, owner_model_wake=True), \
            pytest.raises(ModelWaitInterrupted) as interrupted:
        waiter.wait(None, RuntimeError("resource unavailable"), {"model": A, "model_role": "main",
                    "model_poll_control": lambda: "test_wait_limit"})
    assert interrupted.value.control_reason == "owner_model"
    assert loop._handle_model_wait_control(SimpleNamespace(), interrupted.value) is None
    drain_and_apply(host, tools, ctx)
    assert ctx.active_model == B and waiting_wake(waiter) is None


@pytest.mark.parametrize("role", ["vision", "safety", "reviewer:seat", "light", "main"])
def test_non_round_wait_keeps_its_call_and_leaves_the_model_act_for_the_loop(host, monkeypatch, role):
    from ouroboros import model_wait, owner_model

    task = running(host)
    tools, ctx = turn(host, monkeypatch)
    waiter = model_wait.TaskModelWait(task=task, drive_root=host[0], event_queue=queue.Queue(),
                                     worker_slot_held=True, owner_control=lambda: None)
    waiter.tool_context = ctx
    assert act(host, model=B).status_code == 200
    reads = []
    monkeypatch.setattr(owner_model, "waiting_wake", lambda *_: reads.append(True) or "owner_model")
    with waiter.register_reprepare("main", lambda values: values, owner_model_wake=True), \
            waiter.register_reprepare(role, lambda values: values), \
            pytest.raises(model_wait.ModelWaitInterrupted) as stopped:
        waiter.wait(None, RuntimeError("unavailable"), {"model": C, "model_role": role,
                    "model_poll_control": lambda: "test_wait_limit"})
    assert stopped.value.control_reason == "test_wait_limit" and not reads
    assert ctx.active_model == A
    drain_and_apply(host, tools, ctx)
    assert ctx.active_model == B


def test_model_wait_wake_memoizes_only_complete_reads_and_retries_store_contention(host, monkeypatch):
    from ouroboros import owner_mailbox, owner_model
    from ouroboros.store import StoreBusy

    task = running(host)
    tools, ctx = turn(host, monkeypatch)
    waiter = TaskModelWait(task=task, drive_root=host[0], event_queue=queue.Queue(), worker_slot_held=True)
    waiter.tool_context = ctx
    drain, read = owner_mailbox.drain_owner_entries, owner_model.read_current
    reads = []
    def counted(*args, **kwargs):
        reads.append(True)
        return drain(*args, **kwargs)
    monkeypatch.setattr(owner_mailbox, "drain_owner_entries", counted)
    assert owner_model.waiting_wake(waiter) is None
    assert owner_model.waiting_wake(waiter) is None
    assert len(reads) == 1
    assert act(host, model=B).status_code == 200
    path = owner_mailbox._mailbox_path(host[0], "work")
    complete = path.read_bytes()
    path.write_bytes(complete.rstrip(b"\r\n"))
    assert owner_model.waiting_wake(waiter) is None
    path.write_bytes(complete)
    def busy(_ctx):
        raise StoreBusy("writer is busy", reason="contention")
    monkeypatch.setattr(owner_model, "read_current", busy)
    assert owner_model.waiting_wake(waiter) is None
    monkeypatch.setattr(owner_model, "read_current", read)
    assert owner_model.waiting_wake(waiter) == "owner_model"
    drain_and_apply(host, tools, ctx)
    assert owner_model.waiting_wake(waiter) is None
    count = len(reads)
    assert owner_model.waiting_wake(waiter) is None and len(reads) == count


def test_owner_model_act_during_a_tools_helper_wait_keeps_the_loop_running(host, monkeypatch):
    from ouroboros.model_wait import task_model_wait_scope
    from tests.test_completion_selection import finish

    task = running(host)
    tools, ctx = turn(host, monkeypatch)
    calls, ticks = [], []
    retries = []
    execute = tools.execute_result
    def helper_wait(name, arguments, **kwargs):
        if name != "read_file":
            return execute(name, arguments, **kwargs)
        def poll():
            ticks.append(True)
            if len(ticks) == 1:
                assert act(host, model=B).status_code == 200
            elif len(ticks) == 2:
                retries.append(retry_model_wait(waiter))
            return "test_wait_limit" if len(ticks) > 3 else None
        values = {"model": C, "model_role": "vision", "model_poll_control": poll}
        assert waiter.wait(None, RuntimeError("unavailable"), values) == values
        [wait_id] = retries
        assert_model_wait_retried(waiter, wait_id)
        from ouroboros.tools.tool_result import ToolResult
        return ToolResult(text="The helper finished.")
    def call(_llm, _messages, model, *_args, **_kwargs):
        calls.append(model)
        if len(calls) == 1:
            return {"role": "assistant", "content": None, "tool_calls": [{"id": "read", "type": "function",
                "function": {"name": "read_file", "arguments": '{"path":"note.txt"}'}}]}, 0.0
        return finish("done"), 0.0
    monkeypatch.setattr(tools, "execute_result", helper_wait)
    monkeypatch.setattr(loop, "call_llm_with_retry", call)
    monkeypatch.setattr("ouroboros.config.CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0)
    with task_model_wait_scope(task=task, drive_root=host[0], event_queue=ctx.event_queue,
                               worker_slot_held=True) as waiter:
        waiter.tool_context = ctx
        ctx.model_wait_context = waiter
        text, usage, trace = loop.run_llm_loop([{"role": "user", "content": "Read the note"}], tools,
            SimpleNamespace(default_model=lambda: A), host[0], lambda *_a, **_k: None,
            queue.Queue(), task_id="work", drive_root=host[0], event_queue=ctx.event_queue)
    # The helper still finishes its own wait. Only the successor sees the handover reminder.
    # Two polls, then the control recheck before applying Retry.
    assert len(ticks) == 3 and calls == [A, B, B] and text == "done"
    [handover] = trace["route_handovers"]
    assert (handover["from_model"], handover["to_model"], handover["selection"]) == (A, B, "answer")
    assert handover["recovery_prompted"] and usage.get("reason_code") != "authoring_handover_incomplete"


def test_forced_finalization_wait_does_not_spin_or_consume_a_primary_act(host, monkeypatch):
    from ouroboros import loop_forced_finalization as forced
    from ouroboros.loop_round_limits import _RoundLimitContext
    from ouroboros.model_wait import task_model_wait_scope

    task = running(host)
    tools, ctx = turn(host, monkeypatch)
    limit = _RoundLimitContext(messages=[{"role": "user", "content": "Finish"}], llm=None,
        active_model=A, active_effort="medium", max_retries=1, drive_logs=host[0], task_id="work",
        round_idx=1, event_queue=ctx.event_queue, accumulated_usage={}, task_type="task",
        active_use_local=False, max_rounds=2, drive_root=host[0], tools=tools, tool_schemas=[])
    polls, calls = [], []
    retries = []
    def send(*_args, **kwargs):
        calls.append(True)
        def poll():
            polls.append(True)
            if len(polls) == 1:
                assert act(host, model=B).status_code == 200
            elif len(polls) == 2:
                retries.append(retry_model_wait(waiter))
            return "test_wait_limit" if len(polls) > 3 else None
        waiter.wait(None, RuntimeError("unavailable"), {"model": A, "model_role": kwargs["model_role"],
                    "model_poll_control": poll})
        [wait_id] = retries
        assert_model_wait_retried(waiter, wait_id)
        return {"role": "assistant", "content": "Final answer"}, 0.0
    monkeypatch.setattr(loop, "call_llm_with_retry", send)
    monkeypatch.setattr(forced, "_forced_physical_context", lambda *_: None)
    monkeypatch.setattr("ouroboros.config.CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0)
    with task_model_wait_scope(task=task, drive_root=host[0], event_queue=ctx.event_queue,
                               worker_slot_held=True) as waiter:
        waiter.tool_context = ctx
        ctx.model_wait_context = waiter
        assert forced._call_forced_model_once(limit) == "Final answer"
        # The third callback rechecks controls; it does not issue a second Retry.
        assert ctx.active_model == A and len(calls) == 1 and len(polls) == 3
        drain_and_apply(host, tools, ctx)
        assert ctx.active_model == B


@pytest.mark.parametrize("kind", ["live_call", "direct"])
def test_model_control_is_absent_when_the_owner_act_cannot_hold(host, monkeypatch, kind):
    from ouroboros.gateway.state import _chat_activities_snapshot_safe
    from ouroboros.gateway.work_projection import works_snapshot
    from supervisor import active_activity

    if kind == "live_call":
        queued(host, _presence_turn=True, execution_owner={"kind": "presence", "executor": "inline_call"})
    else:
        registry = active_activity.DirectActivityRegistry()
        monkeypatch.setattr(active_activity, "get_direct_activity_registry", lambda: registry)
        _tools, ctx = turn(host, monkeypatch)
        ctx.model_wait_context = SimpleNamespace(task_id="work", attempt=1, closed=False, overrides={})
        registry.register("work", 7, actor=SimpleNamespace(tools=_tools, drive_root=host[0]))
    raw, owners = {}, []
    _chat_activities_snapshot_safe(host[0], work_facts=raw, decision_owners=owners)
    works = works_snapshot(host[0], owners, raw)["works"]
    assert works
    assert all(control["action"] != "model" for work in works for control in work["controls"])
    if kind == "direct":
        registry.unregister("work")


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("long_span", [False, True])
@pytest.mark.parametrize("source", ["owner_mailbox", "live_call"])
def test_cited_work_switch_keeps_its_words_through_receipt_resume_fallback_and_continue(host, monkeypatch, live, long_span, source):
    from ouroboros.loop_routes import _apply_round_route_overrides
    from ouroboros.owner_model import primary_action, restore_current
    from ouroboros.tools.control_runtime import _switch_model
    from supervisor.events_mind_controls import handle_mind_task_control
    from tests.test_continue_work_identity import _successor

    task = running(host) if live else queued(host)
    tools, ctx = turn(host, monkeypatch)
    ctx.active_model = C
    lead_fact.adopt_fallback(ctx, False, {}, "fallback:0")
    primary_action(ctx, "return")
    assert ctx._lead_return_from["model"] == C
    old_checkpoint = json.loads(json.dumps(owner_wait.continuation_state(ctx, [], {}, {}, 3, [], set())))
    span = "Use the other route" if not long_span else ("Для этой работы выбери эту модель 🙂. " * 40).rstrip()
    ctx._owner_directives = [{"source": source, "content": f"Before. {span} After."}]
    class Bus:
        def put_nowait(self, event):
            assert event["type"] == "mind_task_control"
            assert event["cited"] == span and event["reason"] == "I chose this work's primary, citing my human's words."
            handle_mind_task_control(event, SimpleNamespace(DRIVE_ROOT=host[0], bridge=SimpleNamespace(push_log=lambda row: None)))
    ctx.event_queue = Bus()
    result = _switch_model(ctx, B, owner_words=span)
    assert '"ok": true' in result
    carrier = {"source": "owner_words", "model": B, "use_local": False, "cited": span}
    assert task["metadata"]["lead"] == load_task_result(host[0], "work")["metadata"]["lead"] == carrier
    assert "owner_corpus" not in task["metadata"]
    receipt = json.loads(result.splitlines()[0])["lead"]
    primary = receipt["pending"] if live else receipt
    assert primary == {"model": B, "use_local": False, "basis": "owner_words", "cited": {
        "text": span[:lead_fact.MAX_CITED_CHARS], "clipped": long_span}}
    assert ctx.primary_route == {"model": B, "use_local": False, "role": "lead"}
    assert lead_fact.lead_fact(ctx)["model"] == C  # the tool's receipt precedes the rebind
    assert ctx._route_facts_pending == f"[ROUTE FACTS] I set this work's primary, citing my human's words: {B}."
    restored = turn(host, monkeypatch)[1]
    restore_current(restored)
    assert restored.primary_route == ctx.primary_route and restored.task_metadata["lead"] == carrier
    for checkpoint in [old_checkpoint, json.loads(json.dumps(owner_wait.continuation_state(ctx, [], {}, {}, 3, [], set())))]:
        fresh_tools, fresh = turn(host, monkeypatch)
        owner_wait.restore_continuation_state(fresh_tools, checkpoint, [], {}, {}, set())
        model, local, *_ = _apply_round_route_overrides(fresh, fresh_tools, [],
            (fresh.active_model, fresh.active_use_local, "medium"), None, "max", "max", [])
        assert (model, local) == (B, False) and fresh.task_metadata["lead"] == carrier
        assert fresh._lead_return_from is None
    _apply_round_route_overrides(ctx, tools, [], (C, False, "medium"), None, "max", "max", [])
    ctx.active_model, ctx.route_choice = C, route_choice.explicit("fallback")
    assert lead_fact.lead_fact(ctx, role="fallback:0")["primary"] == primary
    _switch_model(ctx, primary="return")
    assert ctx.active_model_override == B and ctx.active_role_override == "lead"
    write_task_result(host[0], "work", "completed", result="Done.")
    assert _successor(host[0], "work")["metadata"]["lead"] == carrier


def test_same_model_can_change_binding_before_its_acting_fact_changes(host):
    model = 'claudexor::codex=example'
    save_owner({'OUROBOROS_MODEL': model, 'OUROBOROS_MODEL_ACCOUNTS': json.dumps({'main': 'home'})})
    task = running(host)
    acting = {'model': model, 'use_local': False, 'basis': 'main'}
    live = host[2].RUNNING['work']
    live['lead'] = acting
    new = {'model': model, 'use_local': False, 'basis': 'owner'}
    response = act(host, model=model)
    assert response.json()['lead'] == {**acting, 'pending': new}
    assert lead_fact.project_lead(acting, task) == response.json()['lead']
    live.update(lead=new, _lead_request_id='press')
    assert 'pending' not in act(host, model=model, request_id='same-choice').json()['lead']
    response = act(host, 'follow', request_id='main-again')
    assert response.json()['lead'] == {**new, 'pending': acting}
    assert lead_fact.project_lead(new, task) == response.json()['lead']
    assert 'pending' not in lead_fact.project_lead(acting, {**task, '_lead_request_id': 'main-again'})


@pytest.mark.parametrize("action", ["return", "wait"])
def test_a_cited_primary_on_its_own_model_through_a_fallback_account_stays_fallback_until_it_answers(host, action):
    """The ladder may answer on the primary's own model through another account. The owner's Return or Wait is a
    request: the receipt and the card keep the departure, with the words that chose the primary, until the primary's
    accepted reply. The same words choosing the model a work already acts on are an arrival, not a departure."""
    from ouroboros import owner_model
    from tests.test_work_lead import context

    model, span = "claudexor::codex=example", "Use this model for the work."
    save_owner({"OUROBOROS_MODEL": model, "OUROBOROS_MODEL_ACCOUNTS": json.dumps({"fallback": ["fallback-account"]})})
    task = queued(host)
    assert owner_model.request("work", {"action": "set", "request_id": "cited-primary", "model": model,
                                        "use_local": False, "cited": span}, source="owner_words")["ok"]
    cited = {"model": model, "use_local": False, "basis": "owner_words", "cited": {"text": span, "clipped": False}}
    following = {"model": model, "use_local": False, "basis": "main"}
    arrived = lead_fact.project_lead(following, {**task, "owner_model": {"request_id": "cited-primary"}})
    assert arrived == cited  # already on that model, by its own account: no departure, nothing pending
    host[2].PENDING.remove(task)
    write_task_result(host[0], "work", "running")
    ctx = context("owner_words", model=model, role="lead", metadata=task["metadata"])
    lead_fact.adopt_fallback(ctx, False, {"failure_code": "quota"}, "fallback:0")
    departed = lead_fact.lead_fact(ctx)
    assert departed["basis"] == "fallback" and departed["role"] == "fallback:0" and departed["primary"] == cited
    host[2].RUNNING["work"] = {"task": task, "attempt": 1, "lead": departed, "_lead_request_id": "cited-primary"}
    response = act(host, action, request_id="before-the-primary-answers")
    assert response.status_code == 200, response.text
    for shown in (response.json()["lead"], lead_fact.project_lead(departed, task)):
        assert (shown["basis"], shown["role"], shown["primary"]) == ("fallback", "fallback:0", cited)
        assert "pending" not in shown and shown["cause"] == "quota"


@pytest.mark.parametrize("scope", ["room", "main"])
@pytest.mark.parametrize("source", ["initial_user", "live_call"])
def test_cited_settings_scopes_use_owner_writers_and_uncited_attempts_refuse(host, monkeypatch, scope, source):
    from ouroboros.tools.control_runtime import _switch_model
    from ouroboros.projects_registry import create_project
    from ouroboros.composer_cognition import read_model_choice
    from ouroboros import config

    root = host[0]
    create_project(root, "room", origin="owner_ui")
    started_with = {"kind": "model", "model": A, "use_local": False}  # Main's model when the room was made
    _tools, ctx = turn(host, monkeypatch)
    ctx.project_id = "room"
    ctx._owner_directives = [{"source": source, "content": "Set that model for it."}]
    for mode in ("pro", "cyber_pro"):
        monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", mode)
        refused = _switch_model(ctx, B, scope=scope)
        assert "requires verified owner_words" in refused
        assert read_model_choice(root, "room") == started_with
        assert json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8"))["OUROBOROS_MODEL"] == A
    result = _switch_model(ctx, B, owner_words="Set that model", scope=scope)
    assert '"ok": true' in result
    if scope == "room":
        assert read_model_choice(root, "room")["model"] == B
        _switch_model(ctx, "main", owner_words="Set that model", scope=scope, project_id="room")
        assert read_model_choice(root, "room") == {"kind": "main"}
    else:
        assert '"account": "none"' in result and '"window_reset": false' in result
        assert json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8"))["OUROBOROS_MODEL"] == B
        rows = [json.loads(line) for line in (root / "logs/events.jsonl").read_text(encoding="utf-8").splitlines()]
        assert any((row.get("surface"), row.get("actor_task_id")) == ("tool", "work") for row in rows)
    assert json.loads((root / "state/ui_preferences.json").read_text(encoding="utf-8"))["model_recents"][0]["model"] == B


def test_cited_work_switch_reports_a_failed_wake_even_after_the_primary_was_saved(host, monkeypatch):
    from ouroboros import owner_mailbox
    from ouroboros.tools.control_runtime import _switch_model
    from supervisor.events_mind_controls import handle_mind_task_control

    running(host)
    _tools, ctx = turn(host, monkeypatch)
    ctx._owner_directives = [{"source": "owner_mailbox", "content": "Use the other route."}]
    monkeypatch.setattr(owner_mailbox, "write_owner_message", lambda *a, **kw: False)
    class Bus:
        def put_nowait(self, event):
            handle_mind_task_control(event, SimpleNamespace(DRIVE_ROOT=host[0], bridge=SimpleNamespace(push_log=lambda row: None)))
    ctx.event_queue = Bus()
    result = _switch_model(ctx, B, owner_words="Use the other route")
    assert json.loads(result) == {"ok": False, "error": "model_wake_failed"}
    assert load_task_result(host[0], "work")["metadata"]["lead"]["model"] == B
    assert ctx.primary_route["model"] == A


def test_cited_main_write_discloses_a_failed_recent_suggestion_without_claiming_no_effect(host, monkeypatch):
    from ouroboros.tools.control_runtime import _switch_model
    from ouroboros.gateway import ui_preferences
    from ouroboros import config

    _tools, ctx = turn(host, monkeypatch)
    ctx._owner_directives = [{"source": "initial_user", "content": "Use the other route."}]
    def unavailable(*args):
        raise OSError("preferences unavailable")
    monkeypatch.setattr(ui_preferences, "record_model_recent", unavailable)
    result = _switch_model(ctx, B, owner_words="Use the other route", scope="main")
    assert "Model choice saved; recent suggestion could not be recorded" in result
    assert json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8"))["OUROBOROS_MODEL"] == B


@pytest.mark.parametrize("action", ["return", "wait"])
def test_a_card_returns_an_uncited_cyber_start_to_its_own_primary(host, monkeypatch, action):
    task = queued(host, metadata={"lead": {"source": "mind", "model": B, "use_local": False}})
    host[2].PENDING.remove(task)
    host[2].RUNNING["work"] = {"task": task, "attempt": 1, "lead": {
        "model": C, "use_local": False, "basis": "fallback",
        "primary": {"model": B, "use_local": False, "basis": "mind"}}}
    write_task_result(host[0], "work", "running")
    assert act(host, action).status_code == 200
    _tools, ctx = turn(host, monkeypatch)
    from ouroboros.owner_model import restore_current
    restore_current(ctx)
    assert ctx.primary_route == {"model": B, "use_local": False, "role": "lead"}
    assert ctx.route_wait_on_primary is (action == "wait")
    assert lead_fact.primary_basis(ctx) == "mind"


@pytest.mark.parametrize("card_kind, label", [
    ("quiz", "Choose the violet route"), ("quiz", "  Choose the violet route  "), ("living", "  File violet dates  "),
])
def test_a_model_selected_on_a_card_retains_the_press_as_its_basis(host, monkeypatch, card_kind, label):
    from ouroboros.answer_facts import living_card_input
    from ouroboros.tools.control_runtime import _switch_model
    from ouroboros.owner_words import answered_card_reply
    from supervisor.events_mind_controls import handle_mind_task_control

    if card_kind == "living":
        act = living_card_input({"card_press": {"task_id": "violet-desk", "card_id": "card_0123456789abcdef",
                                "request_id": "violet-dates", "submission": {"label": label, "values": {}}}})
        from ouroboros.owner_words import cited_owner_basis

        assert act["source"] == "owner_card_input" and act["reply_to"]["form"] is None
        assert "entered_fields" not in act["reply_to"] and "not recorded" in act["content"]
        view = SimpleNamespace(_owner_directives=[act], task_metadata={})
        basis, reason = cited_owner_basis(view, label.strip())
        assert basis is None and reason
        return

    task = queued(host)
    _, ctx = turn(host, monkeypatch)
    card = {"question": "Which route?", "options": [label, "Wait"], "answered_index": 0, "quiz_id": "violet-route"}
    act = {"source": "owner_press", "content": "1. " + label, "reply_to": answered_card_reply(card, "route-desk"),
           "quiz_id": "violet-route"}
    ctx._owner_directives = [act]
    ctx.event_queue = SimpleNamespace(put_nowait=lambda event: handle_mind_task_control(
        event, SimpleNamespace(DRIVE_ROOT=host[0], bridge=SimpleNamespace(push_log=lambda row: None))))
    assert "requires verified owner_words" in _switch_model(ctx, B, owner_words="violet")
    result = _switch_model(ctx, B, owner_words=label.strip())
    assert '"ok": true' in result
    carrier = task["metadata"]["lead"]
    assert carrier["source"] == "owner_press" and carrier["cited"] == label
    assert load_task_result(host[0], "work")["metadata"]["lead"] == carrier
    assert lead_fact.project_lead(task=task, queued=True)["cited"] == {"text": label, "clipped": False}
    assert lead_fact.chooser_words(carrier["source"], carrier) == f"chosen by me, citing my human's press: «{label}»"
    assert ctx._route_facts_pending == f"[ROUTE FACTS] I set this work's primary, citing my human's press: {B}."


def test_presence_text_turn_supports_card_acts_mirrors_narrowly_and_blocks_wait(host, monkeypatch):
    from ouroboros.task_carrier import owner_wait_surface

    save_owner({"OUROBOROS_MODEL": A, "OUROBOROS_MODEL_CONSCIOUSNESS": C,
                "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"main": "fast", "consciousness": "economy"}})
    # Sparse lane seed in RUNNING (like presence_seed_task: drive_root set, no model_role/lead/focus blob).
    seed = {"id": "place-1", "root_task_id": "place-1", "_presence_turn": True, "drive_root": str(host[0]),
            "metadata": {"source": "presence", "presence_request_waits": True}}
    host[2].RUNNING["place-1"] = {
        "task": seed, "attempt": 1,
        "lead": {"model": C, "use_local": False, "basis": "consciousness"},
    }
    write_task_result(host[0], "place-1", "running", source="presence",
                      execution_owner={"kind": "presence", "lane": "conversation", "executor": "worker"},
                      metadata={"source": "presence", "model_role": "consciousness",
                                "presence_event_identity": "ev-1", "focus_work_here": "HUGE_PROMPT_BLOB"})
    # Place card tier resolves Consciousness's tier (economy), not Main's (fast), even on the sparse seed.
    tier_fact = lead_fact.processing_fields(seed, host[2].RUNNING["place-1"]["lead"])["processing"]
    assert tier_fact["resolved"] == "economy"
    # Switch primary model: accepted, narrow mirror keeps focus_work_here out of RUNNING seed.
    resp = act(host, task_id="place-1", model=B, request_id="p-set")
    assert resp.status_code == 200 and resp.json()["applied"] == "next_step"
    assert "focus_work_here" not in seed["metadata"]
    assert seed["metadata"]["presence_request_waits"] is True
    assert seed["metadata"]["lead"] == {"source": "owner", "model": B, "use_local": False}
    # Follow Main keeps metadata.model_role == "consciousness" (preserving effort rules) while binding Main.
    resp_follow = act(host, "follow", task_id="place-1", request_id="p-follow")
    assert resp_follow.status_code == 200
    saved = load_task_result(host[0], "place-1")
    assert saved["metadata"]["lead"] == {"source": "main", "chosen": True}
    assert saved["metadata"]["model_role"] == "consciousness"
    assert task_model_binding({"task_metadata": saved["metadata"]})[0] == "main"
    # Wait is refused with dedicated wait_model_unsupported on Presence fallback (including resumed pooled owner).
    host[2].RUNNING["place-1"]["lead"] = {"model": C, "use_local": False, "basis": "fallback", "role": "fallback:0",
                                          "primary": {"model": A, "use_local": False, "basis": "main"}}
    resp_wait = act(host, "wait", task_id="place-1", request_id="p-wait")
    assert resp_wait.status_code == 409
    assert resp_wait.json()["reason_code"] == "wait_model_unsupported"
    assert "cannot wait" in resp_wait.json()["error"].lower()
    # Even if execution_owner became pooled (resumed moved Presence turn), wait surface stays False.
    resumed_durable = {**saved, "execution_owner": {"kind": "pooled", "lane": "project", "executor": "worker"}}
    assert owner_wait_surface({"id": "place-1"}, resumed_durable) is False
    # Promoted schedule_task root (metadata.presence without source="presence"/presence_event_identity) keeps wait.
    promoted = {"id": "sched-1", "source": "schedule", "execution_owner": {"kind": "pooled"},
                "metadata": {"presence": {"place_id": "gh"}}}
    assert owner_wait_surface(promoted, promoted) is True


def test_legacy_light_presence_return_and_follow_main(host, monkeypatch):
    from ouroboros.owner_model import apply_current, recorded_primary

    save_owner({"OUROBOROS_MODEL": A, "OUROBOROS_MODEL_LIGHT": B})
    task = {"id": "light-1", "root_task_id": "light-1", "_presence_turn": True, "drive_root": str(host[0]),
            "metadata": {"source": "presence", "model": B, "use_local_model": False}}
    host[2].RUNNING["light-1"] = {
        "task": task, "attempt": 1,
        "lead": {"model": C, "use_local": False, "basis": "fallback", "role": "fallback:0",
                 "primary": {"model": B, "use_local": False, "basis": "light"}},
    }
    write_task_result(host[0], "light-1", "running", source="presence",
                      execution_owner={"kind": "presence", "lane": "conversation", "executor": "worker"},
                      metadata=dict(task["metadata"]))
    assert recorded_primary(load_task_result(host[0], "light-1")) == {"model": B, "use_local": False, "role": "main"}
    # Return restores the captured Light model B rather than Main A.
    assert act(host, "return", task_id="light-1", request_id="l-ret").status_code == 200
    _, ctx = turn(host, monkeypatch, metadata=dict(task["metadata"]))
    ctx.task_id = "light-1"
    ctx.active_model, ctx.active_use_local = C, False
    assert apply_current(ctx) is True
    assert ctx.primary_route["model"] == B and ctx.task_model_override == B and ctx.task_route_source == "presence"
    # Follow Main binds Main A and does not revert to legacy metadata.model B on rebind.
    assert act(host, "follow", task_id="light-1", request_id="l-follow").status_code == 200
    saved = load_task_result(host[0], "light-1")
    route_choice.bind_task_route(ctx, saved["metadata"], presence=True)
    assert ctx.task_model_override is None
    assert route_choice.opening_role(ctx) == "main"


def test_moved_presence_saved_turn_preserves_owner_model_and_processing(host):
    from ouroboros.presence_carrier import adopt_saved_records, saved_turn_record
    from ouroboros.provider_connections import live_processing_revision
    from ouroboros.room_choices import processing_target

    save_owner({"OUROBOROS_MODEL": A, "OPENAI_API_KEY": "fixture-openai-only"})
    seed = {"id": "moved-1", "root_task_id": "moved-1", "_presence_turn": True, "chat_id": 7,
            "drive_root": str(host[0]),
            "metadata": {"source": "presence", "presence_event_identity": "ev-moved", "presence_request_waits": True}}
    host[2].RUNNING["moved-1"] = {"task": seed, "attempt": 1,
                                  "lead": {"model": A, "use_local": False, "basis": "consciousness"}}
    write_task_result(host[0], "moved-1", "running", source="presence",
                      task_contract={"capability_ceiling": {}},
                      metadata={"source": "presence", "presence_event_identity": "ev-moved",
                                "model_role": "consciousness", "presence": {"observed_text": "hi"}})
    assert act(host, task_id="moved-1", model=B, request_id="m-set").status_code == 200
    target = processing_target({"kind": "model", "model": B, "use_local": False})
    assert host[3].post("/api/tasks/moved-1/model", json={
        "request_id": "m-tier", "action": "processing", "processing": "fast", "if_target": target.token}).status_code == 200
    parked = saved_turn_record(seed, host[0], carried={
        "id": "moved-1", "chat_id": 7, "task_contract": {"capability_ceiling": {}},
        "metadata": {"source": "presence", "presence_event_identity": "ev-moved", "model_role": "consciousness"}})
    assert parked is not None
    assert parked["owner_model"]["request_id"] == "m-set"
    assert parked["owner_processing"]["request_id"] == "m-tier"
    assert parked["metadata"]["lead"] == {"source": "owner", "model": B, "use_local": False}
    revision = live_processing_revision(B)
    assert revision.startswith("api:") and parked["metadata"]["processing"] == {
        "source": "owner", "bound_tier": "fast", "chosen_on": [B, False], "connection": revision}
    assert parked["metadata"]["model_role"] == "consciousness", "hot park preserves Place effort role after model act"
    # Even if a sparse seed omits model_role, preserve_carrier never deletes a built worker record's model_role.
    seed_no_role = copy.deepcopy(seed)
    seed_no_role["metadata"].pop("model_role", None)
    parked_no_role = saved_turn_record(seed_no_role, host[0], carried={
        "id": "moved-1", "chat_id": 7, "task_contract": {"capability_ceiling": {}},
        "metadata": {"source": "presence", "presence_event_identity": "ev-moved", "model_role": "consciousness"}})
    assert parked_no_role["metadata"]["model_role"] == "consciousness"
    # Return from fallback on a sparse Place seed mirrors model_role so /api/state projects Consciousness, not Main.
    save_owner({"OUROBOROS_MODEL": A, "OUROBOROS_MODEL_CONSCIOUSNESS": C})
    seed2 = {"id": "moved-2", "root_task_id": "moved-2", "_presence_turn": True, "chat_id": 7,
             "drive_root": str(host[0]),
             "metadata": {"source": "presence", "presence_event_identity": "ev-moved-2", "presence_request_waits": True}}
    host[2].RUNNING["moved-2"] = {"task": seed2, "attempt": 1,
                                  "lead": {"model": B, "use_local": False, "basis": "fallback", "role": "fallback:0",
                                           "primary": {"model": C, "use_local": False, "basis": "consciousness"}}}
    write_task_result(host[0], "moved-2", "running", source="presence",
                      task_contract={"capability_ceiling": {}},
                      metadata={"source": "presence", "presence_event_identity": "ev-moved-2",
                                "model_role": "consciousness", "presence": {"observed_text": "hi"}})
    ret_resp = act(host, "return", task_id="moved-2", request_id="m-ret")
    assert ret_resp.status_code == 200
    assert host[2].RUNNING["moved-2"]["task"]["metadata"].get("model_role") == "consciousness"
    from ouroboros.lead_fact import project_lead
    assert project_lead(host[2].RUNNING["moved-2"]["lead"], host[2].RUNNING["moved-2"]["task"])["pending"]["model"] == C
    assert ret_resp.json()["lead"]["pending"]["model"] == C
    # Adopt on restore picks up a newer durable owner decision (including explicit Default reset).
    assert host[3].post("/api/tasks/moved-1/model",
                        json={"request_id": "m-tier-def", "action": "processing", "processing": ""}).status_code == 200
    adopt_saved_records([parked], host[0])
    assert parked["owner_processing"]["request_id"] == "m-tier-def"
    assert parked["metadata"]["processing"] == {"source": "default"}
    # Sparse seed recovery (park_record without carried): newer durable document wins over older queue seed.
    stale_seed = {
        "id": "moved-1", "type": "presence", "source": "presence", "chat_id": 1, "_presence_turn": True,
        "owner_model": {"request_id": "m-set", "action": "set"},
        "owner_processing": {"request_id": "m-tier", "receipts": {}},
        "metadata": {"source": "presence", "presence_event_identity": "ev-moved",
                     "lead": {"source": "owner", "model": B, "use_local": False},
                     "processing": {"source": "owner", "tier": "fast"}},
    }
    recovered = saved_turn_record(stale_seed, host[0])
    assert recovered["owner_processing"]["request_id"] == "m-tier-def"
    assert recovered["metadata"]["processing"] == {"source": "default"}


def test_work_projection_gates_presence_queue_custody_and_emits_can_wait_false(host):
    from ouroboros.gateway.work_projection import works_snapshot

    write_task_result(host[0], "carried-p", "running", source="presence",
                      execution_owner={"kind": "presence", "lane": "conversation", "executor": "worker"},
                      metadata={"source": "presence", "model_role": "consciousness", "presence_event_identity": "e1"})
    write_task_result(host[0], "standalone-p", "running", source="presence",
                      execution_owner={"kind": "presence"},
                      metadata={"source": "presence", "model_role": "consciousness", "presence_event_identity": "e2"})
    activities = [
        {"activity_id": "carried-p", "root_task_id": "carried-p", "chat_id": 1, "kind": "presence",
         "phase": "working", "executor": "worker", "started_at": 10.0,
         "lead": {"model": C, "use_local": False, "basis": "consciousness"}},
        {"activity_id": "standalone-p", "root_task_id": "standalone-p", "chat_id": 1, "kind": "presence",
         "phase": "working", "started_at": 11.0,
         "lead": {"model": C, "use_local": False, "basis": "consciousness"}},
    ]
    raw = {
        "carried-p": {"running": True, "queue_custodied": True, "_presence_turn": True},
        "standalone-p": {"running": True, "queue_custodied": False},
    }
    works = works_snapshot(host[0], activities, raw)["works"]
    by_id = {w["work_id"]: w for w in works}
    carried_model = [c for c in by_id["carried-p"]["controls"] if c["action"] == "model"]
    assert carried_model == [{"action": "model", "target": "carried-p", "can_wait": False}]
    standalone_model = [c for c in by_id["standalone-p"]["controls"] if c["action"] == "model"]
    assert standalone_model == []


def test_follow_main_checks_standing_remote_consent_without_start_stamp_and_replay_skips_preview(host, monkeypatch):
    from ouroboros import remote_recipients as recipients

    running(host)
    seen_calls = []

    def fake_refusal(root, task_id, model, use_local, category, *, own=True, role="lead", task=None, durable=False,
                     owner_facing=None):
        seen_calls.append((role, own, durable, owner_facing, model))
        if role == "main":
            return "Sending to the server engine is not confirmed for Main."
        return ""

    monkeypatch.setattr(recipients, "work_choice_refusal", fake_refusal)
    resp = act(host, "follow", request_id="follow-remote")
    assert resp.status_code == 409
    assert resp.json()["reason_code"] == "remote_recipient_unconfirmed"
    assert seen_calls == [("main", False, True, True, A)]

    # Duplicate confirmed request_id replays saved receipt without re-running _confirmed preview.
    preview_calls = []

    def fake_judge(*args, **kwargs):
        preview_calls.append(args)
        if len(preview_calls) > 1:
            raise recipients.RecipientPreview({"needed": True, "recipients": [{"name": "vps"}], "fingerprint": "fp"}, "preview")
        return None

    monkeypatch.setattr(recipients, "judge_work_switch", fake_judge)
    first = act(host, model=B, request_id="dup-remote")
    assert first.status_code == 200 and len(preview_calls) == 1
    replay = act(host, model=B, request_id="dup-remote")
    assert replay.status_code == 200 and replay.json() == first.json()
    assert len(preview_calls) == 1


def test_real_census_preserves_lane_work_names_inline_degraded_controls_and_excludes_unqueued_registry(host):
    from ouroboros.gateway.state import _chat_activities_snapshot_safe
    from ouroboros.gateway.work_projection import works_snapshot
    from supervisor.active_activity import DirectActivityEntry

    root, _, q, _ = host
    write_task_result(root, "direct-named", "running", suggested_name="Fix the login page", metadata={"source": "chat"})
    write_task_result(root, "degraded-place", "running", source="presence", suggested_name="Reply in the garden chat",
                      _presence_turn=True, execution_owner={"kind": "presence", "lane": "conversation", "executor": "inline_degraded"},
                      metadata={"source": "presence", "model_role": "consciousness", "presence_event_identity": "ev-deg"})
    write_task_result(root, "registry-only", "running", suggested_name="Unqueued actor", metadata={"source": "chat"})
    q.RUNNING["direct-named"] = {
        "task": {"id": "direct-named", "type": "task", "chat_id": 1, "_is_direct_chat": True, "metadata": {}},
        "worker_id": 1, "started_at": 10.0, "attempt": 1,
        "lead": {"model": A, "use_local": False, "basis": "main"},
    }
    q.RUNNING["degraded-place"] = {
        "task": {"id": "degraded-place", "type": "presence", "chat_id": 2, "_is_direct_chat": True,
                 "_presence_turn": True, "_execution_owner": {"executor": "inline_degraded"},
                 "metadata": {"source": "presence", "model_role": "consciousness"}},
        "worker_id": "inline:degraded-place", "started_at": 11.0, "attempt": 1,
        "lead": {"model": C, "use_local": False, "basis": "consciousness"},
    }
    deg_entry = DirectActivityEntry(activity_id="degraded-place", chat_id=2, kind="presence", phase="working", started_at=11.0)
    deg_entry.executor = "inline_degraded"
    call_entry = DirectActivityEntry(activity_id="startup-call", chat_id=2, kind="presence", phase="working", started_at=11.5)
    call_entry.executor = "inline_call"
    write_task_result(root, "startup-call", "requested", metadata={})
    q.RUNNING["startup-call"] = {
        "task": {"id": "startup-call", "type": "presence", "chat_id": 2, "_presence_turn": True,
                 "metadata": {"execution_transport": "live_call"}},
        "worker_id": "inline:startup-call", "started_at": 11.5, "attempt": 1,
    }
    reg_only = DirectActivityEntry(activity_id="registry-only", chat_id=1, kind="direct_chat", phase="working", started_at=12.0)
    direct_rows = [
        {"activity_id": "direct-named", "chat_id": 1, "kind": "direct_chat", "phase": "working", "started_at": 10.0,
         "executor": "worker", "lead": {"model": A, "use_local": False, "basis": "main"}},
        deg_entry.to_dict(),
        call_entry.to_dict(),
        reg_only.to_dict(),
    ]
    assert deg_entry.to_dict()["executor"] == "inline_degraded"
    work_facts = {}
    activities = _chat_activities_snapshot_safe(root, {}, direct_turns=direct_rows, work_facts=work_facts)
    by_act = {a["activity_id"]: a for a in activities}
    assert by_act["degraded-place"]["lead"]["model"] == C
    works = {w["work_id"]: w for w in works_snapshot(root, activities, work_facts)["works"]}
    assert works["direct-named"]["name"] == "Fix the login page"
    assert works["degraded-place"]["name"] == "Reply in the garden chat"
    assert [c for c in works["degraded-place"]["controls"] if c["action"] == "model"] == [
        {"action": "model", "target": "degraded-place", "can_wait": False}]
    assert [c for c in works["startup-call"]["controls"] if c["action"] == "model"] == []
    assert [c for c in works["registry-only"]["controls"] if c["action"] == "model"] == []


def test_wait_refusal_precedence_live_call_preview_guard_and_keep_route_race(host, monkeypatch):
    from ouroboros import remote_recipients as recipients

    root, _, q, client = host
    # Stale Wait on a non-fallback / queued Presence turn still gets wait_model_unsupported (not generic model_action_state).
    queued(host, metadata={"source": "presence", "presence_event_identity": "pw-q"})
    q.PENDING[0]["_presence_turn"] = True
    resp = client.post("/api/tasks/work/model", json={"request_id": "wq-1", "action": "wait"})
    assert resp.status_code == 409 and resp.json()["reason_code"] == "wait_model_unsupported"
    q.PENDING.clear()

    # Ineligible live call refuses with live_call_model_unsupported before invoking remote preview, even when
    # execution_transport is only on q.RUNNING and the durable doc is still a bare requested record.
    running(host)
    q.RUNNING["work"]["task"]["metadata"]["execution_transport"] = "live_call"
    write_task_result(root, "work", "running", metadata={})
    previewed = []
    monkeypatch.setattr(recipients, "judge_work_switch", lambda *a, **k: previewed.append(a) or None)
    call_resp = client.post("/api/tasks/work/model", json={"request_id": "call-set", "action": "set", "model": B, "use_local": False})
    assert call_resp.status_code == 409 and call_resp.json()["reason_code"] == "live_call_model_unsupported"
    assert previewed == []
    q.RUNNING.clear()

    # Remote Keep whose live fallback route switches from B to C between _confirmed and admit is refused (model_action_state),
    # both when _confirmed returns a recipient AND when judge_work_switch returns None (already authorized or local).
    running(host)
    q.RUNNING["work"]["lead"] = {"model": B, "use_local": False, "basis": "fallback", "role": "fallback:0",
                                 "primary": {"model": A, "use_local": False, "basis": "main"}}

    def swap_during_confirm(*_a, **_k):
        q.RUNNING["work"]["lead"] = {"model": C, "use_local": False, "basis": "fallback", "role": "fallback:1",
                                     "primary": {"model": A, "use_local": False, "basis": "main"}}
        return None

    monkeypatch.setattr(recipients, "judge_work_switch", swap_during_confirm)
    race_resp = client.post("/api/tasks/work/model", json={"request_id": "keep-r1", "action": "keep"})
    assert race_resp.status_code == 409 and race_resp.json()["reason_code"] == "model_action_state"
    # Fresh Keep whose first sample sees primary (no fallback) still refuses even if a new fallback installs before admit.
    from ouroboros.gateway import task_model as tm
    orig_req = tm.request_model

    def install_fb_before_admit(tid, req_body):
        q.RUNNING[tid]["lead"] = {"model": C, "use_local": False, "basis": "fallback", "role": "fallback:0",
                                  "primary": {"model": A, "use_local": False, "basis": "main"}}
        return orig_req(tid, req_body)

    q.RUNNING["work"]["lead"] = {"model": A, "use_local": False, "basis": "main"}
    monkeypatch.setattr(tm, "request_model", install_fb_before_admit)
    no_fb_resp = client.post("/api/tasks/work/model", json={"request_id": "keep-r2", "action": "keep"})
    assert no_fb_resp.status_code == 409 and no_fb_resp.json()["reason_code"] == "model_action_state"
    monkeypatch.setattr(tm, "request_model", orig_req)
    # Keep on an already-ended task still preserves 404 task_not_live precedence.
    q.RUNNING.clear()
    ended_resp = client.post("/api/tasks/work/model", json={"request_id": "keep-r3", "action": "keep"})
    assert ended_resp.status_code == 404 and ended_resp.json()["reason_code"] == "task_not_live"


def _supervised(host, ctx):
    """The worker's control event reaches the supervisor's own writer at once, as the live bus carries it."""
    from supervisor.events_mind_controls import handle_mind_task_control

    ctx.event_queue = SimpleNamespace(put_nowait=lambda event: handle_mind_task_control(
        event, SimpleNamespace(DRIVE_ROOT=host[0], bridge=SimpleNamespace(push_log=lambda row: None))))


def test_update_pending_is_a_known_work_model_refusal(host, monkeypatch):
    from ouroboros import settings_tier_boot as boot
    from ouroboros.tools.control_models import request_work_model

    task = running(host, metadata={"lead": {"source": "room", "model": "claudexor::codex=example", "use_local": False},
                                   "processing": {"source": "room", "tier": "fast"}})
    _, ctx = turn(host, monkeypatch, task["metadata"])
    _supervised(host, ctx)
    monkeypatch.setattr(boot, "preserving", lambda root: root == host[0])
    before = copy.deepcopy(task)
    result = request_work_model(ctx, {"model": B, "use_local": False, "source": "owner_words", "cited": "Switch."})
    reply = json.loads(result.text)
    assert result.state == "refused" and reply["error"] == boot.CODE and reply["saved"] is False
    assert "Update" in reply["detail"]
    assert task == before and load_task_result(host[0], "work")["metadata"] == before["metadata"]


def test_in_cyber_pro_a_running_work_takes_a_model_of_my_own_choice_and_its_card_says_so(host, monkeypatch):
    """The owner's decision of 21 December 2026: in Cyber Pro alone, without a cite and marked as mine. It is the work's
    own primary, not a passing switch, so a restart keeps it; a bare model still switches only between the known routes."""
    from ouroboros.owner_model import restore_current
    from ouroboros.tools.control_runtime import _switch_model

    running(host)
    _tools, ctx = turn(host, monkeypatch)
    _supervised(host, ctx)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    assert "only Cyber Pro allows it" in _switch_model(ctx, B, primary="set")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    assert "Nothing was switched" in _switch_model(ctx, "vendor/unlisted-model")
    for wrong in ({"primary": "set"}, {"primary": "set", "model": "  "}, {"primary": "return", "model": B}):
        assert "'set' with one" in _switch_model(ctx, **wrong)
    assert "omit owner_words" in _switch_model(ctx, B, primary="set", owner_words="Use it.")  # a cite and a choice of mine never mix
    assert load_task_result(host[0], "work")["metadata"]["lead"] == {"source": "main"}  # nothing refused has moved it

    assert '"ok": true' in _switch_model(ctx, B, primary="set", effort="high")
    assert load_task_result(host[0], "work")["metadata"]["lead"] == {"source": "mind", "model": B, "use_local": False}
    assert ctx.primary_route == {"model": B, "use_local": False, "role": "lead"} and ctx.active_model_override == B
    assert ctx._route_facts_pending == f"[ROUTE FACTS] I set this work's primary: {B}."
    ctx.active_model, ctx.active_use_local, ctx.active_role_override = B, False, "lead"
    shown = lead_fact.lead_fact(ctx)
    assert (shown["basis"], shown["own"]) == ("mind", True) and "primary" not in shown
    assert lead_fact.chooser_words("mind", ctx.task_metadata["lead"]) == "chosen by me in Cyber Pro"
    assert lead_fact._lead_primary_role(shown) == "lead" and not lead_fact._lead_primary_role({**shown, "own": False})
    recents = host[0] / "state/ui_preferences.json"  # their picker lists their own choices alone
    assert not recents.exists() or B not in recents.read_text(encoding="utf-8")
    _tools, resumed = turn(host, monkeypatch)
    restore_current(resumed)
    assert resumed.primary_route["model"] == B and lead_fact.primary_basis(resumed) == "mind"


@pytest.mark.parametrize("theirs", ["owner", "owner_words", "owner_press"])
def test_my_own_choice_never_replaces_the_model_my_human_chose_for_this_work(host, monkeypatch, theirs):
    from ouroboros.tools.control_runtime import _switch_model

    held = {"source": theirs, "model": A, "use_local": False, **({} if theirs == "owner" else {"cited": "Use A."})}
    running(host, metadata={"lead": held})
    _tools, ctx = turn(host, monkeypatch, {"lead": held})
    _supervised(host, ctx)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    assert "model choice for this work binds" in _switch_model(ctx, B, primary="set")
    ctx.task_metadata["lead"] = {"source": "main"}  # their choice landed while this call was on its way
    assert '"error": "owner_choice_binds"' in _switch_model(ctx, B, primary="set")
    assert load_task_result(host[0], "work")["metadata"]["lead"] == held


def test_their_return_or_wait_after_a_fallback_chooses_no_model_for_the_work(host, monkeypatch):
    """The press asks for the work's own primary back; on a work that follows Main it names nothing for it."""
    from ouroboros.tools.control_runtime import _switch_model

    for action in ("return", "wait"):
        host[2].PENDING.clear()
        host[2].RUNNING.clear()
        running(host)
        host[2].RUNNING["work"]["lead"] = {"model": C, "use_local": False, "basis": "fallback", "role": "fallback:0"}
        _tools, ctx = turn(host, monkeypatch)
        _supervised(host, ctx)
        monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
        assert act(host, action, request_id=action).status_code == 200, action
        assert '"ok": true' in _switch_model(ctx, B, primary="set"), action


@pytest.mark.parametrize("theirs", ["follow", "wait card", "wait card of the fallback", "held switch"])
def test_their_follow_of_main_and_their_pick_on_the_wait_card_hold_my_own_choice_too(host, monkeypatch, theirs):
    """A Follow is told apart from Main inherited; a pick stands beside the lead, for the role that waited."""
    from ouroboros.tools.control_runtime import _switch_model

    running(host, metadata={"lead": {"source": "room", "model": C, "use_local": False}})
    _tools, ctx = turn(host, monkeypatch, {"lead": {"source": "room", "model": C, "use_local": False}})
    _supervised(host, ctx)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    if theirs == "follow":
        from ouroboros.route_choice import lead_snapshot
        from ouroboros.task_store import patch_document

        assert act(host, "follow").status_code == 200
        assert '"error": "owner_choice_binds"' in _switch_model(ctx, B, primary="set")
        held = load_task_result(host[0], "work")["metadata"]["lead"]
        assert held == lead_snapshot(held) == {"source": "main", "chosen": True}  # as a Continue carries it to the next work
        _tools, resumed = turn(host, monkeypatch, {"lead": lead_snapshot(held)})
        assert "model choice for this work binds" in _switch_model(resumed, B, primary="set")
        write = load_task_result(host[0], "work")["owner_model"]  # a Follow recorded before the lead kept the mark
        patch_document(host[0], "work", lambda row: {**row, "metadata": {**row["metadata"], "lead": {"source": "main"}}, "owner_model": write})
        assert '"error": "owner_choice_binds"' in _switch_model(ctx, B, primary="set")
        return
    if theirs == "wait card":
        ctx.model_wait_context = SimpleNamespace(overrides={ctx.primary_route["role"]: {"model": A, "use_local": False}})
    else:
        ctx.model_wait_context, ctx.route_choice = SimpleNamespace(overrides={"fallback:0": {"model": A}}), {"source": "wait_card"}
        if theirs == "held switch":
            ctx.route_choice = route_choice.explicit("fallback")
            lead_fact.hand_over_held(ctx, "fallback:0", (A, False, ""), route_choice.explicit("wait_card"))
    assert "model choice for this work binds" in _switch_model(ctx, B, primary="set")
    if theirs == "held switch":
        ctx.active_model = A
        lead_fact.adopt_fallback(ctx, False, {}, "fallback:0", route_choice.explicit("wait_card"))
        assert "model choice for this work binds" in _switch_model(ctx, B, primary="set")
    ctx.model_wait_context.overrides.clear()
    ctx.route_choice = {"source": "room"}
    assert '"ok": true' in _switch_model(ctx, B, primary="set")  # a room's model alone never holds a work it opened


def test_the_card_names_whose_choice_the_work_runs_on_and_whose_comes_next():
    """His words for the model I chose make it his at once; for another model mine stays named while it still answers."""
    def shown(fact, lead):
        return lead_fact.project_lead({"use_local": False, **fact}, {
            "metadata": {"lead": {"use_local": False, **lead}}, "owner_model": {"request_id": "r2", "action": "set"}})

    mine, his = {"model": B, "basis": "mind", "own": True}, {"source": "owner_words", "cited": "Use it."}
    same, other = shown(mine, {**his, "model": B}), shown(mine, {**his, "model": C})
    assert same["basis"] == "owner_words" and "own" not in same and "pending" not in same
    assert (other["basis"], other["own"], other["pending"]["model"]) == ("mind", True, C) and "own" not in other["pending"]
    following = shown({"model": A, "basis": "main"}, {"source": "mind", "model": B})
    assert following["pending"] == {"model": B, "use_local": False, "basis": "mind", "own": True} and "own" not in following
    assert lead_fact._lead_primary_role(following["pending"]) == "lead"


def test_the_supervisor_judges_cyber_pro_again_and_local_only_rules_outlive_my_choice(host, monkeypatch):
    from ouroboros.route_rules import INTENT_KEY, LOCAL_KEY
    from ouroboros.tools.control_runtime import _switch_model
    from supervisor.events_mind_controls import handle_mind_task_control

    rules = {INTENT_KEY: {"revision": "r1", "decided": "selected", "local_only": True}, "lead": {"source": "rules", "model": A, "use_local": True}}
    running(host, metadata=rules, **{LOCAL_KEY: True})
    _tools, ctx = turn(host, monkeypatch, rules)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")

    def narrowed(event):  # the owner left Cyber Pro between the call and the supervisor's turn
        monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
        handle_mind_task_control(event, SimpleNamespace(DRIVE_ROOT=host[0], bridge=SimpleNamespace(push_log=lambda row: None)))

    assert "keep it on this computer" in _switch_model(ctx, B, primary="set")
    ctx.event_queue = SimpleNamespace(put_nowait=narrowed)
    local = f"{B} (local)"
    assert '"error": "own_model_choice_needs_cyber_pro"' in _switch_model(ctx, local, primary="set", model_as_typed=True)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    _supervised(host, ctx)
    assert '"ok": true' in _switch_model(ctx, local, primary="set", model_as_typed=True)
    stored = load_task_result(host[0], "work")
    assert stored["metadata"]["lead"] == {"source": "mind", "model": B, "use_local": True}
    assert stored[LOCAL_KEY] is True and stored["metadata"][INTENT_KEY]["local_only"] is True
    write_task_result(host[0], "work", "running", metadata=copy.deepcopy(rules), **{LOCAL_KEY: True})  # a worker's older copy
    stored = load_task_result(host[0], "work")
    assert stored["metadata"]["lead"]["source"] == "mind" and stored[LOCAL_KEY] is True
    assert stored["metadata"][INTENT_KEY]["local_only"] is True
    ctx.task_metadata.pop(INTENT_KEY)  # a carrier that lost the rules: the document still holds them
    assert '"error": "routing_rules_keep_local"' in _switch_model(ctx, C, primary="set")
    assert load_task_result(host[0], "work")["metadata"]["lead"]["model"] == B
