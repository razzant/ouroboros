"""Real scheduling, queue/worker mirrors and native continuation for supervisor cognition."""
from __future__ import annotations

import copy
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from ouroboros.model_slots import task_model_binding, task_processing_preference
from ouroboros.task_results import load_task_result
from ouroboros.tools import control
from ouroboros.tools.control_scheduling import _schedule_task
from ouroboros.tools.registry import ToolContext
from tests.test_available_subagents_runtime import _api_row, _session_row, _settings
from tests.test_supervisor_route import cognition_row, selected_task
from tests.test_swarm_host_admission import host as host



def root_context(tmp_path, settings, monkeypatch):
    from tests._shared import saved_settings

    monkeypatch.setattr(control, "load_settings", lambda: settings)
    saved_settings(monkeypatch, tmp_path, **settings)  # route keys (a row's key) read the saved document
    monkeypatch.setenv("OUROBOROS_MAX_SUBAGENT_DEPTH", "4")
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="root")
    ctx.active_model, ctx.active_effort, ctx.active_use_local = "openai::parent", "xhigh", False
    ctx.task_metadata = {"root_task_id": "root"}
    return ctx


def schedule(ctx, **extra):
    return _schedule_task(ctx, subagent_id="session-builder", objective="Inspect the assigned files",
                          expected_output="Findings", memory_mode="empty", **extra)


@pytest.mark.parametrize("role", ["main", "consciousness"])
@pytest.mark.parametrize("choice", [None, {"kind": "following", "role": "main"},
                                    {"kind": "explicit", "source": "fallback"}])
def test_fallback_answer_schedules_child_on_parents_role(tmp_path, monkeypatch, role, choice):
    settings = {**_settings(_session_row()), "OUROBOROS_MODEL": "claudexor::codex=primary",
                "OUROBOROS_MODEL_CONSCIOUSNESS": "claudexor::codex=consciousness",
                "OUROBOROS_MODEL_ACCOUNTS": json.dumps({role: "role-account", "fallback": ["fallback-account"]}),
                "OUROBOROS_MODEL_PROCESSING_PREFERENCES": json.dumps({role: "economy", "fallback": ["fast"]})}
    ctx = root_context(tmp_path, settings, monkeypatch)
    ctx.task_metadata["model_role"] = role
    ctx.context_fit_plan = SimpleNamespace(model_role="fallback:0")
    ctx.active_model = "openai::paid-fallback"
    ctx.route_choice = {**choice, "role": role} if choice and choice["kind"] == "following" else choice
    ctx.model_wait_context = SimpleNamespace(overrides={"fallback:0": {
        "model": "openai::paid-fallback", "model_account_override": "fallback-account"}})
    answer = schedule(ctx)
    event = next(e for e in ctx.pending_events if e["type"] == "schedule_subagent")
    route = event["parent_cognitive_route"]
    expected = settings["OUROBOROS_MODEL" if role == "main" else "OUROBOROS_MODEL_CONSCIOUSNESS"]
    assert route["chosen_by"] == "inherited" and route["follows_role"] == role
    assert route["source_role"] == role and route["model"] == expected
    assert route["credential_profile_id"] == "role-account"
    assert route["processing_preference"] == "economy"
    assert f"recursive nanny on {expected}" in answer and "bills as subscription" in answer
    assert ctx.active_model == "openai::paid-fallback"  # parent's return policy is unchanged


def test_explicit_parent_switch_still_schedules_its_chosen_binding(tmp_path, monkeypatch):
    ctx = root_context(tmp_path, _settings(_session_row()), monkeypatch)
    ctx.route_choice = {"kind": "explicit", "source": "switch_model"}
    answer = schedule(ctx)
    event = next(e for e in ctx.pending_events if e["type"] == "schedule_subagent")
    route = event["parent_cognitive_route"]
    assert route["chosen_by"] == "parent_switch" and route["follows_role"] == ""
    assert route["model"] == ctx.active_model and "parent's own choice" in answer


@pytest.mark.parametrize(("mode", "installation"), [
    ("advisory", "api"),
    ("blocking", "subscription"),
    ("cyber_pro", "mixed"),
])
def test_schema_and_selection_are_unconditional_across_installs_and_modes(tmp_path, monkeypatch, installation, mode):
    from ouroboros.tools.control_subagent_spec import schedule_subagent_properties

    before = schedule_subagent_properties()
    monkeypatch.setenv("OUROBOROS_REVIEW_ENFORCEMENT", "blocking" if mode == "blocking" else "advisory")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro" if mode == "cyber_pro" else "advanced")
    settings = _settings(_api_row()) if installation == "api" else _settings(_session_row(), cognition_row())
    if installation == "mixed":
        row = _api_row("cognition", "openai::gpt-5.6-sol")
        row["processing_preference"] = "standard"
        settings = {**_settings(_session_row(), row), "OPENAI_API_KEY": "test-key"}
    ctx = root_context(tmp_path, settings, monkeypatch)
    if installation == "api":
        answer = _schedule_task(ctx, subagent_id="api-builder", objective="Inspect", expected_output="Findings", memory_mode="empty")
    else:
        answer = schedule(ctx, supervisor="cognition")
    assert answer.startswith("Subagent request queued"), answer
    event = next(e for e in ctx.pending_events if e["type"] == "schedule_subagent")
    if installation != "api":
        assert event["parent_cognitive_route"]["chosen_by"] == "delegator"
        assert "chosen by the delegator (cognition)" in answer
    assert schedule_subagent_properties() == before
    assert before["supervisor"]["type"] == "string"


@pytest.mark.parametrize("bad", ["session", "disabled", "credentials"])
def test_tool_refuses_invalid_supervisor_before_drive_or_event_and_accepts_valid(tmp_path, monkeypatch, bad):
    row = {"session": _session_row("cognition"), "disabled": {**cognition_row(), "enabled": False},
           "credentials": _api_row("cognition", "openai::gpt-5.6-sol")}[bad]
    ctx = root_context(tmp_path, _settings(_session_row(), row), monkeypatch)
    answer = schedule(ctx, supervisor="cognition")
    assert {"session": "supervisor_requires_api_model", "disabled": "supervisor_disabled",
            "credentials": "supervisor_credentials_unavailable"}[bad] in answer
    assert not any(e["type"] == "schedule_subagent" for e in ctx.pending_events)
    assert not (tmp_path / "task_drives").exists()
    monkeypatch.setattr(control, "load_settings", lambda: _settings(_session_row(), cognition_row()))
    assert schedule(ctx, supervisor="cognition").startswith("Subagent request queued")


@pytest.mark.parametrize(("model", "basis", "legacy"), [
    ("claudexor::codex=parent", "subscription", False),
    ("openai::parent", "unknown", False),
    ("claudexor::codex=parent", "subscription", True),
    (None, "unknown", True),
])
def test_queued_coordinator_has_the_same_basis_on_live_scheduling_and_replay(host, monkeypatch, model, basis, legacy):
    import asyncio

    from ouroboros.gateway.history import make_chat_history_endpoint
    from ouroboros.task_results import write_task_result
    from supervisor import events, message_bus

    frames = []
    bridge = message_bus.LocalChatBridge()
    bridge._broadcast_fn = frames.append
    monkeypatch.setattr(message_bus, "get_bridge", lambda: bridge)
    monkeypatch.setattr(message_bus, "DATA_DIR", host.root)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 1})
    monkeypatch.setattr(message_bus, "publish_event", lambda *_: None)
    host.ctx.send_with_budget = message_bus.send_with_budget
    configured_model = model or "openai::parent"
    settings = {**_settings(_session_row()), "OUROBOROS_MODEL": configured_model, "OPENAI_API_KEY": "test-key"}
    ctx = root_context(host.root, settings, monkeypatch)
    ctx.active_model = configured_model
    ctx.task_metadata["model_role"] = "main"
    write_task_result(host.root, "root", "running", chat_id=1, root_task_id="root", delegation_role="root")
    assert schedule(ctx).startswith("Subagent request queued")
    event = next(e for e in ctx.pending_events if e["type"] == "schedule_subagent")
    if legacy:
        # Schema 1 did not require model or locality; the live projection must not fail admission.
        event["parent_cognitive_route"] = {"schema": 1, **({"model": model} if model else {})}
    events._handle_schedule_task(event, host.ctx)
    assert len(host.pending) == 1 and host.pending[0]["id"] == event["task_id"]
    live = next(frame for frame in frames if frame.get("subagent_event") == "scheduled")
    response = asyncio.run(make_chat_history_endpoint(host.root)(SimpleNamespace(query_params={"limit": "20"})))
    replay = next(row for row in json.loads(response.body)["messages"] if row.get("subagent_event") == "scheduled")
    for frame in (live, replay):
        assert frame["subagent_task_id"] == event["task_id"]
        assert frame.get("coordinator_route", "unknown") == (model or "unknown")
        assert frame.get("coordinator_billing", "unknown") == basis
        assert frame.get("cost_usd") is None
        assert not any(frame.get(key) for key in ("executor_route", "model", "execution_evidence", "actual_substrate"))


@pytest.mark.parametrize(("choice", "words"), [
    ({"kind": "explicit", "source": "switch_model"}, "parent's own choice"),
    ({"kind": "following", "role": "main"}, "inherited (follows main)"),
    (None, "inherited"),
])
def test_queued_and_running_cards_name_the_choice_as_dispatch_does(host, monkeypatch, choice, words):
    """The queued snapshot carries the words dispatch tells the nanny (cognitive_route_provenance), never a raw
    ``parent_switch`` or an inherited choice without the role it follows, and every later frame names it alike."""
    from ouroboros.subagent_messages import subagent_message_meta
    from ouroboros.supervisor_route import cognitive_route_provenance
    from ouroboros.task_results import write_task_result
    from supervisor import events

    settings = {**_settings(_session_row()), "OUROBOROS_MODEL": "openai::parent", "OPENAI_API_KEY": "test-key"}
    ctx = root_context(host.root, settings, monkeypatch)
    ctx.task_metadata["model_role"] = "main"
    ctx.route_choice = choice
    write_task_result(host.root, "root", "running", root_task_id="root", delegation_role="root")
    assert schedule(ctx).startswith("Subagent request queued")
    event = next(e for e in ctx.pending_events if e["type"] == "schedule_subagent")
    assert cognitive_route_provenance(event["parent_cognitive_route"]) == words
    events._handle_schedule_task(event, host.ctx)
    [queued] = [n["progress_meta"] for n in host.notices if (n.get("progress_meta") or {}).get("subagent_event") == "scheduled"]
    assert queued["coordinator_provenance"] == words
    assert subagent_message_meta(host.pending[0], task_id=event["task_id"], event="running")["coordinator_provenance"] == words


def test_explicit_route_crosses_event_queue_restart_worker_and_agent_mirrors(host, tmp_path, monkeypatch):
    from ouroboros.agent import OuroborosAgent
    from ouroboros.subagent_messages import subagent_message_meta
    from ouroboros.task_results import write_task_result
    from supervisor import events, queue, workers
    from tests.test_project_hold_recovery import worker

    ctx = root_context(host.root, _settings(_session_row(), cognition_row()), monkeypatch)
    # Restore requires the real parent's durable lineage, as a running agent publishes it.
    write_task_result(host.root, "root", "running", root_task_id="root", delegation_role="root")
    assert schedule(ctx, supervisor="cognition").startswith("Subagent request queued")
    event = next(e for e in ctx.pending_events if e["type"] == "schedule_subagent")
    original = copy.deepcopy(event["parent_cognitive_route"])
    tid = event["task_id"]
    assert load_task_result(host.root, tid)["parent_cognitive_route"] == original
    events._handle_schedule_task(event, host.ctx)
    assert len(host.pending) == 1
    assert host.pending[0]["metadata"]["parent_cognitive_route"] == original
    # The queued card already names what the row selected: its route's kind and target, never its account pin.
    selected = {key: event["configured_subagent"]["route"][key] for key in ("kind", "target_id")}
    scheduled = [n["progress_meta"] for n in host.notices if (n.get("progress_meta") or {}).get("subagent_event") == "scheduled"]
    assert [meta.get("requested_executor_route") for meta in scheduled] == [selected]
    # Queue persistence retains the full JSON snapshot, including its selected row.
    assert queue.persist_queue_snapshot()
    host.pending.clear()
    monkeypatch.setattr(control, "load_settings", lambda: _settings(_api_row("cognition", "different-model")))
    assert queue.restore_pending_from_snapshot() == 1
    assert host.pending[0]["parent_cognitive_route"] == original
    assert queue.resume_budget_paused_task(tid)["ok"]
    sent = worker(host, monkeypatch)
    workers.assign_tasks()
    assert len(sent) == 1
    task = host.running[tid]["task"]
    assert task["parent_cognitive_route"] == original
    assert load_task_result(host.root, tid)["parent_cognitive_route"] == original
    OuroborosAgent._persist_running_record(SimpleNamespace(env=SimpleNamespace(drive_root=host.root)), task)
    assert load_task_result(host.root, tid)["parent_cognitive_route"] == original
    assert task_model_binding(task) == ("subagent:cognition", "account-a")
    assert task_processing_preference(task) == "economy"
    # This shared projection feeds running, heartbeat and replayed card metadata.
    meta = subagent_message_meta(task, task_id=tid, event="running")
    assert meta["parent_cognitive_route"] == original
    assert meta["requested_executor_route"] == selected
    assert not host.attempts


@pytest.mark.parametrize("valid", [False, True])
def test_admission_refuses_invalid_v2_without_enqueuing(host, monkeypatch, valid):
    from supervisor import events

    ctx = root_context(host.root, _settings(_session_row(), cognition_row()), monkeypatch)
    assert schedule(ctx, supervisor="cognition").startswith("Subagent request queued")
    event = next(e for e in ctx.pending_events if e["type"] == "schedule_subagent")
    if not valid:
        event["parent_cognitive_route"].pop("credential_profile_id")
    events._handle_schedule_task(event, host.ctx)
    result = load_task_result(host.root, event["task_id"])
    assert bool(host.pending) is valid
    assert result["status"] == ("scheduled" if valid else "failed")
    if not valid:
        assert result["reason_code"] == "invalid_parent_cognitive_route"


def test_dispatch_keeps_leaf_separate_and_discloses_recorded_choice(monkeypatch):
    from ouroboros import subagents
    from ouroboros.agent_dispatch import dispatch_executor_note
    from ouroboros import claudexor_daemon

    task = selected_task()
    task.update(id="child", delegation_role="subagent", task_constraint={})
    seen = []
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(subagents, "route_health", lambda *a, **kw: seen.append(kw) or ("", ""))
    dispatch = subagents.resolve_subagent_dispatch(task, task_type="task")
    assert dispatch.executor == "harness"
    assert seen[0]["pinned_profile"] == "profile-1"
    assert dispatch.lane.model == task["parent_cognitive_route"]["model"]
    assert dispatch.effort == "high"
    note = dispatch_executor_note(dispatch.executor_resolution, dispatch.lane, cognitive_route=task["parent_cognitive_route"])
    assert "chosen by the delegator (cognition)" in note and "switch_model" in note
    assert "You keep your inherited authority, and children inside the vendor session stay opaque." in note
    assert "metered rounds" not in note
    # Validation happens before any fresh leaf health request.
    task["parent_cognitive_route"].pop("processing_preference")
    from ouroboros.subagent_runtime import SubagentSelectionError
    with pytest.raises(SubagentSelectionError, match="invalid_parent_cognitive_route"):
        subagents.resolve_subagent_dispatch(task, task_type="task")
    assert len(seen) == 1


def test_worker_payload_validates_and_copies_the_whole_binding():
    from ouroboros.subagent_runtime import SubagentSelectionError
    from supervisor.task_dispatch import build_scheduled_task_payload

    fields = {**selected_task(), "tid": "child", "delegation_role": "subagent"}
    expected = copy.deepcopy(fields["parent_cognitive_route"])
    payload = build_scheduled_task_payload(fields)
    assert payload["parent_cognitive_route"] == payload["metadata"]["parent_cognitive_route"] == expected
    fields["parent_cognitive_route"]["selected_supervisor_snapshot"]["route"]["target_id"] = "edited"
    assert payload["parent_cognitive_route"] == expected
    fields["parent_cognitive_route"].pop("credential_profile_id")
    with pytest.raises(SubagentSelectionError, match="invalid_parent_cognitive_route"):
        build_scheduled_task_payload(fields)


@pytest.mark.parametrize("switch", ["none", "owner", "role"])
def test_restart_restores_frozen_binding_and_later_switch(tmp_path, monkeypatch, switch):
    from ouroboros import loop, loop_model_call, owner_wait
    from ouroboros.model_wait import TaskModelWait
    from tests.test_working_checkpoint import _registry

    registry = _registry(tmp_path, monkeypatch, "child", 1)
    ctx = registry._ctx
    task = selected_task()
    ctx.task_metadata = copy.deepcopy(task)
    # Dispatch binds the delegator's frozen model as the child's own route, and its opening records that choice
    # (``route_choice.bind_task_route``, ``open_route``): explicit, so Main's later model never moves it.
    ctx.route_choice = {"kind": "explicit", "source": "configured_row"}
    role = "light" if switch == "role" else "subagent:cognition"
    ctx.context_fit_plan = replace(ctx.context_fit_plan, model_role=role)
    ctx.active_model = "claudexor::codex=owner-switch" if switch != "none" else task["parent_cognitive_route"]["model"]
    ctx.active_effort, ctx.active_use_local = "xhigh", False
    # A real continuation stores the wait-card override independently of frozen intent.
    ctx.model_wait_context = TaskModelWait(task={"id": "child"}, drive_root=tmp_path, event_queue=None, worker_slot_held=True)
    if switch == "owner":
        ctx.model_wait_context.overrides[role] = {"model": ctx.active_model, "use_local": False,
                                                 "model_account_override": "owner-account"}
    monkeypatch.setenv("OUROBOROS_MODEL_ACCOUNTS", '{"main":"wrong-main","light":"light-account"}')
    saved = owner_wait.continuation_state(ctx, [], {}, {}, 3, [], set())
    saved = json.loads(json.dumps(saved, ensure_ascii=False))
    restored = _registry(tmp_path, monkeypatch, "child", 2)
    restored._ctx.task_metadata = copy.deepcopy(task)
    restored._ctx.model_wait_context = TaskModelWait(task={"id": "child"}, drive_root=tmp_path, event_queue=None, worker_slot_held=True)
    restored._ctx.model_wait_context.restore_continuation(saved["model_wait"], started_at=None)
    owner_wait.restore_continuation_state(restored, saved, [], {}, {}, set())
    calls, published = [], []
    monkeypatch.setattr(loop, "_rebind_context_fit_plan", lambda *a, **kw: calls.append(kw) or ("plan", "max"))
    # The rebind only previews (``publish=False``); the restore publishes the binding it selected.
    monkeypatch.setattr(loop_model_call, "publish_rebound_view", lambda _tools, plan, mode, *_a, **_kw: published.append((plan, mode)))
    assert owner_wait.rebind_restored_route(restored, saved, []) == ("plan", "max")
    assert published == [("plan", "max")] and calls[0]["publish"] is False
    call = calls[0]
    assert call["model"] == ctx.active_model and call["model_role"] == role
    assert call["credential_profile_id"] == ("owner-account" if switch == "owner" else None if switch == "role" else "account-a")
    assert task_processing_preference({"task_metadata": restored._ctx.task_metadata}) == "economy"
    assert restored._ctx.task_metadata == task


@pytest.mark.parametrize("inherited", [False, True])
def test_real_loop_send_uses_supervisors_own_role_account_and_processing(tmp_path, monkeypatch, inherited):
    from ouroboros import loop
    from ouroboros.supervisor_route import capture_cognitive_route
    from tests.test_loop_transport_wait import _loop_kwargs
    from tests.test_working_checkpoint import _registry
    from tests.test_supervisor_route import parent

    class SendReached(BaseException):
        pass

    task = selected_task()
    if inherited:
        task["parent_cognitive_route"] = capture_cognitive_route(parent(task_metadata=task), task["configured_subagent"], {})
    role, pin = task_model_binding(task)
    registry = _registry(tmp_path, monkeypatch, "child", 1)
    ctx = registry._ctx
    ctx.task_metadata = task
    ctx.task_model_override = task["parent_cognitive_route"]["model"]
    ctx.task_use_local_override = False
    ctx.context_fit_plan = replace(ctx.context_fit_plan, model_role=role, model=ctx.task_model_override)
    calls = []

    def send(*args, **kwargs):
        calls.append(kwargs)
        assert args[2] == ctx.task_model_override
        assert kwargs["model_role"] == role != "main"
        assert kwargs["model_account_override"] == pin == "account-a"
        assert kwargs["processing_preference"] == "economy"
        raise SendReached()

    monkeypatch.setattr(loop, "call_llm_with_retry", send)
    with pytest.raises(SendReached):
        loop.run_llm_loop(**_loop_kwargs(tmp_path, registry, []))
    assert len(calls) == 1
