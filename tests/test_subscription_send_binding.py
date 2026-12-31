"""Runtime account and window selection using only inert subscription routes."""

from types import SimpleNamespace

import pytest

from ouroboros import route_choice
from ouroboros.llm_attempt import ConnectionUnavailable
from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY, task_model_binding


CODEX = "claudexor::codex=toy"
CLAUDE = "claudexor::claude=toy"
ROLE = "subagent:leaf"
TASK = {"model_role": ROLE, "task_metadata": {
    "configured_subagent": {"selected_subagent_id": "leaf", "route": {"kind": "agent_session"}},
    "parent_cognitive_route": {"schema": 2, "model": CODEX, "use_local_model": False, "effort": "high",
        "source_role": "main", "follows_role": "main", "chosen_by": "inherited",
        "credential_profile_id": "historical-account", "processing_preference": ""},
}}
SETTINGS = {"OUROBOROS_MODEL": CODEX, MODEL_ACCOUNTS_KEY: {"main": "live-account"}}


def _frozen(route: dict, cognition: dict | None = None) -> dict:
    """An explicitly assigned executor: its row, or the supervisor its parent froze, carries the pin."""
    metadata = {"configured_subagent": {"selected_subagent_id": "leaf", "route": route}}
    if cognition is not None:
        metadata["parent_cognitive_route"] = {**TASK["task_metadata"]["parent_cognitive_route"], **cognition}
    return {"model_role": ROLE, "task_metadata": metadata}


EXECUTORS = {
    "followed": (TASK, "live-account"),
    "frozen-row": (_frozen({"kind": "api_model", "target_id": CODEX, "credential_profile_id": "frozen-account"}),
                   "frozen-account"),
    "frozen-supervisor": (_frozen({"kind": "agent_session"}, {"follows_role": "", "chosen_by": "parent_switch",
                                                              "credential_profile_id": "frozen-account"}),
                          "frozen-account"),
}


@pytest.mark.parametrize(("model", "override", "expected"), [
    (CODEX, None, "live-account"),
    ("claudexor@default::codex=other", None, "live-account"),
    (CLAUDE, None, "account_pinned_on_another_source"),
    ("claudexor@other::codex=toy", None, "account_pinned_on_another_engine"),
    (CLAUDE, "", ""),
    (CLAUDE, "chosen-by-owner", "chosen-by-owner"),
])
@pytest.mark.parametrize("executor", list(EXECUTORS))
def test_supervisor_route_wrapup_and_reprepare(executor, model, override, expected):
    from ouroboros.failure_classification import replacement_account
    from ouroboros.model_wait import TaskModelWait, operation_wait_scope
    from ouroboros.task_pacing import wrapup_model_options

    task, account = EXECUTORS[executor]
    expected = account if expected == "live-account" else expected
    owner = SimpleNamespace(task_metadata=task["task_metadata"])
    call = SimpleNamespace(model_role=ROLE, active_model=model, active_use_local=False,
        tools=SimpleNamespace(_ctx=owner), accumulated_usage={}, round_idx=1, checked_account="previous-live")
    # This scope needs only the wait's existing override and role; no dispatch or status writes.
    waiter = object.__new__(TaskModelWait)
    waiter.overrides = {} if override is None else {ROLE: {"model": model, "use_local": False, "model_account_override": override}}
    with route_choice.live_route_scope(read_only_settings=SETTINGS), operation_wait_scope(waiter):
        for resolve in (lambda: wrapup_model_options(call)["model_account_override"],
                        lambda: replacement_account(call, ROLE, "previous-live", (model, False))):
            if expected.startswith("account_pinned_on_another_"):
                with pytest.raises(ConnectionUnavailable) as refused:
                    resolve()
                assert refused.value.reason == expected
            else:
                assert resolve() == expected


@pytest.mark.parametrize("executor", list(EXECUTORS))
def test_supervisor_binding_is_the_account_passed_to_transport(tmp_path, monkeypatch, executor):
    from ouroboros.llm import LLMClient
    from ouroboros.llm_claudexor_inputs import RECIPIENT_TARGET_KEY, request_account
    from ouroboros.model_wait import task_model_wait_scope
    from ouroboros.provider_models import parse_claudexor_model
    from ouroboros.task_results import write_task_result
    from ouroboros.usage_accounting import UsageScope, usage_scope

    transport_accounts = []

    def resolve_target(_self, model):
        source, native = parse_claudexor_model(model)
        return {"provider": "claudexor", "usage_model": model, "source": source, "resolved_model": native}

    def receive(target, messages, *_args, **options):
        recipient = target[RECIPIENT_TARGET_KEY]  # whom ``bind_for_target`` would let an attached original go to
        transport_accounts.append((request_account(target, messages, options), recipient["account"]))
        return {"content": "toy"}, {}

    monkeypatch.setattr(LLMClient, "_resolve_remote_target", resolve_target)
    monkeypatch.setattr(LLMClient, "_chat_remote", lambda _self, *args, **kwargs: receive(*args, **kwargs))
    client = LLMClient()

    task, account = EXECUTORS[executor]

    def send(model):
        role, pin = task_model_binding(task, send_route=(model, False))
        return client.chat(messages=[{"role": "user", "content": "toy"}], model=model, model_role=role,
                           model_account_override=pin)

    write_task_result(tmp_path, "leaf", "running")
    with (route_choice.live_route_scope(read_only_settings=SETTINGS),
          usage_scope(UsageScope(drive_root=tmp_path, task_id="leaf", root_task_id="leaf")),
          task_model_wait_scope(task={**task, "id": "leaf"}, drive_root=tmp_path, event_queue=None, worker_slot_held=False)):
        _, usage = send(CODEX)
        assert usage["model_role_route"] == {"role": ROLE, "model": CODEX, "use_local": False,
                                              "credential_profile_id": account}
        with pytest.raises(ConnectionUnavailable) as refused:
            send(CLAUDE)
        assert refused.value.reason == "account_pinned_on_another_source"
    assert transport_accounts == [({"mode": "pin", "profileId": account}, account)]


def test_main_review_row_does_not_mix_live_generations_and_keeps_explicit_plane(monkeypatch):
    from ouroboros import reviewer_slot_config, provider_connections

    generations = iter((SETTINGS, {"OUROBOROS_MODEL": CLAUDE,
        "USE_LOCAL_MAIN": True, MODEL_ACCOUNTS_KEY: {"main": "other"}}))
    reads = []

    def read_once():
        doc = next(generations)
        reads.append(doc)
        return (doc, route_choice._project(doc)), ("fixture", None)

    monkeypatch.setattr(route_choice, "_route_view_reading", read_once)
    monkeypatch.setattr(provider_connections, "settings_snapshot", lambda: pytest.fail("unexpected settings snapshot"))
    live = reviewer_slot_config.main_review_row()
    explicit = reviewer_slot_config.main_review_row({"OUROBOROS_MODEL": CLAUDE, "USE_LOCAL_MAIN": True,
                                                     MODEL_ACCOUNTS_KEY: {"main": "explicit"}})
    assert (live.target_id, live.use_local, live.profile_id) == (CODEX, False, "live-account")
    assert (explicit.target_id, explicit.use_local, explicit.profile_id) == (CLAUDE, True, "explicit")
    assert reads == [SETTINGS]


def test_window_resolution_uses_same_subscription_source_as_pin():
    from ouroboros.capability_evidence import CapabilityEvidence
    from ouroboros.response_limits import resolve_role_window

    settings = {**SETTINGS, MODEL_CONTEXT_WINDOWS_KEY: {"main": 100000}}
    evidence = CapabilityEvidence(0, "unknown", "none", "toy")
    for model, expected in ((CLAUDE, 0), ("claudexor@default::codex=other", 100000)):
        sized, inherited = resolve_role_window(evidence, model=model, role="main", use_local=False, settings=settings)
        assert (sized.window_tokens, inherited) == (expected, None)


@pytest.mark.parametrize("model", [CLAUDE, "claudexor@other::codex=toy"])
@pytest.mark.parametrize("executor", list(EXECUTORS))
def test_non_send_readers_survive_incompatible_pins_while_sends_refuse(tmp_path, executor, model):
    from ouroboros import owner_wait, task_pacing, window_learning
    from ouroboros.model_slots import prepared_model_binding, task_model_role
    from ouroboros.model_wait import TaskModelWait, operation_wait_scope

    task, _account = EXECUTORS[executor]
    owner = SimpleNamespace(
        task_metadata=task["task_metadata"], active_model=model, active_use_local=False,
        active_effort="high", primary_route={"model": CODEX, "use_local": False, "role": ROLE},
        route_choice={"kind": "explicit", "source": "switch_model"}, context_fit_plan=None,
        model_wait_context=None, _deferred_resource_refusal="stale", _usable_main_capture="stale",
    )
    usage = {"resource_refusal": {"reason": "stale"}}
    logs = tmp_path / "logs"
    logs.mkdir()
    ctx = SimpleNamespace(
        model_role=ROLE, active_model=model, active_use_local=False, active_effort="high",
        tools=SimpleNamespace(_ctx=owner), accumulated_usage=usage, round_idx=1,
        task_id="t-sub", task_type="subagent", drive_logs=logs, event_queue=None,
        defer_resource_wait=None, context_fit_plan=None,
    )
    waiter = object.__new__(TaskModelWait)
    waiter.overrides = {}
    owner.model_wait_context = waiter
    with route_choice.live_route_scope(read_only_settings=SETTINGS), operation_wait_scope(waiter):
        assert task_model_role(task) == ROLE
        assert prepared_model_binding(task, send_route=(model, False)) == (ROLE, "")
        assert window_learning.sent_as(ctx, ctx.tools, None, prepared=True) == {
            "model_role": ROLE, "credential_profile_id": ""}
        priced = task_pacing.priced_wrapup_options(ctx)
        assert priced["model_role"] == ROLE and priced["model_account_override"] == ""
        fit_route, _effort = owner_wait._continuation_fit_route(
            owner, {"context_model_role": ROLE, "route": {
                "active_model": model, "active_use_local": False,
                "route_choice": {"kind": "explicit", "source": "switch_model"},
            }},
            [{"role": "user", "content": "hi"}], initial_effort="high")
        assert fit_route["model_role"] == ROLE and fit_route["credential_profile_id"] == ""
        # Strict sends still refuse; bind_send turns that into a recorded unsent failure with no crash.
        with pytest.raises(ConnectionUnavailable):
            window_learning.sent_as(ctx, ctx.tools, None)
        assert window_learning.bind_send(ctx, None) is None
        assert usage["_last_llm_error_kind"] == "provider_policy_refusal"
        assert usage["_last_llm_failure"]["provider_code"] == "connection_unavailable"
        assert "resource_refusal" not in usage and owner._deferred_resource_refusal is None


def test_same_route_binding_keeps_same_role_and_separates_cross_role_incompatible_pins():
    from ouroboros.lead_fact import accepted_return, lead_fact, same_route_binding
    from ouroboros.primary_route_observation import record_round_route_result

    settings = {
        "OUROBOROS_MODEL": CODEX,
        "OUROBOROS_MODEL_FALLBACKS": CODEX,
        MODEL_ACCOUNTS_KEY: {"main": "pin-main", "fallback": ["pin-fb"]},
    }
    assert same_route_binding((CLAUDE, False, None), "main", (CLAUDE, False, None), "main") is True
    assert same_route_binding((CLAUDE, False, None), "fallback:0", (CLAUDE, False, None), "main") is False

    owner = SimpleNamespace(
        task_metadata={}, active_model=CLAUDE, active_use_local=False,
        primary_route={"model": CLAUDE, "use_local": False, "role": "main"},
        route_choice={"kind": "explicit", "source": "fallback"}, _lead_role="fallback:0",
        _lead_return_from={"model": CLAUDE, "basis": "fallback", "role": "fallback:0"},
        _primary_view=((CLAUDE, False), SimpleNamespace(core_sha256="abc")),
        model_wait_context=None, event_queue=None,
    )
    ctx = SimpleNamespace(
        tools=SimpleNamespace(_ctx=owner), active_model=CLAUDE, active_use_local=False,
        round_idx=1, accumulated_usage={
            "llm_call_refs": [{"llm_call_id": "c1", "round": 1}],
            "_last_round_cache_usage": {"round": 1},
            "_last_llm_call_meta": {"llm_call_id": "c1", "round": 1},
        },
    )
    with route_choice.live_route_scope(read_only_settings=settings):
        # Cross-role None == None must NOT look like primary return or clear _primary_view / _lead_return_from.
        accepted_return(owner, CLAUDE, False, "fallback:0", (CLAUDE, False, None))
        assert owner._lead_return_from is not None
        record_round_route_result(ctx, "fallback:0", accepted=True)
        assert owner._primary_view is not None
        # Same-role Main whose own pin broke mid-flight clears _primary_view and does NOT falsely report departure.
        record_round_route_result(ctx, "main", accepted=True)
        assert owner._primary_view is None
        owner._lead_return_from = None
        owner.route_choice = {"kind": "following", "source": "main"}
        fact = lead_fact(owner, model=CLAUDE, use_local=False, role="main")
        assert "primary" not in fact and fact["basis"] == "main"


def test_safety_routes_skips_incompatible_fallback_while_keeping_safety_strict():
    from ouroboros.safety import _safety_routes

    settings = {
        "OUROBOROS_MODEL": CODEX,
        "OUROBOROS_MODEL_SAFETY": CODEX,
        "OUROBOROS_MODEL_FALLBACKS": CLAUDE,
        "USE_LOCAL_FALLBACK": False,
        MODEL_ACCOUNTS_KEY: {"safety": "safe-pin", "fallback": ["wrong-pin"]},
    }
    # Give fallback:0 a pin saved for Codex while fallback:0 runs on Claude: safety primary still runs.
    from ouroboros import model_slots
    real_opt = model_slots.model_role_option

    def fake_opt(key, role, **kwargs):
        if key == MODEL_ACCOUNTS_KEY and role == "fallback:0":
            raise ConnectionUnavailable(CLAUDE, "account_pinned_on_another_source")
        return real_opt(key, role, **kwargs)

    with route_choice.live_route_scope(read_only_settings=settings):
        routes = _safety_routes(CODEX, False)
        assert routes[0][:3] == (CODEX, False, "safety") and routes[0][3] == (CODEX, False, "safe-pin")
        # Direct safety mismatch still refuses strictly.
        with pytest.raises(ConnectionUnavailable) as refused:
            _safety_routes(CLAUDE, False)
        assert refused.value.reason == "account_pinned_on_another_source"
    # Even when fallback:0 raises ConnectionUnavailable, Safety keeps its own primary route.
    from unittest.mock import patch
    with route_choice.live_route_scope(read_only_settings=settings), patch.object(model_slots, "model_role_option", side_effect=fake_opt):
        routes = _safety_routes(CODEX, False)
        assert len(routes) == 1 and routes[0][:3] == (CODEX, False, "safety")


def test_begin_wait_preserves_route_projection_failure_without_reprojecting():
    from ouroboros import model_slots, model_wait

    calls = []
    real = model_slots.model_role_option

    def counting(key, role, **kwargs):
        calls.append((key, role, kwargs.get("model")))
        return real(key, role, **kwargs)

    @model_wait.model_waitable()
    def send(self, *, model, use_local=False, model_role="main", model_account_override=None, **_kw):
        raise AssertionError("provider must not be invoked when route_projection refuses")

    waiter = SimpleNamespace(overrides={}, closed=False, waits_allowed=True, control_reason=lambda **_kw: None)
    from unittest.mock import patch
    with (route_choice.live_route_scope(read_only_settings=SETTINGS),
          model_wait.operation_wait_scope(waiter),
          patch.object(model_slots, "model_role_option", side_effect=counting)):
        with pytest.raises(ConnectionUnavailable) as refused:
            send(object(), model=CLAUDE, use_local=False, model_role="main")
    assert refused.value.reason == "account_pinned_on_another_source"
    assert len(calls) == 1  # begin_wait did not call route_projection a second time


def test_continuation_retry_rechecks_inherited_pin_on_repeat():
    """A follows_role supervisor with explicit switch_model must not reuse stale Auto across Settings edits."""
    from ouroboros.failure_classification import PrimaryContinuationRetry
    from ouroboros.model_wait import ModelWaitInterrupted

    episode = SimpleNamespace(continuation_granted=True, probe_binding=(CODEX, False, "", ""))
    owner = SimpleNamespace(
        task_metadata=TASK["task_metadata"], active_model=CODEX, active_use_local=False,
        route_choice={"kind": "explicit", "source": "switch_model"}, context_fit_plan=None,
    )
    for moved_settings in (
        {"OUROBOROS_MODEL": CLAUDE, MODEL_ACCOUNTS_KEY: {"main": "claude-pin"}},
        {"OUROBOROS_MODEL": CODEX, MODEL_ACCOUNTS_KEY: {"main": "codex-pin-b"}},
    ):
        retry = PrimaryContinuationRetry(episode, owner, ROLE, (CODEX, False, ""))
        assert retry.attempt_account(CODEX, False, ROLE, "") == ""  # first send uses checked Auto
        with route_choice.live_route_scope(read_only_settings=moved_settings):
            with pytest.raises(ModelWaitInterrupted) as woken:
                retry.attempt_account(CODEX, False, ROLE, "")
            assert woken.value.control_reason == route_choice.ROUTE_MOVED_WAKE
            assert woken.value.released_continuation_episode is episode


def test_bind_send_wakes_route_moved_on_granted_continuation_or_following_move(tmp_path):
    """When Main moves to pinned Claude after a recovery probe or while followed, bind_send wakes ROUTE_MOVED_WAKE."""
    from ouroboros import window_learning
    from ouroboros.model_wait import ModelWaitInterrupted

    logs = tmp_path / "logs"
    logs.mkdir()
    moved = {"OUROBOROS_MODEL": CLAUDE, MODEL_ACCOUNTS_KEY: {"main": "claude-pin"}}
    # 1. Granted continuation on explicit switch_model Codex supervisor: revokes grant and wakes ROUTE_MOVED_WAKE.
    episode = SimpleNamespace(continuation_granted=True, probe_binding=(CODEX, False, "", ""))
    owner = SimpleNamespace(
        task_metadata=TASK["task_metadata"], active_model=CODEX, active_use_local=False,
        route_choice={"kind": "explicit", "source": "switch_model"}, context_fit_plan=None,
    )
    ctx = SimpleNamespace(
        model_role=ROLE, active_model=CODEX, active_use_local=False, tools=SimpleNamespace(_ctx=owner),
        accumulated_usage={}, round_idx=1, task_id="t-cont", task_type="subagent",
        drive_logs=logs, event_queue=None, defer_resource_wait=None, transport_continuation=episode,
    )
    with route_choice.live_route_scope(read_only_settings=moved):
        with pytest.raises(ModelWaitInterrupted) as woken:
            window_learning.bind_send(ctx, None)
        assert woken.value.control_reason == route_choice.ROUTE_MOVED_WAKE
        assert episode.continuation_granted is False
        assert "_last_llm_error_kind" not in ctx.accumulated_usage

    # 2. Following supervisor whose followed slot moved between round top and dispatch: wakes ROUTE_MOVED_WAKE.
    owner2 = SimpleNamespace(
        task_metadata=TASK["task_metadata"], active_model=CODEX, active_use_local=False,
        route_choice=route_choice.following("main"), context_fit_plan=None,
    )
    ctx2 = SimpleNamespace(
        model_role=ROLE, active_model=CODEX, active_use_local=False, tools=SimpleNamespace(_ctx=owner2),
        accumulated_usage={}, round_idx=1, task_id="t-fol", task_type="subagent",
        drive_logs=logs, event_queue=None, defer_resource_wait=None,
    )
    with route_choice.live_route_scope(read_only_settings=moved):
        with pytest.raises(ModelWaitInterrupted) as woken2:
            window_learning.bind_send(ctx2, None)
        assert woken2.value.control_reason == route_choice.ROUTE_MOVED_WAKE

    # 3. Following Main itself (deferred account=None) whose slot moved to pinned Claude: wakes ROUTE_MOVED_WAKE.
    owner3 = SimpleNamespace(
        task_metadata={}, active_model=CODEX, active_use_local=False,
        route_choice=route_choice.following("main"), context_fit_plan=None,
    )
    ctx3 = SimpleNamespace(
        model_role="main", active_model=CODEX, active_use_local=False, tools=SimpleNamespace(_ctx=owner3),
        accumulated_usage={}, round_idx=1, task_id="t-main-fol", task_type="task",
        drive_logs=logs, event_queue=None, defer_resource_wait=None,
    )
    with route_choice.live_route_scope(read_only_settings=moved):
        with pytest.raises(ModelWaitInterrupted) as woken3:
            window_learning.bind_send(ctx3, None)
        assert woken3.value.control_reason == route_choice.ROUTE_MOVED_WAKE

    # 4. Explicit Main (not following) stays strict refusal, never ROUTE_MOVED_WAKE.
    owner4 = SimpleNamespace(
        task_metadata={}, active_model=CODEX, active_use_local=False,
        route_choice=route_choice.explicit("switch_model"), context_fit_plan=None,
    )
    ctx4 = SimpleNamespace(
        model_role="main", active_model=CODEX, active_use_local=False, tools=SimpleNamespace(_ctx=owner4),
        accumulated_usage={}, round_idx=1, task_id="t-main-exp", task_type="task",
        drive_logs=logs, event_queue=None, defer_resource_wait=None,
    )
    with route_choice.live_route_scope(read_only_settings=moved):
        assert window_learning.bind_send(ctx4, None) == ("main", None)

    # 5. Late race between bind_send and route_projection: begin_wait wakes ROUTE_MOVED_WAKE for round calls only.
    from ouroboros import model_wait

    @model_wait.model_waitable()
    def send(self, *, model, use_local=False, model_role="main", model_account_override=None, **_kw):
        raise AssertionError("provider must not run when route_projection refuses")

    waiter = SimpleNamespace(overrides={}, closed=False, waits_allowed=True, control_reason=lambda **_kw: None, tool_context=owner3)
    moved_with_light = {**moved, "OUROBOROS_MODEL_LIGHT": CLAUDE, MODEL_ACCOUNTS_KEY: {"main": "claude-pin", "light": "claude-light-pin"}}
    with (route_choice.live_route_scope(read_only_settings=moved_with_light),
          model_wait.operation_wait_scope(waiter),
          model_wait.TaskModelWait.register_reprepare(waiter, "main", lambda kw: kw, owner_model_wake=True)):
        with pytest.raises(ModelWaitInterrupted) as woken_late:
            send(object(), model=CODEX, use_local=False, model_role="main")
        assert woken_late.value.control_reason == route_choice.ROUTE_MOVED_WAKE
        # A helper role without owner_model_wake keeps its strict ConnectionUnavailable refusal.
        with pytest.raises(ConnectionUnavailable) as helper_refused:
            send(object(), model=CODEX, use_local=False, model_role="light")
        assert helper_refused.value.reason == "account_pinned_on_another_source"


def test_post_projection_pin_mismatch_wakes_following_and_refuses_explicit_without_waiting():
    """If Settings moves after route_projection so send_account raises a subscription pin mismatch:
    - following Main with owner_model_wake wakes ROUTE_MOVED_WAKE even when deferral is active;
    - explicit Main re-raises ConnectionUnavailable without entering wait();
    - a genuine connection outage (not a pin mismatch) still enters deferral/wait normally."""
    from ouroboros import model_wait
    from ouroboros.llm_substitution import send_account
    from ouroboros.model_wait import ModelWaitInterrupted

    moved = {"OUROBOROS_MODEL": CLAUDE, MODEL_ACCOUNTS_KEY: {"main": "claude-pin"}}
    codex_target = {"provider": "claudexor", "usage_model": CODEX, "source": "codex", "resolved_model": "toy"}
    state = {"settings": SETTINGS}
    waited = []
    following_owner = SimpleNamespace(task_metadata={}, active_model=CODEX, active_use_local=False,
                                      route_choice=route_choice.following("main"), context_fit_plan=None)
    waiter = SimpleNamespace(
        overrides={}, closed=False, waits_allowed=True, control_reason=lambda **_kw: None,
        tool_context=following_owner, wait=lambda *a, **k: waited.append(a),
    )

    @model_wait.model_waitable()
    def send_live_move(self, *, model, use_local=False, model_role="main", model_account_override=None, **_kw):
        state["settings"] = moved
        send_account(codex_target, [], {"model_role": model_role, "model_account_override": model_account_override})
        raise AssertionError("send_account should have raised ConnectionUnavailable")

    def read_dynamic():
        doc = state["settings"]
        return (doc, route_choice._project(doc)), ("fixture", None)

    from unittest.mock import patch
    with patch.object(route_choice, "_route_view_reading", side_effect=read_dynamic):
        state["settings"] = SETTINGS
        with (model_wait.operation_wait_scope(waiter),
              model_wait.TaskModelWait.defer_resource_wait(waiter, "main", defer_allowed=True) as deferral,
              model_wait.TaskModelWait.register_reprepare(waiter, "main", lambda kw: kw, owner_model_wake=True)):
            with pytest.raises(ModelWaitInterrupted) as woken:
                send_live_move(object(), model=CODEX, use_local=False, model_role="main")
            assert woken.value.control_reason == route_choice.ROUTE_MOVED_WAKE
            assert not deferral._retained and not waited

        # 2. Explicit Main: re-raises ConnectionUnavailable directly, never defers or enters wait().
        explicit_owner = SimpleNamespace(task_metadata={}, active_model=CODEX, active_use_local=False,
                                         route_choice=route_choice.explicit("switch_model"), context_fit_plan=None)
        waiter.tool_context = explicit_owner
        state["settings"] = SETTINGS
        with (model_wait.operation_wait_scope(waiter),
              model_wait.TaskModelWait.register_reprepare(waiter, "main", lambda kw: kw, owner_model_wake=True)):
            with pytest.raises(ConnectionUnavailable) as refused:
                send_live_move(object(), model=CODEX, use_local=False, model_role="main")
            assert refused.value.reason == "account_pinned_on_another_source"
            assert not waited

        # 3. Genuine connection outage (not a pin mismatch) still enters deferral cleanly.
        @model_wait.model_waitable()
        def send_conn_down(self, *, model, use_local=False, model_role="main", model_account_override=None, **_kw):
            raise ConnectionUnavailable(model, "connection_disabled")

        state["settings"] = SETTINGS
        with (model_wait.operation_wait_scope(waiter),
              model_wait.TaskModelWait.defer_resource_wait(waiter, "main", defer_allowed=True) as deferral2,
              model_wait.TaskModelWait.register_reprepare(waiter, "main", lambda kw: kw, owner_model_wake=True)):
            with pytest.raises(ConnectionUnavailable) as down:
                send_conn_down(object(), model=CODEX, use_local=False, model_role="main")
            assert down.value.reason == "connection_disabled"
            assert deferral2._retained


def test_reprepare_following_supervisor_wakes_route_moved_when_main_moves_to_pinned_other_source():
    """After a wait resolves, repreparing a following supervisor whose followed slot moved to pinned Claude
    raises ModelWaitInterrupted(ROUTE_MOVED_WAKE) instead of escaping as ConnectionUnavailable."""
    from ouroboros import model_wait
    from ouroboros.failure_classification import replacement_account
    from ouroboros.model_wait import ModelWaitInterrupted

    moved = {"OUROBOROS_MODEL": CLAUDE, MODEL_ACCOUNTS_KEY: {"main": "claude-pin"}}
    owner = SimpleNamespace(
        task_metadata=TASK["task_metadata"], active_model=CODEX, active_use_local=False,
        route_choice=route_choice.following("main"), context_fit_plan=None,
    )
    call = SimpleNamespace(
        model_role=ROLE, active_model=CODEX, active_use_local=False,
        tools=SimpleNamespace(_ctx=owner), accumulated_usage={}, round_idx=1, checked_account="live-account",
    )
    waiter = object.__new__(model_wait.TaskModelWait)
    waiter.overrides, waiter.tool_context = {}, owner
    with (route_choice.live_route_scope(read_only_settings=moved),
          model_wait.operation_wait_scope(waiter),
          waiter.register_reprepare(ROLE, lambda kw: replacement_account(call, ROLE, "live-account", (CODEX, False)),
                                    owner_model_wake=True)):
        with pytest.raises(ModelWaitInterrupted) as woken:
            waiter.reprepare(ROLE, {"model": CODEX, "use_local": False, "model_role": ROLE})
        assert woken.value.control_reason == route_choice.ROUTE_MOVED_WAKE


def test_bind_send_uses_coherent_snapshot_across_rapid_aba_settings_flip(tmp_path, monkeypatch):
    """A rapid pinned-Claude -> Codex flip during bind_send must never record provider_policy_refusal on a following route."""
    from ouroboros import window_learning
    from ouroboros.model_wait import ModelWaitInterrupted

    logs = tmp_path / "logs"
    logs.mkdir()
    moved = {"OUROBOROS_MODEL": CLAUDE, MODEL_ACCOUNTS_KEY: {"main": "claude-pin"}}
    generations = iter((moved, SETTINGS))

    def read_once():
        doc = next(generations)
        return (doc, route_choice._project(doc)), ("fixture", None)

    monkeypatch.setattr(route_choice, "_route_view_reading", read_once)
    owner = SimpleNamespace(task_metadata={}, active_model=CODEX, active_use_local=False,
                            route_choice=route_choice.following("main"), context_fit_plan=None)
    ctx = SimpleNamespace(
        model_role="main", active_model=CODEX, active_use_local=False, tools=SimpleNamespace(_ctx=owner),
        accumulated_usage={}, round_idx=1, task_id="t-aba-flip", task_type="task",
        drive_logs=logs, event_queue=None, defer_resource_wait=None,
    )
    with pytest.raises(ModelWaitInterrupted) as woken:
        window_learning.bind_send(ctx, None)
    assert woken.value.control_reason == route_choice.ROUTE_MOVED_WAKE
    assert "_last_llm_error_kind" not in ctx.accumulated_usage


def test_post_projection_rapid_aba_reversal_still_wakes_route_moved():
    """R4-4: Following Main projects Codex A, Settings flips to pinned Claude B before send_account, then restores
    Codex A before begin_wait. send_account stamps _following_moved from its coherent read so begin_wait wakes
    ROUTE_MOVED_WAKE instead of raising ConnectionUnavailable."""
    from unittest.mock import patch
    from ouroboros import model_wait
    from ouroboros.llm_substitution import send_account
    from ouroboros.model_wait import ModelWaitInterrupted

    moved = {"OUROBOROS_MODEL": CLAUDE, MODEL_ACCOUNTS_KEY: {"main": "claude-pin"}}
    codex_target = {"provider": "claudexor", "usage_model": CODEX, "source": "codex", "resolved_model": "toy"}
    # Read 1 (route_projection): SETTINGS; Read 2 (send_account): moved (pinned Claude); Read 3 (begin_wait): SETTINGS again!
    generations = iter((SETTINGS, moved, SETTINGS))

    def read_once():
        doc = next(generations)
        return (doc, route_choice._project(doc)), ("fixture", None)

    @model_wait.model_waitable()
    def send_aba(self, *, model, use_local=False, model_role="main", model_account_override=None, **_kw):
        send_account(codex_target, [], {"model_role": model_role, "model_account_override": model_account_override})
        raise AssertionError("send_account should have raised ConnectionUnavailable")

    following_owner = SimpleNamespace(task_metadata={}, active_model=CODEX, active_use_local=False,
                                      route_choice=route_choice.following("main"), context_fit_plan=None)
    waiter = SimpleNamespace(overrides={}, closed=False, waits_allowed=True, control_reason=lambda **_kw: None,
                             tool_context=following_owner)
    with (patch.object(route_choice, "_route_view_reading", side_effect=read_once),
          model_wait.operation_wait_scope(waiter),
          model_wait.TaskModelWait.register_reprepare(waiter, "main", lambda kw: kw, owner_model_wake=True)):
        with pytest.raises(ModelWaitInterrupted) as woken:
            send_aba(object(), model=CODEX, use_local=False, model_role="main")
        assert woken.value.control_reason == route_choice.ROUTE_MOVED_WAKE


def test_model_role_option_and_prepared_binding_read_one_coherent_settings_generation(monkeypatch):
    """A concurrent save from remote Codex + remote-pin to owned Codex + owned-pin must never pair remote-pin with owned Codex."""
    from ouroboros import model_slots, primary_route_observation

    remote_codex = "claudexor@remote::codex=toy"
    gen1 = {"OUROBOROS_MODEL": remote_codex, MODEL_ACCOUNTS_KEY: {"main": "remote-pin"}}
    gen2 = {"OUROBOROS_MODEL": CODEX, MODEL_ACCOUNTS_KEY: {"main": "owned-pin"}}
    generations = iter((gen1, gen2))
    reads = []

    def read_once():
        doc = next(generations)
        reads.append(doc)
        return (doc, route_choice._project(doc)), ("fixture", None)

    monkeypatch.setattr(route_choice, "_route_view_reading", read_once)
    # Without an outer live_route_scope, model_role_option_with_owner reads gen1 coherently and refuses owned CODEX!
    with pytest.raises(ConnectionUnavailable) as refused:
        model_slots.model_role_option(MODEL_ACCOUNTS_KEY, "main", model=CODEX, use_local=False)
    assert refused.value.reason == "account_pinned_on_another_engine" and reads == [gen1]
    # Next coherent read sees gen2 and binds owned-pin cleanly.
    tool_ctx = SimpleNamespace(task_metadata={})
    assert primary_route_observation._prepared_binding(tool_ctx, CODEX, False, "main", None) == (CODEX, False, "owned-pin")
    assert reads == [gen1, gen2]


def test_priced_wrapup_options_handles_deferred_main_incompatible_pin():
    """Main acting on Claude with a Codex pin defers account resolution; priced_wrapup_options forces Auto for pricing.
    When compatible, priced_wrapup_options materializes the pin by value so a concurrent Settings move never refuses pricing."""
    from ouroboros.llm_substitution import send_account
    from ouroboros.task_pacing import priced_wrapup_options, wrapup_model_options

    owner = SimpleNamespace(task_metadata={}, context_fit_plan=None, model_turn_state=None)
    ctx = SimpleNamespace(model_role="main", active_model=CLAUDE, active_use_local=False,
                          tools=SimpleNamespace(_ctx=owner))
    claude_target = {"provider": "claudexor", "usage_model": CLAUDE, "source": "claude", "resolved_model": "toy"}
    codex_target = {"provider": "claudexor", "usage_model": CODEX, "source": "codex", "resolved_model": "toy"}
    with route_choice.live_route_scope(read_only_settings=SETTINGS):
        priced = priced_wrapup_options(ctx)
        assert priced["model_role"] == "main" and priced["model_account_override"] == ""
        assert send_account(claude_target, [], priced)[0] == {"mode": "auto"}
        # Actual forced send stays strict: wrapup_model_options keeps None -> send_account refuses!
        strict = wrapup_model_options(ctx)
        assert strict["model_account_override"] is None
        with pytest.raises(ConnectionUnavailable) as refused:
            send_account(claude_target, [], strict)
        assert refused.value.reason == "account_pinned_on_another_source"
        # Compatible Main also materializes by value so a later Settings move to Claude cannot break pricing.
        ctx_codex = SimpleNamespace(model_role="main", active_model=CODEX, active_use_local=False,
                                    tools=SimpleNamespace(_ctx=owner))
        priced_codex = priced_wrapup_options(ctx_codex)
        assert priced_codex["model_account_override"] == "live-account"
    moved = {"OUROBOROS_MODEL": CLAUDE, MODEL_ACCOUNTS_KEY: {"main": "claude-pin"}}
    with route_choice.live_route_scope(read_only_settings=moved):
        assert send_account(codex_target, [], priced_codex)[0] == {"mode": "pin", "profileId": "live-account"}


def test_continue_unknown_transport_uses_single_binding_read_preventing_aba_split(tmp_path, monkeypatch):
    """continue_unknown_transport must probe the exact account read in live (no second pre-probe read) and
    recheck coherently after the probe so an A->B->A sequence never authorizes A after probing B."""
    from ouroboros import loop_transport
    from ouroboros.loop_transport import TransportWaitEpisode

    gen_a = {"OUROBOROS_MODEL": CODEX, MODEL_ACCOUNTS_KEY: {"main": "pin-a"}}
    gen_b = {"OUROBOROS_MODEL": CODEX, MODEL_ACCOUNTS_KEY: {"main": "pin-b"}}
    # Pre-probe read sees pin-a; during probe, Settings changes to pin-b; revalidation sees pin-b != pin-a -> False.
    # If there were a split read between _acting_binding and the probe, the probe would see pin-b and revalidation
    # seeing gen_a would falsely return True!
    generations = iter((gen_a, gen_b, gen_a))
    reads, probed_accounts = [], []

    def read_once():
        doc = next(generations)
        reads.append(doc[MODEL_ACCOUNTS_KEY]["main"])
        return (doc, route_choice._project(doc)), ("fixture", None)

    def probe(_llm, model, **kwargs):
        probed_accounts.append(kwargs.get("account_override"))
        return {"kind": "upstream_catalog", "credential_profile_id": kwargs.get("account_override") or "pin-a"}

    monkeypatch.setattr(route_choice, "_route_view_reading", read_once)
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", probe)
    episode = TransportWaitEpisode()
    owner = SimpleNamespace(model_role="main", task_metadata={}, active_use_local=False, context_fit_plan=None,
                            drive_root=tmp_path, task_id="t-aba")
    tools = SimpleNamespace(_ctx=owner)
    prev = {"model": CODEX, "model_role": "main", "requested_profile": "pin-a", "route": {"source": "codex"}}
    assert loop_transport.continue_unknown_transport(
        episode, llm=object(), tools=tools, messages=[], accumulated_usage={"_pending_transport_outcome": prev},
        drive_logs=tmp_path, task_id="t-aba", model=CODEX, emit_progress=lambda *_a, **_k: None, use_local=False) is False
    # Exactly 2 coherent reads (pre-probe + post-probe), and probe used pre-probe pin-a (never split-read pin-b).
    assert probed_accounts == ["pin-a"]
    assert reads == ["pin-a", "pin-b"]


def test_incompatible_settings_pin_never_turns_into_auto_on_retry_or_acting_account():
    """R6-P1-1: Unresolved incompatible Settings pins stay None in replacement_account/acting_account/settings_pin,
    never coercing to empty-string Auto and bypassing strict account_pinned_on_another_source/engine refusals."""
    from ouroboros import failure_classification, llm_route_options
    from ouroboros.llm_attempt import ConnectionUnavailable

    assert llm_route_options.settings_pin(None, (CODEX, False, "")) is None
    initial = llm_route_options.settings_pin("pin-a", (CODEX, False, "pin-a"))
    owner = SimpleNamespace(task_metadata={}, route_choice=route_choice.explicit("switch_model"),
                            active_model=CODEX, active_use_local=False)
    call = SimpleNamespace(tools=SimpleNamespace(_ctx=owner), checked_account=initial,
                           active_model=CODEX, active_use_local=False, accumulated_usage={}, round_idx=1)

    for bad_settings, expected_reason in (
        ({"OUROBOROS_MODEL": CLAUDE, MODEL_ACCOUNTS_KEY: {"main": "claude-pin"}}, "account_pinned_on_another_source"),
        ({"OUROBOROS_MODEL": "claudexor@other::codex=exact-model", MODEL_ACCOUNTS_KEY: {"main": "other-pin"}},
         "account_pinned_on_another_engine"),
    ):
        call.checked_account = initial
        with route_choice.live_route_scope(read_only_settings=bad_settings):
            retry_pin = failure_classification.replacement_account(call, "main", initial, route=(CODEX, False))
            assert retry_pin is None and call.checked_account is None
            acting_pin = failure_classification.acting_account(call, CODEX, False, "main", None)
            assert acting_pin is None
            with pytest.raises(ConnectionUnavailable) as exc:
                llm_route_options.send_account_pin("main", CODEX, retry_pin)
            assert exc.value.reason == expected_reason


def test_lost_answer_recovery_drops_evidence_on_mid_probe_same_source_native_model_move(tmp_path, monkeypatch):
    """R6-P1-3: A followed native-model change keeping the same source and pin drops recovery evidence during
    continue_unknown_transport and revokes any already-granted continuation before dispatch (with positive controls)."""
    from datetime import datetime, timezone
    import json
    import time
    from ouroboros import failure_classification, llm_claudexor, loop_transport, window_learning
    from ouroboros.model_wait import ModelWaitInterrupted

    newer = "claudexor::codex=newer-model"
    monkeypatch.setenv("OUROBOROS_MODEL", CODEX)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "pin-b"}))
    previous = {"physical_attempt_id": "lost-1", "model": CODEX, "model_role": "main",
                "requested_profile": "pin-b", "route": {"credentialProfileId": "pin-b", "accountFingerprint": "fp-b"}}

    def make_catalog(move_model: bool):
        def _catalog(source, profile, **_kw):
            assert (source, profile) == ("codex", "pin-b")
            if move_model:
                monkeypatch.setenv("OUROBOROS_MODEL", newer)
            return {"source": source, "credentialProfileId": profile, "accountFingerprint": "fp-b",
                    "provenance": "provider_http", "observedAt": datetime.now(timezone.utc).isoformat(),
                    "models": [{"id": "toy"}]}
        return _catalog

    # Positive control: unchanged Settings -> continue_unknown_transport grants continuation, and both bind_send and
    # continuation_send_options succeed with the real probe binding layout.
    monkeypatch.setattr(llm_claudexor, "model_catalog", make_catalog(move_model=False))
    owner = SimpleNamespace(task_id="t-move", task_metadata={}, model_role="main", active_model=CODEX,
                            active_use_local=False, route_choice=route_choice.following("main"), context_fit_plan=None)
    ep_ok = loop_transport.TransportWaitEpisode(
        wait_cause="provider_outcome_unknown", outcome_custody=previous, started_at=time.time() - 1)
    msgs_ok, usage_ok = [], {"_pending_transport_outcome": dict(previous)}
    assert loop_transport.continue_unknown_transport(
        ep_ok, llm=object(), tools=SimpleNamespace(_ctx=owner), messages=msgs_ok, accumulated_usage=usage_ok,
        drive_logs=tmp_path, task_id="t-move", model=CODEX, use_local=False, emit_progress=lambda *_a, **_k: None,
    ) is True
    assert ep_ok.continuation_granted is True and ep_ok.probe_binding
    real_probe = ep_ok.probe_binding
    call_ok = SimpleNamespace(model_role="main", active_model=CODEX, active_use_local=False,
                              tools=SimpleNamespace(_ctx=owner), accumulated_usage={}, round_idx=1,
                              task_id="t-move", task_type="task", drive_logs=tmp_path, event_queue=None,
                              defer_resource_wait=None, transport_continuation=SimpleNamespace(
                                  continuation_granted=True, probe_binding=real_probe))
    assert window_learning.bind_send(call_ok, None) == ("main", None)
    opts_ok = failure_classification.continuation_send_options(call_ok, "main", None, ordinary=True)
    assert opts_ok["model_account_override"] == "pin-b"

    # Negative case 1: mid-probe move to newer-model (same source and pin) drops evidence and keeps pending outcome.
    monkeypatch.setattr(llm_claudexor, "model_catalog", make_catalog(move_model=True))
    episode = loop_transport.TransportWaitEpisode(
        wait_cause="provider_outcome_unknown", outcome_custody=previous, started_at=time.time() - 1)
    messages, usage = [], {"_pending_transport_outcome": dict(previous)}
    granted = loop_transport.continue_unknown_transport(
        episode, llm=object(), tools=SimpleNamespace(_ctx=owner), messages=messages, accumulated_usage=usage,
        drive_logs=tmp_path, task_id="t-move", model=CODEX, use_local=False, emit_progress=lambda *_a, **_k: None,
    )
    assert granted is False
    assert episode.continuation_granted is False
    assert "_pending_transport_outcome" in usage and not messages

    # Negative case 2: post-grant move to newer-model (same source and pin) revokes grant at both bind_send and options.
    for check in ("bind_send", "continuation_send_options"):
        ep = SimpleNamespace(continuation_granted=True, probe_binding=real_probe)
        call = SimpleNamespace(model_role="main", active_model=CODEX, active_use_local=False,
                               tools=SimpleNamespace(_ctx=owner), accumulated_usage={}, round_idx=1,
                               task_id="t-move", task_type="task", drive_logs=tmp_path, event_queue=None,
                               defer_resource_wait=None, transport_continuation=ep)
        with pytest.raises(ModelWaitInterrupted) as woken:
            if check == "bind_send":
                window_learning.bind_send(call, None)
            else:
                failure_classification.continuation_send_options(call, "main", None, ordinary=True)
        assert woken.value.control_reason == route_choice.ROUTE_MOVED_WAKE
        assert ep.continuation_granted is False


def test_strict_binding_callers_stay_allowlisted():
    """Every call or reference to strict binding/wrapup functions in ouroboros/ and supervisor/ must live in an
    allowlisted enclosing function (including aliased imports), so sizing/observation callers never inherit send refusals."""
    import ast
    import pathlib

    strict_names = {"task_model_binding", "route_binding", "wrapup_model_options"}
    allowed = {
        ("ouroboros/consolidator.py", "_light_dispatch_binding", "route_binding"),
        ("ouroboros/extension_routing.py", "_send", "route_binding"),
        ("ouroboros/failure_classification.py", "PrimaryContinuationRetry.attempt_account", "task_model_binding"),
        ("ouroboros/failure_classification.py", "replacement_account", "task_model_binding"),
        ("ouroboros/lead_fact.py", "named_route_binding", "task_model_binding"),
        ("ouroboros/llm_helper_window.py", "capture_vision_slot_options", "route_binding"),
        ("ouroboros/compatible_profiles.py", "task_binding_or_fallback", "task_model_binding"),
        ("ouroboros/gateway/state.py", "_media_recipients", "route_binding"),
        ("ouroboros/loop_forced_finalization.py", "_call_forced_model_once", "wrapup_model_options"),
        ("ouroboros/loop_transport.py", "_acting_binding", "task_model_binding"),
        ("ouroboros/main_context_authority.py", "bind_send", "route_binding"),
        ("ouroboros/mermaid_repair.py", "_ask", "task_model_binding"),
        ("ouroboros/model_slots.py", "kept_route_binding", "route_binding"),
        ("ouroboros/model_slots.py", "prepared_model_binding", "task_model_binding"),
        ("ouroboros/project_naming.py", "llm_project_name", "route_binding"),
        ("ouroboros/project_naming.py", "spawn_turn_namer", "route_binding"),
        ("ouroboros/safety.py", "_run_llm_check", "route_binding"),
        ("ouroboros/safety.py", "_safety_model_call", "route_binding"),
        ("ouroboros/safety.py", "_safety_routes", "route_binding"),
        ("ouroboros/supervisor_route.py", "_inherited_cognition", "task_model_binding"),
        ("ouroboros/task_pacing.py", "priced_wrapup_options", "wrapup_model_options"),
        ("ouroboros/task_pacing.py", "wrapup_model_options", "task_model_binding"),
        ("ouroboros/tools/control_models.py", "_subscription_switch_refusal", "task_model_binding"),
        ("ouroboros/tools/vision_media_recipient.py", "addressed_media_route", "route_binding"),
        ("ouroboros/tools/vision_media_recipient.py", "addressed_media_route", "task_model_binding"),
        ("ouroboros/tools/vision_media_recipient.py", "chosen_vision_recipient", "route_binding"),
        ("ouroboros/vision_routing.py", "_round_image_binding", "task_model_binding"),
        ("ouroboros/vision_routing.py", "image_route_key", "route_binding"),
        ("ouroboros/window_learning.py", "sent_as", "task_model_binding"),
    }
    root = pathlib.Path(__file__).resolve().parent.parent
    found = set()
    for base in ("ouroboros", "supervisor"):
        for path in sorted((root / base).rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            if not any(name in text for name in strict_names):
                continue
            rel = path.relative_to(root).as_posix()
            tree = ast.parse(text, filename=rel)
            module_aliases = {
                alias.asname or alias.name: alias.name
                for stmt in tree.body if isinstance(stmt, ast.ImportFrom)
                for alias in stmt.names if alias.name in strict_names
            }

            class _Visitor(ast.NodeVisitor):
                def __init__(self):
                    self.scope: list[str] = []
                    self.aliases: list[dict[str, str]] = [dict(module_aliases)]

                def _resolve(self, name: str) -> str:
                    for mapping in reversed(self.aliases):
                        if name in mapping:
                            return mapping[name]
                    return name

                def _record(self, canonical: str) -> None:
                    if canonical in strict_names:
                        found.add((rel, ".".join(self.scope) or "<module>", canonical))

                def visit_ImportFrom(self, node):
                    for alias in node.names:
                        if alias.name in strict_names:
                            self.aliases[-1][alias.asname or alias.name] = alias.name

                def visit_ClassDef(self, node):
                    self.scope.append(node.name)
                    self.aliases.append({})
                    self.generic_visit(node)
                    self.aliases.pop()
                    self.scope.pop()

                def _visit_fn(self, node):
                    self.scope.append(node.name)
                    self.aliases.append({})
                    self.generic_visit(node)
                    self.aliases.pop()
                    self.scope.pop()

                visit_FunctionDef = visit_AsyncFunctionDef = _visit_fn

                def visit_Call(self, node):
                    if isinstance(node.func, ast.Name):
                        self._record(self._resolve(node.func.id))
                    elif isinstance(node.func, ast.Attribute):
                        self._record(node.func.attr)
                    self.generic_visit(node)

                def visit_Name(self, node):
                    if isinstance(node.ctx, ast.Load):
                        self._record(self._resolve(node.id))

                def visit_Attribute(self, node):
                    if isinstance(node.ctx, ast.Load):
                        self._record(node.attr)
                    self.generic_visit(node)

            _Visitor().visit(tree)
    assert found == allowed, f"Unexpected: {sorted(found - allowed)}; Stale: {sorted(allowed - found)}"
