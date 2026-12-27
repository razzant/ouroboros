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
