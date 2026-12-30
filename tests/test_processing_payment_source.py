"""Payment sources of role tiers at dispatch, on a waiting call and in a locked Settings save."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ouroboros import route_choice
from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as ROLES
from ouroboros.settings_integrity import read_settings_json_strict
from tests._api_provider_testing import transport  # noqa: F401 -- the API provider double
from tests._helper_owner_words_shared import _api_row, _settings
from tests._settings_http import isolated_settings as isolated_settings, settings_app

SUBSCRIPTION = "claudexor::codex=gpt-5.6-sol"
HOME, SAME_KEY, WORK_KEY = "openai::primary", "openai::second", "openai@work::work-model"
ROUTER = "openrouter::vendor/model"
MAIN, CHAIN = "OUROBOROS_MODEL", "OUROBOROS_MODEL_FALLBACKS"


@pytest.mark.parametrize("left,right,same", [
    (("vendor/model",), ("openrouter@default::other", False), True),
    ((HOME, False), (SAME_KEY, False), True),
    ((HOME, False), (WORK_KEY, False), False),
    ((HOME, False), (HOME, True), False),
    (("model (local)",), (SUBSCRIPTION, True), True),
    ((SUBSCRIPTION, False, "a"), ("claudexor::codex=", False, "b"), True),
    ((SUBSCRIPTION, False), ("claudexor::claude=other", False), False),
    ((SUBSCRIPTION, False), ("claudexor@studio::codex=other", False), False),
    (("claudexor::codex",), ("claudexor::codex",), False),
    (("openai@::bad",), ("openai@::bad",), False),
    (("", False), ("", False), False),
    ((), None, False),
])
def test_payment_source(left, right, same):
    from ouroboros.model_slots import tier_on_route
    from ouroboros.provider_models import same_payment_source

    assert same_payment_source(left, right) is same
    assert tier_on_route("fast", left, lambda: right) == ("fast" if same else "")
    for ordinary in ("standard", "economy"):
        assert tier_on_route(ordinary, left, right) == ordinary
        assert tier_on_route(ordinary, left, lambda: right, portable=False) == (ordinary if same else "")


@pytest.fixture
def sent_tier(transport, monkeypatch):  # noqa: F811
    """The native tier in the request one round of a work puts on the provider's wire, through the loop's dispatch."""
    from ouroboros import loop_llm_call, task_pacing
    from ouroboros.loop_model_call import _RoundModelCallContext, _call_round_model
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.registry import ToolRegistry

    root, client, sent = transport
    # Use the actor's configured connections. A one-off client key has no settings witness.
    monkeypatch.setattr(client, "_api_key_override", None)
    monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps(
        [{"kind": "openai", "name": "work", "label": "Work key", "api_key": "synthetic-work-key"}]))
    monkeypatch.setattr(loop_llm_call, "main_loop_wire_options", lambda name, **kwargs: {
        **task_pacing.main_loop_wire_options(name, **kwargs), "stream": False})
    (root / "logs").mkdir(exist_ok=True)

    def send(metadata, model, role="main"):
        write_task_result(root, "processing", "running", root_task_id="processing", _attempt=1)
        tools = ToolRegistry(repo_dir=root.parent, drive_root=root)
        tools._ctx.task_metadata, tools._ctx.active_model = metadata, model
        tools._ctx.task_contract = {"allowed_resources": {"web": False}}
        spent = {}
        message, _cost, _mode = _call_round_model(_RoundModelCallContext(
            llm=client, messages=[{"role": "system", "content": "Own SYSTEM"}, {"role": "user", "content": "go on"}],
            tools=tools, context_fit_plan=None, active_model=model, model_role=role, tool_schemas=[],
            active_effort="high", max_retries=1,
            drive_logs=root / "logs", task_id="processing", round_idx=1, event_queue=None, accumulated_usage=spent,
            task_type="task", active_use_local=False, active_context_mode="max", drive_root=root, attempt_cap=1))
        assert message is not None, spent
        assert message["content"] == "ok" and len(sent) == 1
        request = sent[0].get("payload", sent[0])
        return request.get("speed", request.get("service_tier"))

    return send


@pytest.mark.parametrize("tier,route,role,expected", [
    ("fast", SAME_KEY, "consciousness", "priority"),  # an empty Consciousness is set on Main's route, with its tier
    ("fast", ROUTER, "consciousness", None),  # which a wake moved to another connection leaves behind
    ("fast", WORK_KEY, "main", None),
    ("economy", ROUTER, "consciousness", "flex"),
])
def test_a_roles_own_fast_ends_where_its_call_leaves_the_roles_payment_source(sent_tier, monkeypatch, tier, route, role, expected):
    monkeypatch.setenv("OUROBOROS_MODEL", HOME)
    monkeypatch.setenv("OUROBOROS_MODEL_CONSCIOUSNESS", "")
    monkeypatch.setenv(ROLES, json.dumps({"main": tier}))
    assert sent_tier({}, route, role) == expected


def test_a_wake_sends_its_own_tier_even_when_following_main(sent_tier, monkeypatch):
    monkeypatch.setenv(MAIN, HOME)
    monkeypatch.setenv("OUROBOROS_MODEL_CONSCIOUSNESS", "")
    monkeypatch.setenv(ROLES, json.dumps({"main": "fast", "consciousness": "economy"}))
    assert sent_tier({}, SAME_KEY, "consciousness") == "flex"


def test_a_one_off_client_key_cannot_claim_the_operators_fast(transport, sent_tier, monkeypatch):  # noqa: F811
    monkeypatch.setenv(MAIN, ROUTER)
    monkeypatch.setenv(ROLES, json.dumps({"main": "fast"}))
    monkeypatch.setattr(transport[1], "_api_key_override", "fixture-one-off")
    assert sent_tier({}, ROUTER) is None


@pytest.mark.parametrize("role", ["main", "safety"])
@pytest.mark.parametrize("change", ["unchanged", "rotate", "one-off"])
def test_main_ultrafast_reaches_only_the_key_seen_at_preparation(
        transport, sent_tier, monkeypatch, role, change):  # noqa: F811
    from ouroboros import safety
    from ouroboros.model_slots import moved_send_processing_options
    from ouroboros.provider_connections import live_connection_account
    from tests._task_settings_helpers import save_role_choices

    root, client, sent = transport
    monkeypatch.delenv("OPENROUTER_API_KEY")
    (root / "settings.json").write_text("{}", encoding="utf-8")
    save_role_choices({}, main_ultrafast=True, **{MAIN: ROUTER, ROLES: {"main": "ultrafast"}, "OUROBOROS_MODEL_LIGHT": "",
                             "OUROBOROS_MODEL_SAFETY": "", "OPENROUTER_API_KEY": "fixture-original"})
    old = live_connection_account(ROUTER)
    assert old.startswith("api:openrouter#")
    chat = client.chat

    def after_preparation(**kwargs):
        assert kwargs["processing_preference"] == "ultrafast"
        assert kwargs["processing_connection"] == (old, "")
        if change == "rotate":
            # Switch off, change the key, then confirm Ultrafast anew before the old call leaves.
            save_role_choices({}, OPENROUTER_API_KEY="fixture-new", **{ROLES: {"main": "standard"}})
            save_role_choices({}, main_ultrafast=True, **{ROLES: {"main": "ultrafast"}})
            assert live_connection_account(ROUTER) not in ("", old)
            moved = moved_send_processing_options({}, "ultrafast", ROUTER, False, role,
                                                  previous=(ROUTER, False), connection=(old, ""))
            assert moved == {"processing_preference": ""}
        elif change == "one-off":
            monkeypatch.setattr(client, "_api_key_override", "fixture-one-off")
        return chat(**kwargs)

    monkeypatch.setattr(client, "chat", after_preparation)
    if role == "main":
        sent_tier({}, ROUTER)
    else:
        safety._safety_model_call(client=client, ctx=SimpleNamespace(drive_root=root, task_id="processing"),
            tool_name="fixture", light_model=ROUTER, use_local=False, call_type="safety_check",
            user_prompt="Fixture subject", system_prompt="Fixture checker", on_usage=lambda _: None, latch=False)
    [request] = sent
    assert request.get("service_tier") == ("ultrafast" if change == "unchanged" else None)
    assert "processing_connection" not in request


def test_fallback_tiers_use_the_row_and_its_real_primary_but_work_keeps_its_choice():
    from ouroboros.model_slots import send_processing_preference, moved_send_processing_options

    with route_choice.live_route_scope(read_only_settings={
            MAIN: SUBSCRIPTION, CHAIN: HOME, ROLES: '{"main":"fast","fallback":["economy","fast"]}'}):
        assert send_processing_preference({}, HOME, False, "fallback:0") == "economy"
        assert send_processing_preference({}, HOME, False, "fallback:1") == ""  # no such source
        assert send_processing_preference({}, SUBSCRIPTION, False, "fallback:2") == "fast"
        for tier in ("fast", "ultrafast"):
            work = {"processing": route_choice.processing_carrier("owner", tier, [SUBSCRIPTION, False])}
            assert send_processing_preference(work, HOME, False, "fallback:0") == "economy"
            assert moved_send_processing_options(work, tier, HOME, False, "main",
                                                 previous=(SUBSCRIPTION, False))["processing_preference"] == ""
            assert moved_send_processing_options(work, "economy", "claudexor::codex=other", False, "main",
                                                 previous=(HOME, False))["processing_preference"] == tier
            legacy = {"processing": route_choice.processing_carrier("owner", tier)}
            assert send_processing_preference(legacy, HOME, False, "fallback:0") == "economy"
            assert send_processing_preference(legacy, SUBSCRIPTION, False, "lead") == ""


@pytest.mark.parametrize("role", ["safety", "light", "vision", "consciousness", "deep_review"])
def test_a_service_role_keeps_its_own_tier_only_where_it_applies(role):
    from ouroboros.model_slots import MODEL_ROLE_SETTINGS, resolve_processing_preference

    settings = {MAIN: WORK_KEY, MODEL_ROLE_SETTINGS[role]: HOME}
    for tier in ("fast", "standard", "economy"):
        settings[ROLES] = {role: tier}
        assert resolve_processing_preference(role, settings=settings, model=SAME_KEY) == tier
        assert resolve_processing_preference(role, settings=settings, model=WORK_KEY) == ("" if tier == "fast" else tier)


def test_auto_search_uses_the_selected_primary_even_if_only_a_substitute_is_available(monkeypatch):
    from ouroboros import search_routes
    from ouroboros.model_slots import resolve_processing_preference

    view = {MAIN: WORK_KEY, ROLES: {"websearch": "fast"}}

    def resolve(*, settings, primary_only):
        assert settings is view and primary_only is True
        return {"primary": primary, "legs": [{"model": WORK_KEY}]}

    monkeypatch.setattr(search_routes, "resolve_web_search_route", resolve)
    for primary in (HOME, ""):
        assert resolve_processing_preference("websearch", settings=view, model=SAME_KEY) == ("fast" if primary else "")
        assert resolve_processing_preference("websearch", settings=view, model=WORK_KEY) == ""


def test_an_unproven_send_is_not_a_reader_and_a_switch_keeps_a_portable_tier():
    from ouroboros.model_slots import moved_send_processing_options, task_processing_preference

    assert task_processing_preference({}, route=(HOME, False), settings={"OUROBOROS_PROCESSING_PREFERENCE": "fast"}) == ""
    with route_choice.live_route_scope(read_only_settings={MAIN: HOME, ROLES: '{"main":"fast"}'}):
        assert task_processing_preference({}) == "fast"
        assert task_processing_preference({}, route=lambda: None) == ""
        for tier in ("fast", "economy", "standard"):
            assert moved_send_processing_options({}, tier, WORK_KEY, False, "main", previous=(HOME, False)) == {
                "processing_preference": "" if tier == "fast" else tier}


def test_a_concurrent_change_cannot_give_the_old_tier_a_new_source(monkeypatch):
    from ouroboros.model_slots import send_processing_preference

    reads = []

    def read():
        settings = {MAIN: HOME, ROLES: '{"main":"fast"}'} if not reads else {MAIN: WORK_KEY, ROLES: "{}"}
        reads.append(settings)
        return (settings, route_choice._project(settings)), (None, None)

    monkeypatch.setattr(route_choice, "_route_view_reading", read)
    assert send_processing_preference({}, WORK_KEY, False, "main") == ""
    assert len(reads) == 1


def test_the_chat_cannot_lend_its_revision_or_ultrafast_to_another_role(isolated_settings, monkeypatch):
    from ouroboros.model_slots import moved_send_processing_options, send_processing_options
    from ouroboros.provider_connections import live_processing_revision
    from tests._task_settings_helpers import save_role_choices

    for key in ("OPENAI_API_KEY", "OPENAI_API_SURFACE", "OUROBOROS_CONNECTIONS"):
        monkeypatch.delenv(key, raising=False)
    settings = {MAIN: WORK_KEY, ROLES: {"main": "ultrafast"}, "OPENAI_API_KEY": "fixture-home",
                "OUROBOROS_CONNECTIONS": [{"kind": "openai", "name": "work", "api_key": "fixture-work"}]}
    isolated_settings.write_text(json.dumps(settings), encoding="utf-8")
    save_role_choices({}, main_ultrafast=True)
    account, work = map(live_processing_revision, (HOME, WORK_KEY))
    assert account.startswith("api:") and work.startswith("api:") and account != work
    chat = {"processing": {"source": "room", "tier": "ultrafast", "route": [HOME, False, ""],
                           "connection": account}}
    for model, revision in ((HOME, account), (WORK_KEY, work)):
        assert send_processing_options(chat, model, False, "main") == {
            "processing_preference": "ultrafast", "processing_connection": (revision, "")}
    assert send_processing_options(chat, "openai@work::other", False, "main") == {"processing_preference": ""}
    assert moved_send_processing_options({}, "ultrafast", "openai@work::other", False, "main",
                                         previous=(WORK_KEY, False)) == {"processing_preference": ""}
    with route_choice.live_route_scope(read_only_settings=settings):
        # A projection with the same names has no witnessed Settings read for the role.
        assert send_processing_options(chat, WORK_KEY, False, "main") == {"processing_preference": ""}


@pytest.mark.parametrize("pin", ["", "chosen"], ids=["auto", "pinned"])
def test_remote_main_ultrafast_keeps_its_exact_model_pin_and_trusted_recipient(role_client, monkeypatch, pin):
    from ouroboros import remote_engines, remote_recipients
    from ouroboros.gateway.owner_effort import MAIN_BINDING_KEYS
    from ouroboros.model_slots import (MODEL_ACCOUNTS_KEY, moved_send_processing_options, processing_on_target,
                                       processing_tiers, resolve_processing_preference, send_processing_options)
    from ouroboros.remote_placement import processing_recipient
    from tests._remote_recipient_fixtures import (
        ENGINE, FOLLOWERS, STORE, STORE_AGAIN, THERE, THERE_TOO, _grant, _settings as remote_settings, _who, _write,
    )

    url = "/api/owner/safety-model"
    rows = {ROLES: {"main": "ultrafast"}, MODEL_ACCOUNTS_KEY: {"main": pin}}
    _write(remote_settings(THERE, grants=[_grant(scope) for scope in ("main", *FOLLOWERS)], **rows))

    def observed(engine, source, model, profile, *, settings):
        assert pin and (engine, source, model, profile) == (ENGINE, "nimbus", "nimbus-large", pin)
        return remote_recipients.engines(settings)[engine]["store"], "same-profile", "listed"

    def metadata(withheld):
        shown = role_client.get("/api/settings").json()["_meta"]
        assert shown["main_ultrafast_withheld"] is withheld
        assert "main" not in shown["role_fast_withheld"]
        return shown

    def choice(store, *, withheld=True):
        tokens = metadata(withheld)["tokens"]
        condition = {key: tokens[key] for key in MAIN_BINDING_KEYS}
        evidence = [store, "same-profile", "listed"] if pin else ["", ""]
        condition["ultrafast"] = json.dumps([THERE, False, pin, *evidence])
        return {"settings": {ROLES: {"main": "ultrafast"}}, "role_options": "main", "if_unchanged": condition}

    monkeypatch.setattr("ouroboros.gateway.engine_connections.observed_remote_main_pin", observed)
    # An old declaration and permission to send the conversation do not prove the price choice.
    assert send_processing_options({}, THERE, False, "main") == {"processing_preference": ""}
    saved = role_client.post(url, json=choice(STORE))
    assert saved.status_code == 200, saved.text
    assert role_client.post("/api/settings", json={"TOTAL_BUDGET": 321}).status_code == 200
    digest = processing_recipient(ENGINE)
    assert digest
    binding = ("remote:" + digest, "")
    for role in ("main", "safety"):
        assert send_processing_options({}, THERE, False, role) == {
            "processing_preference": "ultrafast", "processing_connection": binding}
        assert not send_processing_options({}, THERE_TOO, False, role)["processing_preference"]
        assert not send_processing_options({}, THERE, False, role, account="other")["processing_preference"]
        assert not resolve_processing_preference(role, model=THERE, use_local=False,
                                                 options={"model_account_override": "" if pin else "chosen"})
    target = {"provider": "claudexor", "connection": ENGINE}
    assert processing_on_target(target, "ultrafast", binding, host_target=target) == "ultrafast"
    assert target["_processing_recipient"] == digest  # checked against the gateway before upload
    # A different effective view of the same file cannot borrow its confirmation.
    assert processing_tiers(remote_settings(THERE, **rows))["main"] == "ultrafast"
    assert processing_tiers(remote_settings(THERE, trust=STORE_AGAIN, **rows))["main"] == ""

    stale = choice(STORE, withheld=False)
    trust = remote_engines.TRUST_KEY
    replacement = {trust: remote_settings(THERE, trust=STORE_AGAIN)[trust]}
    monkeypatch.setattr(remote_engines, "published", lambda name: _who(store=STORE_AGAIN) if name == ENGINE else None)
    preview = role_client.post("/api/settings", json=replacement)
    assert preview.status_code == 409 and preview.json()["code"] == remote_recipients.UNCONFIRMED, preview.text
    view = preview.json()["recipients"]
    replacement["recipient_confirmation"] = {"fingerprint": view["fingerprint"], "checker": "send"}
    mixed = role_client.post("/api/settings", json={**replacement, "if_unchanged": stale["if_unchanged"]})
    assert mixed.status_code == 409 and mixed.json()["code"] == "settings_changed_elsewhere", mixed.text
    assert mixed.json()["saved"] is False and processing_recipient(ENGINE) == digest
    moved = role_client.post("/api/settings", json=replacement)
    assert moved.status_code == 200, moved.text
    current = processing_recipient(ENGINE)
    assert current and current != digest
    for role in ("main", "safety"):
        assert send_processing_options({}, THERE, False, role) == {"processing_preference": ""}
    assert role_client.post(url, json=stale).status_code == 409
    if pin:
        assert role_client.post(url, json=choice(STORE)).status_code == 409  # fresh tokens, stale catalog
    renewed = role_client.post(url, json=choice(STORE_AGAIN))
    assert renewed.status_code == 200, renewed.text
    metadata(False)
    assert send_processing_options({}, THERE, False, "main") == {
        "processing_preference": "ultrafast", "processing_connection": ("remote:" + current, "")}
    assert moved_send_processing_options({}, "ultrafast", THERE, False, "main",
                                         connection=binding) == {"processing_preference": ""}
    engines = remote_engines.ENGINE_CONNECTIONS_KEY
    disabled = role_client.post("/api/settings", json={engines: remote_settings(THERE, enabled=False)[engines]})
    assert disabled.status_code == 200, disabled.text
    metadata(True)
    assert send_processing_options({}, THERE, False, "main") == {"processing_preference": ""}
    _write(remote_settings(THERE, trust=STORE_AGAIN, **rows))
    assert send_processing_options({}, THERE, False, "main") == {"processing_preference": ""}
    _write(remote_settings(THERE, trust=None, **rows))
    metadata(True)
    assert send_processing_options({}, THERE, False, "main") == {"processing_preference": ""}


def test_wait_switch_checks_a_proven_revision_on_return_without_new_wire_options(monkeypatch):
    from ouroboros import provider_connections
    from ouroboros.model_slots import WaitTier, moved_send_processing_options, processing_on_target

    raw, replacement = ("api:openai#" + letter * 32 for letter in "ab")
    old, new = map(provider_connections.processing_revision, (raw, replacement))
    failure = SimpleNamespace(physical_attempt_capture=SimpleNamespace(connection_revision=raw))
    values = dict(model=HOME, use_local=False, processing_preference="fast", processing_connection=None)
    assert not WaitTier(values).on(values, passive=True)["processing_preference"]
    # A health revision identifies a single payer on OpenRouter. OpenAI also needs the SDK account.
    router = {**values, "model": ROUTER}
    account = "api:openrouter#" + "a" * 32
    refused = SimpleNamespace(physical_attempt_capture=SimpleNamespace(connection_revision=account))
    monkeypatch.setattr(provider_connections, "live_connection_account", lambda model: account if model == ROUTER else raw)
    assert WaitTier(router).refused(refused).on(router)["processing_preference"] == "fast"
    assert not WaitTier(values).refused(failure).on(values)["processing_preference"]
    failure.physical_attempt_capture.physical_context = SimpleNamespace(processing_account=old)
    captured = WaitTier(values).refused(failure)
    away = captured.on({**values, "model": WORK_KEY})
    assert away.keys() == values.keys() and type(away["processing_preference"]) is str
    assert away["processing_preference"] == ""
    back = captured.on({**away, "model": SAME_KEY})
    assert back["processing_preference"] == "fast"
    assert moved_send_processing_options({}, "fast", SAME_KEY, False, "main", previous=(WORK_KEY, False),
                                         connection=back["processing_connection"]) == {
        "processing_preference": "fast", "processing_connection": (old, "")}
    assert processing_on_target({"dispatch_account": replacement}, "fast", back["processing_connection"]) == ""
    assert processing_on_target({"dispatch_account": replacement}, "fast", (old, "fast")) == ""
    assert processing_on_target({"dispatch_account": replacement}, "fast", (old, "economy")) == "economy"
    monkeypatch.setattr(provider_connections, "live_connection_account", lambda _: replacement)
    assert captured.on(values)["processing_preference"] == ""
    assert not captured.on(values, passive=True)["processing_preference"]  # a bare echo of the refused Fast
    assert not captured.on({**values, "model": SAME_KEY}, passive=True)["processing_preference"]
    fresh = {**values, "processing_connection": (new, "")}
    assert captured.on(fresh, passive=True) == fresh
    assert not captured.on(fresh)["processing_preference"]  # an explicit Switch keeps its original choice
    monkeypatch.setattr(provider_connections, "live_connection_account", lambda _: "")
    assert not captured.on(fresh, passive=True)["processing_preference"]


def test_passive_retry_keeps_ultrafast_on_its_exact_destination(monkeypatch):
    from ouroboros import provider_connections
    from ouroboros.model_slots import WaitTier

    original = dict(model=SUBSCRIPTION, use_local=False, model_account_override="one", processing_preference="ultrafast")
    held = WaitTier(original)
    assert held.on(original, passive=True) == original
    for changed in ({"model_account_override": "two"}, {"model_account_override": ""},
                    {"model": "claudexor::codex=other"}, {"use_local": True}):
        assert not held.on({**original, **changed}, passive=True)["processing_preference"]
    raw, replacement = ("api:openai#" + letter * 32 for letter in "ab")
    old, new = map(provider_connections.processing_revision, (raw, replacement))
    original = dict(model=HOME, use_local=False, processing_preference="ultrafast", processing_connection=(old, ""))
    monkeypatch.setattr(provider_connections, "live_connection_account", lambda _: replacement)
    retry = WaitTier(original).on({**original, "processing_connection": (new, "")}, passive=True)
    assert not retry["processing_preference"]


@pytest.mark.parametrize("reselected", [False, True])
def test_followed_role_retries_a_rotated_key_with_only_its_new_fast(
        fast_editor, isolated_settings, reselected):
    from queue import Queue
    from ouroboros import model_wait, provider_connections
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_routing import resolve_target
    from ouroboros.model_slots import WaitTier, processing_on_target, resolve_processing_preference
    from ouroboros.task_results import write_task_result
    from tests._task_settings_helpers import save_role_choices

    root = isolated_settings.parent
    write_task_result(root, "retry", "running", root_task_id="retry", _attempt=1)
    choice = {"light": (HOME, False)}
    old = save_role_choices(choice)["light"][-1]
    args = dict(model=HOME, model_role="light", use_local=False)
    args["processing_preference"] = resolve_processing_preference("light", model=HOME, use_local=False, options=args)
    assert args["processing_connection"] == (old, "")
    error = ConnectionUnavailable("openai", "disabled")
    error.physical_attempt_capture = SimpleNamespace(connection_revision=provider_connections.live_connection_account(HOME))
    captured = WaitTier(args).refused(error)
    # The repair lands before wait entry. The refused attempt identifies the old key.
    save_role_choices(choice if reselected else {}, OPENAI_API_KEY="synthetic-replacement")
    new = provider_connections.live_processing_revision(HOME)
    assert new.startswith("api:") and new != old
    polls = iter([None] * 10)
    with model_wait.task_model_wait_scope(task={"id": "retry"}, drive_root=root, event_queue=Queue(),
            worker_slot_held=False, owner_control=lambda: next(polls, "cancelled")) as waiter:
        resumed = captured.on(waiter.wait(None, error, args), passive=True)
    assert resumed["processing_connection"] == ((new, "") if reselected else None)
    tier = processing_on_target(resolve_target(HOME), resumed["processing_preference"], resumed["processing_connection"])
    assert tier == ("fast" if reselected else "")


@pytest.mark.parametrize("family", ["reviewer", "subagent"])
def test_a_saved_model_switch_keeps_an_unconfirmed_fast_declared_and_inactive(family):
    """Nobody confirmed this Fast on a payer. A model-only edit neither starts it anywhere, nor confirms it, nor turns
    the row into one with no tier of its own, which would inherit the installation's."""
    from ouroboros.model_slots import apply_model_role_override
    from ouroboros.remote_placement import AGENT_FAST
    from ouroboros.reviewer_slot_config import review_pool_rows
    from ouroboros.subagent_runtime import select_subagent_snapshot
    from ouroboros.supervisor_route import actor_processing

    row = {**_api_row("critic", SUBSCRIPTION), "review_eligible": True}
    inherits = {**_settings(row), "OUROBOROS_PROCESSING_PREFERENCE": "economy"}
    assert [seat.processing_preference for seat in review_pool_rows(inherits)] == ["economy"]  # what an unset row runs at

    saved = {**inherits, **_settings({**row, "processing_preference": "fast"})}
    for model in ("claudexor::codex=other", ROUTER, "claudexor::claude=opus", SUBSCRIPTION):  # away and back
        saved = apply_model_role_override(saved, role=f"{family}:critic", model=model,
                                          credential_profile_id="", use_local=False)
        [kept] = json.loads(saved["OUROBOROS_SUBAGENTS"])["items"]
        assert (kept["route"]["target_id"], kept["processing_preference"]) == (model, "fast")
        assert AGENT_FAST not in saved
        assert [(seat.target_id, seat.processing_preference) for seat in review_pool_rows(saved)] == [(model, "")]
        snapshot, _ = select_subagent_snapshot(saved, subagent_id="critic")
        assert "processing_chosen_on" not in snapshot and actor_processing(snapshot, (model, False)) == ""


@pytest.fixture
def role_client(isolated_settings, monkeypatch):
    """Both Settings doors with the actual locked writer and the Settings page's conditions."""
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from ouroboros.gateway import safety_settings, settings
    from ouroboros.model_slots import MODEL_ROLE_OPTION_KEYS
    from ouroboros.settings_integrity import PROJECTED_PROPOSALS_ENV, PROJECTED_SETTINGS_ENV

    for key in (*MODEL_ROLE_OPTION_KEYS, MAIN, CHAIN, "USE_LOCAL_MAIN", "USE_LOCAL_FALLBACK",
                "OPENAI_API_KEY", "OPENAI_API_SURFACE", "OUROBOROS_CONNECTIONS",
                "OPENAI_PROJECT_ID", "OPENAI_ORG_ID", "OPENAI_CUSTOM_HEADERS",
                "OUROBOROS_WEBSEARCH_MODEL", "OUROBOROS_WEBSEARCH_BACKEND",
                PROJECTED_PROPOSALS_ENV, PROJECTED_SETTINGS_ENV, "OUROBOROS_PROCESSING_PREFERENCE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(isolated_settings.parent))
    monkeypatch.setattr("ouroboros.pricing.spend_coverage", lambda *_a, **_k: ([], []))
    app = settings_app(monkeypatch, isolated_settings)
    app.state.bind_host = "127.0.0.1"
    app.routes.extend([Route("/api/settings", settings.api_settings_get, methods=["GET"]),
                       Route("/api/owner/safety-model", safety_settings.api_owner_safety_model, methods=["POST"])])
    return TestClient(app, headers={"X-Ouroboros-Surface": "app", "X-Ouroboros-Actor": "owner"})


def test_confirmed_main_fast_is_invisible_to_the_older_fallback_reader(role_client, isolated_settings):
    from ouroboros import config
    from ouroboros.gateway.owner_effort import MAIN_BINDING_KEYS
    from ouroboros.model_slots import normalize_model_role_options, send_processing_preference

    isolated_settings.write_text(json.dumps({
        MAIN: SUBSCRIPTION, CHAIN: f"{HOME}, {SAME_KEY}", "OPENAI_API_KEY": "synthetic",
        "OUROBOROS_MODEL_SAFETY": SUBSCRIPTION, ROLES: {"fallback": ["", "economy"]},
        "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full", "TOTAL_BUDGET": 20,
    }), encoding="utf-8")
    tokens = role_client.get("/api/settings").json()["_meta"]["tokens"]
    body = {"settings": {ROLES: {"main": "fast"}}, "role_options": "main", "role_fast": "main",
            "if_unchanged": {key: tokens[key] for key in MAIN_BINDING_KEYS}}
    response = role_client.post("/api/owner/safety-model", json=body)
    assert response.status_code == 200, response.text
    disk = json.loads(isolated_settings.read_bytes())
    # 7.14.8 uses this same map parser and takes Main verbatim on a blank fallback.
    old, _ = normalize_model_role_options(ROLES, disk[ROLES])
    assert [tier or old["main"] for tier in old["fallback"]] == ["", "economy"]
    assert disk["_role_acceleration"] == {"main": "fast"}
    assert config.serialize_settings(disk).encode() == isolated_settings.read_bytes()
    shown = role_client.get("/api/settings").json()
    assert "_role_acceleration" not in shown and "_role_acceleration" not in shown["_meta"]["tokens"]
    assert json.loads(shown[ROLES]) == {"main": "fast", "fallback": ["", "economy"]}
    assert shown["_meta"]["role_fast_withheld"] == [] and shown["_meta"]["role_tiers_saved"]
    assert send_processing_preference({}, HOME, False, "fallback:0") == ""
    assert send_processing_preference({}, SAME_KEY, False, "fallback:1") == "economy"
    assert send_processing_preference({}, SUBSCRIPTION, False, "main") == "fast"

    # An old Settings save normalizes null to Default even if it keeps the unknown companion.
    disk[ROLES] = json.dumps(old)
    isolated_settings.write_text(json.dumps(disk), encoding="utf-8")
    assert send_processing_preference({}, SUBSCRIPTION, False, "main") == ""
    assert json.loads(config.load_settings(migrate=True, strict=True)[ROLES]) == old
    boot = json.loads(isolated_settings.read_bytes())
    assert boot[ROLES] == disk[ROLES] and boot["_role_acceleration"] == {"main": "fast"}
    assert send_processing_preference({}, SUBSCRIPTION, False, "main") == ""

    config.save_settings({**boot, "TOTAL_BUDGET": 30})
    saved = json.loads(isolated_settings.read_bytes())
    assert "_role_acceleration" not in saved and json.loads(saved[ROLES]) == old
    assert send_processing_preference({}, SUBSCRIPTION, False, "main") == ""


def test_cli_warns_when_a_saved_fast_row_has_no_confirmation(role_client, isolated_settings, monkeypatch, capsys):
    """The actual CLI payload and echoed save both warn. Only the change adds a System row."""
    from ouroboros import cli
    from ouroboros.model_slots import resolve_processing_preference
    from supervisor import message_bus, state

    isolated_settings.write_text(json.dumps({MAIN: SUBSCRIPTION, "OUROBOROS_MODEL_SAFETY": SUBSCRIPTION,
                                              "TOTAL_BUDGET": 20}), encoding="utf-8")
    rows = []
    monkeypatch.setattr(state, "load_state", lambda: {"owner_chat_id": 77})
    monkeypatch.setattr(message_bus, "send_with_budget", lambda *args, **kw: rows.append((args, kw)))
    monkeypatch.setattr("ouroboros.subagent_runtime.review_pool_save_warning", lambda _: "Another warning.")

    def request(method, path, body):
        response = role_client.request(method, path, json=body, headers={"X-Ouroboros-Surface": "api"})
        assert response.status_code == 200, response.text
        return response.json()

    monkeypatch.setattr(cli, "_client", lambda _: SimpleNamespace(request=request))
    for _ in range(2):
        assert cli.main(["settings", "set", ROLES, '{"main":"fast"}']) == 0
        answer = json.loads(capsys.readouterr().out)
        assert answer["status"] == "saved" and "Another warning." in answer["warnings"]
        [warning] = [line for line in answer["warnings"] if "Fast" in line]
        assert "inactive" in warning and "Settings → Models" in warning
    assert answer["no_changes"] is True
    [((chat, text), fields)] = rows
    assert chat == 77 and fields["system_type"] == "settings_changed" and warning in text
    assert warning in [part["template"] for part in fields["progress_meta"]["notice"]["parts"]]
    assert role_client.get("/api/settings").json()["_meta"]["role_fast_withheld"] == ["main"]
    assert not resolve_processing_preference("main", model=SUBSCRIPTION, use_local=False)
    for patch in ({"TOTAL_BUDGET": 21}, {ROLES: {"main": "standard"}}):
        assert request("POST", "/api/settings", patch)["warnings"] == ["Another warning."]


@pytest.fixture
def save_role(isolated_settings, monkeypatch, role_client):
    def save(initial, fields, keys, *, role="", fallback=False, launch=None, connection=""):
        if launch:
            monkeypatch.setenv(ROLES, json.dumps(launch))
        isolated_settings.write_text(json.dumps({MAIN: SUBSCRIPTION, "OUROBOROS_MODEL_SAFETY": SUBSCRIPTION,
                                                 "OPENAI_API_KEY": "synthetic-openai", "OPENROUTER_API_KEY": "synthetic-router",
                                                 "TOTAL_BUDGET": 20, **initial}), encoding="utf-8")
        meta = role_client.get("/api/settings").json()["_meta"]
        body = fields.copy() if fallback else {"settings": fields}
        body["if_unchanged"] = {key: meta["tokens"][key] for key in keys}
        if role:
            body["role_options"] = role

        def post():
            return role_client.post("/api/settings" if fallback else "/api/owner/safety-model", json=body)

        if connection:
            revision = next(row["revision"] for row in meta["connections"] if row["id"] == connection)
            body["if_unchanged"]["connection"] = revision[:-1] + ("1" if revision.endswith("0") else "0")
            original = isolated_settings.read_bytes()
            assert post().status_code == 409
            assert isolated_settings.read_bytes() == original
            body["if_unchanged"]["connection"] = revision
        response = post()
        assert response.status_code == 200, response.text
        landed = isolated_settings.read_bytes()
        assert post().status_code == 409  # the old window still names the previous route
        assert isolated_settings.read_bytes() == landed
        return read_settings_json_strict(isolated_settings)

    return save


@pytest.mark.parametrize("choose", [False, True])
def test_launch_choices_stay_separate_when_main_moves_and_vision_follows(save_role, choose):
    from ouroboros.model_slots import resolve_processing_preference
    from ouroboros.settings_launch_inputs import has_role_map_layer

    fields = {MAIN: HOME}
    if choose:
        fields[ROLES] = {"main": "fast"}
    saved = save_role({"OUROBOROS_MODEL_VISION": ""}, fields, [MAIN, "USE_LOCAL_MAIN", ROLES],
                      role="main" if choose else "", connection="openai" if choose else "",
                      launch={"main": "fast", "vision": "fast", "light": "economy"})
    assert has_role_map_layer(saved, ROLES)
    assert json.loads(saved[ROLES]) == {"main": "fast" if choose else "", "vision": ""}
    assert not resolve_processing_preference("main", model=HOME, use_local=False)


@pytest.mark.parametrize("chain,choose,expected", [
    (f"{HOME}, {SUBSCRIPTION}", False, ["fast", "fast"]),
    (f"{HOME}, {SUBSCRIPTION}", True, ["fast", "fast"]),
    (f"{ROUTER}, {HOME}", False, ["", "fast"]),
    (f"{ROUTER}, {HOME}", True, ["fast", "fast"]),
])
def test_two_fast_fallbacks_can_be_reordered_or_chosen_again(save_role, chain, choose, expected):
    from ouroboros.model_slots import MODEL_ROLE_OPTION_KEYS

    options = {"fallback": ["fast", "fast"]}
    fields = {CHAIN: chain, **({ROLES: options} if choose else {})}
    saved = save_role({CHAIN: f"{SUBSCRIPTION}, {HOME}", ROLES: options}, fields,
                      [CHAIN, "USE_LOCAL_FALLBACK", *MODEL_ROLE_OPTION_KEYS],
                      role="fallback" if choose else "", fallback=True,
                      connection="openrouter" if choose and chain.startswith(ROUTER) else "")
    assert json.loads(saved[ROLES]) == {"fallback": expected}


def test_fast_fallback_save_binds_the_other_key_even_when_its_mask_and_tier_stay_the_same(role_client, isolated_settings):
    from ouroboros.model_slots import MODEL_ROLE_OPTION_KEYS

    url = "/api/settings"
    tiers = {"fallback": ["fast", "fast"]}
    isolated_settings.write_text(json.dumps({MAIN: SUBSCRIPTION, "OUROBOROS_MODEL_SAFETY": SUBSCRIPTION,
        CHAIN: f"{SUBSCRIPTION}, {HOME}", ROLES: tiers, "OPENAI_API_KEY": "synthetic-old",
        "OPENROUTER_API_KEY": "synthetic-router", "TOTAL_BUDGET": 20}), encoding="utf-8")
    read = role_client.get(url).json()
    meta = read["_meta"]
    guards = {key: meta["tokens"][key] for key in (CHAIN, "USE_LOCAL_FALLBACK", *MODEL_ROLE_OPTION_KEYS)}
    revisions = {row["id"]: row["revision"] for row in meta["connections"] if row["id"] in ("openai", "openrouter")}
    body = {CHAIN: f"{ROUTER}, {HOME}", ROLES: tiers, "role_options": "fallback", "if_unchanged": guards}

    def refused():
        before = isolated_settings.read_bytes()
        reply = role_client.post(url, json=body)
        assert reply.status_code == 409 and reply.json()["code"] == "settings_changed_elsewhere", reply.text
        assert reply.json()["saved"] is False and isolated_settings.read_bytes() == before

    guards["connection"] = revisions["openai"]
    refused()  # A current revision for the old row cannot authorize the new one.
    guards["connection"] = revisions["openrouter"]
    # The key editor sends only the replacement key after the comparison GET.
    assert role_client.post(url, json={"OPENAI_API_KEY": "synthetic-new"}).status_code == 200
    fresh = role_client.get(url).json()
    assert fresh["OPENAI_API_KEY"] == read["OPENAI_API_KEY"]
    # The first save also issued the router's first durable revision.
    guards["connection"] = next(c["revision"] for c in fresh["_meta"]["connections"] if c["id"] == "openrouter")
    refused()  # the old chain alone must reject the replacement of its other connection
    guards[CHAIN] = fresh["_meta"]["tokens"][CHAIN]
    reply = role_client.post(url, json=body)
    assert reply.status_code == 200, reply.text
    saved = read_settings_json_strict(isolated_settings)
    assert saved[CHAIN] == body[CHAIN] and json.loads(saved[ROLES]) == tiers


@pytest.mark.parametrize("choose", [False, True])
def test_second_checker_only_keeps_fast_when_chosen_again(save_role, choose):
    from ouroboros.safety_config import SAFETY_RECHECK_KEYS
    from ouroboros.safety_evidence import resolve_safety_second_check

    model, account, tier = SAFETY_RECHECK_KEYS
    fields = {model: HOME, account: "", tier: "fast"}  # identical in the old and new editor
    saved = save_role({model: SUBSCRIPTION, tier: "fast"}, fields, SAFETY_RECHECK_KEYS,
                      role="safety_recheck" if choose else "", connection="openai" if choose else "")
    assert saved.get(tier, "") == ("fast" if choose else "")
    check = resolve_safety_second_check(saved)
    assert check["processing"] == ("fast" if choose else "")
    if choose:
        assert check["processing_connection"][0].startswith("api:openai#")


@pytest.fixture
def fast_editor(role_client, isolated_settings):
    """Old UI carried Light's Fast here from Codex. Both identical fallback rows are unproven too."""
    from ouroboros.model_slots import MODEL_ROLE_OPTION_KEYS
    from ouroboros.safety_config import SAFETY_RECHECK_KEYS, SAFETY_RECHECK_MODEL_KEY, SAFETY_RECHECK_PROCESSING_KEY

    light = "OUROBOROS_MODEL_LIGHT"
    isolated_settings.write_text(json.dumps({
        MAIN: SUBSCRIPTION, "OUROBOROS_MODEL_SAFETY": "", light: HOME, "USE_LOCAL_LIGHT": False,
        CHAIN: f"{SUBSCRIPTION}, {SUBSCRIPTION}", "OPENAI_API_KEY": "synthetic-old",
        SAFETY_RECHECK_MODEL_KEY: HOME, SAFETY_RECHECK_PROCESSING_KEY: "fast", "TOTAL_BUDGET": 20,
        ROLES: {"light": "fast", "fallback": ["fast", "fast"], "vision": "economy"},
    }), encoding="utf-8")

    def read():
        return role_client.get("/api/settings").json()["_meta"]

    def edit(role, fields, **extra):
        meta = read()
        keys = (SAFETY_RECHECK_KEYS if role == "safety_recheck"
                else (CHAIN, "USE_LOCAL_FALLBACK", *MODEL_ROLE_OPTION_KEYS) if role == "fallback"
                else (light, "USE_LOCAL_LIGHT", ROLES, MAIN, "USE_LOCAL_MAIN"))
        guard = {k: meta["tokens"][k] for k in keys}
        body = {**extra, "if_unchanged": guard}
        if ROLES in fields:
            body["role_options"] = role
        if role == "fallback":
            return "/api/settings", {**fields, **body}
        guard["connection"] = next(row["revision"] for row in meta["connections"] if row["id"] == "openai")
        return "/api/owner/safety-model", {"settings": fields, **body}

    return read, edit


@pytest.mark.parametrize("role", ["light", "safety_recheck"])
def test_only_unconfirmed_submitted_rows_warn(role, fast_editor, role_client):
    from ouroboros.safety_config import SAFETY_RECHECK_KEYS

    read, edit = fast_editor
    held = read()["role_fast_withheld"]
    if role == "safety_recheck":
        model, account, tier = SAFETY_RECHECK_KEYS
        fields, choose, page = {model: HOME, account: "", tier: "fast"}, {"role_options": role}, "Second check"
    else:
        fields, choose, page = {ROLES: {role: "fast"}}, {"role_fast": role}, "Models"
    url, body = edit(role, fields)
    echoed = role_client.post(url, json=body)
    assert echoed.status_code == 200 and any("inactive" in line and page in line for line in echoed.json()["warnings"])
    for extra in (choose, {}):
        url, body = edit(role, fields, **extra)
        saved = role_client.post(url, json=body)
        assert saved.status_code == 200, saved.text
        assert not any("inactive" in line for line in saved.json().get("warnings", []))
    assert read()["role_fast_withheld"] == [row for row in held if row != role]


def test_only_a_tier_choice_confirms_fast_and_each_physical_send_checks_the_key(
        fast_editor, role_client, isolated_settings):
    from ouroboros.llm_routing import resolve_target
    from ouroboros.model_slots import processing_on_target, resolve_processing_preference
    from ouroboros.safety_config import SAFETY_RECHECK_KEYS
    from ouroboros.safety_evidence import resolve_safety_second_check

    read, edit = fast_editor
    held = ["fallback:0", "fallback:1", "light", "safety_recheck"]
    assert read()["role_fast_withheld"] == held
    assert not resolve_safety_second_check(json.loads(isolated_settings.read_bytes()))["processing"]
    assert not resolve_processing_preference("light", model=HOME, use_local=False)
    fields = {ROLES: {"light": "fast"}}
    url, echo = edit("light", fields)
    assert role_client.post(url, json=echo).status_code == 200
    assert read()["role_fast_withheld"] == held
    url, choose = edit("light", fields, role_fast="light")
    stale = {**choose, "if_unchanged": dict(choose["if_unchanged"])}
    stale["if_unchanged"].pop("connection")
    before = isolated_settings.read_bytes()
    assert role_client.post(url, json=stale).status_code == 409
    assert isolated_settings.read_bytes() == before
    assert role_client.post(url, json=choose).status_code == 200
    assert role_client.post(url, json=choose).status_code == 409
    assert read()["role_fast_withheld"] == [r for r in held if r != "light"]
    options = {}
    assert resolve_processing_preference("light", model=SAME_KEY, use_local=False, options=options) == "fast"
    binding = options["processing_connection"]
    assert binding[0].startswith("api:openai#") and "synthetic" not in binding[0]
    assert processing_on_target(resolve_target(SAME_KEY), "fast", binding) == "fast"
    assert not resolve_processing_preference("light", model=WORK_KEY, use_local=False)
    chosen = read()["tokens"][ROLES]
    assert role_client.post("/api/settings", json={"TOTAL_BUDGET": 21}).status_code == 200
    assert read()["tokens"][ROLES] == chosen
    assert resolve_processing_preference("light", model=HOME, use_local=False) == "fast"
    tiers = json.loads(read_settings_json_strict(isolated_settings)[ROLES])
    assert tiers["vision"] == "economy"
    # A key edit cannot conceal an edit to Safety. It may replace the key both checkers use.
    rotation = {"OPENAI_API_KEY": "synthetic-new"}
    before = isolated_settings.read_bytes()
    refused = role_client.post("/api/settings", json={**rotation, ROLES: {**tiers, "safety": "economy"}})
    assert refused.status_code == 400 and "Safety Supervisor" in refused.json()["error"], refused.text
    assert refused.json()["saved"] is False and isolated_settings.read_bytes() == before
    model, account, tier = SAFETY_RECHECK_KEYS
    assert resolve_processing_preference("safety", model=HOME, use_local=False) == "fast"
    assert role_client.post("/api/settings", json=rotation).status_code == 200
    saved = read_settings_json_strict(isolated_settings)
    assert saved[tier] == "fast" and json.loads(saved[ROLES]) == tiers
    assert read()["role_fast_withheld"] == held
    assert not resolve_processing_preference("safety", model=HOME, use_local=False)
    assert not resolve_safety_second_check(saved)["processing"]
    url, clear = edit("safety_recheck", {model: HOME, account: "", tier: ""})
    assert role_client.post(url, json=clear).status_code == 200
    held.remove("safety_recheck")
    assert read()["role_fast_withheld"] == held
    assert not resolve_processing_preference("light", model=HOME, use_local=False)
    url, choose = edit("light", fields, role_fast="light")
    assert role_client.post(url, json=choose).status_code == 200
    current = {}
    assert resolve_processing_preference("light", model=HOME, use_local=False, options=current) == "fast"
    assert resolve_processing_preference("safety", model=HOME, use_local=False) == "fast"
    retry = resolve_target(HOME)
    assert not processing_on_target(retry, "fast", binding)
    assert processing_on_target(retry, "fast", current["processing_connection"]) == "fast"
    # A rollback's old writer can reproduce every public byte. It cannot write the matching witness.
    other = isolated_settings.with_suffix(".other")
    other.write_bytes(isolated_settings.read_bytes())
    other.replace(isolated_settings)
    assert read()["role_fast_withheld"] == held
    assert not resolve_processing_preference("light", model=HOME, use_local=False)


@pytest.mark.parametrize("row,model", [("fallback:0", SUBSCRIPTION), ("light", HOME)])
def test_same_fast_bytes_need_a_witness_for_dispatch_and_for_restore_cas(
        row, model, fast_editor, role_client, isolated_settings, monkeypatch):
    from ouroboros import provider_connections, utils
    from ouroboros.model_slots import resolve_processing_preference

    read, edit = fast_editor
    role = row.partition(":")[0]
    fields = {ROLES: {role: ["fast", "fast"] if role == "fallback" else "fast"}}
    url, echo = edit(role, fields)
    assert role_client.post(url, json=echo).status_code == 200  # already in the writer's representation
    before = isolated_settings.read_bytes()
    old = read()["tokens"][ROLES]
    write = utils.atomic_write_json

    def fail_companion(path, *args, **kwargs):
        if path == provider_connections._revisions_path():
            raise OSError("synthetic revision write failure")
        return write(path, *args, **kwargs)

    _, choose = edit(role, fields, role_fast=row)
    with monkeypatch.context() as failure:
        failure.setattr(utils, "atomic_write_json", fail_companion)
        response = role_client.post(url, json=choose)
    assert response.status_code == 500, response.text
    error = response.json()
    assert error["saved"] is True and error["status"] == "saved_with_post_commit_error"
    assert error["post_commit_failed"] == "Fast confirmation" and not error.get("ok")

    def still_held():
        meta = read()
        assert row in meta["role_fast_withheld"] and meta["tokens"][ROLES] == old
        assert isolated_settings.read_bytes() == before
        assert not resolve_processing_preference(row, model=model, use_local=False)

    still_held()
    _, retry = edit(role, fields)
    assert role_client.post(url, json=retry).status_code == 200
    still_held()
    _, choose = edit(role, fields, role_fast=row)
    assert role_client.post(url, json=choose).status_code == 200
    meta = read()
    assert row not in meta["role_fast_withheld"] and meta["tokens"][ROLES] != old
    assert isolated_settings.read_bytes() == before
    # Every other condition is fresh. The archived map alone must prevent a stale restore.
    _, restore = edit(role, {ROLES: {role: ["", "fast"] if role == "fallback" else ""}})
    restore["if_unchanged"][ROLES] = old
    assert role_client.post(url, json=restore).status_code == 409
    assert resolve_processing_preference(row, model=model, use_local=False) == "fast"
    _, repeat = edit(role, fields, role_fast=row)
    proof = provider_connections.recorded_role_fast(provider_connections.settings_snapshot())[row]
    assert role_client.post(url, json=repeat).status_code == 200
    repeated = provider_connections.recorded_role_fast(provider_connections.settings_snapshot())[row]
    assert repeated[0] != proof[0] and repeated[1:] == proof[1:]
    assert read()["tokens"][ROLES] != meta["tokens"][ROLES]
    assert isolated_settings.read_bytes() == before
    assert role_client.post(url, json=repeat).status_code == 409  # lost response
    restore["if_unchanged"][ROLES] = meta["tokens"][ROLES]
    assert role_client.post(url, json=restore).status_code == 409


def test_fast_proof_without_the_api_revision_is_a_failed_save(fast_editor, role_client, monkeypatch):
    from ouroboros import provider_connections as pc, utils

    read, edit = fast_editor
    write = utils.atomic_write_json

    def drop_revision(path, payload, *args, **kwargs):
        if path == pc._revisions_path():
            payload = {**payload, "revisions": {}}
        return write(path, payload, *args, **kwargs)

    fields = {ROLES: {"light": "fast"}}
    url, choose = edit("light", fields, role_fast="light")
    with monkeypatch.context() as failure:
        failure.setattr(utils, "atomic_write_json", drop_revision)
        response = role_client.post(url, json=choose)
    assert response.status_code == 500 and response.json()["post_commit_failed"] == "Fast confirmation"
    assert "light" in read()["role_fast_withheld"]
    assert role_client.post(url, json=edit("light", fields)[1]).status_code == 200
    assert "light" in read()["role_fast_withheld"]


@pytest.fixture
def old_fast_roles(role_client, isolated_settings, monkeypatch):
    """Four direct legacy choices, including two indistinguishable models at different positions."""
    from ouroboros.model_slots import MODEL_ROLE_OPTION_KEYS, MODEL_ROLE_SETTINGS, model_role_local_key

    options = {"light": "fast", "safety": "fast", "fallback": ["fast", "fast"], "vision": "economy"}
    for key in ("OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_SAFETY", "USE_LOCAL_LIGHT"):
        monkeypatch.delenv(key, raising=False)
    isolated_settings.write_text(json.dumps({
        MAIN: SUBSCRIPTION, "OUROBOROS_MODEL_LIGHT": SUBSCRIPTION, "OUROBOROS_MODEL_SAFETY": SUBSCRIPTION,
        CHAIN: f"{SUBSCRIPTION}, {SUBSCRIPTION}", "USE_LOCAL_LIGHT": False, "USE_LOCAL_FALLBACK": False,
        ROLES: json.dumps(options, sort_keys=True, separators=(",", ":")), "TOTAL_BUDGET": 20,
    }), encoding="utf-8")

    def read():
        return role_client.get("/api/settings").json()["_meta"]

    def request(row, meta, ident="a" * 32):
        family = row.partition(":")[0]
        keys = {MODEL_ROLE_SETTINGS[family], model_role_local_key(family), *MODEL_ROLE_OPTION_KEYS} - {""}
        fields = {ROLES: {family: options[family]}}
        body = {"role_fast": row, "role_options": family, "fast_bind_id": ident,
                "if_unchanged": {key: meta["tokens"][key] for key in keys}}
        if family == "fallback":
            return "/api/settings", {**body, **fields}
        return "/api/owner/safety-model", {**body, "settings": fields}

    return read, request


def test_boot_reencoding_keeps_a_witnessed_bind_and_its_token(old_fast_roles, isolated_settings):
    """A prior writer already recorded its payer but left a bare Fast on the role."""
    from ouroboros import config, provider_connections as pc
    from ouroboros.model_slots import FAST_BIND_PREFIX, send_processing_options

    read, _ = old_fast_roles
    ident = "f" * 32
    proof = {"light": [FAST_BIND_PREFIX + ident, *pc.fast_payer((SUBSCRIPTION, False))]}
    record = pc._revisions_path()
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps({"version": 1, "document": list(pc.settings_snapshot()),
                                  "revisions": {}, "role_fast": proof}), encoding="utf-8")
    before = read()
    assert before["fast_bind_ids"]["roles"] == {"light": ident}

    def check_binding():
        assert pc.recorded_role_fast(pc.settings_snapshot()) == proof
        after = read()
        assert after["tokens"][ROLES] == before["tokens"][ROLES]
        assert after["fast_bind_ids"]["roles"] == {"light": ident}
        assert send_processing_options({}, SUBSCRIPTION, False, "light")["processing_preference"] == "fast"
        assert send_processing_options({}, SUBSCRIPTION, False, "safety")["processing_preference"] == ""

    # Boot preserves the old spelling for rollback. The next settings save hides Fast from old readers.
    config.load_settings(migrate=True, strict=True)
    boot = json.loads(isolated_settings.read_bytes())
    assert json.loads(boot[ROLES])["light"] == "fast" and "_role_acceleration" not in boot
    check_binding()

    config.save_settings({**boot, "TOTAL_BUDGET": 30})
    saved = json.loads(isolated_settings.read_bytes())
    assert json.loads(saved[ROLES])["light"] is None and saved["_role_acceleration"]["light"] == "fast"
    check_binding()


@pytest.mark.parametrize("source", ["unconfirmed", "absent", "unreadable"])
def test_get_never_borrows_a_later_fast_confirmation(source, old_fast_roles, role_client, isolated_settings, monkeypatch):
    """The confirmed document arrives after the strict read, before GET builds the tokens."""
    from ouroboros.gateway import owner_settings

    read, request = old_fast_roles
    url, bind = request("light", read())
    assert role_client.post(url, json=bind).status_code == 200
    confirmed = isolated_settings.replace(isolated_settings.with_suffix(".confirmed"))
    if source == "unconfirmed":
        isolated_settings.write_bytes(confirmed.read_bytes())  # same public choices, different file
    elif source == "unreadable":
        isolated_settings.write_bytes(b"{")
        monkeypatch.setenv(ROLES, '{"main":"fast"}')  # the broken document might supersede this launch value
    before = read()
    original = owner_settings.read_settings_json_strict
    reads = []

    def replace_after_read(*args, **kwargs):
        reads.append(True)
        try:
            return original(*args, **kwargs)
        finally:
            if len(reads) == 1:
                confirmed.replace(isolated_settings)

    with monkeypatch.context() as patch:
        patch.setattr(owner_settings, "read_settings_json_strict", replace_after_read)
        during = read()
    assert len(reads) == 1
    assert during.get("unreadable", False) == (source == "unreadable")
    assert during["tokens"][ROLES] == before["tokens"][ROLES]
    assert during["role_fast_withheld"] == before["role_fast_withheld"]
    if source == "unreadable":
        assert "main" in during["role_fast_withheld"]
    assert during["fast_bind_ids"]["roles"] == {}
    assert read()["fast_bind_ids"]["roles"] == {"light": bind["fast_bind_id"]}


@pytest.mark.parametrize("opened", ["copy", "unknown", "in-place"])
def test_get_fast_witness_belongs_to_the_open_file(opened, old_fast_roles, role_client, isolated_settings, monkeypatch):
    """A path stat alone cannot see a different file opened between two identical observations."""
    from io import BufferedReader, BytesIO
    from pathlib import Path

    read, request = old_fast_roles
    before = read()
    url, bind = request("light", before)
    assert role_client.post(url, json=bind).status_code == 200
    active = read()
    assert active["fast_bind_ids"]["roles"] == {"light": bind["fast_bind_id"]}
    raw, real_open = isolated_settings.read_bytes(), Path.open
    copy = isolated_settings.with_suffix(".copy")
    copy.write_bytes(raw)

    class RewriteDuringRead(BufferedReader):
        def read(self, *args, **kwargs):
            data = super().read(*args, **kwargs)
            with real_open(isolated_settings, "ab") as writer:
                writer.write(b" ")
            return data

    def substitute(path, mode="r", *args, **kwargs):
        if path != isolated_settings or mode != "rb":
            return real_open(path, mode, *args, **kwargs)
        if opened == "unknown":
            return BytesIO(raw)  # readable, no descriptor
        if opened == "in-place":
            return RewriteDuringRead(real_open(path, mode, buffering=0))
        return real_open(copy, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", substitute)
        during = read()
    assert not during.get("unreadable")
    assert during["role_fast_withheld"] == before["role_fast_withheld"]
    assert during["tokens"][ROLES] == before["tokens"][ROLES] != active["tokens"][ROLES]
    assert during["fast_bind_ids"]["roles"] == {}


@pytest.mark.parametrize("row", ["light", "safety", "fallback:0", "fallback:1"])
def test_lost_bind_response_and_same_fast_reselection_protect_the_manual_choice(
        row, old_fast_roles, role_client, isolated_settings):
    from ouroboros.model_slots import resolve_processing_preference

    read, request = old_fast_roles
    before = read()
    original = json.loads(isolated_settings.read_bytes())
    assert row in before["role_fast_withheld"] and before["fast_bind_ids"]["roles"] == {}
    url, bind = request(row, before)
    assert role_client.post(url, json=bind).status_code == 200  # discard the response body
    bound = read()
    assert bound["fast_bind_ids"]["roles"] == {row: bind["fast_bind_id"]}
    assert set(bound["role_fast_withheld"]) == set(before["role_fast_withheld"]) - {row}
    assert bound["tokens"][ROLES] != before["tokens"][ROLES]
    assert role_client.post(url, json=bind).status_code == 409
    assert resolve_processing_preference(row, model=SUBSCRIPTION, use_local=False) == "fast"
    _, manual = request(row, bound)
    manual.pop("fast_bind_id")
    assert role_client.post(url, json=manual).status_code == 200
    latest = read()
    assert latest["fast_bind_ids"]["roles"] == {} and row not in latest["role_fast_withheld"]
    assert latest["tokens"][ROLES] != bound["tokens"][ROLES]
    # Even learning a fresh token cannot turn a manual choice into our confirmation.
    assert role_client.post(url, json=request(row, latest)[1]).status_code == 409
    undo = {k: v for k, v in manual.items() if k != "role_fast"}
    if row.startswith("fallback:"):
        undo[ROLES]["fallback"] = ["", "fast"] if row == "fallback:0" else ["fast", ""]
    else:
        undo["settings"][ROLES][row] = ""
    assert role_client.post(url, json=undo).status_code == 409
    saved = read_settings_json_strict(isolated_settings)
    assert all(saved[key] == value for key, value in original.items())
    assert "fast_bind_id" not in saved and resolve_processing_preference(row, model=SUBSCRIPTION, use_local=False) == "fast"


@pytest.mark.parametrize("row", ["light", "fallback:1"])
def test_manual_choice_before_bind_cannot_be_claimed_by_refreshing_the_token(row, old_fast_roles, role_client):
    read, request = old_fast_roles
    url, bind = request(row, read())
    manual = {key: value for key, value in bind.items() if key != "fast_bind_id"}
    assert role_client.post(url, json=manual).status_code == 200
    current = read()
    assert row not in current["role_fast_withheld"]
    for attempt in (bind, request(row, current)[1]):
        assert role_client.post(url, json=attempt).status_code == 409
        after = read()
        assert after["fast_bind_ids"]["roles"] == {}
        assert after["tokens"][ROLES] == current["tokens"][ROLES]


def test_bind_needs_a_stable_document_witness(old_fast_roles, role_client, isolated_settings, monkeypatch):
    from ouroboros import provider_connections

    read, request = old_fast_roles
    url, bind = request("safety", read())
    before = isolated_settings.read_bytes()
    with monkeypatch.context() as unstable:
        unstable.setattr(provider_connections, "settings_snapshot", lambda: None)
        assert role_client.post(url, json=bind).status_code == 409
    assert isolated_settings.read_bytes() == before
    assert read()["fast_bind_ids"]["roles"] == {}


def test_independent_fallback_confirmations_and_conditional_undo(old_fast_roles, role_client, isolated_settings):
    read, request = old_fast_roles
    meta = read()
    for index, digit in enumerate("ab"):
        url, bind = request(f"fallback:{index}", meta, digit * 32)
        response = role_client.post(url, json=bind)
        assert response.status_code == 200, response.text
        meta = read()
        assert response.json()["changes"][ROLES] == {"token": meta["tokens"][ROLES], "withheld": "structure"}
    assert meta["fast_bind_ids"]["roles"] == {"fallback:0": "a" * 32, "fallback:1": "b" * 32}
    undo = {"role_options": "fallback", ROLES: {"fallback": ["", "fast"]},
            "if_unchanged": request("fallback:0", meta)[1]["if_unchanged"]}
    assert role_client.post(url, json=undo).status_code == 200
    assert read()["fast_bind_ids"]["roles"] == {"fallback:1": "b" * 32}
    assert json.loads(read_settings_json_strict(isolated_settings)[ROLES]) == {
        "light": "fast", "safety": "fast", "fallback": ["", "fast"], "vision": "economy"}


def test_moving_identical_fallback_rows_keeps_fast_without_reassigning_undo(old_fast_roles, role_client):
    read, request = old_fast_roles
    url, bind = request("fallback:0", read())
    assert role_client.post(url, json=bind).status_code == 200
    move = {CHAIN: f"{SUBSCRIPTION}, {SUBSCRIPTION}", "fallback_from": [1, 0],
            "if_unchanged": request("fallback:0", read())[1]["if_unchanged"]}
    assert role_client.post(url, json=move).status_code == 200
    meta = read()
    assert meta["fast_bind_ids"]["roles"] == {}
    assert "fallback:0" in meta["role_fast_withheld"] and "fallback:1" not in meta["role_fast_withheld"]


@pytest.mark.parametrize("model,expected", [("claudexor::codex=other", "fast"), ("claudexor::claude=other", "")])
def test_fallback_replacement_ends_undo_and_rechecks_the_payer(old_fast_roles, role_client, model, expected):
    from ouroboros.model_slots import resolve_processing_preference

    read, request = old_fast_roles
    url, bind = request("fallback:0", read())
    assert role_client.post(url, json=bind).status_code == 200
    change = {CHAIN: f"{model}, {SUBSCRIPTION}", "fallback_from": [0, 1],
              "if_unchanged": request("fallback:0", read())[1]["if_unchanged"]}
    assert role_client.post(url, json=change).status_code == 200
    assert read()["fast_bind_ids"]["roles"] == {}
    assert resolve_processing_preference("fallback:0", model=model, use_local=False) == expected
    assert not resolve_processing_preference("fallback:1", model=SUBSCRIPTION, use_local=False)


def test_non_owner_writer_preserves_only_an_unchanged_address(old_fast_roles, role_client, isolated_settings):
    from ouroboros import config

    read, request = old_fast_roles
    url, bind = request("light", read())
    assert role_client.post(url, json=bind).status_code == 200
    saved = json.loads(isolated_settings.read_bytes())
    config.save_settings({**saved, "TOTAL_BUDGET": 30})
    assert read()["fast_bind_ids"]["roles"] == {"light": bind["fast_bind_id"]}
    config.save_settings({**saved, "TOTAL_BUDGET": 30, "OUROBOROS_MODEL_LIGHT": "claudexor::codex=other"})
    assert read()["fast_bind_ids"]["roles"] == {} and "light" not in read()["role_fast_withheld"]


@pytest.mark.parametrize("published", [False, True])
def test_saved_true_does_not_identify_who_chose_fast(old_fast_roles, role_client, monkeypatch, published):
    from ouroboros import provider_connections as pc

    read, request = old_fast_roles
    url, bind = request("safety", read())
    publish = pc.publish_connection_revisions

    def interrupt(*args):
        if published:
            publish(*args)
        raise RuntimeError("synthetic publication failure")

    with monkeypatch.context() as failure:
        failure.setattr(pc, "publish_connection_revisions", interrupt)
        response = role_client.post(url, json=bind)
    assert response.status_code == 500 and response.json()["saved"] is True
    assert response.json()["post_commit_failed"] == "Fast confirmation"
    meta = read()
    assert meta["fast_bind_ids"]["roles"] == ({"safety": bind["fast_bind_id"]} if published else {})
    assert ("safety" not in meta["role_fast_withheld"]) == published


def test_fast_bind_is_a_closed_request_for_only_the_saved_row(old_fast_roles, role_client, isolated_settings):
    read, request = old_fast_roles
    meta = read()
    before = isolated_settings.read_bytes()
    url, bind = request("light", meta)
    for patch in [*({"fast_bind_id": value} for value in ("", "a" * 31, "b" * 33, "g" * 32, None, 42)),
                  {"role_fast": "safety"}, {"unset": ["TOTAL_BUDGET"]}, {"recipient_confirmation": {}},
                  {"settings": {ROLES: {"light": "fast", "safety": ""}}},
                  {"settings": {**bind["settings"], "OUROBOROS_MODEL_LIGHT": "claudexor::claude=other"}}]:
        response = role_client.post(url, json={**bind, **patch})
        assert response.status_code == 400 and response.json()["saved"] is False, patch
    assert role_client.post(url, json={k: v for k, v in bind.items() if k != "role_fast"}).status_code == 400
    for key in bind["if_unchanged"]:
        other = {k: v for k, v in bind["if_unchanged"].items() if k != key}
        assert role_client.post(url, json={**bind, "if_unchanged": other}).status_code == 409, key
        assert role_client.post(url, json={**bind, "if_unchanged": {**other, key: "stale"}}).status_code == 409, key
    url, bind = request("fallback:0", meta)
    for patch in ({ROLES: {"fallback": ["fast", "economy"]}}, {ROLES: {"fallback": ["fast"]}},
                  {"fallback_from": [1, 0]}, {CHAIN: f"{HOME}, {SUBSCRIPTION}"}, {"TOTAL_BUDGET": 99}):
        response = role_client.post(url, json={**bind, **patch})
        assert response.status_code in (400, 409) and response.json()["saved"] is False, patch
    assert isolated_settings.read_bytes() == before
    assert read()["fast_bind_ids"]["roles"] == {}


@pytest.mark.parametrize("patch", [
    {"OUROBOROS_MODEL_LIGHT": HOME}, {"OUROBOROS_MODEL_LIGHT": "claudexor@studio::codex=other"},
    {"OUROBOROS_MODEL_LIGHT": "claudexor::codex="}, {"OUROBOROS_MODEL_LIGHT": ""},  # follows Main
    {"USE_LOCAL_LIGHT": True}, {ROLES: {"light": "economy"}}, {ROLES: {}},
])
def test_fast_bind_refuses_unproven_origin_even_with_current_tokens(
        old_fast_roles, role_client, isolated_settings, patch):
    read, request = old_fast_roles
    # Use a saved roster: an automatic one would build a scout from the malformed Light route before the edit.
    initial = {**json.loads(isolated_settings.read_bytes()), **_settings(_api_row()), **patch}
    isolated_settings.write_text(json.dumps(initial), encoding="utf-8")
    url, bind = request("light", read())
    response = role_client.post(url, json=bind)
    assert response.status_code in (400, 409) and response.json()["saved"] is False
    assert json.loads(isolated_settings.read_bytes()) == initial


def test_fast_bind_requires_the_disk_choice_and_the_original_assignment(
        old_fast_roles, role_client, isolated_settings, monkeypatch):
    read, request = old_fast_roles
    initial = json.loads(isolated_settings.read_bytes())
    url, bind = request("fallback:0", read())
    # A changed sibling or its account still invalidates the original read even if our row is identical.
    for patch in ({CHAIN: f"{SUBSCRIPTION}, claudexor::codex=other"},
                  {"OUROBOROS_MODEL_ACCOUNTS": {"fallback": ["", "other"]}}):
        isolated_settings.write_text(json.dumps({**initial, **patch}), encoding="utf-8")
        assert role_client.post(url, json=bind).status_code == 409
    for key in (ROLES, "OUROBOROS_MODEL_LIGHT"):
        isolated_settings.write_text(json.dumps({k: v for k, v in initial.items() if k != key}), encoding="utf-8")
        with monkeypatch.context() as launch:
            launch.setenv(key, initial[key])
            url, bind = request("light", read())
            assert role_client.post(url, json=bind).status_code == 409
            assert key not in json.loads(isolated_settings.read_bytes())


def test_second_check_repeat_changes_only_its_own_tier_token(fast_editor, role_client):
    from ouroboros.safety_config import SAFETY_RECHECK_KEYS

    read, edit = fast_editor
    model, account, tier = SAFETY_RECHECK_KEYS
    for _ in range(2):
        old = read()["tokens"]
        url, body = edit("safety_recheck", {model: HOME, account: "", tier: "fast"}, role_options="safety_recheck")
        response = role_client.post(url, json=body)
        assert response.status_code == 200, response.text
        new = read()
        assert "safety_recheck" not in new["role_fast_withheld"]
        assert new["tokens"][tier] != old[tier] and new["tokens"][ROLES] == old[ROLES]
        assert role_client.post(url, json=body).status_code == 409


@pytest.mark.parametrize("recorded", [False, True])
def test_first_role_fast_rejects_aba_but_keeps_an_unrelated_edit(
        fast_editor, role_client, isolated_settings, recorded):
    read, edit = fast_editor
    document = json.loads(isolated_settings.read_bytes())
    document.pop(ROLES)
    isolated_settings.write_text(json.dumps(document), encoding="utf-8")
    if recorded:
        assert role_client.post("/api/settings", json={"TOTAL_BUDGET": 21}).status_code == 200
    fields = {ROLES: {"light": "fast"}}
    url, old = edit("light", fields, role_fast="light")
    for key in ("synthetic-replacement", document["OPENAI_API_KEY"]):
        assert role_client.post("/api/settings", json={"OPENAI_API_KEY": key}).status_code == 200
    _, fresh = edit("light", fields, role_fast="light")
    assert old["if_unchanged"]["connection"] != fresh["if_unchanged"]["connection"]
    before = isolated_settings.read_bytes()
    refused = role_client.post(url, json=old)
    assert refused.status_code == 409 and refused.json()["saved"] is False
    assert isolated_settings.read_bytes() == before
    assert role_client.post("/api/settings", json={"OPENROUTER_API_KEY": "synthetic-peer"}).status_code == 200
    assert role_client.post(url, json=fresh).status_code == 200
    assert "light" not in read()["role_fast_withheld"]


def test_default_openai_account_cannot_resume_a_legacy_raw_fast(fast_editor, role_client, isolated_settings):
    from ouroboros import provider_connections as pc
    from ouroboros.llm_routing import resolve_target
    from ouroboros.model_slots import processing_on_target, resolve_processing_preference
    from tests._task_settings_helpers import save_role_choices

    read, edit = fast_editor
    save_role_choices({})
    stamp = pc.settings_snapshot()
    target = resolve_target(HOME)
    raw = target["dispatch_account"]
    assert target["sdk_account"] == {}
    legacy = ["openai", "", raw]
    pc.record_connection_revisions(read_settings_json_strict(isolated_settings), pc.recorded_revisions(stamp),
                                   role_fast={"light": legacy})
    assert pc.recorded_role_fast(stamp)["light"] == legacy
    assert "light" in read()["role_fast_withheld"]
    assert not resolve_processing_preference("light", model=HOME, use_local=False, options={})
    assert not processing_on_target(target, "fast", (raw, ""))

    url, choose = edit("light", {ROLES: {"light": "fast"}}, role_fast="light")
    assert role_client.post(url, json=choose).is_success
    options = {}
    assert resolve_processing_preference("light", model=HOME, use_local=False, options=options) == "fast"
    assert resolve_target(HOME)["dispatch_account"] == raw
    assert options["processing_connection"][0] != raw
    assert processing_on_target(target, "fast", options["processing_connection"]) == "fast"


@pytest.mark.parametrize("field", ["OPENAI_PROJECT_ID", "OPENAI_ORG_ID"])
def test_role_fast_compares_the_effective_sdk_headers_on_read_and_each_send(
        fast_editor, role_client, isolated_settings, monkeypatch, field):
    from ouroboros import provider_connections as pc
    from ouroboros.llm_routing import resolve_target
    from ouroboros.model_slots import processing_on_target, resolve_processing_preference, WaitTier

    read, edit = fast_editor
    header = "OpenAI-Project" if field == "OPENAI_PROJECT_ID" else "OpenAI-Organization"
    for key in ("OPENAI_PROJECT_ID", "OPENAI_ORG_ID", "OPENAI_CUSTOM_HEADERS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(field, "synthetic-account-A")
    url, choose = edit("light", {ROLES: {"light": "fast"}}, role_fast="light")
    assert role_client.post(url, json=choose).status_code == 200
    options = {}
    assert resolve_processing_preference("light", model=HOME, use_local=False, options=options) == "fast"
    guard = options["processing_connection"]
    original = resolve_target(HOME)
    assert "synthetic-account-A" not in pc._revisions_path().read_text(encoding="utf-8")
    assert b"synthetic-account-A" not in isolated_settings.read_bytes()
    monkeypatch.setattr("ouroboros.route_health._session_boot_id", lambda: "b" * 12)
    monkeypatch.setenv(field, "synthetic-account-B")
    moved = resolve_target(HOME)
    assert moved["dispatch_account"] == original["dispatch_account"]
    assert "light" in read()["role_fast_withheld"]
    assert not resolve_processing_preference("light", model=HOME, use_local=False)
    assert not WaitTier.matches(guard[0], HOME, False)
    assert processing_on_target(original, "fast", guard) == "fast"
    assert processing_on_target(moved, "fast", guard) == ""
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", f"{header}: ignored\n{header.lower()}: synthetic-account-A\nX-Trace: 1")
    assert "light" not in read()["role_fast_withheld"]
    assert WaitTier.matches(guard[0], HOME, False)
    same = resolve_target(HOME)
    assert processing_on_target(same, "fast", guard) == "fast"
    assert processing_on_target({**same, "default_headers": {header: "synthetic-account-B"}}, "fast", guard) == ""
    assert processing_on_target(moved, "fast", guard) == ""


@pytest.mark.parametrize("launch_field", ["OPENAI_API_SURFACE", "OPENAI_API_KEY"])
def test_fast_stays_generation_bound_when_launch_still_supplies_a_connection_field(
        launch_field, fast_editor, role_client, isolated_settings, monkeypatch):
    from ouroboros import provider_connections as pc
    from ouroboros.llm_routing import resolve_target
    from ouroboros.model_slots import moved_send_processing_options, processing_on_target, resolve_processing_preference

    read, edit = fast_editor
    document = json.loads(isolated_settings.read_bytes())
    document["OPENAI_API_SURFACE"] = "responses"
    monkeypatch.setenv(launch_field, document.pop(launch_field))
    isolated_settings.write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setattr("ouroboros.route_health._session_boot_id", lambda: "original")
    url, choose = edit("light", {ROLES: {"light": "fast"}}, role_fast="light")
    result = role_client.post(url, json=choose)
    assert result.status_code == 200, result.text
    assert launch_field not in json.loads(isolated_settings.read_bytes())
    proof = pc.recorded_role_fast(pc.settings_snapshot())["light"]
    assert proof[-2].startswith("api:openai#") and proof[-1] == pc.processing_revision("proc:original:openai:env")
    assert proof[-1] != "proc:original:openai:env"
    assert "light" not in read()["role_fast_withheld"]
    options = {}
    tier = resolve_processing_preference("light", model=HOME, use_local=False, options=options)
    target = resolve_target(HOME, require_configured=True)
    assert target["api_key"] == "synthetic-old" and target["api_surface"] == "responses"
    assert "dispatch_account" not in target
    assert processing_on_target(target, tier, options["processing_connection"]) == "fast"

    def on_return():
        return moved_send_processing_options({}, tier, SAME_KEY, False, "main", previous=(WORK_KEY, False),
                                             connection=options["processing_connection"])

    assert on_return() == {"processing_preference": "fast", **options}
    with monkeypatch.context() as missing:
        missing.delenv(launch_field)
        assert not resolve_processing_preference("light", model=HOME, use_local=False, options={})
        assert pc.recorded_role_fast(pc.settings_snapshot())["light"] == proof
    monkeypatch.setattr("ouroboros.route_health._session_boot_id", lambda: "restarted")
    assert "light" in read()["role_fast_withheld"]
    assert not on_return()["processing_preference"]
    assert not resolve_processing_preference("light", model=HOME, use_local=False, options={})
    assert not processing_on_target(resolve_target(HOME), tier, options["processing_connection"])


@pytest.mark.parametrize("model,stored,launch_match", [
    (HOME, False, False), (WORK_KEY, True, False), (WORK_KEY, True, True), (WORK_KEY, False, True),
])
def test_only_the_selected_launch_row_binds_fast_to_this_boot(
        fast_editor, role_client, isolated_settings, monkeypatch, model, stored, launch_match):
    from ouroboros import provider_connections as pc
    from ouroboros.llm_routing import resolve_target
    from ouroboros.model_slots import processing_on_target, resolve_processing_preference

    read, edit = fast_editor
    row = {"kind": "openai", "name": "work", "api_key": "synthetic-saved"}
    launch = [{"kind": "anthropic", "name": "work", "api_key": "synthetic-other-kind"},
              {"kind": "openai", "name": "other", "api_key": "synthetic-other-name"}]
    if launch_match:
        launch.append({**row, "api_key": "synthetic-launch"})
    monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps(launch))
    monkeypatch.setattr("ouroboros.route_health._session_boot_id", lambda: "original")
    document = {**json.loads(isolated_settings.read_bytes()), "OUROBOROS_MODEL_LIGHT": model}
    if stored:
        document["OUROBOROS_CONNECTIONS"] = [row]
    isolated_settings.write_text(json.dumps(document), encoding="utf-8")
    url, choose = edit("light", {ROLES: {"light": "fast"}}, role_fast="light")
    name = pc.api_connection_for_model(model, False)
    choose["if_unchanged"]["connection"] = next(c["revision"] for c in read()["connections"] if c["id"] == name)
    result = role_client.post(url, json=choose)
    assert result.status_code == 200, result.text
    proof = pc.recorded_role_fast(pc.settings_snapshot())["light"]
    temporary = launch_match and not stored
    assert proof[-1].startswith("proc:" if temporary else "api:")
    for generation in ("original", "restarted"):
        monkeypatch.setattr("ouroboros.route_health._session_boot_id", lambda value=generation: value)
        active = not temporary or generation == "original"
        assert ("light" not in read()["role_fast_withheld"]) == active
        options = {}
        tier = resolve_processing_preference("light", model=model, use_local=False, options=options)
        target = resolve_target(model, require_configured=True)
        assert target["api_key"] == ("synthetic-saved" if stored else "synthetic-launch" if temporary else "synthetic-old")
        assert processing_on_target(target, tier, options.get("processing_connection")) == ("fast" if active else "")


def test_locked_upgrades_and_direct_save_carry_only_witnessed_choices(isolated_settings, fast_editor, monkeypatch):
    from ouroboros import config, provider_connections as pc
    from tests._task_settings_helpers import save_role_choices

    read, _ = fast_editor
    monkeypatch.setenv("OPENAI_API_KEY", "superseded-launch-key")
    choices = save_role_choices({"light": (HOME, False), "safety_recheck": (HOME, False),
                                 "fallback:1": (SUBSCRIPTION, False)}, OUROBOROS_CONTEXT_MODE="low")
    assert choices["light"][-1].startswith("api:openai#")
    config.load_settings(migrate=True)
    saved = json.loads(isolated_settings.read_bytes())
    assert saved["OUROBOROS_CONTEXT_MODE"] == "max" and "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE" in saved
    assert pc.recorded_role_fast(pc.settings_snapshot()) == choices
    config.save_settings({**saved, "TOTAL_BUDGET": 21})
    assert pc.recorded_role_fast(pc.settings_snapshot()) == choices
    assert read()["role_fast_withheld"] == ["fallback:0"]
    # An old writer's byte-identical replacement breaks the chain, including on the next direct save.
    other = isolated_settings.with_suffix(".other")
    other.write_bytes(isolated_settings.read_bytes())
    other.replace(isolated_settings)
    config.save_settings(saved)
    assert not pc.recorded_role_fast(pc.settings_snapshot())
    assert "light" in read()["role_fast_withheld"]


@pytest.mark.parametrize("writer", ["safety_upgrade", "context_upgrade", "save"])
def test_failed_fast_confirmation_after_a_settings_commit(
        isolated_settings, fast_editor, monkeypatch, caplog, writer):
    from ouroboros import config, provider_connections as pc
    from tests._task_settings_helpers import save_role_choices

    read, _ = fast_editor
    edits = {} if writer == "safety_upgrade" else {"OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full"}
    if writer == "context_upgrade":
        edits["OUROBOROS_CONTEXT_MODE"] = "low"
    save_role_choices({"light": (HOME, False)}, **edits)
    assert "light" not in read()["role_fast_withheld"]
    original = json.loads(isolated_settings.read_bytes())
    # The settings bytes landed. Simulate a missing companion and exercise publication verification.
    monkeypatch.setattr(pc, "record_connection_revisions", lambda *args, **kwargs: None)
    if writer == "save":
        with pytest.raises(config.SettingsConfirmationFailed) as failure:
            config.save_settings({**original, "TOTAL_BUDGET": 21})
        assert failure.value.saved and failure.value.post_commit_failed == "Fast confirmation"
        assert isinstance(failure.value.__cause__, RuntimeError)
        assert json.loads(isolated_settings.read_bytes())["TOTAL_BUDGET"] == 21
    else:
        view = config.load_settings(migrate=True, strict=True)
        key = "OUROBOROS_CONTEXT_MODE" if writer == "context_upgrade" else "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"
        assert key in view and json.loads(isolated_settings.read_bytes())[key] == view[key] != original.get(key)
        assert any("upgrade saved" in r.message and "Fast confirmation" in r.message and r.exc_info
                   for r in caplog.records)
    assert not pc.recorded_role_fast(pc.settings_snapshot())
    assert "light" in read()["role_fast_withheld"]


@pytest.mark.parametrize("choose", [False, True])
def test_retained_main_needs_the_map_and_confirms_only_the_selected_row(role_client, isolated_settings, choose):
    from ouroboros.gateway.owner_effort import MAIN_BINDING_KEYS
    from ouroboros.model_slots import PROCESSING_PREFERENCE_KEY, resolve_processing_preference

    old = {MAIN: SUBSCRIPTION, "OUROBOROS_MODEL_LIGHT": HOME, "OPENAI_API_KEY": "synthetic",
           PROCESSING_PREFERENCE_KEY: "fast", "TOTAL_BUDGET": 20}
    isolated_settings.write_text(json.dumps(old), encoding="utf-8")
    assert not resolve_processing_preference("main", model=SUBSCRIPTION, use_local=False)
    assert not resolve_processing_preference("safety", model=HOME, use_local=False, options={})
    assert not route_choice.role_fast_from_launch("main")
    meta = role_client.get("/api/settings").json()["_meta"]
    assert "main" in meta["role_fast_withheld"]
    url = "/api/owner/safety-model"
    request = {"settings": {MAIN: SUBSCRIPTION}, "project_retained_main_tier": True,
               "if_unchanged": {key: meta["tokens"][key] for key in MAIN_BINDING_KEYS}}
    if choose:
        request["role_fast"] = "main"
    assert role_client.post(url, json=request).status_code == 400
    request["settings"][ROLES] = {"main": "fast"}
    assert role_client.post(url, json=request).status_code == 200
    assert resolve_processing_preference("main", model=SUBSCRIPTION, use_local=False) == ("fast" if choose else "")
    assert not resolve_processing_preference("light", model=HOME, use_local=False)
    assert "light" in role_client.get("/api/settings").json()["_meta"]["role_fast_withheld"]


@pytest.mark.parametrize("chosen,order,kept", [
    (0, [0, 1], True), (1, [0, 1], True), (0, [-1, 1], False), (0, None, False), (1, None, True),
])
def test_duplicating_a_fallback_keeps_the_proof_at_its_own_position(
        fast_editor, role_client, chosen, order, kept):
    from ouroboros import provider_connections as pc
    from ouroboros.model_slots import resolve_processing_preference
    from tests._task_settings_helpers import save_role_choices

    read, edit = fast_editor
    first, second = "claudexor::codex=other", SUBSCRIPTION
    row = f"fallback:{chosen}"
    proof = save_role_choices({row: ((first, second)[chosen], False)}, **{CHAIN: f"{first}, {second}"})
    fields = {CHAIN: f"{second}, {second}", ROLES: {"fallback": ["fast", "fast"]}}
    url, request = edit("fallback", fields)
    if order is not None:
        request["fallback_from"] = order
    result = role_client.post(url, json=request)
    assert result.status_code == 200, result.text
    assert pc.recorded_role_fast(pc.settings_snapshot()) == (proof if kept else {})
    withheld = read()["role_fast_withheld"]
    for i in range(2):
        name = f"fallback:{i}"
        active = kept and name == row
        assert (name not in withheld) == active
        assert resolve_processing_preference(name, model=second, use_local=False) == ("fast" if active else "")


def test_a_fallback_move_cannot_also_relabel_its_source(fast_editor, role_client, isolated_settings):
    from ouroboros import provider_connections as pc
    from tests._task_settings_helpers import save_role_choices

    _, edit = fast_editor
    first, second = "claudexor::codex=other", SUBSCRIPTION
    proof = save_role_choices({"fallback:0": (first, False)}, **{CHAIN: f"{first}, {second}"})
    before = isolated_settings.read_bytes()
    duplicate = f"{second}, {second}"
    for chain, wrong in ((duplicate, [1, 0]), (f"{second}, {first}", [0, 1]), (duplicate, [0, 2])):
        url, request = edit("fallback", {CHAIN: chain}, fallback_from=wrong)
        reply = role_client.post(url, json=request)
        assert reply.status_code == 400 and reply.json()["saved"] is False
        assert isolated_settings.read_bytes() == before and pc.recorded_role_fast(pc.settings_snapshot()) == proof


@pytest.mark.parametrize("survivor", [0, 1, None])
def test_equal_fallbacks_move_only_the_chosen_occurrence(fast_editor, role_client, survivor):
    from ouroboros import provider_connections as pc
    from ouroboros.model_slots import resolve_processing_preference

    read, edit = fast_editor
    url, choose = edit("fallback", {ROLES: {"fallback": ["fast", "fast"]}}, role_fast="fallback:1")
    assert role_client.post(url, json=choose).status_code == 200
    proof = pc.recorded_role_fast(pc.settings_snapshot())["fallback:1"]

    def check(index):
        assert pc.recorded_role_fast(pc.settings_snapshot()) == {f"fallback:{index}": proof}
        assert [r for r in read()["role_fast_withheld"] if r.startswith("fallback:")] == [f"fallback:{1-index}"]
        for i in range(2):
            assert resolve_processing_preference(f"fallback:{i}", model=SUBSCRIPTION, use_local=False) == (
                "fast" if i == index else "")

    check(1)
    fields = {CHAIN: f"{SUBSCRIPTION}, {SUBSCRIPTION}"}
    if survivor == 0:
        fields[ROLES] = {"fallback": ["fast", "fast"]}
    url, move = edit("fallback", fields, fallback_from=[1, 0])
    assert role_client.post(url, json={**move, "fallback_from": [1, 1]}).status_code == 400
    assert role_client.post(url, json=move).status_code == 200
    assert role_client.post(url, json=move).status_code == 409
    check(0)
    url, remove = edit("fallback", {CHAIN: SUBSCRIPTION, ROLES: {"fallback": ["fast"]}})
    if survivor is not None:
        remove["fallback_from"] = [survivor]
    assert role_client.post(url, json=remove).status_code == 200
    assert ("fallback:0" in read()["role_fast_withheld"]) == (survivor != 0)
    assert resolve_processing_preference("fallback:0", model=SUBSCRIPTION, use_local=False) == (
        "fast" if survivor == 0 else "")


def test_saving_one_fallback_preserves_the_other_only_while_its_launch_choice_exists(
        role_client, isolated_settings, monkeypatch):
    from ouroboros.model_slots import MODEL_ROLE_OPTION_KEYS, resolve_processing_preference

    isolated_settings.write_text(json.dumps({
        MAIN: SUBSCRIPTION, "OUROBOROS_MODEL_SAFETY": SUBSCRIPTION,
        CHAIN: f"{SUBSCRIPTION}, {SUBSCRIPTION}", "TOTAL_BUDGET": 20,
    }), encoding="utf-8")
    tiers = {"fallback": ["fast", "fast"]}
    monkeypatch.setenv(ROLES, json.dumps(tiers))
    url = "/api/settings"
    meta = role_client.get(url).json()["_meta"]
    assert "fallback:0" not in meta["role_fast_withheld"]
    keys = (CHAIN, "USE_LOCAL_FALLBACK", *MODEL_ROLE_OPTION_KEYS)
    result = role_client.post(url, json={
        ROLES: tiers, "role_options": "fallback", "role_fast": "fallback:1",
        "if_unchanged": {key: meta["tokens"][key] for key in keys},
    })
    assert result.status_code == 200

    def tiers_sent():
        return [resolve_processing_preference(f"fallback:{i}", model=SUBSCRIPTION, use_local=False)
                for i in range(2)]

    assert tiers_sent() == ["fast", "fast"]
    monkeypatch.setattr("ouroboros.settings_integrity.skill_environ", lambda: {})
    assert tiers_sent() == ["", "fast"]


def test_search_leg_rechecks_the_api_choice_at_dispatch(fast_editor, role_client, isolated_settings):
    from ouroboros.llm_routing import resolve_target
    from ouroboros.search_routes import search_attempts, search_processing_preference

    model, backend = "OUROBOROS_WEBSEARCH_MODEL", "OUROBOROS_WEBSEARCH_BACKEND"
    raw = json.loads(isolated_settings.read_text(encoding="utf-8"))
    isolated_settings.write_text(json.dumps({**raw, model: HOME, backend: "auto"}), encoding="utf-8")
    read, _ = fast_editor
    meta = read()
    guard = {k: meta["tokens"][k] for k in (model, backend, ROLES)}
    guard["connection"] = next(row["revision"] for row in meta["connections"] if row["id"] == "openai")
    result = role_client.post("/api/settings", json={
        ROLES: {"websearch": "fast"}, "role_options": "websearch", "role_fast": "websearch",
        "if_unchanged": guard,
    })
    assert result.status_code == 200
    leg = {"source": "openai", "model": "primary"}
    [(_, tier, options)] = search_attempts({"source": "auto", "legs": [leg]})
    revision, _ = options["processing_connection"]
    assert tier == "fast" and revision
    target = resolve_target(HOME)
    assert target["dispatch_account"] != revision
    assert search_processing_preference(target, "primary", tier, options=options) == "fast"
    target["dispatch_account"] += "-changed"
    assert search_processing_preference(target, "primary", tier, options=options) == ""


def test_fast_on_a_remote_main_binds_the_trusted_engine_behind_its_name(isolated_settings):
    from ouroboros.delegate_start_claims import _recipient_digest
    from ouroboros.model_slots import WaitTier, moved_send_processing_options, resolve_processing_preference
    from ouroboros.remote_placement import processing_recipient, processing_recipients
    from ouroboros.remote_recipients import engines
    from tests._remote_recipient_fixtures import ENGINE, STORE_AGAIN, THERE, THERE_TOO, _settings as remote_settings
    from tests._task_settings_helpers import save_role_choices

    doc = remote_settings(THERE, **{ROLES: {"main": "fast"}})
    isolated_settings.write_text(json.dumps(doc), encoding="utf-8")
    proofs = save_role_choices({"main": (THERE, False)})
    recipient = _recipient_digest({"kind": "remote", "connection": ENGINE, **engines(doc)[ENGINE]})
    assert recipient and proofs["main"][-1] == processing_recipient(ENGINE, doc) == recipient
    assert processing_recipients(doc)[ENGINE] == recipient
    options = {}
    assert resolve_processing_preference("main", model=THERE_TOO, use_local=False, options=options) == "fast"
    assert options["processing_connection"] == ("remote:" + recipient, "")
    values = dict(model=THERE_TOO, use_local=False, processing_preference="fast", **options)
    wait = WaitTier(values)
    assert wait.on(values)["processing_preference"] == "fast"
    isolated_settings.write_text(json.dumps(remote_settings(THERE, **{ROLES: {"main": "economy"}})), encoding="utf-8")
    back = wait.on({**values, "processing_connection": None, "processing_preference": ""})

    def on_return():
        return moved_send_processing_options({}, back["processing_preference"], THERE_TOO, False, "main",
                                             previous=(HOME, False), connection=back["processing_connection"])

    assert on_return() == {"processing_preference": "fast", **options}
    replaced = remote_settings(THERE, trust=STORE_AGAIN)
    assert processing_recipient(ENGINE, replaced) != recipient
    isolated_settings.write_text(json.dumps(replaced), encoding="utf-8")
    assert not wait.on(values)["processing_preference"]
    assert not on_return()["processing_preference"]
    assert not processing_recipient(ENGINE, remote_settings(THERE, trust=None))
    assert not processing_recipient(ENGINE, remote_settings(THERE, enabled=False))


@pytest.mark.parametrize("role,launch", [("main", False), ("safety", False), ("light", True)])
def test_key_rotation_withholds_fast_without_editing_either_checker(role_client, isolated_settings, role, launch, monkeypatch):
    from ouroboros.model_slots import resolve_processing_preference
    from ouroboros.safety_config import SAFETY_RECHECK_MODEL_KEY, SAFETY_RECHECK_PROCESSING_KEY
    from ouroboros.safety_evidence import resolve_safety_second_check
    from tests._task_settings_helpers import save_role_choices

    doc = {MAIN: HOME, "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_MODEL_SAFETY": HOME if role == "safety" else "",
           "OPENAI_API_KEY": "synthetic-old", "TOTAL_BUDGET": 20, ROLES: {role: "fast"},
           SAFETY_RECHECK_MODEL_KEY: SAME_KEY, SAFETY_RECHECK_PROCESSING_KEY: "fast"}
    if launch:
        monkeypatch.setenv(ROLES, json.dumps(doc.pop(ROLES)))
    isolated_settings.write_text(json.dumps(doc), encoding="utf-8")
    save_role_choices({"safety_recheck": (SAME_KEY, False), **({} if launch else {role: (HOME, False)})})
    assert resolve_processing_preference("safety", model=HOME, use_local=False) == "fast"
    assert resolve_safety_second_check(doc)["processing"] == "fast"
    assert json.loads(isolated_settings.read_bytes())[SAFETY_RECHECK_PROCESSING_KEY] is None
    reply = role_client.post("/api/settings", json={"OPENAI_API_KEY": "synthetic-new"})
    assert reply.status_code == 200, reply.text
    disk = json.loads(isolated_settings.read_bytes())
    assert json.loads(disk[ROLES]) == {role: None} and disk[SAFETY_RECHECK_PROCESSING_KEY] is None
    assert disk["_role_acceleration"] == {role: "fast", "safety_recheck": "fast"}
    saved = read_settings_json_strict(isolated_settings)
    assert saved["OPENAI_API_KEY"] == "synthetic-new"
    assert json.loads(saved[ROLES]) == {role: "fast"} and saved[SAFETY_RECHECK_PROCESSING_KEY] == "fast"
    assert role_client.get("/api/settings").json()["_meta"]["role_fast_withheld"] == [role, "safety_recheck"]
    assert not resolve_processing_preference("safety", model=HOME, use_local=False)
    assert not resolve_safety_second_check(saved)["processing"]


@pytest.mark.parametrize("change,active", [({"label": "Renamed"}, True), ({"api_key": "new-synthetic"}, False),
                                            ({"enabled": False}, False)])
def test_named_key_edits_keep_the_declared_tier_and_only_its_own_confirmation(
        change, active, role_client, isolated_settings):
    from ouroboros.model_slots import resolve_processing_preference
    from tests._task_settings_helpers import save_role_choices

    row = {"name": "work", "kind": "openai", "label": "Work", "api_key": "old-synthetic",
           "api_surface": "chat_completions"}
    tiers = {"main": "fast", "vision": "economy"}
    doc = {MAIN: WORK_KEY, "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_MODEL_SAFETY": "",
           ROLES: tiers, "OUROBOROS_CONNECTIONS": [row], "TOTAL_BUDGET": 20}
    isolated_settings.write_text(json.dumps(doc), encoding="utf-8")
    save_role_choices({"main": (WORK_KEY, False)})
    assert resolve_processing_preference("safety", model=WORK_KEY, use_local=False) == "fast"
    reply = role_client.post("/api/settings", json={"OUROBOROS_CONNECTIONS": [{**row, **change}]})
    assert reply.status_code == 200, reply.text
    saved = read_settings_json_strict(isolated_settings)
    assert json.loads(saved[ROLES]) == tiers
    assert saved["OUROBOROS_CONNECTIONS"][0].items() >= change.items()
    assert role_client.get("/api/settings").json()["_meta"]["role_fast_withheld"] == ([] if active else ["main"])
    assert resolve_processing_preference("safety", model=WORK_KEY, use_local=False) == ("fast" if active else "")
