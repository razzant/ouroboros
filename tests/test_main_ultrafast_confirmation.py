"""Main Ultrafast confirmation proof across local subscription, local lane, API, launch and Safety permissions."""
from __future__ import annotations

import json

import pytest

from ouroboros import config, route_choice
from ouroboros.composer_cognition import chat_consent_word
from ouroboros.gateway.owner_effort import MAIN_BINDING_KEYS, chat_ultrafast_route
from ouroboros.model_slots import (
    MODEL_ACCOUNTS_KEY,
    MODEL_PROCESSING_PREFERENCES_KEY as ROLES,
    ProfileUltrafast,
    launch_fast_roles,
    moved_send_processing_options,
    processing_on_target,
    processing_tiers,
    resolve_processing_preference,
    send_processing_options,
)
from ouroboros.provider_connections import (
    live_connection_account,
    live_processing_revision,
    recorded_revisions,
    recorded_role_fast,
    settings_snapshot,
)
from ouroboros.room_choices import ProcessingTarget
from ouroboros.settings_integrity import read_settings_json_strict
from ouroboros.settings_launch_inputs import role_map_layer_key
from tests._settings_http import isolated_settings as isolated_settings
from tests._task_settings_helpers import save_role_choices
from tests.test_processing_payment_source import role_client as role_client

SUB_A, SUB_B = "claudexor::codex=gpt-6.1-sol", "claudexor::codex=gpt-6-astra"
API_HOME, API_WORK = "openai::gpt-6.1-a", "openai@work::gpt-6.1-a"
SAFETY_DOOR, SETTINGS_DOOR = "/api/owner/safety-model", "/api/settings"
BASE_DOC = {
    "OUROBOROS_RUNTIME_MODE": "pro", "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_MODEL_SAFETY": "",
    "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full", "TOTAL_BUDGET": 200,
}


def _meta(client, withheld: bool | None = None) -> dict:
    resp = client.get(SETTINGS_DOOR)
    assert resp.status_code == 200, resp.text
    meta = resp.json()["_meta"]
    if withheld is not None:
        assert meta.get("main_ultrafast_withheld") is withheld and "main" not in meta["role_fast_withheld"]
    return meta


def _cond(client, model: str, *, local: bool = False, pin: str = "", store: str = "", fp: str = "",
          connection: str = "", withheld: bool | None = None) -> dict:
    meta = _meta(client, withheld)
    cond = {key: meta["tokens"][key] for key in MAIN_BINDING_KEYS}
    cond["ultrafast"] = json.dumps([model, local, pin, store, fp])
    if connection:
        cond["connection"] = next(row["revision"] for row in meta["connections"] if row["id"] == connection)
    return cond


def _confirm(client, model: str, **kw) -> dict:
    return {"settings": {ROLES: {"main": "ultrafast"}}, "role_options": "main", "if_unchanged": _cond(client, model, **kw)}


@pytest.mark.parametrize("pin", ["", "chosen"], ids=["auto", "pinned"])
def test_local_subscription_and_local_lane_main_ultrafast_confirmation(
        role_client, isolated_settings, monkeypatch, pin):
    config.initialize_runtime_mode_baseline("pro")
    monkeypatch.setenv("OUROBOROS_MODEL", SUB_A)
    if pin:
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": pin}))
    profiles = {("codex", "chosen"): ("store-1", "fp-1"), ("codex", "other"): ("store-1", "fp-2")}
    monkeypatch.setattr("ouroboros.gateway.models.observed_profile",
                        lambda src, prof: profiles.get((src, prof)) if prof else None)
    isolated_settings.write_text(json.dumps({**BASE_DOC, ROLES: json.dumps({"main": "ultrafast"})}), encoding="utf-8")

    _meta(role_client, withheld=True)
    assert processing_tiers(config.load_settings()) == {"main": "", "default": ""}
    for role in ("main", "safety"):
        assert send_processing_options({}, SUB_A, False, role, account=pin) == {"processing_preference": ""}

    ev = {"pin": pin, "store": "store-1" if pin else "", "fp": "fp-1" if pin else ""}
    bad = role_client.post(SAFETY_DOOR, json=_confirm(role_client, SUB_B, withheld=True, **ev))
    assert bad.status_code == 400 and bad.json()["code"] == "main_binding_invalid" and not bad.json()["saved"]
    if pin:
        bad_fp = role_client.post(SAFETY_DOOR, json=_confirm(
            role_client, SUB_A, pin=pin, store="store-1", fp="stale-fp", withheld=True))
        assert bad_fp.status_code == 409 and bad_fp.json()["code"] == "settings_changed_elsewhere"

    assert role_client.post(SAFETY_DOOR, json=_confirm(role_client, SUB_A, withheld=True, **ev)).status_code == 200
    proof_a = ["ultrafast", SUB_A, "", pin, "claudexor", "", "codex"]
    assert recorded_role_fast(settings_snapshot()) == {"main": proof_a}
    assert "OUROBOROS_MODEL" not in read_settings_json_strict(isolated_settings)
    _meta(role_client, withheld=False)
    for role in ("main", "safety"):
        opts = send_processing_options({}, SUB_A, False, role, account=pin)
        assert opts == {"processing_preference": "ultrafast"} and isinstance(opts["processing_preference"], ProfileUltrafast)
        assert opts["processing_preference"].route == (SUB_A, False, pin)
        assert send_processing_options({}, SUB_B, False, role, account=pin) == {"processing_preference": ""}
        assert resolve_processing_preference(role, model=SUB_A, use_local=False,
                                             options={"model_account_override": "" if pin else "chosen"}) == ""

    assert role_client.post(SETTINGS_DOOR, json={"TOTAL_BUDGET": 321}).status_code == 200
    config.save_settings({**read_settings_json_strict(isolated_settings), "OUROBOROS_BG_WAKEUP_MIN": 750})
    assert recorded_role_fast(settings_snapshot()) == {"main": proof_a}
    assert "OUROBOROS_MODEL" not in read_settings_json_strict(isolated_settings)
    stale_a = _confirm(role_client, SUB_A, withheld=False, **ev)

    monkeypatch.setenv("OUROBOROS_MODEL", SUB_B)
    _meta(role_client, withheld=True)
    for role in ("main", "safety"):
        assert send_processing_options({}, SUB_B, False, role, account=pin) == {"processing_preference": ""}
    assert role_client.post(SETTINGS_DOOR, json={"TOTAL_BUDGET": 322}).status_code == 200
    assert "main" not in recorded_role_fast(settings_snapshot())
    assert role_client.post(SAFETY_DOOR, json=stale_a).status_code == 409
    assert role_client.post(SAFETY_DOOR, json=_confirm(role_client, SUB_B, withheld=True, **ev)).status_code == 200
    assert recorded_role_fast(settings_snapshot()) == {"main": ["ultrafast", SUB_B, "", pin, "claudexor", "", "codex"]}

    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "other"}))
    _meta(role_client, withheld=True)
    assert send_processing_options({}, SUB_B, False, "main", account="other") == {"processing_preference": ""}
    assert role_client.post(SAFETY_DOOR, json=_confirm(
        role_client, SUB_B, pin="other", store="store-1", fp="fp-2", withheld=True)).status_code == 200
    assert send_processing_options({}, SUB_B, False, "main", account="other") == {"processing_preference": "ultrafast"}

    monkeypatch.setenv("USE_LOCAL_MAIN", "true")
    _meta(role_client, withheld=True)
    assert send_processing_options({}, SUB_B, True, "main") == {"processing_preference": ""}
    assert role_client.post(SAFETY_DOOR, json=_confirm(role_client, SUB_B, local=True, withheld=True)).status_code == 200
    assert recorded_role_fast(settings_snapshot()) == {"main": ["ultrafast", SUB_B, "local", "", "local"]}
    assert send_processing_options({}, SUB_B, True, "main") == {"processing_preference": "ultrafast"}
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    _meta(role_client, withheld=True)
    assert send_processing_options({}, SUB_B, False, "main", account="other") == {"processing_preference": ""}


def test_api_main_ultrafast_confirmation_binds_connection_and_key_revisions(
        role_client, isolated_settings, monkeypatch):
    config.initialize_runtime_mode_baseline("pro")
    monkeypatch.setenv("OUROBOROS_MODEL", API_HOME)
    work_row = {"kind": "openai", "name": "work", "api_key": "fixture-work"}
    isolated_settings.write_text(json.dumps({
        **BASE_DOC, "OPENAI_API_KEY": "fixture-home", "OUROBOROS_CONNECTIONS": [work_row],
        ROLES: json.dumps({"main": "ultrafast"}),
    }), encoding="utf-8")

    _meta(role_client, withheld=True)
    for role in ("main", "safety"):
        assert send_processing_options({}, API_HOME, False, role) == {"processing_preference": ""}
    assert role_client.post(SAFETY_DOOR, json=_confirm(role_client, API_HOME, withheld=True)).status_code == 400
    assert role_client.post(SAFETY_DOOR, json=_confirm(
        role_client, API_HOME, connection="openai@work", withheld=True)).status_code == 400

    assert role_client.post(SAFETY_DOOR, json=_confirm(
        role_client, API_HOME, connection="openai", withheld=True)).status_code == 200
    rev_home = live_processing_revision(API_HOME)
    assert rev_home.startswith("api:openai#")
    assert recorded_role_fast(settings_snapshot()) == {"main": ["ultrafast", API_HOME, "", "", "openai", "", rev_home]}
    for role in ("main", "safety"):
        assert send_processing_options({}, API_HOME, False, role) == {
            "processing_preference": "ultrafast", "processing_connection": (rev_home, "")}
        assert send_processing_options({}, API_WORK, False, role) == {"processing_preference": ""}
    raw = live_connection_account(API_HOME)
    target = {"provider": "openai", "dispatch_account": raw, "sdk_account": {}}
    assert raw and raw != rev_home
    assert processing_on_target(target, "ultrafast", (rev_home, "")) == "ultrafast"
    assert processing_on_target(target, "ultrafast", (raw, "")) == ""
    assert processing_on_target({"provider": "openai", "dispatch_account": "api:openai#" + "0" * 32},
                                "ultrafast", (rev_home, "")) == ""

    monkeypatch.setenv("OPENAI_API_KEY", "fixture-launch-key")
    _meta(role_client, withheld=True)
    assert send_processing_options({}, API_HOME, False, "main") == {"processing_preference": ""}
    before = isolated_settings.read_bytes()
    refused = role_client.post(SAFETY_DOOR, json=_confirm(role_client, API_HOME, connection="openai", withheld=True))
    assert refused.status_code == 400 and refused.json()["code"] == "main_binding_invalid" and not refused.json()["saved"]
    assert "startup variables" in refused.text and isolated_settings.read_bytes() == before
    assert send_processing_options({}, API_HOME, False, "main") == {"processing_preference": ""}
    monkeypatch.delenv("OPENAI_API_KEY")
    _meta(role_client, withheld=False)  # refusal did not revoke the previously confirmed saved payer
    assert role_client.post(SAFETY_DOOR, json=_confirm(
        role_client, API_HOME, connection="openai", withheld=False)).status_code == 200

    monkeypatch.setenv("OUROBOROS_MODEL", API_WORK)
    _meta(role_client, withheld=True)
    for role in ("main", "safety"):
        assert send_processing_options({}, API_WORK, False, role) == {"processing_preference": ""}
    assert role_client.post(SETTINGS_DOOR, json={"TOTAL_BUDGET": 321}).status_code == 200
    assert "main" not in recorded_role_fast(settings_snapshot())
    assert role_client.post(SAFETY_DOOR, json=_confirm(
        role_client, API_WORK, connection="openai", withheld=True)).status_code == 400
    assert role_client.post(SAFETY_DOOR, json=_confirm(
        role_client, API_WORK, connection="openai@work", withheld=True)).status_code == 200
    rev_work = live_processing_revision(API_WORK)
    assert rev_work.startswith("api:openai@work#")
    assert recorded_role_fast(settings_snapshot()) == {
        "main": ["ultrafast", API_WORK, "", "", "openai", "work", rev_work]}
    assert send_processing_options({}, API_WORK, False, "main") == {
        "processing_preference": "ultrafast", "processing_connection": (rev_work, "")}
    assert send_processing_options({}, API_HOME, False, "main") == {"processing_preference": ""}
    stale_work = _confirm(role_client, API_WORK, connection="openai@work", withheld=False)

    config.save_settings({
        **read_settings_json_strict(isolated_settings),
        "OUROBOROS_CONNECTIONS": [{**work_row, "api_key": "fixture-work-2"}],
    })
    assert "openai@work" not in (recorded_revisions(settings_snapshot()) or {})
    assert "main" not in recorded_role_fast(settings_snapshot())
    _meta(role_client, withheld=True)
    assert role_client.post(SETTINGS_DOOR, json={"TOTAL_BUDGET": 322}).status_code == 200
    assert "main" not in recorded_role_fast(settings_snapshot())
    assert role_client.post(SAFETY_DOOR, json=stale_work).status_code == 409
    assert role_client.post(SAFETY_DOOR, json=_confirm(
        role_client, API_WORK, connection="openai@work", withheld=True)).status_code == 200
    rev_work_2 = live_processing_revision(API_WORK)
    assert rev_work_2.startswith("api:openai@work#") and rev_work_2 != rev_work
    assert moved_send_processing_options({}, "ultrafast", API_WORK, False, "main",
                                         previous=(API_WORK, False), connection=(rev_work, "")) == {
        "processing_preference": ""}


def test_launch_declared_main_ultrafast_is_separate_from_saved_proof(
        role_client, isolated_settings, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    for k, v in (("OUROBOROS_MODEL", SUB_A), ("OUROBOROS_MODEL_LIGHT", ""), ("OUROBOROS_MODEL_SAFETY", ""),
                 (ROLES, json.dumps({"main": "ultrafast"}))):
        monkeypatch.setenv(k, v)

    assert not isolated_settings.exists() and route_choice.role_fast_from_launch("main", tier="ultrafast") is True
    for role in ("main", "safety"):
        assert send_processing_options({}, SUB_A, False, role) == {"processing_preference": "ultrafast"}
    _meta(role_client, withheld=False)
    monkeypatch.setenv("OUROBOROS_MODEL", SUB_B)
    assert send_processing_options({}, SUB_B, False, "main") == {"processing_preference": "ultrafast"}

    isolated_settings.write_text(json.dumps(BASE_DOC), encoding="utf-8")
    save_role_choices({}, OPENAI_API_KEY="fixture-saved-key")
    monkeypatch.setenv("OUROBOROS_MODEL", API_HOME)
    rev = live_processing_revision(API_HOME)
    assert send_processing_options({}, API_HOME, False, "main") == {
        "processing_preference": "ultrafast", "processing_connection": (rev, "")}
    _meta(role_client, withheld=False)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-env-key")
    assert send_processing_options({}, API_HOME, False, "main") == {"processing_preference": ""}
    _meta(role_client, withheld=True)
    monkeypatch.delenv("OPENAI_API_KEY")

    monkeypatch.setenv("OUROBOROS_MODEL", SUB_A)
    for extra in ({ROLES: json.dumps({"main": "ultrafast"})},
                  {ROLES: json.dumps({"main": "ultrafast"}), role_map_layer_key(ROLES): True}):
        isolated_settings.write_text(json.dumps({**BASE_DOC, **extra}), encoding="utf-8")
        assert not launch_fast_roles(read_settings_json_strict(isolated_settings), tier="ultrafast")
        assert route_choice.role_fast_from_launch("main", tier="ultrafast") is False
        assert send_processing_options({}, SUB_A, False, "main") == {"processing_preference": ""}
        _meta(role_client, withheld=True)

    isolated_settings.write_text(json.dumps({
        **BASE_DOC, ROLES: json.dumps({"light": "economy"}), role_map_layer_key(ROLES): True,
    }), encoding="utf-8")
    assert route_choice.role_fast_from_launch("main", tier="ultrafast") is True
    assert send_processing_options({}, SUB_A, False, "main") == {"processing_preference": "ultrafast"}

    isolated_settings.write_text("{", encoding="utf-8")
    assert route_choice.role_fast_from_launch("main", tier="ultrafast") is False
    assert send_processing_options({}, SUB_A, False, "main") == {"processing_preference": ""}
    _meta(role_client, withheld=True)


def test_non_owner_settings_cannot_activate_withheld_main_ultrafast_for_safety_in_pro(
        role_client, isolated_settings, monkeypatch):
    config.initialize_runtime_mode_baseline("pro")
    monkeypatch.setenv(ROLES, json.dumps({"main": "ultrafast"}))
    isolated_settings.write_text(json.dumps({
        **BASE_DOC, "OUROBOROS_MODEL": SUB_A, ROLES: json.dumps({"main": "ultrafast"}),
    }), encoding="utf-8")

    before = isolated_settings.read_bytes()
    cond = _cond(role_client, SUB_A, withheld=True)
    for payload in ({ROLES: {"main": "ultrafast"}, "if_unchanged": cond},
                    {"TOTAL_BUDGET": 250, "if_unchanged": cond},
                    {"unset": [ROLES]}):
        refused = role_client.post(SETTINGS_DOOR, json=payload)
        assert refused.status_code == 400 and "owner-controlled" in refused.json()["error"], refused.text
        assert refused.json()["saved"] is False and isolated_settings.read_bytes() == before
        assert not recorded_role_fast(settings_snapshot())
        assert send_processing_options({}, SUB_A, False, "safety") == {"processing_preference": ""}

    assert role_client.post(SAFETY_DOOR, json=_confirm(role_client, SUB_A, withheld=True)).status_code == 200
    assert send_processing_options({}, SUB_A, False, "safety") == {"processing_preference": "ultrafast"}
    assert role_client.post(SETTINGS_DOOR, json={"unset": [ROLES]}).status_code == 200
    assert send_processing_options({}, SUB_A, False, "safety") == {"processing_preference": "ultrafast"}

    isolated_settings.write_text(json.dumps({
        **BASE_DOC, "OUROBOROS_MODEL": SUB_A, "OUROBOROS_MODEL_SAFETY": SUB_B,
        ROLES: json.dumps({"main": "ultrafast"}),
    }), encoding="utf-8")
    allowed = role_client.post(SETTINGS_DOOR, json={
        ROLES: {"main": "ultrafast"}, "if_unchanged": _cond(role_client, SUB_A, withheld=True),
    })
    assert allowed.status_code == 200, allowed.text
    assert send_processing_options({}, SUB_A, False, "main") == {"processing_preference": "ultrafast"}


def test_chat_ultrafast_route_requires_non_empty_connection_for_api():
    api_choice = {"kind": "model", "model": API_HOME, "use_local": False}
    sub_choice = {"kind": "model", "model": SUB_A, "use_local": False}
    assert chat_ultrafast_route({}, api_choice, chat_consent_word([API_HOME, False, ""], ""),
                                target=ProcessingTarget([API_HOME, False], "", "", "nonempty-token", "proc:0123456789ab:openai:env")) is None
    rev = "api:openai#" + "a" * 32
    assert chat_ultrafast_route({}, api_choice, chat_consent_word([API_HOME, False, ""], rev),
                                target=ProcessingTarget([API_HOME, False], rev, "", "nonempty-token", rev)) == (
        [API_HOME, False, ""], rev, "")
    assert chat_ultrafast_route({}, sub_choice, chat_consent_word([SUB_A, False, ""], ""),
                                target=ProcessingTarget([SUB_A, False], "", "", "nonempty-token", "")) == (
        [SUB_A, False, ""], "", "")


def test_ultrafast_cannot_follow_an_sdk_project_change_after_preparation(monkeypatch):
    from ouroboros.model_slots import processing_on_target
    from ouroboros.provider_connections import processing_revision

    monkeypatch.setenv("OPENAI_PROJECT_ID", "fixture-project-original")
    raw = "api:openai#" + "a" * 32
    prepared = (processing_revision(raw), "")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "fixture-project-replaced")
    target = {"provider": "openai", "dispatch_account": raw, "sdk_account": {"project": "fixture-project-original"}}
    assert processing_on_target(target, "ultrafast", prepared) == "ultrafast"
    changed = {**target, "default_headers": {"OpenAI-Project": "fixture-project-replaced"}}
    assert processing_on_target(changed, "ultrafast", prepared) == ""


@pytest.fixture
def sdk_main(role_client, isolated_settings, monkeypatch):
    config.initialize_runtime_mode_baseline("pro")
    monkeypatch.delenv("OPENAI_CUSTOM_HEADERS", raising=False)
    monkeypatch.setenv("OPENAI_PROJECT_ID", "fixture-project-A")
    monkeypatch.setenv("OPENAI_ORG_ID", "fixture-org-A")
    isolated_settings.write_text(json.dumps({
        **BASE_DOC, "OUROBOROS_MODEL": API_HOME, "OPENAI_API_KEY": "fixture-key", "OPENAI_API_SURFACE": "responses",
    }), encoding="utf-8")
    chosen = role_client.post(SAFETY_DOOR, json=_confirm(role_client, API_HOME, connection="openai"))
    assert chosen.is_success, chosen.text
    witness = recorded_role_fast(settings_snapshot())["main"][-1]
    assert witness.startswith("api:openai#") and witness != live_connection_account(API_HOME)
    return witness


@pytest.fixture(params=["helper", "nanny", "named"])
def inherited_api(request, sdk_main):
    from ouroboros.supervisor_route import capture_cognitive_route, with_work_tier
    from tests.test_available_subagents_runtime import _api_row, _session_row, _settings, _snapshot
    from tests.test_supervisor_route import parent

    settings = {**config.load_settings(), **_settings(_session_row(), _api_row("reader", API_HOME))}
    ctx = parent(active_model=API_HOME, route_choice=route_choice.following("main"))
    metadata = {"delegation_role": "subagent"}
    if request.param == "helper":
        source = with_work_tier(ctx, _snapshot(settings, "reader"), settings)
        metadata["configured_subagent"] = source
    else:
        leaf = metadata["configured_subagent"] = _snapshot(settings, "session-builder")
        selection = {"supervisor": "reader"} if request.param == "named" else {}
        source = capture_cognitive_route(ctx, leaf, settings, **selection)
        metadata["parent_cognitive_route"] = source
    assert source["processing_connection"] == sdk_main
    assert source["processing_chosen_on"] == [API_HOME, False, ""]
    role = "subagent:session-builder" if request.param == "nanny" else "subagent:reader"
    return json.loads(json.dumps(metadata)), role


def test_inherited_ultrafast_reaches_the_original_sdk_account(inherited_api, sdk_main):
    from ouroboros.llm_routing import resolve_target

    metadata, role = inherited_api
    options = send_processing_options(metadata, API_HOME, False, role)
    assert options == {"processing_preference": "ultrafast", "processing_connection": (sdk_main, "")}
    assert processing_on_target(resolve_target(API_HOME), "ultrafast", options["processing_connection"]) == "ultrafast"
    assert send_processing_options(metadata, "openai::other", False, role) == {"processing_preference": ""}


@pytest.mark.parametrize("change", ["OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "default"])
def test_inherited_ultrafast_cannot_move_before_dispatch(inherited_api, monkeypatch, change):
    from ouroboros.llm_routing import resolve_target

    metadata, role = inherited_api
    guard = send_processing_options(metadata, API_HOME, False, role)["processing_connection"]
    raw = live_connection_account(API_HOME)
    if change == "default":
        monkeypatch.delenv("OPENAI_ORG_ID")
        monkeypatch.delenv("OPENAI_PROJECT_ID")
    else:
        monkeypatch.setenv(change, "fixture-B")
    moved = resolve_target(API_HOME)
    assert moved["dispatch_account"] == raw
    assert processing_on_target(moved, "ultrafast", guard) == ""
    assert send_processing_options(metadata, API_HOME, False, role) == {"processing_preference": ""}


@pytest.mark.parametrize("choice", ["main", "fast", "ultrafast"])
def test_an_sdk_change_during_inheritance_cannot_supply_the_payer(sdk_main, monkeypatch, choice):
    from ouroboros import supervisor_route
    from ouroboros.subagent_runtime import run_processing
    from tests.test_available_subagents_runtime import _api_row, _settings, _snapshot
    from tests.test_supervisor_route import parent

    settings = {**config.load_settings(), **_settings(_api_row("reader", API_HOME))}
    ctx = parent(active_model=API_HOME, route_choice=route_choice.following("main"))
    if choice != "main":
        ctx.task_metadata["processing"] = route_choice.processing_carrier(
            "owner", choice, [API_HOME, False], connection=sdk_main)
    resolve = supervisor_route.work_tier

    def switch(*args):
        tier = resolve(*args)
        assert tier == ("ultrafast" if choice == "main" else choice)
        monkeypatch.setenv("OPENAI_PROJECT_ID", "fixture-project-B")
        return tier

    monkeypatch.setattr(supervisor_route, "work_tier", switch)
    actor = supervisor_route.with_work_tier(ctx, _snapshot(settings, "reader"), settings)
    assert actor["processing_chosen_on"] == [] and "processing_connection" not in actor
    assert run_processing(actor) == ""


@pytest.mark.parametrize("source", ["main", "direct"])
@pytest.mark.parametrize("change", ["same", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "default"])
def test_review_ultrafast_uses_the_prepared_sdk_account(sdk_main, monkeypatch, source, change):
    from ouroboros.review_execution import ApiChatReviewExecutor, ReviewAssignment
    from ouroboros.review_native_episode import NativeToolRoundReviewExecutor
    from ouroboros.review_records import ReviewRequest, ReviewSlot, apply_review_model_override
    from ouroboros.reviewer_slot_config import _delivery_slot, main_review_row
    from tests.test_review_pool import provider_call

    seat = (_delivery_slot(main_review_row(), role_hint="") if source == "main"
            else ReviewSlot("critic", API_HOME, processing_preference="ultrafast"))
    request = ReviewRequest(surface="plan", goal="Review", messages=[{"role": "user", "content": "Review"}])
    assignment = ReviewAssignment(request, seat)
    packet = ApiChatReviewExecutor(assignment)
    native = NativeToolRoundReviewExecutor(assignment)
    calls = [packet._kwargs(), native._chat_kwargs(request.messages, [], 8)]
    captured = packet.assignment.slot
    assert captured.held_processing.revision == sdk_main
    if change == "default":
        monkeypatch.delenv("OPENAI_ORG_ID")
        monkeypatch.delenv("OPENAI_PROJECT_ID")
    elif change != "same":
        monkeypatch.setenv(change, "fixture-B")
    expected = "ultrafast" if change == "same" else ""
    for kwargs in calls:
        assert kwargs["processing_preference"] == "ultrafast"
        assert kwargs["processing_connection"] == (sdk_main, "")
        assert provider_call(monkeypatch, kwargs)[3] == expected
    back = apply_review_model_override(captured, {seat.model_role: {
        "model": API_HOME, "use_local": False, "model_account_override": ""}})
    assert back.processing_preference == expected and back.held_processing == captured.held_processing
