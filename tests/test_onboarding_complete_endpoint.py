"""POST /api/onboarding/complete — the ONE atomic onboarding transaction (D-8).

These tests use the REAL persist path against an isolated settings file, so
"nothing was saved" is proved by the file on disk rather than by a mock that was
not called.
"""

from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros.config import apply_settings_to_env
from ouroboros.settings_setup_contract import ONBOARDING_COMPLETED_KEY
from ouroboros.subscription_install_presets import PRESET_MARKER_KEY
from ouroboros.configured_subagents import SUBAGENTS_RECEIPT_KEY, SUBAGENTS_SETTING
from ouroboros.settings_defaults import OPENROUTER_HELPER_DEFAULTS
from tests._onboarding_shared import (
    LIVE_SNAPSHOT, WIZARD_PAYLOAD, _PROVIDER_ENV, _pool, _profile, _routed, _row, onboarding as onboarding,
)

OPENROUTER_HELPERS = [model for _row_id, model, _use in OPENROUTER_HELPER_DEFAULTS]


# This pre-unified row appears only in negative tests of the retired account format.
def _native_account(harness, *, route="local_session", detected=True, enabled=True):
    return {
        "harness_id": harness,
        "native_credentials_enabled": enabled,
        "native_login_detected": detected,
        "identity": {"email": "owner@example.com", "plan": "claude_max"},
        "next_up": {"kind": "native", "route": route},
    }


def test_reopened_roster_preview_projects_only_its_comparison_assignments(onboarding, monkeypatch):
    from ouroboros.gateway import onboarding as gw_onboarding
    from ouroboros.remote_placement import COMPUTERS_KEY, NEW_SESSIONS_KEY

    def session(ident, pin, **placement):
        return {"subagent_id": ident, "recommended_use": "Reviews.", "review_eligible": True,
                "route": {"kind": "agent_session", "target_id": "codex=gpt-5.6-sol",
                          "credential_profile_id": pin, **placement}}

    roster = {"enabled": True, "items": [session("follows", "mac-a"), session("home", "mac-a"),
                                         session("old", "remote-a", engine="test-box")]}
    current = {NEW_SESSIONS_KEY: "test-box", COMPUTERS_KEY: json.dumps({"home": "local", "leftover": "other-box"}),
               "OUROBOROS_PROCESSING_PREFERENCE": "fast"}
    monkeypatch.setattr(gw_onboarding, "_prepared_settings", lambda _body, _read, _stored: (current, current, set(), {}, ""))
    monkeypatch.setattr(gw_onboarding, "install_catalog_kept", lambda _document: True)

    response = onboarding.client.post("/api/onboarding/subagents/preview",
                                      json={SUBAGENTS_SETTING: roster, "subscriptionsConnected": False})
    assert response.status_code == 200, response.text
    preview = response.json()
    assert preview["computers"] == {"new_sessions": "test-box", "agents": {"home": "local"}}
    assert preview["processing_preference"] == ""
    routes = {row["subagent_id"]: row["route"] for row in preview["available_subagents"]["items"]}
    assert "engine" not in routes["follows"] and "engine" not in routes["home"]
    assert (routes["old"]["engine"], routes["old"]["credential_profile_id"]) == ("test-box", "remote-a")
    assert onboarding.saved() == {} and onboarding.calls["snapshot"] == 0


_SETUP = {**WIZARD_PAYLOAD, "subscriptionsConnected": False}
_GUARD = "assignments_if_unchanged"


def _old_rows():
    """Two reviewers a PR-era roster saved on test-box and an unmarked helper on this computer: one model, so only
    the places tell them apart."""
    return [_row("kept", True, engine="test-box"), _row("twin", True, engine="test-box"), _row("home", False)]


def _install(onboarding, rows, **document):
    onboarding.settings_path.write_text(json.dumps({
        **WIZARD_PAYLOAD, ONBOARDING_COMPLETED_KEY: "2026-11-01T00:00:00+00:00",
        SUBAGENTS_SETTING: json.dumps({"enabled": True, "items": rows}), **document}), encoding="utf-8")


def _elsewhere(onboarding, **changes):
    """Another Settings window saves."""
    path = onboarding.settings_path
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **changes}), encoding="utf-8")


def _choose_tiers_elsewhere(tiers):
    """Another Settings window authors the tier map with the real writer, retiring the old global tier."""
    from ouroboros.gateway.owner_settings import _owner_update_settings
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as key

    _owner_update_settings(lambda live: {**live, key: json.dumps(tiers)}, authored_keys=(key,), allow_safety_lowering=True)


def _preview(onboarding, roster=None, guard=None, **draft):
    body = {**_SETUP, **draft, **({SUBAGENTS_SETTING: roster} if roster else {}), **({_GUARD: guard} if guard else {})}
    return onboarding.client.post("/api/onboarding/subagents/preview", json=body)


def _start(onboarding, preview, drop=(), edit=None, guard=True, **draft):
    """Start as the wizard sends it: the previewed rows less Keep one's ``drop``, none with a ``route.engine``."""
    items = [{**row, "route": {key: value for key, value in row["route"].items() if key != "engine"}}
             for row in preview["available_subagents"]["items"] if row["subagent_id"] not in drop]
    body = {**_SETUP, **draft, SUBAGENTS_SETTING: {"enabled": True, "items": edit(items) if edit else items},
            **({_GUARD: preview[_GUARD]} if guard else {})}
    return onboarding.client.post("/api/onboarding/complete", json=body)


def _saved_places(onboarding):
    saved = onboarding.saved()
    rows = {row["subagent_id"]: row for row in json.loads(saved[SUBAGENTS_SETTING])["items"]}
    return rows, json.loads(saved["OUROBOROS_SUBAGENT_COMPUTERS"])


def _stub_setup_read(monkeypatch, settings):
    """Isolate page tests that supply settings rather than exercise the settings reader."""
    from ouroboros.gateway import onboarding

    def read():
        return dict(settings), {}

    monkeypatch.setattr(onboarding, "_setup_read", read)


def _setup_state(onboarding) -> dict:
    """The wizard's initial state as the real bootstrap serves it (``onboarding_host._live_setup``), its tier read
    (``TIERS_READ_FIELD``) and any kept old tier (``retainedTier``) included."""
    from ouroboros.gateway import onboarding_host

    app = Starlette(routes=[Route("/api/onboarding/bootstrap", endpoint=onboarding_host.api_onboarding_bootstrap)])
    app.state.drive_root = onboarding.settings_path.parent
    with TestClient(app) as client:
        return client.get("/api/onboarding/bootstrap").json()["bootstrap"]["initialState"]


def _tier_read(onboarding) -> dict:
    """The bootstrap guard on access and tier changes."""
    from ouroboros.settings_setup_contract import TIERS_READ_FIELD

    return {TIERS_READ_FIELD: _setup_state(onboarding)[TIERS_READ_FIELD]}


@pytest.mark.parametrize("light", ["", WIZARD_PAYLOAD["OUROBOROS_MODEL"]], ids=["follow", "independent"])
def test_recovery_preview_and_start_keep_the_old_tier_on_the_light_route_they_show(onboarding, monkeypatch, light):
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers, PROCESSING_PREFERENCE_KEY as legacy

    monkeypatch.setenv(tiers, '{"main": "economy"}')
    onboarding.settings_path.write_text(json.dumps({**WIZARD_PAYLOAD, legacy: "fast",
        "OUROBOROS_MODEL_LIGHT": "" if light else WIZARD_PAYLOAD["OUROBOROS_MODEL"]}), encoding="utf-8")
    state = _setup_state(onboarding)
    # Setup keeps the launch map and the legacy fill separate. Only the read goes back to the host.
    assert state["retainedTier"] == {"tier": "fast", "launch": {"main": "economy"}}
    draft = {"OUROBOROS_MODEL_LIGHT": light, "propose_models": [], **_tier_read(onboarding)}
    response = _preview(onboarding, **draft)
    assert response.status_code == 200, response.text
    preview = response.json()
    rows = {row["subagent_id"]: row for row in preview["available_subagents"]["items"]}
    assert rows["primary-builder"]["processing_preference"] == "economy"
    if light:  # The role keeps the old tier. Its scout has no acceleration of its own.
        assert not rows["fast-scout"].get("processing_preference")
    else:
        assert "fast-scout" not in rows

    response = _start(onboarding, preview, **draft)
    assert response.status_code == 200, response.text
    saved = onboarding.saved()
    assert saved[legacy] == "fast" and tiers not in saved and saved["OUROBOROS_MODEL_LIGHT"] == light
    assert {row["subagent_id"]: row.get("processing_preference") for row in json.loads(saved[SUBAGENTS_SETTING])["items"]} == {
        ident: row.get("processing_preference") for ident, row in rows.items()}


@pytest.mark.parametrize("started_with_light", [False, True], ids=["choose-default", "choose-fast"])
def test_recovery_explicit_tier_that_matches_bootstrap_is_a_choice(onboarding, monkeypatch, started_with_light):
    from ouroboros.config import serialize_settings
    from ouroboros.gateway.onboarding import _setup_read
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers, PROCESSING_PREFERENCE_KEY as legacy
    from ouroboros.settings_setup_contract import TIERS_READ_FIELD

    monkeypatch.setenv(tiers, '{"main": "standard"}')
    model = WIZARD_PAYLOAD["OUROBOROS_MODEL"]
    # Settle both boot upgrades first. A malformed read must save no tier.
    onboarding.settings_path.write_text(serialize_settings({**WIZARD_PAYLOAD, legacy: "fast",
        "OUROBOROS_MODEL_LIGHT": model if started_with_light else "",
        "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full"}), encoding="utf-8")
    bootstrap_map = json.loads(_setup_read()[0][tiers])
    draft = {"OUROBOROS_MODEL_LIGHT": "" if started_with_light else model, "propose_models": [], **_tier_read(onboarding)}
    unchanged = _preview(onboarding, **draft)
    assert unchanged.status_code == 200, unchanged.text
    before = onboarding.settings_path.read_bytes()
    for malformed in (None, 1, [draft[TIERS_READ_FIELD]]):  # a tier read is the bootstrap's text, as served
        bad = {**draft, TIERS_READ_FIELD: malformed, tiers: bootstrap_map}
        assert _preview(onboarding, **bad).status_code == 400
        assert _start(onboarding, unchanged.json(), **bad).status_code == 400
        assert onboarding.settings_path.read_bytes() == before
    # Sent beside its read, the map is the owner's even where it equals that read: Light keeps the tier it showed,
    # Default or Fast, and the old tier retires. A map is a JSON object or its text.
    draft[tiers] = json.dumps(bootstrap_map) if started_with_light else bootstrap_map
    chosen = _preview(onboarding, **draft)
    assert chosen.status_code == 200, chosen.text
    response = _start(onboarding, chosen.json(), **draft)
    assert response.status_code == 200, response.text
    saved = onboarding.saved()
    assert legacy not in saved and json.loads(saved[tiers]) == bootstrap_map
    assert saved["OUROBOROS_MODEL_LIGHT"] == draft["OUROBOROS_MODEL_LIGHT"]


def _choose_light_fast(onboarding, connection):
    """Choose Light's tier in Settings, with the guards of the connection on that page."""
    from ouroboros.gateway.onboarding import _setup_read
    from ouroboros.gateway.owner_settings import connection_revision, setting_tokens
    from ouroboros.gateway.safety_settings import api_owner_safety_model
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers

    effective, stored = _setup_read()
    guard = setting_tokens(stored, ["OUROBOROS_MODEL_LIGHT", "USE_LOCAL_LIGHT", tiers], effective=effective)
    guard["connection"] = connection_revision(stored, connection, effective=effective)
    path = "/api/owner/safety-model"
    app = Starlette(routes=[Route(path, api_owner_safety_model, methods=["POST"])])
    app.state.drive_root = onboarding.settings_path.parent
    with TestClient(app, headers={"X-Ouroboros-Surface": "app", "X-Ouroboros-Actor": "owner"}) as client:
        response = client.post(path, json={"settings": {tiers: {"light": "fast"}}, "role_options": "light",
                                           "role_fast": "light", "if_unchanged": guard})
    assert response.status_code == 200, response.text


@pytest.mark.parametrize("race", ["before-start", "before-lock"])
def test_start_keeps_fast_only_where_settings_confirmed_it_and_rejects_a_stale_read(onboarding, monkeypatch, race):
    from ouroboros.gateway import onboarding as gateway
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers, resolve_processing_preference

    model = WIZARD_PAYLOAD["OUROBOROS_MODEL"]
    old = {"main": "fast", "light": "fast"}
    onboarding.settings_path.write_text(json.dumps({
        **WIZARD_PAYLOAD, "OUROBOROS_MODEL_LIGHT": model, tiers: old,
        "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full", ONBOARDING_COMPLETED_KEY: "2026-12-01T00:00:00Z",
    }), encoding="utf-8")
    url = "/api/onboarding/complete"
    # An older client echoes its whole map. Neither that nor another Start is a new Fast choice.
    for guarded in (False, True):
        guard = _tier_read(onboarding) if guarded else {}
        echoed = onboarding.client.post(url, json={**guard, tiers: old})
        assert echoed.status_code == 200, echoed.text
        assert json.loads(onboarding.saved()[tiers]) == old
        assert all(not resolve_processing_preference(role, model=model, use_local=False, options={})
                   for role in ("main", "light"))
    _choose_light_fast(onboarding, "openrouter")
    shown = _tier_read(onboarding)
    assert onboarding.client.post(url, json=shown).status_code == 200
    assert _tier_read(onboarding) == shown
    assert not resolve_processing_preference("main", model=model, use_local=False, options={})
    assert resolve_processing_preference("light", model=model, use_local=False, options={}) == "fast"
    before = onboarding.settings_path.read_bytes()
    persist = gateway._persist

    def choose_before_lock(*args, **kwargs):
        _choose_light_fast(onboarding, "openrouter")
        return persist(*args, **kwargs)

    if race == "before-start":
        _choose_light_fast(onboarding, "openrouter")
    else:
        monkeypatch.setattr(gateway, "_persist", choose_before_lock)
    refused = onboarding.client.post(url, json={**shown, tiers: {}})
    assert (refused.status_code, refused.json()["code"], refused.json()["saved"]) == (409, "tiers_changed_elsewhere", False)
    assert _tier_read(onboarding) != shown and onboarding.settings_path.read_bytes() == before


@pytest.mark.parametrize("from_launch", [False, True], ids=["saved", "launch"])
def test_setup_replaces_a_key_then_only_a_new_choice_in_settings_enables_fast(onboarding, monkeypatch, from_launch):
    import os
    from functools import partial

    from ouroboros.config import load_settings
    from ouroboros.llm_routing import resolve_target
    from ouroboros.model_slots import (
        MODEL_PROCESSING_PREFERENCES_KEY as tiers, processing_on_target, resolve_processing_preference,
    )
    from ouroboros.provider_connections import processing_account
    from ouroboros.server_runtime import apply_runtime_provider_defaults, start_settings
    from ouroboros.settings_integrity import process_shadows, skill_environ, task_settings_scope, task_settings_snapshot
    from ouroboros.transport_custody import apply_processing_preference

    # Restore the function imported before the fixture installed its projection recorder.
    monkeypatch.setattr("ouroboros.config.apply_settings_to_env", apply_settings_to_env)
    monkeypatch.delenv("OPENAI_API_SURFACE", raising=False)
    monkeypatch.delenv("OUROBOROS_CONNECTIONS", raising=False)
    model = "openai::gpt-api"
    initial = {**WIZARD_PAYLOAD, "OPENROUTER_API_KEY": "", "OPENAI_API_KEY": "fixture-original",
               "OPENAI_API_SURFACE": "chat_completions", "OUROBOROS_MODEL": model,
               "OUROBOROS_MODEL_LIGHT": model, "OUROBOROS_MODEL_FALLBACKS": "",
               tiers: {"main": "fast", "light": "fast"}, ONBOARDING_COMPLETED_KEY: "2026-12-01T00:00:00Z",
               "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full"}
    if from_launch:
        monkeypatch.setenv("OPENAI_API_KEY", initial.pop("OPENAI_API_KEY"))
    onboarding.settings_path.write_text(json.dumps(initial), encoding="utf-8")
    boot, unread = start_settings(partial(load_settings, migrate=True))
    assert not unread
    apply_settings_to_env(apply_runtime_provider_defaults(boot)[0])
    assert os.environ["OPENAI_API_KEY"] == "fixture-original"
    assert skill_environ().get("OPENAI_API_KEY") == ("fixture-original" if from_launch else None)
    assert ("OPENAI_API_KEY" in onboarding.saved()) == (not from_launch)
    worker = task_settings_snapshot(boot, os.environ, launch_shadows=process_shadows())
    _choose_light_fast(onboarding, "openai")
    assert resolve_processing_preference("light", model=model, use_local=False, options={}) == "fast"
    # Repeat setup sends only the replacement key and the original read, with no tier or roster edit.
    draft = {"OPENAI_API_KEY": "fixture-next", **_tier_read(onboarding)}
    response = onboarding.client.post("/api/onboarding/subagents/preview", json=draft)
    assert response.status_code == 200, response.text
    preview = response.json()
    rows = preview["available_subagents"]["items"]
    assert [(row["subagent_id"], row.get("processing_preference")) for row in rows] == [
        ("primary-builder", None), ("review-1", None)]
    started = onboarding.client.post("/api/onboarding/complete", json=draft)
    assert started.status_code == 200, started.text
    saved = onboarding.saved()
    assert saved["OPENAI_API_KEY"] == os.environ["OPENAI_API_KEY"] == "fixture-next"
    assert "OPENAI_API_KEY" not in skill_environ()
    assert not saved.get(SUBAGENTS_SETTING)
    assert all(not resolve_processing_preference(role, model=model, use_local=False, options={})
               for role in ("main", "light"))
    _choose_light_fast(onboarding, "openai")
    assert not resolve_processing_preference("main", model=model, use_local=False, options={})
    options = {}
    tier = resolve_processing_preference("light", model=model, use_local=False, options=options)
    assert tier == "fast"
    target = resolve_target(model, require_configured=True)
    assert target["api_key"] == "fixture-next" and target["dispatch_account"].startswith("api:openai#")
    assert options["processing_connection"] == (processing_account(target), "")
    target["processing_preference"] = processing_on_target(target, tier, options["processing_connection"])
    payload = {}
    apply_processing_preference(target, payload)
    assert payload == {"service_tier": "priority"}
    if from_launch:
        # A task started before Start retains the original environment but reads the new route.
        with task_settings_scope(worker):
            assert skill_environ()["OPENAI_API_KEY"] == "fixture-original"
            old_options = {}
            assert resolve_processing_preference("light", model=model, use_local=False, options=old_options) == "fast"
            fresh = resolve_target(model, require_configured=True)
            assert fresh["api_key"] == "fixture-next" and "dispatch_account" not in fresh
            binding = old_options["processing_connection"]
            assert fresh["connection_document"].startswith("document:")
            assert processing_on_target(fresh, "fast", binding) == "fast"
            assert not processing_on_target({**fresh, "connection_document": "unproven:changed"}, "fast", binding)
            assert not processing_on_target({**fresh, "connection_document": "document:other"}, "fast", binding)
        # A fresh server can start with another operator key. The saved key still wins.
        monkeypatch.setattr("ouroboros.route_health._session_boot_id", lambda: "restarted")
        monkeypatch.setenv("OPENAI_API_KEY", "fixture-other-launch")
        restarted, unread = start_settings(partial(load_settings, migrate=True))
        assert not unread
        apply_settings_to_env(apply_runtime_provider_defaults(restarted)[0])
        after = {}
        assert resolve_processing_preference("light", model=model, use_local=False, options=after) == "fast"
        assert after == options and resolve_target(model)["api_key"] == "fixture-next"


def test_reopening_setup_preserves_a_saved_factory_fast_catalog_and_its_fingerprint(onboarding):
    from hashlib import sha256

    from ouroboros.config import load_settings
    from ouroboros.configured_subagents import configured_subagents_fingerprint, resolve_configured_subagents
    from ouroboros.model_slots import resolve_processing_preference
    from ouroboros.reviewer_slot_config import review_pool_rows

    # Saved bytes from the former policy. Rebuilding these rows with today's compiler loses their own Fast.
    model = "openai::gpt-api"
    route = {"kind": "api_model", "target_id": model}
    old = {"enabled": True, "items": [
        {"subagent_id": "primary-builder", "recommended_use": "Build.", "route": route,
         "processing_preference": "fast"},
        {"subagent_id": "review-1", "recommended_use": "Review.", "route": route, "effort": "high",
         "processing_preference": "fast", "review_eligible": True, "minted_from": "factory_default"},
    ]}
    text = json.dumps(old, separators=(",", ":"))
    fingerprint = sha256(text.encode()).hexdigest()
    receipt = {"source": "onboarding_default", "available_subagents": old,
               "available_subagents_fingerprint": fingerprint}
    draft = {"OPENROUTER_API_KEY": "", "OUROBOROS_MODEL": model, "OUROBOROS_MODEL_LIGHT": model}
    onboarding.settings_path.write_text(json.dumps({
        **WIZARD_PAYLOAD, **draft, "OPENAI_API_KEY": "fixture-original", "OPENAI_API_SURFACE": "chat_completions",
        "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"main": "fast"}, "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full",
        SUBAGENTS_SETTING: text, SUBAGENTS_RECEIPT_KEY: json.dumps(receipt),
        ONBOARDING_COMPLETED_KEY: "2026-12-01T00:00:00Z"}), encoding="utf-8")
    loaded = load_settings()
    prior = resolve_configured_subagents(loaded)
    assert prior.source == "onboarding_default" and configured_subagents_fingerprint(prior.config) == fingerprint
    assert [row.processing_preference for row in prior.config.items] == ["fast", "fast"]
    assert [row.processing_preference for row in review_pool_rows(loaded)] == [""]
    preview = onboarding.client.post("/api/onboarding/subagents/preview", json={})
    assert preview.status_code == 200, preview.text
    assert preview.json()["available_subagents"] == old
    started = onboarding.client.post("/api/onboarding/complete", json={})
    assert started.status_code == 200, started.text
    saved = onboarding.saved()
    assert saved[SUBAGENTS_SETTING] == text
    current = json.loads(saved[SUBAGENTS_RECEIPT_KEY])
    assert current["available_subagents"] == old and current["available_subagents_fingerprint"] == fingerprint
    reopened = load_settings()
    restored = resolve_configured_subagents(reopened)
    assert restored.config == prior.config and configured_subagents_fingerprint(restored.config) == fingerprint
    assert [row.processing_preference for row in review_pool_rows(reopened)] == [""]
    assert not resolve_processing_preference("main", model=model, use_local=False, options={})
    edited = json.loads(text)
    edited["items"][1]["processing_preference"] = "economy"
    changed = resolve_configured_subagents({**loaded, SUBAGENTS_SETTING: json.dumps(edited)})
    assert changed.source == "configured" and configured_subagents_fingerprint(changed.config) != fingerprint


@pytest.mark.parametrize("echo", [False, True])
def test_setup_shows_both_fast_twins_but_keeps_only_the_confirmed_choice(onboarding, echo):
    from ouroboros.remote_placement import AGENT_FAST, agent_fast_status, bind_agent_fast

    # An older writer chose Fast again for one of two saved helpers, leaving stale evidence beside it.
    _install(onboarding, [{**_row(key, False), "processing_preference": "fast"} for key in ("kept", "old")])
    saved = onboarding.saved()
    for key in ("kept", "old"):
        bind_agent_fast(saved, key, {})
    roster = json.loads(saved[SUBAGENTS_SETTING])
    roster["items"][1]["processing_preference"] = "fast"
    saved[SUBAGENTS_SETTING] = json.dumps(roster)
    _elsewhere(onboarding, **saved)

    # Repeat Start omits the roster. A legacy echo must also leave this reviewer-free pair intact.
    preview = _preview(onboarding)
    assert preview.status_code == 200, preview.text
    assert [row["processing_preference"] for row in preview.json()["available_subagents"]["items"]] == ["fast", "fast"]
    assert AGENT_FAST not in preview.text and saved[AGENT_FAST]["kept"]["choice_id"] not in preview.text
    done = _start(onboarding, preview.json()) if echo else onboarding.client.post("/api/onboarding/complete", json={})
    assert done.status_code == 200, done.text
    current = onboarding.saved()
    assert current[AGENT_FAST] == {"kept": saved[AGENT_FAST]["kept"]}
    assert [row["processing_preference"] for row in json.loads(current[SUBAGENTS_SETTING])["items"]] == ["", "fast"]
    assert agent_fast_status(current) == {"kept": "active", "old": "unbound"}


def test_start_refuses_a_tier_read_another_save_moved_until_setup_reads_again(onboarding, monkeypatch):
    """A changed tier read refuses Start with or without a map. A fresh read starts."""
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers, PROCESSING_PREFERENCE_KEY as legacy
    from ouroboros.settings_setup_contract import TIERS_READ_FIELD

    monkeypatch.delenv(tiers, raising=False)
    onboarding.settings_path.write_text(json.dumps({**WIZARD_PAYLOAD, legacy: "fast",
        "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full"}), encoding="utf-8")
    draft = {"propose_models": [], **_tier_read(onboarding)}
    preview = _preview(onboarding, **draft)
    assert preview.status_code == 200, preview.text
    _choose_tiers_elsewhere({"main": "economy"})
    assert legacy not in onboarding.saved()
    before = onboarding.settings_path.read_bytes()
    for chosen in ({}, {tiers: {"main": "fast"}}):
        refused = _start(onboarding, preview.json(), **draft, **chosen)
        assert (refused.status_code, refused.json()["code"], refused.json()["saved"]) == (409, "tiers_changed_elsewhere", False)
        assert "Reload this page" in refused.json()["error"]
        assert onboarding.settings_path.read_bytes() == before
    # Reload saved agents refreshes the roster guard, but only reloading the page refreshes tiers.
    agents = _preview(onboarding, **draft)
    assert agents.status_code == 200, agents.text
    assert agents.json()[_GUARD] != preview.json()[_GUARD]
    refused = _start(onboarding, agents.json(), **draft)
    assert (refused.status_code, refused.json()["code"]) == (409, "tiers_changed_elsewhere")
    assert onboarding.settings_path.read_bytes() == before
    fresh = _tier_read(onboarding)  # the page loaded again
    assert fresh[TIERS_READ_FIELD] != draft[TIERS_READ_FIELD]
    draft.update(fresh)
    again = _preview(onboarding, **draft)
    assert again.status_code == 200, again.text
    response = _start(onboarding, again.json(), **draft)
    assert response.status_code == 200, response.text
    assert json.loads(onboarding.saved()[tiers]) == {"main": "economy"}


def test_start_refuses_when_an_identical_saved_map_loses_its_effective_vision_fill(onboarding, monkeypatch):
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers, PROCESSING_PREFERENCE_KEY as legacy
    from ouroboros.settings_setup_contract import TIERS_READ_FIELD

    vision = "OUROBOROS_MODEL_VISION"
    monkeypatch.setenv(vision, "google/gemini-4-hydrogen")
    monkeypatch.delenv(tiers, raising=False)
    saved_map = {"main": "standard", "vision": ""}
    onboarding.settings_path.write_text(json.dumps({**WIZARD_PAYLOAD, legacy: "fast", tiers: saved_map,
        "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full"}), encoding="utf-8")
    shown = _setup_state(onboarding)
    assert shown["modelProcessingPreferences"] == {**saved_map, "vision": "fast"}
    draft = {vision: shown["visionModel"], "OUROBOROS_MODEL_LIGHT": "", "propose_models": [],
             TIERS_READ_FIELD: shown[TIERS_READ_FIELD]}
    _elsewhere(onboarding, OUROBOROS_MAX_WORKERS=8)
    assert _tier_read(onboarding) == {TIERS_READ_FIELD: shown[TIERS_READ_FIELD]}
    preview = _preview(onboarding, **draft)
    assert preview.status_code == 200, preview.text

    _choose_tiers_elsewhere(saved_map)  # Settings retires the old key without changing the saved map itself
    saved = onboarding.saved()
    assert legacy not in saved and json.loads(saved[tiers]) == saved_map
    assert not _setup_state(onboarding)["modelProcessingPreferences"].get("vision")
    before = onboarding.settings_path.read_bytes()
    refused = _start(onboarding, preview.json(), **draft)
    assert (refused.status_code, refused.json()["code"], refused.json()["saved"]) == (409, "tiers_changed_elsewhere", False)
    assert onboarding.settings_path.read_bytes() == before

    draft.update(_tier_read(onboarding))
    again = _preview(onboarding, **draft)
    assert again.status_code == 200, again.text
    response = _start(onboarding, again.json(), **draft)
    assert response.status_code == 200, response.text


def test_start_keeps_its_tier_read_when_an_unrelated_save_only_drops_redundant_legacy_tier(onboarding, monkeypatch):
    from ouroboros.gateway.owner_settings import _owner_update_settings
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers, PROCESSING_PREFERENCE_KEY as legacy

    monkeypatch.delenv(tiers, raising=False)
    monkeypatch.delenv("OUROBOROS_MODEL_VISION", raising=False)
    saved_map = {"main": "standard", "vision": ""}
    onboarding.settings_path.write_text(json.dumps({**WIZARD_PAYLOAD, legacy: "fast", tiers: saved_map,
        "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_MODEL_VISION": "", "OUROBOROS_MODEL_SAFETY": "",
        "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full"}), encoding="utf-8")
    token = _tier_read(onboarding)
    draft = {"propose_models": [], **token}
    shown = _setup_state(onboarding)["modelProcessingPreferences"]
    preview = _preview(onboarding, **draft)
    assert preview.status_code == 200, preview.text

    _owner_update_settings(lambda live: {**live, "OUROBOROS_MAX_WORKERS": 8})
    saved = onboarding.saved()
    assert legacy not in saved and json.loads(saved[tiers]) == saved_map
    assert _setup_state(onboarding)["modelProcessingPreferences"] == shown
    assert _tier_read(onboarding) == token
    started = _start(onboarding, preview.json(), **draft)
    assert started.status_code == 200, started.text


def test_start_refuses_changed_launch_input_hidden_by_the_current_tier_fill(onboarding, monkeypatch):
    from ouroboros.config import serialize_settings
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers, PROCESSING_PREFERENCE_KEY as legacy

    safety = "OUROBOROS_MODEL_SAFETY"
    onboarding.settings_path.write_text(serialize_settings({**WIZARD_PAYLOAD, legacy: "fast", safety: WIZARD_PAYLOAD["OUROBOROS_MODEL"],
        "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full"}), encoding="utf-8")
    monkeypatch.setenv(tiers, '{"main":"standard"}')
    token = _tier_read(onboarding)
    draft = {safety: "", "propose_models": [], **token}
    shown = _setup_state(onboarding)["modelProcessingPreferences"]
    preview = _preview(onboarding, **draft)
    assert preview.status_code == 200, preview.text

    monkeypatch.setenv(tiers, '{"main":"standard","safety":"fast"}')
    assert _setup_state(onboarding)["modelProcessingPreferences"] == shown
    assert _tier_read(onboarding) != token
    before = onboarding.settings_path.read_bytes()
    refused = _start(onboarding, preview.json(), **draft)
    assert (refused.status_code, refused.json()["code"], refused.json()["saved"]) == (409, "tiers_changed_elsewhere", False)
    assert onboarding.settings_path.read_bytes() == before


def test_onboarding_subscription_proposals_are_applied_before_projecting_the_retained_tier(onboarding, monkeypatch):
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers, PROCESSING_PREFERENCE_KEY as legacy

    monkeypatch.setenv(tiers, '{"main": "standard"}')
    onboarding.settings_path.write_text(json.dumps({legacy: "economy"}), encoding="utf-8")
    model = "claudexor::codex=gpt-5.6-sol"
    onboarding.calls["snapshot_payload"] = {**LIVE_SNAPSHOT, "model_catalog": [
        {"value": model, "id": "gpt-5.6-sol", "source_id": "codex", "is_default": True}]}
    main, light = "OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT"
    response = _preview(onboarding, subscriptionsConnected=True, propose_models=[main, light],
                        **{main: "", light: "", "OPENROUTER_API_KEY": ""}, **_tier_read(onboarding))
    assert response.status_code == 200, response.text
    preview = response.json()
    assert preview["model_settings"] == {main: model, light: model}
    # The proposed Light serves itself, so the old tier fills it as Start would read it.
    scout = next(row for row in preview["available_subagents"]["items"] if row["subagent_id"] == "fast-scout")
    assert scout["route"]["target_id"] == model and scout["processing_preference"] == "economy"


def test_the_preview_places_every_old_row_by_what_is_saved_for_its_id(onboarding):
    rows = [*_old_rows(), _row("old", True, "remote-a", engine="lab")]
    _install(onboarding, rows, OUROBOROS_SUBAGENT_COMPUTERS=json.dumps({"home": "local", "leftover": "other-box"}),
             OUROBOROS_NEW_SESSIONS_COMPUTER="test-box", OUROBOROS_PROCESSING_PREFERENCE="fast")
    document = onboarding.settings_path.read_bytes()
    places = {"home": "local", "kept": "test-box", "twin": "test-box", "old": "lab"}

    saved = _preview(onboarding).json()
    assert saved["computers"] == {"new_sessions": "test-box", "agents": places}
    assert saved["processing_preference"] == "" and saved[_GUARD]
    routes = {row["subagent_id"]: row["route"] for row in saved["available_subagents"]["items"]}
    assert (routes["old"]["engine"], routes["old"]["credential_profile_id"]) == ("lab", "remote-a")
    assert "engine" not in routes["kept"] and "engine" not in routes["home"]

    # The same agents as a draft sends them: engine-less, one with its Source edited, one with a pin chosen anew.
    edited = {**_row("kept", True), "route": {"kind": "agent_session", "target_id": "claude=claude-opus-5-5",
                                            "credential_profile_id": ""}}
    draft = {"enabled": True, "items": [edited, _row("twin", True), _row("home", False), _row("old", True, "new-pin")]}
    shown = _preview(onboarding, draft, guard=saved[_GUARD])
    assert shown.status_code == 200, shown.text
    shown = shown.json()
    assert shown["computers"]["agents"] == places, "the place follows the stable id, not the posted copy"
    assert _GUARD not in shown, "a draft's answer vouches for nothing"
    assert all("engine" not in row["route"] for row in shown["available_subagents"]["items"]), \
        "a pin chosen anew is this computer's, never lab's account"
    assert onboarding.settings_path.read_bytes() == document and onboarding.calls["snapshot"] == 0


def test_keep_one_on_an_old_roster_saves_the_genuine_duplicate_removal_and_every_place(onboarding):
    _install(onboarding, _old_rows())  # no safety key: the startup migration before Start rewrites the file
    preview = _preview(onboarding).json()

    done = _start(onboarding, preview, drop=("twin",))

    assert done.status_code == 200, done.text
    rows, computers = _saved_places(onboarding)
    assert list(rows) == ["kept", "home"]
    assert all("engine" not in row["route"] for row in rows.values())
    assert computers["kept"] == "test-box" and "home" not in computers


# One model field's inputs as the editor receives them: (text,), a pick from the source's list (text, the exact route it
# binds) or a paste (text, None, "insertFromPaste"). `openai::opaque` is a fictitious Codex id whose head names a provider.
_PICKED = ("openai::opaque", "claudexor::codex=openai::opaque")


@pytest.mark.parametrize(("stored", "steps", "target", "pinned"), [
    ("claudexor::codex=a::b", [("a::b (local)",)], "claudexor::codex=a::b (local)", False),
    ("claudexor::codex=a::b", [("a::b (local)",), ("a::b",), ("",), ("a::b",)], "claudexor::codex=a::b", True),
    # Picked anew (the saved id is `a::b`), drawn again without its account, emptied, its head typed, pasted back (#3404).
    ("claudexor::codex=a::b",
     [_PICKED, ("openai::opaque (local)",), ("",), ("openai:",), ("openai::",), ("openai::opaque", None, "insertFromPaste")],
     "claudexor::codex=openai::opaque", True),
    # A full route pasted over that id is the route it spells, never nested under Codex.
    ("claudexor::codex=a::b", [_PICKED, ("claudexor::codex=gpt-5.6-terra", None, "insertFromPaste")],
     "claudexor::codex=gpt-5.6-terra", True),
    ("claudexor:: codex =  openai::opaque", [("openai::edited=x::y (local)",), ("",), ("openai::",), ("openai::edited=x::y",)],
     "claudexor::codex=openai::edited=x::y", True),
], ids=["local", "subscription", "picked-emptied-retyped", "full-route-pasted", "managed-boundary-whitespace"])
def test_start_saves_the_draft_route_with_only_its_applicable_pin(onboarding, stored, steps, target, pinned):
    row = _row("reviewer", True, "mac-pin", kind="api_model", target_id=stored)
    _install(onboarding, [row])
    done, requests, responses = _through_the_real_client(onboarding, _SETUP, steps=steps)

    assert done["first"] is True and "receipt" in done["start"], done
    assert len(requests) == 2
    assert responses[0]["available_subagents"]["items"][0]["route"]["credential_profile_id"] == "mac-pin"
    assert requests[1][_GUARD] == responses[0][_GUARD]
    expected = {"kind": "api_model", "target_id": target, **({"credential_profile_id": "mac-pin"} if pinned else {})}
    assert requests[1][SUBAGENTS_SETTING]["items"][0]["route"] == expected
    saved = json.loads(onboarding.saved()[SUBAGENTS_SETTING])["items"][0]["route"]
    assert saved["target_id"] == expected["target_id"]
    assert saved.get("credential_profile_id", "") == expected.get("credential_profile_id", "")


def test_an_old_row_edited_in_setup_is_still_saved_on_its_computer(onboarding):
    _install(onboarding, _old_rows())
    preview = _preview(onboarding).json()

    def source_edit(items):
        return [{**items[0], "route": {"kind": "agent_session", "target_id": "claude=claude-opus-5-5",
                                      "credential_profile_id": ""}}, *items[1:]]

    done = _start(onboarding, preview, edit=source_edit)

    assert done.status_code == 200, done.text
    rows, computers = _saved_places(onboarding)
    assert rows["kept"]["route"]["target_id"] == "claude=claude-opus-5-5"
    assert computers["kept"] == "test-box", "the writer keeps the place by id, as the preview compared it"


@pytest.mark.parametrize(("elsewhere", "persisted"), [
    ({"OUROBOROS_SUBAGENT_COMPUTERS": json.dumps({"home": "lab"})},
     lambda saved, rows, computers: (computers["home"], computers["kept"], computers["twin"]) == ("lab", "test-box", "test-box")),
    ({"OUROBOROS_NEW_SESSIONS_COMPUTER": "lab"}, lambda saved, rows, computers: saved["OUROBOROS_NEW_SESSIONS_COMPUTER"] == "lab"),
    ({SUBAGENTS_SETTING: json.dumps({"enabled": True, "items": [*_old_rows()[:2], _row("home", False, "mac-b")]})},
     lambda saved, rows, computers: rows["home"]["route"]["credential_profile_id"] == "mac-b"),
    ({"_agent_processing_revisions": {"home": "a" * 32}},
     lambda saved, rows, computers: saved["_agent_processing_revisions"]["home"] == "a" * 32),
], ids=["agent-engine", "default-engine", "account", "same-tier-reselected"])
def test_a_selection_whose_assignment_moved_before_start_is_refused_and_a_fresh_read_saves(onboarding, elsewhere, persisted):
    _install(onboarding, _old_rows())
    preview = _preview(onboarding).json()
    _elsewhere(onboarding, **elsewhere)
    document = onboarding.settings_path.read_bytes()

    refused = _start(onboarding, preview, drop=("twin",))

    assert refused.status_code == 409, refused.text
    assert (refused.json()["code"], refused.json()["saved"]) == ("settings_changed_elsewhere", False)
    assert onboarding.settings_path.read_bytes() == document and onboarding.calls["supervisor"] == 0
    # A draft built on that read is refused by the preview alike; a read without the draft starts over.
    stale = _preview(onboarding, preview["available_subagents"], guard=preview[_GUARD])
    assert (stale.status_code, stale.json()["code"]) == (409, "settings_changed_elsewhere")
    fresh = _preview(onboarding).json()
    assert fresh[_GUARD] != preview[_GUARD]
    done = _start(onboarding, fresh)
    assert done.status_code == 200, done.text
    rows, computers = _saved_places(onboarding)  # the migrated kept/twin ids joined the map legitimately
    assert list(rows) == ["kept", "twin", "home"]
    assert persisted(onboarding.saved(), rows, computers), "the other window's change survived the fresh Start"


def test_a_stale_draft_meets_the_reload_answer_before_its_placements_are_judged(onboarding):
    _install(onboarding, _old_rows())
    preview = _preview(onboarding).json()
    _elsewhere(onboarding, OUROBOROS_SUBAGENT_COMPUTERS=json.dumps({"kept": "local"}))  # kept now runs where home does

    refused = _start(onboarding, preview, drop=("twin",))
    unguarded = _start(onboarding, preview, drop=("twin",), guard=False)

    assert (refused.status_code, refused.json()["code"]) == (409, "settings_changed_elsewhere")
    assert unguarded.status_code == 400 and "runs the same engine" in unguarded.json()["error"]


def test_a_first_run_start_carrying_its_preview_read_saves(onboarding):
    done = _start(onboarding, _preview(onboarding).json())

    assert done.status_code == 200, done.text
    assert onboarding.saved()[SUBAGENTS_SETTING]


def test_a_first_run_start_stands_on_the_automatic_roster_its_preview_read(onboarding):
    """With no saved roster the read is of the automatic one. The language setup saves on its way leaves it in place;
    access saved by another window moves it, so the old selection is refused and a fresh read starts."""
    from ouroboros.gateway.owner_settings import _owner_update_settings

    preview, language = _preview(onboarding).json(), "OUROBOROS_UI_LANGUAGE"
    _owner_update_settings(lambda live: {**live, language: "ru"}, authored_keys=(language,))
    assert _preview(onboarding).json()[_GUARD] == preview[_GUARD]
    _elsewhere(onboarding, ANTHROPIC_API_KEY="sk-ant-present-key")
    document = onboarding.settings_path.read_bytes()

    refused = _start(onboarding, preview)

    assert (refused.status_code, refused.json()["code"]) == (409, "settings_changed_elsewhere"), refused.text
    assert onboarding.settings_path.read_bytes() == document and onboarding.calls["supervisor"] == 0
    done = _start(onboarding, _preview(onboarding).json())
    assert done.status_code == 200, done.text


def test_the_guard_covers_only_the_active_assignment_keys(onboarding):
    without = _preview(onboarding).json()[_GUARD]
    with_tier = _preview(onboarding, OUROBOROS_PROCESSING_PREFERENCE="fast").json()[_GUARD]

    assert set(without) == set(with_tier) and "OUROBOROS_PROCESSING_PREFERENCE" not in without and len(with_tier) == 3


@pytest.mark.parametrize("invalid", [
    *({_GUARD: value} for value in (None, "stale", {}, {SUBAGENTS_SETTING: "x", "ultrafast": "[]"})),
    {"agent_fast": "home"}, {"agent_processing": "home"}, {"role_fast": "main"},
    {"fast_bind_id": "a" * 32}, {"_agent_fast": {}}, {"_agent_processing_revisions": {}},
])
def test_setup_refuses_invalid_guards_and_settings_controls_before_any_write(onboarding, invalid):
    for url in ("/api/onboarding/complete", "/api/onboarding/subagents/preview"):
        response = onboarding.client.post(url, json={**_SETUP, **invalid})
        assert response.status_code == 400, response.text
        assert response.json()["saved"] is False
    assert not onboarding.settings_path.exists()


def test_a_drafts_own_engine_never_overrides_the_saved_one_and_shows_only_for_a_row_not_on_disk(onboarding):
    # home shares the stale name: were the draft's engine to win for the id on disk, kept would look like home.
    _install(onboarding, _old_rows(), OUROBOROS_SUBAGENT_COMPUTERS=json.dumps({"home": "stale-box"}))
    read = _preview(onboarding).json()
    stale = _row("kept", True, engine="stale-box")  # an id on disk: its saved place wins
    extra = _row("extra", True, "p-1", engine="lab-2")  # not on disk: shown as supplied, saved nowhere
    shown = _preview(onboarding, {"enabled": True, "items": [stale, _row("twin", True), _row("home", False), extra]},
                     guard=read[_GUARD])
    assert shown.status_code == 200, shown.text
    shown = shown.json()
    routes = {row["subagent_id"]: row["route"] for row in shown["available_subagents"]["items"]}
    assert (routes["extra"]["engine"], routes["extra"]["credential_profile_id"]) == ("lab-2", "p-1")
    assert "engine" not in routes["kept"] and shown["computers"]["agents"]["kept"] == "test-box"
    assert "extra" not in shown["computers"]["agents"]
    # Start with the stale copy and Keep one's removal: validated and saved on the saved place.
    done = onboarding.client.post("/api/onboarding/complete", json={
        **_SETUP, SUBAGENTS_SETTING: {"enabled": True, "items": [stale, _row("home", False)]}, _GUARD: read[_GUARD]})
    assert done.status_code == 200, done.text
    rows, computers = _saved_places(onboarding)
    assert list(rows) == ["kept", "home"] and computers["kept"] == "test-box"


_CONNECTED = {"subscriptionsConnected": True}


def _install_apart(onboarding):
    """Two reviewers of one model, one on this computer and one saved on test-box beside the roster: only where they
    run tells them apart, so they are no copies for Keep one to take."""
    _install(onboarding, [_row("here", True), _row("there", True)],
             OUROBOROS_SUBAGENT_COMPUTERS=json.dumps({"there": "test-box"}))


@pytest.mark.parametrize("damage", ["cut-short", "not-an-object"])
def test_a_present_document_that_cannot_be_read_is_no_fresh_install_for_the_preview_or_start(onboarding, damage):
    """Only an absent document is new (#3404). A saved roster whose file no longer reads as an object is shown as no
    factory catalog and has nothing written over it: the preview and Start refuse before any engine read, and an
    absent document still previews as a fresh install."""
    _install_apart(onboarding)
    damaged = onboarding.settings_path.read_bytes()[:-1] if damage == "cut-short" else b"[]"
    onboarding.settings_path.write_bytes(damaged)

    for url in ("/api/onboarding/subagents/preview", "/api/onboarding/complete"):
        response = onboarding.client.post(url, json={**_SETUP, **_CONNECTED})
        assert response.status_code == 409, response.text
        assert (response.json()["code"], response.json()["saved"]) == ("settings_unreadable", False)
        assert "available_subagents" not in response.json()

    assert onboarding.settings_path.read_bytes() == damaged
    assert (onboarding.calls["snapshot"], onboarding.calls["supervisor"]) == (0, 0)
    onboarding.settings_path.unlink()  # control: an absent document is a fresh install
    fresh = _preview(onboarding)
    assert fresh.status_code == 200, fresh.text
    assert fresh.json()[_GUARD] and fresh.json()["available_subagents"]["items"]


def test_a_read_failing_after_the_guard_never_shows_the_saved_reviewers_as_defaults_or_folds_their_computers(
        onboarding, monkeypatch):
    """Reopened setup with subscriptions connected and an API Main (#3404); every read of the file after the one the
    guard takes fails, as a file cut short does. The guard, the install's own roster and where each agent runs are
    that one read: the first preview shows the saved reviewers, not the factory ones; going on without programs keeps
    them apart instead of moving both onto Main for Keep one to take as copies; Start saves both on their computers."""
    from ouroboros.gateway import owner_settings

    _install_apart(onboarding)
    good, real_tokens = onboarding.settings_path.read_bytes(), owner_settings.setting_tokens

    def tokens_then_unreadable(document, keys, *, raw=None, effective=None):
        answer = real_tokens(document, keys, raw=raw, effective=effective)
        onboarding.settings_path.write_bytes(good[:-1])
        return answer

    def previewed(roster=None, guard=None, **draft):
        monkeypatch.setattr(owner_settings, "setting_tokens", tokens_then_unreadable)
        try:
            response = _preview(onboarding, roster, guard, **_CONNECTED, **draft)
        finally:
            monkeypatch.setattr(owner_settings, "setting_tokens", real_tokens)
            onboarding.settings_path.write_bytes(good)
        assert response.status_code == 200, response.text
        return response.json()

    first = previewed()
    ids = [row["subagent_id"] for row in first["available_subagents"]["items"]]
    assert ids == ["here", "there"], "the saved reviewers, never the factory catalog"
    assert first["computers"]["agents"] == {"there": "test-box"} and first[_GUARD]
    use_main = previewed(first["available_subagents"], first[_GUARD], skipSubscriptionPresets=True)
    routes = {row["subagent_id"]: (row["route"]["kind"], row["route"]["target_id"])
              for row in use_main["available_subagents"]["items"]}
    saved = {"here": ("agent_session", "codex=gpt-5.6-sol"), "there": ("agent_session", "codex=gpt-5.6-sol")}
    assert routes == saved, "the install's own reviewers stay as saved: neither is moved onto Main"
    assert use_main["computers"]["agents"] == {"there": "test-box"}, "Keep one compares them where they run: no copy"
    assert onboarding.calls["snapshot"] == 1, "the first preview read the engine, the one without programs none"

    done = _start(onboarding, {**use_main, _GUARD: first[_GUARD]}, skipSubscriptionPresets=True, **_CONNECTED)

    assert done.status_code == 200, done.text
    rows, computers = _saved_places(onboarding)
    assert list(rows) == ["here", "there"] and computers == {"there": "test-box"}


def test_a_start_whose_deciding_read_fails_writes_nothing_and_its_retry_keeps_every_computer(onboarding, monkeypatch):
    """Start's deciding read follows its fingerprint (#3404). Read as a fresh install's defaults, a failed one would
    pass the guard and the fingerprint, both still true of the file, and write those defaults over the saved
    computers. It refuses instead, and a retry once the file reads saves both reviewers where they run."""
    from ouroboros.gateway import onboarding as gw_onboarding

    _install_apart(onboarding)
    preview = _preview(onboarding, **_CONNECTED)
    assert preview.status_code == 200, preview.text
    preview, real_digest, held = preview.json(), gw_onboarding.settings_document_digest, {}

    def fingerprint_then_unreadable_until_the_lock():
        if "bytes" in held:  # the lock's own check: the file reads again, unchanged
            onboarding.settings_path.write_bytes(held["bytes"])
            return real_digest()
        held["bytes"], digest = onboarding.settings_path.read_bytes(), real_digest()
        onboarding.settings_path.write_bytes(held["bytes"][:-1])  # the read deciding the save meets a cut file
        return digest

    monkeypatch.setattr(gw_onboarding, "settings_document_digest", fingerprint_then_unreadable_until_the_lock)
    refused = _start(onboarding, preview, **_CONNECTED)

    assert (refused.status_code, refused.json()["code"], refused.json()["saved"]) == (409, "settings_unreadable", False)
    assert onboarding.settings_path.read_bytes() == held["bytes"][:-1], "nothing was written over the file"
    assert onboarding.calls["supervisor"] == 0
    monkeypatch.setattr(gw_onboarding, "settings_document_digest", real_digest)
    onboarding.settings_path.write_bytes(held["bytes"])
    done = _start(onboarding, preview, **_CONNECTED)
    assert done.status_code == 200, done.text
    rows, computers = _saved_places(onboarding)
    assert list(rows) == ["here", "there"] and computers == {"there": "test-box"}


REPO = Path(__file__).resolve().parents[1]
_CLIENT = r"""
import readline from 'node:readline';
import { createAgentsStep, postCompletion } from './web/modules/onboarding_agents_step.js';
import { accessEditorDom } from './web/tests/helpers/subagents_editor.js';
const lines = readline.createInterface({ input: process.stdin })[Symbol.asyncIterator]();
const next = async () => JSON.parse((await lines.next()).value);
const { draft, steps } = await next();
const exchange = async (path, body, headers = { 'Content-Type': 'application/json' }) => {
    process.stdout.write(JSON.stringify({ path, body, headers }) + String.fromCharCode(10));
    return next();
};
const dom = accessEditorDom();
const editorOnly = { getElementById: (id) => (id === 'onboarding-available-subagents' ? dom.doc.getElementById(id) : null) };
const step = createAgentsStep({ doc: editorOnly, previewPayload: () => draft, previewTransport: async (payload) => {
    const { status, response } = await exchange('/api/onboarding/subagents/preview', JSON.stringify(payload));
    if (status !== 200) throw Object.assign(new Error('refused'), { body: response });
    return response;
} });
const done = { first: await step.refreshSubagentsPreview() };
if (!steps) {
    const ids = () => step.availableSubagents.items.map((row) => row.subagent_id);
    done.skip = await step.setWithout({ skip: true });
    done.again = await step.refreshSubagentsPreview({ force: true });
    done.before = ids();
    done.copies = dom.pool['copies-text'].textContent;
    dom.toolbar.keepOne.emit('click');
    done.kept = ids();
} else {
    // One input per step, as the field delivers it: typed text, a pick with the exact route it binds, or a paste. The
    // row is looked up afresh each time: an input may have drawn it again.
    for (const [value, selectionValue, inputType] of steps) {
        dom.row(0).querySelector('[data-subagent-field="model"]').emit('input', value,
            { ...(selectionValue ? { detail: { selectionValue } } : {}), ...(inputType ? { inputType } : {}) });
    }
    const payload = { ...draft, OUROBOROS_SUBAGENTS: step.availableSubagents, ...step.assignmentGuard };
    done.start = await postCompletion('/api/onboarding/complete', payload, async (path, { body, headers }) => {
        const { status, response } = await exchange(path, body, headers);
        return { status, ok: status === 200, json: async () => response };
    });
}
step.detach();
process.stdout.write(JSON.stringify({ done }) + String.fromCharCode(10), () => process.exit(0));
"""


def _through_the_real_client(onboarding, draft, *, steps=None):
    """Run the setup editor against the real ASGI preview and completion endpoints."""
    node = subprocess.Popen(["node", "--input-type=module", "-e", _CLIENT], cwd=REPO, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
    timer = threading.Timer(90, node.kill)
    timer.start()
    requests, responses = [], []
    try:
        node.stdin.write(json.dumps({"draft": draft, "steps": steps}) + "\n")
        node.stdin.flush()
        for line in node.stdout:
            if not line.startswith("{"):
                continue
            message = json.loads(line)
            if "done" in message:
                return message["done"], requests, responses
            requests.append(json.loads(message["body"]))
            reply = onboarding.client.post(message["path"], content=message["body"], headers=message["headers"])
            data = reply.json()
            responses.append(data)
            node.stdin.write(json.dumps({"status": reply.status_code, "response": data}) + "\n")
            node.stdin.flush()
        raise AssertionError(f"the client ended without a result: {node.stderr.read()}")
    finally:
        timer.cancel()
        try:
            node.stdin.close()
        except BrokenPipeError:
            pass  # Node may already have closed its read end.
        try:
            node.wait(timeout=5)
        except subprocess.TimeoutExpired:
            node.kill()
            node.wait(timeout=5)
            raise


def test_going_on_without_helpers_leaves_a_saved_list_then_keep_one_through_the_real_client_and_endpoint(onboarding):
    # An old-format remote row (lab, with its pin) beside a local row of the same pin, and a genuine duplicate pair. The
    # list is saved, so going on without programs leaves its reviewers alone, and the page never sends it back.
    _install(onboarding, [_row("kept", True, engine="test-box"), _row("twin", True, engine="test-box"),
                          _row("old", True, "remote-a", engine="lab"), _row("mac", True, "remote-a")])
    done, requests, responses = _through_the_real_client(onboarding, _SETUP)

    assert (done["first"], done["skip"], done["again"]) == (True, True, True)
    assert [request["skipSubscriptionPresets"] for request in requests] == [False, True, True]
    assert not any("OUROBOROS_SUBAGENTS" in request or _GUARD in request for request in requests)
    shown = responses[1]["available_subagents"]["items"]
    assert [(row["subagent_id"], row["review_eligible"]) for row in shown] == [
        ("kept", True), ("twin", True), ("old", True), ("mac", True)]
    assert responses[1][_GUARD] == responses[0][_GUARD], "Start sends the read the list came from"
    returned = {row["subagent_id"]: row["route"] for row in shown}
    assert (returned["old"]["engine"], returned["old"]["credential_profile_id"]) == ("lab", "remote-a")
    assert "engine" not in returned["mac"] and "engine" not in returned["kept"]
    assert responses[1]["computers"]["agents"] == {"kept": "test-box", "twin": "test-box", "old": "lab"}
    assert done["before"] == ["kept", "twin", "old", "mac"]
    assert done["copies"].startswith("Subagents 1 and 2 are copies of one model")
    assert done["kept"] == ["kept", "old", "mac"], "only the genuine duplicate leaves; the remote row stays"


@pytest.mark.parametrize("guarded", [True, False], ids=["with-guard", "control-without"])
def test_an_assignment_rotated_after_the_early_check_is_refused_only_by_the_late_check(onboarding, monkeypatch, guarded):
    from ouroboros.gateway import onboarding as gw_onboarding

    _install(onboarding, _old_rows())
    preview = _preview(onboarding).json()
    early, rotations = [], []
    check, build = gw_onboarding._assignments_refusal, gw_onboarding._configured_owner_draft

    def early_check(body):
        early.append(check(body))
        return early[-1]

    def rotate_after_the_early_check(*args, **kwargs):
        built = build(*args, **kwargs)
        _elsewhere(onboarding, OUROBOROS_NEW_SESSIONS_COMPUTER="lab")  # a real write, before the digest and the read
        rotations.append(True)
        return built

    monkeypatch.setattr(gw_onboarding, "_assignments_refusal", early_check)
    monkeypatch.setattr(gw_onboarding, "_configured_owner_draft", rotate_after_the_early_check)
    answer = _start(onboarding, preview, drop=("twin",), guard=guarded)

    assert rotations == [True]
    saved = onboarding.saved()
    assert saved["OUROBOROS_NEW_SESSIONS_COMPUTER"] == "lab"
    if guarded:
        assert early == [None], "the early check saw the unrotated document"
        assert answer.status_code == 409, answer.text
        assert (answer.json()["code"], answer.json()["saved"]) == ("settings_changed_elsewhere", False)  # not the digest's onboarding_state_changed
        assert [row["subagent_id"] for row in json.loads(saved[SUBAGENTS_SETTING])["items"]] == ["kept", "twin", "home"]
        assert onboarding.calls["supervisor"] == 0
    else:
        assert answer.status_code == 200, answer.text  # the digest was taken after the rotation: only if_unchanged guards
        assert [row["subagent_id"] for row in json.loads(saved[SUBAGENTS_SETTING])["items"]] == ["kept", "home"]


@pytest.mark.parametrize("launch_only", [False, True])
def test_fresh_install_applies_the_preset_in_one_write(onboarding, monkeypatch, launch_only):
    from ouroboros import config
    from ouroboros.gateway import owner_settings

    launch_key = "OUROBOROS_MODEL_MAX_CONCURRENCY"
    monkeypatch.delenv(launch_key, raising=False)
    if launch_only:
        monkeypatch.setenv(launch_key, "7")
    documents = []
    atomic_write = owner_settings.write_text_atomic

    def observe_write(path, text, **how):
        atomic_write(path, text, **how)
        if Path(path) == onboarding.settings_path:
            documents.append(json.loads(text))

    monkeypatch.setattr(owner_settings, "write_text_atomic", observe_write)
    response = onboarding.client.post(
        "/api/onboarding/complete",
        json={**WIZARD_PAYLOAD, "subscriptionsConnected": True},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["ok"] is True
    assert body["preset"]["applied"] is True
    assert body["preset"]["reason"] == "applied"
    assert body["preset"]["harnesses"] == ["claude", "codex"]
    assert onboarding.calls["snapshot"] == 1  # exactly ONE daemon read

    saved = onboarding.saved()
    assert documents == [saved]
    assert saved[PRESET_MARKER_KEY] == "4"
    assert "OUROBOROS_SUBAGENT_HARNESS" not in saved
    effective = config.load_settings()
    assert effective["OUROBOROS_SUBAGENT_HARNESS"] == ""
    assert launch_key not in saved
    if launch_only:
        assert str(effective[launch_key]) == "7"
    available = json.loads(saved[SUBAGENTS_SETTING])
    # One list: the actors are Auto rows (the owner's effort range decides), the connected
    # OpenRouter's helpers among them, so the review seats keep their pinned levels on minted
    # rows of their own (the scope seat merges into the codex reviewer row); no advisory seat
    # exists, and no lane key is written.
    assert [(row["route"]["target_id"], row.get("review_eligible", False)) for row in available["items"]] == [
        ("claude=claude-opus-5-5", False), ("codex=gpt-5.6-sol", False), ("openai/gpt-5.6-luna", False),
        *((model, False) for model in OPENROUTER_HELPERS),
        ("claude=claude-opus-5-5", True), ("codex=gpt-5.6-sol", True),
    ]
    assert all("name" not in row for row in available["items"])  # retired (1=A)
    assert [row.get("effort") for row in available["items"]] == [None] * 6 + ["medium", "medium"]
    receipt = json.loads(saved[SUBAGENTS_RECEIPT_KEY])
    assert receipt["available_subagents_fingerprint"]
    assert receipt["review_pool"] == [row["subagent_id"] for row in available["items"][6:]]
    assert "OUROBOROS_REVIEWER_SLOTS" not in saved
    # Everything else of the transaction landed in the SAME file.
    assert saved["OUROBOROS_RUNTIME_MODE"] == "advanced"
    assert saved["OPENROUTER_API_KEY"] == WIZARD_PAYLOAD["OPENROUTER_API_KEY"]
    assert saved["OUROBOROS_SAFETY_MODE"] == "light"  # fresh-install default
    # D-2: the preset leaves the API Main and the wizard's blank Light alone.
    assert saved["OUROBOROS_MODEL"] == "openai/gpt-5.6-luna"
    assert saved["OUROBOROS_MODEL_LIGHT"] == effective["OUROBOROS_MODEL_LIGHT"] == ""
    assert onboarding.calls["supervisor"] == 1


def test_antigravity_install_succeeds_without_inventing_reviewer_seats(onboarding):
    onboarding.calls["snapshot_payload"] = {
        "daemon": {"state": "running"},
        "harnesses": [{
            "id": "agy", "status": "ok", "enabled": True,
            "models": [
                {"id": "gemini-3.8-flash-low"},
                {"id": "gemini-3.8-flash-medium"},
                {"id": "gemini-3.8-flash-high"},
            ],
        }],
        "profiles": {
            "profiles": [_profile("agy", "google-owner", kind="oauth_token")], "harnessAccounts": [],
            "accountPools": [_pool("agy", {"kind": "profile", "profileId": "google-owner"})],
        },
    }

    response = onboarding.client.post(
        "/api/onboarding/complete",
        json={**WIZARD_PAYLOAD, "subscriptionsConnected": True},
    )

    assert response.status_code == 200, response.text
    saved = onboarding.saved()
    items = json.loads(saved[SUBAGENTS_SETTING])["items"]
    assert items[0]["route"] == {
        "kind": "agent_session",
        "target_id": "agy=gemini-3.8-flash-high",
        "credential_profile_id": "",
    }
    # The review lanes are retired (PR-3): the onboarding authors no lane key at all.
    assert "OUROBOROS_REVIEWER_SLOTS" not in saved


def test_daemon_unavailable_persists_nothing_and_keeps_the_wizard_open(onboarding):
    onboarding.calls["snapshot_payload"] = {
        "daemon": {"state": "unreachable", "last_error": "connect_failed: boom"},
        "harnesses": [], "profiles": {},
    }

    response = onboarding.client.post(
        "/api/onboarding/complete",
        json={**WIZARD_PAYLOAD, "subscriptionsConnected": True},
    )

    assert response.status_code == 503, response.text
    body = response.json()
    assert body["code"] == "daemon_unavailable"
    assert body["can_skip"] is True
    assert body["saved"] is False
    assert "could not set up my helpers" in body["error"]
    # NOTHING was written: no settings file, no supervisor, no env projection.
    assert not onboarding.settings_path.exists()
    assert onboarding.calls["supervisor"] == 0
    assert onboarding.calls["env"] == []


def test_snapshot_read_that_never_answers_is_a_typed_timeout_not_a_hang(onboarding, monkeypatch):
    """Issue #464: the owner pressed the final save and the button stayed on
    "Saving..." forever because the ONE Claudexor snapshot read blocked inside
    the owned-daemon manager. The read is bounded by the config SSOT; a read
    that outlives the bound answers the same skippable 503 the dead-engine
    case does, and nothing is written."""
    import threading
    import time

    import ouroboros.config as config
    import ouroboros.gateway.onboarding as gw_onboarding

    monkeypatch.setattr(config, "get_onboarding_snapshot_timeout_sec", lambda: 1)
    monkeypatch.setattr(gw_onboarding, "_snapshot_inflight", None)
    release = threading.Event()

    def _wedged_read():
        release.wait(30)  # never released before the bound; released at teardown
        return {"daemon": {"state": "running"}, "harnesses": [], "profiles": {}}

    monkeypatch.setattr(gw_onboarding, "_read_harness_snapshot", _wedged_read)
    started = time.monotonic()
    try:
        response = onboarding.client.post(
            "/api/onboarding/complete",
            json={**WIZARD_PAYLOAD, "subscriptionsConnected": True},
        )
    finally:
        release.set()
    elapsed = time.monotonic() - started
    assert elapsed < 10, f"completion blocked for {elapsed:.1f}s instead of timing out"
    assert response.status_code == 503, response.text
    body = response.json()
    assert body["code"] == "daemon_timeout"
    assert body["can_skip"] is True
    assert body["saved"] is False
    assert not onboarding.settings_path.exists()
    assert onboarding.calls["supervisor"] == 0


def test_settings_document_held_past_its_bound_is_a_typed_busy_not_a_hang(onboarding, monkeypatch):
    """The second half of issue #464: a writer wedged inside the in-process
    settings-document lock must not hold the onboarding save forever. The
    lock acquisition is bounded by the config SSOT and answers 503
    ``settings_busy`` with nothing written."""
    import threading
    import time

    import ouroboros.config as config
    import ouroboros.gateway.owner_settings as owner_settings

    monkeypatch.setattr(config, "get_settings_document_lock_timeout_sec", lambda: 1)
    acquired = owner_settings._settings_document_lock.acquire(timeout=5)
    assert acquired
    started = time.monotonic()
    try:
        response = onboarding.client.post(
            "/api/onboarding/complete",
            json={**WIZARD_PAYLOAD, "subscriptionsConnected": False},
        )
    finally:
        owner_settings._settings_document_lock.release()
    elapsed = time.monotonic() - started
    assert elapsed < 10, f"completion blocked for {elapsed:.1f}s instead of timing out"
    assert response.status_code == 503, response.text
    body = response.json()
    assert body["code"] == "settings_busy"
    assert body["saved"] is False
    assert not onboarding.settings_path.exists()
    assert onboarding.calls["supervisor"] == 0
    del threading


def test_a_persist_wedged_past_the_writer_bound_answers_the_typed_unknown(onboarding, monkeypatch):
    """Audit point 3: the INITIATING onboarding writer is capped by the same
    seam as every settings.py writer (``settings._run_settings_writer``). A
    persist wedged in its post-commit hot-reload answers 503
    ``settings_save_timeout`` with ``saved: null`` at twice the document-lock
    bound and the request RETURNS — the bytes are already on disk, which is
    exactly why neither ``true`` nor ``false`` would be honest — while the
    abandoned body still runs to completion in its thread."""
    import threading
    import time

    import ouroboros.config as config
    import ouroboros.gateway.settings as gw_settings

    # The first step saves an older document's conversions under a bound of its own: this test is about the second.
    bounds = iter([30])
    monkeypatch.setattr(config, "get_settings_document_lock_timeout_sec", lambda: next(bounds, 0.2))
    committed = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def _wedged(*_a, **_k):
        committed.set()
        release.wait(60)
        finished.set()

    monkeypatch.setattr(gw_settings, "_apply_settings_save_side_effects", _wedged)
    started = time.monotonic()
    try:
        response = onboarding.client.post(
            "/api/onboarding/complete",
            json={**WIZARD_PAYLOAD, "subscriptionsConnected": False},
        )
        elapsed = time.monotonic() - started
        # asyncio timers may fire up to one monotonic-clock resolution early.
        resolution = time.get_clock_info("monotonic").resolution
        assert 2 * 0.2 - resolution <= elapsed, elapsed
        assert not finished.is_set(), "the response must not wait for the wedged body"
        assert response.status_code == 503, response.text
        body = response.json()
        assert body["code"] == "settings_save_timeout"
        assert "saved" in body and body["saved"] is None
        assert "still running" in body["error"]
        assert committed.wait(30), "the body commits and reaches its effects, on a busy disk after the answer"
        assert onboarding.saved()[ONBOARDING_COMPLETED_KEY]
        assert onboarding.calls["supervisor"] == 1
    finally:
        release.set()
    assert finished.wait(10), "the abandoned body must still run to completion"


def test_retries_join_the_wedged_snapshot_read_instead_of_leaking_a_thread_each(onboarding, monkeypatch):
    """Adversarial finding: ``wait_for`` abandons the awaiting request, not the
    worker. On the loop's shared default executor every timed-out completion
    would consume one worker for good and, once exhausted, every other
    ``to_thread`` endpoint would queue behind the wedge. The read runs on its
    own single worker and retries JOIN the in-flight read: N attempts, ONE
    blocked thread, each answering the typed timeout within its bound."""
    import threading
    import time

    import ouroboros.config as config
    import ouroboros.gateway.onboarding as gw_onboarding

    monkeypatch.setattr(config, "get_onboarding_snapshot_timeout_sec", lambda: 1)
    monkeypatch.setattr(gw_onboarding, "_snapshot_inflight", None)
    release = threading.Event()
    started = []

    def _wedged_read():
        started.append(time.monotonic())
        release.wait(30)
        return {"daemon": {"state": "running"}, "harnesses": [], "profiles": {}}

    monkeypatch.setattr(gw_onboarding, "_read_harness_snapshot", _wedged_read)
    try:
        answers = []
        for _ in range(3):
            t0 = time.monotonic()
            response = onboarding.client.post(
                "/api/onboarding/complete",
                json={**WIZARD_PAYLOAD, "subscriptionsConnected": True},
            )
            answers.append((response.status_code, response.json()["code"], time.monotonic() - t0))
    finally:
        release.set()
    assert [a[:2] for a in answers] == [(503, "daemon_timeout")] * 3
    assert all(elapsed < 10 for _, _, elapsed in answers)
    assert len(started) == 1, "each retry must join the one in-flight read, not start another blocked thread"
    assert not onboarding.settings_path.exists()


def test_unresolvable_model_refuses_before_any_write(onboarding):
    onboarding.calls["snapshot_payload"] = {
        "daemon": {"state": "running"},
        "harnesses": [{"id": "claude", "status": "ok", "enabled": True,
                       "models": [{"id": "claude-sonnet-5"}]}],
        "profiles": _routed("claude"),
    }

    response = onboarding.client.post(
        "/api/onboarding/complete",
        json={**WIZARD_PAYLOAD, "subscriptionsConnected": True},
    )

    assert response.status_code == 503, response.text
    assert response.json()["code"] == "model_not_in_discovery"
    assert not onboarding.settings_path.exists()


def test_a_signed_in_account_without_discovery_is_a_typed_failure(onboarding):
    onboarding.calls["snapshot_payload"] = {
        "daemon": {"state": "running"},
        "harnesses": [{"id": "claude", "status": "ok", "enabled": True,
                       "models": [], "models_error": "harness_unavailable"}],
        "profiles": _routed("claude"),
    }

    response = onboarding.client.post(
        "/api/onboarding/complete",
        json={**WIZARD_PAYLOAD, "subscriptionsConnected": True},
    )

    assert response.status_code == 503
    assert response.json()["code"] == "models_unavailable"
    assert not onboarding.settings_path.exists()


def test_skip_flag_completes_without_any_preset_key(onboarding):
    response = onboarding.client.post(
        "/api/onboarding/complete",
        json={**WIZARD_PAYLOAD, "subscriptionsConnected": True,
              "skipSubscriptionPresets": True},
    )

    assert response.status_code == 200, response.text
    assert response.json()["preset"] == {
        "applied": False, "reason": "skipped_by_owner", "harnesses": [], "receipt": {}}
    assert onboarding.calls["snapshot"] == 0  # the daemon is never even asked

    saved = onboarding.saved()
    assert saved  # onboarding DID complete
    assert not saved.get(PRESET_MARKER_KEY)
    assert not saved.get("OUROBOROS_REVIEWER_SLOTS")
    assert not saved.get("OUROBOROS_SUBAGENT_HARNESS")
    assert onboarding.calls["supervisor"] == 1


@pytest.mark.parametrize("change,code", [
    ("helpers", "settings_changed_elsewhere"), ("tier", "tiers_changed_elsewhere"),
    ("both", "tiers_changed_elsewhere"), ("key", "onboarding_state_changed"),
])
def test_skip_without_a_posted_roster_rechecks_assignments_alongside_tiers(onboarding, monkeypatch, change, code):
    from ouroboros.gateway import onboarding as gateway
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers
    from ouroboros.remote_placement import PLACEMENT_KEYS

    write, guarded = gateway._owner_write_settings, set()

    def change_before_lock(*args, **kwargs):
        guarded.update(kwargs["if_unchanged"])
        # The launch inputs can move without changing the file. A key saved on disk changes its digest too.
        if change in ("helpers", "both"):
            monkeypatch.setenv(SUBAGENTS_SETTING, '{"enabled":false,"items":[]}')
        if change in ("tier", "both"):
            monkeypatch.setenv(tiers, '{"main":"economy"}')
        if change == "key":
            _write_concurrently(onboarding.settings_path, OPENROUTER_API_KEY="other-window")
        return write(*args, **kwargs)

    monkeypatch.delenv(tiers, raising=False)
    monkeypatch.setattr(gateway, "_owner_write_settings", change_before_lock)
    draft = {**WIZARD_PAYLOAD, **_tier_read(onboarding), "subscriptionsConnected": True, "skipSubscriptionPresets": True}
    response = onboarding.client.post("/api/onboarding/complete", json=draft)
    assert {SUBAGENTS_SETTING, *PLACEMENT_KEYS, tiers} <= guarded
    assert (response.status_code, response.json()["code"], response.json()["saved"]) == (409, code, False)
    assert onboarding.saved() == ({"OPENROUTER_API_KEY": "other-window"} if change == "key" else {})
    assert not onboarding.calls["supervisor"] and not onboarding.calls["side_effects"]


def test_a_refused_connection_does_not_ask_setup_to_reload_unchanged_helpers(onboarding, monkeypatch):
    from ouroboros.gateway import onboarding as gateway
    from ouroboros.gateway.owner_settings import SettingsChangedElsewhere

    def refuse(*args, **kwargs):
        raise SettingsChangedElsewhere("Check this row's connection before choosing Fast.")

    monkeypatch.setattr(gateway, "_owner_write_settings", refuse)
    draft = _tier_read(onboarding)
    response = _start(onboarding, _preview(onboarding, **draft).json(), **draft)
    assert (response.status_code, response.json()["code"], response.json()["saved"]) == (409, "onboarding_state_changed", False)
    assert "connection" in response.json()["error"] and "agents" not in response.json()["error"]
    assert not onboarding.settings_path.exists() and not onboarding.calls["supervisor"]


def test_no_subscription_declared_never_reads_the_daemon(onboarding):
    response = onboarding.client.post("/api/onboarding/complete", json=dict(WIZARD_PAYLOAD))

    assert response.status_code == 200, response.text
    assert response.json()["preset"]["reason"] == "applied"
    assert onboarding.calls["snapshot"] == 0
    assert json.loads(onboarding.saved()[SUBAGENTS_SETTING])["items"]


def test_completing_onboarding_authors_no_web_search_model(onboarding):
    """A blank search Model follows each source's recommended one (owner decision, 1 Nov 2026), so the
    defaults-merged first document of an install keeps it blank rather than freezing a shipped id."""
    from ouroboros import config
    from ouroboros.search_routes import SEARCH_MODELS, resolve_web_search_route

    response = onboarding.client.post("/api/onboarding/complete", json=dict(WIZARD_PAYLOAD))
    assert response.status_code == 200, response.text
    assert onboarding.saved().get("OUROBOROS_WEBSEARCH_MODEL", "") == ""
    loaded = config.load_settings()
    assert loaded["OUROBOROS_WEBSEARCH_MODEL"] == ""
    route = resolve_web_search_route(settings=loaded)
    assert {leg["source"]: leg["model"] for leg in route["legs"] + route["unavailable"]} == SEARCH_MODELS


def test_api_only_preview_is_read_only_and_never_reads_claudexor(onboarding):
    response = onboarding.client.post(
        "/api/onboarding/subagents/preview", json=dict(WIZARD_PAYLOAD),
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["source"] == "onboarding_default"
    assert body["available_subagents"]["enabled"] is True
    assert [row["code"] for row in body["diagnostics"]] == [
        "duplicate_api_routes_omitted",
    ]
    assert onboarding.calls["snapshot"] == 0
    assert not onboarding.settings_path.exists()
    assert onboarding.calls["env"] == []
    assert onboarding.calls["supervisor"] == 0


def test_the_preview_names_what_the_limits_of_its_draft_cannot_count(onboarding):
    """The limits step says before the save what Dashboard › Costs says after it (`pricing.spend_coverage`, over
    the draft and the roster the preview shows): the roles whose route has no known price, and none where each has."""
    def gaps(**draft):
        response = onboarding.client.post("/api/onboarding/subagents/preview", json={**WIZARD_PAYLOAD, **draft})
        assert response.status_code == 200, response.text
        return response.json()["known_spend_gaps"]

    assert gaps() == [], "an OpenRouter draft: every route has a catalog price"
    assert gaps(OPENROUTER_API_KEY="", LOCAL_MODEL_SOURCE="/models/owner.gguf", LOCAL_ROUTING_MODE="all",
                OUROBOROS_MODEL="owner-main") == [], "a local model costs nothing"
    direct = gaps(OPENROUTER_API_KEY="", OPENAI_API_KEY="sk-test-openai-key-123456", OUROBOROS_MODEL="openai::gpt-6")
    assert direct[0] == "all model roles", "a direct key states no price: its limits count none of these calls"
    assert gaps(OPENAI_API_KEY="sk-test-openai-key-123456", OUROBOROS_MODEL_LIGHT="openai::gpt-6-mini")[:2] == [
        "Light", "Safety Supervisor"], "only the roles of this draft that leave the priced route"
    assert not onboarding.settings_path.exists()


def test_preview_does_not_persist_unrelated_context_mode_compat(onboarding):
    legacy_bytes = (
        b'{"OUROBOROS_CONTEXT_MODE":"low",'
        b'"OPENROUTER_API_KEY":"sk-or-v1-existing-owner-key"}\n'
    )
    onboarding.settings_path.write_bytes(legacy_bytes)

    response = onboarding.client.post(
        "/api/onboarding/subagents/preview", json=dict(WIZARD_PAYLOAD),
    )

    assert response.status_code == 200, response.text
    assert onboarding.settings_path.read_bytes() == legacy_bytes
    assert onboarding.calls["snapshot"] == 0
    assert onboarding.calls["env"] == []
    assert onboarding.calls["supervisor"] == 0


def test_local_only_preview_materializes_only_local_routes_without_daemon_read(onboarding):
    response = onboarding.client.post(
        "/api/onboarding/subagents/preview",
        json={
            **WIZARD_PAYLOAD,
            "OPENROUTER_API_KEY": "",
            "LOCAL_MODEL_SOURCE": "/models/owner.gguf",
            "LOCAL_ROUTING_MODE": "all",
            "OUROBOROS_MODEL": "owner-main",
            "OUROBOROS_MODEL_LIGHT": "owner-light",
        },
    )

    assert response.status_code == 200, response.text
    items = response.json()["available_subagents"]["items"]
    targets = [row["route"]["target_id"] for row in items if not row.get("review_eligible")]
    assert targets == ["owner-main (local)", "owner-light (local)"]
    # The factory pool of a local-only install is its one reachable model, run once
    # (I3-1 after owner Q5=A: copies of it would only multiply the cost), never a remote panel.
    reviewers = [row for row in items if row.get("review_eligible") is True]
    assert [row["minted_from"] for row in reviewers] == ["factory_default"]
    assert {row["route"]["target_id"] for row in reviewers} <= {"owner-main", "owner-main (local)"}
    assert onboarding.calls["snapshot"] == 0
    assert not onboarding.settings_path.exists()


def test_subscription_preview_reads_one_snapshot_and_still_persists_nothing(onboarding):
    response = onboarding.client.post(
        "/api/onboarding/subagents/preview",
        json={**WIZARD_PAYLOAD, "subscriptionsConnected": True},
    )

    assert response.status_code == 200, response.text
    assert onboarding.calls["snapshot"] == 1
    assert not onboarding.settings_path.exists()
    assert onboarding.calls["supervisor"] == 0


def test_completion_validates_but_never_replaces_owner_edited_actor_rows(onboarding):
    owner = {
        "enabled": True,
        "items": [{
            "subagent_id": "owner-route",
            "name": "Owner route",
            "recommended_use": "Use exactly when the owner chooses this saved route.",
            "route": {"kind": "api_model", "target_id": "x-ai/grok-owner"},
            "effort": "high",
        }],
    }
    preview = onboarding.client.post(
        "/api/onboarding/subagents/preview",
        json={**WIZARD_PAYLOAD, "subscriptionsConnected": True,
              SUBAGENTS_SETTING: owner},
    )
    assert preview.status_code == 200, preview.text
    assert preview.json()["source"] == "configured"
    expected = preview.json()["available_subagents"]
    # The owner's row stays verbatim; the review pool IS catalog rows, so the
    # connected subscriptions' reviewer rows are appended to it, marked.
    assert expected["items"][0] == {k: v for k, v in owner["items"][0].items() if k != "name"}
    assert [(row["route"]["target_id"], row["review_eligible"], row["minted_from"]) for row in expected["items"][1:]] == [
        ("claude=claude-opus-5-5", True, "factory_default"), ("codex=gpt-5.6-sol", True, "factory_default")]
    assert not onboarding.settings_path.exists()

    response = onboarding.client.post(
        "/api/onboarding/complete",
        json={**WIZARD_PAYLOAD, "subscriptionsConnected": True,
              SUBAGENTS_SETTING: owner},
    )
    assert response.status_code == 200, response.text
    assert json.loads(onboarding.saved()[SUBAGENTS_SETTING]) == expected
    assert response.json()["preset"]["receipt"]["source"] == "configured"
    assert onboarding.calls["snapshot"] == 2  # one independently verified snapshot per request


def test_malformed_owner_actor_draft_refuses_before_snapshot_or_write(onboarding):
    malformed = {
        "enabled": True,
        "items": [{
            "subagent_id": "dup",
            "name": "Bad",
            "recommended_use": "Bad",
            "route": {"kind": "api_model", "target_id": "x", "extra": True},
        }],
    }
    for path in ("/api/onboarding/subagents/preview", "/api/onboarding/complete"):
        response = onboarding.client.post(
            path,
            json={**WIZARD_PAYLOAD, "subscriptionsConnected": True,
                  SUBAGENTS_SETTING: malformed},
        )
        assert response.status_code == 400, response.text
        assert response.json()["code"] == "invalid_available_subagents"
    assert onboarding.calls["snapshot"] == 0
    assert not onboarding.settings_path.exists()


def test_skip_subscription_defaults_still_saves_an_explicit_owner_actor_draft(onboarding):
    owner = {
        "enabled": False,
        "items": [],
    }
    response = onboarding.client.post(
        "/api/onboarding/complete",
        json={**WIZARD_PAYLOAD, "subscriptionsConnected": True,
              "skipSubscriptionPresets": True, SUBAGENTS_SETTING: owner},
    )

    assert response.status_code == 200, response.text
    assert response.json()["preset"]["reason"] == "configured_by_owner"
    saved = onboarding.saved()
    assert json.loads(saved[SUBAGENTS_SETTING]) == owner
    assert not saved.get(PRESET_MARKER_KEY)
    assert not saved.get("OUROBOROS_REVIEWER_SLOTS")
    assert onboarding.calls["snapshot"] == 0


def test_an_old_unconfigured_install_is_not_retro_presetted(onboarding):
    """The reviewer's probe: a long-lived install whose provider stopped working.

    "No startup-ready provider" is true for it too, so that predicate alone made
    the install-time window RE-OPEN and wrote the preset over reviewer/subagent
    choices the owner made themselves (D-4). A settings file that already exists
    is proof this is not a first run."""
    onboarding.settings_path.write_text(json.dumps({
        "OUROBOROS_MODEL": "openai/gpt-5.6-luna",
        "OUROBOROS_REVIEWER_SLOTS": '{"triad": [{"route": {"target_id": "mine"}}]}',
        "OUROBOROS_SUBAGENT_HARNESS": "claude=claude-sonnet-5",
        "OUROBOROS_SAFETY_MODE": "full",
    }), encoding="utf-8")

    response = onboarding.client.post(
        "/api/onboarding/complete",
        json={**WIZARD_PAYLOAD, "subscriptionsConnected": True},
    )

    assert response.status_code == 200, response.text
    assert response.json()["preset"] == {
        "applied": False, "reason": "not_install_time", "harnesses": [], "receipt": {}}
    assert onboarding.calls["snapshot"] == 0  # the daemon is not even asked
    saved = onboarding.saved()
    assert not saved.get(PRESET_MARKER_KEY)
    # The owner's OWN reviewer/subagent configuration survived untouched.
    assert saved["OUROBOROS_REVIEWER_SLOTS"] == '{"triad": [{"route": {"target_id": "mine"}}]}'
    assert saved["OUROBOROS_SUBAGENT_HARNESS"] == "claude=claude-sonnet-5"
    assert saved["OUROBOROS_SAFETY_MODE"] == "full"


def test_nonfresh_recovery_completion_still_saves_an_explicit_owner_draft(onboarding):
    onboarding.settings_path.write_text(json.dumps({
        "OUROBOROS_MODEL": "openai/gpt-5.6-luna",
        SUBAGENTS_SETTING: "",
        "OUROBOROS_REVIEWER_SLOTS": "owner-reviewer-bytes",
    }), encoding="utf-8")
    row = {
        "subagent_id": "owner-route",
        "name": "Owner route",
        "recommended_use": "Use this exact recovery draft.",
        "processing_preference": "fast",
        "route": {"kind": "api_model", "target_id": "openai/gpt-5.6-sol"},
    }

    def _finish(item, **extra):
        return onboarding.client.post("/api/onboarding/complete", json={
            **WIZARD_PAYLOAD, "subscriptionsConnected": True,
            SUBAGENTS_SETTING: {"enabled": True, "items": [item]}, **extra})

    # A recovery draft that marks no reviewer is the empty-pool refusal: nothing is written.
    refused = _finish(row)
    assert refused.status_code == 400, refused.text
    assert refused.json()["code"] == "empty_review_pool"
    assert json.loads(onboarding.settings_path.read_text(encoding="utf-8"))["OUROBOROS_REVIEWER_SLOTS"] == "owner-reviewer-bytes"

    marked = {**row, "review_eligible": True}
    response = _finish(marked)

    assert response.status_code == 200, response.text
    assert response.json()["preset"]["reason"] == "configured_by_owner"
    assert response.json()["preset"]["applied"] is True
    assert onboarding.calls["snapshot"] == 0
    saved = onboarding.saved()
    expected = {"enabled": True, "items": [{k: v for k, v in marked.items() if k != "name"}]}
    assert json.loads(saved[SUBAGENTS_SETTING]) == expected
    # The owner's catalog save is the one that clears the unmigratable lane bytes.
    assert "OUROBOROS_REVIEWER_SLOTS" not in saved
    assert not saved.get(PRESET_MARKER_KEY)


def test_every_completion_records_the_durable_onboarding_fact(onboarding):
    """Including one that connected nothing: absence of a provider must never be
    able to re-open the install-time window later."""
    response = onboarding.client.post("/api/onboarding/complete", json=dict(WIZARD_PAYLOAD))

    assert response.status_code == 200, response.text
    assert response.json()["preset"]["reason"] == "applied"
    assert onboarding.saved()[ONBOARDING_COMPLETED_KEY]


def test_a_recorded_completion_closes_the_window_even_without_a_settings_file(onboarding):
    """The marker is the durable fact, checked before anything else: an install
    that once completed onboarding is not install-time again."""
    from ouroboros.gateway.onboarding import preset_eligible

    assert preset_eligible({}) is True
    assert preset_eligible({ONBOARDING_COMPLETED_KEY: "2026-08-09T00:00:00Z"}) is False
    assert preset_eligible({PRESET_MARKER_KEY: "1"}) is False


def test_an_environment_completion_fact_cannot_close_the_install_window(monkeypatch,
                                                                        onboarding):
    """FINDING 1 at the onboarding endpoint, exactly as probed.

    The completion fact and the preset marker are supposed to be authored by this
    endpoint alone, and the request-body merge skip enforced that for the BODY.
    The environment was still an authority: `load_settings` overlaid an
    environment timestamp, so on a genuinely FRESH install (no settings.json,
    connected subscriptions) the endpoint answered `not_install_time`, made ZERO
    daemon calls, and closed the onboarding window for good without ever
    installing the presets the owner connected accounts for."""
    monkeypatch.setenv(ONBOARDING_COMPLETED_KEY, "2020-01-01T00:00:00Z")
    monkeypatch.setenv(PRESET_MARKER_KEY, "1")
    assert not onboarding.settings_path.exists()

    response = onboarding.client.post(
        "/api/onboarding/complete",
        json={**WIZARD_PAYLOAD, "subscriptionsConnected": True})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["preset"]["reason"] == "applied", body
    assert body["preset"]["applied"] is True
    assert onboarding.calls["snapshot"] == 1, "the daemon was never consulted"
    saved = onboarding.saved()
    assert saved[PRESET_MARKER_KEY] == "4"
    # The endpoint's own timestamp, not the environment's.
    assert saved[ONBOARDING_COMPLETED_KEY] != "2020-01-01T00:00:00Z"


def test_onboarding_validation_refusals_say_saved_false(onboarding):
    """FINDING 2 on this surface: an early validation refusal answered a bare
    `{"error": ...}`, so a client could not tell it apart from an old envelope."""
    malformed = onboarding.client.post("/api/onboarding/complete", json=["nope"])
    assert malformed.status_code == 400, malformed.text
    assert malformed.json()["saved"] is False, malformed.text

    no_provider = onboarding.client.post(
        "/api/onboarding/complete",
        json={"OUROBOROS_RUNTIME_MODE": "advanced", "subscriptionsConnected": True})
    assert no_provider.status_code == 400, no_provider.text
    assert no_provider.json()["saved"] is False, no_provider.text
    assert not onboarding.settings_path.exists()


def test_subscription_free_completion_still_materializes_actor_default(onboarding):
    """API/local-only first installs compile actors without reading Claudexor."""
    response = onboarding.client.post("/api/onboarding/complete", json=dict(WIZARD_PAYLOAD))
    assert response.status_code == 200, response.text
    assert response.json()["preset"]["applied"] is True
    saved = onboarding.saved()
    assert saved[ONBOARDING_COMPLETED_KEY], "the completion fact IS unconditional"
    assert saved.get(PRESET_MARKER_KEY) == "4"
    assert json.loads(saved[SUBAGENTS_SETTING])["items"]


def test_generic_settings_save_cannot_author_or_clear_the_completion_fact():
    from ouroboros.gateway.settings import _merge_settings_payload

    merged = _merge_settings_payload({ONBOARDING_COMPLETED_KEY: "2026-08-09T00:00:00Z"},
                                     {ONBOARDING_COMPLETED_KEY: ""})
    assert merged[ONBOARDING_COMPLETED_KEY] == "2026-08-09T00:00:00Z"
    fresh = _merge_settings_payload({}, {ONBOARDING_COMPLETED_KEY: "2026-08-09T00:00:00Z"})
    assert not fresh.get(ONBOARDING_COMPLETED_KEY)


def test_a_contended_lock_writes_nothing_and_starts_nothing(onboarding):
    """FINDING 1 (the class): `_acquire_settings_lock` answers None on timeout.

    The write used to run the precondition and `atomic_write_json` ANYWAY, so a
    contended save was the one save that skipped the check it advertises. The
    lock is now a precondition of the write itself."""
    import os

    lock_path = onboarding.settings_path.with_name(onboarding.settings_path.name + ".lock")
    foreign_fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    try:
        response = onboarding.client.post(
            "/api/onboarding/complete",
            json={**WIZARD_PAYLOAD, "subscriptionsConnected": True})
    finally:
        os.close(foreign_fd)

    assert response.status_code == 503, response.text
    body = response.json()
    assert body["code"] == "settings_locked"
    assert body["saved"] is False
    assert not onboarding.settings_path.exists()
    assert onboarding.calls["env"] == []
    assert onboarding.calls["supervisor"] == 0
    assert lock_path.exists()  # the other holder's lock was neither taken nor removed


def test_the_precondition_never_runs_without_the_lock(monkeypatch, tmp_path):
    """The same class, at the seam every owner endpoint shares."""
    import os

    import ouroboros.config as config
    from ouroboros.gateway.owner_settings import SettingsLockUnavailable, _owner_write_settings

    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "SETTINGS_PATH", settings_path)
    checked: list = []
    foreign_fd = os.open(str(tmp_path / "settings.json.lock"),
                         os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    try:
        with pytest.raises(SettingsLockUnavailable):
            _owner_write_settings({"TOTAL_BUDGET": 10.0},
                                  precondition=lambda: checked.append(1) or "")
    finally:
        os.close(foreign_fd)

    assert checked == []
    assert not settings_path.exists()


def test_a_post_commit_failure_reports_the_save_that_landed(monkeypatch, onboarding):
    """FINDING 4: the commit boundary. The bytes are on disk before the
    supervisor starts, so a supervisor failure is its own fact — reporting
    `saved=False` sent the owner back through a completed onboarding."""
    import ouroboros.gateway.settings as gw_settings

    def _boom(_request, _settings):
        raise RuntimeError("supervisor refused to start")

    monkeypatch.setattr(gw_settings, "_start_supervisor_if_needed_for_request", _boom)

    response = onboarding.client.post(
        "/api/onboarding/complete",
        json={**WIZARD_PAYLOAD, "subscriptionsConnected": True})

    assert response.status_code == 500, response.text
    body = response.json()
    assert body["saved"] is True
    assert body["status"] == "saved_with_post_commit_error"
    assert body["post_commit_failed"] == "supervisor start"
    assert "supervisor refused to start" in body["error"]
    # And the transaction really IS on disk, preset marker included.
    saved = onboarding.saved()
    assert saved[PRESET_MARKER_KEY] == "4"
    assert saved[ONBOARDING_COMPLETED_KEY]
    assert saved["OPENROUTER_API_KEY"] == WIZARD_PAYLOAD["OPENROUTER_API_KEY"]


def test_the_preset_save_does_not_stall_on_its_own_lock(onboarding, monkeypatch):
    """FINDING 5: the precondition re-read used to take the settings lock a
    second time. It is not re-entrant, so every successful preset save burned
    the full 2s timeout before reading the file it was already holding. The lock
    is asked, not the clock: an honest save takes seconds on a busy disk."""
    import ouroboros.config as config

    take, leave, holders, asked = config._acquire_settings_lock, config._release_settings_lock, set(), []

    def acquire(*args, **kwargs):
        asked.append("again by its holder" if threading.get_ident() in holders else "free")
        fd = take(*args, **kwargs)
        if fd is not None:
            holders.add(threading.get_ident())
        return fd

    def release(fd):
        if fd is not None:
            holders.discard(threading.get_ident())
        leave(fd)

    monkeypatch.setattr(config, "_acquire_settings_lock", acquire)
    monkeypatch.setattr(config, "_release_settings_lock", release)
    response = onboarding.client.post(
        "/api/onboarding/complete",
        json={**WIZARD_PAYLOAD, "subscriptionsConnected": True})

    assert response.status_code == 200, response.text
    assert response.json()["preset"]["applied"] is True
    assert set(asked) == {"free"}, f"the preset save asked for a lock it held: {asked}"


@pytest.mark.parametrize("forwarded", [None, "full", "off"], ids=["plain", "forwarded-full", "forwarded-off"])
def test_a_desktop_shaped_completion_still_authors_light_on_a_fresh_install(onboarding, monkeypatch, forwarded):
    """D-8 closure proof. The desktop `save_wizard` bridge existed for exactly
    ONE reason: a genuinely fresh install had to author the new-install `light`
    safety coverage, and neither the shared validator nor the generic settings
    endpoint may lower safety. Removing that bridge is only honest if the same
    completion the desktop window now posts still lands `light` beside own life
    `full`, which its first write saves as any write that creates the file does.
    The wizard authors no level: an operator's forwarded `OUROBOROS_SAFETY_MODE`
    survives Finish in either direction, its key left out of the file."""
    from ouroboros import config

    assert not onboarding.settings_path.exists()   # genuinely fresh
    monkeypatch.delenv("OUROBOROS_CONSCIOUSNESS_SAFETY_MODE", raising=False)
    if forwarded:
        monkeypatch.setenv("OUROBOROS_SAFETY_MODE", forwarded)

    response = onboarding.client.post("/api/onboarding/complete", json=dict(WIZARD_PAYLOAD))

    assert response.status_code == 200, response.text
    saved = onboarding.saved()
    assert (saved.get("OUROBOROS_SAFETY_MODE"), saved["OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"]) == (
        None if forwarded else "light", "full")
    assert (config.get_safety_mode(), config.get_safety_mode("consciousness")) == (forwarded or "light", "full")


def test_a_completion_over_an_existing_install_can_never_lower_safety(onboarding):
    """The other half: the ratchet. With a settings file already on disk the
    install is not fresh, so completion authors nothing — and a payload that
    tries to carry the lowering itself gets no further, because
    OUROBOROS_SAFETY_MODE is not a wizard field at all."""
    onboarding.settings_path.write_text(
        json.dumps({"OUROBOROS_SAFETY_MODE": "full", "OPENROUTER_API_KEY": "sk-or-v1-existing"}),
        encoding="utf-8")

    response = onboarding.client.post(
        "/api/onboarding/complete",
        json={**WIZARD_PAYLOAD, "OUROBOROS_SAFETY_MODE": "light"})

    assert response.status_code == 200, response.text
    assert onboarding.saved()["OUROBOROS_SAFETY_MODE"] == "full"


def test_recovery_setup_keeps_an_old_tier_it_echoes_and_saves_a_role_map_it_chooses(onboarding, monkeypatch):
    """A tokenless client echo keeps the global tier and projects it on the saved routes. A different map replaces it."""
    import ouroboros.config as config
    from ouroboros.model_slots import resolve_processing_preference

    roles, legacy = "OUROBOROS_MODEL_PROCESSING_PREFERENCES", "OUROBOROS_PROCESSING_PREFERENCE"
    monkeypatch.setenv(roles, '{"main": "standard"}')  # the launch map comes first
    monkeypatch.delenv(legacy, raising=False)
    onboarding.settings_path.write_text(json.dumps({
        **{key: WIZARD_PAYLOAD[key] for key in ("OPENROUTER_API_KEY", "OUROBOROS_MODEL")},
        "OUROBOROS_MODEL_LIGHT": "", legacy: "fast"}), encoding="utf-8")
    light = {"OUROBOROS_MODEL_LIGHT": "openai/gpt-5.6-sol"}  # Light on its own model now takes the old tier

    def finish(tiers):
        response = onboarding.client.post("/api/onboarding/complete", json={**_SETUP, **light, roles: tiers})
        assert response.status_code == 200, response.text
        return json.loads(onboarding.calls["env"][-1][roles])

    projected = finish(json.loads(config.load_settings()[roles]))
    saved = onboarding.saved()
    assert saved[legacy] == "fast" and roles not in saved
    assert (projected.get("main"), projected.get("light")) == ("standard", "fast")
    assert projected == json.loads(config.load_settings()[roles])  # in force as the saved document reads
    assert not resolve_processing_preference("light", model=light["OUROBOROS_MODEL_LIGHT"], use_local=False,
                                             options={}, allow_env_fallback=False)
    chosen = {**json.loads(config.load_settings()[roles]), "consciousness": "economy"}
    assert finish(chosen) == chosen
    saved = onboarding.saved()
    assert legacy not in saved and json.loads(saved[roles]) == chosen


def test_old_install_is_not_retro_presetted(onboarding):
    """An install that already has a provider is past install time — the missing
    marker is NOT permission to preset it (every pre-preset install lacks one)."""
    onboarding.settings_path.write_text(json.dumps({
        "OPENROUTER_API_KEY": "sk-or-v1-existing-install-key",
        "OUROBOROS_MODEL": "openai/gpt-5.6-luna",
        "OUROBOROS_SAFETY_MODE": "full",
    }), encoding="utf-8")

    response = onboarding.client.post(
        "/api/onboarding/complete",
        json={**WIZARD_PAYLOAD, "subscriptionsConnected": True},
    )

    assert response.status_code == 200, response.text
    assert response.json()["preset"]["applied"] is False
    assert response.json()["preset"]["reason"] == "not_install_time"
    assert onboarding.calls["snapshot"] == 0
    saved = onboarding.saved()
    assert not saved.get(PRESET_MARKER_KEY)
    assert not saved.get("OUROBOROS_REVIEWER_SLOTS")
    # The fresh-install safety default is likewise not re-authored over it.
    assert saved["OUROBOROS_SAFETY_MODE"] == "full"


def test_a_presetted_install_is_never_presetted_twice(onboarding):
    first = onboarding.client.post(
        "/api/onboarding/complete",
        json={**WIZARD_PAYLOAD, "subscriptionsConnected": True})
    assert first.json()["preset"]["applied"] is True

    second = onboarding.client.post(
        "/api/onboarding/complete",
        json={**WIZARD_PAYLOAD, "subscriptionsConnected": True})

    assert second.status_code == 200, second.text
    assert second.json()["preset"]["reason"] == "not_install_time"
    assert onboarding.calls["snapshot"] == 1  # still only the FIRST read


def test_install_time_status_cannot_be_forged_from_the_payload(onboarding):
    """A browser boolean is a request, never an authority: neither the marker
    nor a claimed subscription can make a configured install install-time."""
    onboarding.settings_path.write_text(json.dumps({
        "OPENROUTER_API_KEY": "sk-or-v1-existing-install-key",
        "OUROBOROS_MODEL": "openai/gpt-5.6-luna",
    }), encoding="utf-8")

    manual_slots = json.dumps({
        "triad": [{"slot_id": "manual-triad", "route": {"kind": "api_chat", "target_id": "openai/custom"}}],
        "scope": [{"slot_id": "manual-scope", "route": {"kind": "api_chat", "target_id": "openai/custom"}}],
    })

    response = onboarding.client.post("/api/onboarding/complete", json={
        **WIZARD_PAYLOAD,
        "subscriptionsConnected": True,
        PRESET_MARKER_KEY: "",              # try to clear the latch
        "OUROBOROS_SUBSCRIPTION_PRESET_VERSION ": "1",
        "OUROBOROS_REVIEWER_SLOTS": manual_slots,
        "OUROBOROS_SAFETY_MODE": "off",
    })

    assert response.status_code == 200, response.text
    assert response.json()["preset"]["applied"] is False
    saved = onboarding.saved()
    assert not saved.get(PRESET_MARKER_KEY)
    # Reviewers are catalog rows now: a posted lane value is not authored, and
    # it cannot reopen presets or lower safety.
    assert not saved.get("OUROBOROS_REVIEWER_SLOTS")
    assert saved.get("OUROBOROS_SAFETY_MODE", "") != "off"


def test_agent_only_inventory_does_not_invent_a_model_transport(onboarding):
    """A declared subscription is checked, not trusted as raw model capability.

    The fixture has only agent inventory, not model-operation catalog evidence.
    It cannot provision Main and the atomic transaction must write nothing."""
    payload = {k: v for k, v in WIZARD_PAYLOAD.items() if k != "OPENROUTER_API_KEY"}

    response = onboarding.client.post(
        "/api/onboarding/complete", json={**payload, "subscriptionsConnected": True})

    assert response.status_code == 400, response.text
    assert "local model" in response.json()["error"]
    assert not onboarding.settings_path.exists()
    assert onboarding.calls["snapshot"] == 1


def test_startup_gate_is_re_checked_after_normalization(monkeypatch, onboarding):
    """Missing model-capable access is refused after normalization and discovery."""
    import ouroboros.gateway.onboarding as gw_onboarding

    monkeypatch.setattr(
        gw_onboarding, "apply_runtime_provider_defaults",
        lambda settings: ({k: ("" if k == "OPENROUTER_API_KEY" else v)
                           for k, v in settings.items()}, False, []))

    response = onboarding.client.post(
        "/api/onboarding/complete", json={**WIZARD_PAYLOAD, "subscriptionsConnected": True})

    assert response.status_code == 400, response.text
    assert response.json()["code"] == "model_source_unavailable"
    assert not onboarding.settings_path.exists()
    assert onboarding.calls["snapshot"] == 1


def test_non_object_body_is_refused(onboarding):
    response = onboarding.client.post("/api/onboarding/complete", json=["nope"])

    assert response.status_code == 400
    assert not onboarding.settings_path.exists()


def test_running_process_keeps_its_boot_runtime_mode(onboarding):
    """The pending next-boot mode is persisted; the live env is not elevated —
    the same split the two-write flow had."""
    from ouroboros.config import get_runtime_mode

    response = onboarding.client.post(
        "/api/onboarding/complete", json={**WIZARD_PAYLOAD, "OUROBOROS_RUNTIME_MODE": "pro"})

    assert response.status_code == 200, response.text
    assert response.json()["runtime_mode"] == "pro"
    assert onboarding.saved()["OUROBOROS_RUNTIME_MODE"] == "pro"
    assert onboarding.calls["env"][0]["OUROBOROS_RUNTIME_MODE"] == get_runtime_mode()


@pytest.fixture
def idle(monkeypatch, tmp_path):
    """A process that has done no work yet, whatever this one ran before: its queue and its registry of turns."""
    from supervisor import active_activity, queue, workers

    monkeypatch.setattr(queue, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(queue, "QUEUE_SEQ_COUNTER_REF", {"value": 0})
    for name, value in (("PENDING", []), ("RUNNING", {})):
        monkeypatch.setattr(queue, name, value)
        monkeypatch.setattr(workers, name, value)
    monkeypatch.setattr(active_activity, "_DIRECT_ACTIVITY_REGISTRY", active_activity.DirectActivityRegistry())
    return queue, active_activity


def _first_restart(onboarding, *, mode="pro", consumer=True):
    """Finish setup with ``mode`` over a real door: ``(named, door, restarts)``. ``named()`` is what the completion's
    own answer, the read of its attempt and the readiness probe offer; ``door(method)`` is the door's answer."""
    from types import SimpleNamespace

    from ouroboros.gateway.onboarding_host import (FIRST_ACCESS_HEADER, api_onboarding, api_onboarding_attempt,
                                                   api_onboarding_restart)
    from ouroboros.gateway.settings import api_owner_runtime_mode

    client, restarts, attempt = onboarding.client, [], "a" * 32
    client.app.router.routes += [
        Route("/api/onboarding", endpoint=api_onboarding), Route("/attempt", endpoint=api_onboarding_attempt),
        Route("/api/onboarding/restart", endpoint=api_onboarding_restart, methods=["POST", "DELETE"]),
        Route("/api/owner/runtime-mode", endpoint=api_owner_runtime_mode, methods=["POST"])]
    client.app.state.request_restart = lambda owner=False: restarts.append(owner)
    client.app.state.restart_consumer = SimpleNamespace(is_alive=lambda: consumer)
    done = client.post("/api/onboarding/complete",
                       json={**WIZARD_PAYLOAD, "OUROBOROS_RUNTIME_MODE": mode, "attempt_id": attempt})
    assert done.status_code == 200, done.text
    assert set(done.json()) == {"ok", "status", "runtime_mode", "restart_required", "preset"}, "the body keeps its shape"

    def named():
        probe, read = client.get("/api/onboarding"), client.get("/attempt", params={"attempt": attempt})
        assert (probe.status_code, read.json()["saved"]) == (204, True)
        return [answer.headers.get(FIRST_ACCESS_HEADER) for answer in (probe, read)]

    def door(method="POST"):
        answer = client.request(method, "/api/onboarding/restart")
        return answer.status_code if answer.status_code == 204 else (answer.status_code, answer.json()["reason_code"])

    named.at_once = done.headers.get(FIRST_ACCESS_HEADER)
    return named, door, restarts


NOT_DUE = (409, "setup_restart_not_due")


def test_a_first_setup_is_offered_one_restart_into_the_access_it_chose(onboarding, idle):
    """The answer of Start itself names it, and so does the probe for a page opened anew; used once, it is gone."""
    named, door, restarts = _first_restart(onboarding)
    assert (named.at_once, named()) == ("pro", ["pro", "pro"])
    assert (door(), named(), door(), restarts) == (204, [None, None], NOT_DUE, [True])


@pytest.mark.parametrize("case", ["same access", "used install", "own interface"])
def test_no_other_setup_is_offered_a_restart(onboarding, idle, case):
    """An install that is not new, an Access already in force and an interface of the owner's own keep what they have."""
    from types import SimpleNamespace

    from ouroboros.config import get_runtime_mode

    if case == "used install":
        onboarding.settings_path.write_text(json.dumps({"OUROBOROS_MODEL": "openai/gpt-5.6-luna"}), encoding="utf-8")
    if case == "own interface":
        onboarding.client.app.state.served_ui = SimpleNamespace(selection=SimpleNamespace(source="directory"))
    named, door, restarts = _first_restart(onboarding, mode=get_runtime_mode() if case == "same access" else "pro")
    assert (named.at_once, named(), door(), restarts) == (None, [None, None], NOT_DUE, [])


@pytest.mark.parametrize("ends", ["opened without it", "access saved away and back", "a task queued", "a task finished",
                                  "a turn finished"])
def test_the_offer_is_gone_for_good_with_the_first_thing_that_happens(onboarding, idle, ends):
    """It is one act of the first minutes, not a standing fact: no page of a later hour may stop somebody's work."""
    queue, activity = idle
    named, door, restarts = _first_restart(onboarding)
    assert named() == ["pro", "pro"]
    if ends == "opened without it":
        assert door("DELETE") == 204
    elif ends == "access saved away and back":
        for mode in ("light", "pro"):
            assert onboarding.client.post("/api/owner/runtime-mode", json={"mode": mode}).status_code == 200
        assert onboarding.saved()["OUROBOROS_RUNTIME_MODE"] == "pro"
    elif ends.startswith("a task"):
        queue.enqueue_task({"id": "t1", "type": "task", "chat_id": 1, "text": "work"})
        assert queue.PENDING
        if ends == "a task finished":
            queue.PENDING.clear()
    else:
        with activity.track_direct_activity("turn-1", 1):
            pass
    assert (named(), door(), restarts) == ([None, None], NOT_DUE, [])


def test_a_server_without_a_live_restart_coordinator_refuses_and_the_offer_stands(onboarding, idle):
    named, door, restarts = _first_restart(onboarding, consumer=False)
    assert (door(), named(), restarts) == ((409, "setup_restart_unavailable"), ["pro", "pro"], [])


# ---------------------------------------------------------------------------
# Pure helpers (no server).
# ---------------------------------------------------------------------------


def _routable_snapshot(pools=(), profiles=(), harnesses=None, *, legacy_accounts=()):
    roster = {"profiles": list(profiles), "harnessAccounts": list(legacy_accounts)}
    if pools is not None:  # None: a pre-unified body, which carries no pool key at all
        roster["accountPools"] = list(pools)
    return {
        "daemon": {"state": "running"},
        "reads": {"accounts": "ok", "catalog": "ok"},
        "harnesses": harnesses if harnesses is not None else [
            {"id": "claude", "status": "ok", "enabled": True, "models": [{"id": "claude-opus-5"}]},
            {"id": "codex", "status": "ok", "enabled": True, "models": [{"id": "gpt-5.6-sol"}]},
            {"id": "cursor", "status": "ok", "enabled": True,
             "models": [{"id": "cursor-grok-4.6-high"}]},
        ],
        "profiles": roster,
    }


def test_only_daemon_routable_accounts_become_discoveries():
    """The engine's OWN answer decides: `next_up` says which credential an
    unpinned run would take, and only a subscription seat counts."""
    from ouroboros.gateway.onboarding import verified_harness_discoveries

    snapshot = _routable_snapshot(
        # claude: its migrated default login is next up. codex: the engine
        # would rotate onto a verified subscription profile. cursor: signed in
        # nowhere.
        [_pool("claude", {"kind": "profile", "profileId": "claude-default"}),
         _pool("codex", {"kind": "profile", "profileId": "lagoon"}),
         _pool("cursor", {"kind": "none", "reason": "the default credential is not ready"})],
        [_profile("claude", "claude-default"), _profile("codex", "lagoon")],
    )

    discoveries, failure = verified_harness_discoveries(snapshot)

    assert failure is None
    assert [d.harness_id for d in discoveries] == ["claude", "codex"]


def test_an_api_key_profile_is_never_counted_as_a_subscription():
    """The reviewer's probe: `credential_kind=api_key` with a PASSED
    verification. Presetting it would put agent_session reviewer rows on a lane
    that bills the owner's API key — exactly what D-3 forbids."""
    from ouroboros.gateway.onboarding import subscription_routable_harnesses

    routable, refused = subscription_routable_harnesses(_routable_snapshot(
        [_pool("claude", {"kind": "profile", "profileId": "byok"})],
        [_profile("claude", "byok", kind="api_key", availability="unavailable")],
    ))

    assert routable == {}
    assert "API credential" in refused["claude"]


def test_a_disabled_harness_is_refused_and_an_unavailable_row_needs_a_vouched_seat():
    """The other half of the reviewer's probe: the harness row itself. An
    engine that has the harness disabled runs nothing on it, however healthy
    the account looks; an unavailable row runs only a named seat its own
    doctor probe vouches (the agy shape, Claudexor INV-135)."""
    from ouroboros.gateway.onboarding import subscription_routable_harnesses

    routable, refused = subscription_routable_harnesses(_routable_snapshot(
        [_pool("claude", {"kind": "profile", "profileId": "claude-default"}),
         _pool("codex", {"kind": "profile", "profileId": "codex-default"}),
         _pool("cursor", {"kind": "none", "reason": "nothing routable"})],
        [_profile("claude", "claude-default"), _profile("codex", "codex-default")],
        harnesses=[
            {"id": "claude", "status": "ok", "enabled": False, "models": [{"id": "claude-opus-5"}]},
            {"id": "codex", "status": "unavailable", "enabled": True,
             "models": [{"id": "gpt-5.6-sol"}]},
            {"id": "cursor", "status": "unavailable", "enabled": True, "models": []},
        ],
    ))

    assert refused == {"claude": "the engine has this harness disabled",
                       "cursor": "the engine reports it unavailable"}
    assert routable["codex"].startswith(
        "account 'codex-default' (config_dir_login) (the harness row reads unavailable")


def test_an_unverified_or_disabled_profile_seat_is_refused():
    from ouroboros.gateway.onboarding import subscription_routable_harnesses

    unverified = subscription_routable_harnesses(_routable_snapshot(
        [_pool("cursor", {"kind": "profile", "profileId": "lagoon-ultra"})],
        [_profile("cursor", "lagoon-ultra", availability="unavailable",
                  verification="not_run")]))
    disabled = subscription_routable_harnesses(_routable_snapshot(
        [_pool("cursor", {"kind": "profile", "profileId": "sol-validator"})],
        [_profile("cursor", "sol-validator", enabled=False)]))
    missing = subscription_routable_harnesses(
        _routable_snapshot([_pool("cursor", {"kind": "profile", "profileId": "ghost"})]))

    assert unverified[0] == {} and "unavailable" in unverified[1]["cursor"]
    assert disabled[0] == {} and "disabled" in disabled[1]["cursor"]
    assert missing[0] == {} and "does not list" in missing[1]["cursor"]


# The engine's own `next_up` refusal strings (Claudexor
# `orchestrator/credential-profiles.ts::nextUpIdentity`), copied verbatim.
_NOT_READY_NOW = ("the default credential is not ready; refresh Accounts or run "
                  "`claudexor doctor`")
_ROUTE_UNKNOWN_NOW = ("the default credential route is unknown; refresh Accounts or run "
                      "`claudexor doctor`")


def _no_capacity_now(harness, reason):
    """A harness whose subscription IS configured and whose CURRENT routing answer
    is a refusal — the shape of a spent window at the moment of onboarding."""
    return _pool(harness, {"kind": "none", "reason": reason})


def test_a_routing_refusal_now_does_not_delete_a_subscription_from_the_preset():
    """FINDING 5. `next_up` is the daemon's answer to "who would an unpinned run
    take RIGHT NOW", computed from enabled profiles + default readiness + QUOTA
    (Claudexor INV-135), and the engine documents it as informational — it never
    gates routing. The preset is a once-only install-time decision (D-4) that
    never runs again, so deciding it on that answer meant an owner who connected
    Claude and Codex during an hour when the Claude window happened to be spent
    got a Codex-only preset PERMANENTLY, with no seam left to revisit it. D-3
    says an exhausted subscription row stays CONFIGURED and waits for capacity.

    Two shapes, both with the engine's verbatim reason strings: the migrated
    default login the engine will not route this minute, and a harness whose
    only seat is another named subscription profile (the default `limit_action:
    fail` policy never names a profile in `next_up`, so this is the ordinary
    Cursor account shape)."""
    from ouroboros.gateway.onboarding import subscription_routable_harnesses

    routable, refused = subscription_routable_harnesses(_routable_snapshot(
        [_no_capacity_now("claude", _NOT_READY_NOW), _no_capacity_now("cursor", _ROUTE_UNKNOWN_NOW)],
        [_profile("claude", "claude-default"), _profile("cursor", "sol-validator")],
    ))

    assert refused == {}
    assert set(routable) == {"claude", "cursor"}
    # The evidence stays honest: the seat, and the engine's own reason beside it.
    assert routable["claude"] == (
        f"account 'claude-default' (config_dir_login); no capacity right now ({_NOT_READY_NOW})")
    assert routable["cursor"] == (
        f"account 'sol-validator' (config_dir_login); no capacity right now ({_ROUTE_UNKNOWN_NOW})")


def test_a_seat_with_no_capacity_still_reaches_the_compiled_preset_with_its_models():
    """The same finding one layer up: the harness must not merely be 'routable',
    it must survive into the compiled preset with its models resolved — which is
    what the owner's reviewer and subagent rows are actually written from."""
    from ouroboros.gateway.onboarding import verified_harness_discoveries

    snapshot = _routable_snapshot(
        [_no_capacity_now("claude", _NOT_READY_NOW),
         _pool("codex", {"kind": "profile", "profileId": "codex-default"})],
        [_profile("claude", "claude-default"), _profile("codex", "codex-default")],
        harnesses=[
            {"id": "claude", "status": "ok", "enabled": True,
             "models": [{"id": "claude-opus-5-5"}, {"id": "claude-opus-5"}, {"id": "claude-sonnet-5"},
                        {"id": "claude-fable-5"}, {"id": "claude-opus-4-6"}]},
            {"id": "codex", "status": "ok", "enabled": True,
             "models": [{"id": "gpt-5.6-sol"}, {"id": "gpt-5.6-terra"}, {"id": "gpt-5.5"}]},
        ],
    )

    discoveries, failure = verified_harness_discoveries(snapshot)

    assert failure is None
    assert [d.harness_id for d in discoveries] == ["claude", "codex"]
    assert "claude-opus-5" in dict((d.harness_id, d.model_ids) for d in discoveries)["claude"]


# ---------------------------------------------------------------------------
# The pool verdicts of the unified roster: `harnessAccounts` arrives EMPTY
# (every account a named registry row) and is never read; the routing verdict
# rides `accountPools: [{harness_id, next_up}]`.
# ---------------------------------------------------------------------------


def _unified_snapshot(pools, profiles=(), harnesses=None, legacy_accounts=()):
    return _routable_snapshot(pools, profiles, harnesses, legacy_accounts=legacy_accounts)


def test_a_unified_engine_routes_through_account_pools_not_the_empty_legacy_key():
    """The pool row is the routing authority: `harnessAccounts` is `[]` on this
    wire, and a harness skipped for lacking a row there would silently drop
    EVERY harness from the preset."""
    from ouroboros.gateway.onboarding import subscription_routable_harnesses

    routable, refused = subscription_routable_harnesses(_unified_snapshot(
        [_pool("claude", {"kind": "profile", "profileId": "claude-default"}),
         _pool("codex", {"kind": "api_key_route"})],
        [_profile("claude", "claude-default")],
    ))

    assert routable == {"claude": "account 'claude-default' (config_dir_login)"}
    # The pool union's explicit API-key verdict is a refusal.
    assert "API key" in refused["codex"]
    # No pool row: silent absence.
    assert "cursor" not in routable and "cursor" not in refused


def test_a_unified_refusal_still_keeps_a_configured_named_seat_in_the_preset():
    """D-3 through the new wire: a spent window at onboarding time must not
    delete a configured subscription from the once-only preset. On the unified
    wire the configured-seat fallback is the named-profile scan ALONE — there
    is no native fact to read."""
    from ouroboros.gateway.onboarding import subscription_routable_harnesses

    routable, refused = subscription_routable_harnesses(_unified_snapshot(
        [_pool("claude", {"kind": "none", "reason": "every window is spent"}),
         _pool("cursor", {"kind": "none", "reason": "nothing routable"})],
        [_profile("claude", "claude-default")],
    ))

    assert routable == {
        "claude": "account 'claude-default' (config_dir_login); "
                  "no capacity right now (every window is spent)"}
    assert refused == {"cursor": "nothing routable"}


def test_an_unknown_pool_kind_is_fail_safe_and_the_seat_scan_still_answers():
    """The pool union may grow a spelling this reader predates (plan §E: degrade
    honestly). An unknown kind is never a subscription verdict; a configured
    named profile still counts through the seat scan, and a harness with none
    is refused with the unknown state named."""
    from ouroboros.gateway.onboarding import subscription_routable_harnesses

    routable, refused = subscription_routable_harnesses(_unified_snapshot(
        [_pool("claude", {"kind": "quantum_pool"}),
         _pool("codex", {"kind": "quantum_pool"})],
        [_profile("claude", "claude-default")],
    ))

    assert set(routable) == {"claude"}
    assert "unknown routing state 'quantum_pool'" in routable["claude"]
    assert "unknown routing state 'quantum_pool'" in refused["codex"]


def test_out_of_capacity_never_launders_an_api_key_or_an_unusable_seat():
    """The round-one finding must not regress through the new fallback: being out
    of capacity is not evidence of being a subscription. A harness whose only
    seats are API credentials, disabled or unverified stays refused."""
    from ouroboros.gateway.onboarding import subscription_routable_harnesses

    # An unpinned run takes an API key and the only named seat is an API
    # credential: billing the owner's key is exactly what D-3 forbids.
    api_route = subscription_routable_harnesses(
        _routable_snapshot([_pool("codex", {"kind": "api_key_route"})],
                           [_profile("codex", "lagoon", kind="api_key")]))
    # The engine names a seat it does not list; the named seats are unusable.
    only_bad_profiles = subscription_routable_harnesses(_routable_snapshot(
        [_pool("cursor", {"kind": "profile", "profileId": "ghost"})],
        [_profile("cursor", "byok", kind="api_key"),
         _profile("cursor", "off", enabled=False),
         _profile("cursor", "new", verification="not_run")]))

    assert api_route[0] == {} and "API key" in api_route[1]["codex"]
    assert only_bad_profiles[0] == {} and "does not list" in only_bad_profiles[1]["cursor"]


def test_no_routable_account_is_a_typed_failure_that_names_the_reason():
    from ouroboros.gateway.onboarding import verified_harness_discoveries

    discoveries, failure = verified_harness_discoveries(_routable_snapshot(
        [_pool("claude", {"kind": "none", "reason": "no signed-in session is detected"})]))

    assert discoveries == ()
    assert failure is not None and failure.code == "no_verified_account"
    assert "no signed-in session" in failure.detail


def test_an_engine_with_no_accounts_authority_vouches_nothing():
    from ouroboros.gateway.onboarding import verified_harness_discoveries

    reads = {"accounts": "ok", "catalog": "ok"}
    answered = {"daemon": {"state": "running"}, "harnesses": [], "profiles": {}, "reads": reads}
    discoveries, failure = verified_harness_discoveries(answered)

    assert discoveries == ()
    assert failure is not None and failure.code == "no_verified_account"
    for facet in reads:
        for said in ("not_read", "failed"):  # a sign-in ended meanwhile, or one read failed: nothing was counted
            _none, failure = verified_harness_discoveries({**answered, "reads": {**reads, facet: said}})
            assert failure.code == "daemon_unavailable" and "not read" in failure.detail and failure.programs == ()


def test_generic_settings_save_cannot_author_or_clear_preset_facts():
    """Marker and receipt are endpoint-authored: Settings neither writes nor wipes."""
    from ouroboros.gateway.settings import _merge_settings_payload

    merged = _merge_settings_payload(
        {PRESET_MARKER_KEY: "1", SUBAGENTS_RECEIPT_KEY: "old", "TOTAL_BUDGET": 10.0},
        {PRESET_MARKER_KEY: "99", SUBAGENTS_RECEIPT_KEY: "new", "TOTAL_BUDGET": 20.0},
    )

    assert merged[PRESET_MARKER_KEY] == "1"
    assert merged[SUBAGENTS_RECEIPT_KEY] == "old"
    assert merged["TOTAL_BUDGET"] == 20.0

    fresh = _merge_settings_payload(
        {"TOTAL_BUDGET": 10.0},
        {PRESET_MARKER_KEY: "1", SUBAGENTS_RECEIPT_KEY: "new"},
    )
    assert not fresh.get(PRESET_MARKER_KEY)
    assert not fresh.get(SUBAGENTS_RECEIPT_KEY)


def test_get_onboarding_read_writes_nothing(monkeypatch, tmp_path):
    """A READ must never be the first author of settings.json (D-8)."""
    import ouroboros.config as config
    from ouroboros.gateway.onboarding_host import api_onboarding

    for key in _PROVIDER_ENV:
        monkeypatch.delenv(key, raising=False)
    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "SETTINGS_PATH", settings_path)

    app = Starlette(routes=[Route("/api/onboarding", endpoint=api_onboarding)])
    with TestClient(app) as client:
        first = client.get("/api/onboarding")

    assert first.status_code == 200  # the blocking overlay
    assert not settings_path.exists(), "GET /api/onboarding created settings.json"

    # And with a settings file present, its bytes and mtime are untouched.
    settings_path.write_text(json.dumps({"OUROBOROS_MODEL": "openai/gpt-5.6-luna", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full"}),
                             encoding="utf-8")
    before_bytes = settings_path.read_bytes()
    before_mtime = settings_path.stat().st_mtime_ns
    with TestClient(app) as client:
        second = client.get("/api/onboarding")

    assert second.status_code == 200
    assert settings_path.read_bytes() == before_bytes
    assert settings_path.stat().st_mtime_ns == before_mtime


# ---------------------------------------------------------------------------
# The freshness seam: completion derives the WHOLE document from an unlocked
# read and writes that whole dictionary back, so a concurrent owner write
# landing in between would be reverted key by key while the owner is told the
# save succeeded. These drive the real endpoint through the real persist path.
# ---------------------------------------------------------------------------

_WATCHED = "OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS"


def _write_concurrently(path, **values):
    """Another owner write, exactly as a second process would leave the file."""
    current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    current.update(values)
    path.write_text(json.dumps(current, indent=1), encoding="utf-8")


def test_a_concurrent_owner_write_is_refused_and_survives(onboarding, monkeypatch):
    """The defect this seam exists for: the owner flips a setting elsewhere while
    onboarding is being saved, and the save silently puts it back."""
    import ouroboros.gateway.onboarding as gw_onboarding

    onboarding.settings_path.write_text(
        json.dumps({"OPENROUTER_API_KEY": "sk-or-v1-existing", _WATCHED: "true"}, indent=1),
        encoding="utf-8")

    # Land the concurrent write in the window the fingerprint covers: after this
    # request read the document, before it takes the lock.
    real_prepared = gw_onboarding._prepared_settings

    def _prepared_then_interfere(body, read, stored):
        result = real_prepared(body, read, stored)
        _write_concurrently(onboarding.settings_path, **{_WATCHED: "false"})
        return result

    monkeypatch.setattr(gw_onboarding, "_prepared_settings", _prepared_then_interfere)

    response = onboarding.client.post("/api/onboarding/complete", json=dict(WIZARD_PAYLOAD))

    assert response.status_code == 409
    body = response.json()
    assert body["saved"] is False
    assert body["code"] == "onboarding_state_changed"
    # The owner's change is still on disk, and onboarding did NOT complete.
    saved = json.loads(onboarding.settings_path.read_text(encoding="utf-8"))
    assert saved[_WATCHED] == "false"
    assert ONBOARDING_COMPLETED_KEY not in saved


def test_the_advised_retry_actually_succeeds(onboarding, monkeypatch):
    """The refusal tells the owner to finish again, so that must work — and it
    must carry the concurrent value through rather than reverting it."""
    import ouroboros.gateway.onboarding as gw_onboarding

    onboarding.settings_path.write_text(
        json.dumps({"OPENROUTER_API_KEY": "sk-or-v1-existing", _WATCHED: "true"}, indent=1),
        encoding="utf-8")

    real_prepared = gw_onboarding._prepared_settings
    interfered = {"done": False}

    def _interfere_once(body, read, stored):
        result = real_prepared(body, read, stored)
        if not interfered["done"]:
            interfered["done"] = True
            _write_concurrently(onboarding.settings_path, **{_WATCHED: "false"})
        return result

    monkeypatch.setattr(gw_onboarding, "_prepared_settings", _interfere_once)

    assert onboarding.client.post(
        "/api/onboarding/complete", json=dict(WIZARD_PAYLOAD)).status_code == 409
    second = onboarding.client.post("/api/onboarding/complete", json=dict(WIZARD_PAYLOAD))

    assert second.status_code == 200
    saved = json.loads(onboarding.settings_path.read_text(encoding="utf-8"))
    assert saved[_WATCHED] == "false", "the retry must not revert the concurrent change either"
    assert ONBOARDING_COMPLETED_KEY in saved


def test_an_uncontended_save_is_never_refused(onboarding):
    """The check must not cost the ordinary install anything."""
    onboarding.settings_path.write_text(
        json.dumps({"OPENROUTER_API_KEY": "sk-or-v1-existing"}, indent=1), encoding="utf-8")

    response = onboarding.client.post("/api/onboarding/complete", json=dict(WIZARD_PAYLOAD))

    assert response.status_code == 200
    assert ONBOARDING_COMPLETED_KEY in json.loads(
        onboarding.settings_path.read_text(encoding="utf-8"))


def test_a_connected_agy_account_composes_with_core_reviewers(onboarding):
    # The REAL agy wire shape (Claudexor INV-135): a harness with no default
    # credential store reports its harness ROW "unavailable" structurally and
    # its next_up as kind="none" (the default credential is never ready), so
    # the routable verdict comes from the CONFIGURED-profile fallback over the
    # verified named profile. The old fixture's status:"ok" native agy account
    # cannot occur.
    onboarding.calls["snapshot_payload"] = {
        "daemon": {"state": "running"},
        "harnesses": [
            {"id": "claude", "status": "ok", "enabled": True,
             "models": [{"id": "claude-opus-5-5"}, {"id": "claude-opus-5"}, {"id": "claude-sonnet-5"},
                        {"id": "claude-fable-5"}, {"id": "claude-opus-4-6"}]},
            {"id": "agy", "status": "unavailable", "enabled": True,
             "models": [{"id": "gemini-3.8-flash-high"}, {"id": "gemini-3.1-pro-high"}]},
        ],
        "profiles": {
            # next_up kind="none": the engine returns none whenever the
            # DEFAULT credential is not ready, which is agy's permanent state —
            # the routable verdict must come from the configured-profile
            # fallback, not from a profile-kind next_up.
            "profiles": [_profile("claude", "claude-default"), _profile("agy", "work")],
            "harnessAccounts": [],
            "accountPools": [_pool("claude", {"kind": "profile", "profileId": "claude-default"}),
                             _pool("agy", {"kind": "none", "reason": "no default credential store"})],
        },
    }

    response = onboarding.client.post(
        "/api/onboarding/complete",
        json={**WIZARD_PAYLOAD, "subscriptionsConnected": True},
    )

    assert response.status_code == 200, response.text
    saved = onboarding.saved()
    items = json.loads(saved[SUBAGENTS_SETTING])["items"]
    assert "agy=gemini-3.8-flash-high" in [row["route"]["target_id"] for row in items]
    # The review pool is the marked rows: the core reviewers, never an agy session.
    reviewers = [row["route"]["target_id"] for row in items if row.get("review_eligible") is True]
    assert reviewers and all("agy=" not in target for target in reviewers)
    assert "OUROBOROS_REVIEWER_SLOTS" not in saved
    assert onboarding.calls["supervisor"] == 1


def test_an_unavailable_harness_row_with_a_verified_named_profile_is_routable():
    # The runnability proof for a named profile is its own doctor probe, not
    # the harness row: agy's row is STRUCTURALLY "unavailable" (no default
    # credential store, Claudexor INV-135), and refusing on the row alone made
    # the Agy task-actor policy unreachable on the real wire shape. A
    # native default seat still requires a runnable row (its only signal).
    from ouroboros.gateway.onboarding import subscription_routable_harnesses

    snapshot = {
        "harnesses": [{"id": "agy", "status": "unavailable", "enabled": True}],
        "profiles": {"profiles": [_profile("agy", "work")], "harnessAccounts": [],
                     "accountPools": [_pool("agy", {"kind": "profile", "profileId": "work"})]},
    }
    routable, refused = subscription_routable_harnesses(snapshot)
    assert "agy" in routable, refused
    assert "no default credential store" in routable["agy"]

    # Same row with no vouched named seat: refused — nothing else can vouch a
    # seat on a row that reads unavailable.
    snapshot = {
        "harnesses": [{"id": "agy", "status": "unavailable", "enabled": True}],
        "profiles": {"profiles": [], "harnessAccounts": [],
                     "accountPools": [_pool("agy", {"kind": "none", "reason": "no default credential store"})]},
    }
    routable, refused = subscription_routable_harnesses(snapshot)
    assert "agy" not in routable
    assert refused["agy"] == "the engine reports it unavailable"


# --- the preview judges a draft against the keys the runtime resolves (#2969) ---

_WORK_ROW = {"kind": "openai", "name": "work", "api_key": "row-work-key-0001"}


def _bootstrap_draft(onboarding, monkeypatch, **environ) -> dict:
    """The API-only draft the wizard posts, from the real bootstrap of an install whose environment holds ``environ``."""
    from ouroboros.gateway import onboarding_host
    from ouroboros.provider_models import CONNECTIONS_KEY

    for key in (CONNECTIONS_KEY, "OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS"):
        monkeypatch.delenv(key, raising=False)
    for key, value in environ.items():
        monkeypatch.setenv(key, value)
    app = Starlette(routes=[Route("/api/onboarding/bootstrap", endpoint=onboarding_host.api_onboarding_bootstrap)])
    app.state.drive_root = onboarding.settings_path.parent
    with TestClient(app) as client:
        state = client.get("/api/onboarding/bootstrap").json()["bootstrap"]["initialState"]
    return {CONNECTIONS_KEY: state["connections"], "OPENAI_API_KEY": state["openaiKey"],
            "connections_if_unchanged": state["connections_if_unchanged"],
            "OUROBOROS_MODEL": state["mainModel"], "OUROBOROS_MODEL_LIGHT": state["lightModel"],
            "OUROBOROS_MODEL_FALLBACKS": state["fallbackModel"],
            "OUROBOROS_RUNTIME_MODE": "advanced", "TOTAL_BUDGET": 25.0, "OUROBOROS_PER_TASK_COST_USD": 5.0,
            "subscriptionsConnected": False}


@pytest.mark.parametrize(("environ", "key", "echo"), [
    ({"OUROBOROS_CONNECTIONS": json.dumps([_WORK_ROW])}, "openai@work", None),
    ({"OPENAI_API_KEY": "env-built-in-key-0001"}, "openai", None),
    ({"OPENAI_API_KEY": " env-built-in-key-0001 "}, "openai", None),
    ({"OUROBOROS_CONNECTIONS": json.dumps([{**_WORK_ROW, "api_key": " row-work-key-0001"}])}, "openai@work", " row-wor..."),
], ids=["named", "built-in", "padded-built-in", "older-page"])
def test_an_environment_only_key_previews_and_completes_as_the_runtime_reads_it(onboarding, monkeypatch, environ, key, echo):
    """The wizard shows an operator's key masked (or as the configured placeholder); preview and completion read it
    where the runtime does, so the reviewers the preview shows are the ones the install then runs."""
    import ouroboros.config as config
    from ouroboros.llm_routing import resolve_target
    from ouroboros.secret_masking import CONFIGURED_SECRET_PLACEHOLDER

    draft = _bootstrap_draft(onboarding, monkeypatch, **environ)
    assert draft["OUROBOROS_MODEL"].startswith(f"{key}::")
    if echo:
        draft["OUROBOROS_CONNECTIONS"][0]["api_key"] = echo
    if key == "openai":
        assert draft["OPENAI_API_KEY"] == CONFIGURED_SECRET_PLACEHOLDER
    preview = onboarding.client.post("/api/onboarding/subagents/preview", json=draft)
    assert preview.status_code == 200, preview.text
    reviewers = [row["route"]["target_id"] for row in preview.json()["available_subagents"]["items"]
                 if row.get("review_eligible")]
    assert reviewers and all(target.startswith(f"{key}::") for target in reviewers)
    assert not onboarding.settings_path.exists()  # previewing writes nothing
    done = onboarding.client.post("/api/onboarding/complete", json={
        **draft, SUBAGENTS_SETTING: preview.json()["available_subagents"], "attempt_id": "env-only-key-0000001"})
    assert done.status_code == 200, done.text
    loaded = config.load_settings()
    assert loaded["OUROBOROS_MODEL"] == draft["OUROBOROS_MODEL"]
    marked = [row["route"]["target_id"] for row in json.loads(loaded[SUBAGENTS_SETTING])["items"]
              if row.get("review_eligible")]
    assert marked == reviewers and all(resolve_target(target, loaded).get("api_key") for target in marked)
    if key == "openai":
        # Start saves the resolved flat credential, not its placeholder. A masked named launch row above does not pin its key.
        assert onboarding.saved()["OPENAI_API_KEY"] == environ["OPENAI_API_KEY"]
        assert resolve_target(draft["OUROBOROS_MODEL"], loaded)["api_key"] == environ["OPENAI_API_KEY"].strip()
        monkeypatch.setenv("OPENAI_API_KEY", "env-built-in-key-0002")
        assert config.load_settings()["OPENAI_API_KEY"] == environ["OPENAI_API_KEY"]
    else:
        assert not onboarding.saved().get("OUROBOROS_CONNECTIONS")
        rotated = {**_WORK_ROW, "api_key": "row-work-key-0002"}
        monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps([rotated]))
        assert config.load_settings()["OUROBOROS_CONNECTIONS"] == [rotated]


def test_start_keeps_only_the_masks_of_each_provider_field(onboarding):
    from ouroboros.secret_masking import CONFIGURED_SECRET_PLACEHOLDER

    stored = {"OPENAI_API_KEY": "old-api-key", "GIGACHAT_PASSWORD": "old-password",
              "ANTHROPIC_API_KEY": " kept-key-with-padding ", "DEEPSEEK_API_KEY": " old-key-with-padding "}
    onboarding.settings_path.write_text(json.dumps(stored), encoding="utf-8")
    typed = {"OPENAI_API_KEY": "abcd...", "GIGACHAT_PASSWORD": "pass..."}
    response = onboarding.client.post("/api/onboarding/complete", json={
        **WIZARD_PAYLOAD, **typed, "skipSubscriptionPresets": True,
        "ANTHROPIC_API_KEY": CONFIGURED_SECRET_PLACEHOLDER, "DEEPSEEK_API_KEY": " old-key..."})
    assert response.status_code == 200, response.text
    saved = onboarding.saved()
    assert {key: saved[key] for key in stored} == {**stored, **typed}


@pytest.mark.parametrize("choice", ["omit", "echo", "add_and_label"])
def test_start_stores_its_form_but_not_operator_rows_and_unshown_values(onboarding, monkeypatch, choice):
    from ouroboros import config
    from ouroboros.gateway.onboarding import _setup_read
    from ouroboros.gateway.secret_rows import mask_connections
    from ouroboros.settings_defaults import EXPLICIT_BLANKS_KEY
    from ouroboros.settings_launch_inputs import list_layer_key

    api, mcp = "OUROBOROS_CONNECTIONS", "MCP_SERVERS"
    launch_api = {"kind": "openai-compatible", "name": "launch", "base_url": "https://launch.example.invalid/v1",
                  "api_key": "fixture-launch-api-A"}
    launch_mcp = {"id": "launch", "url": "https://launch.example.invalid/mcp", "auth_token": "fixture-launch-mcp-A"}
    local_mcp = {"id": "local", "url": "https://local.example.invalid/mcp", "enabled": True}
    local_api = {"kind": "openai-compatible", "name": "local", "base_url": "https://local.example.invalid/v1",
                 "api_key": "fixture-local-api"}
    layer = {"choices": {"removed": None}, "order": ["local", "launch"]}
    objective, daily = "OUROBOROS_EVOLUTION_PERSISTENT_OBJECTIVE", "OUROBOROS_CONSCIOUSNESS_DAILY_USD"
    onboarding.settings_path.write_text(json.dumps({mcp: [local_mcp], list_layer_key(mcp): layer,
                                                     objective: "", EXPLICIT_BLANKS_KEY: [objective]}), encoding="utf-8")
    monkeypatch.setenv(api, json.dumps([launch_api]))
    monkeypatch.setenv(mcp, json.dumps([launch_mcp]))
    monkeypatch.setenv(daily, "19")
    monkeypatch.setenv(objective, "fixture launch objective")
    body = {**WIZARD_PAYLOAD, "skipSubscriptionPresets": True, "OUROBOROS_MODEL_LIGHT": ""}
    if choice != "omit":
        body[api] = mask_connections(_setup_read()[0][api])
    if choice == "add_and_label":
        body[api][0]["label"] = "Owner's label"
        body[api].insert(0, local_api)  # preserve the chosen order as well as who owns each credential
    response = onboarding.client.post("/api/onboarding/complete", json=body)
    assert response.status_code == 200, response.text
    saved = onboarding.saved()
    assert saved["OPENROUTER_API_KEY"] == body["OPENROUTER_API_KEY"] and saved["TOTAL_BUDGET"] == body["TOTAL_BUDGET"]
    assert saved["OUROBOROS_MODEL_LIGHT"] == "" and daily not in saved
    assert saved[mcp] == [local_mcp] and saved[list_layer_key(mcp)] == layer
    assert saved.get(api, []) == ([local_api] if choice == "add_and_label" else [])
    # Only the saved blank is one: Start makes no choice of the local model or the skills folder, which it was not sent.
    assert saved[EXPLICIT_BLANKS_KEY] == [objective] and saved[objective] == config.load_settings()[objective] == ""
    assert not {"LOCAL_MODEL_SOURCE", "LOCAL_MODEL_CHAT_FORMAT", "OUROBOROS_SKILLS_REPO_PATH"} & saved.keys()
    projected = onboarding.calls["env"][-1]
    assert projected[api] == _setup_read()[0][api] and projected[mcp] == [local_mcp, launch_mcp]
    monkeypatch.setenv(daily, "31")
    rotated_api, rotated_mcp = ({**launch_api, "api_key": "fixture-launch-api-B"},
                               {**launch_mcp, "auth_token": "fixture-launch-mcp-B"})
    monkeypatch.setenv(api, json.dumps([rotated_api]))
    monkeypatch.setenv(mcp, json.dumps([rotated_mcp, {**launch_mcp, "id": "removed"}]))
    loaded = config.load_settings()
    assert loaded[daily] == 31 and loaded[mcp] == [local_mcp, rotated_mcp]
    assert loaded[api] == ([local_api, {**rotated_api, "label": "Owner's label"}]
                           if choice == "add_and_label" else [rotated_api])


@pytest.mark.parametrize("race", ["moved_endpoint", "changed_after_validation"])
def test_start_refuses_a_stale_launch_row_and_runs_no_post_save_effects(onboarding, monkeypatch, race):
    from ouroboros import config
    from ouroboros.gateway import onboarding as gateway
    from ouroboros.gateway.secret_rows import mask_connections

    key = "OUROBOROS_CONNECTIONS"
    row = {"kind": "openai-compatible", "name": "launch", "base_url": "https://first.example.invalid/v1",
           "api_key": "fixture-first-credential"}
    monkeypatch.setenv(key, json.dumps([row]))
    onboarding.settings_path.write_text(json.dumps({"TOTAL_BUDGET": 30}), encoding="utf-8")
    config.load_settings(migrate=True)
    before = onboarding.settings_path.read_bytes()
    body = {**WIZARD_PAYLOAD, key: mask_connections([row]), "skipSubscriptionPresets": True}
    if race == "moved_endpoint":
        monkeypatch.setenv(key, json.dumps([{**row, "base_url": "https://next.example.invalid/v1"}]))
        expected = "launch_rows_changed"
    else:
        prepared = gateway._prepared_settings

        def rotate_after_deciding(*args):
            result = prepared(*args)
            monkeypatch.setenv(key, json.dumps([{**row, "api_key": "fixture-next-credential"}]))
            return result

        monkeypatch.setattr(gateway, "_prepared_settings", rotate_after_deciding)
        expected = "onboarding_state_changed"
    response = onboarding.client.post("/api/onboarding/complete", json=body)
    assert response.status_code == 409 and response.json()["code"] == expected and not response.json()["saved"]
    assert onboarding.settings_path.read_bytes() == before
    assert not onboarding.calls["env"] and not onboarding.calls["supervisor"] and not onboarding.calls["side_effects"]


@pytest.mark.parametrize("edit", ["stale-manual", "stale-profile", "clear", "replace"])
def test_setup_distinguishes_an_untouched_key_from_an_explicit_edit(onboarding, monkeypatch, edit):
    from ouroboros import hopscotch
    from ouroboros.provider_models import CONNECTIONS_KEY as api

    blank = "  \t         "
    manual = {"kind": "openai-compatible", "name": "manual", "base_url": "https://manual.example.invalid/v1",
              "api_key": blank}
    profiled = {**manual, "name": "hopscotch", "profile": hopscotch.PROFILE, "base_url": hopscotch.BASE_URL, "enabled": False}
    onboarding.settings_path.write_text(json.dumps({api: [manual, profiled]}), encoding="utf-8")
    draft = _bootstrap_draft(onboarding, monkeypatch)
    assert [row["api_key"] for row in draft[api]] == ["***", ""]
    # A second tab saves a working key after this tab read the bootstrap, but before Start reads the document.
    updated = [manual.copy(), profiled.copy()]
    updated[int(edit == "stale-profile")]["api_key"] = "fixture-newer-api-key"
    onboarding.settings_path.write_text(json.dumps({api: updated}), encoding="utf-8")
    if edit.startswith("stale-"):
        response = onboarding.client.post("/api/onboarding/complete", json={**draft, **WIZARD_PAYLOAD})
        assert response.status_code == 409 and not response.json()["saved"]
        assert onboarding.saved()[api] == updated
        return
    draft = _bootstrap_draft(onboarding, monkeypatch)
    draft[api][0]["api_key"] = "" if edit == "clear" else "fixture-replacement-key"
    response = onboarding.client.post("/api/onboarding/complete", json={**draft, **WIZARD_PAYLOAD})
    assert response.status_code == 200, response.text
    assert onboarding.saved()[api][0] == {**manual, "api_key": draft[api][0]["api_key"]}


@pytest.mark.parametrize("blank,typed", [
    (" ", None), (" " * 12, None), (" ", ""), (" ", "fixture-replacement-key")],
    ids=["kept", "kept-long", "cleared", "replaced"])
def test_start_without_the_read_token_keeps_a_newer_manual_key(onboarding, monkeypatch, blank, typed):
    """An older page sends its whole list back without ``connections_if_unchanged``. A manual key of blanks alone reads as
    a kept key, so the key saved since in another window stays; an explicit clear or replacement still lands."""
    from ouroboros.provider_models import CONNECTIONS_KEY as api

    row = {"kind": "openai-compatible", "name": "manual", "base_url": "https://manual.example.invalid/v1"}

    def store(key):
        onboarding.settings_path.write_text(json.dumps({api: [{**row, "api_key": key}]}), encoding="utf-8")

    store(blank)
    draft = _bootstrap_draft(onboarding, monkeypatch)
    del draft["connections_if_unchanged"]
    store("fixture-newer-api-key")
    if typed is not None:
        draft[api][0]["api_key"] = typed
    response = onboarding.client.post("/api/onboarding/complete", json={**draft, **WIZARD_PAYLOAD})
    assert response.status_code == 200, response.text
    assert onboarding.saved()[api][0]["api_key"] == ("fixture-newer-api-key" if typed is None else typed)


@pytest.mark.parametrize("sent,key", [
    ({}, "fixture-newer-api-key"), ({"DEEPSEEK_API_KEY": ""}, ""), ({"DEEPSEEK_API_KEY": "fixture-typed-api-key"}, "fixture-typed-api-key"),
], ids=["left-out", "cleared", "typed"])
def test_start_keeps_a_built_in_key_the_page_never_showed(onboarding, sent, key):
    """A page opened before a key existed leaves that blank field out (``ownChanges``), so the key saved since
    in another window stays, and an address with all that goes with it. A field the body names still clears or replaces."""
    newer = {"DEEPSEEK_API_KEY": "fixture-newer-api-key", "OPENAI_COMPATIBLE_BASE_URL": "https://lab.example.invalid/v1",
             "OPENAI_COMPATIBLE_API_KEY": "fixture-lab-key", "OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE": "15m"}
    onboarding.settings_path.write_text(json.dumps(newer), encoding="utf-8")
    response = onboarding.client.post("/api/onboarding/complete", json={**WIZARD_PAYLOAD, **sent})
    assert response.status_code == 200, response.text
    saved = onboarding.saved()
    assert {name: saved.get(name, "") for name in newer} == {**newer, "DEEPSEEK_API_KEY": key}
    # The page still shows the address it opened with: the newer server's key must not go there.
    older = {"OPENAI_COMPATIBLE_BASE_URL": "https://older.example.invalid/v1"}
    assert onboarding.client.post("/api/onboarding/complete", json={**WIZARD_PAYLOAD, **older}).status_code == 200
    assert {**older, "OPENAI_COMPATIBLE_API_KEY": ""}.items() <= onboarding.saved().items()


@pytest.mark.parametrize("limit", [5.0, 0], ids=["lowered", "none"])
def test_start_keeps_the_access_and_the_limits_chosen_in_another_window(onboarding, limit):
    """The page opened with Advanced and other limits. Chosen since in another window, they are money and rights, so a
    page that did not change them does not name them (``ownChanges``) and Start leaves them, "no limit" (0) too; a limit
    cleared there is an answer."""
    from ouroboros.settings_defaults import SETTINGS_DEFAULTS

    lowered = {"OUROBOROS_RUNTIME_MODE": "light", "TOTAL_BUDGET": limit, "OUROBOROS_PER_TASK_COST_USD": 2.0,
               "OUROBOROS_SKILLS_REPO_PATH": "/fixture/skills"}
    onboarding.settings_path.write_text(json.dumps({**WIZARD_PAYLOAD, **lowered}), encoding="utf-8")
    body = {key: value for key, value in WIZARD_PAYLOAD.items() if key not in lowered}
    response = onboarding.client.post("/api/onboarding/complete", json=body)
    assert response.status_code == 200, response.text
    assert lowered.items() <= onboarding.saved().items()
    assert onboarding.client.post("/api/onboarding/complete", json={**body, "TOTAL_BUDGET": ""}).status_code == 200
    assert {**lowered, "TOTAL_BUDGET": SETTINGS_DEFAULTS["TOTAL_BUDGET"]}.items() <= onboarding.saved().items()


@pytest.mark.parametrize("profile,launched", [
    ("kimi-code", False), ("kimi-payg", True), ("qwencloud", False), ("qwencloud", True),
])
def test_legacy_setup_round_trips_a_kept_key_on_existing_profiles(onboarding, monkeypatch, profile, launched):
    from ouroboros import kimi_code, kimi_payg, qwencloud
    from ouroboros.provider_models import CONNECTIONS_KEY as api

    addresses = {kimi_code.PROFILE: kimi_code.BASE_URL, kimi_payg.PROFILE: kimi_payg.BASE_URL,
                 qwencloud.PROFILE: "https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1"}
    row = {"kind": "openai-compatible", "name": "spare", "enabled": False, "profile": profile,
           "base_url": addresses[profile]}

    def store(key):
        onboarding.settings_path.write_text(json.dumps({api: [{**row, "api_key": key}]}), encoding="utf-8")

    if not launched:
        store(" ")
    launch = {api: json.dumps([{**row, "api_key": " "}])} if launched else {}
    draft = _bootstrap_draft(onboarding, monkeypatch, **launch)
    assert draft[api] == [{**row, "api_key": "***"}]
    del draft["connections_if_unchanged"]  # The existing client format also accepts a kept key.
    store("fixture-newer-api-key")
    response = onboarding.client.post("/api/onboarding/complete", json={**draft, **WIZARD_PAYLOAD})
    assert response.status_code == 200, response.text
    assert onboarding.saved()[api] == [{**row, "api_key": "fixture-newer-api-key"}]


@pytest.mark.parametrize(("blank", "launch_fields", "editor_fields"), [
    ("", {}, {}),
    (" \t ", {}, {}),
    (" ", {"ollama_keep_alive": "15M"}, {"ollama_keep_alive": "15m"}),
    (" ", {"ollama_keep_alive": " \t "}, {"ollama_keep_alive": ""}),
    (" ", {}, {"ollama_keep_alive": ""}),
], ids=["empty-key", "padded-key", "keep-alive-case", "keep-alive-blank", "keep-alive-unset"])
def test_start_does_not_pin_a_launch_row_normalized_by_the_editor(
        onboarding, monkeypatch, blank, launch_fields, editor_fields):
    from ouroboros.config import load_settings
    from ouroboros.provider_models import CONNECTIONS_KEY as api

    row = {"kind": "openai-compatible", "name": "launch", "base_url": "  https://launch.example.invalid/v1  ",
           "api_key": blank, **launch_fields}
    neighbour = {**_WORK_ROW, "api_surface": "responses"}
    draft = _bootstrap_draft(onboarding, monkeypatch, **{api: json.dumps([row])})
    # The shared editor trims addresses and posts the choice the keep-alive select shows.
    launch = draft[api][0]
    assert launch == {**row, "api_key": "***" if blank else ""}
    draft[api] = [{**launch, "base_url": launch["base_url"].strip(), **editor_fields}, neighbour]
    response = onboarding.client.post("/api/onboarding/complete", json={**draft, **WIZARD_PAYLOAD})
    assert response.status_code == 200, response.text
    assert onboarding.saved()[api] == [neighbour]
    assert load_settings()[api] == [row, neighbour]
    rotated = {**row, "api_key": "fixture-rotated-api-key"}
    monkeypatch.setenv(api, json.dumps([rotated]))
    assert load_settings()[api] == [rotated, neighbour]
    monkeypatch.delenv(api)
    assert load_settings()[api] == [neighbour]


@pytest.mark.parametrize(("key", "edit"), [
    ("", {"ollama_keep_alive": "30m"}),
    ("", {"ollama_keep_alive": ""}),
    (" ", {"ollama_keep_alive": "30m"}),
    (" ", {"ollama_keep_alive": ""}),
    ("fixture-launch-api", {"api_key": "fixture-replacement-key"}),
    ("fixture-launch-api", {"api_key": ""}),
], ids=["change-keep-alive", "clear-keep-alive", "masked-change", "masked-clear", "replace-key", "clear-key"])
def test_start_keeps_a_genuinely_edited_manual_launch_row(onboarding, monkeypatch, key, edit):
    from ouroboros.config import load_settings
    from ouroboros.provider_models import CONNECTIONS_KEY as api

    row = {"kind": "openai-compatible", "name": "launch", "base_url": "https://launch.example.invalid/v1",
           "api_key": key, "ollama_keep_alive": "15M"}
    draft = _bootstrap_draft(onboarding, monkeypatch, **{api: json.dumps([row])})
    edited = {**draft[api][0], "ollama_keep_alive": "15m", **edit}
    response = onboarding.client.post("/api/onboarding/complete", json={**draft, **WIZARD_PAYLOAD, api: [edited]})
    if key == " ":
        assert edited["api_key"] == "***"
        # A mask is not permission to copy an operator's key to a different transport.
        assert response.status_code == 409 and response.json()["code"] == "launch_rows_changed"
        assert not response.json()["saved"] and load_settings()[api] == [row]
        return
    assert response.status_code == 200, response.text
    assert onboarding.saved()[api] == [edited]
    monkeypatch.delenv(api)
    assert load_settings()[api] == [edited]


@pytest.mark.parametrize("case", ["disabled-row", "masked-row-of-another-key", "placeholder-without-a-key"])
def test_a_draft_without_a_key_the_runtime_resolves_is_refused_by_both(onboarding, monkeypatch, case):
    """No other key stands in: a disabled row, a masked row naming a key the install lacks (the operator's other key
    is not borrowed) and the configured-key placeholder with no key anywhere all leave the draft without access."""
    from ouroboros.secret_masking import CONFIGURED_SECRET_PLACEHOLDER

    environ = {"disabled-row": {"OUROBOROS_CONNECTIONS": json.dumps([{**_WORK_ROW, "enabled": False}])},
               "masked-row-of-another-key": {"OUROBOROS_CONNECTIONS": json.dumps([_WORK_ROW])},
               "placeholder-without-a-key": {}}[case]
    draft = _bootstrap_draft(onboarding, monkeypatch, **environ)
    if case == "masked-row-of-another-key":
        draft["OUROBOROS_CONNECTIONS"] = [{**row, "name": "home"} for row in draft["OUROBOROS_CONNECTIONS"]]
        draft["OUROBOROS_MODEL"] = "openai@home::gpt-5.6-terra"
    if case == "placeholder-without-a-key":
        draft["OPENAI_API_KEY"] = CONFIGURED_SECRET_PLACEHOLDER
    preview = onboarding.client.post("/api/onboarding/subagents/preview", json=draft)
    assert preview.status_code == 400 and "before continuing" in preview.json()["error"], preview.text
    done = onboarding.client.post("/api/onboarding/complete", json={**draft, "attempt_id": f"refused-{case}"})
    assert done.status_code == 400, done.text
    assert not onboarding.settings_path.exists()


@pytest.mark.parametrize("environ", [
    {"GIGACHAT_CREDENTIALS": "env-gigachat-authorization-key"},
    {"GIGACHAT_USER": "env-gigachat-user", "GIGACHAT_PASSWORD": "short"},  # a password is no API key: any length
    {"GIGACHAT_USER": "env-gigachat-user", "GIGACHAT_PASSWORD": " short "},
], ids=["authorization-key", "user-and-password", "kept-password-with-spaces"])
def test_a_built_in_gigachat_key_previews_and_completes_on_the_built_in_route(onboarding, monkeypatch, environ):
    """Either of GigaChat's declared ways to be ready, from the environment: the bootstrap shows a secret only as the
    configured placeholder, and the draft built from it previews and completes on ``gigachat::``."""
    import ouroboros.config as config
    from ouroboros.gateway import onboarding_host
    from ouroboros.secret_masking import CONFIGURED_SECRET_PLACEHOLDER

    for key in ("GIGACHAT_CREDENTIALS", "GIGACHAT_USER", "GIGACHAT_PASSWORD"):
        monkeypatch.delenv(key, raising=False)
    draft = _bootstrap_draft(onboarding, monkeypatch, **environ)
    app = Starlette(routes=[Route("/api/onboarding/bootstrap", endpoint=onboarding_host.api_onboarding_bootstrap)])
    app.state.drive_root = onboarding.settings_path.parent
    with TestClient(app) as client:
        state = client.get("/api/onboarding/bootstrap").json()["bootstrap"]["initialState"]
    secrets = {"GIGACHAT_CREDENTIALS": "gigachatCredentials", "GIGACHAT_PASSWORD": "gigachatPassword"}
    for key, state_key in secrets.items():
        assert state[state_key] == (CONFIGURED_SECRET_PLACEHOLDER if key in environ else "")
        draft[key] = state[state_key]
    draft["GIGACHAT_USER"] = state["gigachatUser"]
    assert state["mainModel"].startswith("gigachat::")
    draft.update(OUROBOROS_MODEL=state["mainModel"], OUROBOROS_MODEL_LIGHT=state["lightModel"],
                 OUROBOROS_MODEL_FALLBACKS=state["fallbackModel"])
    preview = onboarding.client.post("/api/onboarding/subagents/preview", json=draft)
    assert preview.status_code == 200, preview.text
    reviewers = [row["route"]["target_id"] for row in preview.json()["available_subagents"]["items"]
                 if row.get("review_eligible")]
    assert reviewers and all(target.startswith("gigachat::") for target in reviewers)
    done = onboarding.client.post("/api/onboarding/complete", json={
        **draft, SUBAGENTS_SETTING: preview.json()["available_subagents"], "attempt_id": "built-in-gigachat-0001"})
    assert done.status_code == 200, done.text
    assert config.load_settings()["OUROBOROS_MODEL"] == state["mainModel"]
    for key in secrets.keys() & environ.keys():
        assert onboarding.saved()[key] == environ[key]


_OWN_ROW = {"subagent_id": "owner-helper", "recommended_use": "The owner's own helper, no reviewer marked.",
            "route": {"kind": "api_model", "target_id": "openai/gpt-5.6-sol"}}


@pytest.mark.parametrize("catalog", [
    {"enabled": True, "items": []},  # explicitly empty
    {"enabled": False, "items": []},  # Off
    {"enabled": True, "items": [_OWN_ROW]},  # rows, none marked Reviewer
    None,  # control: never configured, the wizard's to generate
], ids=["empty", "off", "unmarked", "automatic"])
@pytest.mark.parametrize("where", ["saved", "operator"])
def test_connected_subscriptions_keep_the_installs_own_catalog_and_generate_only_an_automatic_one(
        onboarding, monkeypatch, catalog, where):
    """#2969: reopening setup with subscriptions connected shows and saves a catalog the install has (saved, or an
    operator's variable) as it is, empty, Off and unmarked included; only an automatic one gains the reviewers."""
    from ouroboros.configured_subagents import configured_subagents_dict, normalize_configured_subagents

    def canonical(value):
        return configured_subagents_dict(normalize_configured_subagents(value)[0])

    if catalog is not None and where == "saved":
        onboarding.settings_path.write_text(json.dumps({**WIZARD_PAYLOAD, SUBAGENTS_SETTING: json.dumps(catalog)}),
                                            encoding="utf-8")
    elif catalog is not None:  # no document: the install-time preset applies, over the operator's catalog
        monkeypatch.setenv(SUBAGENTS_SETTING, json.dumps(catalog))
    draft = {**WIZARD_PAYLOAD, "subscriptionsConnected": True}
    first = onboarding.client.post("/api/onboarding/subagents/preview", json=draft)  # the wizard's first: no catalog
    assert first.status_code == 200, first.text
    shown = first.json()["available_subagents"]
    again = onboarding.client.post("/api/onboarding/subagents/preview", json={**draft, SUBAGENTS_SETTING: shown})
    assert again.status_code == 200, again.text
    assert again.json()["available_subagents"] == shown  # the visible catalog previews as itself
    done = onboarding.client.post("/api/onboarding/complete", json={
        **draft, SUBAGENTS_SETTING: shown, "attempt_id": f"own-catalog-{where}-0001"})
    assert done.status_code == 200, done.text
    after = canonical(onboarding.saved()[SUBAGENTS_SETTING])
    if catalog is None:
        assert [(row["route"]["target_id"], row.get("review_eligible", False)) for row in shown["items"]
                if row.get("review_eligible")] == [("claude=claude-opus-5-5", True), ("codex=gpt-5.6-sol", True)]
        assert after == shown
    else:
        assert shown == canonical(catalog) == after, (shown, after)


# ---------------------------------------------------------------------------
# Start saves the list the wizard showed (owner 2026-12-20): a posted list that is empty (Off too), holds a
# Reviewer mark (a switched-off one too) or whose empty pool the owner confirmed picks no reviewer seat at all
# (``keeps_posted``). The account and model-list checks and the save judge stay; an unmarked list sent without the
# confirmation still gains the preset's reviewers (test_completion_validates_but_never_replaces_owner_edited_actor_rows).
# ---------------------------------------------------------------------------

_CODEX_ONLY = {
    "daemon": {"state": "running"},
    "harnesses": [{"id": "codex", "status": "ok", "enabled": True,
                   "models": [{"id": "gpt-5.6-sol"}, {"id": "gpt-5.6-terra"}, {"id": "gpt-5.5"}]}],
    "profiles": _routed("codex"),
}
# The Codex reviewer the preset recommends for that list, marked and switched off. Before, it stood for the seat,
# left no reviewer switched on and refused the whole Start (503 preset_failed_pool_validation), confirmed or not.
_OFF_REVIEWER = {"subagent_id": "review-codex", "recommended_use": "Reviews changes as a second opinion.",
                 "route": {"kind": "agent_session", "target_id": "codex=gpt-5.6-sol"}, "effort": "medium",
                 "review_eligible": True, "enabled": False}


def _shown_then_started(onboarding, catalog, **extra):
    """The wizard's preview of ``catalog`` and the Start that sends what it showed, with the same ``extra``."""
    draft = {**WIZARD_PAYLOAD, "subscriptionsConnected": True, SUBAGENTS_SETTING: catalog, **extra}
    preview = onboarding.client.post("/api/onboarding/subagents/preview", json=draft)
    assert preview.status_code == 200, preview.text
    assert preview.json()["diagnostics"] == []  # no seat was picked, so none was omitted either
    shown = preview.json()["available_subagents"]
    return shown, onboarding.client.post("/api/onboarding/complete", json={**draft, SUBAGENTS_SETTING: shown})


def _seats(done) -> list:
    surfaces = done.json()["preset"]["receipt"]["surfaces"]
    return [*surfaces["triad"], *surfaces["scope"]]


@pytest.mark.parametrize("catalog, extra", [
    ({"enabled": True, "items": []}, {}),
    ({"enabled": False, "items": []}, {}),
    ({"enabled": True, "items": [_OWN_ROW]}, {"allow_empty_review_pool": True}),
], ids=["emptied", "off", "confirmed-unmarked"])
def test_a_list_left_without_reviewers_is_saved_as_shown_and_picks_no_reviewer(onboarding, catalog, extra):
    from ouroboros.configured_subagents import configured_subagents_dict, normalize_configured_subagents
    from ouroboros.reviewer_slot_config import review_pool_rows

    generated = onboarding.client.post("/api/onboarding/subagents/preview",
                                       json={**WIZARD_PAYLOAD, "subscriptionsConnected": True})
    assert generated.status_code == 200, generated.text  # no list sent, the one not read yet: the preset's reviewers
    assert [row["route"]["target_id"] for row in generated.json()["available_subagents"]["items"]
            if row.get("review_eligible")] == ["claude=claude-opus-5-5", "codex=gpt-5.6-sol"]
    shown, done = _shown_then_started(onboarding, catalog, **extra)
    assert shown == configured_subagents_dict(normalize_configured_subagents(catalog)[0])
    assert done.status_code == 200, done.text
    saved = onboarding.saved()
    assert json.loads(saved[SUBAGENTS_SETTING]) == shown
    assert review_pool_rows(saved) == []  # Main reviews alone, as Choose access said
    assert _seats(done) == [] and done.json()["preset"]["receipt"]["review_pool"] == []
    assert json.loads(saved[SUBAGENTS_RECEIPT_KEY])["surfaces"]["triad"] == []
    assert onboarding.calls["snapshot"] == 3  # every request still verified the accounts and their model lists


def test_task_only_subscription_cannot_supplement_an_unmarked_draft(onboarding):
    onboarding.calls["snapshot_payload"] = {
        "daemon": {"state": "running"},
        "harnesses": [{"id": "agy", "status": "unavailable", "enabled": True,
                       "models": [{"id": "gemini-helium-high"}]}],
        "profiles": {"profiles": [_profile("agy", "work")], "harnessAccounts": [],
                     "accountPools": [_pool("agy", {"kind": "none", "reason": "no default credential store"})]},
    }
    shown, refused = _shown_then_started(onboarding, {"enabled": True, "items": [_OWN_ROW]})
    assert [row["subagent_id"] for row in shown["items"]] == ["owner-helper"]
    assert refused.status_code == 400 and refused.json()["code"] == "empty_review_pool"
    assert not onboarding.settings_path.exists()
    _, done = _shown_then_started(onboarding, shown, allow_empty_review_pool=True)
    assert done.status_code == 200 and _seats(done) == []
    assert json.loads(onboarding.saved()[SUBAGENTS_SETTING]) == shown


def test_a_switched_off_recommended_reviewer_is_saved_as_shown_once_confirmed(onboarding):
    from ouroboros.reviewer_slot_config import review_pool_rows

    onboarding.calls["snapshot_payload"] = _CODEX_ONLY
    shown, done = _shown_then_started(onboarding, {"enabled": True, "items": [_OFF_REVIEWER]},
                                      allow_empty_review_pool=True)
    assert [(row["subagent_id"], row.get("review_eligible"), row.get("enabled")) for row in shown["items"]] == [
        ("review-codex", True, False)]  # no twin, no second Codex reviewer switched on beside it
    assert done.status_code == 200, done.text
    saved = onboarding.saved()
    assert json.loads(saved[SUBAGENTS_SETTING]) == shown
    # The receipt records the saved Reviewer mark; what reviews is the live pool, which skips a switched-off row.
    assert json.loads(saved[SUBAGENTS_RECEIPT_KEY])["review_pool"] == ["review-codex"]
    assert review_pool_rows(saved) == []
    assert _seats(done) == []


def test_without_the_confirmation_a_switched_off_reviewer_meets_the_save_judge_and_nothing_is_written(onboarding):
    onboarding.calls["snapshot_payload"] = _CODEX_ONLY
    draft = {**WIZARD_PAYLOAD, "subscriptionsConnected": True,
             SUBAGENTS_SETTING: {"enabled": True, "items": [_OFF_REVIEWER]}}
    preview = onboarding.client.post("/api/onboarding/subagents/preview", json=draft)
    assert preview.status_code == 200, preview.text  # shown as posted: the wizard asks for the confirmation itself
    done = onboarding.client.post("/api/onboarding/complete", json=draft)
    assert done.status_code == 400, done.text
    assert done.json()["code"] == "empty_review_pool"
    assert not onboarding.settings_path.exists()


def test_no_replacement_reviewer_is_required_after_the_owner_removes_the_last_row(onboarding):
    draft = {**WIZARD_PAYLOAD, "subscriptionsConnected": True}
    onboarding.calls["snapshot_payload"] = _CODEX_ONLY
    first = onboarding.client.post("/api/onboarding/subagents/preview", json=draft).json()
    assert any(row.get("review_eligible") for row in first["available_subagents"]["items"])
    harness = {**_CODEX_ONLY["harnesses"][0], "models": [{"id": "gpt-6.3-astra"}]}
    onboarding.calls["snapshot_payload"] = {**_CODEX_ONLY, "harnesses": [harness]}
    assert onboarding.client.post("/api/onboarding/subagents/preview", json=draft).json()["code"] == "model_not_in_discovery"
    shown, done = _shown_then_started(onboarding, {"enabled": True, "items": []},
                                      assignments_if_unchanged=first["assignments_if_unchanged"])
    assert done.status_code == 200 and _seats(done) == []
    assert json.loads(onboarding.saved()[SUBAGENTS_SETTING]) == shown == {"enabled": True, "items": []}


def test_an_emptied_list_still_waits_for_the_accounts_and_their_model_lists(onboarding):
    draft = {**WIZARD_PAYLOAD, "subscriptionsConnected": True, SUBAGENTS_SETTING: {"enabled": True, "items": []}}
    assert onboarding.client.post("/api/onboarding/subagents/preview", json=draft).status_code == 200
    onboarding.calls["snapshot_payload"] = {  # the access changed before Start: Codex lists no model any more
        "daemon": {"state": "running"},
        "harnesses": [{"id": "codex", "status": "ok", "enabled": True, "models": [], "models_error": "harness_unavailable"}],
        "profiles": _routed("codex"),
    }
    done = onboarding.client.post("/api/onboarding/complete", json=draft)
    assert done.status_code == 503, done.text
    assert (done.json()["code"], done.json()["can_skip"]) == ("models_unavailable", True)
    assert not onboarding.settings_path.exists()


def test_an_operators_catalog_with_a_switched_off_recommended_reviewer_is_kept_as_it_is(onboarding, monkeypatch):
    from ouroboros.configured_subagents import configured_subagents_dict, normalize_configured_subagents

    onboarding.calls["snapshot_payload"] = _CODEX_ONLY
    catalog = {"enabled": True, "items": [_OFF_REVIEWER]}
    monkeypatch.setenv(SUBAGENTS_SETTING, json.dumps(catalog))
    draft = {**WIZARD_PAYLOAD, "subscriptionsConnected": True}
    first = onboarding.client.post("/api/onboarding/subagents/preview", json=draft)  # nothing sent: the operator's list
    assert first.status_code == 200, first.text
    shown = first.json()["available_subagents"]
    assert shown == configured_subagents_dict(normalize_configured_subagents(catalog)[0])
    done = onboarding.client.post("/api/onboarding/complete", json={**draft, SUBAGENTS_SETTING: shown})
    assert done.status_code == 200, done.text
    assert json.loads(onboarding.saved()[SUBAGENTS_SETTING]) == shown  # never another row in its place
    assert _seats(done) == []


# ---------------------------------------------------------------------------
# A model in an account's catalog counts when that account is a
# subscription seat by the durable verdict routability uses; quota never decides. A flattened inventory names
# no account and keeps every id.
# ---------------------------------------------------------------------------

_SPENT = {"code": "subscription_window_exhausted", "message": "Window is spent", "context": {}}


def _account_view_snapshot(harness, accounts=(), *, flat=None, extra_profiles=()):
    """A status snapshot whose ``harness`` row is what ``claudexor_accounts._harness_models`` makes of the engine's
    account view (``accounts``: profile, its catalog availability, model ids; ``unavailable`` carries a spent window)
    or, given ``flat`` ids, of an engine's flattened inventory. Its own ``<harness>-default`` seat routes it."""
    from ouroboros.gateway.claudexor_accounts import _harness_models

    class Engine:
        def harness_model_catalog(self, harness_id, *, view):
            return {"harnessId": harness_id, "partial": False, "accounts": [
                {"credentialProfileId": profile, "availability": availability,
                 "problem": _SPENT if availability == "unavailable" else None,
                 "catalog": {"harnessId": harness_id, "credentialProfileId": profile, "source": "fixture",
                             "models": [{"id": model} for model in ids]}}
                for profile, availability, ids in accounts]}

        def harness_models(self, harness_id):
            return [{"id": model} for model in flat]

    row = {"id": harness, "status": "ok", "enabled": True, **_harness_models(Engine(), harness, flat is None)}
    return {"daemon": {"state": "running"}, "reads": {"accounts": "ok", "catalog": "ok"}, "harnesses": [row],
            "profiles": {"profiles": [_profile(harness, f"{harness}-default"), *extra_profiles],
                         "harnessAccounts": [],
                         "accountPools": [_pool(harness, {"kind": "profile", "profileId": f"{harness}-default"})]}}


def _preview_and_finish(onboarding, snapshot, harness):
    """The ``harness`` rows the real preview shows and Finish saves: (target, pin, Reviewer mark) each."""
    onboarding.calls["snapshot_payload"] = snapshot
    payload = {**WIZARD_PAYLOAD, "subscriptionsConnected": True}
    preview = onboarding.client.post("/api/onboarding/subagents/preview", json=payload)
    assert preview.status_code == 200, preview.text
    assert not onboarding.settings_path.exists()
    response = onboarding.client.post("/api/onboarding/complete", json=payload)
    assert response.status_code == 200, response.text

    def rows(items):
        return [(row["route"]["target_id"], row["route"]["credential_profile_id"], row.get("review_eligible", False))
                for row in items if row["route"]["target_id"].startswith(f"{harness}=")]

    shown = rows(preview.json()["available_subagents"]["items"])
    assert shown == rows(json.loads(onboarding.saved()[SUBAGENTS_SETTING])["items"])
    return shown


_API_KEY = _profile("codex", "codex-api", kind="api_key")
_OFF = _profile("codex", "codex-off", enabled=False)
_SIGNED_OUT = _profile("codex", "codex-out", availability="unavailable", verification="failed")
_UNVERIFIED = _profile("codex", "codex-new", availability="unknown", verification="not_run")
_SEAT_61 = ("codex-default", "available", ("gpt-6.1-sol", "gpt-5.5"))


@pytest.mark.parametrize(("accounts", "extra", "flat", "chosen"), [
    # A spent window is quota: the seat keeps its models, whichever account lists them.
    ((_SEAT_61, ("codex-spent", "unavailable", ("gpt-6.2-sol",))), (_profile("codex", "codex-spent"),), None,
     "gpt-6.2-sol"),
    ((("codex-default", "unavailable", ("gpt-6.2-sol", "gpt-6.1-sol")),), (), None, "gpt-6.2-sol"),
    # An API key, a disabled, signed-out or unverified account lists what no subscription row may run.
    ((_SEAT_61, ("codex-api", "available", ("gpt-6.2-sol",))), (_API_KEY,), None, "gpt-6.1-sol"),
    ((_SEAT_61, ("codex-off", "available", ("gpt-6.2-sol",))), (_OFF,), None, "gpt-6.1-sol"),
    ((_SEAT_61, ("codex-out", "unknown", ("gpt-6.2-sol",))), (_SIGNED_OUT,), None, "gpt-6.1-sol"),
    ((_SEAT_61, ("codex-new", "unknown", ("gpt-6.2-sol",))), (_UNVERIFIED,), None, "gpt-6.1-sol"),
    ((_SEAT_61, ("codex-ghost", "available", ("gpt-6.2-sol",))), (), None, "gpt-6.1-sol"),
    # An engine without the account view lists a flat inventory: every id stays a candidate, as before.
    ((), (), ("gpt-6.2-sol", "gpt-6.1-sol"), "gpt-6.2-sol"),
], ids=["spent-other-seat", "spent-own-seat", "api-key", "disabled", "signed-out", "unverified", "unlisted-account",
        "flat-inventory"])
def test_codex_takes_its_preference_from_what_its_subscription_seats_list(onboarding, accounts, extra, flat, chosen):
    snapshot = _account_view_snapshot("codex", accounts, flat=flat, extra_profiles=extra)
    assert _preview_and_finish(onboarding, snapshot, "codex") == [
        (f"codex={chosen}", "", False), (f"codex={chosen}", "", True)]  # unpinned: the engine rotates


@pytest.mark.parametrize(("accounts", "extra", "code", "detail"), [
    ((("codex-default", "unknown", ()), ("codex-api", "available", ("gpt-6.2-sol",))), (_API_KEY,),
     "models_unavailable",
     "No codex subscription account lists a model: account 'codex-api' is an API credential (api_key), "
     "not a subscription."),
    ((("codex-default", "available", ("gpt-5.5",)), ("codex-api", "available", ("gpt-6.2-sol",))), (_API_KEY,),
     "model_not_in_discovery", "codex's eligible catalog has none of gpt-6.2-sol, gpt-6.1-sol, gpt-5.6-sol"),
], ids=["only-an-api-key-lists-models", "no-sol-on-a-seat"])
def test_codex_never_answers_from_a_model_only_an_ineligible_account_lists(onboarding, accounts, extra, code, detail):
    onboarding.calls["snapshot_payload"] = _account_view_snapshot("codex", accounts, extra_profiles=extra)
    response = onboarding.client.post(
        "/api/onboarding/complete", json={**WIZARD_PAYLOAD, "subscriptionsConnected": True})
    assert response.status_code == 503, response.text
    assert response.json()["code"] == code and detail in response.json()["detail"]
    assert not onboarding.settings_path.exists()


@pytest.mark.parametrize("other, availability, chosen", [
    ({"kind": "api_key"}, "available", "claude-opus-5-5"),
    ({"enabled": False}, "available", "claude-opus-5-5"),
    ({"verification": "failed"}, "unknown", "claude-opus-5-5"),
    ({}, "unavailable", "claude-opus-5-6"),  # spent window, still a verified subscription
    (None, None, "claude-opus-5-6"),  # older engine with a flat list
], ids=["api-key", "disabled", "unverified", "spent", "flat"])
def test_claude_helper_and_reviewer_follow_eligible_subscription_catalogs(onboarding, other, availability, chosen):
    accounts = (("claude-default", "available", ("claude-opus-5-5",)),
                ("claude-other", availability, ("claude-opus-5-6",)))
    snapshot = (_account_view_snapshot("claude", flat=("claude-opus-5-5", "claude-opus-5-6")) if other is None
                else _account_view_snapshot("claude", accounts, extra_profiles=(_profile("claude", "claude-other", **other),)))
    assert _preview_and_finish(onboarding, snapshot, "claude") == [
        (f"claude={chosen}", "", False), (f"claude={chosen}", "", True)]


@pytest.mark.parametrize("lost", [{"kind": "api_key"}, {"enabled": False}], ids=["api-only", "disabled"])
def test_start_refuses_a_generated_model_that_only_an_ineligible_account_still_lists(onboarding, lost):
    def inventory(**profile):
        accounts = (("claude-default", "available", ("claude-opus-5-5",)),
                    ("other", "available", ("claude-opus-5-6",)))
        return _account_view_snapshot("claude", accounts, extra_profiles=(_profile("claude", "other", **profile),))

    onboarding.calls["snapshot_payload"] = inventory()
    shown = _preview(onboarding, subscriptionsConnected=True).json()
    assert any(row["route"]["target_id"] == "claude=claude-opus-5-6" for row in shown["available_subagents"]["items"])
    onboarding.calls["snapshot_payload"] = inventory(**lost)
    refused = _start(onboarding, shown, subscriptionsConnected=True, generatedSubagents=True)
    assert refused.status_code == 503
    body = refused.json()
    assert (body["code"], body["saved"], body["can_skip"]) == ("model_not_in_discovery", False, True)
    assert [(p["harness"], p["reason"]) for p in body["programs"]] == [("claude", "incompatible")]
    assert body["can_exclude"] is True and "claude-opus-5-6" in body["detail"]
    assert onboarding.calls["snapshot"] == 2 and not onboarding.settings_path.exists()
    # Retry can offer the next preference. Only a new Start saves it.
    revised = _preview(onboarding, subscriptionsConnected=True).json()
    assert not onboarding.settings_path.exists()
    assert _start(onboarding, revised, subscriptionsConnected=True, generatedSubagents=True).status_code == 200
    saved = json.loads(onboarding.saved()[SUBAGENTS_SETTING])
    assert saved == revised["available_subagents"] and "claude-opus-5-5" in str(saved)
    assert onboarding.calls["snapshot"] == 4


def test_claude_does_not_propose_an_opus_listed_only_by_an_api_key(onboarding):
    accounts = (("claude-default", "available", ("claude-sonnet-5",)), ("claude-api", "available", ("claude-opus-5-5",)))
    onboarding.calls["snapshot_payload"] = _account_view_snapshot(
        "claude", accounts, extra_profiles=(_profile("claude", "claude-api", kind="api_key"),))
    for path in ("subagents/preview", "complete"):
        response = onboarding.client.post(f"/api/onboarding/{path}", json={**WIZARD_PAYLOAD, "subscriptionsConnected": True})
        assert response.status_code == 503 and response.json()["code"] == "model_not_in_discovery"
        assert response.json()["programs"][0]["harness"] == "claude"
    assert not onboarding.settings_path.exists()


@pytest.mark.parametrize(("harness", "accounts", "extra"), [
    ("cursor", (("cursor-default", "unavailable", ("grok-4.6-high", "grok-4.6-medium")),
                ("cursor-api", "available", ("grok-4.7-high", "grok-4.7-medium"))),
     (_profile("cursor", "cursor-api", kind="api_key"),)),
    ("agy", (("agy-default", "unavailable", ("gemini-3.8-flash-high",)),
             ("agy-old", "available", ("gemini-4-hydrogen-high",))),
     (_profile("agy", "agy-old", enabled=False),)),
], ids=["cursor", "agy"])
def test_cursor_and_agy_use_the_spent_subscription_over_an_ineligible_account(onboarding, harness, accounts, extra):
    """The preferred model is listed only by an API key or a disabled account."""
    snapshot = _account_view_snapshot(harness, accounts, extra_profiles=extra)
    targets = {target for target, _pin, _mark in _preview_and_finish(onboarding, snapshot, harness)}
    assert targets == {f"{harness}={model}" for model in accounts[0][2]}


# What setup's form sends for the built-in model once the owner chose the cloud (``onboarding_wizard.js``): no
# source, and the form's own defaults beside it.
_CLOUD_ONLY_LOCAL = {"LOCAL_MODEL_SOURCE": "", "LOCAL_MODEL_CONTEXT_LENGTH": 80000, "LOCAL_MODEL_N_GPU_LAYERS": -1}


@pytest.mark.parametrize("saved, environ, kept", [
    ({"LOCAL_MODEL_CONTEXT_LENGTH": 16384}, {}, (-1, 16384)),
    ({"LOCAL_MODEL_CONTEXT_LENGTH": 65536}, {}, (-1, 65536)),
    ({"LOCAL_MODEL_CONTEXT_LENGTH": 40960}, {}, (-1, 40960)),
    ({"LOCAL_MODEL_N_GPU_LAYERS": 0, "_local_gpu_layers_format": 1}, {}, (0, 80000)),  # a CPU chosen after the move
    ({}, {"LOCAL_MODEL_N_GPU_LAYERS": "12", "LOCAL_MODEL_CONTEXT_LENGTH": "49152"}, (12, 49152)),  # an operator's
], ids=["16384", "65536", "40960", "chosen-cpu", "operator-environment"])
def test_a_cloud_only_setup_keeps_the_built_in_models_window_and_gpu_layers(onboarding, monkeypatch, saved, environ,
                                                                             kept):
    """Setup run again for the cloud alone changes nothing of the built-in model (Astra r5 C1, Carbon r5 C1): a saved
    window stays, whatever it is (owner, 29.11.2026, «Только новое умолчание»), a CPU chosen after the one-time move
    stays the CPU, and an operator's environment numbers stay in force, whatever the form's defaults say."""
    import ouroboros.config as config

    for key, value in environ.items():
        monkeypatch.setenv(key, value)
    if saved:
        onboarding.settings_path.write_text(json.dumps(saved), encoding="utf-8")
    response = onboarding.client.post("/api/onboarding/complete", json={**WIZARD_PAYLOAD, **_CLOUD_ONLY_LOCAL})
    assert response.status_code == 200, response.text
    view = config.load_settings()
    assert (view["LOCAL_MODEL_N_GPU_LAYERS"], view["LOCAL_MODEL_CONTEXT_LENGTH"]) == kept
    document = onboarding.saved()
    assert {key: document.get(key) for key in saved} == saved, document  # saved values and their marks stay


@pytest.mark.parametrize("layers, window", [(None, None), (0, 65536)])
def test_setup_with_a_local_model_saves_its_numbers_as_the_owners(onboarding, layers, window):
    """Setup that configures a local model writes its GPU layers with the marker that makes them the owner's
    (``settings_scales._UNCHOSEN_LAUNCH``), so a 0 chosen there stays 0, and its window as given (a window has no
    marker)."""
    import ouroboros.config as config

    chosen = {key: value for key, value in (("LOCAL_MODEL_N_GPU_LAYERS", layers),
                                            ("LOCAL_MODEL_CONTEXT_LENGTH", window)) if value is not None}
    chosen.update(LOCAL_MODEL_SOURCE="/models/owner.gguf", LOCAL_ROUTING_MODE="cloud")
    response = onboarding.client.post("/api/onboarding/complete", json={**WIZARD_PAYLOAD, **chosen})
    assert response.status_code == 200, response.text
    saved = onboarding.saved()
    expected = (-1 if layers is None else layers, 80000 if window is None else window)
    assert (saved["LOCAL_MODEL_N_GPU_LAYERS"], saved["_local_gpu_layers_format"],
            saved["LOCAL_MODEL_CONTEXT_LENGTH"]) == (expected[0], 1, expected[1]), saved
    assert not [key for key in saved if key.startswith("_local_context")]
    view = config.load_settings()
    assert (view["LOCAL_MODEL_N_GPU_LAYERS"], view["LOCAL_MODEL_CONTEXT_LENGTH"]) == expected


@pytest.mark.parametrize("window", [16384, 65536, 40960])
def test_setup_run_again_for_the_same_local_model_without_its_numbers_keeps_the_saved_ones(onboarding, window):
    """Setup run again with the same built-in model and neither number (another API client, or a form that omits
    them) keeps the saved window and a CPU 0 chosen after the move (Astra r6 A1; owner, 29.11.2026, «Только новое
    умолчание»). Only an install without a saved number gets 80 000 / Auto
    (``test_setup_with_a_local_model_saves_its_numbers_as_the_owners``)."""
    import ouroboros.config as config

    source = "/models/owner.gguf"
    onboarding.settings_path.write_text(json.dumps({
        "LOCAL_MODEL_SOURCE": source, "LOCAL_MODEL_CONTEXT_LENGTH": window,
        "LOCAL_MODEL_N_GPU_LAYERS": 0, "_local_gpu_layers_format": 1}), encoding="utf-8")
    response = onboarding.client.post("/api/onboarding/complete", json={
        **WIZARD_PAYLOAD, "LOCAL_MODEL_SOURCE": source, "LOCAL_ROUTING_MODE": "cloud"})
    assert response.status_code == 200, response.text
    saved = onboarding.saved()
    assert (saved["LOCAL_MODEL_SOURCE"], saved["LOCAL_MODEL_N_GPU_LAYERS"], saved["_local_gpu_layers_format"],
            saved["LOCAL_MODEL_CONTEXT_LENGTH"]) == (source, 0, 1, window), saved
    view = config.load_settings()
    assert (view["LOCAL_MODEL_N_GPU_LAYERS"], view["LOCAL_MODEL_CONTEXT_LENGTH"]) == (0, window)
