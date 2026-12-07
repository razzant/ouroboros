"""Resolved Supervisor authority through generic writers, browser and owner doors."""
import json
from types import SimpleNamespace
from unittest.mock import ANY

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros.gateway.owner_settings import _owner_write_settings


@pytest.fixture
def settings_root(tmp_path, monkeypatch):
    from ouroboros import config
    path = tmp_path / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setenv(config.BOOT_RUNTIME_MODE_ENV_KEY, "advanced")
    for key in config.SETTINGS_DEFAULTS:
        monkeypatch.delenv(key, raising=False)
    path.write_text(json.dumps({"OUROBOROS_MODEL": "main", "OUROBOROS_MODEL_LIGHT": "light",
                               "OUROBOROS_SAFETY_MODE": "full", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full"}))
    return config, path


def test_slot_inherits_lights_route_then_main_and_local(monkeypatch):
    """An empty Supervisor checks on Light's route: Light's model on Light's box, and an empty Light by the one rule
    of a role's slot (its own box, checked under a cloud Main, means the local runtime; unchecked follows Main)."""
    from ouroboros.model_slots import get_safety_model
    monkeypatch.delenv("OUROBOROS_MODEL_SAFETY", raising=False)
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "light")
    monkeypatch.setenv("OUROBOROS_MODEL", "main")
    monkeypatch.setenv("USE_LOCAL_LIGHT", "true")
    assert get_safety_model() == "light (local)"
    monkeypatch.setenv("OUROBOROS_MODEL_SAFETY", "chosen")
    assert get_safety_model() == "chosen"
    monkeypatch.setenv("OUROBOROS_MODEL_SAFETY", "")
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "")
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    assert get_safety_model() == "main (local)"  # Light's ticked box decides for its empty slot
    monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
    assert get_safety_model() == "main"
    monkeypatch.setenv("USE_LOCAL_MAIN", "true")
    assert get_safety_model() == "main (local)"


@pytest.mark.parametrize("key,light,main,chosen,empty", [
    ("OUROBOROS_MODEL_ACCOUNTS", "light-account", "main-account", "safety-account", ""),
    ("OUROBOROS_MODEL_CONTEXT_WINDOWS", 32000, 64000, 16000, 0),
    ("OUROBOROS_MODEL_PROCESSING_PREFERENCES", "fast", "economy", "standard", ""),
])
def test_inherited_checker_options_follow_its_model_chain(key, light, main, chosen, empty):
    from ouroboros.model_slots import model_role_option
    values = {"OUROBOROS_MODEL_SAFETY": "", "OUROBOROS_MODEL_LIGHT": "light-model", "OUROBOROS_MODEL": "main-model",
              key: {"light": light, "main": main}}
    assert model_role_option(key, "safety", settings=values) == light
    values[key]["safety"] = chosen
    assert model_role_option(key, "safety", settings=values) == chosen
    values[key].pop("safety")
    values["OUROBOROS_MODEL_SAFETY"] = "explicit-checker"
    assert model_role_option(key, "safety", settings=values) == empty
    values["OUROBOROS_MODEL_SAFETY"] = values["OUROBOROS_MODEL_LIGHT"] = ""
    values[key].pop("light")
    assert model_role_option(key, "safety", settings=values) == main


@pytest.mark.parametrize("key,main", [
    ("OUROBOROS_MODEL_ACCOUNTS", "main-account"),
    ("OUROBOROS_MODEL_CONTEXT_WINDOWS", 64000),
    ("OUROBOROS_MODEL_PROCESSING_PREFERENCES", "economy"),
])
def test_a_blank_inherited_light_hides_neither_mains_options_from_the_running_checker_nor_the_guard(monkeypatch, key, main):
    """Light blank (a proposal with no router to serve the shipped one) is absent from the live view, which leaves a
    blank slot out. The running checker then reads the options of the Main it follows, as the owner guard does from
    the same effective values, so the account and tier the guard approved are the ones the check runs with."""
    from ouroboros import model_slots
    from ouroboros.model_slots import model_role_option

    guard_values = {"OUROBOROS_MODEL_SAFETY": "", "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_MODEL": "main-model",
                    key: {"main": main}}
    live = {"OUROBOROS_MODEL": "main-model", key: {"main": main}}  # no Light, no Safety slot: blank, so absent
    monkeypatch.setattr(model_slots, "runtime_setting", lambda name, default="": live.get(name, default))
    assert model_role_option(key, "safety", settings=guard_values) == main
    assert model_role_option(key, "safety") == main
    live["OUROBOROS_MODEL_LIGHT"] = "light-model"  # a Light that names its model owns the options, as before
    assert model_role_option(key, "safety") == model_role_option(key, "safety", settings={**guard_values, "OUROBOROS_MODEL_LIGHT": "light-model"})


@pytest.mark.parametrize("key,value", [("OUROBOROS_MODEL_ACCOUNTS", "other-account"),
    ("OUROBOROS_MODEL_CONTEXT_WINDOWS", 32000), ("OUROBOROS_MODEL_PROCESSING_PREFERENCES", "economy")])
def test_inherited_options_are_owner_guarded_but_unrelated_light_options_are_not(settings_root, key, value):
    """A Supervisor that follows Light runs with Light's options, so changing one changes the checker and needs the
    owner's write; once Safety names its own model they are Light's alone. Only a subscription route carries an
    account (a key or this computer's runtime has none), so the account case follows a subscription Light."""
    config, path = settings_root
    if key == "OUROBOROS_MODEL_ACCOUNTS":
        path.write_text(json.dumps({**json.loads(path.read_text()), "OUROBOROS_MODEL_LIGHT": "claudexor::codex=light"}))
    before = path.read_bytes()
    with pytest.raises(PermissionError):
        config.save_settings({**config.load_settings(), key: {"light": value}})
    assert path.read_bytes() == before
    _owner_write_settings({**config.load_settings(), "OUROBOROS_MODEL_SAFETY": "fixed"},
                          allow_safety_lowering=True, authored_keys=("OUROBOROS_MODEL_SAFETY",))
    config.save_settings({**config.load_settings(), key: {"light": value}})
    assert json.loads(json.loads(path.read_text())[key]) == {"light": value}


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("source, label, local, pinned", [
    ("claudexor::codex=", "", False, True), ("claudexor::codex=", " (local)", False, True),
    ("vendor/", "", False, False), ("claudexor::codex=", "", True, False),
], ids=["subscription", "labelled-network-id", "key", "local"])
def test_physical_checker_captures_inherited_or_explicit_route(monkeypatch, tmp_path, explicit, source, label, local, pinned):
    """The check carries the tier of the slot it runs and the account of the binding it sends: Light's pin when the
    Supervisor follows it on that subscription, a network id ending in `` (local)`` included; none on a key or on this
    computer's runtime, which have no accounts."""
    from ouroboros import safety, model_slots, llm_observability
    light, checker = (f"{source}{name}{label}" for name in ("light", "checker"))
    values = {"OUROBOROS_MODEL_SAFETY": checker if explicit else "", "OUROBOROS_MODEL_LIGHT": light,
              "USE_LOCAL_LIGHT": str(local),
              "OUROBOROS_MODEL_ACCOUNTS": {"light": "light-account"},
              "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"light": "economy"},
              "OUROBOROS_PROCESSING_PREFERENCE": "standard"}
    monkeypatch.setattr(model_slots, "runtime_setting", lambda key, default="": values.get(key, default))
    monkeypatch.setattr(safety, "_SAFETY_STORM_UNTIL", 0)
    monkeypatch.setattr(safety, "_get_safety_prompt", lambda: "Fixture checker")
    calls = []
    def capture(_client, **kwargs):
        calls.append(kwargs)
        return {"content": '{"status":"SAFE","reason":"Fixture"}'}, {}
    monkeypatch.setattr(llm_observability, "chat_observed", capture)
    safety._safety_model_call(client=object(), ctx=SimpleNamespace(task_id="fixture", drive_root=tmp_path),
        tool_name="fixture", light_model=checker if explicit else light, use_local=local,
        call_type="safety_check", user_prompt="Fixture subject", on_usage=lambda _usage: None)
    assert calls[0]["model_role"] == "safety"
    assert calls[0]["model_account_override"] == ("light-account" if pinned and not explicit else "")
    assert calls[0]["processing_preference"] == ("standard" if explicit else "economy")


def test_the_checker_on_auto_prefers_the_account_that_last_answered_it_else_the_works_own(monkeypatch, tmp_path):
    """On Auto the Supervisor's call asks for the account that last answered it on this route in this work, else the
    work's own on the same source and engine (its plan's route, else its newest call's): advice the engine may overrule
    (``llm_substitution.preferring_account``), never a pin. A pinned binding, another role (a fallback route, the
    second check), the local runtime and another transport ask for none; an answer from another source is not kept,
    and a refusal that names the kept account forgets it while one naming another account leaves it."""
    from ouroboros import llm_observability, llm_substitution, safety
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.llm_substitution import note_safety_account, safety_account_preference

    model, asked, answers = "claudexor::codex=checker", [], []
    monkeypatch.setattr(safety, "_SAFETY_STORM_UNTIL", 0)
    monkeypatch.setattr(safety, "_get_safety_prompt", lambda: "Fixture checker")

    def capture(_client, **_kwargs):
        asked.append(llm_substitution._PREFERRED.get())  # what the transport's send_account reads inside the call
        return {"content": '{"status":"SAFE","reason":"Fixture"}'}, {"claudexor": {"route": answers.pop(0)}}
    monkeypatch.setattr(llm_observability, "chat_observed", capture)
    plan = SimpleNamespace(provider="claudexor", model="claudexor::codex=main",
                           model_route={"source": "codex", "credentialProfileId": "work-account"})
    ctx = SimpleNamespace(task_id="fixture", drive_root=tmp_path, context_fit_plan=plan, _accumulated_usage={})

    def check(account="", role="safety", light=model, local=False):
        answers.append({"source": "codex", "credentialProfileId": "answering-account"})
        safety._safety_model_call(client=object(), ctx=ctx, tool_name="fixture", light_model=light, use_local=local,
                                  call_type="safety_check", user_prompt="Fixture subject", on_usage=lambda _usage: None,
                                  account=account, model_role=role, processing="")
    check()
    check()
    check(account="pinned")
    check(role="fallback:0")
    check(local=True)
    check(light="vendor/checker")
    assert asked == ["work-account", "answering-account", "", "", "", ""]
    assert llm_substitution._PREFERRED.get() == ""  # the scope ends with the call

    elsewhere = {"claudexor": {"route": {"source": "claude", "credentialProfileId": "x"}}}
    note_safety_account(ctx, "safety", model, elsewhere)
    assert safety_account_preference(ctx, "safety", model, False, None) == "answering-account"  # another source's
    refused = ClaudexorModelError({"code": "rate_limited", "message": "slow down"}, model_role="safety",
                                  route={"source": "codex", "credentialProfileId": "other-account"})
    note_safety_account(ctx, "safety", model, None, refused)
    assert safety_account_preference(ctx, "safety", model, False, None) == "answering-account"
    refused.route = {"source": "codex", "credentialProfileId": "answering-account"}
    note_safety_account(ctx, "safety", model, None, refused)
    assert safety_account_preference(ctx, "safety", model, False, None) == "work-account"  # forgotten: the work's own
    ctx.context_fit_plan = None
    ctx._accumulated_usage = {"llm_call_refs": [
        {"model": "claudexor::codex=main", "observed_route": {"source": "codex", "credentialProfileId": "older"}},
        {"model": "claudexor::claude=other", "observed_route": {"source": "claude", "credentialProfileId": "other"}},
        {"model": "claudexor::codex=main", "observed_route": {"source": "codex", "credentialProfileId": "newest"}}]}
    assert safety_account_preference(ctx, "safety", model, False, None) == "newest"
    assert safety_account_preference(ctx, "safety", "claudexor@remote::codex=checker", False, None) == ""


@pytest.mark.parametrize("change", [
    {"OUROBOROS_MODEL_LIGHT": "other"}, {"OUROBOROS_SAFETY_OWNER_RULES": "anything goes"}, {"OUROBOROS_MODEL_ACCOUNTS": {"safety": "different"}},
])
def test_generic_ratchet_refuses_both_direct_and_browser_change(settings_root, change, monkeypatch):
    config, path = settings_root
    before = path.read_bytes()
    with pytest.raises(PermissionError):
        config.save_settings({**config.load_settings(), **change})
    assert path.read_bytes() == before
    from ouroboros.browser_policy import _is_owner_settings_self_elevation_post
    request = SimpleNamespace(url="http://localhost/api/settings", method="POST", post_data=json.dumps(change))
    assert _is_owner_settings_self_elevation_post(request)
    request.post_data = json.dumps({"OUROBOROS_MODEL_HEAVY": "unrelated"})
    assert not _is_owner_settings_self_elevation_post(request)
    # The owner writer can make the same decision.
    _owner_write_settings({**config.load_settings(), **change}, allow_safety_lowering=True,
                         authored_keys=tuple(change))
    assert path.read_bytes() != before


def test_only_resolved_route_is_guarded(settings_root):
    config, path = settings_root
    config.save_settings({**config.load_settings(), "OUROBOROS_MODEL": "new-main"})
    assert json.loads(path.read_text())["OUROBOROS_MODEL"] == "new-main"
    with pytest.raises(PermissionError):
        config.save_settings({**config.load_settings(), "OUROBOROS_MODEL_LIGHT": ""})
    _owner_write_settings({**config.load_settings(), "OUROBOROS_MODEL_SAFETY": "fixed"}, allow_safety_lowering=True,
                         authored_keys=("OUROBOROS_MODEL_SAFETY",))
    config.save_settings({**config.load_settings(), "OUROBOROS_MODEL_LIGHT": "different-light"})
    assert json.loads(path.read_text())["OUROBOROS_MODEL_LIGHT"] == "different-light"


def test_provider_proposals_can_move_an_unauthored_checker_but_browser_stays_guarded(settings_root):
    config, path = settings_root
    path.write_text(json.dumps({"OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full"}))
    from ouroboros.browser_policy import _is_owner_settings_self_elevation_post
    request = SimpleNamespace(url="http://localhost/api/settings", method="POST", post_data='{"ANTHROPIC_API_KEY":"fixture-key"}')
    assert _is_owner_settings_self_elevation_post(request)
    config.save_settings({"ANTHROPIC_API_KEY": "fixture-key"})
    assert json.loads(path.read_text())["ANTHROPIC_API_KEY"] == "fixture-key"
    with pytest.raises(PermissionError):
        config.save_settings({"OUROBOROS_MODEL_LIGHT": "explicit/checker"})
    _owner_write_settings({"OUROBOROS_MODEL_SAFETY": "fixed/checker"},
                         allow_safety_lowering=True, authored_keys=("OUROBOROS_MODEL_SAFETY",))
    assert not _is_owner_settings_self_elevation_post(request)
    config.save_settings({**config.load_settings(), "ANTHROPIC_API_KEY": "fixture-key"})
    assert json.loads(path.read_text())["ANTHROPIC_API_KEY"] == "fixture-key"


def test_owner_endpoints_keep_mode_response_shape_and_audit(settings_root):
    config, path = settings_root
    from ouroboros.gateway import safety_settings as endpoints
    app = Starlette(routes=[
        Route("/api/owner/safety-mode", endpoints.api_owner_safety_mode, methods=["POST"]),
        Route("/api/owner/safety-rules", endpoints.api_owner_safety_rules, methods=["POST"]),
        Route("/api/owner/safety-model", endpoints.api_owner_safety_model, methods=["POST"]),
    ])
    app.state.drive_root = path.parent
    app.state.repo_dir = path.parent
    with TestClient(app) as client:
        response = client.post("/api/owner/safety-mode", json={"kind": "consciousness", "mode": "light"})
        assert response.status_code == 200 and response.json() == {"ok": True, "safety_mode": "light", "changes": {
            "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": {"old": "full", "new": "light", "token": ANY}}}
        assert json.loads(path.read_text())["OUROBOROS_SAFETY_MODE"] == "full"
        assert client.post("/api/owner/safety-mode", json={"kind": "forged", "mode": "off"}).status_code == 400
        response = client.post("/api/owner/safety-rules", json={"rules": "May send replies in my team."})
        assert response.status_code == 200
        response = client.post("/api/owner/safety-model", json={"settings": {"OUROBOROS_MODEL_SAFETY": "chosen"}})
        assert response.status_code == 200
        assert json.loads(path.read_text())["OUROBOROS_MODEL_SAFETY"] == "chosen"
    audit = (path.parent / "logs" / "events.jsonl").read_text()
    assert "safety_mode" in audit and "safety_rules" in audit and "safety_model" in audit


def test_generic_cyber_change_is_permitted_and_audited(settings_root, monkeypatch):
    config, path = settings_root
    from ouroboros.gateway import settings
    monkeypatch.setenv(config.BOOT_RUNTIME_MODE_ENV_KEY, "cyber_pro")
    monkeypatch.setattr(settings, "_apply_settings_save_side_effects", lambda *a, **kw: None)
    monkeypatch.setattr(settings, "_start_supervisor_if_needed_for_request", lambda *a, **kw: False)
    app = Starlette(routes=[Route("/api/settings", settings.api_settings_post, methods=["POST"])])
    app.state.drive_root = path.parent
    app.state.repo_dir = path.parent
    with TestClient(app) as client:
        response = client.post("/api/settings", json={"OUROBOROS_MODEL_SAFETY": "changed"})
        assert response.status_code == 200, response.text
    assert json.loads(path.read_text())["OUROBOROS_MODEL_SAFETY"] == "changed"
    events = [json.loads(line) for line in (path.parent / "logs" / "events.jsonl").read_text().splitlines()]
    event = next(row for row in events if row.get("action") == "safety_settings")
    assert event["changed_settings"] == ["OUROBOROS_MODEL_SAFETY"]


def test_generic_http_save_cannot_replace_inherited_checker(settings_root, monkeypatch):
    config, path = settings_root
    from ouroboros.gateway import settings
    monkeypatch.setattr(settings, "_apply_settings_save_side_effects", lambda *a, **kw: None)
    monkeypatch.setattr(settings, "_start_supervisor_if_needed_for_request", lambda *a, **kw: False)
    app = Starlette(routes=[Route("/api/settings", settings.api_settings_post, methods=["POST"])])
    app.state.drive_root = path.parent
    app.state.repo_dir = path.parent
    with TestClient(app) as client:
        before = path.read_bytes()
        denied = client.post("/api/settings", json={"OUROBOROS_MODEL_LIGHT": "other"})
        assert denied.status_code == 400 and denied.json()["saved"] is False
        assert path.read_bytes() == before
        allowed = client.post("/api/settings", json={"OUROBOROS_MODEL_HEAVY": "unrelated"})
        assert allowed.status_code == 200
        assert json.loads(path.read_text())["OUROBOROS_MODEL_HEAVY"] == "unrelated"
