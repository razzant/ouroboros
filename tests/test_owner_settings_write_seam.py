"""The owner settings WRITE seam: the lock is a precondition, and "saved" is a fact.

Two failure classes, both proved against a REAL settings file rather than a mock:

* the settings lock timing out used to be IGNORED — ``_acquire_settings_lock``
  answers ``None`` and the write ran anyway, so a contended save was the one save
  that skipped the precondition it advertises and raced another writer;
* a failure AFTER the bytes landed used to be reported as a failed save (``400``
  from the generic endpoint, ``saved=False`` from onboarding), sending the owner
  to re-do a save that is already on disk.

The onboarding endpoint's own coverage lives in
``test_onboarding_complete_endpoint.py``; these cover the SHARED seam and the
generic ``POST /api/settings`` that reaches it.
"""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import subprocess
import sys
import threading
import time

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros.reviewer_slot_config import review_pool_state
from ouroboros.settings_defaults import OPENROUTER_HELPER_DEFAULTS, OPENROUTER_REVIEW_DEFAULTS

ROUTER_HELPERS = [model for _row_id, model, _use in OPENROUTER_HELPER_DEFAULTS]  # beside a reachable OpenRouter
from tests._cases import chosen_rows


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    from ouroboros import config as cfg

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    settings_path = data_dir / "settings.json"
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir, raising=True)
    monkeypatch.setattr(cfg, "SETTINGS_PATH", settings_path, raising=True)
    cfg.reset_runtime_mode_baseline_for_tests()
    yield settings_path
    cfg.reset_runtime_mode_baseline_for_tests()


@pytest.fixture
def _clean_subagent_env(monkeypatch):
    for key in (
        "OUROBOROS_SUBAGENTS",
        "OUROBOROS_SUBAGENT_HARNESS",
        "OUROBOROS_SUBAGENT_PROFILE",
    ):
        monkeypatch.delenv(key, raising=False)


@contextlib.contextmanager
def _foreign_lock(settings_path: pathlib.Path):
    """Hold the settings lock the way a process of an earlier version does: an empty O_EXCL file, closed and
    unlinked at its release."""
    lock_path = pathlib.Path(str(settings_path) + ".lock")
    fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    try:
        yield lock_path
    finally:
        os.close(fd)
        lock_path.unlink(missing_ok=True)


def _settings_app(monkeypatch, settings_path):
    from ouroboros.gateway import settings as settings_mod

    monkeypatch.setattr(settings_mod, "apply_runtime_provider_defaults", lambda s: (s, False, []))
    monkeypatch.setattr(settings_mod, "_start_supervisor_if_needed_for_request",
                        lambda *_a, **_k: False)
    monkeypatch.setattr(settings_mod, "_apply_settings_to_env", lambda *_a, **_k: None)
    monkeypatch.setattr(settings_mod, "_apply_settings_save_side_effects", lambda *_a, **_k: None)
    app = Starlette(routes=[
        Route("/api/settings", endpoint=settings_mod.api_settings_post, methods=["POST"])])
    app.state.drive_root = settings_path.parent
    app.state.repo_dir = settings_path.parent
    return app


@pytest.fixture
def cyber_settings(isolated_settings, monkeypatch):
    from ouroboros import config as cfg

    for key in cfg.SETTINGS_DEFAULTS:
        monkeypatch.delenv(key, raising=False)
    initial = {
        "OUROBOROS_RUNTIME_MODE": "cyber_pro", "OUROBOROS_SAFETY_MODE": "full",
        "OUROBOROS_CONTEXT_MODE": "max", "OUROBOROS_CONTEXT_MODE_AUTO_LOW": "false",
        "OUROBOROS_TASK_REVIEW_MODE": "required",
        **{key: "original-install-fact" for key in cfg.ENDPOINT_AUTHORED_SETTINGS},
    }
    isolated_settings.write_text(json.dumps(initial), encoding="utf-8")
    cfg.apply_settings_to_env(cfg.load_settings())
    cfg.initialize_runtime_mode_baseline("cyber_pro")
    return isolated_settings


def test_unrelated_save_leaves_launch_access_inherited(isolated_settings, monkeypatch):
    from ouroboros import config as cfg

    mode = "OUROBOROS_RUNTIME_MODE"
    isolated_settings.write_text(json.dumps({"TOTAL_BUDGET": 10}), encoding="utf-8")
    monkeypatch.setenv(mode, "pro")
    cfg.initialize_runtime_mode_baseline("pro")
    response = TestClient(_settings_app(monkeypatch, isolated_settings)).post("/api/settings", json={"TOTAL_BUDGET": 25})
    assert response.status_code == 200, response.text
    saved = json.loads(isolated_settings.read_text(encoding="utf-8"))
    assert saved["TOTAL_BUDGET"] == 25 and mode not in saved
    assert cfg.load_settings()[mode] == "pro" and mode not in response.json()["restart_state"]["restart_keys"]


def test_cyber_save_settings_can_configure_supervisor_and_keys(cyber_settings):
    from ouroboros import config as cfg

    chosen = {
        "OUROBOROS_SAFETY_MODE": "off", "OUROBOROS_RUNTIME_MODE": "pro",
        "OUROBOROS_MODEL": "openai/test-model", "SERVICE_API_KEY": "owner-test-key",
    }
    cfg.save_settings({**cfg.load_settings(), **chosen})

    stored = json.loads(cyber_settings.read_text(encoding="utf-8"))
    assert {key: stored[key] for key in chosen} == chosen
    assert stored["OUROBOROS_CONTEXT_MODE_AUTO_LOW"] == "false"
    assert cfg.get_runtime_mode() == "cyber_pro", "saved access is restart-bound"


@pytest.mark.parametrize("key,value", [
    ("OUROBOROS_SAFETY_MODE", "off"), ("OUROBOROS_CONTEXT_MODE", "low"), ("OUROBOROS_CONTEXT_MODE", "nano"),
])
def test_pro_lowering_ratchets_use_effective_boot_mode(cyber_settings, monkeypatch, key, value):
    from ouroboros import config as cfg

    cfg.reset_runtime_mode_baseline_for_tests()
    cfg.initialize_runtime_mode_baseline("pro")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    before = cyber_settings.read_bytes()
    with pytest.raises(PermissionError, match="lowering refused"):
        cfg.save_settings({**cfg.load_settings(), key: value})
    assert cyber_settings.read_bytes() == before


def test_cyber_generic_post_saves_controls_and_preserves_fact_provenance(cyber_settings, monkeypatch):
    from ouroboros import config as cfg
    from ouroboros.gateway import settings as settings_mod
    from ouroboros.gateway.owner_settings import settings_change_notice

    app = _settings_app(monkeypatch, cyber_settings)
    monkeypatch.setattr(settings_mod, "_apply_settings_to_env", cfg.apply_settings_to_env)
    chosen = {
        "OUROBOROS_RUNTIME_MODE": "pro", "OUROBOROS_SAFETY_MODE": "off",
        "OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS": "true", "OUROBOROS_MODEL": "openai/test-model",
        "OUROBOROS_CONTEXT_MODE": "low", "OUROBOROS_TASK_REVIEW_MODE": "auto",
        "SERVICE_API_KEY": "owner-test-key",
    }
    response = TestClient(app).post("/api/settings", json={
        **chosen, "OUROBOROS_CONTEXT_MODE_AUTO_LOW": "true", "OUROBOROS_CONTEXT_MODE": "low",
        **{key: "forged-fact" for key in cfg.ENDPOINT_AUTHORED_SETTINGS},
    })
    assert response.status_code == 200, response.text
    stored = json.loads(cyber_settings.read_text(encoding="utf-8"))
    assert {key: stored[key] for key in chosen} == chosen
    assert stored["OUROBOROS_CONTEXT_MODE_AUTO_LOW"] == "false"
    assert all(stored[key] == "original-install-fact" for key in cfg.ENDPOINT_AUTHORED_SETTINGS)
    assert response.json()["restart_required"] is True
    assert "OUROBOROS_RUNTIME_MODE" in response.json()["restart_keys"]
    assert response.json()["next_task_changed"] is True
    assert cfg.get_runtime_mode() == os.environ["OUROBOROS_RUNTIME_MODE"] == "cyber_pro"
    # An unrelated later save keeps the pending next-boot value and does not author facts.
    later = TestClient(app).post("/api/settings", json={"TOTAL_BUDGET": 25})
    assert later.status_code == 200, later.text
    assert set(later.json()["changes"]) == {"TOTAL_BUDGET"}
    assert json.loads(cyber_settings.read_text())["OUROBOROS_RUNTIME_MODE"] == "pro"
    events = [json.loads(line) for line in (cyber_settings.parent / "logs/events.jsonl").read_text().splitlines()]
    change, later_change = (event for event in events if event.get("action") == "settings_changed")
    assert change["changes"]["OUROBOROS_SAFETY_MODE"] == {"old": "full", "new": "off"}
    assert change["changes"]["OUROBOROS_CONTEXT_MODE"] == {"old": "max", "new": "low"}
    text, fields = settings_change_notice(change["changes"], change)
    assert "OUROBOROS_CONTEXT_MODE: max → low." in text
    context = next(part for part in fields["notice"]["parts"] if part["values"].get("setting") == "OUROBOROS_CONTEXT_MODE")
    assert context["terms"] == {"old": {"text": "Max", "scope": ".chat-context-strip"},
                                "new": {"text": "Low", "scope": ".chat-context-strip"}}
    assert change["changes"]["OUROBOROS_TASK_REVIEW_MODE"] == {"old": "required", "new": "auto"}
    assert change["changes"]["OUROBOROS_RUNTIME_MODE"] == {"old": "cyber_pro", "new": "pro"}
    assert change["changes"]["SERVICE_API_KEY"] == {"withheld": "secret"}
    assert "owner-test-key" not in json.dumps(change)
    assert later_change["changes"] == {"TOTAL_BUDGET": {"old": 200.0, "new": 25.0}}


@pytest.mark.parametrize("mode,status", [("cyber_pro", 200), ("pro", 200)])
@pytest.mark.parametrize("context_mode", ["low", "nano"])
def test_context_owner_endpoint_updates_future_actors_during_work(cyber_settings, monkeypatch, mode, status, context_mode):
    from ouroboros import config as cfg
    from ouroboros.gateway import settings as settings_mod
    from supervisor.active_activity import get_direct_activity_registry

    cfg.reset_runtime_mode_baseline_for_tests()
    cfg.initialize_runtime_mode_baseline(mode)
    app = Starlette(routes=[Route(
        "/api/owner/context-mode", endpoint=settings_mod.api_owner_context_mode, methods=["POST"])])
    app.state.drive_root = cyber_settings.parent
    registry = get_direct_activity_registry()
    registry.register("settings-author", 1)
    try:
        assert settings_mod._has_running_agent_tasks()
        response = TestClient(app).post("/api/owner/context-mode", json={"mode": context_mode})
    finally:
        registry.unregister("settings-author")
    assert response.status_code == status, response.text
    assert json.loads(cyber_settings.read_text())["OUROBOROS_CONTEXT_MODE"] == (context_mode if status == 200 else "max")


@pytest.mark.parametrize(("context_mode", "has_context"), [("low", True), ("nano", False)])
def test_cyber_can_self_lower_context_and_author_its_marker(cyber_settings, has_context, context_mode):
    from ouroboros import config as cfg

    if not has_context:
        raw = json.loads(cyber_settings.read_text())
        raw.pop("OUROBOROS_CONTEXT_MODE")
        raw.pop("OUROBOROS_CONTEXT_MODE_AUTO_LOW")
        cyber_settings.write_text(json.dumps(raw))
    cfg.save_settings({**cfg.load_settings(), "OUROBOROS_CONTEXT_MODE": context_mode})
    stored = json.loads(cyber_settings.read_text())
    assert stored["OUROBOROS_CONTEXT_MODE"] == context_mode
    assert cfg.load_settings()["OUROBOROS_CONTEXT_MODE_AUTO_LOW"] == "false"
    assert cfg.load_settings()["OUROBOROS_CONTEXT_MODE"] == context_mode


# An install configured by its environment alone (a server, container or CI stand): Main on the local model and
# no settings.json yet. Synthetic values; the model is never started.
_LOCAL_ENVIRONMENT = {"USE_LOCAL_MAIN": "true", "LOCAL_MODEL_SOURCE": "example/local-model-GGUF",
                      "LOCAL_MODEL_FILENAME": "local-model-q4.gguf", "LOCAL_MODEL_CONTEXT_LENGTH": "80000"}


@pytest.fixture
def environment_routed_install(isolated_settings, monkeypatch):
    from ouroboros import config as cfg

    for key in cfg.SETTINGS_DEFAULTS:
        monkeypatch.delenv(key, raising=False)
    for key, value in _LOCAL_ENVIRONMENT.items():
        monkeypatch.setenv(key, value)
    cfg.initialize_runtime_mode_baseline("advanced")
    assert not isolated_settings.exists()
    return isolated_settings


def _in_force() -> dict:
    """What the loader puts in force: the document, then the environment, then the shipped default."""
    from ouroboros import config as cfg

    return cfg.load_settings()


def _moved(before: dict, after: dict, decided=()) -> list:
    """Settings whose value in force a write moved beyond those it decided. One owner decision changes its own keys;
    every other value stays, whatever the environment, a seeded coverage or a new document's presence would do."""
    from ouroboros import config as cfg

    return sorted(key for key in cfg.SETTINGS_DEFAULTS if key not in set(decided) and before.get(key) != after.get(key))


def _assert_main_still_local(settings_path: pathlib.Path) -> None:
    from ouroboros import config as cfg
    from ouroboros.gateway import settings as settings_mod

    effective = cfg.load_settings()
    assert effective["USE_LOCAL_MAIN"] is True and effective["LOCAL_MODEL_CONTEXT_LENGTH"] == 80000
    assert effective["LOCAL_MODEL_SOURCE"] == _LOCAL_ENVIRONMENT["LOCAL_MODEL_SOURCE"]
    assert settings_mod._active_main_route(effective)["use_local"] is True


def _post_context_mode(settings_path: pathlib.Path, mode: str = "nano"):
    from ouroboros.gateway import settings as settings_mod

    app = Starlette(routes=[Route(
        "/api/owner/context-mode", endpoint=settings_mod.api_owner_context_mode, methods=["POST"])])
    app.state.drive_root = settings_path.parent
    response = TestClient(app).post("/api/owner/context-mode", json={"mode": mode})
    assert response.status_code == 200, response.text
    return response


def test_context_mode_choice_keeps_an_environment_routed_main_local(environment_routed_install):
    """The composer's Nano click on an environment-configured install (stand runs 46098968185, 46141415625,
    46150512439): the owner endpoint authors its two keys and no value the merged read only showed. Writing
    ``USE_LOCAL_MAIN=false`` there outranked the environment, so Main went to the cloud default without a key."""
    from ouroboros.gateway.owner_settings import _CONTEXT_MODE_KEYS

    before = _in_force()
    _post_context_mode(environment_routed_install)
    saved = json.loads(environment_routed_install.read_text(encoding="utf-8"))
    assert saved["OUROBOROS_CONTEXT_MODE"] == "nano" and saved["OUROBOROS_CONTEXT_MODE_AUTO_LOW"] == "false"
    assert "USE_LOCAL_MAIN" not in saved, json.dumps(
        {key: saved[key] for key in sorted(saved) if key.startswith(("USE_LOCAL", "LOCAL_MODEL"))})
    assert _moved(before, _in_force(), _CONTEXT_MODE_KEYS) == []
    _assert_main_still_local(environment_routed_install)


# Every single-decision owner endpoint whose transform receives the settings in force: (module, handler, route, body,
# the keys it decides). One shared rule in ``_owner_update_settings`` keeps each to its own decision.
_DECISION_WRITERS = [
    ("settings", "api_owner_runtime_mode", "/api/owner/runtime-mode", {"mode": "light"}, ("OUROBOROS_RUNTIME_MODE",)),
    ("settings", "api_owner_auto_grant", "/api/owner/auto-grant", {"enabled": False},
     ("OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS",)),
    ("safety_settings", "api_owner_safety_mode", "/api/owner/safety-mode", {"mode": "light"}, ("OUROBOROS_SAFETY_MODE",)),
    ("safety_settings", "api_owner_safety_rules", "/api/owner/safety-rules", {"rules": "Synthetic rule."},
     ("OUROBOROS_SAFETY_OWNER_RULES",)),
    ("owner_effort", "api_owner_effort_range", "/api/owner/effort-range",
     {"min": "low", "recommended": "medium", "max": "high"},
     ("OUROBOROS_EFFORT_MIN", "OUROBOROS_EFFORT_TASK", "OUROBOROS_EFFORT_MAX")),
    ("owner_effort", "api_owner_subagents_mode", "/api/owner/subagents-mode", {"mode": "swarm"},
     ("OUROBOROS_SUBAGENTS_MODE",)),
    ("owner_effort", "api_owner_chat_processing", "/api/owner/chat-processing", {"processing": "fast", "scope": "main_chat"},
     ("OUROBOROS_MAIN_CHAT_PROCESSING",)),
    ("ui_i18n", "api_ui_i18n_language_post", "/api/ui/i18n/language", {"language": "ru"}, ("OUROBOROS_UI_LANGUAGE",)),
]


def _decision_app(module: str, handler: str, route: str, settings_path: pathlib.Path):
    import importlib

    endpoint = getattr(importlib.import_module(f"ouroboros.gateway.{module}"), handler)
    app = Starlette(routes=[Route(route, endpoint=endpoint, methods=["POST"])])
    app.state.drive_root = settings_path.parent
    return app


@pytest.mark.parametrize("module,handler,route,body,decided", _DECISION_WRITERS,
                         ids=[row[2].rsplit("/", 1)[1] for row in _DECISION_WRITERS])
def test_each_owner_decision_moves_only_what_it_decides(environment_routed_install, monkeypatch,
                                                        module, handler, route, body, decided):
    """The Safety case also keeps consciousness coverage: a saved foreground choice seeds an absent consciousness
    field (``safety_config.normalize_consciousness_safety``), so the write pins the coverage the owner had."""
    from ouroboros.gateway import ui_i18n

    monkeypatch.setattr(ui_i18n, "_LANGUAGE_HOOKS", [])  # a language choice queues no catalog generation
    before = _in_force()
    if handler == "api_owner_chat_processing":
        from ouroboros.composer_cognition import main_chat_choice
        body = {**body, "if_target": main_chat_choice(before, withheld=True)["processing_target"]}
    response = TestClient(_decision_app(module, handler, route, environment_routed_install)).post(route, json=body)
    assert response.status_code == 200, response.text
    saved = json.loads(environment_routed_install.read_text(encoding="utf-8"))
    assert set(decided) <= set(saved), sorted(saved)
    assert "USE_LOCAL_MAIN" not in saved and _moved(before, _in_force(), decided) == []
    _assert_main_still_local(environment_routed_install)


def test_the_desktop_keep_running_choice_moves_only_itself(environment_routed_install):
    from ouroboros import desktop_autostart

    before = _in_force()
    desktop_autostart.set_keep_running(True)
    saved = json.loads(environment_routed_install.read_text(encoding="utf-8"))
    assert saved[desktop_autostart.KEEP_RUNNING] == "true"
    assert _moved(before, _in_force(), (desktop_autostart.KEEP_RUNNING,)) == []
    _assert_main_still_local(environment_routed_install)


def test_a_decision_equal_to_its_default_still_outranks_the_environment(environment_routed_install, monkeypatch):
    """Turning auto-grant on writes the shipped default, yet it moves the value in force (the environment says
    ``false``): it lands, and its receipt names that move with the commit token (CLIENT_CONTRACT "Settings")."""
    from ouroboros.gateway.owner_settings import setting_tokens

    key = "OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS"
    monkeypatch.setenv(key, "false")
    route = "/api/owner/auto-grant"
    response = TestClient(_decision_app("settings", "api_owner_auto_grant", route, environment_routed_install)).post(
        route, json={"enabled": True})
    assert response.status_code == 200, response.text
    saved = json.loads(environment_routed_install.read_text(encoding="utf-8"))
    assert saved[key] == "true" and str(_in_force()[key]).lower() == "true"
    assert response.json()["changes"] == {key: {"old": "false", "new": "true", "old_absent": True,
                                                "token": setting_tokens(saved, (key,))[key]}}


def test_a_decision_equal_to_the_value_in_force_writes_nothing(environment_routed_install, monkeypatch):
    """The same switch to the value the environment already put in force changes nothing: no document, no receipt."""
    key = "OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS"
    monkeypatch.setenv(key, "false")
    route = "/api/owner/auto-grant"
    response = TestClient(_decision_app("settings", "api_owner_auto_grant", route, environment_routed_install)).post(
        route, json={"enabled": False})
    assert response.status_code == 200 and response.json()["changes"] == {}
    assert not environment_routed_install.exists()  # no document carrying the task bounds over later environment ones


def test_one_write_judges_on_one_environment(environment_routed_install, monkeypatch):
    """The value in force before, the carried-key check and the receipt read ONE environment snapshot: a projection
    landing between them cannot pass for this decision's own move (Astra r2)."""
    from ouroboros.gateway import owner_authorship, owner_settings

    real, seen = owner_authorship.in_force, []

    def judged(document, **kwargs):
        seen.append(kwargs.get("environ"))
        return real(document, **kwargs)

    monkeypatch.setattr(owner_authorship, "in_force", judged)
    monkeypatch.setattr(owner_settings, "in_force", judged)
    owner_settings._owner_update_settings(lambda current: {**current, "OUROBOROS_TOOL_TIMEOUT_SEC": 77})
    assert json.loads(environment_routed_install.read_text(encoding="utf-8"))["OUROBOROS_TOOL_TIMEOUT_SEC"] == 77
    own = [environ for environ in seen if environ is not None]  # the writer's three; a judge may read on its own
    assert len(own) == 3 and all(environ is own[0] for environ in own)


def test_a_language_chosen_as_the_environment_says_is_saved(environment_routed_install, monkeypatch):
    """Choosing English while the launch environment says ``en`` and the document holds no language is a choice: it
    lands, so the language stays when the launch variable goes (Astra r2: the check read the value in force)."""
    from ouroboros.gateway import ui_i18n

    monkeypatch.setattr(ui_i18n, "_LANGUAGE_HOOKS", [])  # a language choice queues no catalog generation
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "en")
    route = "/api/ui/i18n/language"
    client = TestClient(_decision_app("ui_i18n", "api_ui_i18n_language_post", route, environment_routed_install))
    assert client.post(route, json={"language": "en"}).status_code == 200
    assert json.loads(environment_routed_install.read_text(encoding="utf-8"))["OUROBOROS_UI_LANGUAGE"] == "en"
    stamp = environment_routed_install.stat().st_mtime_ns
    assert client.post(route, json={"language": "en"}).status_code == 200  # saved already: nothing to write
    assert environment_routed_install.stat().st_mtime_ns == stamp
    monkeypatch.delenv("OUROBOROS_UI_LANGUAGE")
    assert _in_force()["OUROBOROS_UI_LANGUAGE"] == "en"


@pytest.mark.parametrize("stored", [False, 0, "0", "off"])
def test_a_switch_is_judged_by_its_reader_and_a_stored_off_turns_on(environment_routed_install, monkeypatch, stored):
    """The grant reads a stored value first in any spelling (``config._settings_flag_enabled``): JSON ``false`` or ``0``
    on disk is off even with ``true`` in the environment. Turning it on lands, the grant follows, and the receipt
    says off → on (Astra r2: the shared read took that stored ``false`` for blank and the environment's ``true``)."""
    from ouroboros import config as cfg
    from ouroboros.gateway.owner_settings import setting_tokens

    key = "OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS"
    environment_routed_install.write_text(json.dumps({key: stored}), encoding="utf-8")
    monkeypatch.setenv(key, "true")
    assert cfg.get_auto_grant_enabled() is False
    route = "/api/owner/auto-grant"
    response = TestClient(_decision_app("settings", "api_owner_auto_grant", route, environment_routed_install)).post(
        route, json={"enabled": True})
    assert response.status_code == 200, response.text
    saved = json.loads(environment_routed_install.read_text(encoding="utf-8"))
    assert saved[key] == "true" and cfg.get_auto_grant_enabled() is True
    assert response.json()["changes"] == {key: {"old": "false", "new": "true", "token": setting_tokens(saved, (key,))[key]}}


def test_a_decision_beside_main_cognition_leaves_the_rooms_registry_alone(environment_routed_install, monkeypatch):
    """Rooms are frozen before Main's cognition changes (``composer_cognition.preserve_project_cognition``). A write that
    leaves each document key it reads as saved cannot change it: with Swarm from the environment an auto-grant switch
    took the rooms' registry lock and read (Astra r2). A context-mode choice still freezes them at the Swarm in force."""
    from ouroboros import composer_cognition

    monkeypatch.setenv("OUROBOROS_SUBAGENTS_MODE", "swarm")
    frozen = []
    monkeypatch.setattr(composer_cognition, "ensure_project_cognition", lambda root, **kw: frozen.append(kw["baseline"]))
    route = "/api/owner/auto-grant"
    client = TestClient(_decision_app("settings", "api_owner_auto_grant", route, environment_routed_install))
    for enabled in (True, False):
        assert client.post(route, json={"enabled": enabled}).status_code == 200
    assert environment_routed_install.exists() and frozen == []
    _post_context_mode(environment_routed_install)
    assert [baseline["subagents_mode"] for baseline in frozen] == ["swarm"]

@pytest.mark.parametrize("environment", ["0", "off", ""])
def test_a_switch_the_environment_sets_is_judged_by_its_reader(environment_routed_install, monkeypatch, environment):
    """The grant reads the environment in the same spellings as a stored value (``config.flag_value``): with ``0`` there,
    choosing off changes nothing and creates no document, and choosing on lands with an off → on receipt (Astra r3: the
    writer compared ``0`` with ``false``, recorded a change and pinned both unlimited task bounds)."""
    from ouroboros import config as cfg

    key = "OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS"
    monkeypatch.setenv(key, environment)
    assert cfg.get_auto_grant_enabled() is False
    route = "/api/owner/auto-grant"
    client = TestClient(_decision_app("settings", "api_owner_auto_grant", route, environment_routed_install))
    same = client.post(route, json={"enabled": False})
    assert same.status_code == 200 and same.json()["changes"] == {} and not environment_routed_install.exists()
    chosen = client.post(route, json={"enabled": True})
    assert chosen.status_code == 200, chosen.text
    assert json.loads(environment_routed_install.read_text(encoding="utf-8"))[key] == "true"
    assert cfg.get_auto_grant_enabled() is True
    assert {field: chosen.json()["changes"][key][field] for field in ("old", "new")} == {"old": "false", "new": "true"}

def test_runtime_mode_choice_is_judged_against_the_mode_in_force(environment_routed_install, monkeypatch):
    """The next boot reads the configured mode (document, then environment): choosing advanced over an environment
    ``light`` lands and restarts into advanced; choosing what is in force saves nothing."""
    from ouroboros import config as cfg

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "light")
    route = "/api/owner/runtime-mode"
    client = TestClient(_decision_app("settings", "api_owner_runtime_mode", route, environment_routed_install))
    same = client.post(route, json={"mode": "light"})
    assert same.status_code == 200 and same.json()["changes"] == {} and not environment_routed_install.exists()
    chosen = client.post(route, json={"mode": "advanced"})
    assert chosen.status_code == 200, chosen.text
    assert json.loads(environment_routed_install.read_text(encoding="utf-8"))["OUROBOROS_RUNTIME_MODE"] == "advanced"
    assert cfg.normalize_runtime_mode(_in_force()["OUROBOROS_RUNTIME_MODE"]) == "advanced"
    assert chosen.json()["changes"]["OUROBOROS_RUNTIME_MODE"]["old"] == "light"


def test_an_unrelated_decision_keeps_an_environment_effort_range(environment_routed_install, monkeypatch):
    """The effort format marker describes the effort keys it is saved with: an unrelated write that saved it alone
    would turn an environment triple's widened bounds into independent ones (its minimum moving from low to xhigh)."""
    from ouroboros.settings_scales import EFFORT_FORMAT_KEY, effort_range

    for key, value in (("OUROBOROS_EFFORT_MIN", "xhigh"), ("OUROBOROS_EFFORT_TASK", "low"), ("OUROBOROS_EFFORT_MAX", "max")):
        monkeypatch.setenv(key, value)
    before = effort_range(_in_force())
    _post_context_mode(environment_routed_install)
    assert EFFORT_FORMAT_KEY not in json.loads(environment_routed_install.read_text(encoding="utf-8"))
    assert effort_range(_in_force()) == before == {"min": "low", "recommended": "low", "max": "max"}


@pytest.mark.parametrize("bounds", [{}, {"OUROBOROS_MAX_ROUNDS": "50", "OUROBOROS_TASK_ABS_CEILING_SEC": "3600"}],
                         ids=["shipped-unlimited", "environment-finite"])
def test_a_created_document_keeps_the_task_bounds_in_force(environment_routed_install, monkeypatch, bounds):
    """A document's presence turns an absent task bound into its legacy finite value (``OPTIONAL_BOUND_LEGACY``): the
    write that creates the document keeps each bound in force. The shipped unlimited is saved; a bound the
    environment sets stays the environment's, so a later change there still applies."""
    from ouroboros.settings_scales import OPTIONAL_BOUND_LEGACY

    for key, value in bounds.items():
        monkeypatch.setenv(key, value)
    before = _in_force()
    _post_context_mode(environment_routed_install)
    after = _in_force()
    assert {key: after[key] for key in OPTIONAL_BOUND_LEGACY} == {key: before[key] for key in OPTIONAL_BOUND_LEGACY}
    saved = json.loads(environment_routed_install.read_text(encoding="utf-8"))
    assert all((key in saved) == (key not in bounds) for key in OPTIONAL_BOUND_LEGACY), sorted(saved)


def test_a_decision_keeps_an_environment_catalog_over_the_rows_an_old_document_mints(isolated_settings, monkeypatch):
    """The N-1 document the UI saved authored no review lanes: the rows the read seam mints for it are a default the
    environment's catalog outranks (``review_pool_migration.environment_overridable_keys``). A Nano click must not
    save those factory rows over the environment's reviewer."""
    from ouroboros import config as cfg

    for key in cfg.SETTINGS_DEFAULTS:
        monkeypatch.delenv(key, raising=False)
    document = json.loads((pathlib.Path(__file__).parent / "fixtures" / "nminus1" / "settings_v6.113.4.json").read_text(
        encoding="utf-8"))
    isolated_settings.write_text(json.dumps(document), encoding="utf-8")
    environment_catalog = json.dumps({"enabled": True, "items": [{
        "subagent_id": "mine", "recommended_use": "helper mine", "effort": "high", "review_eligible": True,
        "route": {"kind": "api_model", "target_id": "env/model"}}]})
    monkeypatch.setenv("OUROBOROS_SUBAGENTS", environment_catalog)
    cfg.initialize_runtime_mode_baseline("advanced")
    assert _in_force()["OUROBOROS_SUBAGENTS"] == environment_catalog
    _post_context_mode(isolated_settings)
    assert _in_force()["OUROBOROS_SUBAGENTS"] == environment_catalog
    assert json.loads(isolated_settings.read_text(encoding="utf-8")).get("OUROBOROS_SUBAGENTS") == document.get(
        "OUROBOROS_SUBAGENTS")


@pytest.mark.parametrize("role,local_key", [("main", "USE_LOCAL_MAIN"), ("reviewer:main", "USE_LOCAL_MAIN"),
                                            ("light", "USE_LOCAL_LIGHT")])
def test_a_wait_card_save_lands_the_locality_it_chose(environment_routed_install, monkeypatch, role, local_key):
    """"Also save this role in Settings" on a wait card (``task_model_wait``): a cloud model chosen for a role the
    environment runs locally saves the role's locality with its model, so the next task leaves the local lane."""
    from ouroboros.gateway.owner_settings import _owner_update_settings
    from ouroboros.model_slots import MODEL_ROLE_SETTINGS, apply_model_role_override, model_role_setting_keys

    monkeypatch.setenv(local_key, "true")
    _owner_update_settings(lambda settings: apply_model_role_override(
        settings, role=role, model="vendor/cloud-model", credential_profile_id="", use_local=False),
        authored_keys=model_role_setting_keys(role), allow_safety_lowering=True)
    saved = json.loads(environment_routed_install.read_text(encoding="utf-8"))
    family = "main" if role == "reviewer:main" else role
    assert saved[MODEL_ROLE_SETTINGS[family]] == "vendor/cloud-model" and saved[local_key] is False
    assert _in_force()[local_key] is False


def test_a_wait_card_save_keeps_the_other_roles_accounts_in_force(environment_routed_install, monkeypatch):
    """The account map is one setting: saving Main's pin over an environment that pins Light keeps Light's account."""
    from ouroboros.gateway.owner_settings import _owner_update_settings
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, apply_model_role_override, model_role_setting_keys

    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-b"}))
    _owner_update_settings(lambda settings: apply_model_role_override(
        settings, role="main", model="claudexor::codex=synthetic-model", credential_profile_id="account-a",
        use_local=False), authored_keys=model_role_setting_keys("main"), allow_safety_lowering=True)
    accounts = _in_force()[MODEL_ACCOUNTS_KEY]
    accounts = json.loads(accounts) if isinstance(accounts, str) else accounts
    assert accounts == {"light": "account-b", "main": "account-a"}


def test_a_decision_keeps_every_saved_value_and_the_effort_format_of_what_it_writes(environment_routed_install):
    """On an existing document the write keeps each saved key, including an owner's saved local route, and adds only
    its own; the effort range it authors lands with its format marker, so the read takes it as independent bounds."""
    from ouroboros import config as cfg
    from ouroboros.settings_scales import EFFORT_FORMAT_KEY, effort_range

    document = {"TOTAL_BUDGET": 12.5, "USE_LOCAL_LIGHT": True, "LOCAL_MODEL_CONTEXT_LENGTH": 96000}
    environment_routed_install.write_text(json.dumps(document), encoding="utf-8")
    route = "/api/owner/effort-range"
    app = _decision_app("owner_effort", "api_owner_effort_range", route, environment_routed_install)
    response = TestClient(app).post(route, json={"min": "xhigh", "recommended": "low", "max": "max"})
    assert response.status_code == 200, response.text
    saved = json.loads(environment_routed_install.read_text(encoding="utf-8"))
    assert {key: saved[key] for key in document} == document and saved[EFFORT_FORMAT_KEY] == 1
    assert sorted(set(saved) - set(document)) == sorted(
        {EFFORT_FORMAT_KEY, "OUROBOROS_EFFORT_MIN", "OUROBOROS_EFFORT_TASK", "OUROBOROS_EFFORT_MAX"})
    # Without the marker the read would widen the bounds around the primary (``min`` would read ``low``).
    assert effort_range(cfg.load_settings()) == {"min": "xhigh", "recommended": "low", "max": "max"}


def test_cyber_context_save_retains_current_task_snapshot(cyber_settings, monkeypatch):
    from ouroboros import config as cfg
    from ouroboros.gateway import settings as settings_mod
    from ouroboros.settings_integrity import task_settings_scope, task_settings_snapshot

    app = _settings_app(monkeypatch, cyber_settings)
    monkeypatch.setattr(settings_mod, "_apply_settings_to_env", cfg.apply_settings_to_env)
    snapshot = task_settings_snapshot(cfg.load_settings(), dict(os.environ))
    with task_settings_scope(snapshot):
        response = TestClient(app).post("/api/settings", json={
            "OUROBOROS_CONTEXT_MODE": "low", "OUROBOROS_TASK_REVIEW_MODE": "auto",
        })
        assert response.status_code == 200, response.text
        assert cfg.get_owner_context_mode() == "max"
        assert cfg.get_task_review_mode() == "required"
    assert cfg.get_owner_context_mode() == "low"
    assert cfg.get_task_review_mode() == "auto"
    assert snapshot.settings["OUROBOROS_CONTEXT_MODE"] == "max"


def test_cyber_still_cannot_write_a_pinned_benchmark_snapshot(cyber_settings, monkeypatch):
    import hashlib
    from ouroboros import config as cfg

    before = cyber_settings.read_bytes()
    monkeypatch.setenv(cfg.SETTINGS_INTEGRITY_ENV, hashlib.sha256(before).hexdigest())
    with pytest.raises(cfg.SettingsIntegrityError, match="immutable"):
        cfg.save_settings({**cfg.load_settings(), "OUROBOROS_SAFETY_MODE": "off"})
    assert cyber_settings.read_bytes() == before


def test_a_contended_lock_aborts_before_the_precondition_and_the_write(isolated_settings):
    from ouroboros.gateway.owner_settings import SettingsLockUnavailable, _owner_write_settings

    checked: list = []
    with _foreign_lock(isolated_settings) as lock_path:
        with pytest.raises(SettingsLockUnavailable):
            _owner_write_settings({"TOTAL_BUDGET": 10.0},
                                  precondition=lambda: checked.append("ran") or "")
        assert lock_path.exists(), "the holder's lock was taken or removed"

    assert checked == [], "the precondition ran without the lock it is supposed to hold"
    assert not isolated_settings.exists(), "a contended write still touched settings.json"


def test_an_incidental_write_keeps_every_unnamed_saved_value_exactly_as_written(isolated_settings):
    """Connect tools, the tool-timeout setter and other incidental writers name only their keys: a value the read
    merely re-types (a saved ``false`` for a key whose default is the text ``"true"``) is written back as saved."""
    from ouroboros.gateway.owner_settings import _owner_update_settings, fields_on_saved_document

    saved = {"OUROBOROS_STARTER_SKILLS_TURN_ON": False, "OUROBOROS_STARTER_SKILLS": "[]", "MCP_ENABLED": False,
             "MCP_TOOL_TIMEOUT_SEC": "75", "OWNER_UNKNOWN_KEY": {"kept": [1, "two"]}}
    isolated_settings.write_text(json.dumps(saved), encoding="utf-8")
    receipt = _owner_update_settings(fields_on_saved_document({"MCP_ENABLED": True}))
    written = json.loads(isolated_settings.read_text(encoding="utf-8"))
    assert written == {**saved, "MCP_ENABLED": True}
    assert written["OUROBOROS_STARTER_SKILLS_TURN_ON"] is False and written["MCP_TOOL_TIMEOUT_SEC"] == "75"
    assert set(receipt) == {"MCP_ENABLED"}  # no read-seeded default (consciousness coverage) is authored either
    isolated_settings.write_text(json.dumps({"OUROBOROS_SAFETY_MODE": "light"}), encoding="utf-8")
    _owner_update_settings(fields_on_saved_document({"MCP_ENABLED": True}))
    kept = json.loads(isolated_settings.read_text(encoding="utf-8"))
    assert kept["OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"] == "light"  # a value derived from a saved key still lands


def test_a_saved_document_is_on_the_disk_before_it_takes_the_old_ones_name(isolated_settings, monkeypatch):
    """Renamed first, a power loss leaves an empty document: the keys, the password and every choice at once."""
    from ouroboros import config, utils
    from ouroboros.gateway import owner_settings

    steps, flush, replace, me = [], os.fsync, utils.replace_atomic, threading.get_ident()
    note = lambda step: threading.get_ident() == me and steps.append(step)  # noqa: E731 - another thread's write is not this save

    def named(source, target, **kw):  # what a save writes beside the document (the revisions of connections) is not counted
        if pathlib.Path(target) == isolated_settings:
            note("named")
        return replace(source, target, **kw)

    monkeypatch.setattr(os, "fsync", lambda fd: (note("flushed"), flush(fd))[1])
    monkeypatch.setattr(utils, "replace_atomic", named)
    isolated_settings.write_text('{"OUROBOROS_MODEL": "fixture/of an older version"}', encoding="utf-8")
    for save in (lambda: config.load_settings(migrate=True),  # its one-time conversion writes the document too
                 lambda: owner_settings._owner_write_settings({"OUROBOROS_MODEL": "fixture/one"}),
                 lambda: config.save_settings({**config.load_settings(), "OUROBOROS_MODEL": "fixture/two"})):
        steps.clear()
        save()
        assert steps == ["flushed", "named"]
    assert json.loads(isolated_settings.read_text(encoding="utf-8"))["OUROBOROS_MODEL"] == "fixture/two"


def test_the_commit_boundary_is_only_marked_by_a_real_write(isolated_settings):
    from ouroboros.gateway.owner_settings import (
        CommitBoundary,
        SettingsLockUnavailable,
        SettingsPreconditionFailed,
        _owner_write_settings,
    )

    refused = CommitBoundary()
    with pytest.raises(SettingsPreconditionFailed):
        _owner_write_settings({"TOTAL_BUDGET": 10.0}, precondition=lambda: "no",
                              boundary=refused)
    assert refused.committed is False

    locked = CommitBoundary()
    with _foreign_lock(isolated_settings):
        with pytest.raises(SettingsLockUnavailable):
            _owner_write_settings({"TOTAL_BUDGET": 10.0}, boundary=locked)
    assert locked.committed is False

    landed = CommitBoundary()
    _owner_write_settings({"TOTAL_BUDGET": 10.0}, boundary=landed)
    assert landed.committed is True
    assert json.loads(isolated_settings.read_text(encoding="utf-8"))["TOTAL_BUDGET"] == 10.0


def _age(lock_path, seconds):
    then = time.time() - seconds
    os.utime(lock_path, (then, then))


@pytest.mark.parametrize(("left_by", "age", "free"), [
    ("a writer still at it", 3600, False),
    ("a writer that ended without letting go", 0, True),
    ("an earlier version", 5, False),  # an empty file names no owner to ask: its own ten seconds stand
    ("an earlier version", 11, True),
])
def test_the_settings_lock_is_free_when_its_holder_ends_never_because_it_is_old(isolated_settings, left_by, age, free):
    from ouroboros import config as cfg

    lock_path, held = cfg._settings_lock_path(), None
    if left_by == "an earlier version":
        lock_path.touch()
    elif left_by == "a writer still at it":
        held = cfg._acquire_settings_lock()
    else:
        subprocess.run([sys.executable, "-c", "import os, pathlib, sys\n"
                        "from ouroboros.platform_layer import acquire_exclusive_file_lock as take\n"
                        "assert take(pathlib.Path(sys.argv[1]), owner_aware_stale=True) is not None\n"
                        "os._exit(0)", str(lock_path)], check=True, timeout=60)
    _age(lock_path, age)
    taken = cfg._acquire_settings_lock(timeout=0.2)
    assert (taken is not None) is free
    cfg._release_settings_lock(taken)
    cfg._release_settings_lock(held)
    assert lock_path.exists() is (left_by == "an earlier version" and not free), "each holder removes its own, nothing else"


@pytest.mark.skipif(os.name == "nt", reason="Windows does not delete a lock file somebody holds open")
def test_a_late_release_never_removes_the_next_holders_lock(isolated_settings):
    from ouroboros import config as cfg

    late = cfg._acquire_settings_lock()
    cfg._settings_lock_path().unlink()  # as an earlier version's waiter does after ten seconds
    current = cfg._acquire_settings_lock()
    cfg._release_settings_lock(late)
    assert cfg._acquire_settings_lock(timeout=0.05) is None, "a third writer entered beside the current one"
    cfg._release_settings_lock(current)


@pytest.mark.skipif(os.name == "nt" or not hasattr(os, "geteuid") or os.geteuid() == 0, reason="needs a folder closed to this user")
def test_a_settings_folder_closed_to_writing_answers_at_once(isolated_settings):
    """A read-only mount: reads go on without the lock and must not wait for it at every task start."""
    from ouroboros import config as cfg

    isolated_settings.parent.chmod(0o555)
    try:
        started = time.monotonic()
        assert cfg._acquire_settings_lock(timeout=30) is None and time.monotonic() - started < 10
    finally:
        isolated_settings.parent.chmod(0o755)


def test_a_read_never_makes_a_missing_settings_folder_to_lock_in(isolated_settings, monkeypatch):
    from ouroboros import config as cfg

    missing = isolated_settings.parent / "missing"
    monkeypatch.setattr(cfg, "SETTINGS_PATH", missing / "settings.json")
    assert cfg._acquire_settings_lock() is None and not missing.exists()


def test_generic_settings_post_reports_a_contended_lock_as_unsaved(monkeypatch,
                                                                   isolated_settings):
    app = _settings_app(monkeypatch, isolated_settings)
    with _foreign_lock(isolated_settings):
        resp = TestClient(app).post("/api/settings", json={"TOTAL_BUDGET": "25"})

    assert resp.status_code == 503, resp.text
    body = resp.json()
    assert body["code"] == "settings_locked"
    assert body["saved"] is False
    assert not isolated_settings.exists()


def test_generic_settings_post_says_saved_when_a_post_commit_step_fails(monkeypatch,
                                                                       isolated_settings):
    """FINDING 4 at the second site: the write lands at settings.py's commit,
    and every step after it (env projection, supervisor start, hot-reload) is
    post-commit. The broad ``except`` answered all three with ``400``."""
    from ouroboros.gateway import settings as settings_mod

    app = _settings_app(monkeypatch, isolated_settings)

    def _boom(*_a, **_k):
        raise RuntimeError("hot reload exploded")

    monkeypatch.setattr(settings_mod, "_apply_settings_save_side_effects", _boom)
    resp = TestClient(app).post("/api/settings", json={"TOTAL_BUDGET": "25"})

    assert resp.status_code == 500, resp.text
    body = resp.json()
    assert body["saved"] is True
    assert body["status"] == "saved_with_post_commit_error"
    assert body["post_commit_failed"] == "hot-reload"
    assert "hot reload exploded" in body["error"]
    # The claim is checked against the file, not against the handler's opinion.
    assert json.loads(isolated_settings.read_text(encoding="utf-8"))["TOTAL_BUDGET"] == 25.0


def test_a_pre_commit_failure_is_still_reported_as_unsaved(monkeypatch, isolated_settings):
    """The other side of the boundary must not drift: a failure BEFORE the write
    keeps its old, correct answer — and SAYS so.

    The earlier version of this test checked only that the file was absent, which
    is the one thing the CLIENT cannot see. Once a post-commit failure started
    answering ``saved=true``, an envelope that merely omits ``saved`` stopped
    being readable: nothing-was-written and an old/truncated response look
    identical. So the assertion is on the FIELD, not on the disk."""
    from ouroboros.gateway import settings as settings_mod

    app = _settings_app(monkeypatch, isolated_settings)
    monkeypatch.setattr(settings_mod, "_merge_settings_payload",
                        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("before the write")))
    resp = TestClient(app).post("/api/settings", json={"TOTAL_BUDGET": "25"})

    assert resp.status_code == 400, resp.text
    assert "before the write" in resp.json()["error"]
    assert resp.json()["saved"] is False, resp.text
    assert not isolated_settings.exists()


@pytest.mark.parametrize("payload", [
    {"TOTAL_BUDGET": "25", "OUROBOROS_UPDATE_CHANNEL": "not-a-channel"},
    {"TOTAL_BUDGET": "not a number"},
    {"MINIMAX_REGION": "atlantis"},
])
def test_every_generic_validation_refusal_says_saved_false(monkeypatch, isolated_settings,
                                                           payload):
    """Malformed input is a PRE-commit refusal like any other. Each of these
    answered a bare ``{"error": ...}``, so the wizard and any API client had to
    infer "nothing was saved" from the status code."""
    app = _settings_app(monkeypatch, isolated_settings)
    resp = TestClient(app).post("/api/settings", json=payload)

    assert resp.status_code == 400, resp.text
    assert resp.json()["saved"] is False, resp.text
    assert not isolated_settings.exists()


def test_generic_settings_save_validates_and_canonicalizes_available_subagents(
    monkeypatch, isolated_settings,
):
    from ouroboros.configured_subagents import SUBAGENTS_SETTING, parse_configured_subagents

    app = _settings_app(monkeypatch, isolated_settings)
    payload = {
        "enabled": True,
        "items": [{
            "subagent_id": "owner-row",
            "name": "",
            "recommended_use": "Use for owner-selected work.",
            "route": {"kind": "api_model", "target_id": "openai/gpt-5.6-sol"},
        }],
    }
    # No row is marked Reviewer, so the owner confirms saving an empty review pool.
    response = TestClient(app).post(
        "/api/settings", json={SUBAGENTS_SETTING: payload, "allow_empty_review_pool": True})

    assert response.status_code == 200, response.text
    saved = json.loads(isolated_settings.read_text(encoding="utf-8"))
    canonical = saved[SUBAGENTS_SETTING]
    assert isinstance(canonical, str)
    parsed = parse_configured_subagents(canonical)
    assert parsed.items[0].name == ""
    assert '"name"' not in canonical
    assert not {key for key in saved if key.lower() == "allow_empty_review_pool"}, "a request flag, never a setting"


_OWNER_CATALOG = {"enabled": True, "items": [{
    "subagent_id": "owner-row", "recommended_use": "Use for owner-selected work.",
    "route": {"kind": "api_model", "target_id": "openai/gpt-5.6-sol"},
}]}


def _spy_on_the_pool_judge(monkeypatch, record):
    """Package A's real ``review_pool_save_error`` behind a call log: the tests pin WHEN the
    gateway asks the judge; what it answers is A's own rule."""
    from ouroboros import reviewer_slot_config

    real = reviewer_slot_config.review_pool_save_error

    def judge(raw, *, allow_empty):
        record(raw, allow_empty)
        return real(raw, allow_empty=allow_empty)

    monkeypatch.setattr(reviewer_slot_config, "review_pool_save_error", judge)
    return real


def test_a_changed_catalog_meets_the_empty_pool_rule_and_the_owner_flag_confirms_it(
    monkeypatch, isolated_settings,
):
    """Package A's empty-pool rule judges a catalog save as THIS save produces it: its
    text is a typed ``empty_review_pool`` 400 that writes nothing; ``allow_empty_review_pool``
    is the owner's confirmation; a save that re-posts the stored catalog is not judged."""
    from ouroboros.configured_subagents import SUBAGENTS_SETTING

    judged = []
    real = _spy_on_the_pool_judge(
        monkeypatch, lambda raw, allow_empty: judged.append((json.loads(raw)["items"][0]["recommended_use"], allow_empty)))
    client = TestClient(_settings_app(monkeypatch, isolated_settings))

    refused = client.post("/api/settings", json={SUBAGENTS_SETTING: _OWNER_CATALOG})
    assert refused.status_code == 400, refused.text
    assert refused.json()["code"] == "empty_review_pool" and refused.json()["saved"] is False
    assert refused.json()["error"] == real(json.dumps(_OWNER_CATALOG), allow_empty=False) != ""
    assert not isolated_settings.exists()
    assert judged == [("Use for owner-selected work.", False)]

    confirmed = client.post("/api/settings", json={SUBAGENTS_SETTING: _OWNER_CATALOG, "allow_empty_review_pool": True})
    assert confirmed.status_code == 200, confirmed.text
    stored = json.loads(isolated_settings.read_text(encoding="utf-8"))
    assert json.loads(stored[SUBAGENTS_SETTING])["items"][0]["subagent_id"] == "owner-row"
    assert len(judged) == 1, "a confirmed save is not judged"

    again = client.post("/api/settings", json={SUBAGENTS_SETTING: _OWNER_CATALOG, "TOTAL_BUDGET": "25"})
    assert again.status_code == 200, again.text
    assert len(judged) == 1, "re-posting the stored catalog is not a catalog change"

    edited = {**_OWNER_CATALOG, "items": [{**_OWNER_CATALOG["items"][0], "recommended_use": "Edited use.",
                                           "review_eligible": True}]}
    accepted = client.post("/api/settings", json={SUBAGENTS_SETTING: edited})
    assert accepted.status_code == 200, accepted.text
    assert judged[-1] == ("Edited use.", False)
    assert json.loads(json.loads(isolated_settings.read_text(encoding="utf-8"))[SUBAGENTS_SETTING])[
        "items"][0]["recommended_use"] == "Edited use."


def test_re_posting_the_catalog_a_read_showed_is_not_a_catalog_change(
    monkeypatch, isolated_settings, _clean_subagent_env,
):
    """With no catalog stored, the read seam shows the factory reviewer rows (a never-configured
    install) and every save re-posts them: an unrelated save is not refused by the empty-pool rule
    and leaves the shown catalog to the read (only an edit authors one), while an edit that unmarks
    every reviewer is judged."""
    from ouroboros.configured_subagents import SUBAGENTS_SETTING
    from ouroboros.gateway import settings as settings_mod

    judged = []
    _spy_on_the_pool_judge(monkeypatch, lambda raw, allow_empty: judged.append(len(json.loads(raw)["items"])))
    isolated_settings.write_text(json.dumps({
        "OPENROUTER_API_KEY": "configured", "OUROBOROS_MODEL": "openai/gpt-5.6-sol",
        "OUROBOROS_MODEL_LIGHT": "openai/gpt-5.6-luna",
    }), encoding="utf-8")
    app = _settings_app(monkeypatch, isolated_settings)
    app.router.routes.append(Route("/api/settings", endpoint=settings_mod.api_settings_get, methods=["GET"]))
    client = TestClient(app)
    shown = client.get("/api/settings").json()["_meta"]["available_subagents"]
    assert shown["source"] == "configured" and [r["minted_from"] for r in shown["candidate"]["items"]
                                                 if r.get("review_eligible")] == ["factory_default"] * 3
    edited = {**shown["candidate"], "items": [{k: v for k, v in row.items() if k != "review_eligible"}
                                              for row in shown["candidate"]["items"]]}
    refused = client.post("/api/settings", json={SUBAGENTS_SETTING: edited})
    assert refused.status_code == 400 and refused.json()["code"] == "empty_review_pool", refused.text
    assert judged == [8] and SUBAGENTS_SETTING not in json.loads(isolated_settings.read_text(encoding="utf-8"))

    saved = client.post("/api/settings", json={SUBAGENTS_SETTING: shown["candidate"], "TOTAL_BUDGET": "25"})
    assert saved.status_code == 200, saved.text
    assert judged == [8], "re-posting the shown catalog is no catalog change"
    assert SUBAGENTS_SETTING not in json.loads(isolated_settings.read_text(encoding="utf-8"))
    shown = client.get("/api/settings").json()["_meta"]["available_subagents"]["candidate"]
    assert [row["route"]["target_id"] for row in shown["items"]] == [
        "openai/gpt-5.6-sol", "openai/gpt-5.6-luna", *ROUTER_HELPERS, *OPENROUTER_REVIEW_DEFAULTS["triad"]]


def test_a_catalog_save_retires_the_stored_review_lanes(monkeypatch, isolated_settings):
    """The pool replaces the former review lanes. The read seam migrates readable lanes into
    catalog marks itself; ``OUROBOROS_REVIEWER_SLOTS`` is still in the loaded document only
    when it cannot read them. There, even a re-posted catalog is judged (retiring the lanes
    never empties review silently), and the save that writes a catalog drops the key."""
    from ouroboros.configured_subagents import SUBAGENTS_SETTING, normalize_configured_subagents

    _rows, unmarked = normalize_configured_subagents(_OWNER_CATALOG)
    unreadable_lanes = json.dumps({"triad": [{"slot_id": "t1"}]})
    isolated_settings.write_text(json.dumps({SUBAGENTS_SETTING: unmarked, "OUROBOROS_REVIEWER_SLOTS": unreadable_lanes}),
                                 encoding="utf-8")
    judged = []
    _spy_on_the_pool_judge(monkeypatch, lambda raw, allow_empty: judged.append(raw))
    client = TestClient(_settings_app(monkeypatch, isolated_settings))

    refused = client.post("/api/settings", json={SUBAGENTS_SETTING: _OWNER_CATALOG})

    assert refused.status_code == 400, refused.text
    assert refused.json()["code"] == "empty_review_pool"
    assert judged == [unmarked]
    assert json.loads(isolated_settings.read_text(encoding="utf-8"))["OUROBOROS_REVIEWER_SLOTS"] == unreadable_lanes

    marked = {**_OWNER_CATALOG, "items": [{**_OWNER_CATALOG["items"][0], "review_eligible": True}]}
    _rows, canonical = normalize_configured_subagents(marked)
    accepted = client.post("/api/settings", json={SUBAGENTS_SETTING: marked})

    assert accepted.status_code == 200, accepted.text
    assert judged == [unmarked, canonical]
    stored = json.loads(isolated_settings.read_text(encoding="utf-8"))
    assert "OUROBOROS_REVIEWER_SLOTS" not in stored and stored[SUBAGENTS_SETTING] == canonical


def _pool_world(monkeypatch, tmp_path, *, records=None):
    """Fake the endpoint's last run, migration records and tariffs; isolate its snapshot directory."""
    from ouroboros import reviewer_slot_config, server_maintenance
    from ouroboros.gateway import settings as settings_mod

    monkeypatch.setattr(reviewer_slot_config, "reviewer_slot_last_executions", lambda: {
        "api-critic": {"surface": "commit_gate", "observed_model": "openai/gpt-5.6-luna", "record_id": "rec-1"}})
    # The real payload overlays unrecorded files; patching the ledger alone is not isolation.
    monkeypatch.setattr(server_maintenance, "DATA_DIR", tmp_path)
    monkeypatch.setattr(server_maintenance, "review_pool_migration_records", lambda: records or {})
    monkeypatch.setattr(settings_mod, "_review_pool_costs", lambda items: {
        "api-critic": {"usd_per_review": 0.12, "basis": "route_tariff"},
        "session-critic": {"usd_per_review": None, "basis": "subscription_seat"},
        "helper": {"usd_per_review": None, "basis": "unknown"}})
    return settings_mod


_POOL_CATALOG = {"enabled": False, "items": [
    {"subagent_id": "api-critic", "recommended_use": "Reviews diffs.", "review_eligible": True,
     "route": {"kind": "api_model", "target_id": "openai/gpt-5.6-luna"}, "delivery": "packet",
     "minted_from": "review_lane"},
    {"subagent_id": "helper", "recommended_use": "Helps.", "route": {"kind": "api_model", "target_id": "openai/gpt-5.6-sol"}},
    {"subagent_id": "session-critic", "recommended_use": "Reads the repository.", "review_eligible": True,
     "route": {"kind": "agent_session", "target_id": "cursor=gpt-5.6-sol-xhigh"}},
    {"subagent_id": "paused", "recommended_use": "Switched off.", "review_eligible": True, "enabled": False,
     "route": {"kind": "api_model", "target_id": "google/gemini-3.8-flash"}},
    {"subagent_id": "bare-critic", "recommended_use": "Reads the work itself.", "review_eligible": True,
     "route": {"kind": "api_model", "target_id": "deepseek/deepseek-v4-pro"}, "effort": "low"},
]}


def test_review_pool_endpoint_reports_the_pool_in_catalog_order(monkeypatch, tmp_path):
    """``GET /api/review-pool`` (contract §1.4): package A's pool slots in catalog order,
    each joined with its row's stored facts, price and last run; a marked row that is
    switched off is excluded by name; the catalog switch does not empty the pool."""
    from ouroboros.configured_subagents import MAX_CONFIGURED_SUBAGENTS

    settings_mod = _pool_world(monkeypatch, tmp_path)
    body = settings_mod.review_pool_payload({"OUROBOROS_SUBAGENTS": json.dumps(_POOL_CATALOG)})

    assert body["limits"] == {"rows": MAX_CONFIGURED_SUBAGENTS}
    assert body["catalog"] == {"present": True, "enabled": False, "rows": 5, "eligible": 4}
    assert [row["subagent_id"] for row in body["pool"]] == ["api-critic", "session-critic", "bare-critic"]
    api, session, bare = body["pool"]
    assert api["route"] == {"kind": "api_model", "target_id": "openai/gpt-5.6-luna", "credential_profile_id": ""}
    assert (api["effort"], api["effort_source"], api["delivery"], api["minted_from"]) == ("high", "auto", "packet", "review_lane")
    assert api["cost"] == {"usd_per_review": 0.12, "basis": "route_tariff"}
    assert api["last_execution"]["record_id"] == "rec-1" and api["handle"]
    assert (session["effort"], session["effort_source"], session["delivery"], session["access"]) == (
        "xhigh", "model_name", "session", "full")
    assert session["cost"] == {"usd_per_review": None, "basis": "subscription_seat"}
    assert session["last_execution"] is None and session["minted_from"] == ""
    assert (bare["effort"], bare["effort_source"], bare["delivery"]) == ("low", "pin", "native")
    assert all(row["review_eligible"] is True and row["enabled"] is True for row in body["pool"])
    assert body["excluded"] == [{"subagent_id": "paused", "reason": "row_disabled"}]
    assert body["row_costs"]["helper"] == {"usd_per_review": None, "basis": "unknown"}
    assert body["config_error"] == "" and body["migration"] is None


def test_review_pool_endpoint_lists_catalog_rows_only_when_the_main_model_reviews_alone(monkeypatch, tmp_path):
    """An empty pool reviews on the Main seat, which is no catalog row: ``GET /api/review-pool``
    keeps its frozen shape and lists none (no invented row, no credentials fact about it, no
    error), while the same catalog with one mark lists exactly that row."""
    settings_mod = _pool_world(monkeypatch, tmp_path)
    for key in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    helper = {"subagent_id": "helper", "recommended_use": "Helps.",
              "route": {"kind": "api_model", "target_id": "openai/gpt-5.6-luna"}}

    empty = settings_mod.review_pool_payload({"OUROBOROS_SUBAGENTS": json.dumps({"enabled": True, "items": [helper]})})
    assert (empty["pool"], empty["excluded"], empty["pool_without_credentials"], empty["config_error"]) == ([], [], [], "")
    assert empty["catalog"] == {"present": True, "enabled": True, "rows": 1, "eligible": 0}

    marked = settings_mod.review_pool_payload(
        {"OUROBOROS_SUBAGENTS": json.dumps({"enabled": True, "items": [{**helper, "review_eligible": True}]})})
    assert [row["subagent_id"] for row in marked["pool"]] == ["helper"] and marked["pool_without_credentials"] == ["helper"]


def test_review_pool_endpoint_types_a_bad_catalog_and_names_the_migration_snapshot(monkeypatch, tmp_path):
    """A catalog package A cannot read is a typed ``config_error`` with an empty pool,
    never a 500; the newest lanes-to-pool record (package C) names its snapshot."""
    import asyncio

    records = {
        "older": {"ts": "20261001T000000Z", "snapshot": "state/review_migrations/20261001T000000Z-slots-to-pool.json",
                  "reported": "2026-10-01T00:00:05Z"},
        "newer": {"ts": "20261007T214000Z", "snapshot": "state/review_migrations/20261007T214000Z-slots-to-pool.json",
                  "reported": None},
    }
    settings_mod = _pool_world(monkeypatch, tmp_path, records=records)
    unreadable = {**_POOL_CATALOG, "items": [{**_POOL_CATALOG["items"][0], "delivery": "x"}, *_POOL_CATALOG["items"][1:]]}
    monkeypatch.setenv("OUROBOROS_SUBAGENTS", json.dumps(unreadable))
    response = asyncio.run(settings_mod.api_review_pool(None))

    assert response.status_code == 200
    body = json.loads(response.body)
    expected = review_pool_state(json.dumps(unreadable))["error"]
    assert expected and "delivery" in expected and body["config_error"] == expected
    assert body["pool"] == [] and body["excluded"] == [] and body["row_costs"] == {}
    assert body["catalog"]["eligible"] == 4
    # Records without their snapshot files decide no document: the newest is reported as history.
    assert body["migration"] == {"snapshot": records["newer"]["snapshot"], "reported": False,
                                 "trigger": "", "outcome": "", "error": "", "source": "history"}


# --- the migration outcome and the credential fact in the payload (VD3-06, VD3-08) ----------


@pytest.fixture
def pool_root(tmp_path, monkeypatch):
    """A data root with supervisor state bound: the receipts' home (``persist_receipts`` writes
    the snapshot and the ``state.json`` record there, as the saving process does)."""
    from ouroboros import config as cfg
    from ouroboros import review_pool_migration as rpm
    from ouroboros import server_maintenance
    from supervisor import state

    state.init(tmp_path)
    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    (tmp_path / "locks").mkdir(parents=True, exist_ok=True)
    state.save_state({})
    monkeypatch.setattr(server_maintenance, "DATA_DIR", tmp_path)
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)
    rpm._MIGRATIONS_SEEN.clear()
    yield tmp_path
    rpm._MIGRATIONS_SEEN.clear()


_AUTHORED_LANES = json.dumps({"triad": [{"slot_id": "t1", "route": {"kind": "api_chat", "target_id": "openai/gpt-5.6-luna"}}],
                              "scope": [{"slot_id": "s1", "route": {"kind": "api_chat", "target_id": "openai/gpt-5.6-luna"}}]})
_BROKEN_LANES = json.dumps({"triad": [{"model": "openai/gpt-5.6-luna"}]})  # no slot_id/route: the strict parser refuses


def _served(settings_mod, document):
    """What ``GET /api/review-pool`` shows for ``document`` once the saving process wrote the receipts."""
    from ouroboros import config as cfg
    from ouroboros import review_pool_receipts, server_maintenance

    from ouroboros.review_pool_migration import apply_at_read_seam

    loaded = cfg.normalize_settings_raw(dict(document))
    apply_at_read_seam(loaded, merged=True)  # the loader's second stage: a never-configured document's factory
    review_pool_receipts.persist_receipts(server_maintenance.DATA_DIR)
    return loaded, settings_mod.review_pool_payload(loaded)


def test_review_pool_payload_carries_the_migration_outcome_that_decides_the_document(pool_root, monkeypatch):
    """VD3-06: ``migration`` is the full receipt — ``{snapshot, reported, trigger, outcome, error,
    source}`` — for the document the payload shows: authored lanes converted (source ``document``),
    a never-configured document's factory rows (``factory``)."""
    from ouroboros import reviewer_slot_config
    from ouroboros.gateway import settings as settings_mod

    monkeypatch.setattr(reviewer_slot_config, "reviewer_slot_last_executions", lambda: {})
    monkeypatch.setattr(settings_mod, "_review_pool_costs", lambda items: {})

    loaded, body = _served(settings_mod, {"OUROBOROS_REVIEWER_SLOTS": _AUTHORED_LANES, "OPENROUTER_API_KEY": "present"})
    (snapshot,) = sorted((pool_root / "state" / "review_migrations").glob("*-slots-to-pool.json"))
    assert body["config_error"] == "" and [row["subagent_id"] for row in body["pool"]] == ["review-1", "review-2"]
    assert body["migration"] == {"snapshot": f"state/review_migrations/{snapshot.name}", "reported": False,
                                 "trigger": "lanes_key", "outcome": "converted", "error": "", "source": "document"}

    _loaded, factory = _served(settings_mod, {"OPENROUTER_API_KEY": "present"})
    assert len(factory["pool"]) == 3
    assert (factory["migration"]["trigger"], factory["migration"]["outcome"], factory["migration"]["source"]) == (
        "never_configured", "factory", "document")
    assert factory["migration"]["snapshot"] != body["migration"]["snapshot"], "each document its own receipt"


def test_review_pool_payload_names_the_reason_a_broken_lanes_key_was_retained(pool_root, monkeypatch):
    """VD3-06: a lane value the migration refused stays in the document (no partial migration)
    and the payload says WHY — ``outcome: error`` with the reason and ``source: error`` — while
    the catalog, untouched, still serves whatever pool it had (none here)."""
    from ouroboros import reviewer_slot_config
    from ouroboros.gateway import settings as settings_mod

    monkeypatch.setattr(reviewer_slot_config, "reviewer_slot_last_executions", lambda: {})
    monkeypatch.setattr(settings_mod, "_review_pool_costs", lambda items: {})

    loaded, body = _served(settings_mod, {"OUROBOROS_REVIEWER_SLOTS": _BROKEN_LANES, "OPENROUTER_API_KEY": "present"})
    assert loaded["OUROBOROS_REVIEWER_SLOTS"] == _BROKEN_LANES, "retained for the owner's catalog save"
    (snapshot,) = sorted((pool_root / "state" / "review_migrations").glob("*-slots-to-pool.json"))
    migration = body["migration"]
    assert (migration["snapshot"], migration["reported"]) == (f"state/review_migrations/{snapshot.name}", False)
    assert (migration["trigger"], migration["outcome"], migration["source"]) == ("lanes_key", "error", "error")
    assert migration["error"].startswith("OUROBOROS_REVIEWER_SLOTS: ") and "unknown keys" in migration["error"]
    assert body["pool"] == [] and body["config_error"] == ""


@pytest.mark.parametrize("refused", [False, True], ids=["converted_control", "retained_lanes_error"])
def test_the_live_handler_judges_the_receipt_by_the_document_on_disk_not_the_process_projection(pool_root, monkeypatch,
                                                                                               refused):
    """VD3-06, the real path: the server reads the document, the boot receipts it, then
    ``config.apply_settings_to_env`` projects the LIVE settings keys into the process environment
    and ``GET /api/review-pool`` is served from the settings the pool runs from (``runtime_catalog_settings``).
    A lane value a refused migration retained lives in the document, not in the projection — so judged against
    the projection the current ``error`` receipt read as ``history`` and the Settings note hid it.
    The handler judges the receipt against the document on disk, the same view the direct payload
    of the loaded document gives; the retained lanes never enter the runtime configuration."""
    import asyncio
    import os

    from ouroboros import config as cfg
    from ouroboros import server_maintenance
    from ouroboros.gateway import settings as settings_mod
    from tests.test_review_pool_migration import N1_DOC, _served_from_disk

    monkeypatch.setattr(settings_mod, "_review_pool_costs", lambda items: {})
    monkeypatch.delenv("OUROBOROS_REVIEWER_SLOTS", raising=False)
    loaded = _served_from_disk(pool_root, monkeypatch, {"OUROBOROS_REVIEWER_SLOTS": _BROKEN_LANES} if refused
                               else dict(N1_DOC))
    server_maintenance._startup_review_pool_notice(loaded)  # the boot's receipt (no owner chat: it waits, unreported)
    cfg.apply_settings_to_env(loaded)  # the server's projection the handler reads
    assert ("OUROBOROS_REVIEWER_SLOTS" in loaded) is refused and "OUROBOROS_REVIEWER_SLOTS" not in os.environ

    response = asyncio.run(settings_mod.api_review_pool(None))
    assert response.status_code == 200
    served = json.loads(response.body)["migration"]
    assert served == settings_mod.review_pool_payload(loaded)["migration"], "the handler and the document view agree"
    assert (served["source"], served["outcome"]) == (("error", "error") if refused else ("document", "factory"))
    assert (served["error"].startswith("OUROBOROS_REVIEWER_SLOTS: ")) is refused and not served["reported"]


def test_review_pool_payload_states_which_pool_rows_have_no_credentials(monkeypatch, tmp_path):
    """VD3-08: ``pool_without_credentials`` lists every pool row whose model this install holds
    no credentials for — all of them is the loud fact the Settings note needs; a subscription
    seat logs in itself and is never listed. The pool (the pinning) is unchanged either way."""
    settings_mod = _pool_world(monkeypatch, tmp_path)
    for key in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    catalog = json.dumps(_POOL_CATALOG)

    bare = settings_mod.review_pool_payload({"OUROBOROS_SUBAGENTS": catalog})
    assert [row["subagent_id"] for row in bare["pool"]] == ["api-critic", "session-critic", "bare-critic"]
    assert bare["pool_without_credentials"] == ["api-critic", "bare-critic"]

    funded = settings_mod.review_pool_payload({"OUROBOROS_SUBAGENTS": catalog, "OPENROUTER_API_KEY": "present"})
    assert [row["subagent_id"] for row in funded["pool"]] == [row["subagent_id"] for row in bare["pool"]]
    assert funded["pool_without_credentials"] == []

    unreadable = {**_POOL_CATALOG, "items": [{**_POOL_CATALOG["items"][0], "delivery": "x"}, *_POOL_CATALOG["items"][1:]]}
    broken = settings_mod.review_pool_payload({"OUROBOROS_SUBAGENTS": json.dumps(unreadable)})
    assert broken["config_error"] and broken["pool_without_credentials"] == []


def test_review_pool_endpoint_reads_the_saved_catalog_and_says_unknown_for_an_unreadable_one(tmp_path, monkeypatch):
    """The server's projection carries no catalog, so ``GET /api/review-pool`` reads the saved document; one it
    cannot read is a typed ``config_error`` with no pool, never the defaults' factory rows or the Main seat."""
    from ouroboros import config as cfg

    settings_mod = _pool_world(monkeypatch, tmp_path)
    path = tmp_path / "settings.json"
    monkeypatch.setattr(cfg, "SETTINGS_PATH", path)
    monkeypatch.delenv("OUROBOROS_SUBAGENTS", raising=False)
    path.write_text(json.dumps({"OUROBOROS_SUBAGENTS": json.dumps(_POOL_CATALOG)}), encoding="utf-8")
    cfg.apply_settings_to_env(cfg.load_settings())
    assert "OUROBOROS_SUBAGENTS" not in os.environ

    body = settings_mod.review_pool_payload()
    assert [row["subagent_id"] for row in body["pool"]] == ["api-critic", "session-critic", "bare-critic"]
    assert body["config_error"] == "" and body["catalog"]["rows"] == 5
    path.write_text("{broken", encoding="utf-8")
    unknown = settings_mod.review_pool_payload()
    assert unknown["pool"] == [] and unknown["config_error"].startswith("OUROBOROS_SUBAGENTS is unknown: ")


def test_generic_settings_save_projects_model_role_objects_as_json(
        monkeypatch, isolated_settings,
):
    from ouroboros import config as cfg
    from ouroboros.gateway import settings as settings_mod

    app = _settings_app(monkeypatch, isolated_settings)
    monkeypatch.setattr(settings_mod, "_apply_settings_to_env", cfg.apply_settings_to_env)
    response = TestClient(app).post("/api/settings", json={
        "OUROBOROS_MODEL_ACCOUNTS": {"main": "", "fallback": ["work", ""]},
        "OUROBOROS_MODEL_CONTEXT_WINDOWS": {"main": 131072, "fallback": [0, 65536]},
    })

    assert response.status_code == 200, response.text
    stored = json.loads(isolated_settings.read_text(encoding="utf-8"))
    assert json.loads(stored["OUROBOROS_MODEL_ACCOUNTS"]) == {
        "fallback": ["work", ""], "main": "",
    }
    assert json.loads(os.environ["OUROBOROS_MODEL_ACCOUNTS"])["main"] == ""
    assert json.loads(os.environ["OUROBOROS_MODEL_CONTEXT_WINDOWS"])["main"] == 131072


def test_generic_settings_save_rejects_malformed_available_subagents_without_write(
    monkeypatch, isolated_settings,
):
    from ouroboros.configured_subagents import SUBAGENTS_SETTING

    app = _settings_app(monkeypatch, isolated_settings)
    response = TestClient(app).post("/api/settings", json={SUBAGENTS_SETTING: {
        "enabled": True,
        "items": [{
            "subagent_id": "bad",
            "name": "Bad",
            "recommended_use": "Bad",
            "route": {"kind": "api_model", "target_id": "x", "extra": True},
        }],
    }})

    assert response.status_code == 400, response.text
    assert response.json()["saved"] is False
    assert not isolated_settings.exists()


def test_settings_get_reads_a_legacy_actor_through_the_seam_without_materializing_it(
    monkeypatch, isolated_settings, _clean_subagent_env,
):
    """A legacy single-harness document reads as the catalog the migration seeds (its session row first)."""
    from ouroboros.gateway import settings as settings_mod

    # Other endpoint tests exercise server.py's legacy compatibility wrapper,
    # which intentionally rebinds this gateway module in-process; the GET reads
    # through the real settings_read_view, which that wrapper never rebinds.
    original = {
        "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full",
        "OUROBOROS_SUBAGENT_HARNESS": "codex=gpt-5.6-sol:high",
        "OUROBOROS_SUBAGENT_PROFILE": "owner-profile",
    }
    isolated_settings.write_text(json.dumps(original), encoding="utf-8")
    monkeypatch.setattr(settings_mod, "apply_runtime_provider_defaults", lambda s: (s, False, []))
    app = Starlette(routes=[
        Route("/api/settings", endpoint=settings_mod.api_settings_get, methods=["GET"]),
    ])
    app.state.drive_root = isolated_settings.parent
    app.state.repo_dir = isolated_settings.parent
    response = TestClient(app).get("/api/settings")

    assert response.status_code == 200, response.text
    projection = response.json()["_meta"]["available_subagents"]
    items = projection["candidate"]["items"]
    assert projection["source"] == "configured" and [r["minted_from"] for r in items if r.get("review_eligible")] == ["factory_default"] * 3
    assert items[0]["route"]["credential_profile_id"] == "owner-profile" and not items[0].get("review_eligible")
    assert json.loads(isolated_settings.read_text(encoding="utf-8")) == original


def test_settings_get_reads_the_factory_reviewers_in_place_of_an_unsaved_api_candidate(
    monkeypatch, isolated_settings, _clean_subagent_env,
):
    from ouroboros.gateway import settings as settings_mod
    from ouroboros.server_runtime import apply_runtime_provider_defaults

    monkeypatch.setattr(
        settings_mod, "apply_runtime_provider_defaults", apply_runtime_provider_defaults,
    )
    original = {
        "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full",
        "OPENROUTER_API_KEY": "configured",
        "OUROBOROS_MODEL": "openai/gpt-5.6-sol",
        "OUROBOROS_MODEL_LIGHT": "openai/gpt-5.6-luna",
        "OUROBOROS_SUBAGENTS": "",
        "OUROBOROS_SUBAGENT_HARNESS": "",
    }
    isolated_settings.write_text(json.dumps(original), encoding="utf-8")
    app = Starlette(routes=[
        Route("/api/settings", endpoint=settings_mod.api_settings_get, methods=["GET"]),
    ])
    app.state.drive_root = isolated_settings.parent
    app.state.repo_dir = isolated_settings.parent

    response = TestClient(app).get("/api/settings")

    assert response.status_code == 200, response.text
    projection = response.json()["_meta"]["available_subagents"]
    assert projection["source"] == "configured"
    # The never-configured catalog: the wizard's Auto helpers on Main, the distinct Light and the
    # router's helpers, then the factory reviewers — the unsaved API candidate never stands in for it.
    items = projection["candidate"]["items"]
    assert [row["route"]["target_id"] for row in items] == [
        "openai/gpt-5.6-sol", "openai/gpt-5.6-luna", *ROUTER_HELPERS, *OPENROUTER_REVIEW_DEFAULTS["triad"]]
    assert [bool(row.get("review_eligible")) for row in items] == [False] * 5 + [True] * 3
    assert json.loads(isolated_settings.read_text(encoding="utf-8")) == original


def test_a_malformed_body_says_saved_false(monkeypatch, isolated_settings):
    app = _settings_app(monkeypatch, isolated_settings)
    resp = TestClient(app).post("/api/settings", json=["not", "an", "object"])

    assert resp.status_code == 400, resp.text
    assert resp.json()["saved"] is False, resp.text


# The FOUR single-decision owner endpoints — membership is "calls
# `_owner_update_settings`" (directly, or through `_owner_write_settings`), not
# "wears the decorator". Each entry is the route, the handler name and a payload
# its own validation accepts.
_OWNER_SETTINGS_WRITERS = [
    ("/api/owner/runtime-mode", "api_owner_runtime_mode", {"mode": "pro"}),
    ("/api/owner/auto-grant", "api_owner_auto_grant", {"enabled": False}),
    ("/api/owner/context-mode", "api_owner_context_mode", {"mode": "low"}),
    ("/api/owner/safety-mode", "api_owner_safety_mode", {"mode": "light"}),
]


def _owner_app(handler_name, route, isolated_settings):
    from ouroboros.gateway import settings as settings_mod
    if handler_name == "api_owner_safety_mode":
        from ouroboros.gateway import safety_settings as settings_mod

    app = Starlette(routes=[
        Route(route, endpoint=getattr(settings_mod, handler_name), methods=["POST"])])
    app.state.drive_root = isolated_settings.parent
    return app


@pytest.mark.parametrize("route,handler_name,payload", chosen_rows(_OWNER_SETTINGS_WRITERS, 0, 1, 3))
def test_owner_endpoints_map_a_contended_lock_to_a_typed_refusal(monkeypatch, isolated_settings,
                                                                 route, handler_name, payload):
    """Every single-decision owner endpoint shares the seam, and none of them had
    a handler at all: the refusal reached Starlette as an opaque 500 that said
    nothing about whether the file changed. Parametrised over ALL FIVE, so the
    guard cannot quietly go missing from four of them."""
    from ouroboros.gateway import settings as settings_mod

    monkeypatch.setattr(settings_mod, "_has_running_agent_tasks", lambda: False, raising=False)
    app = _owner_app(handler_name, route, isolated_settings)

    with _foreign_lock(isolated_settings):
        resp = TestClient(app).post(route, json=payload)

    assert resp.status_code == 503, resp.text
    assert resp.json()["code"] == "settings_locked"
    assert resp.json()["saved"] is False
    assert not isolated_settings.exists()


@pytest.mark.parametrize("route,handler_name,_payload", _OWNER_SETTINGS_WRITERS)
def test_owner_endpoint_validation_refusals_say_saved_false(monkeypatch, isolated_settings,
                                                            route, handler_name, _payload):
    """The same field on the same endpoints' PRE-commit validation path."""
    app = _owner_app(handler_name, route, isolated_settings)
    resp = TestClient(app).post(route, json={"mode": "?", "enabled": "?", "floor": "?"})

    assert resp.status_code == 400, resp.text
    assert resp.json()["saved"] is False, resp.text
    assert not isolated_settings.exists()


_KEPT = {"OPENROUTER_API_KEY": "sk-or-kept-synthetic", "CUSTOM_SERVICE_TOKEN": "kept-synthetic"}
_DAMAGED = {"undecodable": json.dumps(_KEPT).encode()[:-1],  # a hand edit that lost its closing brace
            "not_an_object": json.dumps(list(_KEPT)).encode(), "unreadable": json.dumps(_KEPT).encode()}


@pytest.mark.parametrize("damage", sorted(_DAMAGED))
def test_a_present_document_the_seam_cannot_read_is_refused_never_written_as_new(monkeypatch, isolated_settings,
                                                                                damage):
    """Only an ABSENT document is new. A present one that does not read as an object (cut short, another
    JSON type, an open the OS refuses) read as ``{}``, and the generic save, an owner decision and an
    incidental writer then wrote their own fields over it, deleting every key the owner had saved."""
    from ouroboros.gateway import owner_settings
    from ouroboros.gateway import settings as settings_mod
    from ouroboros.gateway.owner_settings import _owner_update_settings, fields_on_saved_document

    isolated_settings.write_bytes(_DAMAGED[damage])
    before, real_open = isolated_settings.read_bytes(), pathlib.Path.open
    if damage == "unreadable":  # injected: chmod is not a refusal on every platform

        def refused(path, *args, **kwargs):
            if path == isolated_settings:
                raise PermissionError(13, "injected: settings unreadable")
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr(pathlib.Path, "open", refused)
    monkeypatch.setattr(settings_mod, "_has_running_agent_tasks", lambda: False, raising=False)
    generic = TestClient(_settings_app(monkeypatch, isolated_settings)).post("/api/settings", json={"TOTAL_BUDGET": "25"})
    decision = TestClient(_owner_app("api_owner_auto_grant", "/api/owner/auto-grant", isolated_settings)).post(
        "/api/owner/auto-grant", json={"enabled": False})
    for response in (generic, decision):
        assert response.status_code == 409, response.text
        assert response.json()["code"] == "settings_unreadable" and response.json()["saved"] is False
    with pytest.raises(owner_settings.SettingsDocumentUnreadable):
        _owner_update_settings(fields_on_saved_document({"OUROBOROS_TOOL_TIMEOUT_SEC": 77}))
    monkeypatch.setattr(pathlib.Path, "open", real_open)
    assert isolated_settings.read_bytes() == before, "an unreadable document kept its exact bytes"
    # The owner repairs it: a readable document keeps every saved key beside the incidental field...
    isolated_settings.write_text(json.dumps(_KEPT), encoding="utf-8")
    _owner_update_settings(fields_on_saved_document({"OUROBOROS_TOOL_TIMEOUT_SEC": 77}))
    assert json.loads(isolated_settings.read_text(encoding="utf-8")) == {**_KEPT, "OUROBOROS_TOOL_TIMEOUT_SEC": 77}
    # ...and an absent one is a first setup the generic save creates.
    isolated_settings.unlink()
    created = TestClient(_settings_app(monkeypatch, isolated_settings)).post("/api/settings", json={"TOTAL_BUDGET": "25"})
    assert created.status_code == 200, created.text
    assert json.loads(isolated_settings.read_text(encoding="utf-8"))["TOTAL_BUDGET"] == 25.0


def test_a_transient_preimage_read_failure_does_not_drop_a_saved_choice(monkeypatch, isolated_settings):
    from ouroboros.gateway.owner_settings import (
        SettingsDocumentUnreadable, _owner_update_settings, fields_on_saved_document,
    )

    original = b'{\n  "OUROBOROS_MAX_WORKERS": 7,\n  "OUROBOROS_TOOL_TIMEOUT_SEC": 90\n}\n'
    isolated_settings.write_bytes(original)
    edit = fields_on_saved_document({"OUROBOROS_TOOL_TIMEOUT_SEC": 77})
    real_open = pathlib.Path.open
    reads = 0

    def flaky_open(path, mode="r", *args, **kwargs):
        nonlocal reads
        if path == isolated_settings and mode == "rb":
            reads += 1
            if reads == 2:  # the locked read worked (its raw bytes also give the saved spellings)
                raise OSError("injected: temporary settings I/O failure")
        return real_open(path, mode, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(pathlib.Path, "open", flaky_open)
        with pytest.raises(SettingsDocumentUnreadable, match="nothing was saved"):
            _owner_update_settings(edit)
    assert reads == 2 and isolated_settings.read_bytes() == original
    _owner_update_settings(edit)
    saved = json.loads(isolated_settings.read_bytes())
    assert (saved["OUROBOROS_MAX_WORKERS"], saved["OUROBOROS_TOOL_TIMEOUT_SEC"]) == (7, 77)


def test_the_capability_ack_is_not_a_settings_writer(monkeypatch, isolated_settings, tmp_path):
    """FINDING 3, decided the smaller way. `api_acknowledge_capability` wore
    `owner_write_guard` but never calls `_owner_write_settings`: it writes its own
    route-fingerprinted evidence file. The decorator translated exceptions that
    cannot be raised while implying the endpoint was lock-guarded — under a
    genuinely held lock the five writers above refuse 503 and this one records
    its acknowledgement and answers 200, which is CORRECT and now unclaimed.

    Widening the settings lock to cover an unrelated ledger would have made the
    decorator true at the price of coupling a capability ack to whether some
    settings save is in flight. The decorator went instead; this test pins both
    halves so the count of guarded settings writers stays five."""
    from ouroboros.gateway import settings as settings_mod

    assert not hasattr(settings_mod.api_acknowledge_capability, "__wrapped__"), (
        "the capability ack is wearing owner_write_guard again; it writes no settings"
    )

    app = Starlette(routes=[Route("/api/owner/capability-ack",
                                  endpoint=settings_mod.api_acknowledge_capability,
                                  methods=["POST"])])
    app.state.drive_root = tmp_path / "drive"
    with _foreign_lock(isolated_settings):
        resp = TestClient(app).post("/api/owner/capability-ack", json={
            "provider": "openai", "model": "gpt-5.6-luna", "window_tokens": 1_000_000})

    assert resp.status_code == 200, resp.text
    assert resp.json()["ok"] is True
    assert resp.json()["ack"]["window_tokens"] == 1_000_000
    assert not isolated_settings.exists(), "a capability ack touched settings.json"


def test_the_environment_cannot_author_an_install_time_fact_through_a_generic_save(
        monkeypatch, isolated_settings):
    """FINDING 1 at the generic endpoint. The merge skip-list blocks the request
    BODY, so the reviewer's probe never sent one: it put the preset marker in the
    ENVIRONMENT. `load_settings` overlaid it, the save carried it through, and an
    environment-only marker landed on disk as a durable install-time fact."""
    from ouroboros import config as cfg

    monkeypatch.setenv("OUROBOROS_SUBSCRIPTION_PRESET_VERSION", "1")
    monkeypatch.setenv("OUROBOROS_ONBOARDING_COMPLETED_AT", "2020-01-01T00:00:00Z")
    assert cfg.load_settings()["OUROBOROS_SUBSCRIPTION_PRESET_VERSION"] == "", (
        "the loader read an install-time fact out of the environment")

    app = _settings_app(monkeypatch, isolated_settings)
    resp = TestClient(app).post("/api/settings", json={"TOTAL_BUDGET": "25"})

    assert resp.status_code == 200, resp.text
    saved = json.loads(isolated_settings.read_text(encoding="utf-8"))
    assert not saved.get("OUROBOROS_SUBSCRIPTION_PRESET_VERSION")
    assert not saved.get("OUROBOROS_ONBOARDING_COMPLETED_AT")


def test_install_time_facts_are_never_projected_back_into_the_environment(monkeypatch,
                                                                          isolated_settings):
    """The other direction of the same set: exported, they would be read back by
    the next process that loads settings from a bare environment."""
    from ouroboros import config as cfg

    for key in cfg.ENDPOINT_AUTHORED_SETTINGS:
        monkeypatch.delenv(key, raising=False)
        assert key not in cfg.settings_env_keys()

    cfg.apply_settings_to_env({
        "OUROBOROS_SUBSCRIPTION_PRESET_VERSION": "1",
        "OUROBOROS_ONBOARDING_COMPLETED_AT": "2026-08-09T00:00:00Z",
    })

    for key in cfg.ENDPOINT_AUTHORED_SETTINGS:
        assert key not in os.environ, f"{key} was projected into the environment"


def test_a_lock_held_read_does_not_wait_for_the_lock_it_holds(isolated_settings, monkeypatch):
    """FINDING 5, at the config seam: ``load_settings`` takes the lock, so a
    precondition running INSIDE it must use the lock-held read or spend the full
    2s timeout re-taking a lock it already owns. The lock is asked, not the clock:
    this read also saves an older document's conversion, seconds on a busy disk."""
    from ouroboros import config as cfg

    isolated_settings.write_text(json.dumps({"TOTAL_BUDGET": 42.0}), encoding="utf-8")
    with _foreign_lock(isolated_settings):
        monkeypatch.setattr(cfg, "_acquire_settings_lock",
                            lambda *_a, **_k: pytest.fail("the lock-held read asked for the lock it holds"))
        settings = cfg.load_settings_lock_held()

    assert settings["TOTAL_BUDGET"] == 42.0


def test_settings_save_body_runs_off_the_event_loop():
    """The save body is synchronous work — validation, the disk write, env
    projection, hot-reload side effects, and (when review keys changed)
    NETWORK evidence fetches for the warning surface. On the event loop it
    froze every other request and WebSocket for the whole save."""
    import ast
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "ouroboros" / "gateway" / "settings.py"
    ).read_text(encoding="utf-8")
    endpoint_text = writer_seam_text = ""
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "api_settings_post":
            endpoint_text = ast.unparse(node)
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "_run_settings_writer":
            writer_seam_text = ast.unparse(node)
    # The endpoint hands its body to the ONE writer seam, and that seam is
    # what runs it off the loop (and maps the bounded document lock's typed
    # refusal to 503 settings_busy for every writer).
    assert "_run_settings_writer(_api_settings_post_sync, request, body)" in endpoint_text
    assert "asyncio.to_thread(fn, context, body)" in writer_seam_text
    assert "SettingsDocumentBusy" in writer_seam_text

    # Worker threads do not inherit the event loop's free serialization: a
    # writer interleaving read-merge-write with another would silently drop
    # keys. EVERY settings.py writer holds the seam-wide document lock — the
    # generic save's threaded body and all five single-decision endpoints.
    sync_text = ""
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.FunctionDef) and node.name == "_api_settings_post_sync":
            sync_text = ast.unparse(node)
    assert "settings_document_mutation" in sync_text
    # Named per writer, not a substring count: a seventh writer added without
    # the lock must FAIL this pin, and a refactor must not satisfy it by
    # accident.
    writers = {
        "_api_settings_post_sync",
        "_api_owner_runtime_mode_sync",
        "_api_owner_auto_grant_sync",
        "_api_owner_context_mode_sync",
    }
    # The loop must NEVER hold the document lock: every async settings writer
    # delegates its locked body to a worker thread.
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.AsyncFunctionDef) and node.name in {
            "api_owner_runtime_mode", "api_owner_auto_grant", "api_owner_context_mode",
        }:
            # Off the loop through the ONE writer seam (itself pinned above to
            # asyncio.to_thread + the typed busy mapping), never inline.
            assert "_run_settings_writer(" in ast.unparse(node), (
                f"{node.name} must run its locked body off the event loop"
            )
    seen = {}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in writers:
            seen[node.name] = ast.unparse(node)
    assert set(seen) == writers, f"missing writer functions: {writers - set(seen)}"
    for name, text in seen.items():
        assert "settings_document_mutation" in text, (
            f"{name} must hold the document lock across its read-merge-write"
        )
    # The onboarding transaction lives in its own module and holds the lock
    # from its write through env projection and hot-reload (a fingerprint
    # precondition refuses ITS stale merge, not a later writer's).
    onboarding_src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "ouroboros" / "gateway" / "onboarding.py"
    ).read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(onboarding_src)):
        if not isinstance(node, ast.With):
            continue
        header = "".join(ast.unparse(item.context_expr) for item in node.items)
        if "settings_document_mutation" not in header:
            continue
        locked_body = "".join(ast.unparse(stmt) for stmt in node.body)
        assert "_owner_write_settings(" in locked_body, (
            "the onboarding write must sit inside the document lock"
        )
        assert "apply_settings_to_env(" in locked_body, (
            "the lock must cover the environment projection, not just the write"
        )
        break
    else:
        raise AssertionError("onboarding.py holds no settings_document_mutation block")
    # And the onboarding endpoint runs that locked body through the SAME bounded
    # writer seam as the settings.py writers (audit point 3): a bare
    # ``to_thread`` was the one settings write with no initiating-writer cap.
    for node in ast.walk(ast.parse(onboarding_src)):
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "api_onboarding_complete":
            text = ast.unparse(node)
            assert "_run_settings_writer(" in text and "to_thread(" not in text, (
                "api_onboarding_complete must persist through settings._run_settings_writer"
            )
            break
    else:
        raise AssertionError("onboarding.py defines no api_onboarding_complete")

    # And any FUTURE writer: every _owner_write_settings / _owner_update_settings
    # call site in this module must live inside one of the locked writers above.
    # The locked body itself is the one exemption — its caller
    # _api_settings_post_sync holds the lock for it.
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in writers or node.name == "_api_settings_post_locked":
                continue
            text = ast.unparse(node)
            if "_owner_write_settings(" in text or "_owner_update_settings(" in text:
                assert "settings_document_mutation" in text, (
                    f"new settings writer {node.name} does not hold the document lock"
                )


@pytest.fixture
def row_client(isolated_settings, monkeypatch):
    from ouroboros import config
    from ouroboros.gateway import settings, safety_settings
    from ouroboros.configured_subagents import normalize_configured_subagents

    for key in config.SETTINGS_DEFAULTS:
        monkeypatch.delenv(key, raising=False)
    catalog = {"enabled": True, "items": [
        {"subagent_id": "reviewer", "recommended_use": "Review.", "review_eligible": True,
         "route": {"kind": "api_model", "target_id": "openai/reviewer"}},
        {"subagent_id": "helper", "recommended_use": "Help.",
         "route": {"kind": "api_model", "target_id": "openai/helper"}},
    ]}
    isolated_settings.write_text(json.dumps({
        "OPENROUTER_API_KEY": "old-private-secret", "OUROBOROS_MODEL": "openai/main",
        "OUROBOROS_MODEL_LIGHT": "openai/light", "OUROBOROS_MODEL_SAFETY": "openai/checker",
        "TOTAL_BUDGET": 200, "OUROBOROS_SUBAGENTS": normalize_configured_subagents(catalog)[1],
        "MCP_SERVERS": [],
    }), encoding="utf-8")
    config.initialize_runtime_mode_baseline("pro")
    app = _settings_app(monkeypatch, isolated_settings)
    app.routes.extend([
        Route("/api/settings", settings.api_settings_get, methods=["GET"]),
        Route("/api/owner/safety-model", safety_settings.api_owner_safety_model, methods=["POST"]),
        Route("/api/owner/safety-rules", safety_settings.api_owner_safety_rules, methods=["POST"]),
    ])
    with TestClient(app) as client:
        yield client, isolated_settings, app


@pytest.mark.parametrize("off", [False, True], ids=["enabled", "disabled"])
def test_builtin_connection_edits_are_bound_to_the_shown_pair(row_client, off, monkeypatch):
    """Settings windows can share an identical mask while seeing different credentials and servers."""
    from ouroboros.gateway import models
    from ouroboros.llm import LLMClient

    client, path, app = row_client
    kind, keys = "openai-compatible", "OUROBOROS_CONNECTIONS"
    url, key = "OPENAI_COMPATIBLE_BASE_URL", "OPENAI_COMPATIBLE_API_KEY"
    initial = {url: "https://first.invalid/v1", key: "synthetic-old-shared-prefix-a"}
    app.routes.append(Route("/api/providers/test", models.api_provider_test, methods=["POST"]))
    discovered, probed = [], []

    def probe(self, model, *, settings):
        target = self._resolve_remote_target(model, settings=settings)
        probed.append((target["base_url"], target["api_key"]))
        return {"ok": True}

    monkeypatch.setattr(models, "_discover_provider_test_model",
                        lambda _, settings: discovered.append(settings[url]) or f"{kind}::fixture-model")
    monkeypatch.setattr(LLMClient, "probe_provider_readiness", probe)
    if off:
        initial[keys] = [{"kind": kind, "name": "default", "enabled": False}]
    response = client.post("/api/settings", json=initial)
    assert response.status_code == 200, response.text

    def connection(document):
        return next(item for item in document["_meta"]["connections"] if item["id"] == kind)

    first = client.get("/api/settings").json()
    with TestClient(app) as other:
        response = other.post("/api/settings", json={url: "https://second.invalid/v1", key: "synthetic-old-shared-prefix-b"})
        assert response.status_code == 200, response.text
    current = client.get("/api/settings").json()
    assert first[key] == current[key], "the differently bound credentials have the same visible mask"
    assert connection(first)["enabled"] is not off and connection(current)["enabled"] is not off
    assert (connection(first)["revision"] == connection(current)["revision"]) is off
    assert connection(first)["edit_revision"] != connection(current)["edit_revision"]
    assert "synthetic-old" not in json.dumps(connection(current))

    before = path.read_bytes()
    payload = {"provider_id": kind, "api_key_setting": key, "overrides": {key: "synthetic-draft"}}
    stale = client.post("/api/providers/test", json={**payload, "connection_edit": connection(first)["edit_revision"]})
    assert (stale.status_code, stale.json()["code"], discovered, probed) == (409, "settings_changed_elsewhere", [], [])
    current_revision = connection(current)["edit_revision"]
    wrong = client.post("/api/providers/test", json={**payload, "connection_edit": current_revision.replace(kind, "openai")})
    assert wrong.status_code == 400 and not discovered and not probed
    target_b = ("https://second.invalid/v1", "synthetic-old-shared-prefix-b")
    for overrides, expected in (({}, target_b), ({url: "https://draft.invalid/v1", key: "synthetic-draft"},
                                                ("https://draft.invalid/v1", "synthetic-draft"))):
        tested = client.post("/api/providers/test", json={**payload, "connection_edit": current_revision, "overrides": overrides})
        assert tested.status_code == 200 and tested.json()["ok"] is True, tested.text
        assert probed[-1] == expected
    # An earlier client still uses the historical, unconditioned compatible pair resolution.
    legacy = client.post("/api/providers/test", json={"provider_id": kind, "overrides": {}})
    assert legacy.status_code == 200 and legacy.json()["ok"] is True, legacy.text
    assert probed[-1] == target_b
    assert path.read_bytes() == before
    for replacement in ("synthetic-wrong-connection", ""):
        refused = client.post("/api/settings", json={key: replacement,
            "if_unchanged": {"connection_edit": connection(first)["edit_revision"]}})
        assert (refused.status_code, refused.json()["code"], refused.json()["saved"]) == (409, "settings_changed_elsewhere", False)
        assert path.read_bytes() == before
    saved = client.post("/api/settings", json={key: "synthetic-intended-rotation",
        "if_unchanged": {"connection_edit": connection(current)["edit_revision"]}})
    assert saved.status_code == 200, saved.text
    document = json.loads(path.read_text(encoding="utf-8"))
    assert (document[url], document[key]) == ("https://second.invalid/v1", "synthetic-intended-rotation")


def test_switch_receipt_names_the_installed_binding_without_adopting_another_write(row_client):
    client, path, _ = row_client
    kind, keys, key = "openai-compatible", "OUROBOROS_CONNECTIONS", "OPENAI_COMPATIBLE_API_KEY"
    seed = client.post("/api/settings", json={"OPENAI_COMPATIBLE_BASE_URL": "https://fixture.invalid/v1", key: "synthetic-before-switch"})
    assert seed.status_code == 200, seed.text

    def revision(document):
        return next(row["edit_revision"] for row in document["_meta"]["connections"] if row["id"] == kind)

    shown = client.get("/api/settings").json()
    toggle = client.post("/api/settings", json={keys: [{"kind": kind, "name": "default", "enabled": False}],
        "if_unchanged": {keys: shown["_meta"]["tokens"][keys], "connection_edit": revision(shown)}})
    assert toggle.status_code == 200, toggle.text
    installed = toggle.json()["connection_edit"]
    assert installed != revision(shown) and installed == revision(client.get("/api/settings").json())
    body = {key: "synthetic-after-switch", "if_unchanged": {"connection_edit": installed}}
    saved = client.post("/api/settings", json=body)
    assert saved.status_code == 200, saved.text
    assert saved.json()["connection_edit"] == revision(client.get("/api/settings").json())
    before = path.read_bytes()
    assert client.post("/api/settings", json={**body, key: "synthetic-stale"}).status_code == 409
    assert path.read_bytes() == before
    later = client.post("/api/settings", json={key: "synthetic-without-condition"})
    assert later.status_code == 200 and "connection_edit" not in later.json()


def test_turn_on_checks_the_displayed_disabled_binding_under_the_settings_lock(row_client):
    client, path, app = row_client
    kind, keys = "openai-compatible", "OUROBOROS_CONNECTIONS"
    address = "OPENAI_COMPATIBLE_BASE_URL"
    seed = client.post("/api/settings", json={address: "https://old.invalid/v1",
        "OPENAI_COMPATIBLE_API_KEY": "synthetic-key", keys: [{"kind": kind, "name": "default", "enabled": False}]})
    assert seed.status_code == 200, seed.text

    def binding():
        meta = client.get("/api/settings").json()["_meta"]
        row = next(entry for entry in meta["connections"] if entry["id"] == kind)
        return row, {keys: meta["tokens"][keys], "connection_edit": row["edit_revision"]}

    first, condition = binding()
    assert first["enabled"] is False
    with TestClient(app) as other:
        moved = other.post("/api/settings", json={address: "https://new.invalid/v1",
                                                "OPENAI_COMPATIBLE_API_KEY": "synthetic-new-key"})
    assert moved.status_code == 200, moved.text
    current, latest = binding()
    assert current["enabled"] is False and condition[keys] == latest[keys]
    assert condition["connection_edit"] != latest["connection_edit"]
    before = path.read_bytes()
    refused = client.post("/api/settings", json={keys: [], "if_unchanged": condition})
    assert refused.status_code == 409 and refused.json()["code"] == "settings_changed_elsewhere"
    assert path.read_bytes() == before
    saved = client.post("/api/settings", json={keys: [], "if_unchanged": latest})
    assert saved.status_code == 200, saved.text
    assert binding()[0]["enabled"] is True


def test_editor_revision_binds_the_latent_legacy_pair_without_moving_dispatch(row_client):
    client, path, _ = row_client
    url = "OPENAI_COMPATIBLE_BASE_URL"
    initial = {url: "https://dedicated.invalid/v1", "OPENAI_COMPATIBLE_API_KEY": "synthetic-dedicated",
               "OPENAI_BASE_URL": "https://legacy.invalid/v1", "OPENAI_API_KEY": "synthetic-legacy-first"}
    response = client.post("/api/settings", json=initial)
    assert response.status_code == 200, response.text

    def compatible():
        return next(row for row in client.get("/api/settings").json()["_meta"]["connections"] if row["id"] == "openai-compatible")

    shown = compatible()
    response = client.post("/api/settings", json={"OPENAI_API_KEY": "synthetic-legacy-second"})
    assert response.status_code == 200, response.text
    current = compatible()
    assert shown["revision"] == current["revision"] and shown["edit_revision"] != current["edit_revision"]
    before = path.read_bytes()
    refused = client.post("/api/settings", json={url: "", "if_unchanged": {"connection_edit": shown["edit_revision"]}})
    assert refused.status_code == 409 and refused.json()["saved"] is False
    assert path.read_bytes() == before

    for change in ({"OPENAI_COMPATIBLE_API_KEY": "synthetic-active-second"}, {url: ""}, {url: initial[url]}):
        response = client.post("/api/settings", json=change)
        assert response.status_code == 200, response.text
        next_row = compatible()
        assert next_row["revision"] and next_row["revision"] not in (shown["revision"], current["revision"])
        current = next_row


@pytest.mark.parametrize("address", ["   ", " https://dedicated.invalid/v1 "])
def test_compatible_payer_tracks_the_legacy_launch_pair_only_without_a_saved_address(address):
    from ouroboros import provider_connections as pc
    from ouroboros.provider_models import compatible_endpoint

    document = {"OPENAI_COMPATIBLE_BASE_URL": address}
    launch = {"OPENAI_BASE_URL": "https://legacy.invalid/v1", "OPENAI_API_KEY": "synthetic-launch-key"}
    effective = {**launch, **document}
    _, endpoint = compatible_endpoint(lambda key: effective.get(key, "").strip())
    proof = pc.fast_payer(("openai-compatible::test-model", False), revisions={"openai-compatible": "1" * 32},
                          document=document, settings=effective, environ=launch)
    assert f"api:openai-compatible#{'1' * 32}" in proof
    launch_proof = [item for item in proof if item.startswith("proc:")]
    assert len(launch_proof) == (endpoint == launch["OPENAI_BASE_URL"])


def test_settings_tier_map_witness_distinguishes_launch_migration_and_empty_saved_map(row_client, monkeypatch):
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers, PROCESSING_PREFERENCE_KEY as legacy

    client, path, _ = row_client
    original = json.loads(path.read_text(encoding="utf-8"))
    launch = {"main": "standard"}
    monkeypatch.setenv(tiers, json.dumps(launch))
    for extra, saved in (({}, False), ({legacy: "fast", tiers: launch}, False), ({tiers: launch}, True), ({tiers: {}}, True)):
        path.write_text(json.dumps({**original, **extra}), encoding="utf-8")
        response = client.get("/api/settings")
        assert response.status_code == 200, response.text
        shown = response.json()
        assert (shown["_meta"].get("role_tiers_saved") is True) == saved
        if legacy not in extra:
            assert json.loads(shown[tiers]) == extra.get(tiers, launch)
        else:
            assert json.loads(shown[tiers])["safety"] == "fast" and "retained_tier" not in shown["_meta"]


def test_settings_refuses_changed_launch_input_hidden_by_the_current_tier_fill(row_client, monkeypatch):
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers, PROCESSING_PREFERENCE_KEY as legacy

    client, path, _ = row_client
    original = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**original, legacy: "fast", "OUROBOROS_MODEL_LIGHT": ""}), encoding="utf-8")
    monkeypatch.setenv(tiers, '{"main":"standard"}')
    shown = client.get("/api/settings").json()
    monkeypatch.setenv(tiers, '{"main":"standard","safety":"fast"}')
    fresh = client.get("/api/settings").json()
    assert json.loads(fresh[tiers]) == json.loads(shown[tiers])
    assert fresh["_meta"]["tokens"][tiers] != shown["_meta"]["tokens"][tiers]

    body = {"settings": {"OUROBOROS_MODEL_SAFETY": ""}, "if_unchanged": {tiers: shown["_meta"]["tokens"][tiers]}}
    before = path.read_bytes()
    refused = client.post("/api/owner/safety-model", json=body)
    assert (refused.status_code, refused.json()["code"], refused.json()["saved"]) == (409, "settings_changed_elsewhere", False)
    assert path.read_bytes() == before
    body["if_unchanged"][tiers] = fresh["_meta"]["tokens"][tiers]
    saved = client.post("/api/owner/safety-model", json=body)
    assert saved.status_code == 200, saved.text
    assert json.loads(client.get("/api/settings").json()[tiers])["safety"] == "fast"


def _mcp_row(name):
    return {"id": name, "name": name, "enabled": True, "transport": "streamable_http",
            "url": "https://example.test/mcp", "allowed_tools": []}


def test_row_receipt_is_the_audit_projection_with_commit_tokens(row_client):
    client, path, _ = row_client
    result = client.post("/api/settings", json={"TOTAL_BUDGET": "250", "OPENROUTER_API_KEY": "new-private-secret",
                                               "CUSTOM_TOKEN": "custom-private", "MCP_SERVERS": [_mcp_row("a")]})
    assert result.status_code == 200, result.text
    changes = result.json()["changes"]
    assert changes["TOTAL_BUDGET"] == {"old": 200.0, "new": 250.0, "token": client.get("/api/settings").json()["_meta"]["tokens"]["TOTAL_BUDGET"]}
    audit = [json.loads(line) for line in (path.parent / "logs/events.jsonl").read_text(encoding="utf-8").splitlines()
             if json.loads(line).get("action") == "settings_changed"][-1]["changes"]
    assert {k: {f: v for f, v in row.items() if f not in {"token", "old_absent"}} for k, row in changes.items()} == audit
    assert changes["OPENROUTER_API_KEY"] == changes["CUSTOM_TOKEN"] == {"withheld": "secret"}
    assert changes["MCP_SERVERS"]["withheld"] == "structure" and changes["MCP_SERVERS"]["token"]
    assert all(secret not in result.text for secret in ("old-private-secret", "new-private-secret", "custom-private"))
    tokens = client.get("/api/settings").json()["_meta"]["tokens"]
    assert not {"OPENROUTER_API_KEY", "CUSTOM_TOKEN", "OUROBOROS_NETWORK_PASSWORD"} & tokens.keys()


def test_owner_only_generic_write_names_its_endpoint_only_outside_cyber(row_client):
    from ouroboros import config
    client, path, _ = row_client
    key = "OUROBOROS_RUNTIME_MODE"
    refused = client.post("/api/settings", json={key: "light"})
    assert refused.status_code == 200 and refused.json()["ignored_keys"][key] == "POST /api/owner/runtime-mode"
    assert key not in json.loads(path.read_text(encoding="utf-8"))
    config.reset_runtime_mode_baseline_for_tests()
    config.initialize_runtime_mode_baseline("cyber_pro")
    saved = client.post("/api/settings", json={key: "light"})
    assert saved.status_code == 200 and key not in saved.json().get("ignored_keys", {})
    assert json.loads(path.read_text(encoding="utf-8"))[key] == "light"


@pytest.mark.parametrize("key,first,second,chosen,peer", [
    ("OUROBOROS_MODEL_VISION", "openai/vision-a", "openai/vision-b", "openai/vision-c", ""),
    ("OUROBOROS_MODEL_CONSCIOUSNESS", "openai/wake-a", "openai/wake-b", "openai/wake-c", ""),
    ("OUROBOROS_WEBSEARCH_MODEL", "openai/search-a", "openai/search-b", "openai/search-c", "OUROBOROS_WEBSEARCH_BACKEND"),
    ("OUROBOROS_WEBSEARCH_BACKEND", "openrouter", "openai", "ddgs", "OUROBOROS_WEBSEARCH_MODEL"),
], ids=["vision", "consciousness", "search-model", "search-source"])
def test_model_editor_tokens_bind_unsaved_launch_values(row_client, monkeypatch, key, first, second, chosen, peer):
    client, path, _ = row_client
    url = "/api/settings"
    before = path.read_bytes()
    assert key not in json.loads(before)

    def read(expected):
        response = client.get(url)
        assert response.status_code == 200, response.text
        assert response.json()[key] == expected
        return response.json()["_meta"]["tokens"]

    monkeypatch.setenv(key, first)
    held = read(first)
    monkeypatch.setenv(key, second)  # a new server launch input, with the same settings document
    fresh = read(second)
    conditions = {peer: fresh[peer]} if peer else {}  # search refreshes the unedited peer before Save
    refused = client.post(url, json={key: chosen, "if_unchanged": {**conditions, key: held[key]}})
    assert refused.status_code == 409, refused.text
    assert refused.json()["code"] == "settings_changed_elsewhere"
    assert refused.json()["saved"] is False and path.read_bytes() == before

    saved = client.post(url, json={key: chosen, "if_unchanged": {**conditions, key: fresh[key]}})
    assert saved.status_code == 200, saved.text
    assert json.loads(path.read_bytes())[key] == chosen
    installed = saved.json()["changes"][key]["token"]
    assert installed == read(chosen)[key]
    monkeypatch.setenv(key, first)
    assert installed == read(chosen)[key]  # the pinned setting outranks the changed launch input now


def test_main_ultrafast_checks_the_connection_the_generic_save_would_install(row_client):
    from ouroboros.gateway.owner_effort import MAIN_BINDING_KEYS
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as roles

    client, path, _ = row_client
    url = "/api/settings"

    def confirmation(view):
        meta = view["_meta"]
        revision = next(row["revision"] for row in meta["connections"] if row["id"] == "openrouter")
        return {**{key: meta["tokens"][key] for key in MAIN_BINDING_KEYS}, "connection": revision,
                "ultrafast": json.dumps([view["OUROBOROS_MODEL"], False, "", "", ""])}

    view = client.get(url).json()
    enable = {roles: {"main": "ultrafast"}, "if_unchanged": confirmation(view)}
    rotation = {"OPENROUTER_API_KEY": "replacement-fixture-key"}
    before = path.read_bytes()
    mixed = client.post(url, json={**enable, **rotation, "TOTAL_BUDGET": 321})
    assert mixed.status_code == 400 and mixed.json()["code"] == "main_binding_invalid", mixed.text
    assert mixed.json()["saved"] is False and path.read_bytes() == before
    assert "replacement-fixture-key" not in mixed.text

    # Resending the displayed mask leaves the selected key intact. A different key can change in the same save.
    enabled = client.post(url, json={**enable, "OPENROUTER_API_KEY": view["OPENROUTER_API_KEY"],
                                     "ANTHROPIC_API_KEY": "other-fixture-key"})
    assert enabled.status_code == 200, enabled.text
    before = path.read_bytes()
    for edit in (rotation, {"OUROBOROS_OR_PROVIDER": '{"only":["fixture-provider"]}'}):
        refused = client.post(url, json=edit)
        assert refused.status_code == 400 and refused.json()["saved"] is False, refused.text
        assert path.read_bytes() == before

    rotated = client.post(url, json={**rotation, roles: {"main": "standard"}})
    assert rotated.status_code == 200, rotated.text
    renewed = confirmation(client.get(url).json())
    assert renewed["connection"] != enable["if_unchanged"]["connection"]
    confirmed = client.post(url, json={**enable, "if_unchanged": renewed})
    assert confirmed.status_code == 200, confirmed.text
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert json.loads(saved[roles]) == {"main": None} and saved["_role_acceleration"] == {"main": "ultrafast"}
    assert json.loads(client.get(url).json()[roles]) == {"main": "ultrafast"}
    assert saved["OPENROUTER_API_KEY"] == rotation["OPENROUTER_API_KEY"]
    assert saved["ANTHROPIC_API_KEY"] == "other-fixture-key" and saved["TOTAL_BUDGET"] == 200


def test_paired_agent_settings_use_both_versions_and_one_document_write(isolated_settings, monkeypatch):
    """The shared settings transaction, on a temporary document; no HTTP or author is simulated."""
    from ouroboros import config
    from ouroboros.configured_subagents import SUBAGENTS_SETTING, normalize_configured_subagents
    from ouroboros.gateway import owner_settings
    from ouroboros.remote_placement import COMPUTERS_KEY

    for key in config.SETTINGS_DEFAULTS:
        monkeypatch.delenv(key, raising=False)
    config.initialize_runtime_mode_baseline("pro")
    item = {"subagent_id": "helper", "recommended_use": "Before.", "access": "readonly",
            "route": {"kind": "agent_session", "target_id": "codex=gpt-6"}}
    roster = {"enabled": True, "items": [item]}
    before = {SUBAGENTS_SETTING: normalize_configured_subagents(roster)[1], COMPUTERS_KEY: "{}"}
    after = {SUBAGENTS_SETTING: normalize_configured_subagents({
        **roster, "items": [{**item, "recommended_use": "After."}]})[1], COMPUTERS_KEY: '{"helper":"local"}'}
    isolated_settings.write_text(json.dumps(before), encoding="utf-8")
    keys = tuple(after)
    tokens = owner_settings.setting_tokens(before, keys)
    write, documents = owner_settings.write_text_atomic, []

    def observe_write(path, text, **kwargs):
        assert path == isolated_settings
        documents.append(json.loads(text))
        return write(path, text, **kwargs)

    monkeypatch.setattr(owner_settings, "write_text_atomic", observe_write)
    with owner_settings.settings_document_mutation():
        owner_settings._owner_update_settings(owner_settings.fields_on_saved_document(after),
                                             authored_keys=keys, if_unchanged=tokens)
    saved = json.loads(isolated_settings.read_text(encoding="utf-8"))
    assert documents == [saved] and {key: saved[key] for key in keys} == after
    fresh = owner_settings.setting_tokens(saved, keys)
    owner_settings.check_setting_tokens(saved, fresh)
    for key in keys:
        with pytest.raises(owner_settings.SettingsChangedElsewhere):
            owner_settings.check_setting_tokens(saved, {**fresh, key: tokens[key]})



def test_main_remote_ultrafast_rechecks_the_selected_store_profile_and_tier(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from ouroboros import remote_engines
    from ouroboros.gateway import models, owner_effort, owner_settings

    model = "claudexor@build::codex=sample"
    model_key = "OUROBOROS_MODEL_PROCESSING_PREFERENCES"
    account_key = "OUROBOROS_MODEL_ACCOUNTS"
    base = {"OUROBOROS_MODEL": model, account_key: {"main": "fixture"}, model_key: {"main": "standard"},
            remote_engines.ENGINE_CONNECTIONS_KEY: [{"name": "build", "ssh_host": "build.invalid", "trusted": True}],
            remote_engines.TRUST_KEY: {"build": {"store": "remote-store", "principal": "test-principal"}}}
    edited = {**base, model_key: {"main": "ultrafast"}}
    monkeypatch.setattr(owner_settings, "settings_in_place_of", lambda settings: settings)
    monkeypatch.setattr(owner_effort, "_effective_main_route", lambda settings: {
        "model": settings["OUROBOROS_MODEL"], "use_local": False, "provider": "claudexor"})

    def wrong_client(*_args, **_kwargs):
        pytest.fail("a remote verification used the owned engine")

    monkeypatch.setattr(models, "observed_profile", wrong_client)
    view = [{"name": "view", "location": "query", "enum": ["accounts"]}]
    operations = [{"method": "GET", "path": path, "parameters": view} for path in
                  ("/v2/model-sources", "/v2/model-sources/:id/models")]
    profile = {"source": "codex", "credentialProfileId": "fixture", "accountFingerprint": "observed-1",
               "models": [{"id": "sample", "processing": {"modes": ["ultrafast"]}}]}
    descriptor = {"id": "codex", "accountCatalog": True, "processingPreferences": ["standard", "ultrafast"]}
    calls = []

    def model_list(source, *, credential_profile_id, view, timeout_sec):
        assert (source, credential_profile_id, view, timeout_sec) == ("codex", "fixture", "accounts", 2)
        calls.append("profile")
        return {"source": source, "accounts": [{"credentialProfileId": "fixture", "catalog": profile}]}

    gateway = SimpleNamespace(store_identity="remote-store", operations=lambda **_: operations,
                              list_model_sources=lambda **_: {"sources": [descriptor]}, list_source_models=model_list)

    def open_remote(name, *, settings, attach, timeout_sec):
        assert (name, settings, attach, timeout_sec) == ("build", edited, False, 2)
        calls.append(name)
        return nullcontext(gateway)

    monkeypatch.setattr(remote_engines, "gateway", open_remote)
    condition = {key: "shown" for key in owner_effort.MAIN_BINDING_KEYS}
    condition["ultrafast"] = json.dumps([model, False, "fixture", "remote-store", "observed-1", "listed"])
    owner_effort.check_main_ultrafast(base, edited, condition)
    assert calls == ["build", "profile"]
    profile["models"][0]["processing"]["modes"] = []
    with pytest.raises(owner_settings.SettingsChangedElsewhere):
        owner_effort.check_main_ultrafast(base, edited, condition)
    condition["ultrafast"] = json.dumps([model, False, "fixture", "remote-store", "observed-1", "unknown"])
    owner_effort.check_main_ultrafast(base, edited, condition)
    profile["credentialProfileId"] = "another-fixture"
    with pytest.raises(owner_settings.SettingsChangedElsewhere):
        owner_effort.check_main_ultrafast(base, edited, condition)


def test_unrelated_change_does_not_block_a_key_condition_and_stale_undo_does(row_client):
    client, path, _ = row_client
    key = "TOTAL_BUDGET"
    token = client.get("/api/settings").json()["_meta"]["tokens"][key]
    assert client.post("/api/settings", json={"OUROBOROS_TOOL_TIMEOUT_SEC": 321}).status_code == 200
    first = client.post("/api/settings", json={key: 250, "if_unchanged": {key: token}})
    assert first.status_code == 200, first.text
    assert client.post("/api/settings", json={key: 300}).status_code == 200
    before = path.read_bytes()
    stale = client.post("/api/settings", json={key: 200, "if_unchanged": {key: first.json()["changes"][key]["token"]}})
    assert stale.status_code == 409 and stale.json()["saved"] is False
    assert stale.json()["code"] == "settings_changed_elsewhere" and path.read_bytes() == before
    fresh = client.get("/api/settings").json()["_meta"]["tokens"][key]
    assert client.post("/api/settings", json={key: 200, "if_unchanged": {key: fresh}}).status_code == 200


@pytest.mark.parametrize("misses", [1, 2])
def test_generic_save_remerges_once_and_second_conflict_preserves_foreign_write(row_client, monkeypatch, misses):
    from ouroboros.gateway import settings, owner_settings
    client, path, _ = row_client
    real, calls = settings._owner_write_settings, []

    def interleave(*args, **kwargs):
        calls.append(kwargs.get("expected_digest"))
        if len(calls) <= misses:
            # The other process has its own in-process mutex. Its actual field-transform seam holds the file lock.
            owner_settings._owner_update_settings(owner_settings.fields_on_saved_document({"OUROBOROS_TOOL_TIMEOUT_SEC": 400 + len(calls)}))
        return real(*args, **kwargs)

    monkeypatch.setattr(settings, "_owner_write_settings", interleave)
    response = client.post("/api/settings", json={"TOTAL_BUDGET": 250})
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert calls and all(calls) and len(calls) == 2
    assert stored["OUROBOROS_TOOL_TIMEOUT_SEC"] == 400 + misses
    if misses == 1:
        assert response.status_code == 200 and stored["TOTAL_BUDGET"] == 250
    else:
        assert response.status_code == 409 and stored["TOTAL_BUDGET"] == 200
        assert response.json()["code"] == "settings_precondition_failed" and response.json()["saved"] is False


def test_saving_only_the_github_token_does_not_configure_git(row_client, monkeypatch):
    from supervisor import git_ops

    client, path, _ = row_client
    provisioning = []

    def record(*args, **kwargs):
        provisioning.append((args, kwargs))
        return False, "Synthetic provisioning blocked", ""

    monkeypatch.setattr(git_ops, "configure_personal_remote", record)
    response = client.post("/api/settings", json={"GITHUB_TOKEN": "fake-github-secret"})
    assert response.status_code == 200, response.text
    assert not provisioning, "Token-only must not provision Git"
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["GITHUB_TOKEN"] == "fake-github-secret" and not stored.get("GITHUB_REPO")
    assert response.json()["changes"]["GITHUB_TOKEN"] == {"withheld": "secret"}
    assert "fake-github-secret" not in response.text


@pytest.mark.parametrize("body,cleared", [
    ({"GITHUB_REPO": "example/typed", "GITHUB_REPLACE_ORIGIN_CONFIRMED": True}, False),  # naming one needs its preview
    ({"GITHUB_REPO": ""}, True),
    ({"unset": ["GITHUB_REPO"]}, True),
])
def test_generic_settings_clear_the_code_copy_but_never_name_one(row_client, body, cleared, monkeypatch):
    from supervisor import git_ops_remotes

    calls = []
    monkeypatch.setattr(git_ops_remotes, "keep_code_local", lambda: (calls.append("local_only") or True, ""))
    client, path, _ = row_client
    document = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**document, "GITHUB_REPO": "example/old"}), encoding="utf-8")
    response = client.post("/api/settings", json=body)
    stored = json.loads(path.read_text(encoding="utf-8")).get("GITHUB_REPO", "")
    assert calls == (["local_only"] if cleared else [])
    if cleared:
        assert response.status_code == 200 and not stored, response.text
    else:
        assert response.status_code == 409 and response.json()["code"] == "github_origin_confirmation_required"
        assert stored == "example/old"


@pytest.mark.parametrize("kind", ["structure", "checker", "scalar"])
def test_delayed_http_answer_keeps_its_own_token_and_cannot_undo_a_later_commit(row_client, kind):
    import asyncio
    import threading
    from concurrent.futures import ThreadPoolExecutor

    client, path, app = row_client
    committed, release = threading.Event(), threading.Event()

    class DelayAnswer:
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            async def delayed(message):
                if message["type"] == "http.response.start" and (b"x-test-hold", b"yes") in scope.get("headers", []):
                    committed.set()
                    assert await asyncio.to_thread(release.wait, 10)
                await send(message)
            await self.app(scope, receive, delayed)

    # TestClient already started the app; wrap the built ASGI stack at the delivery boundary.
    app.middleware_stack = DelayAnswer(app.middleware_stack)
    initial = client.get("/api/settings").json()
    if kind == "checker":
        key, endpoint = "OUROBOROS_SUBAGENTS", "/api/owner/safety-model"
        old = json.loads(initial[key])
        a1 = {**old, "items": [{**row, "enabled": False} if row["subagent_id"] == "helper" else row for row in old["items"]]}
        b1 = {**a1, "items": [{**row, "recommended_use": "Changed by B."} if row["subagent_id"] == "helper" else row for row in a1["items"]]}
    else:
        key, endpoint = ("MCP_SERVERS" if kind == "structure" else "TOTAL_BUDGET"), "/api/settings"
        old, a1, b1 = ([], [_mcp_row("a")], [_mcp_row("b")]) if kind == "structure" else (200, 250, 300)

    def post(value, token, **kwargs):
        payload = {"settings": {key: value}} if kind == "checker" else {key: value}
        return client.post(endpoint, json={**payload, "if_unchanged": {key: token}}, **kwargs)

    token = initial["_meta"]["tokens"][key]
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(post, a1, token, headers={"X-Test-Hold": "yes"})
        try:
            assert committed.wait(10)
            after_a = client.get("/api/settings").json()["_meta"]["tokens"][key]
            before = path.read_bytes()
            stale_b = post(b1, token)
            assert stale_b.status_code == 409 and stale_b.json()["saved"] is False and path.read_bytes() == before
            fresh_b = post(b1, after_a)
            assert fresh_b.status_code == 200, fresh_b.text
            after_b = client.get("/api/settings").json()["_meta"]["tokens"][key]
        finally:
            release.set()
        answer_a = future.result(timeout=10)
    assert answer_a.status_code == 200, answer_a.text
    own_token = answer_a.json()["changes"][key]["token"]
    assert own_token == after_a != after_b
    before = path.read_bytes()
    undo = post(old, own_token)
    assert undo.status_code == 409 and undo.json()["code"] == "settings_changed_elsewhere"
    assert undo.json()["saved"] is False and path.read_bytes() == before


def test_get_tokens_and_values_come_from_one_source_and_absence_has_an_inverse(row_client, monkeypatch):
    from ouroboros.gateway import owner_settings
    client, path, _ = row_client
    real = owner_settings.read_settings_json_strict
    reads = []

    def interleave(*args, **kwargs):
        document = real(*args, **kwargs)
        reads.append(document)
        if len(reads) == 1:
            path.write_text(json.dumps({**document, "TOTAL_BUDGET": 999}), encoding="utf-8")
        return document

    with monkeypatch.context() as patch:
        patch.setattr(owner_settings, "read_settings_json_strict", interleave)
        shown = client.get("/api/settings").json()
    assert len(reads) == 1 and shown["TOTAL_BUDGET"] == 200
    assert shown["_meta"]["tokens"]["TOTAL_BUDGET"] == owner_settings.setting_tokens(reads[0], ["TOTAL_BUDGET"])["TOTAL_BUDGET"]
    key = "OUROBOROS_UI_DIR"
    missing = client.get("/api/settings").json()
    saved = client.post("/api/settings", json={key: "none"}).json()["changes"][key]
    assert saved["old"] == missing[key] and saved["old_absent"] is True
    assert saved["token"] != missing["_meta"]["tokens"][key]
    undo = client.post("/api/settings", json={"unset": [key], "if_unchanged": {key: saved["token"]}})
    assert undo.status_code == 200 and key not in json.loads(path.read_text(encoding="utf-8")), undo.text
    assert client.get("/api/settings").json()["_meta"]["tokens"][key] == missing["_meta"]["tokens"][key]
    before = path.read_bytes()
    refused = client.post("/api/settings", json={"unset": ["OUROBOROS_SAFETY_MODE"]})
    assert refused.status_code == 400 and refused.json()["saved"] is False and path.read_bytes() == before


def test_settings_stamp_survives_only_a_successful_read_including_a_writer_retry(isolated_settings, monkeypatch):
    from hashlib import sha256
    from ouroboros import config, provider_connections, settings_integrity
    from ouroboros.gateway.owner_settings import settings_read_view

    path, snapshot = isolated_settings, {}
    path.write_bytes(b"{")
    acquire = config._acquire_settings_lock

    def finish_write():
        path.write_bytes(b'{"TOTAL_BUDGET":42}')
        return acquire()

    with monkeypatch.context() as patch:
        patch.setattr(config, "_acquire_settings_lock", finish_write)
        assert settings_read_view(snapshot_out=snapshot)[0]["TOTAL_BUDGET"] == 42
    assert snapshot["stamp"] == provider_connections.settings_snapshot() is not None
    with monkeypatch.context() as patch:
        patch.setenv(config.SETTINGS_INTEGRITY_ENV, sha256(path.read_bytes()).hexdigest())
        settings_read_view(snapshot_out=snapshot)
        assert snapshot["stamp"] == provider_connections.settings_snapshot()
        path.write_bytes(b"{}")
        with pytest.raises(settings_integrity.SettingsIntegrityError, match="changed"):
            settings_read_view(snapshot_out=snapshot)
        assert snapshot["stamp"] is None
    for invalid in (b"null", None):
        settings_read_view(snapshot_out=snapshot)
        assert snapshot["stamp"] is not None
        if invalid is None:
            path.unlink()
        else:
            path.write_bytes(invalid)
        settings_read_view(snapshot_out=snapshot)
        assert snapshot["unreadable"] == (invalid is not None)
        assert snapshot["raw"] is snapshot["stamp"] is None
        path.write_bytes(b"{}")


def test_undo_of_a_following_slot_does_not_read_back_its_environment_mirror(row_client, monkeypatch):
    """Every save mirrors its values into the environment, which stands in for an absent key. Undo's
    `unset` reads the slot without that mirror, so it follows its proposal again instead of keeping the choice."""
    from ouroboros import config
    from ouroboros.gateway import settings
    from ouroboros.settings_integrity import PROJECTED_PROPOSALS_ENV, PROJECTED_SETTINGS_ENV
    client, path, _ = row_client
    for name in (PROJECTED_PROPOSALS_ENV, PROJECTED_SETTINGS_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(settings, "_apply_settings_to_env", config.apply_settings_to_env)
    slot = "OUROBOROS_MODEL_LIGHT"
    document = json.loads(path.read_text(encoding="utf-8"))
    del document[slot]
    path.write_text(json.dumps(document), encoding="utf-8")
    following = client.get("/api/settings").json()
    saved = client.post("/api/settings", json={slot: "openai/picked"}).json()["changes"][slot]
    assert saved["old"] == following[slot] != "openai/picked" and saved["old_absent"] is True
    undo = client.post("/api/settings", json={"unset": [slot], "if_unchanged": {slot: saved["token"]}})
    assert undo.status_code == 200, undo.text
    assert undo.json()["changes"][slot] == {
        "old": "openai/picked", "new": following[slot], "token": following["_meta"]["tokens"][slot]}
    assert slot not in json.loads(path.read_text(encoding="utf-8"))
    assert config.load_settings()[slot] == client.get("/api/settings").json()[slot] == following[slot]


def test_safety_projection_failure_is_saved_and_receipt_failure_is_unavailable(row_client, monkeypatch):
    from ouroboros import config
    from ouroboros.gateway import owner_settings
    client, path, _ = row_client
    real_project = config.apply_settings_to_env
    def failed_projection(values, **kwargs):
        if "environ" in kwargs:
            return real_project(values, **kwargs)
        raise RuntimeError("projection failed")
    with monkeypatch.context() as patch:
        patch.setattr(config, "apply_settings_to_env", failed_projection)
        result = client.post("/api/owner/safety-rules", json={"rules": "Ask me."})
    assert result.status_code == 500 and result.json()["saved"] is True
    assert result.json()["changes"]["OUROBOROS_SAFETY_OWNER_RULES"]["new"] == "Ask me."
    assert json.loads(path.read_text(encoding="utf-8"))["OUROBOROS_SAFETY_OWNER_RULES"] == "Ask me."
    with monkeypatch.context() as patch:
        patch.setattr(owner_settings, "_committed_changes", lambda *_, **_kw: (_ for _ in ()).throw(ValueError("receipt failed")))
        result = client.post("/api/settings", json={"TOTAL_BUDGET": 275})
    assert result.status_code == 200 and result.json()["receipt"] == "unavailable" and "changes" not in result.json()
    assert json.loads(path.read_text(encoding="utf-8"))["TOTAL_BUDGET"] == 275


@pytest.mark.parametrize("case", ["plain", "recheck", "twins", "last_reviewer"])
def test_roster_row_switches_keep_checker_and_review_pool_guards(row_client, case):
    from ouroboros.configured_subagents import normalize_configured_subagents
    client, path, _ = row_client
    stored = json.loads(path.read_text(encoding="utf-8"))
    catalog = json.loads(stored["OUROBOROS_SUBAGENTS"])
    if case == "recheck":
        catalog["items"][1].update(rechecks_flags=True, delivery="packet")
    if case == "twins":
        old = {"recommended_use": "Old.", "route": {"kind": "api_model", "target_id": "openai/old"}}
        catalog["items"] += [{**old, "subagent_id": "old-a"}, {**old, "subagent_id": "old-b"}]
    stored["OUROBOROS_SUBAGENTS"] = normalize_configured_subagents(catalog)[1]
    path.write_text(json.dumps(stored), encoding="utf-8")
    key = "OUROBOROS_SUBAGENTS"
    token = client.get("/api/settings").json()["_meta"]["tokens"][key]
    changed = json.loads(stored[key])
    index = 0 if case == "last_reviewer" else 1
    changed["items"][index]["enabled"] = False
    before = path.read_bytes()
    result = client.post("/api/settings", json={key: changed, "if_unchanged": {key: token}})
    if case == "recheck":
        assert result.status_code == 400 and result.json()["saved"] is False and path.read_bytes() == before
        result = client.post("/api/owner/safety-model", json={"settings": {key: changed}, "if_unchanged": {key: token}})
    elif case == "last_reviewer":
        assert result.status_code == 400 and result.json()["code"] == "empty_review_pool"
        assert result.json()["saved"] is False and path.read_bytes() == before
        result = client.post("/api/settings", json={key: changed, "if_unchanged": {key: token}, "allow_empty_review_pool": True})
    assert result.status_code == 200, result.text
    saved = json.loads(json.loads(path.read_text(encoding="utf-8"))[key])
    assert saved["items"][index]["enabled"] is False
    if case in {"plain", "twins"}:
        # An edit that creates a twin is judged, and so is switching a stored twin: it keeps the pair.
        edits = [[*changed["items"], {**changed["items"][1], "subagent_id": "new-twin"}]]
        if case == "twins":
            edits.append([*changed["items"][:3], {**changed["items"][3], "enabled": False}])
        for items in edits:
            before = path.read_bytes()
            refused = client.post("/api/settings", json={key: {**changed, "items": items}})
            assert refused.status_code == 400 and "same engine" in refused.json()["error"], refused.text
            assert refused.json()["saved"] is False and path.read_bytes() == before


@pytest.mark.parametrize("count", [26, 27, 49, 50, 51])
def test_a_roster_up_to_the_ceiling_saves_and_reads_back_whole_and_one_row_more_writes_nothing(row_client, count):
    """Up to 50 rows (every third switched off, the last a 64-character id with multilingual guidance) save
    through the owner's CAS and read back as written; a 51st refuses the whole value and the stored bytes stay.
    The last row alone changes the roster's token: a write holding the earlier token is refused (409) with the
    tail intact, and a save of another key keeps every row."""
    from ouroboros.configured_subagents import normalize_configured_subagents
    client, path, _ = row_client
    key = "OUROBOROS_SUBAGENTS"
    rows = [{"subagent_id": f"row-{i}", "recommended_use": f"Row {i}.", "route": {"kind": "api_model", "target_id": f"openai/m-{i}"},
             **({"review_eligible": True} if i == 0 else {}), **({"enabled": False} if i % 3 == 2 else {})} for i in range(count)]
    rows[-1].update(subagent_id="z" * 64, recommended_use="Последняя строка — 長い説明.")
    roster, token = {"enabled": True, "items": rows}, client.get("/api/settings").json()["_meta"]["tokens"][key]
    before = path.read_bytes()
    saved = client.post("/api/settings", json={key: roster, "if_unchanged": {key: token}})
    if count > 50:
        assert saved.status_code == 400 and saved.json()["saved"] is False, saved.text
        assert "has 51 rows; maximum is 50" in saved.json()["error"] and path.read_bytes() == before
        return
    assert saved.status_code == 200, saved.text
    stored = json.loads(path.read_text(encoding="utf-8"))[key]
    assert stored == normalize_configured_subagents(roster)[1] and json.loads(stored)["items"] == rows
    read = client.get("/api/settings").json()
    assert read[key] == stored and read["_meta"]["tokens"][key] == saved.json()["changes"][key]["token"]
    tail = {**roster, "items": [*rows[:-1], {**rows[-1], "recommended_use": "Changed at the tail."}]}
    moved = client.post("/api/settings", json={key: tail, "if_unchanged": {key: read["_meta"]["tokens"][key]}})
    assert moved.status_code == 200 and moved.json()["changes"][key]["token"] != read["_meta"]["tokens"][key]
    before = path.read_bytes()
    stale = client.post("/api/settings", json={key: roster, "if_unchanged": {key: read["_meta"]["tokens"][key]}})
    assert stale.status_code == 409 and stale.json()["saved"] is False and path.read_bytes() == before
    assert client.post("/api/settings", json={"TOTAL_BUDGET": 321}).status_code == 200
    assert json.loads(json.loads(path.read_text(encoding="utf-8"))[key])["items"] == tail["items"]


@pytest.mark.parametrize("endpoint,handler,body,key", [
    ("runtime-mode", "api_owner_runtime_mode", {"mode": "light"}, "OUROBOROS_RUNTIME_MODE"),
    ("auto-grant", "api_owner_auto_grant", {"enabled": False}, "OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS"),
    ("context-mode", "api_owner_context_mode", {"mode": "low"}, "OUROBOROS_CONTEXT_MODE"),
    ("safety-mode", "api_owner_safety_mode", {"mode": "light"}, "OUROBOROS_SAFETY_MODE"),
])
def test_owner_scalar_endpoints_return_effective_old_and_their_commit_token(row_client, endpoint, handler, body, key):
    from ouroboros.gateway import settings, safety_settings
    client, _, app = row_client
    fn = getattr(safety_settings if endpoint == "safety-mode" else settings, handler)
    app.routes.append(Route("/api/owner/" + endpoint, fn, methods=["POST"]))
    before = client.get("/api/settings").json()
    response = client.post("/api/owner/" + endpoint, json=body)
    assert response.status_code == 200, response.text
    change = response.json()["changes"][key]
    after = client.get("/api/settings").json()
    assert change["old"] == before[key] and change["new"] == after[key]
    assert change["token"] == after["_meta"]["tokens"][key]
    repeated = client.post("/api/owner/" + endpoint, json=body)
    assert repeated.status_code == 200 and key not in repeated.json()["changes"]


def test_project_context_receipt_has_only_that_rooms_old_and_new(row_client):
    from ouroboros.gateway import settings
    from ouroboros.projects_registry import create_project
    client, path, app = row_client
    create_project(path.parent, "receipt-room", name="Receipt room")
    app.routes.append(Route("/api/owner/context-mode", settings.api_owner_context_mode, methods=["POST"]))
    before = path.read_bytes()
    response = client.post("/api/owner/context-mode", json={"mode": "low", "project_id": "receipt-room"})
    assert response.status_code == 200, response.text
    assert response.json()["changes"] == {"OUROBOROS_CONTEXT_MODE": {"old": "max", "new": "low"}}
    assert path.read_bytes() == before
    response = client.post("/api/owner/context-mode", json={"mode": "max", "project_id": "receipt-room"})
    assert response.status_code == 200 and response.json()["changes"] == {"OUROBOROS_CONTEXT_MODE": {"old": "low", "new": "max"}}
    assert path.read_bytes() == before


def test_owner_safety_model_remote_computer_reaches_remote_delegate_start(row_client, tmp_path, monkeypatch):
    from ouroboros import claudexor_daemon, config, delegate_registration_policy as policy
    from ouroboros import remote_engines, subagent_runtime
    from ouroboros.tools import delegate
    from tests._delegated_transport_shared import _delegating_ctx

    client, path, _ = row_client
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(path.parent))
    snap_root = tmp_path / "snap_root"
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(snap_root))

    roster = {"enabled": True, "items": [
        {"subagent_id": "reviewer", "recommended_use": "Review.", "review_eligible": True,
         "route": {"kind": "api_model", "target_id": "openai/reviewer"}},
        {"subagent_id": "helper", "recommended_use": "Help remotely.", "access": "workspace_write",
         "route": {"kind": "agent_session", "target_id": "codex=gpt-6"}},
    ]}
    tokens = client.get("/api/settings").json()["_meta"]["tokens"]
    saved = client.post("/api/owner/safety-model", json={
        "settings": {"OUROBOROS_SUBAGENTS": roster, "OUROBOROS_SUBAGENT_COMPUTERS": {"helper": "vps"}},
        "if_unchanged": {
            "OUROBOROS_SUBAGENTS": tokens["OUROBOROS_SUBAGENTS"],
            "OUROBOROS_SUBAGENT_COMPUTERS": tokens["OUROBOROS_SUBAGENT_COMPUTERS"],
        },
    })
    assert saved.status_code == 200, saved.text
    assert json.loads(path.read_text(encoding="utf-8"))["OUROBOROS_SUBAGENT_COMPUTERS"] == '{"helper":"vps"}'
    assert client.get("/api/settings").json()["OUROBOROS_SUBAGENT_COMPUTERS"] == '{"helper":"vps"}'
    loaded = config.load_settings()
    assert loaded["OUROBOROS_SUBAGENT_COMPUTERS"] == '{"helper":"vps"}'
    assert os.environ["OUROBOROS_SUBAGENT_COMPUTERS"] == '{"helper":"vps"}'

    handle = "codex=gpt-6/on:vps/workspace_write"
    snapshot, used_legacy = subagent_runtime.select_subagent_snapshot(loaded, subagent_id=handle)
    assert not used_legacy and snapshot["selected_subagent_id"] == "helper" and snapshot["route"]["engine"] == "vps"

    def _forbid_owned(*_a, **_kw):
        raise AssertionError("must not fall back to the local owned engine")

    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", _forbid_owned)
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", _forbid_owned)

    calls = []
    ref = {"kind": "remote", "connection": "vps", "ssh_host": "u@h", "engine_home": "/e",
           "store": "remote-store", "remote_root": "/r", "principal": "SHA256:test-host-key/1000"}

    class _RemoteStub:
        stages_workspace = True
        engine_version = "6.4.0"
        store_identity = "remote-store"
        engine_ref = dict(ref)

        def agent_capabilities(self):
            return {"harnesses": [{"id": "codex", "enabled": True, "status": "ok",
                                   "accessProfilesSupported": ["readonly", "workspace_write", "full"]}]}
        def quota_snapshots(self): return []
        def find_project_id(self, root): raise AssertionError(f"must not look up local root {root!r}")
        def register_project(self, root): raise AssertionError(f"must not register local root {root!r}")
        def start_run(self, request, *, idempotency_key="", bound_at=None):
            assert "bound_at" not in request
            calls.append(request)
            return {"runId": "run-remote-1"}
        def close(self): pass

    monkeypatch.setattr(remote_engines, "gateway",
                        lambda name, *a, **k: _RemoteStub() if name == "vps" else _forbid_owned(name))

    drive = tmp_path / "drive"
    drive.mkdir()
    ctx = _delegating_ctx(drive, acting=True)
    delegate._CUSTODY.clear()
    try:
        started = json.loads(subagent_runtime.exact_start(ctx, "edit README", {"subagent_id": handle}).text)
        refused = json.loads(subagent_runtime.exact_start(
            ctx, "edit README", {"subagent_id": handle, "workspace": "in_place"}).text)
    finally:
        delegate._CUSTODY.clear()
    assert started["status"] == "started" and started["workspace"] == "copy", started
    assert started["selected_subagent_id"] == handle and len(calls) == 1
    assert calls[0]["scope"]["ephemeral"] is True
    copy_root = pathlib.Path(calls[0]["execution"]["workspaceRoot"]).resolve()
    assert copy_root != pathlib.Path(ctx.workspace_root).resolve() and copy_root.is_relative_to(snap_root.resolve())
    assert refused["reason"] == "remote_in_place_unsupported" and refused["definitely_unrun"] is True, refused

    with contextlib.ExitStack() as prep:
        assert policy.resolve_for_start(
            drive, _RemoteStub(), ctx.workspace_root, str(copy_root), "workspace_write",
            minted=False, task_id="t-1", invocation_id="inv-1", preparation=prep,
        ) == ("", "", False, True, None)
    bound_res = {"project_id": "prj-bound", "daemon_store_id": "remote-store"}
    assert policy.resolve_for_start(
        drive, _RemoteStub(), ctx.workspace_root, str(copy_root), "workspace_write",
        minted=False, bound_project_id="prj-bound", bound_resolution=bound_res,
        task_id="t-2", invocation_id="inv-2",
    ) == ("prj-bound", "", True, False, bound_res)


def test_subagent_computers_legacy_clear_malformed_and_dict_read_across_writers(row_client):
    from ouroboros import config, remote_placement

    client, path, _ = row_client
    base_doc = json.loads(path.read_text(encoding="utf-8"))
    legacy_roster = {"enabled": True, "items": [
        {"subagent_id": "reviewer", "recommended_use": "Review.", "review_eligible": True,
         "route": {"kind": "api_model", "target_id": "openai/reviewer"}},
        {"subagent_id": "helper", "recommended_use": "Help.", "access": "workspace_write",
         "route": {"kind": "agent_session", "target_id": "codex=gpt-6", "engine": "vps", "credential_profile_id": "old-pin"}},
        {"subagent_id": "other", "recommended_use": "Other.", "access": "workspace_write",
         "route": {"kind": "agent_session", "target_id": "claude=opus", "engine": "lab"}},
    ]}
    clean_roster = {"enabled": True, "items": [
        legacy_roster["items"][0],
        {"subagent_id": "helper", "recommended_use": "Help.", "access": "workspace_write",
         "route": {"kind": "agent_session", "target_id": "codex=gpt-6", "credential_profile_id": "old-pin"}},
        {"subagent_id": "other", "recommended_use": "Other.", "access": "workspace_write",
         "route": {"kind": "agent_session", "target_id": "claude=opus"}},
    ]}
    path.write_text(json.dumps({**base_doc, "OUROBOROS_SUBAGENTS": json.dumps(legacy_roster)}), encoding="utf-8")
    legacy_bytes = path.read_bytes()

    bad_generic = client.post("/api/settings", json={
        "OUROBOROS_SUBAGENTS": clean_roster, "OUROBOROS_SUBAGENT_COMPUTERS": {"helper": "Bad Name"},
    })
    assert bad_generic.status_code == 400 and bad_generic.json()["saved"] is False
    assert bad_generic.json()["code"] == "subagent_computers_invalid" and path.read_bytes() == legacy_bytes

    tokens = client.get("/api/settings").json()["_meta"]["tokens"]
    bad_owner = client.post("/api/owner/safety-model", json={
        "settings": {"OUROBOROS_SUBAGENTS": clean_roster, "OUROBOROS_SUBAGENT_COMPUTERS": "{not json"},
        "if_unchanged": {
            "OUROBOROS_SUBAGENTS": tokens["OUROBOROS_SUBAGENTS"],
            "OUROBOROS_SUBAGENT_COMPUTERS": tokens["OUROBOROS_SUBAGENT_COMPUTERS"],
        },
    })
    assert bad_owner.status_code == 400 and bad_owner.json()["saved"] is False
    assert bad_owner.json()["code"] == "subagent_computers_invalid" and path.read_bytes() == legacy_bytes

    cleared_generic = client.post("/api/settings", json={
        "OUROBOROS_SUBAGENTS": clean_roster, "OUROBOROS_SUBAGENT_COMPUTERS": {"helper": ""},
    })
    assert cleared_generic.status_code == 200, cleared_generic.text
    disk_generic = json.loads(path.read_text(encoding="utf-8"))
    assert disk_generic["OUROBOROS_SUBAGENT_COMPUTERS"] == '{"other":"lab"}'
    helper_row = next(r for r in json.loads(disk_generic["OUROBOROS_SUBAGENTS"])["items"] if r["subagent_id"] == "helper")
    assert helper_row["route"]["credential_profile_id"] == ""

    path.write_bytes(legacy_bytes)
    tokens = client.get("/api/settings").json()["_meta"]["tokens"]
    cleared_owner = client.post("/api/owner/safety-model", json={
        "settings": {"OUROBOROS_SUBAGENTS": clean_roster, "OUROBOROS_SUBAGENT_COMPUTERS": {"helper": ""}},
        "if_unchanged": {
            "OUROBOROS_SUBAGENTS": tokens["OUROBOROS_SUBAGENTS"],
            "OUROBOROS_SUBAGENT_COMPUTERS": tokens["OUROBOROS_SUBAGENT_COMPUTERS"],
        },
    })
    assert cleared_owner.status_code == 200, cleared_owner.text
    assert json.loads(path.read_text(encoding="utf-8"))["OUROBOROS_SUBAGENT_COMPUTERS"] == '{"other":"lab"}'
    assert os.environ["OUROBOROS_SUBAGENT_COMPUTERS"] == '{"other":"lab"}'

    path.write_text(json.dumps({**base_doc, "OUROBOROS_SUBAGENT_COMPUTERS": {"helper": "vps"}}), encoding="utf-8")
    assert config.load_settings()["OUROBOROS_SUBAGENT_COMPUTERS"] == '{"helper":"vps"}'
    assert client.get("/api/settings").json()["OUROBOROS_SUBAGENT_COMPUTERS"] == '{"helper":"vps"}'
    path.write_text(json.dumps({**base_doc, "OUROBOROS_SUBAGENT_COMPUTERS": {"helper": "Bad Name"}}), encoding="utf-8")
    invalid_read = config.load_settings()["OUROBOROS_SUBAGENT_COMPUTERS"]
    assert invalid_read == '{"helper":"Bad Name"}' and remote_placement.normalize_subagent_computers(invalid_read)[2]


# The built-in model's GPU layers an earlier release saved with every shipped default (``settings_scales``
# ``_UNCHOSEN_LAUNCH``): an unmarked 0 reads as Auto (-1) inside the document (owner, 29.11.2026). A saved window
# stays as saved: only a document without one opens at 80,000 (owner, 29.11.2026, «Только новое умолчание»).
_GPU, _GPU_MARK, _WINDOW = "LOCAL_MODEL_N_GPU_LAYERS", "_local_gpu_layers_format", "LOCAL_MODEL_CONTEXT_LENGTH"


@pytest.fixture
def launch_document(isolated_settings, monkeypatch):
    """A document of its own and no setting from the environment."""
    from ouroboros import config as cfg

    for key in cfg.SETTINGS_DEFAULTS:
        monkeypatch.delenv(key, raising=False)
    cfg.initialize_runtime_mode_baseline("advanced")
    return isolated_settings


def _saved(settings_path: pathlib.Path) -> dict:
    return json.loads(settings_path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("old", [0, "00", " 0 "])
def test_a_decision_leaves_a_gpu_number_nobody_chose_unchosen(launch_document, old):
    """A Nano click on a document whose 0 GPU layers only the old save-everything wrote, whatever its spelling: the read
    takes it as Auto, the partial write lands that Auto as the read translated it, without the marker that would make
    it a choice; Auto stays in force, and the receipt names only the context pair it moved."""
    from ouroboros.gateway.owner_settings import _CONTEXT_MODE_KEYS

    launch_document.write_text(json.dumps({"TOTAL_BUDGET": 10, _GPU: old}), encoding="utf-8")
    before = _in_force()
    assert before[_GPU] == -1
    receipt = _post_context_mode(launch_document).json()["changes"]
    saved = _saved(launch_document)
    assert saved[_GPU] == -1 and _GPU_MARK not in saved, saved
    assert saved["TOTAL_BUDGET"] == 10 and _in_force()[_GPU] == -1
    assert _moved(before, _in_force(), _CONTEXT_MODE_KEYS) == [] and set(receipt) <= set(_CONTEXT_MODE_KEYS), receipt


@pytest.mark.parametrize("spelled", [0, "0", "00", " 0 "])
def test_a_spelled_gpu_number_reads_and_binds_the_same_once_normalized(monkeypatch, launch_document, spelled):
    """Astra r4 advisory 1: one read of a document's 0, "00" or " 0 " is the read of it normalized again, so the field's
    version token a page took is the one its save is checked against, and that save lands."""
    from ouroboros.config import normalize_settings_raw
    from ouroboros.gateway.owner_settings import setting_tokens

    raw = {"TOTAL_BUDGET": 10, _GPU: spelled}
    once = normalize_settings_raw(raw)
    assert once[_GPU] == -1 and normalize_settings_raw(once) == once
    token = setting_tokens(once, (_GPU,))
    assert setting_tokens(raw, (_GPU,)) == token
    launch_document.write_text(json.dumps(raw), encoding="utf-8")
    client = TestClient(_settings_app(monkeypatch, launch_document))
    response = client.post("/api/settings", json={_GPU: 4, "if_unchanged": token})
    assert response.status_code == 200, response.text
    assert (_saved(launch_document)[_GPU], _saved(launch_document)[_GPU_MARK], _in_force()[_GPU]) == (4, 1, 4)


@pytest.mark.parametrize("first", ["new", "old"])
def test_a_settings_row_marks_the_gpu_number_and_the_old_number_chosen_stays_a_choice(monkeypatch, launch_document,
                                                                                     first):
    """The built-in model page saves its row: Auto saved explicitly lands with its marker and moves nothing in force
    (its receipt names no move); 0 chosen then, or straight away on the old document, lands with the marker too and
    reads as the owner's choice, its receipt naming the move from what was in force."""
    launch_document.write_text(json.dumps({"TOTAL_BUDGET": 10, _GPU: 0}), encoding="utf-8")
    client = TestClient(_settings_app(monkeypatch, launch_document))
    if first == "new":
        response = client.post("/api/settings", json={_GPU: -1})
        assert response.status_code == 200, response.text
        assert (_saved(launch_document)[_GPU], _saved(launch_document)[_GPU_MARK]) == (-1, 1)
        assert _GPU not in response.json()["changes"] and _in_force()[_GPU] == -1
    response = client.post("/api/settings", json={_GPU: 0})
    assert response.status_code == 200, response.text
    assert (_saved(launch_document)[_GPU], _saved(launch_document)[_GPU_MARK]) == (0, 1)
    assert _in_force()[_GPU] == 0
    move = response.json()["changes"][_GPU]
    assert (move["old"], move["new"]) == (-1, 0), move
    _post_context_mode(launch_document)  # a later decision keeps the choice
    assert (_saved(launch_document)[_GPU], _saved(launch_document)[_GPU_MARK], _in_force()[_GPU]) == (0, 1, 0)


@pytest.mark.parametrize("chosen", [0, -1])
def test_a_partial_write_that_chooses_the_gpu_number_lands_it_with_its_marker(launch_document, chosen):
    """The partial writer lands the GPU marker with a GPU number it decides, as it lands the effort marker with the
    effort keys (``owner_authorship.landed_document``; Carbon r4 advisory 1): the old 0 chosen again and Auto alike
    stay the owner's on the next read; the same write of another key lands the read's Auto without the marker."""
    from ouroboros.gateway.owner_settings import _owner_update_settings, fields_on_saved_document

    launch_document.write_text(json.dumps({"TOTAL_BUDGET": 10, _GPU: 0}), encoding="utf-8")
    _owner_update_settings(fields_on_saved_document({"TOTAL_BUDGET": 20}))
    assert (_saved(launch_document)[_GPU], _GPU_MARK in _saved(launch_document)) == (-1, False)
    _owner_update_settings(fields_on_saved_document({_GPU: chosen}))
    saved = _saved(launch_document)
    assert (saved[_GPU], saved[_GPU_MARK], saved["TOTAL_BUDGET"], _in_force()[_GPU]) == (chosen, 1, 20, chosen)


def test_a_settings_save_of_another_value_keeps_the_saved_window_and_leaves_the_gpu_number_unchosen(monkeypatch,
                                                                                                  launch_document):
    """Saving only the budget writes only the budget (owner, 13.12.2026, #5044): the saved 16,384 window stays as saved,
    and the unmarked old 0, read as Auto, lands as Auto without its marker, as a decision leaves it. A save that names
    the GPU number lands it with its marker, which ends the one-time migration (owner, 29.11.2026). An environment that
    mirrors the old numbers moves neither, and each receipt names only what moved (Astra r4 C1)."""
    launch_document.write_text(json.dumps({"TOTAL_BUDGET": 10, _GPU: 0, _WINDOW: 16384}), encoding="utf-8")
    monkeypatch.setenv(_GPU, "0")
    monkeypatch.setenv(_WINDOW, "49152")
    client = TestClient(_settings_app(monkeypatch, launch_document))
    response = client.post("/api/settings", json={"TOTAL_BUDGET": 20})
    assert response.status_code == 200, response.text
    assert set(response.json()["changes"]) == {"TOTAL_BUDGET"}, response.json()["changes"]
    saved = _saved(launch_document)
    assert (saved[_GPU], _GPU_MARK in saved, saved[_WINDOW], saved["TOTAL_BUDGET"]) == (-1, False, 16384, 20), saved
    assert (_in_force()[_GPU], _in_force()[_WINDOW]) == (-1, 16384)
    chosen = client.post("/api/settings", json={_GPU: -1})
    assert chosen.status_code == 200 and _GPU not in chosen.json()["changes"], chosen.text
    saved = _saved(launch_document)
    assert (saved[_GPU], saved[_GPU_MARK], saved[_WINDOW], saved["TOTAL_BUDGET"]) == (-1, 1, 16384, 20), saved
    assert (_in_force()[_GPU], _in_force()[_WINDOW]) == (-1, 16384)


@pytest.mark.parametrize("window", [16384, 65536])
def test_a_saved_window_stays_as_saved_after_a_read_a_decision_and_a_save(monkeypatch, launch_document, window):
    """Only a document without a window opens at 80,000: a saved 16,384 or 65,536 is what the read, a partial write and
    a whole-document save keep (owner, 29.11.2026), with no marker of its own."""
    launch_document.write_text(json.dumps({"TOTAL_BUDGET": 10, _WINDOW: window}), encoding="utf-8")
    assert _in_force()[_WINDOW] == window
    _post_context_mode(launch_document)
    assert _saved(launch_document)[_WINDOW] == window and _in_force()[_WINDOW] == window
    response = TestClient(_settings_app(monkeypatch, launch_document)).post("/api/settings", json={"TOTAL_BUDGET": 20})
    assert response.status_code == 200, response.text
    assert _saved(launch_document)[_WINDOW] == window and _in_force()[_WINDOW] == window
    assert not [key for key in _saved(launch_document) if key.startswith("_local_context")]


def test_an_environment_gpu_number_counts_only_where_the_document_has_none(launch_document, monkeypatch):
    """The operator's environment value is in force over no document and over a document without the key; a decision
    writes neither the number nor the marker. A document's unmarked 0 outranks it and reads Auto (``config``'s order:
    a saved value first), so an environment that mirrors the old 0 cannot bring it back."""
    monkeypatch.setenv(_GPU, "12")
    assert _in_force()[_GPU] == 12  # no document yet
    launch_document.write_text(json.dumps({"TOTAL_BUDGET": 10}), encoding="utf-8")
    assert _in_force()[_GPU] == 12
    receipt = _post_context_mode(launch_document).json()["changes"]
    saved = _saved(launch_document)
    assert _GPU not in saved and _GPU_MARK not in saved and _GPU not in receipt and _in_force()[_GPU] == 12
    monkeypatch.setenv(_GPU, "0")
    launch_document.write_text(json.dumps({"TOTAL_BUDGET": 10, _GPU: 0}), encoding="utf-8")
    assert _in_force()[_GPU] == -1
