"""Dedicated tests for retired global processing preference (1A), concrete room copy-once (2A),
and data-driven empty-role inheritance (3A)."""
from __future__ import annotations

import json
import logging

import pytest

from ouroboros import composer_cognition, config, projects_registry as projects, upgrade_notices
from ouroboros.model_slots import (
    MODEL_ACCOUNTS_KEY,
    MODEL_CONTEXT_WINDOWS_KEY,
    MODEL_PROCESSING_PREFERENCES_KEY as ROLES,
    PROCESSING_PREFERENCE_KEY as GLOBAL,
    ROLE_FOLLOWS,
    migrate_retired_processing_preference,
    model_role_option,
    resolve_processing_preference,
)
from tests._task_settings_helpers import isolated_runtime, save_owner  # noqa: F401

MAIN_MODEL = "openrouter::google/gemini-4-neon"
OTHER_MODEL = "anthropic::claude-opus-5-5"
SUB_MAIN = "claudexor::codex=gpt-6.2-astra"


# --- 3A: Data-driven empty-role inheritance (ROLE_FOLLOWS) --------------------------------------------------------


@pytest.mark.parametrize("role", ["light", "vision", "consciousness"])
@pytest.mark.parametrize("tier", ["economy", "fast", "standard"])
def test_empty_following_roles_inherit_ordinary_tier_and_manual_window_not_account(role, tier):
    settings = {
        "OUROBOROS_MODEL": SUB_MAIN,
        MODEL_ACCOUNTS_KEY: json.dumps({"main": "acc-main"}),
        MODEL_CONTEXT_WINDOWS_KEY: json.dumps({"main": 262144}),
        ROLES: json.dumps({"main": tier}),
    }
    assert ROLE_FOLLOWS[role] == "main"
    assert model_role_option(ROLES, role, settings=settings) == tier
    assert resolve_processing_preference(role, settings=settings) == tier
    assert model_role_option(MODEL_CONTEXT_WINDOWS_KEY, role, settings=settings) == 262144
    # Subscription account pin stays role-owned (Auto) for Light / Vision / Consciousness.
    assert model_role_option(MODEL_ACCOUNTS_KEY, role, settings=settings) == ""


@pytest.mark.parametrize("role", ["light", "vision", "consciousness"])
def test_empty_following_roles_never_inherit_main_ultrafast_while_safety_keeps_it(role):
    settings = {
        "OUROBOROS_MODEL": SUB_MAIN,
        MODEL_ACCOUNTS_KEY: json.dumps({"main": "acc-main"}),
        ROLES: json.dumps({"main": "ultrafast"}),
    }
    assert model_role_option(ROLES, role, settings=settings) == ""
    assert resolve_processing_preference(role, settings=settings) == ""
    assert model_role_option(ROLES, "safety", settings=settings) == "ultrafast"
    assert model_role_option(MODEL_ACCOUNTS_KEY, "safety", settings=settings) == "acc-main"


@pytest.mark.parametrize("role,slot_key", [
    ("light", "OUROBOROS_MODEL_LIGHT"),
    ("vision", "OUROBOROS_MODEL_VISION"),
    ("consciousness", "OUROBOROS_MODEL_CONSCIOUSNESS"),
])
def test_explicit_model_breaks_tier_and_window_inheritance(role, slot_key):
    settings = {
        "OUROBOROS_MODEL": MAIN_MODEL,
        slot_key: OTHER_MODEL,
        MODEL_CONTEXT_WINDOWS_KEY: json.dumps({"main": 262144}),
        ROLES: json.dumps({"main": "economy"}),
    }
    assert model_role_option(ROLES, role, settings=settings) == ""
    assert model_role_option(MODEL_CONTEXT_WINDOWS_KEY, role, settings=settings) == 0


def test_local_lane_break_stops_inheritance_including_safety_over_local_light():
    settings = {
        "OUROBOROS_MODEL": SUB_MAIN,
        "USE_LOCAL_MAIN": False,
        "USE_LOCAL_LIGHT": True,
        "USE_LOCAL_CONSCIOUSNESS": True,
        MODEL_ACCOUNTS_KEY: json.dumps({"main": "acc-main"}),
        MODEL_CONTEXT_WINDOWS_KEY: json.dumps({"main": 262144}),
        ROLES: json.dumps({"main": "economy"}),
    }
    assert model_role_option(ROLES, "light", settings=settings) == ""
    assert model_role_option(MODEL_CONTEXT_WINDOWS_KEY, "light", settings=settings) == 0
    assert model_role_option(ROLES, "consciousness", settings=settings) == ""
    assert model_role_option(MODEL_CONTEXT_WINDOWS_KEY, "consciousness", settings=settings) == 0
    # Safety follows Light; Light broke to local lane under cloud Main -> Safety must not leak Main's cloud window/pin/tier.
    assert model_role_option(ROLES, "safety", settings=settings) == ""
    assert model_role_option(MODEL_CONTEXT_WINDOWS_KEY, "safety", settings=settings) == 0
    assert model_role_option(MODEL_ACCOUNTS_KEY, "safety", settings=settings) == ""


def test_same_local_lane_inherits_manual_window_and_ordinary_tier():
    settings = {
        "OUROBOROS_MODEL": "qwen3",
        "USE_LOCAL_MAIN": True,
        "USE_LOCAL_LIGHT": True,
        MODEL_CONTEXT_WINDOWS_KEY: json.dumps({"main": 131072}),
        ROLES: json.dumps({"main": "economy"}),
    }
    assert model_role_option(MODEL_CONTEXT_WINDOWS_KEY, "light", settings=settings) == 131072
    assert model_role_option(ROLES, "light", settings=settings) == "economy"
    assert model_role_option(MODEL_CONTEXT_WINDOWS_KEY, "safety", settings=settings) == 131072


@pytest.mark.parametrize("role", ["websearch", "fallback:0", "lead", "deep_review", "subagent:critic", "reviewer:a"])
def test_non_following_roles_never_walk_role_follows(role):
    settings = {
        "OUROBOROS_MODEL": MAIN_MODEL,
        "OUROBOROS_MODEL_FALLBACKS": OTHER_MODEL,
        MODEL_CONTEXT_WINDOWS_KEY: json.dumps({"main": 262144}),
        ROLES: json.dumps({"main": "economy"}),
    }
    assert role not in ROLE_FOLLOWS
    assert model_role_option(ROLES, role, settings=settings) == ""
    assert model_role_option(MODEL_CONTEXT_WINDOWS_KEY, role, settings=settings) == 0


# --- 1A: Retirement, read-side migration, room migration, owner notice, Docker env fallback ----------------------


def test_migrate_retired_processing_preference_rules_and_idempotency():
    doc = {
        "OUROBOROS_MODEL": MAIN_MODEL,
        "OUROBOROS_MODEL_LIGHT": OTHER_MODEL,  # explicit model -> gets legacy tier
        "OUROBOROS_MODEL_VISION": "",  # empty -> follows Main, no redundant write needed
        "USE_LOCAL_CONSCIOUSNESS": True,  # local break under cloud Main -> gets legacy tier
        "OUROBOROS_MAIN_CHAT_MODEL": OTHER_MODEL,  # concrete Main Chat -> gets legacy tier
        "OUROBOROS_MODEL_FALLBACKS": OTHER_MODEL,  # fallbacks untouched
        ROLES: json.dumps({"fallback": [""]}),
        GLOBAL: "economy",
    }
    assert migrate_retired_processing_preference(doc) is True
    assert GLOBAL not in doc
    migrated = json.loads(doc[ROLES])
    assert migrated == {"main": "economy", "light": "economy", "consciousness": "economy", "fallback": [""]}
    assert doc["OUROBOROS_MAIN_CHAT_PROCESSING"] == "economy"
    # Idempotent on re-read.
    snapshot = dict(doc)
    assert migrate_retired_processing_preference(doc) is False
    assert doc == snapshot


def test_migrate_retired_processing_preference_keeps_existing_tiers_and_leaves_invalid_to_purge():
    doc = {
        "OUROBOROS_MODEL": MAIN_MODEL,
        "OUROBOROS_MODEL_LIGHT": OTHER_MODEL,
        "OUROBOROS_MAIN_CHAT_MODEL": OTHER_MODEL,
        "OUROBOROS_MAIN_CHAT_PROCESSING": "fast",
        ROLES: json.dumps({"main": "standard", "light": "fast"}),
        GLOBAL: "economy",
    }
    assert migrate_retired_processing_preference(doc) is True
    assert GLOBAL not in doc
    assert json.loads(doc[ROLES]) == {"main": "standard", "light": "fast"}
    assert doc["OUROBOROS_MAIN_CHAT_PROCESSING"] == "fast"

    # Invalid value stays in raw dict for retired-key purge + successor reporting.
    bad = {"OUROBOROS_MODEL": MAIN_MODEL, GLOBAL: "9999"}
    assert migrate_retired_processing_preference(bad) is False
    assert GLOBAL in bad
    normalized = config.normalize_settings_raw(dict(bad))
    assert GLOBAL not in normalized
    assert "OUROBOROS_MODEL_PROCESSING_PREFERENCES" in config.RETIRED_SETTING_SUCCESSORS[GLOBAL]


def test_startup_project_room_migration_runs_once_for_concrete_active_rooms(isolated_runtime):  # noqa: F811
    root = isolated_runtime
    save_owner({"OUROBOROS_MODEL": MAIN_MODEL})
    # Create concrete, following, explicit-tier, and deleting rooms.
    projects.create_project(root, "concrete-blank", origin="owner_ui")
    projects.create_project(root, "concrete-explicit", origin="owner_ui")
    projects.create_project(root, "following-main", origin="owner_ui")
    projects.create_project(root, "closing-room", origin="owner_ui")
    composer_cognition.update_project_processing_choice(root, "concrete-explicit", "fast")
    composer_cognition.update_project_model_choice(root, "following-main", composer_cognition.MAIN_REFERENCE)
    projects.begin_project_deletion(root, "closing-room")
    # Simulate an upgrading install's on-disk settings.json still holding the retired global key.
    raw = json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8"))
    raw[GLOBAL] = "economy"
    config.SETTINGS_PATH.write_text(json.dumps(raw), encoding="utf-8")

    migrated = composer_cognition.ensure_project_processing_migrated(root)
    assert migrated == 1
    rows = {r["id"]: r for r in json.loads((root / "state/projects.json").read_text(encoding="utf-8"))["projects"]}
    assert rows["concrete-blank"]["processing_choice"] == "economy"
    assert rows["concrete-explicit"]["processing_choice"] == "fast"
    assert "processing_choice" not in rows["following-main"]
    assert "processing_choice" not in rows["closing-room"]
    stamp = json.loads((root / "state/migrations.json").read_text(encoding="utf-8"))
    assert "retired_global_processing_rooms_v1" in stamp

    # Owner clears concrete-blank later -> second startup does NOT re-migrate it.
    composer_cognition.update_project_processing_choice(root, "concrete-blank", "")
    assert composer_cognition.ensure_project_processing_migrated(root) == 0
    rows_after = {r["id"]: r for r in json.loads((root / "state/projects.json").read_text(encoding="utf-8"))["projects"]}
    assert "processing_choice" not in rows_after["concrete-blank"]


def test_retired_processing_notice_emits_once_and_logs_headless(isolated_runtime, caplog):  # noqa: F811
    # Fresh install without retired key or env -> silent.
    assert upgrade_notices.processing_preference_retired_notice(
        {"OUROBOROS_MODEL": MAIN_MODEL}, {"OUROBOROS_MODEL": MAIN_MODEL}, {},
    ) == ""
    # Upgrading install where Main differed from retired global -> explicit notice.
    text = upgrade_notices.processing_preference_retired_notice(
        {"OUROBOROS_MODEL": MAIN_MODEL, ROLES: json.dumps({"main": "economy"}), GLOBAL: "standard"},
        {"OUROBOROS_MODEL": MAIN_MODEL, ROLES: json.dumps({"main": "economy"})},
        {},
    )
    assert "retired" in text.lower() and "Main" in text and "Standard" in text

    # Headless startup (no owner_chat_id) logs via startup_upgrade_notices without crashing.
    raw = json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8")) if config.SETTINGS_PATH.exists() else {}
    raw.update({"OUROBOROS_MODEL": MAIN_MODEL, GLOBAL: "economy"})
    config.SETTINGS_PATH.write_text(json.dumps(raw), encoding="utf-8")
    with caplog.at_level(logging.INFO):
        upgrade_notices.startup_upgrade_notices(config.load_settings())
    assert "retired" in caplog.text.lower()


def test_stateless_env_fallback_sits_strictly_below_role_inheritance(isolated_runtime, monkeypatch, caplog):  # noqa: F811
    import ouroboros.model_slots as ms

    save_owner({"OUROBOROS_MODEL": MAIN_MODEL, ROLES: json.dumps({"main": "economy"})})
    monkeypatch.setattr(ms, "_ENV_RETIRED_PROCESSING_WARNED", False)
    monkeypatch.setenv(GLOBAL, "standard")
    with caplog.at_level(logging.WARNING):
        # Empty Consciousness inherits Main's Flex (economy), NOT the retired env var.
        assert resolve_processing_preference("consciousness") == "economy"
        # Independent lead falls back to retired env var and logs deprecation once.
        assert resolve_processing_preference("lead") == "standard"
        assert resolve_processing_preference("lead") == "standard"
    warnings = [rec for rec in caplog.records if GLOBAL in rec.getMessage()]
    assert len(warnings) == 1


# --- 2A: Concrete room copy-once and 1-tap drop -------------------------------------------------------------------


def test_new_room_copies_main_ordinary_tier_once_and_drops_on_model_switch(isolated_runtime):  # noqa: F811
    root = isolated_runtime
    save_owner({"OUROBOROS_MODEL": MAIN_MODEL, ROLES: json.dumps({"main": "economy"})})
    # Main Chat follows Main (= Flex) -> new room copies Flex and stamps processing_choice_copied.
    made = projects.create_project(root, "seeded-flex", origin="owner_ui")
    assert made["processing_choice"] == "economy"
    assert made["processing_choice_copied"] is True
    assert composer_cognition.saved_choice(root, "seeded-flex")["processing_choice_copied"] is True

    # 1-tap return to Main drops the copied seed.
    composer_cognition.update_project_model_choice(root, "seeded-flex", composer_cognition.MAIN_REFERENCE)
    row = projects.get_project(root, "seeded-flex")
    assert "processing_choice" not in row and "processing_choice_copied" not in row

    # Switching to another model also drops the copied seed; re-confirming same model keeps it.
    made2 = projects.create_project(root, "seeded-switch", origin="owner_ui")
    assert made2["processing_choice"] == "economy" and made2["processing_choice_copied"] is True
    composer_cognition.update_project_model_choice(
        root, "seeded-switch", {"kind": "model", "model": MAIN_MODEL, "use_local": False},
    )
    assert projects.get_project(root, "seeded-switch")["processing_choice"] == "economy"
    composer_cognition.update_project_model_choice(
        root, "seeded-switch", {"kind": "model", "model": OTHER_MODEL, "use_local": False},
    )
    row2 = projects.get_project(root, "seeded-switch")
    assert "processing_choice" not in row2 and "processing_choice_copied" not in row2

    # Explicitly choosing a tier clears processing_choice_copied so it survives later model switches.
    made3 = projects.create_project(root, "explicit-survives", origin="owner_ui")
    assert made3["processing_choice_copied"] is True
    composer_cognition.update_project_processing_choice(root, "explicit-survives", "economy")
    assert "processing_choice_copied" not in projects.get_project(root, "explicit-survives")
    composer_cognition.update_project_model_choice(
        root, "explicit-survives", {"kind": "model", "model": OTHER_MODEL, "use_local": False},
    )
    assert projects.get_project(root, "explicit-survives")["processing_choice"] == "economy"


def test_new_room_never_copies_ultrafast_or_main_tier_onto_unrelated_start_model(isolated_runtime):  # noqa: F811
    # Ultrafast on Main (already confirmed in saved settings) is never copied into a new room.
    config.SETTINGS_PATH.write_text(
        json.dumps({"OUROBOROS_MODEL": MAIN_MODEL, ROLES: json.dumps({"main": "ultrafast"})}),
        encoding="utf-8",
    )
    assert "processing_choice" not in composer_cognition.new_room_choice(config.load_settings())

    # Ordinary tier on Main is NOT copied when caller explicitly starts the room on an unrelated model.
    save_owner({"OUROBOROS_MODEL": MAIN_MODEL, ROLES: json.dumps({"main": "economy"})})
    unrelated = composer_cognition.new_room_choice(
        config.load_settings(), assigned={"model_choice": {"kind": "model", "model": OTHER_MODEL, "use_local": False}},
    )
    assert unrelated["model_choice"] == {"kind": "model", "model": OTHER_MODEL, "use_local": False}
    assert "processing_choice" not in unrelated


def test_unrelated_settings_update_on_upgrading_install_does_not_trip_safety_guard(isolated_runtime):  # noqa: F811
    """An unmigrated settings.json carrying retired OUROBOROS_PROCESSING_PREFERENCE must not raise
    SupervisorOwnerRefusal when an ordinary settings update writes an unrelated key."""
    from ouroboros.gateway.owner_settings import _owner_update_settings

    config.SETTINGS_PATH.write_text(json.dumps({
        "OUROBOROS_MODEL": MAIN_MODEL,
        "OUROBOROS_MODEL_LIGHT": OTHER_MODEL,
        GLOBAL: "economy",
    }), encoding="utf-8")
    _owner_update_settings(lambda live: {**live, "OWNER_NOTE": "ok"})
    saved = json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8"))
    assert saved["OWNER_NOTE"] == "ok"
    assert GLOBAL not in saved
    assert json.loads(saved[ROLES]) == {"main": "economy", "light": "economy"}
