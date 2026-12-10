"""Dedicated tests for retired global processing preference (1A), concrete room copy-once (2A),
and data-driven empty-role inheritance (3A)."""
from __future__ import annotations

import json
import logging

import pytest

from ouroboros import composer_cognition, config, model_slots, projects_registry as projects, upgrade_notices
from ouroboros.model_slots import (
    MODEL_ACCOUNTS_KEY,
    MODEL_CONTEXT_WINDOWS_KEY,
    MODEL_CONTEXT_WINDOWS_KEY as WINDOWS,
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


def test_upgrade_migration_and_notice_preserve_unauthored_proposed_light_and_safety(isolated_runtime):  # noqa: F811
    """Default OpenRouter / single-direct installs omit OUROBOROS_MODEL_LIGHT (provider proposal supplies it).
    Retiring OUROBOROS_PROCESSING_PREFERENCE must keep Flex on Light & Safety and report accurate notices."""
    from ouroboros import upgrade_notices

    # 1. OpenRouter with unauthored Light (proposed openai/gpt-6-luna) -> Light & Safety keep Flex!
    raw_unauthored = {"OPENROUTER_API_KEY": "sk-or-test", "OUROBOROS_MODEL": MAIN_MODEL, GLOBAL: "economy"}
    eff = config.settings_of_document(raw_unauthored, present=True)
    assert eff["OUROBOROS_MODEL_LIGHT"]
    assert model_slots.resolve_processing_preference("main", settings=eff) == "economy"
    assert model_slots.resolve_processing_preference("light", settings=eff) == "economy"
    assert model_slots.resolve_processing_preference("safety", settings=eff) == "economy"
    notice = upgrade_notices.processing_preference_retired_notice(raw_unauthored, eff, {})
    assert "Light" in notice.split("kept Flex")[0]
    assert "Safety follows Light (Flex)" in notice
    assert "Web search on Auto" in notice

    # 2. Explicitly blank OUROBOROS_MODEL_LIGHT: "" follows Main without stamping a redundant light override.
    raw_blank_light = {**raw_unauthored, "OUROBOROS_MODEL_LIGHT": ""}
    eff_blank = config.settings_of_document(raw_blank_light, present=True)
    assert "light" not in json.loads(eff_blank[ROLES])
    assert model_slots.resolve_processing_preference("light", settings=eff_blank) == "economy"
    assert model_slots.resolve_processing_preference("safety", settings=eff_blank) == "economy"

    # 3. Legacy OUROBOROS_VISION_MODEL alias is promoted before migration so Vision keeps Flex.
    raw_legacy_vision = {**raw_blank_light, "OUROBOROS_VISION_MODEL": OTHER_MODEL}
    eff_vision = config.settings_of_document(raw_legacy_vision, present=True)
    assert json.loads(eff_vision[ROLES]).get("vision") == "economy"

    # 4. Main on Ultrafast: notice does not claim ordinary followers inherit Ultrafast.
    raw_ultra = {
        "OPENROUTER_API_KEY": "sk-or-test", "OUROBOROS_MODEL": MAIN_MODEL, "OUROBOROS_MODEL_LIGHT": "",
        GLOBAL: "economy", ROLES: json.dumps({"main": "ultrafast"}),
    }
    eff_ultra = config.settings_of_document(raw_ultra, present=True)
    notice_ultra = upgrade_notices.processing_preference_retired_notice(raw_ultra, eff_ultra, {})
    assert "Ultrafast is not inherited" in notice_ultra
    assert "Safety follows Main (Ultrafast)" in notice_ultra


def test_room_migration_guards_wrong_root_unreadable_settings_and_write_prologue(isolated_runtime, tmp_path):  # noqa: F811
    """ensure_project_processing_migrated never reads process settings for another root or stamps on read errors,
    and preserve_project_cognition completes pending room migration before save_settings drops the retired key."""
    from ouroboros import composer_cognition, projects_registry as projects
    from ouroboros.startup_migrations import watermarks

    # Alternate data root is neither migrated from process SETTINGS_PATH nor stamped complete.
    other_root = tmp_path / "other_install"
    other_root.mkdir()
    config.SETTINGS_PATH.write_text(json.dumps({"OUROBOROS_MODEL": MAIN_MODEL, GLOBAL: "fast"}), encoding="utf-8")
    assert composer_cognition.ensure_project_processing_migrated(other_root) == 0
    assert not watermarks(other_root).get("retired_global_processing_rooms_v1")

    # Unreadable settings.json leaves watermark unstamped so next boot retries.
    config.SETTINGS_PATH.write_text("{corrupt json", encoding="utf-8")
    assert composer_cognition.ensure_project_processing_migrated(isolated_runtime) == 0
    assert not watermarks(isolated_runtime).get("retired_global_processing_rooms_v1")

    # Recovery via write prologue: if startup migration had not stamped yet, save_settings migrates rooms first.
    config.SETTINGS_PATH.write_text(json.dumps({"OUROBOROS_MODEL": MAIN_MODEL, GLOBAL: "economy"}), encoding="utf-8")
    row = projects.create_project(isolated_runtime, "pending-room", origin="owner_ui")
    composer_cognition.update_project_processing_choice(isolated_runtime, row["id"], "")
    assert not watermarks(isolated_runtime).get("retired_global_processing_rooms_v1")
    config.save_settings({**config.load_settings(), "OWNER_NOTE": "triggers-prologue"})
    assert watermarks(isolated_runtime).get("retired_global_processing_rooms_v1") == 1
    migrated_row = projects.get_project(isolated_runtime, row["id"])
    assert migrated_row["processing_choice"] == "economy"


def test_main_chat_explicit_tier_seed_drops_on_room_model_switch_and_summary_projects_copied(isolated_runtime):  # noqa: F811
    """Main Chat's explicit ordinary tier copies to a new room with processing_choice_copied=True, is projected in
    projects_summary, and drops when switching models or rejoining Main; same-route assignment copies Main's tier."""
    from ouroboros import composer_cognition, projects_registry as projects

    save_owner({"OUROBOROS_MODEL": MAIN_MODEL, "OUROBOROS_MAIN_CHAT_PROCESSING": "fast"})
    created = projects.create_project(isolated_runtime, "from-chat-fast", origin="owner_ui")
    assert created["processing_choice"] == "fast" and created.get("processing_choice_copied") is True
    summary = {r["id"]: r for r in projects.projects_summary(isolated_runtime, limit=10)}[created["id"]]
    assert summary["processing_choice"] == "fast" and summary.get("processing_choice_copied") is True
    # Switching model drops the copied Fast seed.
    composer_cognition.update_project_model_choice(
        isolated_runtime, created["id"], {"kind": "model", "model": OTHER_MODEL, "use_local": False},
    )
    after = projects.get_project(isolated_runtime, created["id"])
    assert after.get("processing_choice", "") == "" and "processing_choice_copied" not in after
    # Explicit start assignment matching Main's exact route still copies Main's ordinary tier once.
    save_owner({"OUROBOROS_MODEL": MAIN_MODEL, "OUROBOROS_MAIN_CHAT_PROCESSING": "", ROLES: json.dumps({"main": "economy"})})
    same = composer_cognition.new_room_choice(
        config.load_settings(), assigned={"model_choice": {"kind": "model", "model": MAIN_MODEL, "use_local": False}},
    )
    assert same["processing_choice"] == "economy" and same["processing_choice_copied"] is True


def test_stateless_env_fallback_reaches_named_api_review_seat_and_headless_notice_logs_once(isolated_runtime, monkeypatch, caplog):  # noqa: F811
    """Named API review seats read the stateless env fallback when blank, and headless notice logs once across boots."""
    import logging
    from ouroboros import reviewer_slot_config, upgrade_notices
    from supervisor import state as sup_state

    subagents = json.dumps({
        "enabled": True,
        "items": [{"subagent_id": "rev1", "recommended_use": "review", "enabled": True,
                   "review_eligible": True, "route": {"kind": "api_model", "target_id": MAIN_MODEL}}],
    })
    save_owner({"OUROBOROS_MODEL": MAIN_MODEL, "OUROBOROS_SUBAGENTS": subagents})
    monkeypatch.setenv(GLOBAL, "standard")
    model_slots._ENV_RETIRED_PROCESSING_WARNED = False
    rows = reviewer_slot_config.review_pool_rows()
    assert len(rows) == 1 and rows[0].processing_preference == "standard"

    # Headless notice logs once across two boots while leaving owner chat notice eligible.
    sup_state.init_state()
    with caplog.at_level(logging.INFO, logger="ouroboros.upgrade_notices"):
        upgrade_notices.startup_upgrade_notices(config.load_settings())
        upgrade_notices.startup_upgrade_notices(config.load_settings())
    hits = [r.getMessage() for r in caplog.records if "OUROBOROS_PROCESSING_PREFERENCE=standard" in r.getMessage()]
    assert len(hits) == 1
    st = sup_state.load_state()
    assert st.get(upgrade_notices.PROCESSING_PREFERENCE_RETIRED_HEADLESS_LOGGED_KEY)
    assert not st.get(upgrade_notices.PROCESSING_PREFERENCE_RETIRED_NOTICE_KEY)


def test_inherited_vision_tier_and_window_do_not_leak_onto_other_physical_route(isolated_runtime):  # noqa: F811
    """Blank Vision inherits Main's Fast tier & manual window on Main's route, never onto a different direct model."""
    save_owner({
        "OUROBOROS_MODEL": MAIN_MODEL,
        "OUROBOROS_MODEL_VISION": "",
        ROLES: json.dumps({"main": "fast"}),
        WINDOWS: json.dumps({"main": 200000}),
    })
    # On Main's route: inherits both Fast and 200000.
    assert model_slots.resolve_processing_preference("vision", model=MAIN_MODEL, use_local=False) == "fast"
    assert model_slots.model_role_option(WINDOWS, "vision", model=MAIN_MODEL, use_local=False) == 200000
    # On a different physical route (e.g. vlm_query(model="openai::gpt-5-mini")): neither leaks!
    assert model_slots.resolve_processing_preference("vision", model="openai::gpt-5-mini", use_local=False) == ""
    assert model_slots.model_role_option(WINDOWS, "vision", model="openai::gpt-5-mini", use_local=False) == 0


def test_detached_main_chat_does_not_copy_main_tier_onto_new_room(isolated_runtime):  # noqa: F811
    """Detached Main Chat on its own model with blank tier does not copy Main's tier onto a new room
    even if the room's assigned start model matches Main's route."""
    settings = {
        "OUROBOROS_MODEL": MAIN_MODEL,
        ROLES: json.dumps({"main": "economy"}),
        "OUROBOROS_MAIN_CHAT_MODEL": OTHER_MODEL,
        "OUROBOROS_MAIN_CHAT_PROCESSING": "",
    }
    res = composer_cognition.new_room_choice(
        settings=settings,
        assigned={"model_choice": {"kind": "model", "model": MAIN_MODEL, "use_local": False}},
    )
    assert res["model_choice"] == {"kind": "model", "model": MAIN_MODEL, "use_local": False}
    assert "processing_choice" not in res and "processing_choice_copied" not in res
    # Positive direction: when Main Chat follows Main (blank), starting on Main's route DOES copy Main's tier once.
    following = composer_cognition.new_room_choice(
        settings={**settings, "OUROBOROS_MAIN_CHAT_MODEL": ""},
        assigned={"model_choice": {"kind": "model", "model": MAIN_MODEL, "use_local": False}},
    )
    assert following["processing_choice"] == "economy" and following["processing_choice_copied"] is True


def test_model_waitable_reads_use_local_lane_for_local_main_follower(isolated_runtime):  # noqa: F811
    """@model_waitable binds ``use_local`` (not ``use_local_model``) so local followers keep inherited tier."""
    from ouroboros.model_wait import model_waitable

    save_owner({
        "OUROBOROS_MODEL": "local-qwen",
        "USE_LOCAL_MAIN": True,
        "OUROBOROS_MODEL_LIGHT": "",
        "USE_LOCAL_LIGHT": True,
        ROLES: json.dumps({"main": "fast"}),
    })
    seen = {}

    class DummyClient:
        @model_waitable
        def send(self, *, model="", model_role="light", processing_preference=None, use_local=False):
            seen["tier"] = processing_preference
            return processing_preference

    assert DummyClient().send(model="local-qwen", model_role="light", use_local=True) == "fast"
    assert seen["tier"] == "fast"


def test_split_path_deferred_recovery_and_corrupt_registry_room_migration(isolated_runtime, tmp_path, monkeypatch):  # noqa: F811
    """Room migration handles split SETTINGS_PATH/DATA_DIR, recoverable primary projects.json loss across a
    settings write, and corrupt-registry containment without blocking unrelated settings saves."""
    from ouroboros.startup_migrations import watermarks

    # 1. Split settings path (settings.json outside DATA_DIR) migrates rooms under DATA_DIR.
    split_cfg_dir = tmp_path / "split_cfg"
    split_cfg_dir.mkdir()
    split_data_dir = tmp_path / "split_data"
    split_data_dir.mkdir()
    monkeypatch.setattr(config, "DATA_DIR", split_data_dir)
    monkeypatch.setattr(config, "SETTINGS_PATH", split_cfg_dir / "settings.json")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(split_data_dir))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(split_cfg_dir / "settings.json"))
    room = projects.create_project(split_data_dir, "split-room", origin="owner_ui")
    composer_cognition.update_project_model_choice(
        split_data_dir, room["id"], {"kind": "model", "model": OTHER_MODEL, "use_local": False},
    )
    (split_cfg_dir / "settings.json").write_text(
        json.dumps({"OUROBOROS_MODEL": MAIN_MODEL, GLOBAL: "economy"}), encoding="utf-8",
    )
    config.save_settings({**config.load_settings(), "OUROBOROS_MODEL": MAIN_MODEL})
    reloaded = projects.get_project(split_data_dir, room["id"], strict=True)
    assert reloaded["processing_choice"] == "economy"
    assert watermarks(split_data_dir).get("retired_global_processing_rooms_v1") == 1

    # 2. Recoverable missing primary projects.json: settings write records pending tier; after recovery, boot finishes!
    rec_dir = tmp_path / "rec_data"
    rec_dir.mkdir()
    monkeypatch.setattr(config, "DATA_DIR", rec_dir)
    monkeypatch.setattr(config, "SETTINGS_PATH", rec_dir / "settings.json")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(rec_dir))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(rec_dir / "settings.json"))
    rec_room = projects.create_project(rec_dir, "recovered-room", origin="owner_ui")
    composer_cognition.update_project_model_choice(
        rec_dir, rec_room["id"], {"kind": "model", "model": OTHER_MODEL, "use_local": False},
    )
    reg_path = rec_dir / "state" / "projects.json"
    saved_reg_bytes = reg_path.read_text(encoding="utf-8")
    backup_dir = rec_dir / "state" / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    (backup_dir / "projects.json.bak").write_text(saved_reg_bytes, encoding="utf-8")
    reg_path.unlink()
    (rec_dir / "settings.json").write_text(
        json.dumps({"OUROBOROS_MODEL": MAIN_MODEL, GLOBAL: "standard"}), encoding="utf-8",
    )
    # Settings write purges OUROBOROS_PROCESSING_PREFERENCE while primary projects.json is missing.
    config.save_settings({**config.load_settings(), "OUROBOROS_MODEL": MAIN_MODEL})
    assert not watermarks(rec_dir).get("retired_global_processing_rooms_v1")
    assert watermarks(rec_dir).get("retired_global_processing_rooms_pending") == "standard"
    # Registry is later restored from backup; next boot completes room migration using the pending watermark!
    reg_path.write_text(saved_reg_bytes, encoding="utf-8")
    assert composer_cognition.ensure_project_processing_migrated(rec_dir) == 1
    assert projects.get_project(rec_dir, rec_room["id"], strict=True)["processing_choice"] == "standard"
    assert watermarks(rec_dir).get("retired_global_processing_rooms_v1") == 1
    assert watermarks(rec_dir).get("retired_global_processing_rooms_pending") == ""

    # 3. Corrupt projects.json does not abort an unrelated settings write and preserves pending tier.
    bad_dir = tmp_path / "bad_data"
    bad_dir.mkdir()
    monkeypatch.setattr(config, "DATA_DIR", bad_dir)
    monkeypatch.setattr(config, "SETTINGS_PATH", bad_dir / "settings.json")
    (bad_dir / "state").mkdir(parents=True, exist_ok=True)
    (bad_dir / "state" / "projects.json").write_text("{corrupt", encoding="utf-8")
    (bad_dir / "settings.json").write_text(
        json.dumps({"OUROBOROS_MODEL": MAIN_MODEL, GLOBAL: "fast"}), encoding="utf-8",
    )
    config.save_settings({**config.load_settings(), "OUROBOROS_MODEL": MAIN_MODEL})
    assert not watermarks(bad_dir).get("retired_global_processing_rooms_v1")
    assert watermarks(bad_dir).get("retired_global_processing_rooms_pending") == "fast"


def test_env_authored_role_slot_preserves_retired_global_processing_on_upgrade(isolated_runtime, monkeypatch):  # noqa: F811
    """An operator env var setting OUROBOROS_MODEL_LIGHT on a multi-direct install with a disk retired global tier
    keeps that tier on Light (and Safety following Light), matching the upgrade notice."""
    doc = {
        "OPENAI_API_KEY": "sk-openai-test",
        "ANTHROPIC_API_KEY": "sk-ant-test",
        "OUROBOROS_MODEL": "anthropic::claude-sonnet-4-5",
        GLOBAL: "fast",
    }
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "openai::gpt-5-mini")
    effective = config.settings_of_document(doc, present=True)
    assert resolve_processing_preference("main", settings=effective) == "fast"
    assert resolve_processing_preference("light", settings=effective) == "fast"
    assert resolve_processing_preference("safety", settings=effective) == "fast"
    msg = upgrade_notices.processing_preference_retired_notice(doc, effective, {})
    assert "Light" in msg and "Fast" in msg


def test_round3_edge_hardening_split_stale_sibling_concurrent_race_torn_watermark_and_partial_owner_write(
    isolated_runtime, tmp_path, monkeypatch,  # noqa: F811
):
    """Covers Astra R3 C3 (concurrent save between boot watermark and settings read), C5 (partial owner edit
    preserving env-selected Vision tier without persisting model ID), Reg #1 (split install with stale state/
    beside settings.json), and torn state/migrations.json retaining the retired key on disk."""
    from ouroboros.gateway.owner_settings import _owner_update_settings
    from ouroboros.startup_migrations import watermarks

    # 1. Split install WITH a stale state/projects.json beside settings.json must migrate DATA_DIR, not sibling!
    cfg_dir = tmp_path / "split_stale_cfg"
    stale_data = cfg_dir
    active_data = tmp_path / "split_active_data"
    cfg_dir.mkdir()
    active_data.mkdir()
    stale_room = projects.create_project(stale_data, "stale-room", origin="owner_ui")
    composer_cognition.update_project_model_choice(
        stale_data, stale_room["id"], {"kind": "model", "model": OTHER_MODEL, "use_local": False},
    )
    active_room = projects.create_project(active_data, "active-room", origin="owner_ui")
    composer_cognition.update_project_model_choice(
        active_data, active_room["id"], {"kind": "model", "model": OTHER_MODEL, "use_local": False},
    )
    monkeypatch.setattr(config, "DATA_DIR", active_data)
    monkeypatch.setattr(config, "SETTINGS_PATH", cfg_dir / "settings.json")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(active_data))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(cfg_dir / "settings.json"))
    (cfg_dir / "settings.json").write_text(
        json.dumps({"OUROBOROS_MODEL": MAIN_MODEL, GLOBAL: "standard"}), encoding="utf-8",
    )
    config.save_settings({**config.load_settings(), "OUROBOROS_MODEL": MAIN_MODEL})
    assert projects.get_project(active_data, active_room["id"], strict=True)["processing_choice"] == "standard"
    assert not projects.get_project(stale_data, stale_room["id"], strict=True).get("processing_choice")

    # 2. Torn state/migrations.json during unrelated owner write: edit lands AND retired key stays on disk
    #    until migrations.json is repaired on next healthy boot.
    torn_dir = tmp_path / "torn_wm"
    torn_dir.mkdir()
    monkeypatch.setattr(config, "DATA_DIR", torn_dir)
    monkeypatch.setattr(config, "SETTINGS_PATH", torn_dir / "settings.json")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(torn_dir))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(torn_dir / "settings.json"))
    torn_room = projects.create_project(torn_dir, "torn-room", origin="owner_ui")
    composer_cognition.update_project_model_choice(
        torn_dir, torn_room["id"], {"kind": "model", "model": OTHER_MODEL, "use_local": False},
    )
    (torn_dir / "state" / "migrations.json").write_text("{torn", encoding="utf-8")
    (torn_dir / "settings.json").write_text(
        json.dumps({"OUROBOROS_MODEL": MAIN_MODEL, GLOBAL: "standard"}), encoding="utf-8",
    )
    _owner_update_settings(lambda d: {**d, "OUROBOROS_MAX_WORKERS": 3}, drive_root=torn_dir)
    on_disk = json.loads((torn_dir / "settings.json").read_text(encoding="utf-8"))
    assert on_disk["OUROBOROS_MAX_WORKERS"] == 3 and on_disk[GLOBAL] == "standard"
    # After boot resets torn migrations.json, room migration runs cleanly and migrates torn_room!
    (torn_dir / "state" / "migrations.json").write_text("{}", encoding="utf-8")
    assert composer_cognition.ensure_project_processing_migrated(torn_dir) == 1
    assert projects.get_project(torn_dir, torn_room["id"], strict=True)["processing_choice"] == "standard"

    # 3. Concurrent settings save between boot's initial watermark read and settings.json read:
    #    boot re-reads watermarks after settings.json and never stamps v1=1 over pending.
    race_dir = tmp_path / "race_boot"
    race_dir.mkdir()
    monkeypatch.setattr(config, "DATA_DIR", race_dir)
    monkeypatch.setattr(config, "SETTINGS_PATH", race_dir / "settings.json")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(race_dir))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(race_dir / "settings.json"))
    race_room = projects.create_project(race_dir, "race-room", origin="owner_ui")
    composer_cognition.update_project_model_choice(
        race_dir, race_room["id"], {"kind": "model", "model": OTHER_MODEL, "use_local": False},
    )
    reg_file = race_dir / "state" / "projects.json"
    saved_reg = reg_file.read_text(encoding="utf-8")
    (race_dir / "state" / "backups").mkdir(parents=True, exist_ok=True)
    (race_dir / "state" / "backups" / "projects.json.bak").write_text(saved_reg, encoding="utf-8")
    reg_file.unlink()
    (race_dir / "settings.json").write_text(
        json.dumps({"OUROBOROS_MODEL": MAIN_MODEL, GLOBAL: "standard"}), encoding="utf-8",
    )
    from ouroboros import settings_integrity as _si
    real_read = _si.read_settings_json_strict
    raced = {"done": False}
    def racing_read(path, *a, **k):
        if not raced["done"]:
            raced["done"] = True
            # Overlapping settings save happens right after boot read initial watermarks!
            config.save_settings({**config.load_settings(), "OUROBOROS_MODEL": MAIN_MODEL})
        return real_read(path, *a, **k)
    monkeypatch.setattr(_si, "read_settings_json_strict", racing_read)
    assert composer_cognition.ensure_project_processing_migrated(race_dir) == 0
    assert not watermarks(race_dir).get("retired_global_processing_rooms_v1")
    assert watermarks(race_dir).get("retired_global_processing_rooms_pending") == "standard"
    monkeypatch.setattr(_si, "read_settings_json_strict", real_read)
    reg_file.write_text(saved_reg, encoding="utf-8")
    assert composer_cognition.ensure_project_processing_migrated(race_dir) == 1
    assert projects.get_project(race_dir, race_room["id"], strict=True)["processing_choice"] == "standard"

    # 4. Partial owner write (OUROBOROS_MAX_WORKERS) preserves env-selected Vision tier without writing model ID.
    env_dir = tmp_path / "env_partial"
    env_dir.mkdir()
    monkeypatch.setattr(config, "DATA_DIR", env_dir)
    monkeypatch.setattr(config, "SETTINGS_PATH", env_dir / "settings.json")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(env_dir))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(env_dir / "settings.json"))
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", "openai::gpt-5-mini")
    (env_dir / "settings.json").write_text(
        json.dumps({"OPENAI_API_KEY": "sk-o", "ANTHROPIC_API_KEY": "sk-a",
                    "OUROBOROS_MODEL": "anthropic::claude-sonnet-4-5", GLOBAL: "standard"}),
        encoding="utf-8",
    )
    _owner_update_settings(lambda d: {**d, "OUROBOROS_MAX_WORKERS": 4}, drive_root=env_dir)
    saved_env_doc = json.loads((env_dir / "settings.json").read_text(encoding="utf-8"))
    assert GLOBAL not in saved_env_doc and "OUROBOROS_MODEL_VISION" not in saved_env_doc
    after = config.load_settings()
    assert resolve_processing_preference("vision", settings=after) == "standard"
