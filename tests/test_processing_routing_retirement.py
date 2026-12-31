"""Dedicated tests for retired global processing preference (1A), concrete room copy-once (2A),
and data-driven empty-role inheritance (3A)."""
from __future__ import annotations

import json
import logging
import re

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
from tests._task_settings_helpers import isolated_runtime, save_owner, save_role_choices  # noqa: F401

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
    save_owner({"OUROBOROS_MODEL": MAIN_MODEL, "OPENROUTER_API_KEY": "fictional-key"})
    # Create concrete, following, explicit-tier, and deleting rooms.
    projects.create_project(root, "concrete-blank", origin="owner_ui")
    projects.create_project(root, "concrete-explicit", origin="owner_ui")
    projects.create_project(root, "following-main", origin="owner_ui")
    projects.create_project(root, "closing-room", origin="owner_ui")
    shown = composer_cognition.project_processing_fields(projects.get_project(root, "concrete-explicit"))
    composer_cognition.update_project_processing_choice(root, "concrete-explicit", "fast",
                                                         if_target=shown["processing_target"])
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
    assert rows["concrete-explicit"]["processing_choice"] == ""
    assert rows["concrete-explicit"]["processing_accelerated"]["tier"] == "fast"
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
    # No tier map was chosen: the old tier stays, so a launch map later still comes first.
    assert saved[GLOBAL] == "economy" and ROLES not in saved
    assert json.loads(config.load_settings()[ROLES]) == {"main": "economy", "light": "economy"}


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
    for pid in ("pending-room", "chose-model"):
        projects.create_project(isolated_runtime, pid, origin="owner_ui", settings={"OUROBOROS_MODEL": MAIN_MODEL})
    composer_cognition.update_project_model_choice(isolated_runtime, "chose-model", {"kind": "model", "model": OTHER_MODEL})
    projects.create_project(isolated_runtime, "cleared", origin="owner_ui")
    composer_cognition.update_project_processing_choice(isolated_runtime, "cleared", "")
    assert not watermarks(isolated_runtime).get("retired_global_processing_rooms_v1")
    config.save_settings({**config.load_settings(), "OWNER_NOTE": "triggers-prologue"})
    assert watermarks(isolated_runtime).get("retired_global_processing_rooms_v1") == 1
    for pid in ("pending-room", "chose-model"):
        assert projects.get_project(isolated_runtime, pid)["processing_choice"] == "economy"
    assert not projects.get_project(isolated_runtime, "cleared").get("processing_choice")


def test_main_chat_explicit_tier_seed_drops_on_room_model_switch_and_summary_projects_copied(isolated_runtime):  # noqa: F811
    """Main Chat's explicit ordinary tier copies to a new room with processing_choice_copied=True, is projected in
    projects_summary, and drops when switching models or rejoining Main; same-route assignment copies Main's tier."""
    from ouroboros import composer_cognition, projects_registry as projects

    from ouroboros.gateway.owner_effort import write_main_chat_processing

    save_owner({"OUROBOROS_MODEL": MAIN_MODEL, "OPENROUTER_API_KEY": "synthetic"})
    shown = composer_cognition.main_chat_choice(withheld=True)
    write_main_chat_processing(None, "fast", if_target=shown["processing_target"])
    created = projects.create_project(isolated_runtime, "from-chat-fast", origin="owner_ui")
    assert created["processing_choice"] == "" and created.get("processing_choice_copied") is True
    assert created["processing_accelerated"]["chosen_on"] == [MAIN_MODEL, False]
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
        "OPENROUTER_API_KEY": "sk-or-test",
        "OUROBOROS_MODEL": MAIN_MODEL,
        "OUROBOROS_MODEL_VISION": "",
        ROLES: json.dumps({"main": "fast"}),
        WINDOWS: json.dumps({"main": 200000}),
    })
    assert model_slots.resolve_processing_preference("vision", model=MAIN_MODEL, use_local=False) == ""
    save_role_choices({"main": (MAIN_MODEL, False)})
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
    save_role_choices({"main": ("local-qwen", True)})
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
    assert saved_env_doc[GLOBAL] == "standard" and ROLES not in saved_env_doc
    assert "OUROBOROS_MODEL_VISION" not in saved_env_doc
    after = config.load_settings()
    assert resolve_processing_preference("vision", settings=after) == "standard"


# --- Retained tier fills gaps in the launch map ----------


def _pair(legacy, **extra):
    """An old document: the retired global tier and no saved role map (Light on its own model)."""
    document = {"OUROBOROS_MODEL": MAIN_MODEL, "OUROBOROS_MODEL_LIGHT": OTHER_MODEL, GLOBAL: legacy, **extra}
    config.SETTINGS_PATH.write_text(json.dumps(document), encoding="utf-8")
    return document


def _tiers(settings=None, roles=("main", "light", "consciousness")):
    return tuple(resolve_processing_preference(role, settings=settings) for role in roles)


def _on_disk():
    from ouroboros.settings_integrity import read_settings_json_strict

    return read_settings_json_strict(config.SETTINGS_PATH)


def _notice_links(text, *labels):
    """Look for associated labels in one clause without requiring the notice's verbs or word order."""
    return any(all(re.search(rf"\b{re.escape(label)}\b", clause, re.IGNORECASE) for label in labels)
               for clause in re.split(r"[.;:!?\n]", text))


@pytest.mark.usefixtures("isolated_runtime")
def test_retired_fast_notice_names_inactive_choices_and_how_to_use_fast_again(monkeypatch):
    document = _pair("fast", OUROBOROS_MODEL_VISION=OTHER_MODEL)
    settings = config.load_settings()
    text, meta = upgrade_notices.processing_preference_retired_notice(document, settings, {}, said=True)
    assert _notice_links(text, "Main", "Light", "Vision", "Fast", "inactive")
    assert "kept Fast" not in text and "Main (Fast)" not in text and "Light (Fast)" not in text
    assert "connection" in text and "Settings → Models" in text
    assert meta["notice"]["code"] == "processing_preference_retired_notice"
    assert any("inactive" in part["template"] for part in meta["notice"]["parts"])
    assert upgrade_notices.processing_preference_retired_notice(document, settings, {}) == text

    # An equal per-role launch choice already supplies Main. Only the old global tier is inactive.
    monkeypatch.setenv(ROLES, '{"main":"fast"}')
    text = upgrade_notices.processing_preference_retired_notice(document, config.load_settings(), {})
    assert _notice_links(text, "Light", "Vision", "inactive") and not _notice_links(text, "Main", "inactive")


@pytest.mark.parametrize("legacy,launch", [("fast", "standard"), ("standard", "fast")])
def test_launch_map_beats_a_retained_tier_through_projection_sends_and_children(
    isolated_runtime, monkeypatch, legacy, launch,  # noqa: F811
):
    import os

    from ouroboros import settings_integrity as si
    from ouroboros.model_slots import launch_fast_roles
    from ouroboros.route_choice import role_fast_from_launch
    from ouroboros.transport_custody import apply_processing_preference

    document = _pair(legacy)
    launch_map = json.dumps({"main": launch})
    monkeypatch.setenv(ROLES, launch_map)
    expected = (launch, legacy, launch)  # Light breaks follow and keeps the old tier; Consciousness follows Main
    effective = config.load_settings()
    assert _tiers(effective) == expected
    config.apply_settings_to_env(effective)  # the server's projection: our mirror now shadows the operator's map
    assert os.environ[ROLES] != launch_map
    assert launch_fast_roles(document) == ({"main"} if launch == "fast" else set())
    assert not role_fast_from_launch("light")
    assert resolve_processing_preference("main", model=MAIN_MODEL, use_local=False) == launch
    assert resolve_processing_preference("light", model=OTHER_MODEL, use_local=False) == ("" if legacy == "fast" else legacy)
    for read in (config.load_settings(), si.skill_settings(), None):  # plain reload, a skill's view, a live send
        assert _tiers(read) == expected
    payload: dict = {}
    apply_processing_preference({"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1",
                                 "processing_preference": resolve_processing_preference("main")}, payload)
    assert payload["service_tier"] == {"standard": "default", "fast": "priority"}[launch]
    with config.task_settings_scope(si.task_settings_snapshot(dict(effective), dict(os.environ))):
        task_child = config.runtime_environ()
    for child in (config.runtime_environ(), task_child):
        with si.settings_read_environ(child):
            assert _tiers(config.load_settings()) == expected
    si.drop_projection(os.environ)
    # The launch input comes back, never our mirror of it; the record keeps a map only in its canonical spelling.
    assert json.loads(os.environ[ROLES]) == {"main": launch}
    assert _on_disk() == document  # reads and projections write nothing


def test_writes_keep_a_retained_tier_until_one_chooses_a_role_map(isolated_runtime, monkeypatch):  # noqa: F811
    from ouroboros.gateway.owner_settings import _owner_update_settings

    _pair("fast", OUROBOROS_MODEL_VISION=OTHER_MODEL)
    _owner_update_settings(lambda live: {**live, "OUROBOROS_MAX_WORKERS": 3})  # one key, no launch map yet
    config.save_settings({**config.load_settings(), "OUROBOROS_MAX_WORKERS": 4})  # a whole save of the view
    assert (_on_disk()[GLOBAL], ROLES in _on_disk()) == ("fast", False)
    # A launch map supplied, changed, blanked or removed later still comes first. One that does not read is
    # refused at the read, as without the old tier: it is never read as that tier.
    for launch, expected in (('{"main": "standard"}', ("standard", "fast")),
                             ('{"main": "economy", "light": "standard"}', ("economy", "standard")),
                             ('{"main": ""}', ("fast", "fast")), ("{not json", None), (None, ("fast", "fast"))):
        if launch is None:
            monkeypatch.delenv(ROLES)
        else:
            monkeypatch.setenv(ROLES, launch)
        if expected is None:
            with pytest.raises(ValueError):
                config.load_settings()
        else:
            assert _tiers(config.load_settings(), ("main", "light")) == expected, launch
    monkeypatch.setenv(ROLES, '{"main": "standard"}')
    _owner_update_settings(lambda live: {**live, "OUROBOROS_MAX_WORKERS": 5})  # an echo of the map read is no choice
    assert (_on_disk()[GLOBAL], ROLES in _on_disk()) == ("fast", False)
    # A chosen map (the roles editor posts the map as read with its edit) retires the old tier for good; a role
    # the edit leaves blank is not filled again. Light keeps its tier as read, so Safety's tier is unchanged.
    edit = {**json.loads(config.load_settings()[ROLES]), "main": "economy", "vision": ""}
    _owner_update_settings(lambda live: {**live, ROLES: json.dumps(edit)})
    saved = _on_disk()
    assert GLOBAL not in saved and json.loads(saved[ROLES]) == edit
    for launch in ('{"main": "standard", "vision": "fast"}', None):  # the saved map stands as a unit
        if launch is None:
            monkeypatch.delenv(ROLES)
        else:
            monkeypatch.setenv(ROLES, launch)
        assert _tiers(config.load_settings(), ("main", "light", "vision")) == ("economy", "fast", ""), launch


@pytest.mark.parametrize("legacy,saved_map,expected", [("fast", "{}", ("fast", "fast")),
                                                       ("", '{"light": "economy"}', ("", "economy"))])
def test_a_saved_role_map_still_wins_over_the_launch_map_as_a_unit(
    isolated_runtime, monkeypatch, legacy, saved_map, expected,  # noqa: F811
):
    _pair(legacy, **{ROLES: saved_map})
    monkeypatch.setenv(ROLES, '{"main": "standard"}')
    assert _tiers(config.load_settings(), ("main", "light")) == expected


def test_launch_map_keeps_followers_fallbacks_and_concrete_main_chat_rules(isolated_runtime, monkeypatch):  # noqa: F811
    _pair("economy", OUROBOROS_MODEL_LIGHT="", OUROBOROS_MODEL_FALLBACKS=OTHER_MODEL,
          OUROBOROS_MAIN_CHAT_MODEL=OTHER_MODEL)
    monkeypatch.setenv(ROLES, '{"main": "standard"}')
    effective = config.load_settings()
    assert json.loads(effective[ROLES]) == {"main": "standard"}  # followers stay empty; Fallbacks keep route defaults
    assert _tiers(effective, ("light", "vision", "consciousness", "safety")) == ("standard",) * 4
    assert effective["OUROBOROS_MAIN_CHAT_PROCESSING"] == "economy"  # a concrete Main Chat kept the old tier


def test_safety_guard_judges_a_retained_tier_as_the_document_reads(isolated_runtime, monkeypatch):  # noqa: F811
    from ouroboros.safety_config import SupervisorOwnerRefusal

    _pair("fast")
    monkeypatch.setenv(ROLES, '{"light": "standard"}')  # Safety follows Light: Standard in force, not the old Fast
    effective = config.load_settings()
    assert _tiers(effective, ("main", "light", "safety")) == ("fast", "standard", "standard")
    config.save_settings({**effective, "OUROBOROS_MAX_WORKERS": 3})  # a non-owner write that changes no tier
    with pytest.raises(SupervisorOwnerRefusal):  # one that moves Safety's tier is still the owner's
        config.save_settings({**effective, ROLES: json.dumps({"main": "fast", "light": "economy"})})
    assert _on_disk()[GLOBAL] == "fast"
    edited = {**json.loads(effective[ROLES]), "consciousness": "economy"}
    config.save_settings({**effective, ROLES: json.dumps(edited)})  # Safety stays on Standard: no refusal
    assert GLOBAL not in _on_disk() and json.loads(_on_disk()[ROLES]) == edited


def test_retired_notice_and_colab_respect_a_launch_map_and_a_retained_tier(isolated_runtime, monkeypatch):  # noqa: F811
    from ouroboros.colab_bootstrap import build_colab_settings

    document = _pair("fast")
    monkeypatch.setenv(ROLES, '{"main": "standard"}')
    text = upgrade_notices.processing_preference_retired_notice(document, config.load_settings(), {})
    assert _notice_links(text, "Light", "Fast") and not _notice_links(text, "Main", "Fast")
    assert _notice_links(text, "Vision", "Main", "Standard")
    monkeypatch.setenv(ROLES, '{"main": "standard", "consciousness": "economy"}')  # a follower with its own tier
    text = upgrade_notices.processing_preference_retired_notice(document, config.load_settings(), {})
    assert _notice_links(text, "Vision", "Main", "Standard") and "Consciousness" not in text
    built = build_colab_settings({"OPENROUTER_API_KEY": "or-key"}, existing=document)
    assert built[GLOBAL] == "fast" and ROLES not in built  # never a default '{}' that would save a role map
    rows = {row["subagent_id"]: row for row in json.loads(built["OUROBOROS_SUBAGENTS"])["items"]}
    assert rows["primary-builder"].get("processing_preference") == "standard"  # minted on Main's launch tier


@pytest.mark.parametrize("launch_model,launch_tier,expected_tier", [
    pytest.param(None, None, "", id="mirror-only"),
    pytest.param(MAIN_MODEL, None, "fast", id="launch-model-with-legacy-tier"),
    pytest.param(MAIN_MODEL, "standard", "standard", id="launch-model-with-explicit-tier"),
])
def test_retained_tier_fact_does_not_restore_a_mirrored_websearch_tier(
    isolated_runtime, monkeypatch, launch_model, launch_tier, expected_tier,  # noqa: F811
):
    import os

    from ouroboros import settings_integrity as si

    model_key = "OUROBOROS_WEBSEARCH_MODEL"
    monkeypatch.setenv(si.PROJECTED_SETTINGS_ENV, "{}")
    monkeypatch.setenv(si.PROJECTED_PROPOSALS_ENV, "{}")
    if launch_model is not None:
        monkeypatch.setenv(model_key, launch_model)
    if launch_tier is not None:
        monkeypatch.setenv(ROLES, json.dumps({"websearch": launch_tier}))
    _pair("fast", **{model_key: OTHER_MODEL, ROLES: '{"websearch":"economy"}'})
    config.apply_settings_to_env(config.load_settings())
    assert os.environ[model_key] == OTHER_MODEL
    assert json.loads(os.environ[ROLES])["websearch"] == "economy"
    inputs = si.worker_launch_inputs()
    assert inputs.get(model_key) == launch_model

    document = _pair("fast")  # both saved keys gone; the worker still has their projection
    for live in (config.load_settings(), si.skill_settings()):
        assert live[model_key] == (launch_model or "")
        assert _tiers(live, ("websearch",)) == (expected_tier,)
    assert config.retained_tier_fact(document) == {
        "tier": "fast", "launch": {"websearch": expected_tier} if expected_tier else {},
    }
    # The child receives the effective blank. The worker launch inputs above keep absence distinct.
    assert si.runtime_environ()[model_key] == (launch_model or "")

    # A newly spawned worker inherits the old mirror, not the spawner's private shadow.
    si.set_process_shadows({})
    si.bind_worker_launch_inputs(inputs)
    assert os.environ[model_key] == OTHER_MODEL  # birth binds provenance without rewriting the mirror
    worker = config.load_settings()
    assert (worker[model_key], _tiers(worker, ("websearch",))) == (launch_model or "", (expected_tier,))
    assert _on_disk() == document  # neither the removed override nor the launch values were written back


def _settings_post(monkeypatch, body):
    """One Settings save (``POST /api/settings``) and the settings it put in force for this process."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway import settings as gateway

    projected: dict = {}
    monkeypatch.setattr(gateway, "apply_runtime_provider_defaults", lambda values: (values, False, []))
    monkeypatch.setattr(gateway, "_start_supervisor_if_needed_for_request", lambda *_a, **_k: False)
    monkeypatch.setattr(gateway, "_apply_settings_save_side_effects", lambda *_a, **_k: None)
    monkeypatch.setattr(gateway, "_apply_settings_to_env", projected.update)
    app = Starlette(routes=[Route("/api/settings", endpoint=gateway.api_settings_post, methods=["POST"])])
    app.state.drive_root, app.state.repo_dir = config.DATA_DIR, config.REPO_DIR
    return TestClient(app).post("/api/settings", json=body), projected


@pytest.mark.parametrize("launch_first", [False, True])
def test_a_settings_save_keeps_a_retained_tier_and_puts_its_map_in_force_on_the_saved_routes(
    isolated_runtime, monkeypatch, launch_first,  # noqa: F811
):
    _pair("fast")
    if launch_first:
        monkeypatch.setenv(ROLES, '{"main": "standard"}')
    reply, projected = _settings_post(monkeypatch, {"OUROBOROS_TOOL_TIMEOUT_SEC": 321})  # the page saves one field
    assert reply.status_code == 200, reply.text
    saved = _on_disk()
    assert (saved[GLOBAL], ROLES in saved, float(saved["OUROBOROS_TOOL_TIMEOUT_SEC"])) == ("fast", False, 321)
    assert json.loads(projected[ROLES]) == {"main": "standard" if launch_first else "fast", "light": "fast"}
    monkeypatch.setenv(ROLES, '{"main": "standard"}')
    # A route edit puts in force the map the saved document reads on the new routes: Vision now keeps the old tier.
    reply, projected = _settings_post(monkeypatch, {"OUROBOROS_MODEL_VISION": OTHER_MODEL})
    assert reply.status_code == 200, reply.text
    assert (_on_disk()[GLOBAL], ROLES in _on_disk()) == ("fast", False)
    assert json.loads(projected[ROLES]) == {"main": "standard", "light": "fast", "vision": "fast"}
    assert _tiers(config.load_settings(), ("main", "light", "vision")) == ("standard", "fast", "fast")


def test_settings_regenerates_the_automatic_catalog_on_the_final_tiers(isolated_runtime, monkeypatch):  # noqa: F811
    roster = "OUROBOROS_SUBAGENTS"
    _pair("fast", OPENROUTER_API_KEY="sk-or-test", OUROBOROS_MODEL_LIGHT=MAIN_MODEL,
          OUROBOROS_MODEL_SAFETY=MAIN_MODEL)  # independently pinned Safety keeps Fast throughout
    monkeypatch.setenv(ROLES, '{"main": "economy"}')  # Light's held Fast makes a default row, distinct from Economy.
    assert "fast-scout" in {row["subagent_id"] for row in json.loads(config.load_settings()[roster])["items"]}

    reply, projected = _settings_post(monkeypatch, {"OUROBOROS_MODEL_LIGHT": ""})

    assert reply.status_code == 200, reply.text
    assert _on_disk()[GLOBAL] == "fast" and ROLES not in _on_disk() and roster not in _on_disk()
    assert "fast-scout" not in {row["subagent_id"] for row in json.loads(projected[roster])["items"]}


def test_unsetting_the_role_map_retires_a_retained_tier_unless_safety_would_move(
    isolated_runtime, monkeypatch,  # noqa: F811
):
    from ouroboros.gateway.owner_settings import setting_tokens

    document = _pair("fast")
    monkeypatch.setenv(ROLES, '{"main": "standard"}')
    # Safety follows Light, whose Fast came only from the old tier: the save may not move the Safety Supervisor.
    refused, _ = _settings_post(monkeypatch, {"unset": [ROLES]})
    assert refused.status_code == 400 and refused.json()["saved"] is False, refused.text
    assert "Safety Supervisor" in refused.json()["error"] and _on_disk() == document
    document = _pair("fast", OUROBOROS_MODEL_LIGHT="", OUROBOROS_MODEL_VISION=OTHER_MODEL)
    prior = json.loads(config.load_settings()[ROLES])
    assert prior == {"main": "standard", "vision": "fast"}
    token = setting_tokens(document, [ROLES])[ROLES]
    assert token != setting_tokens({**document, GLOBAL: "economy"}, [ROLES])[ROLES]
    reply, projected = _settings_post(monkeypatch, {"unset": [ROLES]})
    assert reply.status_code == 200, reply.text
    change = reply.json()["changes"][ROLES]
    assert change == {"withheld": "structure", "token": setting_tokens(_on_disk(), [ROLES])[ROLES]}
    assert change["token"] != token
    assert GLOBAL not in _on_disk() and ROLES not in _on_disk()  # the launch map alone, on every role
    assert json.loads(projected[ROLES]) == {"main": "standard"}
    assert _tiers(config.load_settings(), ("main", "vision", "safety")) == ("standard", "", "standard")

    stale = {**prior, "consciousness": "economy"}
    refused, _ = _settings_post(monkeypatch, {ROLES: stale, "if_unchanged": {ROLES: token}})
    assert refused.status_code == 409 and refused.json()["code"] == "settings_changed_elsewhere", refused.text
    reply, _ = _settings_post(monkeypatch, {"OUROBOROS_TOOL_TIMEOUT_SEC": 321})
    assert reply.status_code == 200 and ROLES not in _on_disk(), reply.text
    monkeypatch.setenv(ROLES, '{"main": "economy"}')
    assert _tiers(config.load_settings(), ("main", "vision")) == ("economy", "")
    fresh = {"main": "economy", "consciousness": "standard"}
    before = config.SETTINGS_PATH.read_bytes()
    refused, _ = _settings_post(monkeypatch, {
        ROLES: {**fresh, "main": "fast"}, "if_unchanged": {ROLES: change["token"]},
    })
    assert refused.status_code == 400 and "Safety Supervisor" in refused.json()["error"], refused.text
    assert config.SETTINGS_PATH.read_bytes() == before
    # A new launch map changes the effective value even with no intervening edit on disk.
    stale_reply, _ = _settings_post(monkeypatch, {ROLES: fresh, "if_unchanged": {ROLES: change["token"]}})
    assert stale_reply.status_code == 409 and stale_reply.json()["code"] == "settings_changed_elsewhere"
    assert config.SETTINGS_PATH.read_bytes() == before
    current = setting_tokens(_on_disk(), [ROLES])[ROLES]
    assert current != change["token"]
    reply, _ = _settings_post(monkeypatch, {ROLES: fresh, "if_unchanged": {ROLES: current}})
    assert reply.status_code == 200 and json.loads(_on_disk()[ROLES]) == fresh, reply.text
    assert _tiers(config.load_settings(), ("main", "safety")) == ("economy", "economy")


def test_shared_guard_compares_a_launch_only_tier_with_the_map_to_be_saved(isolated_runtime, monkeypatch):  # noqa: F811
    from ouroboros.gateway.owner_settings import _owner_write_settings
    from ouroboros.safety_config import SupervisorOwnerRefusal

    document = {"OUROBOROS_MODEL": MAIN_MODEL, "OUROBOROS_MODEL_LIGHT": ""}
    config.SETTINGS_PATH.write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setenv(ROLES, '{"main": "economy"}')
    assert _tiers(config.load_settings(), ("main", "safety")) == ("economy", "economy")
    before = config.SETTINGS_PATH.read_bytes()
    fresh = {**document, ROLES: {"main": "economy", "vision": "standard"}}
    for change in ({ROLES: {"main": "fast"}}, {"OUROBOROS_MODEL_SAFETY": OTHER_MODEL}):
        with pytest.raises(SupervisorOwnerRefusal):
            _owner_write_settings({**fresh, **change}, authored_keys=(ROLES,))
        assert config.SETTINGS_PATH.read_bytes() == before

    _owner_write_settings(fresh, authored_keys=(ROLES,))
    assert json.loads(_on_disk()[ROLES]) == fresh[ROLES]
    before = config.SETTINGS_PATH.read_bytes()
    monkeypatch.delenv(ROLES)
    with pytest.raises(SupervisorOwnerRefusal):  # an unset removes the map named in the staged write
        _owner_write_settings(_on_disk(), unset=(ROLES,))
    assert config.SETTINGS_PATH.read_bytes() == before


def test_the_lower_writer_is_judged_as_its_write_lands_not_as_it_names_the_map(
    isolated_runtime, monkeypatch,  # noqa: F811
):
    from ouroboros.gateway.owner_settings import _owner_write_settings
    from ouroboros.safety_config import SupervisorOwnerRefusal

    document = _pair("fast")  # Light on its own model: the old Fast is Light's, and so Safety's
    monkeypatch.setenv(ROLES, '{"main": "standard"}')
    read = config.load_settings()[ROLES]
    assert _tiers(config.load_settings(), ("main", "light", "safety")) == ("standard", "fast", "fast")
    before = config.SETTINGS_PATH.read_bytes()
    # A whole document naming the map as read while unsetting it lands as the launch map alone: Safety loses Fast.
    with pytest.raises(SupervisorOwnerRefusal):
        _owner_write_settings({**document, ROLES: read}, unset=(ROLES,))
    assert config.SETTINGS_PATH.read_bytes() == before


def test_a_named_map_may_not_move_a_checker_whose_route_the_launch_sets(isolated_runtime, monkeypatch):  # noqa: F811
    from ouroboros.gateway.owner_settings import _owner_update_settings
    from ouroboros.safety_config import SupervisorOwnerRefusal

    # OUROBOROS_MODEL_SAFETY is the document's alone. A launch Light gives the checker its own route where the
    # document leaves Light out and a subscription Main would keep it empty, following Main.
    config.SETTINGS_PATH.write_text(json.dumps({"OUROBOROS_MODEL": SUB_MAIN, GLOBAL: "fast"}), encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", OTHER_MODEL)
    monkeypatch.setenv(ROLES, '{"main": "standard"}')
    assert _tiers(config.load_settings(), ("main", "light", "safety")) == ("standard", "fast", "fast")
    before = config.SETTINGS_PATH.read_bytes()
    # Without the launch Light, Safety would follow Main to the new Fast and seem unchanged; with it, it has no tier.
    with pytest.raises(SupervisorOwnerRefusal):
        _owner_update_settings(lambda live: {**live, ROLES: json.dumps({"main": "fast"})}, authored_keys=(ROLES,))
    assert config.SETTINGS_PATH.read_bytes() == before


@pytest.mark.parametrize("writer,cleared", [("owner", False), ("post", False), ("owner", True)])
def test_a_role_map_its_write_names_retires_a_retained_tier_even_as_read(
    isolated_runtime, monkeypatch, writer, cleared,  # noqa: F811
):
    from ouroboros.gateway.owner_settings import _owner_update_settings

    _pair("fast")
    monkeypatch.setenv(ROLES, '{"main": "standard"}')
    named = "{}" if cleared else config.load_settings()[ROLES]  # as read: {"main": "standard", "light": "fast"}
    if writer == "owner":  # clearing takes Safety off Light's Fast, the owner's to allow
        _owner_update_settings(lambda live: {**live, ROLES: named}, authored_keys=(ROLES,),
                               allow_safety_lowering=cleared)
    else:
        reply, projected = _settings_post(monkeypatch, {ROLES: named})
        assert reply.status_code == 200 and json.loads(projected[ROLES]) == json.loads(named), reply.text
    assert GLOBAL not in _on_disk() and json.loads(_on_disk()[ROLES]) == json.loads(named)
    monkeypatch.setenv(ROLES, '{"main": "economy"}')  # the saved map, a cleared one too, stands as a unit
    assert json.loads(config.load_settings()[ROLES]) == json.loads(named)


def test_launch_ultrafast_beside_a_retained_tier_is_never_saved_and_keeps_its_route_consent(
    isolated_runtime, monkeypatch,  # noqa: F811
):
    from ouroboros.gateway.owner_effort import BindingRefused
    from ouroboros.gateway.owner_settings import _owner_update_settings

    sol, astra = "claudexor::codex=gpt-6.1-sol", "claudexor::codex=gpt-6-astra"
    _pair("fast", OUROBOROS_MODEL=sol)
    monkeypatch.setenv(ROLES, '{"main": "ultrafast"}')
    _owner_update_settings(lambda live: {**live, "OUROBOROS_MAX_WORKERS": 3})  # Main's route as it was: no consent
    assert (_on_disk()[GLOBAL], ROLES in _on_disk()) == ("fast", False)
    before = config.SETTINGS_PATH.read_bytes()
    with pytest.raises(BindingRefused, match="Confirm Ultrafast"):  # the launch Ultrafast on another route
        _owner_update_settings(lambda live: {**live, "OUROBOROS_MODEL": astra}, allow_safety_lowering=True)
    assert config.SETTINGS_PATH.read_bytes() == before
    read = config.load_settings()[ROLES]
    _owner_update_settings(lambda live: {**live, ROLES: read}, authored_keys=(ROLES,))  # named on the same route
    assert GLOBAL not in _on_disk() and json.loads(_on_disk()[ROLES]) == {"main": "ultrafast", "light": "fast"}
    monkeypatch.delenv(ROLES)
    assert json.loads(config.load_settings()[ROLES]) == {"main": "ultrafast", "light": "fast"}


@pytest.mark.parametrize("launch", ["   ", "{not json", "[1]"])
def test_a_launch_map_that_does_not_read_is_never_kept_beneath_our_mirror(
    isolated_runtime, monkeypatch, launch,  # noqa: F811
):
    import os

    from ouroboros import settings_integrity as si

    _pair("", **{ROLES: '{"main": "economy"}'})
    monkeypatch.setenv(ROLES, launch)
    effective = config.load_settings()  # behind a saved map the launch text is never read
    assert json.loads(effective[ROLES]) == {"main": "economy"}
    config.apply_settings_to_env(effective)
    assert ROLES not in si.operator_inputs(os.environ)  # no launch input for a child to read
    si.drop_projection(os.environ)
    assert ROLES not in os.environ  # nor one that comes back from under our mirror


def test_a_main_chat_route_saved_beside_a_retained_tier_starts_on_default_and_a_chosen_default_stays(
    isolated_runtime, monkeypatch,  # noqa: F811
):
    from ouroboros.gateway.owner_settings import _owner_update_settings

    chat, chat_tier = "OUROBOROS_MAIN_CHAT_MODEL", "OUROBOROS_MAIN_CHAT_PROCESSING"
    _pair("fast")
    monkeypatch.setenv(chat, SUB_MAIN)  # the composer alone saves the chat's route: its variable is never read
    assert (config.load_settings()[chat], config.load_settings()[chat_tier]) == ("", "")
    # A route the chat takes now lands on Default, as its owner saw it: the kept old tier never stamps it.
    _owner_update_settings(lambda live: {**live, chat: OTHER_MODEL}, authored_keys=(chat,))
    assert (_on_disk()[GLOBAL], _on_disk()[chat_tier]) == ("fast", "")
    assert config.load_settings()[chat_tier] == ""
    # A chat on its route before the retirement keeps the old tier until its owner chooses Default, which stays.
    _pair("fast", **{chat: OTHER_MODEL})
    assert config.load_settings()[chat_tier] == "fast"
    _owner_update_settings(lambda live: {**live, chat_tier: ""}, authored_keys=(chat_tier,))
    _owner_update_settings(lambda live: {**live, "OUROBOROS_MAX_WORKERS": 3})  # a later write of another key
    assert (_on_disk()[GLOBAL], _on_disk()[chat_tier]) == ("fast", "")
    assert config.load_settings()[chat_tier] == ""


def test_explicit_main_chat_default_is_not_refilled_when_a_real_role_map_and_old_tier_coexist(isolated_runtime):  # noqa: F811
    from ouroboros.gateway.owner_effort import write_main_chat_processing

    chat, chat_tier = "OUROBOROS_MAIN_CHAT_MODEL", "OUROBOROS_MAIN_CHAT_PROCESSING"
    _pair("fast", **{chat: OTHER_MODEL, ROLES: '{"main": "standard"}'})
    assert write_main_chat_processing(None, "") == ("fast", "")
    assert GLOBAL not in _on_disk() and _on_disk()[chat_tier] == ""
    assert config.load_settings()[chat_tier] == ""


@pytest.mark.parametrize("saved_map", [False, True])
def test_a_torn_watermark_refuses_only_a_role_map_choice_losing_the_rooms_old_tier(isolated_runtime, saved_map):  # noqa: F811
    from ouroboros.gateway.owner_settings import _owner_update_settings
    from ouroboros.settings_integrity import SettingsPublicationRefused

    _pair("fast", **({ROLES: '{"main": "standard"}'} if saved_map else {}))
    watermark = config.DATA_DIR / "state" / "migrations.json"
    watermark.parent.mkdir(parents=True, exist_ok=True)
    watermark.write_text("{torn", encoding="utf-8")  # the rooms' copy of the old tier cannot be recorded
    chosen = {}  # drop the old tier on all roles: the owner's to do once the rooms' seed is safe

    def choose():
        _owner_update_settings(lambda live: {**live, ROLES: json.dumps(chosen)}, authored_keys=(ROLES,),
                               allow_safety_lowering=True)

    before = config.SETTINGS_PATH.read_bytes()
    with pytest.raises(SettingsPublicationRefused) as refused:
        choose()
    assert refused.value.cause == "room_tier_unrecorded" and config.SETTINGS_PATH.read_bytes() == before
    assert not str(refused.value).lower().startswith("not saved"), "the client says it once, before these words"
    _owner_update_settings(lambda live: {**live, "OUROBOROS_MAX_WORKERS": 3})  # a write keeping the old tier lands
    assert (_on_disk()[GLOBAL], _on_disk()["OUROBOROS_MAX_WORKERS"], ROLES in _on_disk()) == ("fast", 3, saved_map)
    watermark.write_text("{}", encoding="utf-8")  # repaired: the choice lands, and nothing puts the old tier back
    choose()
    assert GLOBAL not in _on_disk() and json.loads(_on_disk()[ROLES]) == chosen
    assert _tiers(config.load_settings(), ("main", "light", "safety")) == ("", "", "")


@pytest.mark.parametrize("torn", [False, True])
def test_an_incidental_write_never_authors_the_main_chats_tier(isolated_runtime, torn):  # noqa: F811
    """A saved blank chat tier beside a saved map reads the old tier; a write about another key carries it (only a write
    that decides the chat's tier chooses it), so with the rooms' watermark torn it still lands."""
    from ouroboros.gateway.owner_settings import _owner_update_settings

    chat, chat_tier = "OUROBOROS_MAIN_CHAT_MODEL", "OUROBOROS_MAIN_CHAT_PROCESSING"
    _pair("fast", **{ROLES: '{"main": "standard"}', chat: OTHER_MODEL, chat_tier: ""})
    assert config.load_settings()[chat_tier] == "fast"
    if torn:
        watermark = config.DATA_DIR / "state" / "migrations.json"
        watermark.parent.mkdir(parents=True, exist_ok=True)
        watermark.write_text("{torn", encoding="utf-8")
    _owner_update_settings(lambda live: {**live, "OUROBOROS_MAX_WORKERS": 3})
    assert (_on_disk()["OUROBOROS_MAX_WORKERS"], _on_disk()[chat_tier]) == (3, "fast")
    assert config.load_settings()[chat_tier] == "fast"
    if torn:
        assert _on_disk()[GLOBAL] == "fast"  # the rooms' old tier waits for the watermark


@pytest.mark.parametrize("launch_light", [False, True], ids=["saved-light", "launch-light"])
def test_a_role_map_token_follows_the_roles_a_retained_tier_fills(isolated_runtime, monkeypatch, launch_light):  # noqa: F811
    """Clearing an independent Light elsewhere keeps the old tier but moves the map it reads: a token read before is
    stale, and a write of another key leaves it fresh."""
    from ouroboros.gateway.owner_settings import SettingsChangedElsewhere, _owner_update_settings, setting_tokens, settings_receipt

    light = "OUROBOROS_MODEL_LIGHT"
    document = _pair("fast")
    monkeypatch.setenv(ROLES, '{"main": "standard"}')
    if launch_light:
        document.pop(light)
        monkeypatch.setenv(light, OTHER_MODEL)
        config.SETTINGS_PATH.write_text(json.dumps(document), encoding="utf-8")
    assert json.loads(config.load_settings()[ROLES]) == {"main": "standard", "light": "fast"}
    token = setting_tokens(_on_disk(), [ROLES])[ROLES]
    unrelated = _owner_update_settings(lambda live: {**live, "OUROBOROS_MAX_WORKERS": 3})
    assert setting_tokens(_on_disk(), [ROLES])[ROLES] == token
    assert ROLES not in settings_receipt(unrelated)["changes"]
    route_save = _owner_update_settings(lambda live: {**live, light: ""}, authored_keys=(light,),
                                        if_unchanged={ROLES: token}, allow_safety_lowering=True)
    assert _on_disk()[GLOBAL] == "fast" and ROLES not in _on_disk()
    assert json.loads(config.load_settings()[ROLES]) == {"main": "standard"}
    fresh = setting_tokens(_on_disk(), [ROLES])[ROLES]
    assert fresh != token
    changes = settings_receipt(route_save)["changes"]
    assert changes[light]["new"] == ""  # an explicit empty is a saved value
    assert changes[ROLES] == {"withheld": "structure", "token": fresh}  # a new receipt, not a stored map

    def edit(live):
        return {**live, ROLES: json.dumps({"main": "fast", "vision": "economy"})}

    before = config.SETTINGS_PATH.read_bytes()
    with pytest.raises(SettingsChangedElsewhere):
        _owner_update_settings(edit, authored_keys=(ROLES,), if_unchanged={ROLES: token}, allow_safety_lowering=True)
    assert config.SETTINGS_PATH.read_bytes() == before
    _owner_update_settings(edit, authored_keys=(ROLES,), if_unchanged={ROLES: changes[ROLES]["token"]}, allow_safety_lowering=True)
    assert GLOBAL not in _on_disk() and json.loads(_on_disk()[ROLES]) == {"main": "fast", "vision": "economy"}


def test_tier_guard_compares_coverage_before_and_after_an_explicit_unset(isolated_runtime, monkeypatch):  # noqa: F811
    from ouroboros.gateway.owner_settings import _owner_write_settings
    from ouroboros.safety_config import OWNER_COVERAGE_KEY, OWN_LIFE_COVERAGE_KEY, SupervisorOwnerRefusal

    monkeypatch.setenv(OWNER_COVERAGE_KEY, "light")  # first save keeps the operator's level, not the fileless factory
    monkeypatch.setenv(ROLES, '{"main": "standard"}')
    assert not config.SETTINGS_PATH.exists()
    _owner_write_settings({"OUROBOROS_MAX_WORKERS": 3})
    assert OWNER_COVERAGE_KEY not in _on_disk() and _on_disk()[OWN_LIFE_COVERAGE_KEY] == "full"

    document = _pair("fast", **{OWNER_COVERAGE_KEY: "full", OWN_LIFE_COVERAGE_KEY: "full"})
    before = config.SETTINGS_PATH.read_bytes()
    # The old guard gave BOTH sides the factory Light when the axis was named in unset.
    with pytest.raises(SupervisorOwnerRefusal):
        _owner_write_settings(document, unset=(OWNER_COVERAGE_KEY,))
    assert config.SETTINGS_PATH.read_bytes() == before

    # After removing the launch override, both the saved Full and the keyless existing document read Full.
    monkeypatch.delenv(OWNER_COVERAGE_KEY)
    _owner_write_settings(document, unset=(OWNER_COVERAGE_KEY,))
    assert OWNER_COVERAGE_KEY not in _on_disk() and _on_disk()[GLOBAL] == "fast"


def test_the_retired_notice_has_safety_follow_lights_own_launch_tier(isolated_runtime, monkeypatch):  # noqa: F811
    document = _pair("fast", OUROBOROS_MODEL_LIGHT="")  # Light follows Main, Safety follows Light
    monkeypatch.setenv(ROLES, '{"main": "standard", "light": "economy"}')
    text = upgrade_notices.processing_preference_retired_notice(document, config.load_settings(), {})
    assert _notice_links(text, "Vision", "Main", "Standard")
    assert _notice_links(text, "Consciousness", "Main", "Standard")
    assert _notice_links(text, "Safety", "Light", "Flex") and not _notice_links(text, "Safety", "Standard")


def test_the_retired_notice_distinguishes_concrete_chat_default_from_following_main(isolated_runtime):  # noqa: F811
    chat, tier = "OUROBOROS_MAIN_CHAT_MODEL", "OUROBOROS_MAIN_CHAT_PROCESSING"
    document = _pair("fast", **{chat: OTHER_MODEL})
    text = upgrade_notices.processing_preference_retired_notice(document, config.load_settings(), {})
    assert _notice_links(text, "Main Chat", "Fast")
    document = _pair("fast", **{chat: OTHER_MODEL, tier: ""})  # its own model on an explicit Default: not the old tier
    text = upgrade_notices.processing_preference_retired_notice(document, config.load_settings(), {})
    assert _notice_links(text, "Main Chat", "Default") and not _notice_links(text, "Main Chat", "Fast")


def test_keeping_the_checker_beside_a_retained_tier_writes_no_role_map(isolated_runtime, monkeypatch):  # noqa: F811
    from ouroboros import remote_recipients

    document = _pair("fast")  # Safety follows Light, whose Fast is the old tier's
    # Kept only where the pinned checker reads the tier it has now: the launch map is never frozen into the document.
    for launch, kept in ((None, True), ('{"safety": "fast"}', True), ('{"light": "standard"}', False),
                         ('{"light": "standard", "safety": "standard"}', True)):
        if launch is None:
            monkeypatch.delenv(ROLES, raising=False)
        else:
            monkeypatch.setenv(ROLES, launch)
        prepared = dict(document)
        before = remote_recipients._effective(document)
        assert remote_recipients._keep_checker(prepared, before, set(), stored=document) is kept, launch
        assert ROLES not in prepared and prepared[GLOBAL] == "fast", launch


def test_our_mirror_never_stands_in_for_a_checker_account_a_lower_write_drops(isolated_runtime):  # noqa: F811
    from ouroboros.safety_config import SupervisorOwnerRefusal

    _pair("fast", **{MODEL_ACCOUNTS_KEY: json.dumps({"safety": "acc-checker"})})
    effective = config.load_settings()
    config.apply_settings_to_env(effective)  # the server's projection mirrors the accounts map
    before = config.SETTINGS_PATH.read_bytes()
    with pytest.raises(SupervisorOwnerRefusal):  # judged as the document reads, never through our mirror
        config.save_settings({key: value for key, value in effective.items() if key != MODEL_ACCOUNTS_KEY})
    assert config.SETTINGS_PATH.read_bytes() == before


def test_a_blank_launch_map_is_never_kept_as_an_empty_one_beneath_our_mirror(
    isolated_runtime, monkeypatch,  # noqa: F811
):
    import os

    from ouroboros import settings_integrity as si

    config.SETTINGS_PATH.write_text(json.dumps({"OUROBOROS_MODEL": MAIN_MODEL}), encoding="utf-8")
    monkeypatch.setenv(ROLES, "")
    config.apply_settings_to_env(config.load_settings())
    assert os.environ[ROLES] == "{}"  # our mirror of the map in force
    assert ROLES not in si.operator_inputs(os.environ)  # a blank launch names no map for a child to read
    si.drop_projection(os.environ)
    assert ROLES not in os.environ  # nor one that comes back from under our mirror


def test_a_child_of_an_unprojected_process_reads_its_launch_map_beneath_the_document(
    isolated_runtime, monkeypatch,  # noqa: F811
):
    from ouroboros import settings_integrity as si

    launch_map = json.dumps({"main": "standard"})
    document = _pair("fast")
    monkeypatch.setenv(ROLES, launch_map)
    for key in (si.PROJECTED_SETTINGS_ENV, si.PROJECTED_PROPOSALS_ENV):
        monkeypatch.delenv(key, raising=False)  # no projection record tells a child our values from launch inputs
    child = config.runtime_environ()
    assert child[ROLES] == launch_map  # never the live map, which would stand there as a launch input
    with si.settings_read_environ(child):
        assert _tiers(config.load_settings()) == ("standard", "fast", "standard")
    config.SETTINGS_PATH.write_text(json.dumps({k: v for k, v in document.items() if k != GLOBAL}), encoding="utf-8")
    with si.settings_read_environ(child):  # an old tier the document retires later is gone for the child too
        assert _tiers(config.load_settings(), ("main", "light")) == ("standard", "")
