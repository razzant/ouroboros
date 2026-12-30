import json
from threading import Event

import pytest

from tests._task_settings_helpers import assisted_update, isolated_runtime  # noqa: F401


@pytest.mark.usefixtures("assisted_update")
@pytest.mark.parametrize("concrete_chat", [False, True])
@pytest.mark.parametrize("legacy", ["fast", "economy", "standard"])
def test_retired_tier_filling_a_saved_map_is_not_a_new_choice(concrete_chat, legacy):
    from ouroboros import config, provider_connections, settings_tier_boot as boot
    from ouroboros.gateway.owner_settings import _owner_update_settings
    from ouroboros.model_slots import (MODEL_PROCESSING_PREFERENCES_KEY as roles, PROCESSING_PREFERENCE_KEY as common,
                                       resolve_processing_preference)
    from supervisor import update_merge

    model = "openrouter::vendor/blue"
    raw = {"OUROBOROS_MODEL": model, "OPENROUTER_API_KEY": "fixture-old", common: legacy, roles: "{}"}
    if concrete_chat:
        raw["OUROBOROS_MAIN_CHAT_MODEL"] = model
    path = config.SETTINGS_PATH
    path.write_text(json.dumps(raw), encoding="utf-8")
    filled = config.load_settings()[roles]
    assert json.loads(filled)["main"] == legacy

    def save(fields, answer=None):
        body = fields if answer is None else {**fields, boot.RECOVERY_FIELD: answer}
        _owner_update_settings(lambda view: {**view, **fields}, allow_safety_lowering=True,
                               recovery=boot.RecoveryRequest("settings", body))
        return json.loads(path.read_bytes())

    def unchanged(disk):
        assert disk[common] == legacy and disk[roles] == "{}"
        assert "OUROBOROS_MAIN_CHAT_PROCESSING" not in disk and "_role_acceleration" not in disk
        view = config.load_settings()
        assert view[roles] == filled and view["OUROBOROS_MAIN_CHAT_PROCESSING"] == (legacy if concrete_chat else "")
        assert not provider_connections.recorded_role_fast(provider_connections.settings_snapshot())
        assert resolve_processing_preference("main", model=model, use_local=False, options={}) == (
            "" if legacy == "fast" else legacy)

    budget = save({"TOTAL_BUDGET": 33})
    assert budget["TOTAL_BUDGET"] == 33
    unchanged(budget)
    before = path.read_bytes()
    key = {"OPENROUTER_API_KEY": "fixture-new"}
    with pytest.raises(boot.ProcessingRecoveryOffered) as offer:
        save(key)
    token = offer.value.offer[boot.RECOVERY_FIELD]
    with pytest.raises(boot.ProcessingUpdatePending) as refusal:
        save({**key, roles: json.dumps({**json.loads(filled), "vision": "fast"})}, token)
    assert refusal.value.code == boot.CODE and path.read_bytes() == before
    saved = save(key, token)
    assert saved["OPENROUTER_API_KEY"] == "fixture-new"
    unchanged(saved)

    update_merge._update_tx_marker_path().unlink()
    migrated = save({"TOTAL_BUDGET": 34})
    assert common not in migrated
    if legacy == "fast":
        assert migrated["_role_acceleration"]["main"] == "fast"
    else:
        assert "_role_acceleration" not in migrated
    assert config.load_settings()[roles] == filled


@pytest.mark.usefixtures("assisted_update")
@pytest.mark.parametrize("writer", ["owner", "direct"])
def test_room_migration_does_not_retry_an_unavailable_git_reader_under_lock(monkeypatch, writer):
    from ouroboros import config, git_observation, projects_registry
    from ouroboros.gateway.owner_settings import _owner_update_settings

    calls = []

    def unavailable(*args):
        calls.append(config._settings_lock_path().exists())
        raise OSError("historical reader unavailable")

    monkeypatch.setattr(git_observation, "read_target_files", unavailable)
    raw = {"OUROBOROS_PROCESSING_PREFERENCE": "fast", "OUROBOROS_MODEL": "vendor/blue"}
    config.SETTINGS_PATH.write_text(json.dumps(raw), encoding="utf-8")
    path = projects_registry._registry_path(config.DATA_DIR)
    path.parent.mkdir(exist_ok=True)
    room = {"id": "here", "chat_id": 23, "model_choice": {"kind": "model", "model": "vendor/blue", "use_local": False}}
    path.write_text(json.dumps({"projects": [room]}), encoding="utf-8")
    if writer == "owner":
        _owner_update_settings(lambda view: {**view, "TOTAL_BUDGET": 33})
    else:
        config.save_settings({**config.load_settings(), "TOTAL_BUDGET": 33})
    assert calls == [False]
    [written] = json.loads(path.read_bytes())["projects"]
    assert written["processing_choice"] == "fast" and "processing_accelerated" not in written


def test_tier_encoding_changes_only_after_that_lifespans_own_verified_update(tmp_path, monkeypatch):
    from ouroboros import settings_tier_boot as boot

    monkeypatch.setattr(boot, "_pending", None)
    source = "a" * 40
    first, second = Event(), Event()
    tx = {"phase": "pending_boot_smoke", "attempt_id": "first", "merge_commit": source}
    boot.begin(tmp_path, first, "valid", tx, source)
    assert boot.preserving(tmp_path) and not boot.preserving(tmp_path / "other")
    boot.begin(tmp_path, second, "valid", {**tx, "attempt_id": "second"}, source)
    result = {"finalized": True, "observed": {"outcome": "applied", "attempt_id": "second", "commit": source}}
    boot.confirm(first, result)
    boot.confirm(second, {**result, "finalized": False})
    boot.confirm(second, {**result, "observed": {**result["observed"], "attempt_id": "first"}})
    boot.confirm(second, {**result, "reason": "could not clear update marker", "observed": {}})
    boot.confirm(second, {**result, "observed": {**result["observed"], "outcome": "rolled_back"}})
    assert boot.preserving(tmp_path)
    boot.confirm(second, result)
    assert not boot.preserving(tmp_path)
    boot.begin(tmp_path, first, "corrupt", {}, source)
    boot.confirm(first, result)
    assert boot.preserving(tmp_path)
    boot.begin(tmp_path, Event(), "absent", {}, source)
    assert not boot.preserving(tmp_path)


@pytest.mark.parametrize("writer", ["owner", "direct", "worker"])
@pytest.mark.usefixtures("isolated_runtime")
def test_early_settings_save_keeps_legacy_choices_and_waits_to_rotate_keys(monkeypatch, writer):
    from ouroboros import config, settings_tier_boot as boot
    from ouroboros.gateway.owner_settings import _owner_update_settings
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as ROLES, role_tier_document

    monkeypatch.setattr(boot, "_pending", None)
    root, owner, source = config.DATA_DIR, Event(), "a" * 40
    isolated_settings = config.SETTINGS_PATH
    tx = {"phase": "pending_boot_smoke", "attempt_id": "first", "merge_commit": source}
    if writer == "worker":
        from supervisor import git_ops, git_ops_updates, update_merge

        marker = root / "update-transaction.json"
        marker.write_text(json.dumps(tx), encoding="utf-8")
        monkeypatch.setattr(git_ops, "current_drive_root", lambda: root)
        monkeypatch.setattr(git_ops_updates, "colab_checkout_kind", lambda _: "")
        monkeypatch.setattr(update_merge, "_update_tx_marker_path", lambda: marker)
        assert not boot.preserving(root / "another-profile")
    else:
        boot.begin(root, owner, "valid", tx, source)
    raw = {"OUROBOROS_RUNTIME_MODE": "cyber_pro", "OUROBOROS_MODEL": "openai::gpt-5.2",
           "OUROBOROS_MODEL_FALLBACKS": "openrouter::openai/gpt-5.2", "OPENAI_API_KEY": "fixture-old",
           "OPENROUTER_API_KEY": "fixture-spare", ROLES: json.dumps({"main": "fast", "fallback": ["economy"]}),
           "TOTAL_BUDGET": 200}
    isolated_settings.write_text(json.dumps(raw), encoding="utf-8")

    def save(fields):
        if writer != "owner":
            config.save_settings({**config.load_settings(), **fields})
        else:
            _owner_update_settings(lambda view: {**view, **fields})
        return json.loads(isolated_settings.read_text(encoding="utf-8"))

    def rows(document):
        return json.loads(document[ROLES])

    early = save({"TOTAL_BUDGET": 201})
    assert early["TOTAL_BUDGET"] == 201 and rows(early) == rows(raw)
    assert "_role_acceleration" not in early
    previous = isolated_settings.read_bytes()
    with pytest.raises(boot.ProcessingUpdatePending):
        save({"OPENAI_API_KEY": "fixture-replacement"})
    assert isolated_settings.read_bytes() == previous
    if writer == "worker":
        marker.unlink()
    else:
        boot.confirm(owner, {"finalized": True, "observed": {
            "outcome": "applied", "attempt_id": "first", "commit": source}})
    moved = save({"OPENAI_API_KEY": "fixture-replacement"})
    assert moved["OPENAI_API_KEY"] == "fixture-replacement"
    assert rows(moved) == {"main": None, "fallback": ["economy"]}
    assert rows(role_tier_document(moved)) == rows(raw)
    assert rows(save({"TOTAL_BUDGET": 202})) == rows(moved)


@pytest.mark.usefixtures("isolated_runtime")
def test_early_save_compares_the_actual_main_chat_and_second_check_account(monkeypatch):
    from ouroboros import config, settings_tier_boot as boot
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, MODEL_PROCESSING_PREFERENCES_KEY, role_tier_document
    from ouroboros.safety_config import SAFETY_RECHECK_ACCOUNT_KEY, SAFETY_RECHECK_MODEL_KEY, SAFETY_RECHECK_PROCESSING_KEY

    monkeypatch.setattr(boot, "_pending", None)
    model = "claudexor::codex=example"
    chat = "OUROBOROS_MAIN_CHAT_PROCESSING"
    old = {"OUROBOROS_MODEL": model, MODEL_ACCOUNTS_KEY: '{"main":"p-old"}',
           SAFETY_RECHECK_MODEL_KEY: model, SAFETY_RECHECK_ACCOUNT_KEY: "p-old", chat: "fast",
           SAFETY_RECHECK_PROCESSING_KEY: "fast", MODEL_PROCESSING_PREFERENCES_KEY: '{"main":"standard"}'}
    new = {**old, MODEL_ACCOUNTS_KEY: '{"main":"p-new"}', SAFETY_RECHECK_ACCOUNT_KEY: "p-new",
           MODEL_PROCESSING_PREFERENCES_KEY: '{"main":"standard"}'}
    stable = boot.unchanged_legacy_tiers(old, old, choices=set(), environ={})
    assert {"main_chat", "safety_recheck"} <= stable
    with pytest.raises(boot.ProcessingUpdatePending):
        boot.unchanged_legacy_tiers(old, new, choices=set(), environ={})
    second_only = {**old, SAFETY_RECHECK_ACCOUNT_KEY: "p-new"}
    keep = boot.unchanged_legacy_tiers(old, second_only, choices=set(), environ={})
    assert "main_chat" in keep and "safety_recheck" not in keep
    with pytest.raises(boot.ProcessingUpdatePending):
        config.serialize_settings(second_only, legacy=old, keep=keep)
    written = json.loads(config.serialize_settings(new))
    assert written[chat] is None and written[SAFETY_RECHECK_PROCESSING_KEY] is None
    assert role_tier_document(written)[chat] == "fast"
    malformed = {**old, MODEL_PROCESSING_PREFERENCES_KEY: "not-json"}
    repaired = json.loads(config.serialize_settings(old, legacy=malformed, keep=stable))
    assert json.loads(repaired[MODEL_PROCESSING_PREFERENCES_KEY]) == {"main": "standard"}
    assert repaired[chat] == repaired[SAFETY_RECHECK_PROCESSING_KEY] == "fast"


def test_landed_replace_releases_only_on_its_own_applied_result(tmp_path, monkeypatch):
    from ouroboros import settings_tier_boot as boot

    monkeypatch.setattr(boot, "_pending", None)
    monkeypatch.setattr(boot, "read_marker", lambda: ("absent", {}))
    owner, source = Event(), "a" * 40
    boot.begin(tmp_path, owner, "valid", {"phase": "applying_replace", "strategy": "replace",
                                         "attempt_id": "replace", "target_sha": source}, source)
    assert boot.preserving(tmp_path)
    done = {"finalized": True, "observed": {"outcome": "applied", "attempt_id": "replace", "commit": source}}
    boot.confirm(Event(), done)
    assert boot.preserving(tmp_path)
    boot.confirm(owner, {**done, "reason": "resumed local work recovery",
                         "observed": {**done["observed"], "outcome": "rolled_back"}})
    assert boot.preserving(tmp_path)
    boot.confirm(owner, {**done, "reason": "resumed local work recovery"})
    assert not boot.preserving(tmp_path)


@pytest.mark.parametrize("phase,reason,held", [
    ("gate_blocked", "finalize_intent_cleanup_failed", True),
    ("gate_blocked", "replace_abandon_intent_cleanup_failed", False),
    ("marker_cleanup_retry", "finalize_intent_cleanup_failed", False),
    ([], "", True),
])
def test_tier_guard_distinguishes_boot_rollback_from_cleanup_only(tmp_path, monkeypatch, phase, reason, held):
    from ouroboros import settings_tier_boot as boot
    from supervisor import git_ops

    monkeypatch.setattr(boot, "_pending", None)
    monkeypatch.setattr(git_ops, "current_drive_root", lambda: tmp_path)
    source = "a" * 40
    tx = {"phase": phase, "attempt_id": "first", "merge_commit": source, "gate_blocked_reason": reason}
    monkeypatch.setattr(boot, "read_marker", lambda: ("valid", tx))
    assert boot.preserving(tmp_path) is held  # Standalone writer.

    boot.begin(tmp_path, Event(), "valid", tx, source)
    monkeypatch.setattr(boot, "read_marker", lambda: ("absent", {}))
    assert boot.preserving(tmp_path) is held  # This serving lifespan, not a second marker read.


@pytest.mark.parametrize("phase,reason", [("committing_assisted", ""),
                                          ("marker_cleanup_retry", "rollback_restart_pending")])
@pytest.mark.parametrize("source,held", [("a" * 40, False), ("b" * 40, True), ("", True)])
def test_boot_hold_uses_executing_source_across_commit_and_rollback_handoffs(tmp_path, monkeypatch, phase, reason, source, held):
    from ouroboros import server_process, settings_tier_boot as boot
    from supervisor import git_ops

    monkeypatch.setattr(boot, "_pending", None)
    monkeypatch.setattr(git_ops, "current_drive_root", lambda: tmp_path)
    monkeypatch.setattr(server_process, "server_source_baseline", lambda: source)
    monkeypatch.setattr(boot, "_previous_reader_binds_tiers", lambda _repo, _revision, **_kw: source == "a" * 40)
    tx = {"phase": phase, "attempt_id": "first", "pre_update_sha": "a" * 40,
          "merge_commit": "b" * 40, "gate_blocked_reason": reason}
    monkeypatch.setattr(boot, "read_marker", lambda: ("valid", tx))
    assert boot.preserving(tmp_path) is (held or reason == "rollback_restart_pending")
    boot.begin(tmp_path, Event(), "valid", tx, source)
    assert boot.preserving(tmp_path) is (held or reason == "rollback_restart_pending")
    # Marker cleanup cannot change the running candidate into the restored body.
    monkeypatch.setattr(boot, "read_marker", lambda: ("absent", {}))
    assert boot.preserving(tmp_path) is held


@pytest.mark.parametrize("phase", ["materializing_assisted", "assisted_resolution", "committing_assisted"])
@pytest.mark.parametrize("shape", ["absent", "damaged", "partial", "known"])
def test_assisted_precommit_reads_previous_commit_capability_even_with_old_head(tmp_path, monkeypatch, phase, shape):
    from ouroboros import git_observation, server_process, settings_tier_boot as boot
    from supervisor import git_ops

    old = "a" * 40
    tx = {"phase": phase, "pre_update_sha": old, "attempt_id": "first"}
    calls = []
    want = ["bound_tier", "bound_room_tier", "bound_role_tier", "bound_helper_tier", "accepted_bound_tier",
            "exact_ultrafast"]

    def show(repo, revision, paths):
        assert repo == tmp_path and revision == old and tuple(paths) == ("ouroboros/project_model_capability.json",)
        calls.append(revision)
        blob = b"[" if shape == "damaged" else json.dumps({
            "version": 1, "reads": want if shape == "known" else want[:-1],
        }).encode()
        return {paths[0]: None if shape == "absent" else blob}

    monkeypatch.setattr(boot, "_pending", None)
    monkeypatch.setattr(boot, "read_marker", lambda: ("valid", tx))
    monkeypatch.setattr(git_ops, "current_drive_root", lambda: tmp_path)
    monkeypatch.setattr(git_ops, "current_repo_dir", lambda: tmp_path)
    monkeypatch.setattr(server_process, "server_source_baseline", lambda: old)
    monkeypatch.setattr(git_observation, "read_target_files", show)
    assert boot.preserving(tmp_path, allow_git=False)  # lock path never starts Git on a cache miss
    assert not calls
    assert boot.preserving(tmp_path) is (shape != "known")  # standalone writer
    boot.begin(tmp_path, Event(), "valid", tx, old)
    assert boot.preserving(tmp_path) is (shape != "known")  # mixed imports, unchanged HEAD
    assert not boot.preserving(tmp_path / "another-profile")
    assert len(calls) == 1
    monkeypatch.setattr(boot, "read_marker", lambda: ("absent", {}))
    assert boot.preserving(tmp_path) is (shape != "known")  # watchdog cleared marker but did not restart
