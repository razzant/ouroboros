"""Bulk model choices cover open rooms, preserving per-room origin and recipient consent."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ouroboros import composer_cognition as cc, projects_registry as registry
from ouroboros.tools import control_runtime


def _seed_registry(root, projects: list[dict]) -> None:
    for row in projects:
        registry.create_project(root, row["id"], settings={})
    path = registry._registry_path(root)
    data = json.loads(path.read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in projects}
    for saved in data["projects"]:
        spec = by_id[saved["id"]]
        for key in ("model_choice", "model_choice_copied", "processing_choice", "processing_choice_copied"):
            saved.pop(key, None)
        saved.update(spec)
    path.write_text(json.dumps(data), encoding="utf-8")


def _ctx(root, *, task_id: str = "root1"):
    return SimpleNamespace(
        drive_root=root,
        budget_drive_root=root,
        task_id=task_id,
        task_metadata={"type": "user"},
        active_model="anthropic/claude-opus-5.5",
        active_use_local=False,
        work_route_options=None,
    )


def test_batch_wildcard_match_model_across_lanes_and_return_to_main(tmp_path, monkeypatch):
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(root / "settings.json"))
    _seed_registry(root, [
        {"id": "r-or-named-1", "lifecycle": registry.PROJECT_ACTIVE,
         "model_choice": {"kind": "model", "model": "openrouter@or-anth::anthropic/claude-opus-5.5", "use_local": False}},
        {"id": "r-or-named-2", "lifecycle": registry.PROJECT_ACTIVE,
         "model_choice": {"kind": "model", "model": "openrouter@or-anth::anthropic/claude-sonnet-5", "use_local": False}},
        {"id": "r-or-default", "lifecycle": registry.PROJECT_ACTIVE,
         "model_choice": {"kind": "model", "model": "anthropic/claude-opus-5.5", "use_local": False}},
        {"id": "r-codex", "lifecycle": registry.PROJECT_ACTIVE,
         "model_choice": {"kind": "model", "model": "claudexor::codex=gpt-6.2-astra", "use_local": False}},
        {"id": "r-local", "lifecycle": registry.PROJECT_ACTIVE,
         "model_choice": {"kind": "model", "model": "qwen3-32b", "use_local": True}},
        {"id": "r-follows-main", "lifecycle": registry.PROJECT_ACTIVE},
        {"id": "r-archived", "lifecycle": registry.PROJECT_TOMBSTONED,
         "model_choice": {"kind": "model", "model": "openrouter@or-anth::anthropic/claude-opus-5.5", "use_local": False}},
    ])
    monkeypatch.setattr("ouroboros.owner_words.cited_owner_basis", lambda *a, **kw: ({"source": "chat", "cited": "move them to main"}, ""))

    # 1. Move all active rooms on openrouter@or-anth back to Main ("main")!
    out = control_runtime._switch_model(
        _ctx(root), model="main", owner_words="move them to main",
        scope="room", project_id="*", match_model="openrouter@or-anth",
    )
    payload = json.loads(out.splitlines()[0])
    assert payload["ok"] is True
    assert payload["updated_count"] == 2
    assert payload["unchanged_count"] == 0
    assert payload["archived_skipped_count"] == 1
    assert payload["following_main_skipped_count"] == 1
    assert set(payload["sample_project_ids"]) == {"r-or-named-1", "r-or-named-2"}
    assert sum(payload["previous_counts"].values()) == 2

    # Verify archived room, default-OR room, codex room, local room, and follows-main room are untouched!
    assert cc.read_model_choice(root, "r-or-named-1") == {"kind": "main"}
    assert cc.read_model_choice(root, "r-or-named-2") == {"kind": "main"}
    assert cc.read_model_choice(root, "r-or-default")["model"] == "anthropic/claude-opus-5.5"
    assert cc.read_model_choice(root, "r-codex")["model"] == "claudexor::codex=gpt-6.2-astra"
    assert cc.read_model_choice(root, "r-local")["use_local"] is True
    saved_all = {row["id"]: row for row in json.loads(registry._registry_path(root).read_text(encoding="utf-8"))["projects"]}
    assert saved_all["r-archived"]["model_choice"]["model"] == "openrouter@or-anth::anthropic/claude-opus-5.5"

    # 2. Match cross-lane prefixes: claudexor::codex and local!
    res_codex = cc.update_projects_model_choice(root, "*", {"kind": "main"}, match_model="claudexor::codex")
    assert res_codex["updated_count"] == 1 and res_codex["sample_project_ids"] == ["r-codex"]
    assert res_codex["following_main_skipped_count"] == 3  # r-follows-main + r-or-named-1/2

    res_local = cc.update_projects_model_choice(root, "*", {"kind": "main"}, match_model="local")
    assert res_local["updated_count"] == 1 and res_local["sample_project_ids"] == ["r-local"]


def test_batch_explicit_list_atomic_rollback_and_arg_guards(tmp_path, monkeypatch):
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(root / "settings.json"))
    _seed_registry(root, [
        {"id": "r1", "lifecycle": registry.PROJECT_ACTIVE,
         "model_choice": {"kind": "model", "model": "anthropic/claude-opus-5.5", "use_local": False}},
        {"id": "r2", "lifecycle": registry.PROJECT_ACTIVE,
         "model_choice": {"kind": "model", "model": "anthropic/claude-opus-5.5", "use_local": False}},
        {"id": "r-dead", "lifecycle": registry.PROJECT_TOMBSTONED},
    ])

    # Explicit list with an archived room fails atomically before mutating r1.
    with pytest.raises(ValueError, match="unavailable"):
        cc.update_projects_model_choice(root, ["r1", "r-dead"], {"kind": "main"})
    assert cc.read_model_choice(root, "r1")["kind"] == "model"

    # All-or-nothing judge_room_choice: if r2 refuses, r1 MUST remain untouched!
    from ouroboros.remote_recipients import RecipientsUnconfirmed

    def fail_on_r2(project, choice, *, known):
        if project["id"] == "r2":
            raise RecipientsUnconfirmed({"recipients": []}, message="remote recipient unconfirmed")

    monkeypatch.setattr("ouroboros.remote_recipients.judge_room_choice", fail_on_r2)
    with pytest.raises(RecipientsUnconfirmed):
        cc.update_projects_model_choice(root, ["r1", "r2"], {"kind": "model", "model": "openai/gpt-5.4", "use_local": False})
    assert cc.read_model_choice(root, "r1")["model"] == "anthropic/claude-opus-5.5"
    assert cc.read_model_choice(root, "r2")["model"] == "anthropic/claude-opus-5.5"

    # match_model on non-room scope or without explicit project_id='*' / list is refused cleanly.
    monkeypatch.setattr("ouroboros.owner_words.cited_owner_basis", lambda *a, **kw: ({"source": "chat", "cited": "switch"}, ""))
    bad_scope = control_runtime._switch_model(_ctx(root), model="main", owner_words="switch", scope="new", match_model="openrouter")
    assert "match_model" in bad_scope
    bad_empty_pid = control_runtime._switch_model(_ctx(root), model="main", owner_words="switch", scope="room", match_model="openrouter")
    assert "project_id='*'" in bad_empty_pid

    # Caller-level batch ValueError (archived room in list or empty list) returns clean refusal, NOT unconfirmed!
    bad_list = control_runtime._switch_model(_ctx(root), model="main", owner_words="switch", scope="room", project_id=["r1", "r-dead"])
    assert "unavailable" in bad_list and "not confirmed" not in bad_list.lower()
    empty_list = control_runtime._switch_model(_ctx(root), model="main", owner_words="switch", scope="room", project_id=[])
    assert "non-empty list" in empty_list and "not confirmed" not in empty_list.lower()


def test_match_model_local_isolation_openrouter_prefix_default_and_copied_clearing(tmp_path, monkeypatch):
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(root / "settings.json"))
    _seed_registry(root, [
        {"id": "loc-hf", "lifecycle": registry.PROJECT_ACTIVE,
         "model_choice": {"kind": "model", "model": "openai/gpt-oss-20b", "use_local": True}},
        {"id": "or-def", "lifecycle": registry.PROJECT_ACTIVE,
         "model_choice": {"kind": "model", "model": "anthropic/claude-opus-5.5", "use_local": False},
         "model_choice_copied": True},
        {"id": "or-named", "lifecycle": registry.PROJECT_ACTIVE,
         "model_choice": {"kind": "model", "model": "openrouter@work::anthropic/claude-opus-5.5", "use_local": False}},
    ])

    # Network filter MUST NOT match local HF-style room.
    res_net = cc.update_projects_model_choice(root, "*", {"kind": "main"}, match_model="openai/")
    assert res_net["updated_count"] == 0
    assert cc.read_model_choice(root, "loc-hf")["use_local"] is True

    # openrouter::anthropic prefix and openrouter@default match default OpenRouter room (and never named/local).
    assert cc._room_choice_matches(cc.read_model_choice(root, "or-def"), "openrouter::anthropic") is True
    assert cc._room_choice_matches(cc.read_model_choice(root, "or-def"), "openrouter@default") is True
    assert cc._room_choice_matches(cc.read_model_choice(root, "or-named"), "openrouter@default") is False

    # Re-confirming the same model clears model_choice_copied on disk even when previous == saved!
    same = cc.update_projects_model_choice(
        root, ["or-def"], {"kind": "model", "model": "anthropic/claude-opus-5.5", "use_local": False},
    )
    assert same["unchanged_count"] == 1
    assert same["copied_cleared_count"] == 1
    assert same["before"][0]["model_choice_copied"] is True
    reloaded = registry._load(root, strict=True)["projects"]
    row_def = next(p for p in reloaded if p["id"] == "or-def")
    assert "model_choice_copied" not in row_def


def test_wildcard_and_list_exclude_closed_but_a_single_choice_keeps_the_closure(tmp_path, monkeypatch):
    chosen = {"kind": "model", "model": "vendor/one", "use_local": False}
    closed = {"at": "then", "by": "owner", "note": "done"}
    rules = {"kind": "rules", "fallback": chosen, "fallback_copied": True}
    _seed_registry(tmp_path, [
        {"id": "one", "model_choice": chosen, "processing_choice": "economy", "processing_choice_copied": True},
        {"id": "two", "closed": closed, "model_choice": chosen},
        {"id": "gone", "lifecycle": registry.PROJECT_TOMBSTONED, "closed": closed},
        {"id": "going", "lifecycle": registry.PROJECT_DELETING},
        {"id": "main-room"},
        {"id": "rules", "model_choice": rules},
    ])
    path = registry._registry_path(tmp_path)
    before = path.read_bytes()
    monkeypatch.setattr("ouroboros.owner_words.cited_owner_basis", lambda *a, **kw: ({"source": "chat"}, ""))
    ctx = _ctx(tmp_path)
    ctx._active_builtin_tool_result = None
    control_runtime._switch_model(ctx, model="main", scope="room", owner_words="choose",
                                  project_id=["one", "two"], match_model="vendor/")
    refusal = ctx._active_builtin_tool_result
    assert refusal.code == "TOOL_ARG_ERROR" and refusal.meta["operation_outcome"] == "completed_no_effect"
    assert path.read_bytes() == before

    saves = []
    save = registry._save

    def count_save(*args):
        saves.append(True)
        save(*args)

    monkeypatch.setattr(registry, "_save", count_save)
    receipt = json.loads(control_runtime._switch_model(
        _ctx(tmp_path), model="main", scope="room", owner_words="choose", project_id="*", match_model="vendor/",
    ).splitlines()[0])
    assert receipt["closed_skipped_count"] == 1 and receipt["archived_skipped_count"] == 2
    assert receipt["following_main_skipped_count"] == receipt["rules_skipped_count"] == 1
    assert receipt["updated_count"] == 1 and receipt["sample_project_ids"] == ["one"]
    assert receipt["before"] == [{"project_ids": ["one"], "model_choice": chosen, "model_choice_copied": False,
                                   "processing_choice": "economy", "processing_choice_copied": True, "choice_generation": 0}]
    assert "processing_choice" not in cc.read_room(tmp_path, "one")
    assert cc.read_model_choice(tmp_path, "rules") == rules
    assert cc.read_model_choice(tmp_path, "two") == chosen
    assert saves == [True]

    # No filter deliberately binds all open rooms, even the previous followers and Rules.
    receipt = cc.update_projects_model_choice(tmp_path, "*", chosen)
    assert receipt["updated_count"] == 3 and receipt["closed_skipped_count"] == 1
    assert receipt["following_main_skipped_count"] == receipt["rules_skipped_count"] == 0
    assert next(g for g in receipt["before"] if "rules" in g["project_ids"])["model_choice"] == rules
    assert all(cc.model_choice_binds(cc.read_room(tmp_path, pid)) for pid in ("one", "main-room", "rules"))
    assert cc.update_projects_model_choice(tmp_path, "*", chosen)["before"] == []
    assert len(saves) == 2

    direct = control_runtime._switch_model(_ctx(tmp_path), model="main", scope="room", owner_words="choose", project_id="two")
    assert json.loads(direct.splitlines()[0])["previous_model_choice"] == chosen
    assert cc.read_room(tmp_path, "two")["closed"] == closed


def test_local_filter_trusts_the_saved_lane_even_when_names_look_local(tmp_path):
    local = {"kind": "model", "model": "vendor/model", "use_local": True}
    network = {"kind": "model", "model": "vendor/model (local)", "use_local": False}
    opaque = {**network, "model": "local::vendor/model"}
    _seed_registry(tmp_path, [{"id": "here", "model_choice": local}, {"id": "there", "model_choice": network},
                              {"id": "opaque", "model_choice": opaque}])
    for match in ("local", "local::", "local::vendor/", "local::vendor/model", "vendor/model (local)"):
        hits = cc.update_projects_model_choice(tmp_path, "*", local, match_model=match)
        assert hits["unchanged_count"] == 1 and hits["updated_count"] == 0
    assert cc.read_model_choice(tmp_path, "there") == network
    assert cc.read_model_choice(tmp_path, "opaque") == opaque
    assert cc.update_projects_model_choice(tmp_path, "*", local, match_model="vendor/")["sample_project_ids"] == ["there"]


@pytest.mark.parametrize("route", ["openai-compatible@work::my/model", "claudexor@x::codex=m", "openrouter::vendor/m"])
def test_explicit_network_filter_keeps_literal_local_suffix(tmp_path, route):
    literal = {"kind": "model", "model": route + " (local)", "use_local": False}
    local = {"kind": "model", "model": route, "use_local": True}
    rows = [{"id": "network", "model_choice": literal}]
    if not route.startswith("claudexor"):  # subscriptions cannot be local
        rows.append({"id": "local", "model_choice": local})
    _seed_registry(tmp_path, rows)
    result = cc.update_projects_model_choice(tmp_path, "*", {"kind": "main"}, match_model=literal["model"])
    assert result["sample_project_ids"] == ["network"]
    if not route.startswith("claudexor"):
        assert cc.read_model_choice(tmp_path, "local") == local


def test_remote_batch_uses_one_engine_view_and_checks_each_rooms_own_consent_once(tmp_path, monkeypatch):
    from ouroboros import remote_recipients as recipients
    from tests._remote_recipient_fixtures import THERE, _settings, _who

    choice = {"kind": "model", "model": THERE, "use_local": False}
    _seed_registry(tmp_path, [{"id": "garden", recipients.ROOM_KEY: [_who()]}, {"id": "atlas"}])
    reads, checked = [], []
    original = recipients.judge_room_choice

    def judge(project, choice, *, known):
        checked.append(project["id"])
        return original(project, choice, known=known)

    monkeypatch.setattr(recipients, "judge_room_choice", judge)
    monkeypatch.setattr(recipients, "_saved_settings", lambda: reads.append("read") or _settings())
    path = registry._registry_path(tmp_path)
    before = path.read_bytes()
    with pytest.raises(recipients.RecipientsUnconfirmed):
        cc.update_projects_model_choice(tmp_path, "*", choice)
    assert path.read_bytes() == before
    assert reads == ["read"] and checked == ["garden", "atlas"]
    cc._update_room(tmp_path, "atlas", lambda row: row.update({recipients.ROOM_KEY: [_who()]}))
    reads.clear()
    checked.clear()
    result = cc.update_projects_model_choice(tmp_path, ["garden", "atlas", "garden"], choice)
    assert reads == ["read"] and checked == ["garden", "atlas"]
    assert result["updated_count"] == 2
    assert all(cc.read_room(tmp_path, pid)[recipients.ROOM_KEY] == [_who()] for pid in checked)
