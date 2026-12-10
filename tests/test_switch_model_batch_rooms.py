"""Targeted tests for Commit C4: batch switch_model(scope='room') with project_id='*' / list and match_model."""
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
        if "model_choice" in spec:
            saved["model_choice"] = spec["model_choice"]
        else:
            saved.pop("model_choice", None)
        if spec.get("lifecycle") and spec["lifecycle"] != registry.PROJECT_ACTIVE:
            saved["lifecycle"] = spec["lifecycle"]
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

    def fail_on_r2(project, choice):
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
    reloaded = registry._load(root, strict=True)["projects"]
    row_def = next(p for p in reloaded if p["id"] == "or-def")
    assert "model_choice_copied" not in row_def
