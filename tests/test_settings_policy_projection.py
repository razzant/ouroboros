"""Owner Settings projection keeps configured and effective policy truthful."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from starlette.requests import Request


def test_setup_contract_exposes_cyber_pro_as_fourth_access_level():
    from ouroboros.settings_setup_contract import build_setup_contract

    modes = build_setup_contract("web")["runtimeModes"]
    assert [mode["value"] for mode in modes] == [
        "light", "advanced", "pro", "cyber_pro"
    ]
    cyber = modes[-1]
    assert cyber["label"] == "Cyber Pro"
    assert cyber["copy"] == "Full say over itself and this computer. Asks for reviews when it judges."
    assert modes[2]["copy"] == "May change its protected core. Asks for a review before committing new code."
    # Panic and the owner's other controls still stop it, so the copy never says nothing blocks.
    assert "Blocking" not in cyber["copy"] and "Advisory" not in cyber["copy"]
    assert "nothing blocks" not in cyber["copy"] and "owner-controlled" not in cyber["copy"]


def test_policy_projection_distinguishes_restart_and_next_task(tmp_path, monkeypatch):
    import ouroboros.config as config
    import ouroboros.gateway.settings as gateway

    config.initialize_runtime_mode_baseline("advanced")
    path = tmp_path / "settings.json"
    path.write_text('{"OUROBOROS_SAFETY_MODE": "light"}', encoding="utf-8")
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    monkeypatch.setenv("OUROBOROS_SAFETY_MODE", "full")
    monkeypatch.setattr(config, "normalize_safety_mode", lambda value: str(value or "full"))
    monkeypatch.setattr(gateway, "_has_started_agent_tasks", lambda: True)

    state = gateway._build_policy_state({
        "OUROBOROS_RUNTIME_MODE": "cyber_pro",
        "OUROBOROS_SAFETY_MODE": "light",
        "OUROBOROS_REVIEW_ENFORCEMENT": "blocking",
    }, raw={"OUROBOROS_SAFETY_MODE": "light"}, unreadable=False)

    assert state["access"] == {
        "configured": "cyber_pro",
        "effective": "advanced",
        "current_process": "advanced",
        "next_task": "cyber_pro",
        "restart_required": True,
        "applies": "restart",
    }
    assert state["supervisor"]["current_process"] == "full"
    assert state["supervisor"]["next_task"] == "light"
    assert state["supervisor"]["pending"] is True
    assert state["supervisor"]["active_task_snapshot"] is True
    assert state["supervisor"]["applies"] == "next_task"
    assert "review" not in state, "the retired review-enforcement axis is never projected, whatever the document says"
    assert state["running_task_snapshot"] is True


def test_an_idle_install_shows_the_level_now_that_its_next_task_gets(tmp_path, monkeypatch):
    """The process column reads as ``get_safety_mode`` does outside a task, on the same document read: an idle new
    install shows ``light`` now and next, before its first save and right after one that projects nothing into this
    process (no "full now, light next task"); a file that omits the level shows ``full`` in both columns."""
    import ouroboros.config as config
    import ouroboros.gateway.settings as gateway
    from ouroboros.gateway.owner_settings import _owner_update_settings, fields_on_saved_document, settings_read_view

    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    for key in ("OUROBOROS_SAFETY_MODE", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(gateway, "_has_started_agent_tasks", lambda: False)

    def shown() -> list:
        read: dict = {}
        settings, _document = settings_read_view(snapshot_out=read)
        state = gateway._build_policy_state(settings, raw=read["raw"], unreadable=read["unreadable"])
        rows = [state[axis] for axis in ("supervisor", "consciousness_supervisor")]
        assert (config.get_safety_mode(), config.get_safety_mode("consciousness")) == tuple(
            row["current_process"] for row in rows)
        return [(row["current_process"], row["next_task"], row["source"], row["pending"]) for row in rows]

    assert shown() == [("light", "light", "default", False), ("full", "full", "default", False)]
    _owner_update_settings(fields_on_saved_document({"TOTAL_BUDGET": 25.0}))  # projects nothing into os.environ
    assert shown() == [("light", "light", "saved", False), ("full", "full", "saved", False)]
    config.SETTINGS_PATH.write_text(json.dumps({"TOTAL_BUDGET": 25.0}), encoding="utf-8")
    assert shown()[0] == ("full", "full", "default", False)


def test_settings_get_exposes_policy_state_in_existing_meta(monkeypatch):
    import ouroboros.gateway.settings as gateway

    settings = {
        "OUROBOROS_RUNTIME_MODE": "cyber_pro",
        "OUROBOROS_SAFETY_MODE": "full",
    }
    monkeypatch.setattr(gateway, "settings_read_view", lambda **_: (dict(settings), {}))
    monkeypatch.setattr(gateway, "apply_runtime_provider_defaults", lambda value: (value, False, []))
    monkeypatch.setattr(gateway, "_build_network_meta", lambda *_args: {})
    monkeypatch.setattr(gateway, "_port_file", lambda _request: SimpleNamespace(exists=lambda: False))
    monkeypatch.setattr(gateway, "_default_port", lambda _request: 8765)
    monkeypatch.setattr(gateway, "_has_started_agent_tasks", lambda: False)
    monkeypatch.setattr(gateway, "_build_policy_state", lambda _value, **_: {
        "access": {"configured": "cyber_pro", "effective": "advanced", "current_process": "advanced", "next_task": "cyber_pro", "restart_required": True, "applies": "restart"},
        "supervisor": {"configured": "full", "effective": "full", "current_process": "full", "next_task": "full", "pending": False, "applies": "next_task", "active_task_snapshot": False},
        "running_task_snapshot": False,
    })
    scope = {
        "type": "http", "method": "GET", "path": "/api/settings",
        "headers": [], "query_string": b"", "client": ("test", 1),
        "app": SimpleNamespace(state=SimpleNamespace()),
    }
    response = asyncio.run(gateway.api_settings_get(Request(scope)))
    payload = json.loads(response.body)
    assert payload["_meta"]["policy_state"]["access"]["restart_required"] is True


def test_a_managed_deployment_projects_what_its_policy_fixes_and_no_secret(tmp_path, monkeypatch):
    import hashlib
    import ouroboros.gateway.settings as gateway
    from ouroboros import config, deployment_policy

    policy = tmp_path / "admin" / "deployment-policy.json"
    policy.parent.mkdir()
    policy.write_text(json.dumps({"version": 1, "access": {"max": "advanced"}, "safety": {
        "min_coverage": "full", "checker": {"model": "anthropic@safety::claude-opus-5-5"}},
        "rules": "Keep customer records internal."}), encoding="utf-8")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-never-projected")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    monkeypatch.setenv("OUROBOROS_SAFETY_MODE", "off")
    monkeypatch.setattr(gateway, "_has_started_agent_tasks", lambda: False)
    config.reset_runtime_mode_baseline_for_tests()
    deployment_policy.reset_for_tests()
    try:
        unmanaged = gateway._build_policy_state({"OUROBOROS_RUNTIME_MODE": "cyber_pro"}, raw=None, unreadable=False)
        monkeypatch.setenv(deployment_policy.POLICY_ENV, str(policy))
        deployment_policy.reset_for_tests()
        managed = gateway._build_policy_state({"OUROBOROS_RUNTIME_MODE": "cyber_pro"}, raw=None, unreadable=True)
    finally:
        deployment_policy.reset_for_tests()
    assert "deployment" not in unmanaged and unmanaged["access"]["effective"] == "cyber_pro"
    assert managed["deployment"] == {
        "source": "deployment_policy", "version": 1,
        "digest": hashlib.sha256(policy.read_bytes()).hexdigest()[:16],
        "access_max": "advanced", "min_coverage": "full",
        "checker": {"model": "anthropic@safety::claude-opus-5-5", "account": "", "fallbacks": [],
                    "connections": ["anthropic@safety"], "fields": [], "local": False},
        "allowed_exits": ["repeat_after_dangerous", "release_after_dangerous"],  # checker: no unjudged release
        "organization_rules": True, "extensions": None,
    }
    assert (managed["access"]["effective"], managed["supervisor"]["effective"]) == ("advanced", "full")
    for name in ("supervisor", "consciousness_supervisor"):
        assert managed[name]["source"] == "deployment_policy"
        assert managed[name]["next_task"] == "full" and "configured" not in managed[name]
    assert "sk-ant" not in json.dumps(managed) and "Keep customer records" not in json.dumps(managed)
