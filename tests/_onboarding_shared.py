"""Synthetic subscription inventory and the real setup transaction over a temporary settings file."""

import json

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros.configured_subagents import SUBAGENTS_SETTING
from ouroboros.settings_setup_contract import ONBOARDING_COMPLETED_KEY
from ouroboros.subscription_install_presets import PRESET_MARKER_KEY

_PROVIDER_ENV = (
    "OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "MINIMAX_API_KEY",
    "CLOUDRU_FOUNDATION_MODELS_API_KEY", "GIGACHAT_CREDENTIALS", "GIGACHAT_USER",
    "GIGACHAT_PASSWORD", "OPENAI_COMPATIBLE_BASE_URL", "OPENAI_BASE_URL",
    "USE_LOCAL_MAIN", "USE_LOCAL_HEAVY", "USE_LOCAL_LIGHT", "USE_LOCAL_FALLBACK",
    "USE_LOCAL_CONSCIOUSNESS", "LOCAL_MODEL_SOURCE", PRESET_MARKER_KEY,
    "OUROBOROS_REVIEWER_SLOTS", SUBAGENTS_SETTING, "OUROBOROS_SUBAGENT_HARNESS",
    "OUROBOROS_SAFETY_MODE",
    ONBOARDING_COMPLETED_KEY,
)


# Use the same unified credential profiles and pool pointers as the Accounts panel.
# Only the engine's accountPools[].next_up names the next account in rotation.
def _pool(harness, next_up):
    return {"harness_id": harness, "next_up": next_up}


def _profile(harness, profile_id, *, kind="config_dir_login", enabled=True,
             availability="available", verification="passed"):
    return {
        "profile": {"profile_id": profile_id, "harness_id": harness,
                    "display_name": profile_id, "credential_kind": kind,
                    "enabled": enabled},
        "status": {"profile_id": profile_id, "harness_id": harness,
                   "availability": availability, "verification": verification,
                   "verification_source": "vendor"},
        "identity": {"email": "owner@example.com", "plan": "pro"},
    }


def _routed(*harnesses):
    """Each harness's migrated default login, next up for its own pool."""
    return {"profiles": [_profile(harness, f"{harness}-default") for harness in harnesses],
            "harnessAccounts": [],
            "accountPools": [_pool(harness, {"kind": "profile", "profileId": f"{harness}-default"})
                             for harness in harnesses]}


LIVE_SNAPSHOT = {
    "daemon": {"state": "running"},
    "harnesses": [
        {
            "id": "claude", "status": "ok", "enabled": True,
            "access_profiles_supported": ["readonly", "workspace_write"],
            "models": [{"id": "claude-opus-5-5"}, {"id": "claude-opus-5"}, {"id": "claude-sonnet-5"},
                       {"id": "claude-fable-5"}, {"id": "claude-opus-4-6"}],
        },
        {
            "id": "codex", "status": "ok", "enabled": True,
            "models": [{"id": "gpt-5.6-sol"}, {"id": "gpt-5.6-terra"}, {"id": "gpt-5.5"}],
        },
    ],
    "profiles": _routed("claude", "codex"),
}

WIZARD_PAYLOAD = {
    "OPENROUTER_API_KEY": "sk-or-v1-abcdefghijklmnop",
    "OUROBOROS_MODEL": "openai/gpt-5.6-luna",
    "OUROBOROS_RUNTIME_MODE": "advanced",
    "TOTAL_BUDGET": 25.0,
    "OUROBOROS_PER_TASK_COST_USD": 5.0,
}


def _row(ident, review, pin="", **route):
    return {"subagent_id": ident, "recommended_use": "Reviews.", **({"review_eligible": True} if review else {}),
            "route": {"kind": "agent_session", "target_id": "codex=gpt-5.6-sol", "credential_profile_id": pin, **route}}


class _Harness:
    """One isolated onboarding server plus the calls it made."""

    def __init__(self, client, settings_path, calls):
        self.client = client
        self.settings_path = settings_path
        self.calls = calls

    def saved(self) -> dict:
        if not self.settings_path.exists():
            return {}
        return json.loads(self.settings_path.read_text(encoding="utf-8"))


@pytest.fixture
def onboarding(monkeypatch, tmp_path):
    """Build the endpoint over an isolated settings file (real writes)."""
    import ouroboros.config as config
    import ouroboros.gateway.onboarding as gw_onboarding
    import ouroboros.gateway.settings as gw_settings

    for key in _PROVIDER_ENV:
        monkeypatch.delenv(key, raising=False)
    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "SETTINGS_PATH", settings_path)

    calls: dict = {"snapshot": 0, "env": [], "supervisor": 0, "side_effects": 0}

    def _snapshot():
        calls["snapshot"] += 1
        payload = calls.get("snapshot_payload", LIVE_SNAPSHOT)
        if isinstance(payload, Exception):
            raise payload
        return {"reads": {"accounts": "ok", "catalog": "ok"}, **payload}  # the status read stamps each facet it answered

    monkeypatch.setattr(gw_onboarding, "_read_harness_snapshot", _snapshot)
    original_apply_settings = config.apply_settings_to_env

    def apply_settings(settings, *, environ=None):
        if environ is not None:
            return original_apply_settings(settings, environ=environ)
        calls["env"].append(dict(settings))

    monkeypatch.setattr(config, "apply_settings_to_env", apply_settings)

    def _supervisor(_request, _settings):
        calls["supervisor"] += 1
        return True

    def _side_effects(*_a, **_k):
        calls["side_effects"] += 1

    monkeypatch.setattr(gw_settings, "_start_supervisor_if_needed_for_request", _supervisor)
    monkeypatch.setattr(gw_settings, "_apply_settings_save_side_effects", _side_effects)
    # The starter installer runs in the background after a completed save (tests below).
    monkeypatch.setattr(gw_onboarding, "after_onboarding",
                        lambda drive_root, ids, **_k: calls.setdefault("starter", []).append((drive_root, ids)))

    app = Starlette(routes=[
        Route("/api/onboarding/subagents/preview",
              endpoint=gw_onboarding.api_onboarding_subagents_preview, methods=["POST"]),
        Route("/api/onboarding/complete",
              endpoint=gw_onboarding.api_onboarding_complete, methods=["POST"]),
    ])
    app.state.drive_root = tmp_path
    app.state.repo_dir = tmp_path / "repo"
    with TestClient(app) as client:
        yield _Harness(client, settings_path, calls)
