"""Synthetic Settings HTTP fixtures shared by writer and projection tests."""

import pytest
from starlette.applications import Starlette
from starlette.routing import Route


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    from ouroboros import config as cfg
    from ouroboros import server_process

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    settings_path = data_dir / "settings.json"
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir, raising=True)
    monkeypatch.setattr(cfg, "SETTINGS_PATH", settings_path, raising=True)
    cfg.reset_runtime_mode_baseline_for_tests()
    monkeypatch.setattr(server_process, "_applied_restart_settings", {
        key: cfg.SETTINGS_DEFAULTS[key] for key in (
            "OUROBOROS_SERVER_HOST", "OUROBOROS_HOST_SERVICE_PORT", "OUROBOROS_UI_DIR",
            "OUROBOROS_SKILLS_REPO_PATH")})
    yield settings_path
    cfg.reset_runtime_mode_baseline_for_tests()


def settings_app(monkeypatch, settings_path, *, side_effects=False):
    """The saving endpoint over ``settings_path`` without a boot. ``side_effects`` keeps what a save does next (MCP,
    skills, the code copy's token), all but the queue's own timeouts, which would outlive the test."""
    from ouroboros.gateway import settings as settings_mod

    monkeypatch.setattr(settings_mod, "apply_runtime_provider_defaults", lambda s: (s, False, []))
    monkeypatch.setattr(settings_mod, "_start_supervisor_if_needed_for_request", lambda *_a, **_k: False)
    monkeypatch.setattr(settings_mod, "_apply_settings_to_env", lambda *_a, **_k: None)
    if side_effects:
        monkeypatch.setattr("supervisor.queue.refresh_timeouts_from_settings", lambda _settings: None)
    else:
        monkeypatch.setattr(settings_mod, "_apply_settings_save_side_effects", lambda *_a, **_k: None)
    app = Starlette(routes=[Route("/api/settings", endpoint=settings_mod.api_settings_post, methods=["POST"])])
    app.state.drive_root = settings_path.parent
    app.state.repo_dir = settings_path.parent
    return app
