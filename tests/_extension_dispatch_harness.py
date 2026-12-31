"""Real loader → ToolRegistry → tool-batch harness for extension dispatch tests.

This process acts as the server that publishes and loads extensions, settings and the skills repository are pinned,
one batch runs through the real loop executor, and only the Safety Supervisor's physical model call is scripted.
Shared by the extension dispatch tests. Test modules that call ``init_server_process_pid`` import
``_restore_server_pid`` to keep both the in-process role and the inherited environment local to each test.
"""
from __future__ import annotations

import json
import os
import pathlib

import pytest

from ouroboros import extension_companion


@pytest.fixture(autouse=True)
def _restore_server_pid():
    key = "OUROBOROS_SERVER_PROCESS_PID"
    original_pid, original_env = extension_companion._SERVER_PROCESS_PID, os.environ.get(key)
    try:
        yield
    finally:
        extension_companion._SERVER_PROCESS_PID = original_pid
        if original_env is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = original_env


def as_server() -> None:
    extension_companion.init_server_process_pid(os.getpid())


def settings_and_repo(monkeypatch, repo_root: pathlib.Path) -> None:
    from ouroboros import config

    # Both functions can be bound by the first ToolRegistry constructed here.
    settings_path = repo_root.parent / "extension-dispatch-settings.json"
    settings_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(config, "SETTINGS_PATH", settings_path)
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(repo_root))


def batch(registry, drive_root, *calls, task_id: str = "genprobe-task"):
    """Run ``calls`` as one model batch through the real executor; returns its results and their start rows."""
    from ouroboros.loop_tool_execution import execute_tool_batch

    logs = drive_root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    results, control = execute_tool_batch(list(calls), registry, logs, task_id, None, {})
    assert control is None
    starts = {}
    for line in (logs / "tools.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("type") == "tool_call_started":
            starts[row["tool_call_id"]] = row
    return results, starts


def supervisor(monkeypatch, verdict="SAFE", runtime="advanced"):
    """The real Safety path; only the physical model call is recorded and answers ``verdict`` (an exception: no answer)."""
    from ouroboros import safety
    from tests._safety_fixtures import reset_safety_stores

    prompts: list[str] = []
    reset_safety_stores()
    monkeypatch.setattr(safety, "_SAFETY_STORM_UNTIL", 0)
    monkeypatch.setattr(safety, "_CHAIN_STORMS", {})
    monkeypatch.setattr(safety, "_resolve_safety_routing", lambda _selection=None: (False, False, None))
    monkeypatch.setattr(safety, "safety_route", lambda: ("fixture/checker", False))
    monkeypatch.setattr(safety, "get_safety_mode", lambda *_a: "full")
    monkeypatch.setattr(safety, "get_runtime_mode", lambda: runtime)
    monkeypatch.setattr(safety, "_emit_durable_safety_event", lambda *_a, **_k: None)

    def model(**kwargs):
        prompts.append(kwargs["user_prompt"])
        if isinstance(verdict, Exception):
            raise verdict
        return {"content": json.dumps({"status": verdict, "reason": "fixture verdict"})}, {}

    monkeypatch.setattr(safety, "_safety_model_call", model)
    return prompts


def brief_evidence(prompt: str) -> dict:
    """The host evidence of one Supervisor prompt."""
    evidence = prompt.split("Host evidence (provenance is not consent):\n", 1)[1].split("\nProposed tool call:\n", 1)[0]
    return json.loads(evidence)


def brief_place(prompt: str) -> dict:
    """The ``subject.place`` host facts of one Supervisor prompt."""
    return brief_evidence(prompt)["subject"]["place"]


def _make_client(tmp_path: pathlib.Path, monkeypatch):
    """Return ``(client, drive_root, patches)`` — Starlette TestClient with drive_root pinned.

    Tests that prefer the auto-cleanup variant should use the ``client_env``
    fixture in test_extensions_api instead of calling this directly.
    """
    from unittest.mock import patch
    from starlette.testclient import TestClient

    import server as srv

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    drive_root = tmp_path / "drive"
    drive_root.mkdir()
    # ``srv.app`` is the NetworkAuthGate wrapper; the inner Starlette is at
    # ``srv.app.app``. Pin ``drive_root`` / ``repo_dir`` on the inner state.
    srv.app.app.state.drive_root = drive_root  # type: ignore[attr-defined]
    srv.app.app.state.repo_dir = tmp_path / "repo"  # type: ignore[attr-defined]

    patches = [
        patch.object(srv, "_start_supervisor_if_needed", lambda *_a, **_k: None),
        patch.object(srv, "_apply_settings_to_env", lambda *_a, **_k: None),
        patch.object(srv, "apply_runtime_provider_defaults", lambda s: (s, False, [])),
        patch("ouroboros.server_auth.get_configured_network_password", return_value=""),
    ]
    for p in patches:
        p.start()
    client = TestClient(srv.app)
    return client, drive_root, patches


def _stop_patches(patches):
    for p in patches:
        try:
            p.stop()
        except RuntimeError:
            pass
