"""Skill builders, review payloads and offline Skills API fixtures shared by the review suites."""

from __future__ import annotations

import json
import pathlib
import queue
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ouroboros import usage_accounting as ua
from ouroboros.tools.registry import ToolContext


_NEW_SKILL_REVIEW_PASS_ITEMS = [
    {"item": "inject_chat_minimization", "verdict": "PASS", "severity": "critical", "reason": "Not applicable"},
    {"item": "event_subscription_minimization", "verdict": "PASS", "severity": "critical", "reason": "Not applicable"},
    {"item": "companion_process_safety", "verdict": "PASS", "severity": "critical", "reason": "Not applicable"},
    {"item": "host_token_handling", "verdict": "PASS", "severity": "critical", "reason": "Not applicable"},
    {"item": "error_handling", "verdict": "PASS", "severity": "advisory", "reason": "ok"},
    {"item": "integration_preflight", "verdict": "PASS", "severity": "advisory", "reason": "ok"},
    {"item": "bug_hunting", "verdict": "PASS", "severity": "critical", "reason": "ok"},
    {"item": "completion_notification", "verdict": "PASS", "severity": "advisory", "reason": "Not applicable"},
    {"item": "context_snapshot_discipline", "verdict": "PASS", "severity": "advisory", "reason": "Not applicable"},
]


def _pass_array_for_script_skill() -> str:
    """Return a JSON array that PASSes every applicable skill checklist item."""
    return json.dumps(
        [
            {"item": "manifest_schema", "verdict": "PASS", "severity": "critical", "reason": "ok"},
            {"item": "permissions_honesty", "verdict": "PASS", "severity": "critical", "reason": "ok"},
            {"item": "no_repo_mutation", "verdict": "PASS", "severity": "critical", "reason": "ok"},
            {"item": "path_confinement", "verdict": "PASS", "severity": "critical", "reason": "ok"},
            {"item": "env_allowlist", "verdict": "PASS", "severity": "critical", "reason": "ok"},
            {"item": "timeout_and_output_discipline", "verdict": "PASS", "severity": "advisory", "reason": "ok"},
            {
                "item": "extension_namespace_discipline",
                "verdict": "PASS",
                "severity": "critical",
                "reason": "Not applicable — type != extension",
            },
            {
                "item": "widget_module_safety",
                "verdict": "PASS",
                "severity": "critical",
                "reason": "Not applicable — no module widget",
            },
            *_NEW_SKILL_REVIEW_PASS_ITEMS,
        ]
    )


def _make_actor(model: str, text: str) -> dict:
    """Mimic the flattened actor shape produced by _parse_model_response."""
    return {
        "model": model,
        "request_model": model,
        "provider": "openrouter",
        "verdict": "REVIEW",
        "text": text,
        "tokens_in": 100,
        "tokens_out": 50,
    }


def _build_skill(
    tmp_path: pathlib.Path,
    *,
    name: str = "weather",
    env_from_settings: list[str] | None = None,
) -> pathlib.Path:
    skills_root = tmp_path / "skills"
    skill_dir = skills_root / name
    (skill_dir / "scripts").mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        (
            "---\n"
            f"name: {name}\n"
            "description: Check the weather.\n"
            "version: 0.1.0\n"
            "type: script\n"
            "runtime: python3\n"
            "timeout_sec: 30\n"
            + (
                "env_from_settings: [" + ", ".join(env_from_settings) + "]\n"
                if env_from_settings else ""
            )
            + "scripts:\n"
            "  - name: fetch.py\n"
            "    description: Fetch data.\n"
            "---\n"
            "body\n"
        ),
        encoding="utf-8",
    )
    (skill_dir / "scripts" / "fetch.py").write_text("print('hi')\n", encoding="utf-8")
    return skills_root


def _make_ctx(tmp_path: pathlib.Path) -> ToolContext:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    drive_root = tmp_path / "drive"
    drive_root.mkdir()
    return ToolContext(repo_dir=repo_dir, drive_root=drive_root)


def _patch_review(return_value: str):
    """Patch ``_handle_multi_model_review`` to return a canned result.

    The returned shape mirrors what the real function produces:
    ``json.dumps({"results": [...]})``.
    """
    return patch(
        "ouroboros.tools.review._handle_multi_model_review",
        return_value=return_value,
    )


def _mark_self_authored(skill_dir: pathlib.Path, drive_root: pathlib.Path) -> None:
    """Mark a skill as made here (the payload marker and the owner-state marker)."""
    payload = {
        "schema_version": 1,
        "origin": "self_authored",
        "task_id": "task-1",
        "created_at": "2026-05-13T00:00:00+00:00",
    }
    body = json.dumps(payload) + "\n"
    (skill_dir / ".self_authored.json").write_text(body, encoding="utf-8")
    state_dir = drive_root / "state" / "skills" / skill_dir.name
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "self_authored.json").write_text(body, encoding="utf-8")


def _valid_script_manifest(
    name: str = "weather",
    *,
    runtime: str = "python3",
    timeout_sec: int = 30,
    scripts_only: bool = True,
) -> str:
    return (
        "---\n"
        f"name: {name}\n"
        "description: Simple greeter.\n"
        "version: 0.1.0\n"
        f"type: {'script' if scripts_only else 'extension'}\n"
        f"runtime: {runtime}\n"
        f"timeout_sec: {timeout_sec}\n"
        "scripts:\n"
        "  - name: hello.py\n"
        "    description: Print hello.\n"
        "---\n"
        "# body\n"
    )


def _build_script_skill(
    skills_root: pathlib.Path,
    name: str,
    *,
    script_body: str = "print('hello from skill')\n",
    manifest: str | None = None,
) -> pathlib.Path:
    skill_dir = skills_root / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(manifest or _valid_script_manifest(name), encoding="utf-8")
    scripts = skill_dir / "scripts"
    scripts.mkdir(exist_ok=True)
    (scripts / "hello.py").write_text(script_body, encoding="utf-8")
    return skill_dir


class _PhysicalSend:
    """A reviewer transport faked at the physical send: one settled ledger attempt per send."""

    def __init__(self, *, content=None, gate=None):
        self.content = content if content is not None else json.dumps({"verdict": "PASS", "findings": []})
        self.gate, self.entered, self.attempts = gate, threading.Event(), []

    def chat(self, **kwargs):
        self.entered.set()
        if self.gate is not None:
            assert self.gate.wait(30), "the test never released the seat"
        held = ua.reserve_attempt(ua.AttemptRequest(model=kwargs["model"], provider="fixture", reservation_usd=0.05))
        ua.mark_dispatched(held)
        ua.settle_attempt(held, {"prompt_tokens": 10, "completion_tokens": 5}, cost_usd=0.02, cost_final=True)
        self.attempts.append(held.attempt_id)
        return {"content": self.content}, {"prompt_tokens": 10, "completion_tokens": 5, "cached_tokens": 0,
                                           "cost": 0.02, "provider": "fixture", "ledger_attempt_ids": [held.attempt_id]}


@pytest.fixture
def server_bus(monkeypatch):
    """The server process's attached event bus (``workers.get_event_q``'s process-lifetime queue)."""
    from supervisor import workers

    bus = queue.Queue()
    monkeypatch.setattr(workers, "_EVENT_Q", bus)
    monkeypatch.setattr(workers, "_EVENT_Q_SHUTDOWN", False)
    return bus


CLEAN_SKILL_ANSWER = "[]\nNO_FINDINGS"


@pytest.fixture
def skill_door(tmp_path, monkeypatch, server_bus):
    """``POST /api/skills/weather/review`` over the shipped wave: a reviewable skill in the drive, the
    installed body as its governance root and a review pool. Nothing names the skill to the seats or the
    ledger by hand; only the provider send (``_PhysicalSend``) and, for a session seat, the engine are fakes."""
    import server as srv

    from tests import _contributor_packet_shared as shared
    from tests._extension_dispatch_harness import _make_client, _stop_patches
    from tests.review_pool_rosters import FACTORY_MODELS, pool_roster, pool_seat, set_review_pool

    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_REVIEW_ENFORCEMENT", "advisory")
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", "")
    monkeypatch.setenv("TOTAL_BUDGET", "1000")
    monkeypatch.delenv("OUROBOROS_REVIEW_MAX_CYCLES", raising=False)
    system = shared.init_installed_body(tmp_path / "ouroboros")["repo"]
    drive = tmp_path / "ouroboros" / "data"
    for sub in ("logs", "locks", "state"):
        (drive / sub).mkdir(parents=True)
    _build_script_skill(drive / "skills" / "external", "weather")
    transport = _PhysicalSend(content=CLEAN_SKILL_ANSWER)
    monkeypatch.setattr("ouroboros.tools.review.LLMClient", lambda: transport)
    client, _unused, patches = _make_client(tmp_path, monkeypatch)
    srv.app.app.state.drive_root, srv.app.app.state.repo_dir = drive, system

    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-review-key")

    def pool(*session_rows, api=True):
        api_rows = [pool_seat(f"review-{index}", model) for index, model in enumerate(FACTORY_MODELS[:2], start=1)]
        set_review_pool(monkeypatch, pool_roster(*(api_rows if api else []), *session_rows))

    pool()
    try:
        yield SimpleNamespace(client=client, drive=drive, transport=transport, bus=server_bus, pool=pool)
    finally:
        _stop_patches(patches)


def _until(predicate, timeout=60.0, what="the condition"):
    deadline = time.monotonic() + timeout
    while not (value := predicate()):
        assert time.monotonic() < deadline, f"{what} did not happen in {timeout:g}s"
        time.sleep(0.05)
    return value
