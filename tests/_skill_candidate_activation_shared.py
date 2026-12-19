"""Offline activation world and helpers for activation and startup tests."""

from __future__ import annotations

import json
import re
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import capability_evidence, extension_loader, platform_file_rename, safety, skill_lifecycle_queue
from ouroboros import skill_candidate_activation as activation
from ouroboros.llm import LLMClient
from ouroboros.review_dispatch import invoke_bound_api_review_paid_stamp
from ouroboros.skill_grant_follow import save_skill_grants
from ouroboros.skill_loader import SkillReviewState, compute_content_hash, find_skill, save_enabled, save_review_state
from ouroboros.tools.registry import ToolRegistry
from tests._extension_loader_shared import _write_ext_skill, version_plugin
from tests.review_pool_rosters import pool_roster, pool_seat, set_review_pool


NAME = "activation_probe"
SEATS = ("openai/gpt-5.6-sol", "anthropic/claude-sonnet-4.6")


def _package(parent, label):
    return _write_ext_skill(parent, NAME, plugin_body=version_plugin(label), permissions=["tool"],
                            extra_frontmatter='plugin_api: "2.7"\n')


def _observe(world):
    result = world.consumer.execute_result(world.surface, {})
    return result.text if result.status == "ok" else None


@pytest.fixture(name="world")
def _world(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    drive, workspace = tmp_path / "profile", tmp_path / "workspace"
    for leaf in ("state", "logs", "locks"):
        (drive / leaf).mkdir(parents=True)
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", "")
    monkeypatch.setenv("OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS", "true")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-review-key")  # synthetic admission; answers are local doubles
    monkeypatch.setenv("OUROBOROS_SAFETY_MODE", "off")
    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_kw: (True, ""))
    monkeypatch.setattr(skill_lifecycle_queue, "_send_progress", lambda *_a, **_kw: None)
    probe = capability_evidence.probe
    monkeypatch.setattr(capability_evidence, "probe", lambda *a, **kw: probe(*a, **{**kw, "allow_fetch": False}))
    connect = socket.socket.connect

    def reject_network(sock, address):
        assert sock.family not in (socket.AF_INET, socket.AF_INET6), f"unexpected network call: {address!r}"
        return connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", reject_network)
    set_review_pool(monkeypatch, pool_roster(*(pool_seat(f"seat-{i}", route) for i, route in enumerate(SEATS))))
    writer, consumer = ToolRegistry(repo, drive), ToolRegistry(repo, drive)
    writer._ctx.task_id, consumer._ctx.task_id = "activation-writer", "activation-consumer"
    writer._ctx.workspace_root, writer._ctx.workspace_mode = workspace, "external_workspace"
    live = _package(drive / "skills" / "external", "v1")
    digest = compute_content_hash(live, manifest_entry="plugin.py")
    save_review_state(drive, NAME, SkillReviewState(status="clean", content_hash=digest))
    save_skill_grants(drive, NAME, [], content_hash=digest, requested_keys=[], granted_permissions=["tool"],
                      requested_permissions=["tool"])
    save_enabled(drive, NAME, True, actor="owner_ui")
    assert extension_loader.load_extension(find_skill(drive, NAME), lambda: {}, drive_root=drive) is None
    world = SimpleNamespace(live=live, drive=drive, writer=writer, consumer=consumer, sent=[],
                            source=_package(workspace, "v2"), candidate={"root": "active_workspace", "path": NAME},
                            surface=extension_loader.extension_surface_name(NAME, "version"))
    assert _observe(world) == "v1"
    return world


def _review(world, monkeypatch, *, answer_text="[]\nNO_FINDINGS"):
    def answer(_llm, *, model, messages, **_kwargs):
        world.sent.append(model)
        invoke_bound_api_review_paid_stamp()
        return {"content": answer_text}, {"cost": 0.0, "prompt_tokens": 4, "completion_tokens": 2}

    monkeypatch.setattr(LLMClient, "chat", answer)
    result = world.writer.execute_result("skill_review", {"skill": world.live.name, "candidate": world.candidate})
    assert result.status == "ok", result
    match = re.search(r"^Review reference: (\{.*\})$", result.text, re.M)
    assert match and sorted(world.sent) == sorted(SEATS), result.text
    return json.loads(match.group(1))


def _activate(world, ref, **extra):
    return world.writer.execute_result("skill_update", {
        "name": world.live.name, "mode": "activate", "candidate": world.candidate, "review_reference": ref, **extra})


def _receipt(result):
    assert result.status == "ok", result
    return json.loads(result.text)


def _journal(world):
    return json.loads(activation.journal_path(world.drive, NAME).read_text(encoding="utf-8"))


class _Interrupted(BaseException):
    """An unwind from the test's filesystem boundary, not a process signal."""


def _unwind_during_landing(world, ref, monkeypatch, *, before_first=False):
    rename = platform_file_rename.rename_exclusive

    def interrupt(path, target):
        if (path == world.live if before_first else target == world.live):
            raise _Interrupted
        return rename(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(platform_file_rename, "rename_exclusive", interrupt)
        with pytest.raises(_Interrupted):
            activation.activate_candidate(world.writer._ctx, world.drive, NAME, world.candidate, ref)
    return _journal(world)
