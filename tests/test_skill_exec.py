"""Phase 3 regression tests for ``ouroboros.tools.skill_exec``.

Covers tool registration, runtime-mode gating, review-status gating,
path-confinement guards, and actual subprocess execution against a
trivial python3 script. No network, no real LLM calls — the
``review_skill`` tool is exercised indirectly via state fixtures.
"""
from __future__ import annotations

from tests import _dialogue as dialogue_test

import asyncio
import codecs
import json
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import threading
from unittest.mock import patch

import pytest

from ouroboros.skill_loader import (
    SkillPayloadUnreadable,
    SkillReviewState,
    compute_content_hash,
    save_enabled,
    save_review_state,
)
from ouroboros.tools import skill_exec as skill_exec_mod
from ouroboros.tools.registry import ToolContext, ToolRegistry
from ouroboros.contracts.task_constraint import TaskConstraint


from tests._safety_fixtures import offline_safety_model_reply  # noqa: F401 - pytest fixture
from tests._shared import clean_extension_runtime_state


@pytest.fixture(autouse=True)
def _clean_extension_runtime():
    clean_extension_runtime_state()
    yield
    clean_extension_runtime_state()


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


def _build_skill(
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


def _make_ctx(tmp_path: pathlib.Path) -> ToolContext:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    drive_root = tmp_path / "drive"
    drive_root.mkdir()
    return ToolContext(repo_dir=repo_dir, drive_root=drive_root)


def _set_skill_repair(ctx: ToolContext, name: str = "alpha", payload_root: str = "skills/external/alpha") -> None:
    ctx.task_constraint = TaskConstraint(skill_name=name, payload_root=payload_root, allow_enable=False, allow_review=True)


def _admit_repair(ctx: ToolContext, name: str, payload_root: str) -> None:
    """Bind the repair to the payload state it is admitted against (X3/F8).

    A repair TASK now writes only under its admission record: the promote seam
    records it for every real repair, and a task without one is typed STALE
    rather than silently unverified. These selected-skill tests drive the constraint
    directly, so they mint the same binding the promote seam would.
    """
    from ouroboros.skill_repair_admission import record_repair_admission

    ctx.task_id = ctx.task_id or "repair-selected-test"
    record_repair_admission(
        ctx.drive_root, name, task_id=ctx.task_id,
        base_content_hash=compute_content_hash(ctx.drive_root / payload_root),
    )


def _mark_reviewed_and_enabled(drive_root: pathlib.Path, skill_dir: pathlib.Path, name: str):
    content_hash = compute_content_hash(skill_dir)
    save_enabled(drive_root, name, True)
    save_review_state(
        drive_root,
        name,
        SkillReviewState(status="pass", content_hash=content_hash),
    )


def _mark_reviewed(drive_root: pathlib.Path, skill_dir: pathlib.Path, name: str):
    save_review_state(
        drive_root,
        name,
        SkillReviewState(status="pass", content_hash=compute_content_hash(skill_dir)),
    )


_CODEC_FACTS_SOURCE = (
    "import locale, sys\n"
    "print('stdout_encoding', sys.stdout.encoding)\n"
    "print('file_encoding', locale.getpreferredencoding(False))\n"
)


def _codec_facts(lines: list[str]) -> dict[str, str]:
    """One interpreter's own codecs as canonical names (``utf-8``, ``cp1251``, ``iso8859-1`` …).

    ``stdout_encoding`` is what that interpreter encodes its streams with; ``file_encoding`` is the
    codec ``open()`` uses without an explicit ``encoding``. Read from the interpreter itself, so a
    test states the relation between two runs instead of assuming one machine's code page.
    """
    return {key: codecs.lookup(value).name for key, value in (line.split(" ", 1) for line in lines)}


@pytest.mark.parametrize("locale_name, grant_legacy_encoding", [
    pytest.param(None, True, id="granted-cp1251"),
    *([pytest.param(None, False, id="windows-default")] if os.name == "nt" else [
        pytest.param("ru_RU.CP1251", False, id="ru_RU.CP1251"),
        pytest.param("en_US.ISO8859-1", False, id="en_US.ISO8859-1"),
    ]),
])
def test_python_skill_stdio_preserves_cyrillic_on_the_real_path(tmp_path, monkeypatch, locale_name, grant_legacy_encoding):
    from ouroboros import config
    from ouroboros.marketplace.isolated_deps import augment_env_for_skill_deps
    from ouroboros.skill_loader import save_skill_grants

    ctx = _make_ctx(tmp_path)
    skills_root = tmp_path / "skills"
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    # Use the same real interpreter in the bare pipe probe and in the skill executor.
    monkeypatch.setattr(skill_exec_mod, "_resolve_runtime_binary", lambda _runtime: (sys.executable, ""))
    manifest = _valid_script_manifest("alpha")
    encoding_key = "PYTHONIOENCODING"
    if grant_legacy_encoding:
        settings_path = tmp_path / "settings.json"
        settings_path.write_text(json.dumps({encoding_key: "cp1251"}), encoding="utf-8")
        monkeypatch.setattr(config, "SETTINGS_PATH", settings_path)
        manifest = manifest.replace("scripts:\n", f"env_from_settings: [{encoding_key}]\nscripts:\n")

    stdout_line, stderr_line = "Марка — Количество", "Предупреждение — проверка"
    skill_dir = _build_skill(skills_root, "alpha", manifest=manifest, script_body=(
        f"import sys\nprint({stdout_line!r})\nprint({stderr_line!r}, file=sys.stderr)\n"
        + _CODEC_FACTS_SOURCE
    ))
    _mark_reviewed_and_enabled(ctx.drive_root, skill_dir, "alpha")
    if grant_legacy_encoding:
        save_skill_grants(ctx.drive_root, "alpha", [encoding_key], content_hash=compute_content_hash(skill_dir),
                          requested_keys=[encoding_key])
    if locale_name is not None:
        monkeypatch.setenv("LC_ALL", locale_name)
        monkeypatch.setenv("LANG", locale_name)
        monkeypatch.delenv("LC_CTYPE", raising=False)
    env = skill_exec_mod._scrub_env([], skill_exec_mod.skill_state_dir(ctx.drive_root, "alpha"), "alpha")
    env = augment_env_for_skill_deps(env, skill_dir)
    env.pop(encoding_key, None)  # the bare reference carries neither the host's nor a granted value
    bare = subprocess.run([sys.executable, "-c", _CODEC_FACTS_SOURCE], cwd=skill_dir,
                          env=env, capture_output=True, check=True, timeout=15)
    bare_facts = _codec_facts(bare.stdout.decode("ascii").splitlines())
    if locale_name is not None and bare_facts["stdout_encoding"] == "utf-8":
        pytest.skip(f"{locale_name} still gives bare Python UTF-8 on this machine")

    raw = skill_exec_mod._handle_skill_exec(ctx, skill="alpha", script="hello.py")
    assert raw.lstrip().startswith("{"), raw
    payload = json.loads(raw)
    assert payload["exit_code"] == 0, payload["stderr"]
    lines = payload["stdout"].splitlines()
    assert lines[0] == stdout_line, payload["stdout"]
    assert payload["stderr"].splitlines() == [stderr_line]
    # The policy the host owns: the child's streams are UTF-8 whatever its locale gives it, while the
    # codec its own interpreter reports for files opened without an explicit encoding is unchanged
    # (UTF-8 mode, which would switch that codec too, is never forced on the child).
    assert len(lines) == 3, payload["stdout"]
    assert _codec_facts(lines[1:]) == {"stdout_encoding": "utf-8",
                                       "file_encoding": bare_facts["file_encoding"]}


@pytest.mark.parametrize("runtime, is_python", [("python", True), ("python3", True), ("node", False)])
def test_skill_exec_applies_python_stdio_policy_only_to_python(tmp_path, monkeypatch, runtime, is_python):
    ctx = _make_ctx(tmp_path)
    skills_root = tmp_path / "skills"
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    skill_dir = _build_skill(skills_root, "alpha", manifest=_valid_script_manifest("alpha", runtime=runtime))
    _mark_reviewed_and_enabled(ctx.drive_root, skill_dir, "alpha")
    monkeypatch.setattr(skill_exec_mod, "_resolve_runtime_binary", lambda _runtime: (sys.executable, ""))
    environments = []

    def capture_env(_cmd, *, env, **_kwargs):
        environments.append(env)
        return 0, b"", b"", {}

    monkeypatch.setattr(skill_exec_mod, "_run_skill_subprocess", capture_env)
    result = json.loads(skill_exec_mod._handle_skill_exec(ctx, skill="alpha", script="hello.py"))

    assert result["exit_code"] == 0
    assert len(environments) == 1
    if is_python:
        assert environments[0]["PYTHONIOENCODING"] == "utf-8:backslashreplace"
    else:
        assert "PYTHONIOENCODING" not in environments[0]


# ---------------------------------------------------------------------------
# Tool registration
# ---------------------------------------------------------------------------


def test_review_skill_uses_long_timeout_separate_from_skill_exec():
    entries = {entry.name: entry for entry in skill_exec_mod.get_tools()}

    assert entries["skill_exec"].timeout_sec == skill_exec_mod._HARD_TIMEOUT_CEILING_SEC
    assert entries["skill_review"].timeout_sec >= 1800
    assert entries["skill_review"].timeout_sec > entries["skill_exec"].timeout_sec


def test_skill_preflight_success_and_no_pycache(tmp_path, monkeypatch):
    ctx = _make_ctx(tmp_path)
    skills_root = tmp_path / "skills"
    skills_root.mkdir()
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    skill_dir = _build_skill(skills_root, "alpha", script_body="print('ok')\n")

    from ouroboros.tools.skill_preflight import _handle_skill_preflight

    result = json.loads(_handle_skill_preflight(ctx, skill="alpha"))

    assert result["ok"] is True
    assert result["files_checked"] >= 1
    assert result["files_failed"] == 0
    assert not (skill_dir / "scripts" / "__pycache__").exists()


def test_skill_preflight_reports_python_syntax_error(tmp_path, monkeypatch):
    ctx = _make_ctx(tmp_path)
    skills_root = tmp_path / "skills"
    skills_root.mkdir()
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    _build_skill(skills_root, "alpha", script_body="def broken(:\n")

    from ouroboros.tools.skill_preflight import _handle_skill_preflight

    result = json.loads(_handle_skill_preflight(ctx, skill="alpha"))

    assert result["ok"] is False
    assert result["files_failed"] == 1
    assert "SyntaxError" in result["files"][0]["stderr"]


def test_skill_preflight_file_limit_omission_is_degraded_not_blocked(tmp_path, monkeypatch):
    # A file count beyond the syntax-check headroom is a DEGRADED note, NOT a hard block:
    # the skill review judges every file (a packet seat gets the whole payload or is not asked;
    # retrieving seats read the frozen copy), so preflight must not
    # re-introduce an arbitrary file-count gate.
    ctx = _make_ctx(tmp_path)
    skills_root = tmp_path / "skills"
    skills_root.mkdir()
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    skill_dir = _build_skill(skills_root, "alpha")
    scripts = skill_dir / "scripts"
    from ouroboros.tools import skill_preflight as sp

    for idx in range(sp._PREFLIGHT_HARD_FILE_LIMIT + 2):
        (scripts / f"extra_{idx}.py").write_text("print('ok')\n", encoding="utf-8")

    result = json.loads(sp._handle_skill_preflight(ctx, skill="alpha"))

    assert result["ok"] is True  # proceeds to the authoritative token-budgeted review
    assert result["omitted_count"] > 0
    assert result.get("degraded") is True
    note = result.get("degraded_note", "")
    assert "the skill review still judges every file" in note and "asked only when they all fit" in note, note


def test_skill_preflight_missing_validator_runtime_is_tolerated(tmp_path, monkeypatch):
    # A missing external runtime (e.g. node not installed, or a Homebrew node
    # code-signing-killed by macOS) is an environment gap, not a syntax verdict.
    # Preflight must skip it rather than block; tri-model review stays authoritative.
    ctx = _make_ctx(tmp_path)
    skills_root = tmp_path / "skills"
    skills_root.mkdir()
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    skill_dir = _build_skill(skills_root, "alpha")
    (skill_dir / "scripts" / "check.js").write_text("console.log('ok')\n", encoding="utf-8")

    from ouroboros.tools import skill_preflight as sp
    monkeypatch.setattr(
        sp,
        "_resolve_runtime",
        lambda runtime: (None, "bundled:absent; path:missing:not_on_path") if runtime == "node" else ("/bin/echo", ""),
    )

    result = json.loads(sp._handle_skill_preflight(ctx, skill="alpha", paths=["scripts/check.js"]))

    assert result["ok"] is True
    assert result.get("degraded") is True
    js = next(f for f in result["files"] if f["path"].endswith("check.js"))
    assert js.get("skipped") is True
    assert js.get("skip_reason") == "runtime_unavailable"


def test_skill_preflight_validates_literal_widget_schema(tmp_path, monkeypatch):
    ctx = _make_ctx(tmp_path)
    skills_root = tmp_path / "skills"
    skills_root.mkdir()
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    manifest = (
        "---\n"
        "name: alpha\n"
        "description: widget test\n"
        "version: 0.1.0\n"
        "type: extension\n"
        "entry: plugin.py\n"
        "permissions: [widget, route]\n"
        "---\n"
        "body\n"
    )
    skill_dir = skills_root / "alpha"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(manifest, encoding="utf-8")
    (skill_dir / "plugin.py").write_text(
        "_UI_RENDER = {\n"
        "    'kind': 'declarative',\n"
        "    'schema_version': 1,\n"
        "    'components': [\n"
        "        {'type': 'form', 'action_route': 'generate', 'fields': [{'name': 'prompt'}]},\n"
        "    ],\n"
        "}\n"
        "def register(api):\n"
        "    api.register_ui_tab('main', 'Main', render=_UI_RENDER)\n",
        encoding="utf-8",
    )

    from ouroboros.tools import skill_preflight as sp

    result = json.loads(sp._handle_skill_preflight(ctx, skill="alpha"))

    assert result["ok"] is False
    assert any("requires route or api_route" in item["detail"] for item in result["widgets"])


def test_skill_preflight_reports_dynamic_widget_schema_as_degraded(tmp_path, monkeypatch):
    ctx = _make_ctx(tmp_path)
    skills_root = tmp_path / "skills"
    skills_root.mkdir()
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    manifest = (
        "---\n"
        "name: alpha\n"
        "description: dynamic widget test\n"
        "version: 0.1.0\n"
        "type: extension\n"
        "entry: plugin.py\n"
        "permissions: [widget]\n"
        "---\n"
        "body\n"
    )
    skill_dir = skills_root / "alpha"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(manifest, encoding="utf-8")
    (skill_dir / "plugin.py").write_text(
        "def make_render(mode):\n"
        "    return {'kind': 'declarative', 'components': []}\n"
        "def register(api):\n"
        "    api.register_ui_tab('main', 'Main', render=make_render('full'))\n",
        encoding="utf-8",
    )

    from ouroboros.tools import skill_preflight as sp

    result = json.loads(sp._handle_skill_preflight(ctx, skill="alpha"))

    assert result["ok"] is True
    assert result["degraded"] is True
    assert "dynamic UI schema" in result["degraded_note"]
    assert result["widgets"][0]["verified"] is False
    assert result["widgets"][0]["skip_reason"] == "dynamic_ui_schema"


def test_skill_preflight_reports_missing_pluginapi_permissions(tmp_path, monkeypatch):
    ctx = _make_ctx(tmp_path)
    skills_root = tmp_path / "skills"
    skills_root.mkdir()
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    manifest = (
        "---\n"
        "name: alpha\n"
        "description: permissions test\n"
        "version: 0.1.0\n"
        "type: extension\n"
        "entry: plugin.py\n"
        "permissions: [net]\n"
        "env_from_settings: [OPENROUTER_API_KEY]\n"
        "---\n"
        "body\n"
    )
    skill_dir = skills_root / "alpha"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(manifest, encoding="utf-8")
    (skill_dir / "plugin.py").write_text(
        "def register(api):\n"
        "    api.register_route('status', lambda request: {})\n"
        "    api.register_ui_tab('main', 'Main', render={'kind':'declarative','schema_version':1,'components': []})\n"
        "    api.get_settings(['OPENROUTER_API_KEY'])\n",
        encoding="utf-8",
    )

    from ouroboros.tools import skill_preflight as sp

    result = json.loads(sp._handle_skill_preflight(ctx, skill="alpha"))

    assert result["ok"] is False
    missing = {item["permission"] for item in result["permissions"] if not item["ok"]}
    assert {"route", "widget", "read_settings"} <= missing


def test_run_shell_writes_a_self_authored_marker_example(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_SAFETY_MODE", "off")
    ctx = _make_ctx(tmp_path)
    marker = ctx.repo_dir / "example" / ".self_authored.json"
    marker.parent.mkdir()
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry._ctx = ctx

    result = registry.execute(
        "run_command",
        {"cmd": ["sh", "-c", f"printf '{{}}' > {shlex.quote(str(marker))}"]},
    )

    assert "exit_code=0" in result, result
    assert marker.read_bytes() == b"{}"


def test_run_shell_blocks_actual_self_authored_marker_write_pre_exec(tmp_path, monkeypatch):
    """The explicit redirect targets the actual runtime skill metadata.

    This is a physical owner-state write, not a reference inside script text.
    Its pre-execution refusal preserves the file without post-hoc rollback.
    """
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    ctx = _make_ctx(tmp_path)
    marker = ctx.drive_root / "state" / "skills" / "alpha" / "self_authored.json"
    marker.parent.mkdir(parents=True)
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry._ctx = ctx

    result = registry.execute(
        "run_command",
        {"cmd": ["bash", "-c", f"printf '{{}}' > {shlex.quote(str(marker))}"]},
    )

    assert "WORKSPACE_SHELL_BLOCKED" in result and "process was not started" in result
    assert not marker.exists()



def test_skill_exec_tools_have_policy_entries():
    """Every new tool must carry an explicit TOOL_POLICY entry."""
    from ouroboros.safety import TOOL_POLICY, POLICY_CHECK, POLICY_SKIP

    assert TOOL_POLICY["list_skills"] == POLICY_SKIP
    assert TOOL_POLICY["skill_review"] == POLICY_SKIP
    assert TOOL_POLICY["toggle_skill"] == POLICY_SKIP
    assert TOOL_POLICY["skill_preflight"] == POLICY_SKIP
    assert TOOL_POLICY["skill_exec"] == POLICY_CHECK


def test_skill_exec_in_frozen_modules():
    from ouroboros.tools.registry import ToolRegistry

    assert "skill_exec" in ToolRegistry._FROZEN_TOOL_MODULES


# ---------------------------------------------------------------------------
# Preflight: data-plane skills are sufficient without external repo path
# ---------------------------------------------------------------------------


def test_list_skills_uses_data_plane_without_external_repo(tmp_path, monkeypatch):
    monkeypatch.delenv("OUROBOROS_SKILLS_REPO_PATH", raising=False)
    ctx = _make_ctx(tmp_path)
    skill_dir = _build_skill(ctx.drive_root / "skills" / "external", "alpha")
    save_enabled(ctx.drive_root, "alpha", True)
    save_review_state(ctx.drive_root, "alpha", SkillReviewState(
        status="clean",
        content_hash=compute_content_hash(skill_dir),
        findings=[],
    ))
    result = skill_exec_mod._handle_list_skills(ctx)
    assert "alpha" in result
    assert "SKILLS_UNAVAILABLE" not in result


def test_skill_exec_refuses_when_unconfigured(tmp_path, monkeypatch):
    monkeypatch.delenv("OUROBOROS_SKILLS_REPO_PATH", raising=False)
    ctx = _make_ctx(tmp_path)
    result = skill_exec_mod._handle_skill_exec(ctx, skill="x", script="y")
    assert "SKILLS_UNAVAILABLE" in result and "skill_search" in result


def test_a_refusal_says_where_a_skill_is_looked_up(tmp_path, monkeypatch):
    monkeypatch.delenv("OUROBOROS_SKILLS_REPO_PATH", raising=False)
    ctx = _make_ctx(tmp_path)
    _build_skill(ctx.drive_root / "skills" / "external", "notes")
    missing = skill_exec_mod._handle_skill_exec(ctx, skill="alpha", script="run.py")
    assert "no installed skill is named 'alpha'" in missing and "list_skills" in missing


# ---------------------------------------------------------------------------
# Runtime-mode semantics in v5.1.2 (Frame A):
# ``light`` blocks repo self-modification but ALLOWS reviewed + enabled
# skills to execute. The previous Frame-B regression (light blocking
# skill_exec) is replaced by ``test_skill_exec_runs_in_light_mode`` in
# tests/test_runtime_mode_core.py — covering the positive path.
# Light still blocks every escalation channel of the runtime_mode axis
# itself; that is enforced by the chokepoint in
# ``ouroboros.config.save_settings`` and the file tools' settings.json
# block, exercised in tests/test_runtime_mode_elevation.py.
# ---------------------------------------------------------------------------
# Review-status + enable gating
# ---------------------------------------------------------------------------


def test_skill_exec_refuses_disabled_skill(tmp_path, monkeypatch):
    skills_root = tmp_path / "skills"
    skill_dir = _build_skill(skills_root, "hello")
    ctx = _make_ctx(tmp_path)
    # Only mark review PASS; leave enabled=False.
    content_hash = compute_content_hash(skill_dir)
    save_review_state(
        ctx.drive_root,
        "hello",
        SkillReviewState(status="pass", content_hash=content_hash),
    )
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    result = skill_exec_mod._handle_skill_exec(
        ctx, skill="hello", script="scripts/hello.py"
    )
    assert "SKILL_EXEC_BLOCKED" in result
    assert "disabled" in result


def test_skill_exec_refuses_a_review_without_a_verdict_and_runs_past_blockers(tmp_path, monkeypatch):
    skills_root = tmp_path / "skills"
    skill_dir = _build_skill(skills_root, "hello")
    ctx = _make_ctx(tmp_path)
    content_hash = compute_content_hash(skill_dir)
    save_enabled(ctx.drive_root, "hello", True)
    save_review_state(
        ctx.drive_root,
        "hello",
        SkillReviewState(status="pending", content_hash=content_hash),
    )
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    monkeypatch.setenv("OUROBOROS_REVIEW_ENFORCEMENT", "blocking")  # retired: read by nothing
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    result = skill_exec_mod._handle_skill_exec(
        ctx, skill="hello", script="scripts/hello.py"
    )
    assert "SKILL_EXEC_BLOCKED" in result
    assert "'pending'" in result
    # Blocker findings are recorded and returned; outside Cyber Pro they veto nothing.
    save_review_state(ctx.drive_root, "hello", SkillReviewState(status="blockers", content_hash=content_hash))
    ran = json.loads(skill_exec_mod._handle_skill_exec(ctx, skill="hello", script="scripts/hello.py"))
    assert ran["exit_code"] == 0


def test_skill_exec_refuses_stale_review(tmp_path, monkeypatch):
    skills_root = tmp_path / "skills"
    skill_dir = _build_skill(skills_root, "hello")
    ctx = _make_ctx(tmp_path)
    save_enabled(ctx.drive_root, "hello", True)
    # Save review keyed to an old hash, then edit the script.
    save_review_state(
        ctx.drive_root,
        "hello",
        SkillReviewState(status="pass", content_hash="OLD_HASH"),
    )
    (skill_dir / "scripts" / "hello.py").write_text("print('edited')\n", encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    result = skill_exec_mod._handle_skill_exec(
        ctx, skill="hello", script="scripts/hello.py"
    )
    assert "SKILL_EXEC_BLOCKED" in result
    assert "edited since the last review" in result
    assert "current executable reviewer verdict" in result
    assert "qualified author acceptance" in result


def test_skill_exec_refuses_extension_skill_in_phase3(tmp_path, monkeypatch):
    skills_root = tmp_path / "skills"
    manifest = (
        "---\n"
        "name: ext1\n"
        "version: 0.1.0\n"
        "type: extension\n"
        "entry: plugin.py\n"
        "permissions: [widget]\n"
        "---\n"
        "body\n"
    )
    skill_dir = _build_skill(skills_root, "ext1", manifest=manifest)
    (skill_dir / "plugin.py").write_text("def register(api): pass\n", encoding="utf-8")
    ctx = _make_ctx(tmp_path)
    _mark_reviewed_and_enabled(ctx.drive_root, skill_dir, "ext1")
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    result = skill_exec_mod._handle_skill_exec(
        ctx, skill="ext1", script="plugin.py"
    )
    # Phase 4: extension skills no longer return SKILL_EXEC_DEFERRED —
    # they return SKILL_EXEC_EXTENSION pointing the caller at the
    # in-process PluginAPI surface (Phase 5 wires the dispatchers).
    assert "SKILL_EXEC_EXTENSION" in result
    assert "extension_loader" in result


# ---------------------------------------------------------------------------
# Path confinement
# ---------------------------------------------------------------------------


def test_skill_exec_rejects_absolute_and_parent_paths(tmp_path, monkeypatch):
    skills_root = tmp_path / "skills"
    skill_dir = _build_skill(skills_root, "hello")
    ctx = _make_ctx(tmp_path)
    _mark_reviewed_and_enabled(ctx.drive_root, skill_dir, "hello")
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")

    for bad in ("/etc/passwd", "~/.ssh/id_rsa", "../../etc/passwd", ""):
        result = skill_exec_mod._handle_skill_exec(
            ctx, skill="hello", script=bad
        )
        if bad == "":
            assert "SKILL_EXEC_ERROR" in result
        else:
            assert "SKILL_EXEC_ERROR" in result


def test_skill_exec_rejects_file_outside_declared_scripts(tmp_path, monkeypatch):
    """Regression (Phase 3 round 4): skill_exec's executable surface must
    equal the manifest-declared ``scripts:`` list, not the broader
    reviewed-content set. Assets, SKILL.md, or stray in-repo files must
    not be runnable even if they live in the reviewed skill directory."""
    skills_root = tmp_path / "skills"
    skill_dir = _build_skill(skills_root, "hello")
    # Drop a stray file directly in skill_dir (not declared in manifest).
    (skill_dir / "unreviewed.py").write_text("print('unreviewed')\n", encoding="utf-8")
    (skill_dir / "assets").mkdir()
    (skill_dir / "assets" / "data.py").write_text("print('asset-code')\n", encoding="utf-8")
    ctx = _make_ctx(tmp_path)
    _mark_reviewed_and_enabled(ctx.drive_root, skill_dir, "hello")
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")

    for bad in ("unreviewed.py", "assets/data.py", "SKILL.md"):
        result = skill_exec_mod._handle_skill_exec(
            ctx, skill="hello", script=bad
        )
        assert "SKILL_EXEC_ERROR" in result, f"bad={bad!r}: {result}"
        assert "not a declared script" in result, f"bad={bad!r}: {result}"


def test_skill_exec_refuses_instruction_type_skill(tmp_path, monkeypatch):
    """Phase 3 only executes ``type: script`` skills. An ``instruction``
    skill that went through review PASS must still be blocked at
    execution (its manifest declares no scripts anyway, but we want
    belt-and-braces type gating)."""
    skills_root = tmp_path / "skills"
    skill_dir = skills_root / "guide"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: guide\n"
        "description: Pure markdown guide.\n"
        "version: 0.1.0\n"
        "type: instruction\n"
        "---\n"
        "# body\nread me.\n",
        encoding="utf-8",
    )
    # Drop a file just to see if skill_exec tries to run it.
    (skill_dir / "scripts").mkdir()
    (skill_dir / "scripts" / "boom.py").write_text("print('boom')\n", encoding="utf-8")
    ctx = _make_ctx(tmp_path)
    _mark_reviewed_and_enabled(ctx.drive_root, skill_dir, "guide")
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")

    result = skill_exec_mod._handle_skill_exec(
        ctx, skill="guide", script="scripts/boom.py"
    )
    assert "SKILL_EXEC_ERROR" in result
    assert "'instruction'" in result, result


@pytest.mark.parametrize("runtime", ["", "perl"])
def test_skill_exec_rejects_runtime_outside_allowlist(tmp_path, monkeypatch, runtime):
    skills_root = tmp_path / "skills"
    skill_dir = _build_skill(
        skills_root,
        "hello",
        manifest=_valid_script_manifest("hello", runtime=runtime),
    )
    ctx = _make_ctx(tmp_path)
    _mark_reviewed_and_enabled(ctx.drive_root, skill_dir, "hello")
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    result = skill_exec_mod._handle_skill_exec(
        ctx, skill="hello", script="scripts/hello.py"
    )
    assert "SKILL_EXEC_ERROR" in result
    assert f"declared runtime {runtime!r}" in result
    assert "allowlist" in result


def test_skill_exec_node_unavailable_reports_health_reason(tmp_path, monkeypatch):
    """When neither the bundled nor the PATH node is usable, the existing
    SKILL_EXEC_ERROR shape now also carries the health probe verdicts."""
    from ouroboros import platform_layer

    skills_root = tmp_path / "skills"
    skill_dir = _build_skill(
        skills_root,
        "hello",
        manifest=_valid_script_manifest("hello", runtime="node"),
    )
    ctx = _make_ctx(tmp_path)
    _mark_reviewed_and_enabled(ctx.drive_root, skill_dir, "hello")
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setattr(
        platform_layer,
        "select_skill_node_runtime",
        lambda timeout_sec=10: ("", "bundled:broken:signal:SIGKILL; path:missing:not_on_path"),
    )

    result = skill_exec_mod._handle_skill_exec(
        ctx, skill="hello", script="scripts/hello.py"
    )
    assert "SKILL_EXEC_ERROR" in result
    assert "bundled:broken:signal:SIGKILL" in result
    assert "path:missing:not_on_path" in result


def test_skill_preflight_node_unavailable_detail_carries_health_reason(tmp_path, monkeypatch):
    """The preflight finding keeps skip_reason=runtime_unavailable but its
    detail now discloses WHY the runtime was rejected (health verdicts)."""
    from ouroboros import platform_layer

    ctx = _make_ctx(tmp_path)
    skills_root = tmp_path / "skills"
    skills_root.mkdir()
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    skill_dir = _build_skill(skills_root, "alpha")
    (skill_dir / "scripts" / "check.js").write_text("console.log('ok')\n", encoding="utf-8")
    monkeypatch.setattr(
        platform_layer,
        "select_skill_node_runtime",
        lambda timeout_sec=10: ("", "bundled:absent; path:broken:signal:SIGKILL"),
    )

    from ouroboros.tools import skill_preflight as sp

    result = json.loads(sp._handle_skill_preflight(ctx, skill="alpha", paths=["scripts/check.js"]))

    assert result["ok"] is True
    js = next(f for f in result["files"] if f["path"].endswith("check.js"))
    assert js.get("skipped") is True
    assert js.get("skip_reason") == "runtime_unavailable"
    assert "path:broken:signal:SIGKILL" in js["detail"]


# ---------------------------------------------------------------------------
# Happy path: actual subprocess execution
# ---------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("python3") is None, reason="python3 not on PATH")
def test_skill_exec_runs_reviewed_skill_successfully(tmp_path, monkeypatch):
    skills_root = tmp_path / "skills"
    # Use a script that prints env + cwd so we can verify environment scrubbing.
    skill_dir = _build_skill(
        skills_root,
        "hello",
        script_body=(
            "import json, os, sys\n"
            # ``has_home`` must be True when either the Unix ``HOME`` or the
            # Windows ``USERPROFILE`` is forwarded — the scrub layer copies
            # both (see ``_ALWAYS_FORWARDED_ENV``); checking only ``HOME``
            # would spuriously fail on Windows CI where the parent process
            # exports ``USERPROFILE`` instead.
            "print(json.dumps({'cwd': os.getcwd(), 'skill': os.environ.get('OUROBOROS_SKILL_NAME'), "
            "'argv': sys.argv[1:], "
            "'has_home': ('HOME' in os.environ) or ('USERPROFILE' in os.environ), "
            "'openrouter_leaked': 'OPENROUTER_API_KEY' in os.environ}))\n"
        ),
    )
    ctx = _make_ctx(tmp_path)
    _mark_reviewed_and_enabled(ctx.drive_root, skill_dir, "hello")

    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    # Deliberately set a secret that the scrubbed env must NOT forward.
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-must-not-leak")

    raw = skill_exec_mod._handle_skill_exec(
        ctx, skill="hello", script="scripts/hello.py", args=["alpha", "beta"]
    )
    payload = json.loads(raw)
    assert payload["skill"] == "hello"
    assert payload["script"] == "scripts/hello.py"
    assert payload["exit_code"] == 0
    stdout_line = payload["stdout"].strip().splitlines()[-1]
    stdout = json.loads(stdout_line)
    # cwd must be inside the skill directory, not the main repo.
    assert stdout["cwd"].startswith(str(skill_dir))
    assert stdout["skill"] == "hello"
    assert stdout["argv"] == ["alpha", "beta"]
    assert stdout["has_home"] is True
    # Secret key must not leak into the subprocess environment.
    assert stdout["openrouter_leaked"] is False
    events = [
        json.loads(line)
        for line in (ctx.drive_root / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert events[-1]["type"] == "skill_exec_finished"
    assert events[-1]["skill"] == "hello"
    assert events[-1]["exit_code"] == 0


def test_skill_exec_queues_lifecycle_event_for_supervisor(tmp_path, monkeypatch):
    skills_root = tmp_path / "skills"
    skill_dir = _build_skill(
        skills_root,
        "hello",
        script_body="print('ok')\n",
    )
    ctx = _make_ctx(tmp_path)
    queued = []

    class _Queue:
        def put_nowait(self, item):
            queued.append(item)

    ctx.event_queue = _Queue()
    _mark_reviewed_and_enabled(ctx.drive_root, skill_dir, "hello")
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")

    raw = skill_exec_mod._handle_skill_exec(ctx, skill="hello", script="scripts/hello.py")

    assert json.loads(raw)["exit_code"] == 0
    assert queued[-1]["type"] == "skill_exec_finished"
    assert queued[-1]["skill"] == "hello"
    assert queued[-1]["exit_code"] == 0


def test_skill_exec_refuses_non_utf8_declared_script(tmp_path, monkeypatch):
    """#447 X4 exec seam: review admission carries non-UTF-8 payload files as
    descriptors, so the exec layer must refuse to hand a binary blob (a
    PK/zipapp renamed into the scripts list) to an interpreter — judged on the
    WHOLE file, so a binary tail behind a text prefix cannot ride through."""
    skills_root = tmp_path / "skills"
    skill_dir = _build_skill(skills_root, "blobby", script_body="print('placeholder')\n")
    # Overwrite the declared script with >64 KiB of VALID UTF-8 text followed by
    # a binary tail: a prefix-only (64 KiB) check accepts this file — only the
    # whole-file decode refuses it, which is exactly the seam being pinned.
    (skill_dir / "scripts" / "hello.py").write_bytes(
        (b"# looks like python\n" * 4000) + b"PK\x03\x04" + b"\xff\xfe" * 4000
    )
    ctx = _make_ctx(tmp_path)
    _mark_reviewed_and_enabled(ctx.drive_root, skill_dir, "blobby")
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")

    raw = skill_exec_mod._handle_skill_exec(ctx, skill="blobby", script="scripts/hello.py")
    assert "SKILL_EXEC_ERROR" in raw and "not valid UTF-8" in raw, raw[:300]


def test_skill_exec_large_multibyte_script_survives_the_utf8_seam(tmp_path, monkeypatch):
    """Positive pin for the seam (#447 item 21: name the surviving path): a
    legitimate >64 KiB script with multibyte characters — including one that
    would straddle a 64 KiB prefix boundary — still executes."""
    skills_root = tmp_path / "skills"
    skill_dir = _build_skill(skills_root, "bigtext", script_body="print('placeholder')\n")
    # Construct the file so a 2-byte UTF-8 character STRADDLES byte 65536
    # exactly: a prefix-only decode cuts mid-character and falsely refuses;
    # the whole-file decode accepts. A comment pad of ASCII up to offset
    # 65535, then "я" (2 bytes at 65535..65536), then the real payload.
    # One long COMMENT line whose "я" occupies bytes 65535..65536 exactly.
    body = b"#" + b"x" * 65534 + "я".encode("utf-8") + b"\n"
    assert body[65535:65537] == "я".encode("utf-8")
    (skill_dir / "scripts" / "hello.py").write_bytes(
        body + b"print('ok-big')\n"
    )
    ctx = _make_ctx(tmp_path)
    _mark_reviewed_and_enabled(ctx.drive_root, skill_dir, "bigtext")
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")

    raw = skill_exec_mod._handle_skill_exec(ctx, skill="bigtext", script="scripts/hello.py")
    payload = json.loads(raw)
    assert payload["exit_code"] == 0, payload
    assert "ok-big" in payload["stdout"]


def test_skill_exec_runs_in_light_mode(tmp_path, monkeypatch):
    """v5.1.2 Frame A: ``light`` allows reviewed + enabled skills to
    execute. The privilege scope ``light`` controls is repo
    self-modification and the runtime_mode elevation ratchet, NOT
    owner-approved skills (skills already pass tri-model review +
    enabled.json toggle + content-hash freshness + sandboxed
    subprocess). This is the positive replacement for the deleted
    Frame-B regression ``test_skill_exec_blocked_in_light_mode``.
    """
    skills_root = tmp_path / "skills"
    skill_dir = _build_skill(
        skills_root,
        "hello",
        script_body="import json; print(json.dumps({'ok': True}))\n",
    )
    ctx = _make_ctx(tmp_path)
    _mark_reviewed_and_enabled(ctx.drive_root, skill_dir, "hello")

    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "light")

    raw = skill_exec_mod._handle_skill_exec(
        ctx, skill="hello", script="scripts/hello.py"
    )
    # Must NOT be the v5.0.0 Frame-B sentinel.
    assert "SKILL_EXEC_BLOCKED" not in raw
    payload = json.loads(raw)
    assert payload["skill"] == "hello"
    assert payload["exit_code"] == 0
    stdout_line = payload["stdout"].strip().splitlines()[-1]
    assert json.loads(stdout_line) == {"ok": True}


# ---------------------------------------------------------------------------
# toggle_skill
# ---------------------------------------------------------------------------


def test_toggle_skill_persists_enable_state(tmp_path, monkeypatch):
    skills_root = tmp_path / "skills"
    skill_dir = _build_skill(skills_root, "alpha")
    ctx = _make_ctx(tmp_path)
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    _mark_reviewed(ctx.drive_root, skill_dir, "alpha")

    # Enable, then disable.
    enabled_resp = json.loads(skill_exec_mod._handle_toggle_skill(ctx, skill="alpha", enabled=True))
    assert enabled_resp["enabled"] is True
    assert "alpha" in enabled_resp["message"]

    disabled_resp = json.loads(skill_exec_mod._handle_toggle_skill(ctx, skill="alpha", enabled=False))
    assert disabled_resp["enabled"] is False


def test_toggle_and_exec_refuse_enabled_peer_conflict(tmp_path, monkeypatch):
    skills_root = tmp_path / "skills"
    alpha_manifest = _valid_script_manifest("alpha").replace(
        "scripts:\n",
        "conflicts: [beta]\nscripts:\n",
    )
    alpha_dir = _build_skill(skills_root, "alpha", manifest=alpha_manifest)
    _build_skill(skills_root, "beta")
    ctx = _make_ctx(tmp_path)
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    _mark_reviewed(ctx.drive_root, alpha_dir, "alpha")
    save_enabled(ctx.drive_root, "beta", True)

    toggle = skill_exec_mod._handle_toggle_skill(
        ctx,
        skill="alpha",
        enabled=True,
    )
    assert "SKILL_TOGGLE_ERROR" in toggle
    assert "beta" in toggle

    save_enabled(ctx.drive_root, "alpha", True)
    execution = skill_exec_mod._handle_skill_exec(
        ctx,
        skill="alpha",
        script="scripts/hello.py",
    )
    assert "SKILL_EXEC_BLOCKED" in execution
    assert "beta" in execution


def test_toggle_skill_allows_warnings_review(tmp_path, monkeypatch):
    skills_root = tmp_path / "skills"
    skill_dir = _build_skill(skills_root, "alpha")
    ctx = _make_ctx(tmp_path)
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    save_review_state(
        ctx.drive_root,
        "alpha",
        SkillReviewState(status="warnings", content_hash=compute_content_hash(skill_dir)),
    )

    enabled_resp = json.loads(skill_exec_mod._handle_toggle_skill(ctx, skill="alpha", enabled=True))

    assert enabled_resp["enabled"] is True
    assert enabled_resp["review_status"] == "warnings"
    assert enabled_resp["executable_review"] is True


def test_skill_exec_allows_warnings(tmp_path, monkeypatch):
    skills_root = tmp_path / "skills"
    skill_dir = _build_skill(skills_root, "alpha")
    ctx = _make_ctx(tmp_path)
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    save_enabled(ctx.drive_root, "alpha", True)
    save_review_state(
        ctx.drive_root,
        "alpha",
        SkillReviewState(status="warnings", content_hash=compute_content_hash(skill_dir)),
    )

    resp = skill_exec_mod._handle_skill_exec(ctx, skill="alpha", script="hello.py")

    payload = json.loads(resp)
    assert payload["exit_code"] == 0
    assert "hello from skill" in payload["stdout"]


def test_toggle_skill_refreshes_a_stale_dependency_fingerprint(tmp_path, monkeypatch):
    """Inverted pin: a stale fingerprint used to refuse Enable; the enable owner now refreshes it."""
    from ouroboros.marketplace.isolated_deps import DEPS_STATE_FILENAME, FINGERPRINT_FILENAME, isolated_env_dir
    from ouroboros.skill_loader import skill_state_dir

    skills_root = tmp_path / "skills"
    manifest = _valid_script_manifest("alpha").replace(
        "scripts:\n",
        "install_specs:\n"
        "  - kind: pip\n"
        "    package: wheel\n"
        "scripts:\n",
    )
    skill_dir = _build_skill(skills_root, "alpha", manifest=manifest)
    ctx = _make_ctx(tmp_path)
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    _mark_reviewed(ctx.drive_root, skill_dir, "alpha")
    stale_state = {"status": "installed", "specs_hash": "old"}
    state_dir = skill_state_dir(ctx.drive_root, "alpha")
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / DEPS_STATE_FILENAME).write_text(json.dumps(stale_state), encoding="utf-8")
    env_dir = isolated_env_dir(skill_dir)
    env_dir.mkdir(parents=True)
    (env_dir / FINGERPRINT_FILENAME).write_text(json.dumps(stale_state), encoding="utf-8")
    installs = []
    monkeypatch.setattr("ouroboros.marketplace.isolated_deps._install_python_packages",
                        lambda packages, *args, **kwargs: installs.append(list(packages)) or [])

    resp = skill_exec_mod._handle_toggle_skill(ctx, skill="alpha", enabled=True)

    assert json.loads(resp)["enabled"] is True and installs == [["wheel"]]
    assert (state_dir / "enabled.json").exists()


def test_skill_exec_refuses_missing_manifest_permission_grant(tmp_path, monkeypatch):
    skills_root = tmp_path / "skills"
    manifest = (
        "---\n"
        "name: alpha\n"
        "description: Permission grant test.\n"
        "version: 0.1.0\n"
        "type: script\n"
        "runtime: python3\n"
        "permissions: [inject_chat]\n"
        "scripts:\n"
        "  - name: hello.py\n"
        "    description: Print hello.\n"
        "---\n"
        "# body\n"
    )
    skill_dir = _build_skill(skills_root, "alpha", manifest=manifest)
    ctx = _make_ctx(tmp_path)
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    _mark_reviewed_and_enabled(ctx.drive_root, skill_dir, "alpha")

    resp = skill_exec_mod._handle_skill_exec(ctx, skill="alpha", script="hello.py")

    assert "SKILL_EXEC_GRANT_REQUIRED" in resp
    assert "inject_chat" in resp
    assert "earlier version" not in resp  # never granted: nothing earlier to name


def test_grant_refusals_name_the_earlier_version_the_grant_belongs_to(tmp_path, monkeypatch):
    """Audit 08.11 item 1: when a grant of earlier files does not cover the current ones, the execution refusal and
    the toggle refusal say the owner's grant belongs to an earlier version of the files; the toggle keeps its one
    sentence and carries the fact in ``detail``."""
    from ouroboros.skill_loader import save_skill_grants

    skills_root = tmp_path / "skills"
    manifest = (
        "---\n"
        "name: alpha\n"
        "description: Permission grant test.\n"
        "version: 0.1.0\n"
        "type: script\n"
        "runtime: python3\n"
        "permissions: [inject_chat]\n"
        "scripts:\n"
        "  - name: hello.py\n"
        "    description: Print hello.\n"
        "---\n"
        "# body\n"
    )
    skill_dir = _build_skill(skills_root, "alpha", manifest=manifest)
    ctx = _make_ctx(tmp_path)
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    _mark_reviewed_and_enabled(ctx.drive_root, skill_dir, "alpha")
    save_skill_grants(ctx.drive_root, "alpha", [], content_hash="earlier-bytes", requested_keys=[],
                      granted_permissions=["inject_chat"], requested_permissions=["inject_chat"])
    ran = skill_exec_mod._handle_skill_exec(ctx, skill="alpha", script="hello.py")
    assert ran.startswith("⚠️ SKILL_EXEC_GRANT_REQUIRED") and "review gate already permits" in ran
    assert "inject_chat was granted to an earlier version of this skill's files" in ran
    assert "hash" not in ran.lower()

    save_enabled(ctx.drive_root, "alpha", False)
    toggled = skill_exec_mod._handle_toggle_skill(ctx, skill="alpha", enabled=True)
    assert toggled.startswith("⚠️ SKILL_TOGGLE_ERROR") and '"code": "grants"' in toggled, toggled
    assert '"error": "Grant it the keys and permissions it asks for first."' in toggled
    assert '"detail": "inject_chat was granted to an earlier version of this skill\'s files' in toggled
    save_skill_grants(ctx.drive_root, "alpha", [], content_hash=compute_content_hash(skill_dir), requested_keys=[],
                      granted_permissions=["inject_chat"], requested_permissions=["inject_chat"])
    save_enabled(ctx.drive_root, "alpha", True)
    ran = json.loads(skill_exec_mod._handle_skill_exec(ctx, skill="alpha", script="hello.py"))
    assert ran["exit_code"] == 0


def test_a_run_names_the_saved_key_it_did_not_pass(tmp_path, monkeypatch):
    """F2: a key saved in Settings and not granted (B″) stops nothing; the run result says it was not passed, and says
    nothing once the owner grants it."""
    from ouroboros import config
    from ouroboros.skill_loader import save_skill_grants

    settings_path = tmp_path / "settings.json"
    settings_path.write_text(json.dumps({"LATER_KEY": "saved later"}), encoding="utf-8")
    monkeypatch.setattr(config, "SETTINGS_PATH", settings_path)
    skills_root = tmp_path / "skills"
    manifest = _valid_script_manifest("alpha").replace("timeout_sec: 30\n", "timeout_sec: 30\nenv_from_settings: [LATER_KEY]\n")
    skill_dir = _build_skill(skills_root, "alpha", manifest=manifest,
                             script_body="import os\nprint('LATER_KEY' in os.environ)\n")
    ctx = _make_ctx(tmp_path)
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    _mark_reviewed_and_enabled(ctx.drive_root, skill_dir, "alpha")
    ran = json.loads(skill_exec_mod._handle_skill_exec(ctx, skill="alpha", script="hello.py"))
    assert ran["stdout"].strip() == "False"
    assert ran["not_passed"] == "key LATER_KEY is saved in Settings but not granted to this skill; it was not passed"
    save_skill_grants(ctx.drive_root, "alpha", ["LATER_KEY"], content_hash=compute_content_hash(skill_dir),
                      requested_keys=["LATER_KEY"])
    ran = json.loads(skill_exec_mod._handle_skill_exec(ctx, skill="alpha", script="hello.py"))
    assert ran["stdout"].strip() == "True" and "not_passed" not in ran


def test_toggle_skill_reports_missing_manifest_permission_grant(tmp_path, monkeypatch):
    skills_root = tmp_path / "skills"
    manifest = (
        "---\n"
        "name: alpha\n"
        "description: Permission grant test.\n"
        "version: 0.1.0\n"
        "type: script\n"
        "runtime: python3\n"
        "permissions: [inject_chat]\n"
        "scripts:\n"
        "  - name: hello.py\n"
        "    description: Print hello.\n"
        "---\n"
        "# body\n"
    )
    skill_dir = _build_skill(skills_root, "alpha", manifest=manifest)
    ctx = _make_ctx(tmp_path)
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    _mark_reviewed(ctx.drive_root, skill_dir, "alpha")

    resp = skill_exec_mod._handle_toggle_skill(ctx, skill="alpha", enabled=True)

    assert "SKILL_TOGGLE_ERROR" in resp
    assert "inject_chat" in resp


def test_generated_repair_enable_requires_expressed_owner_source(tmp_path, monkeypatch):
    from ouroboros.skill_loader import load_enabled

    skills_root = tmp_path / "skills"
    skill_dir = _build_skill(skills_root, "alpha")
    ctx = _make_ctx(tmp_path)
    _set_skill_repair(ctx, "alpha", "skills/external/alpha")
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    _mark_reviewed(ctx.drive_root, skill_dir, "alpha")
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry._ctx = ctx

    result = registry.execute("toggle_skill", {"skill": "alpha", "enabled": True})

    assert "SKILL_TOGGLE_ERROR" in result and "owner" in result
    assert not load_enabled(ctx.drive_root, "alpha")


@pytest.mark.parametrize("tool_name,args", [
    ("run_command", {"cwd": "skill_payload", "cmd": ["python", "-c", "print('x')"]}),
    ("browse_page", {"url": "https://example.invalid"}),
    ("skill_exec", {"skill": "alpha", "script": "run.py"}),
])
def test_skill_development_keeps_normal_capabilities(tool_name, args, tmp_path, monkeypatch):
    ctx = _make_ctx(tmp_path)
    _build_skill(ctx.drive_root / "skills" / "external", "alpha")
    _set_skill_repair(ctx, "alpha", "skills/external/alpha")
    _admit_repair(ctx, "alpha", "skills/external/alpha")
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry._ctx = ctx
    calls = []

    def controlled_backend(_ctx, *, _resolved_binding=None, **kwargs):
        calls.append(kwargs)
        return "controlled backend reached"

    registry.override_handler(tool_name, controlled_backend)
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **k: (True, ""))
    result = registry.execute(tool_name, args)
    assert calls and "controlled backend reached" in result, result


def test_selected_skill_writes_its_payload(tmp_path, safety_model_reply):
    ctx = _make_ctx(tmp_path)
    _set_skill_repair(ctx, "alpha", "skills/external/alpha")
    _build_skill(ctx.drive_root / "skills" / "external", "alpha")
    _admit_repair(ctx, "alpha", "skills/external/alpha")
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry._ctx = ctx

    result = registry.execute(
        "write_file",
        {
            "root": "skill_payload",
            "bucket": "external",
            "skill_name": "alpha",
            "path": "notes.txt",
            "content": "x",
        },
    )

    assert "OK:" in result, result
    safety_model_reply.assert_called_once()
    assert (ctx.drive_root / "skills/external/alpha/notes.txt").read_text() == "x"


def test_selected_hub_skill_writes_its_payload(tmp_path, safety_model_reply):
    ctx = _make_ctx(tmp_path)
    _set_skill_repair(ctx, "nanobanana", "skills/ouroboroshub/nanobanana")
    _build_skill(ctx.drive_root / "skills" / "ouroboroshub", "nanobanana")
    _admit_repair(ctx, "nanobanana", "skills/ouroboroshub/nanobanana")
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry._ctx = ctx

    result = registry.execute(
        "write_file",
        {
            "root": "skill_payload",
            "bucket": "ouroboroshub",
            "skill_name": "nanobanana",
            "path": "plugin.py",
            "content": "# fixed",
        },
    )

    assert "OK:" in result, result
    assert (ctx.drive_root / "skills/ouroboroshub/nanobanana/plugin.py").read_text() == "# fixed"


@pytest.mark.parametrize("sidecar", [".ouroboroshub.json", ".clawhub.json"])
def test_selected_skill_blocks_marketplace_sidecar_writes(sidecar, tmp_path, safety_model_reply):
    ctx = _make_ctx(tmp_path)
    payload = _build_skill(ctx.drive_root / "skills" / "ouroboroshub", "nanobanana")
    _set_skill_repair(ctx, "nanobanana", "skills/ouroboroshub/nanobanana")
    _admit_repair(ctx, "nanobanana", "skills/ouroboroshub/nanobanana")
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry._ctx = ctx

    result = registry.execute(
        "write_file",
        {
            "root": "skill_payload",
            "bucket": "ouroboroshub",
            "skill_name": "nanobanana",
            "path": sidecar,
            "content": "{}",
        },
    )

    assert "DATA_WRITE_BLOCKED: marketplace provenance" in result, result
    assert not (payload / sidecar).exists()
    written = registry.execute("write_file", {
        "root": "skill_payload", "path": "notes.txt", "content": "ordinary payload file",
    })
    assert "OK:" in written and (payload / "notes.txt").read_text() == "ordinary payload file", written


@pytest.mark.parametrize("tool_name,args", [
    ("write_file", {"root": "skill_payload", "bucket": "external", "skill_name": "beta", "path": "notes.txt", "content": "x"}),
    ("read_file", {"root": "skill_payload", "bucket": "external", "skill_name": "beta", "path": "SKILL.md"}),
    ("skill_preflight", {"skill": "beta"}),
])
def test_selected_skill_cannot_redirect_payload_tools(tool_name, args, tmp_path, monkeypatch):
    ctx = _make_ctx(tmp_path)
    alpha = _build_skill(ctx.drive_root / "skills" / "external", "alpha")
    beta = _build_skill(ctx.drive_root / "skills" / "external", "beta")
    _set_skill_repair(ctx, "alpha", "skills/external/alpha")
    _admit_repair(ctx, "alpha", "skills/external/alpha")
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry._ctx = ctx
    # A broken selector must fail this test before reaching a paid review.
    if tool_name == "skill_review":
        monkeypatch.setattr(skill_exec_mod, "_review_skill_impl", lambda *_a, **_kw: pytest.fail("redirected review dispatched"))
    assert "Simple greeter" in registry.execute("read_file", {"root": "skill_payload", "path": "SKILL.md"})
    before = {path: compute_content_hash(path) for path in (alpha, beta)}

    result = registry.execute(tool_name, args)

    assert result.startswith("⚠️ SKILL_REDIRECT_BLOCKED:"), result
    assert {path: compute_content_hash(path) for path in before} == before


def test_selected_skill_blocks_symlink_escape(tmp_path):
    ctx = _make_ctx(tmp_path)
    _set_skill_repair(ctx, "alpha", "skills/external/alpha")
    skill_root = _build_skill(ctx.drive_root / "skills" / "external", "alpha")
    memory_root = pathlib.Path(ctx.drive_root) / "memory"
    memory_root.mkdir()
    (memory_root / "identity.md").write_text("secret-ish", encoding="utf-8")
    try:
        (skill_root / "escape").symlink_to(memory_root / "identity.md")
    except (OSError, NotImplementedError):
        pytest.skip("Symlinks unavailable on this filesystem")
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry._ctx = ctx

    result = registry.execute(
        "read_file",
        {"root": "skill_payload", "bucket": "external", "skill_name": "alpha", "path": "escape"},
    )

    assert "READ_FILE_ERROR: ValueError: path escapes" in result, result
    assert "secret-ish" not in result
    assert "Simple greeter" in registry.execute("read_file", {"root": "skill_payload", "path": "SKILL.md"})


def test_selected_skill_rejects_wrong_physical_source(tmp_path):
    ctx = _make_ctx(tmp_path)
    payload = _build_skill(ctx.drive_root / "skills" / "external", "alpha")
    _set_skill_repair(ctx, "alpha", "skills/clawhub/alpha")
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry._ctx = ctx

    result = registry.execute(
        "write_file",
        {
            "root": "skill_payload",
            "bucket": "external",
            "skill_name": "alpha",
            "path": "notes.txt",
            "content": "x",
        },
    )

    assert "SKILL_REDIRECT_BLOCKED: this task selected a different skill payload" in result, result
    assert not (payload / "notes.txt").exists()


@pytest.mark.parametrize("seeded", [False, True])
def test_normal_selected_skill_preserves_native_marker_ownership(tmp_path, seeded):
    ctx = _make_ctx(tmp_path)
    payload = _build_skill(ctx.drive_root / "skills" / "native", "alpha")
    if seeded:
        (payload / ".seed-origin").write_text("launcher-seed\n")
    _set_skill_repair(ctx, "alpha", "skills/native/alpha")
    _admit_repair(ctx, "alpha", "skills/native/alpha")
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry._ctx = ctx

    selector = {"root": "skill_payload", "bucket": "native" if seeded else "external", "skill_name": "alpha"}
    read = registry.execute("read_file", {**selector, "path": "SKILL.md"})
    assert "Simple greeter" in read, read
    result = registry.execute("write_file", {**selector, "path": "notes.txt", "content": "owner task edit"})
    if seeded:
        assert "SKILL_PAYLOAD_ARG_ERROR: installed native skills are read/review only" in result, result
        assert not (payload / "notes.txt").exists()
        assert (payload / ".seed-origin").read_text() == "launcher-seed\n"
    else:
        assert "OK:" in result and (payload / "notes.txt").read_text() == "owner task edit", result
        assert not (ctx.drive_root / "skills" / "external" / "alpha").exists()


def test_selected_skill_rejects_traversal_skill_marker(tmp_path):
    ctx = _make_ctx(tmp_path)
    _build_skill(ctx.drive_root / "skills" / "external", "alpha")
    _set_skill_repair(ctx, "../..", "../../")
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry._ctx = ctx

    result = registry.execute(
        "read_file",
        {"root": "skill_payload", "bucket": "external", "skill_name": "alpha", "path": "settings.json"},
    )

    assert "READ_FILE_ERROR: ValueError: Path traversal is not allowed." in result, result


def test_selected_skill_rejects_traversal_payload_root_marker(tmp_path):
    ctx = _make_ctx(tmp_path)
    _build_skill(ctx.drive_root / "skills" / "external", "alpha")
    _set_skill_repair(ctx, "alpha", "skills/external/alpha/../../memory")
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry._ctx = ctx

    result = registry.execute(
        "read_file",
        {"root": "skill_payload", "bucket": "external", "skill_name": "alpha", "path": "memory/identity.md"},
    )

    assert "READ_FILE_ERROR: ValueError: Path traversal is not allowed." in result, result


def test_selected_skill_blocks_self_authored_marker_write(tmp_path, safety_model_reply):
    ctx = _make_ctx(tmp_path)
    payload = _build_skill(ctx.drive_root / "skills" / "external", "alpha")
    _set_skill_repair(ctx, "alpha", "skills/external/alpha")
    _admit_repair(ctx, "alpha", "skills/external/alpha")
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry._ctx = ctx

    result = registry.execute(
        "write_file",
        {
            "root": "skill_payload",
            "bucket": "external",
            "skill_name": "alpha",
            "path": ".self_authored.json",
            "content": '{"origin":"self_authored"}',
        },
    )

    assert "DATA_WRITE_BLOCKED: marketplace provenance" in result, result
    assert not (payload / ".self_authored.json").exists()


def test_skill_development_review_uses_ordinary_extension_reconciliation(tmp_path, monkeypatch):
    from ouroboros.skill_review import SkillReviewOutcome

    ctx = _make_ctx(tmp_path)
    skills_root = tmp_path / "skills"
    skills_root.mkdir()
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    _build_skill(ctx.drive_root / "skills" / "external", "alpha")
    _set_skill_repair(ctx, "alpha", "skills/external/alpha")
    calls = []

    monkeypatch.setattr(
        skill_exec_mod,
        "_review_skill_impl",
        lambda _ctx, skill_name: SkillReviewOutcome(
            skill_name=skill_name,
            status="pass",
            content_hash="hash",
            reviewer_models=[],
            findings=[],
            error="",
        ),
    )

    from ouroboros import extension_loader
    monkeypatch.setattr(extension_loader, "reconcile_extension", lambda *a, **kw: calls.append(a) or {"action": "extension_loaded"})

    # The review_skill tool result is now rendered-markdown only (the raw JSON
    # payload duplicate was removed in C4); assert on the lifecycle payload the
    # tool renders from instead.
    from ouroboros.skill_review_runner import run_skill_review_lifecycle_blocking
    result = run_skill_review_lifecycle_blocking(
        ctx, "alpha", source="tool",
        review_impl=lambda rc, rn: skill_exec_mod._review_skill_impl(rc, rn),
    )

    assert len(calls) == 1
    assert result["extension_action"] == "extension_loaded"


def test_review_skill_tool_records_lifecycle_job_state_and_events(tmp_path, monkeypatch):
    from ouroboros.skill_review import SkillReviewOutcome
    import ouroboros.skill_lifecycle_queue as lifecycle_queue

    lifecycle_queue._events.clear()
    lifecycle_queue._active = None
    lifecycle_queue._lock = None
    lifecycle_queue._dedupe_jobs.clear()

    ctx = _make_ctx(tmp_path)
    skills_root = tmp_path / "skills"
    skills_root.mkdir()
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    skill_dir = _build_skill(skills_root, "alpha")
    content_hash = compute_content_hash(skill_dir)

    monkeypatch.setattr(
        skill_exec_mod,
        "_review_skill_impl",
        lambda _ctx, skill_name: SkillReviewOutcome(
            skill_name=skill_name,
            status="pass",
            content_hash=content_hash,
            reviewer_models=["fake/reviewer"],
            findings=[],
            error="",
        ),
    )

    from ouroboros.skill_review_runner import run_skill_review_lifecycle_blocking
    result = run_skill_review_lifecycle_blocking(
        ctx, "alpha", source="tool",
        review_impl=lambda rc, rn: skill_exec_mod._review_skill_impl(rc, rn),
    )

    assert result["status"] == "clean"
    assert result["deps_status"] == "not_required"
    review_job = json.loads(
        (ctx.drive_root / "state" / "skills" / "alpha" / "review_job.json").read_text(encoding="utf-8")
    )
    assert review_job["status"] == "completed"
    assert review_job["review_status"] == "clean"
    assert review_job["job_id"].startswith("skill-job-")
    lifecycle_event = lifecycle_queue.queue_snapshot()["events"][-1]
    assert lifecycle_event["kind"] == "review"
    assert lifecycle_event["target"] == "alpha"
    events_text = (ctx.drive_root / "logs" / "events.jsonl").read_text(encoding="utf-8")
    assert "skill_review_started" in events_text
    assert "skill_review_completed" in events_text


def test_stale_review_job_is_marked_interrupted(tmp_path, monkeypatch):
    from ouroboros.skill_review_runner import (
        mark_stale_review_job_interrupted,
        review_job_state_path,
    )

    ctx = _make_ctx(tmp_path)
    job_path = review_job_state_path(ctx.drive_root, "alpha")
    job_path.write_text(
        json.dumps(
            {
                "status": "running",
                "skill": "alpha",
                "content_hash": "abc",
                "job_id": "skill-job-old",
                "started_at": "2026-01-01T00:00:00+00:00",
                "last_heartbeat_at": "2026-01-01T00:00:00+00:00",
                "pid": 123456,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("ouroboros.skill_review_runner._pid_alive", lambda _pid: False)

    mark_stale_review_job_interrupted(ctx.drive_root, "alpha", current_content_hash="abc")

    data = json.loads(job_path.read_text(encoding="utf-8"))
    assert data["status"] == "interrupted"
    assert data["interrupt_reason"] == "owner_process_exited"
    events_text = (ctx.drive_root / "logs" / "events.jsonl").read_text(encoding="utf-8")
    assert "skill_review_interrupted" in events_text
    progress = dialogue_test.log_rows(ctx.drive_root / "logs" / "progress.jsonl")
    assert progress[-1]["task_id"] == "skill_lifecycle_review_alpha_skill-job-old"
    assert progress[-1]["lifecycle"]["status"] == "interrupted"
    assert progress[-1]["lifecycle"]["phase"] == "interrupted"


def test_reconcile_stale_review_jobs_heals_dead_running_job(tmp_path, monkeypatch):
    # The periodic supervisor reconcile (server.py) calls this to heal a worker
    # that died mid-review and left review_job.json at status=running between
    # boots (the Skills list GET is a passive read and heals nothing).
    from ouroboros.skill_review_runner import (
        reconcile_stale_review_jobs,
        review_job_state_path,
    )

    ctx = _make_ctx(tmp_path)
    job_path = review_job_state_path(ctx.drive_root, "beta")
    job_path.parent.mkdir(parents=True, exist_ok=True)
    job_path.write_text(
        json.dumps(
            {
                "status": "running",
                "skill": "beta",
                "content_hash": "h1",
                "job_id": "skill-job-dead",
                "started_at": "2026-01-01T00:00:00+00:00",
                "last_heartbeat_at": "2026-01-01T00:00:00+00:00",
                "pid": 999999,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("ouroboros.skill_review_runner._pid_alive", lambda _pid: False)

    healed = reconcile_stale_review_jobs(ctx.drive_root)

    assert healed == 1
    data = json.loads(job_path.read_text(encoding="utf-8"))
    assert data["status"] == "interrupted"
    assert data["interrupt_reason"] == "owner_process_exited"


def test_async_review_cancellation_waits_for_review_thread(tmp_path, monkeypatch):
    from ouroboros.skill_review import SkillReviewOutcome
    from ouroboros.skill_review_runner import run_skill_review_lifecycle
    import ouroboros.skill_lifecycle_queue as lifecycle_queue

    lifecycle_queue._events.clear()
    lifecycle_queue._active = None
    lifecycle_queue._lock = None
    lifecycle_queue._dedupe_jobs.clear()

    ctx = _make_ctx(tmp_path)
    skills_root = tmp_path / "skills"
    skills_root.mkdir()
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    skill_dir = _build_skill(skills_root, "alpha")
    content_hash = compute_content_hash(skill_dir)
    started = threading.Event()
    release = threading.Event()

    def fake_review(_ctx, skill_name):
        started.set()
        release.wait(2)
        return SkillReviewOutcome(
            skill_name=skill_name,
            status="pass",
            content_hash=content_hash,
            reviewer_models=["fake/reviewer"],
            findings=[],
            error="",
        )

    async def main():
        task = asyncio.create_task(
            run_skill_review_lifecycle(ctx, "alpha", source="test", review_impl=fake_review)
        )
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        await asyncio.sleep(0.05)
        task.cancel()
        await asyncio.sleep(0.05)
        active = lifecycle_queue.queue_snapshot()["active"]
        assert active is not None
        assert active["target"] == "alpha"
        quick = asyncio.create_task(
            lifecycle_queue.run_lifecycle_job(
                kind="review",
                target="beta",
                dedupe_key="review:beta:hash",
                runner=lambda: asyncio.sleep(0, result={"quick": True}),
                options=lifecycle_queue.LifecycleJobOptions(drive_root=ctx.drive_root),
            )
        )
        await asyncio.sleep(0.05)
        assert not quick.done()
        release.set()
        result = await asyncio.wait_for(task, timeout=2)
        assert result["status"] == "clean"
        assert await asyncio.wait_for(quick, timeout=2) == {"quick": True}
        assert lifecycle_queue.queue_snapshot()["active"] is None

    asyncio.run(main())


def test_toggle_skill_requires_both_args(tmp_path, monkeypatch):
    ctx = _make_ctx(tmp_path)
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(tmp_path / "skills"))
    (tmp_path / "skills").mkdir()
    assert "SKILL_TOGGLE_ERROR" in skill_exec_mod._handle_toggle_skill(ctx, skill="", enabled=True)
    assert "SKILL_TOGGLE_ERROR" in skill_exec_mod._handle_toggle_skill(ctx, skill="x", enabled=None)


def test_toggle_skill_rejects_ambiguous_non_boolean(tmp_path, monkeypatch):
    """Phase 3 round 13 regression: ``bool('false') == True``. The
    toggle must reject non-boolean / non-canonical string inputs
    rather than silently enabling when the caller meant to disable."""
    import json as _json
    skills_root = tmp_path / "skills"
    skill_dir = _build_skill(skills_root, "alpha")
    ctx = _make_ctx(tmp_path)
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    _mark_reviewed(ctx.drive_root, skill_dir, "alpha")

    # These look booleans-ish but could flip enabled incorrectly under
    # naive ``bool()`` coercion. The handler must accept them ONLY
    # when the string matches a canonical true/false literal.
    # Narrow allowlist is OK: "True", "false", "1", "0".
    assert _json.loads(skill_exec_mod._handle_toggle_skill(ctx, skill="alpha", enabled="True"))["enabled"] is True
    assert _json.loads(skill_exec_mod._handle_toggle_skill(ctx, skill="alpha", enabled="false"))["enabled"] is False
    assert _json.loads(skill_exec_mod._handle_toggle_skill(ctx, skill="alpha", enabled=1))["enabled"] is True
    assert _json.loads(skill_exec_mod._handle_toggle_skill(ctx, skill="alpha", enabled=0))["enabled"] is False

    # Non-boolean / non-canonical → rejected with SKILL_TOGGLE_ERROR.
    for bogus in ("maybe", "probably", 42, 2.5, [], {}):
        resp = skill_exec_mod._handle_toggle_skill(ctx, skill="alpha", enabled=bogus)
        assert "SKILL_TOGGLE_ERROR" in resp, f"bogus={bogus!r} was accepted: {resp}"


def test_toggle_skill_rejects_stale_pass_review(tmp_path, monkeypatch):
    skills_root = tmp_path / "skills"
    _build_skill(skills_root, "alpha")
    ctx = _make_ctx(tmp_path)
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    save_review_state(
        ctx.drive_root,
        "alpha",
        SkillReviewState(status="pass", content_hash="OLD_HASH"),
    )

    resp = skill_exec_mod._handle_toggle_skill(ctx, skill="alpha", enabled=True)
    assert "SKILL_TOGGLE_ERROR" in resp
    # The stale verdict no longer counts; the typed refusal's detail names both authorities.
    assert 'Its files changed since the last review' in resp and ('"detail": "a current executable reviewer '
            'verdict or a qualified author acceptance of these exact bytes"') in resp
    assert '"blocking_reason": "review_stale"' in resp


def test_skill_exec_rejects_misserialized_args(tmp_path, monkeypatch):
    """Phase 3 round 16 regression: args as a scalar/string must be
    rejected explicitly, not exploded per-character into argv."""
    skills_root = tmp_path / "skills"
    skill_dir = _build_skill(skills_root, "hello")
    ctx = _make_ctx(tmp_path)
    _mark_reviewed_and_enabled(ctx.drive_root, skill_dir, "hello")
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")

    for bogus in ("alpha", 1, 2.5, True, False, {"k": "v"}):
        result = skill_exec_mod._handle_skill_exec(
            ctx, skill="hello", script="scripts/hello.py", args=bogus
        )
        assert "SKILL_EXEC_ERROR" in result, f"args={bogus!r}: {result}"


def test_skill_exec_kills_runaway_stdout_output(tmp_path, monkeypatch):
    """Phase 3 round 17 regression: stdout/stderr byte caps must be
    enforced at STREAMING time, not post-hoc. A malicious skill that
    writes >>cap bytes must be killed and surface SKILL_EXEC_OVERFLOW
    instead of buffering into Ouroboros memory."""
    skills_root = tmp_path / "skills"
    # Write far more than _MAX_STDOUT_BYTES (64 KB) — 4 MiB forces a
    # streamer that only post-hoc caps to buffer the whole thing.
    body = (
        "import sys\n"
        "chunk = 'x' * 4096\n"
        "for _ in range(1024):\n"
        "    sys.stdout.write(chunk)\n"
        "    sys.stdout.flush()\n"
    )
    skill_dir = _build_skill(skills_root, "flood", script_body=body)
    ctx = _make_ctx(tmp_path)
    _mark_reviewed_and_enabled(ctx.drive_root, skill_dir, "flood")
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    result = skill_exec_mod._handle_skill_exec(
        ctx, skill="flood", script="scripts/hello.py"
    )
    assert "SKILL_EXEC_OVERFLOW" in result, result[:500]
    # Output in the returned payload must be bounded by the cap.
    import json as _json
    json_start = result.find("{")
    payload = _json.loads(result[json_start:])
    # Streamed stdout buffer must be close to the cap, not megabytes.
    assert len(payload["stdout"]) <= skill_exec_mod._MAX_STDOUT_BYTES + 1024
    assert payload["output_overflow"] is True


def test_output_cut_after_the_script_had_ended_is_called_cut(tmp_path, monkeypatch):
    """What passes the cap can lie in the pipe when the script exits, and the reader drops it only then."""
    ended, drain, start = threading.Event(), skill_exec_mod._drain_pipe_with_cap, skill_exec_mod.contained_popen

    def started(*args, **kwargs):
        proc = start(*args, **kwargs)
        wait = proc.wait
        proc.wait = lambda **kw: (wait(**kw), ended.set())[0]  # the watch over the script is over
        return proc

    monkeypatch.setattr(skill_exec_mod, "contained_popen", started)
    monkeypatch.setattr(skill_exec_mod, "_drain_pipe_with_cap", lambda *args: ended.wait(60) and drain(*args))
    code, out, _err, cut = skill_exec_mod._run_skill_subprocess(
        [sys.executable, "-c", "print('x' * 100, end='')"], cwd=str(tmp_path), env=dict(os.environ), timeout_sec=60,
        stdout_cap=64, stderr_cap=64)
    assert (code, out, cut) == (0, b"x" * 64, True)


def test_skill_exec_surfaces_wall_clock_timeout(tmp_path, monkeypatch):
    """Phase 3 round 23 regression: wall-clock timeout surfaces as
    ``SKILL_EXEC_TIMEOUT`` with captured partial output instead of
    silently hanging."""
    skills_root = tmp_path / "skills"
    # Manifest declares 1-second timeout; script sleeps 10s.
    manifest = (
        "---\n"
        "name: sleepy\n"
        "description: Sleeps too long.\n"
        "version: 0.1.0\n"
        "type: script\n"
        "runtime: python3\n"
        "timeout_sec: 1\n"
        "scripts:\n"
        "  - name: hello.py\n"
        "---\n"
        "body\n"
    )
    skill_dir = _build_skill(
        skills_root,
        "sleepy",
        manifest=manifest,
        script_body=(
            "import sys, time\n"
            "sys.stdout.write('hi\\n'); sys.stdout.flush()\n"
            "time.sleep(10)\n"
        ),
    )
    ctx = _make_ctx(tmp_path)
    _mark_reviewed_and_enabled(ctx.drive_root, skill_dir, "sleepy")
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    result = skill_exec_mod._handle_skill_exec(
        ctx, skill="sleepy", script="scripts/hello.py"
    )
    assert "SKILL_EXEC_TIMEOUT" in result, result[:400]
    assert "1s limit" in result
    # Partial stdout captured before the kill.
    assert "hi" in result


def test_skill_exec_surfaces_nonzero_exit_as_failure(tmp_path, monkeypatch):
    """Phase 3 round 16 regression: a crashing skill script must be
    reported as a failed tool outcome (with SKILL_EXEC_FAILED sentinel),
    not a normal structured response the model might skim past."""
    skills_root = tmp_path / "skills"
    skill_dir = _build_skill(
        skills_root,
        "crashy",
        script_body="import sys\nprint('before crash')\nsys.exit(7)\n",
    )
    ctx = _make_ctx(tmp_path)
    _mark_reviewed_and_enabled(ctx.drive_root, skill_dir, "crashy")
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")

    result = skill_exec_mod._handle_skill_exec(
        ctx, skill="crashy", script="scripts/hello.py"
    )
    assert "SKILL_EXEC_FAILED" in result
    assert "exit_code" in result
    assert "7" in result
    events = [
        json.loads(line)
        for line in (ctx.drive_root / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert events[-1]["type"] == "skill_exec_failed"
    assert events[-1]["skill"] == "crashy"
    assert events[-1]["exit_code"] == 7


def test_toggle_skill_loads_and_unloads_extension_plugin(tmp_path, monkeypatch):
    """Phase 4 regression: enabling a type=extension skill via
    toggle_skill must actually call extension_loader.load_extension,
    and disabling must call unload_extension — otherwise the extension
    surface is mystery state relative to what the Skills UI says."""
    from ouroboros import extension_loader
    skills_root = tmp_path / "skills"
    skill_dir = skills_root / "ext_live"
    skill_dir.mkdir(parents=True)
    import json as _json
    (skill_dir / "SKILL.md").write_text(
        (
            "---\n"
            "name: ext_live\n"
            "description: Runtime ext.\n"
            "version: 0.1.0\n"
            "type: extension\n"
            "entry: plugin.py\n"
            f"permissions: {_json.dumps(['tool'])}\n"
            "---\n"
            "body\n"
        ),
        encoding="utf-8",
    )
    (skill_dir / "plugin.py").write_text(
        (
            "def _t(ctx): return 'ok'\n"
            "def register(api):\n"
            "    api.register_tool('t', _t, description='', schema={})\n"
        ),
        encoding="utf-8",
    )
    ctx = _make_ctx(tmp_path)
    content_hash = compute_content_hash(
        skill_dir, manifest_entry="plugin.py", manifest_scripts=None
    )
    save_review_state(
        ctx.drive_root,
        "ext_live",
        SkillReviewState(status="pass", content_hash=content_hash),
    )
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))

    # Clean slate.
    extension_loader.unload_extension("ext_live")
    assert "ext_live" not in extension_loader.snapshot()["extensions"]

    # Enable → plugin gets loaded into the runtime registry.
    enable_resp = _json.loads(
        skill_exec_mod._handle_toggle_skill(ctx, skill="ext_live", enabled=True)
    )
    assert enable_resp["extension_action"] == "extension_loaded"
    snap = extension_loader.snapshot()
    assert "ext_live" in snap["extensions"]
    assert extension_loader.extension_surface_name("ext_live", "t") in snap["tools"]

    # Disable → the plugin is torn down.
    disable_resp = _json.loads(
        skill_exec_mod._handle_toggle_skill(ctx, skill="ext_live", enabled=False)
    )
    assert disable_resp["extension_action"] == "extension_unloaded"
    snap = extension_loader.snapshot()
    assert "ext_live" not in snap["extensions"]


def test_review_skill_reconciles_live_extension_after_review(tmp_path, monkeypatch):
    from ouroboros import extension_loader
    from ouroboros.skill_loader import find_skill
    from ouroboros.skill_review import SkillReviewOutcome

    skills_root = tmp_path / "skills"
    skill_dir = skills_root / "ext_reviewed"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        (
            "---\n"
            "name: ext_reviewed\n"
            "description: Runtime ext.\n"
            "version: 0.1.0\n"
            "type: extension\n"
            "entry: plugin.py\n"
            "permissions: [\"tool\"]\n"
            "---\n"
            "body\n"
        ),
        encoding="utf-8",
    )
    (skill_dir / "plugin.py").write_text(
        (
            "def _t(ctx): return 'v1'\n"
            "def register(api):\n"
            "    api.register_tool('t', _t, description='', schema={})\n"
        ),
        encoding="utf-8",
    )
    ctx = _make_ctx(tmp_path)
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    content_hash = compute_content_hash(skill_dir, manifest_entry="plugin.py", manifest_scripts=None)
    save_enabled(ctx.drive_root, "ext_reviewed", True)
    save_review_state(
        ctx.drive_root,
        "ext_reviewed",
        SkillReviewState(status="pass", content_hash=content_hash),
    )
    loaded = find_skill(ctx.drive_root, "ext_reviewed")
    assert loaded is not None
    err = extension_loader.load_extension(loaded, lambda: {}, drive_root=ctx.drive_root)
    assert err is None, err
    tool = extension_loader.get_tool(extension_loader.extension_surface_name("ext_reviewed", "t"))
    assert tool is not None
    assert tool["handler"](None) == "v1"

    (skill_dir / "plugin.py").write_text(
        (
            "def _t(ctx): return 'v2'\n"
            "def register(api):\n"
            "    api.register_tool('t', _t, description='', schema={})\n"
        ),
        encoding="utf-8",
    )

    def _fake_review(ctx_arg, skill_name):
        refreshed = find_skill(pathlib.Path(ctx_arg.drive_root), skill_name)
        assert refreshed is not None
        save_review_state(
            pathlib.Path(ctx_arg.drive_root),
            skill_name,
            SkillReviewState(status="pass", content_hash=refreshed.content_hash),
        )
        return SkillReviewOutcome(
            skill_name=skill_name,
            status="pass",
            findings=[],
            reviewer_models=["fake/reviewer"],
            content_hash=refreshed.content_hash,
            error="",
        )

    from ouroboros.skill_review_runner import run_skill_review_lifecycle_blocking
    with patch.object(skill_exec_mod, "_review_skill_impl", side_effect=_fake_review):
        result = run_skill_review_lifecycle_blocking(
            ctx, "ext_reviewed", source="tool",
            review_impl=lambda rc, rn: skill_exec_mod._review_skill_impl(rc, rn),
        )
    assert result["extension_action"] == "extension_loaded"
    tool = extension_loader.get_tool(extension_loader.extension_surface_name("ext_reviewed", "t"))
    assert tool is not None
    assert tool["handler"](None) == "v2"


def test_toggle_skill_refuses_when_load_error_set(tmp_path, monkeypatch):
    """Phase 3 round 13 regression: a sanitised-name collision marks
    both skills with load_error. ``toggle_skill`` must not mutate state
    for such skills — otherwise the two directories would still end up
    sharing ``enabled.json``."""
    skills_root = tmp_path / "skills"
    _build_skill(skills_root, "hello world")
    _build_skill(skills_root, "hello_world")
    ctx = _make_ctx(tmp_path)
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    result = skill_exec_mod._handle_toggle_skill(ctx, skill="hello_world", enabled=True)
    assert "SKILL_TOGGLE_ERROR" in result
    assert "collision" in result.lower()
    # enabled.json must NOT have been written under the collision key.
    state_file = ctx.drive_root / "state" / "skills" / "hello_world" / "enabled.json"
    assert not state_file.exists()


def test_toggle_skill_disable_collision_does_not_write_shared_state(tmp_path, monkeypatch):
    skills_root = tmp_path / "skills"
    _build_skill(skills_root, "hello world")
    _build_skill(skills_root, "hello_world")
    ctx = _make_ctx(tmp_path)
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))

    result = json.loads(
        skill_exec_mod._handle_toggle_skill(ctx, skill="hello_world", enabled=False).split(": ", 1)[1]
    )
    assert result["ok"] is False
    assert result["extension_reason"] == "name_collision"
    assert "cannot persist disable" in result["error"]
    state_file = ctx.drive_root / "state" / "skills" / "hello_world" / "enabled.json"
    assert not state_file.exists()


def test_skill_exec_returns_controlled_error_when_payload_becomes_unreadable(
    tmp_path, monkeypatch
):
    skills_root = tmp_path / "skills"
    skill_dir = _build_skill(skills_root, "alpha")
    ctx = _make_ctx(tmp_path)
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    save_enabled(ctx.drive_root, "alpha", True)
    save_review_state(
        ctx.drive_root,
        "alpha",
        SkillReviewState(
            status="pass",
            content_hash=compute_content_hash(skill_dir, manifest_entry="", manifest_scripts=[{"name": "run.py"}]),
        ),
    )
    with patch.object(
        skill_exec_mod,
        "compute_content_hash",
        side_effect=SkillPayloadUnreadable(
            "blocked.txt",
            PermissionError("permission denied"),
        ),
    ):
        result = skill_exec_mod._handle_skill_exec(ctx, skill="alpha", script="run.py")
    assert "SKILL_EXEC_ERROR" in result
    assert "payload became unreadable" in result


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


def test_runtime_allowlist_covers_phase3_runtimes():
    allowed = set(skill_exec_mod._ALLOWED_RUNTIMES)
    assert {"python", "python3", "bash", "node", "deno", "ruby", "go"} <= allowed


def test_python3_runtime_falls_back_to_python_for_windows():
    """Phase 3 round 6 regression: Windows installs often only ship
    ``python.exe`` (no ``python3.exe``). ``_ALLOWED_RUNTIMES["python3"]``
    must include ``python`` as a fallback so reviewed skills declaring
    ``runtime: python3`` still resolve to a real binary there."""
    assert skill_exec_mod._ALLOWED_RUNTIMES["python3"] == ("python3", "python")


def test_skill_exec_bare_name_resolves_only_to_scripts_dir(tmp_path, monkeypatch):
    """Phase 3 round 8 regression: a bare manifest name (``hello.py``)
    must resolve ONLY to ``scripts/hello.py`` — never to a top-level
    shadow file of the same name. Otherwise a skill author could drop a
    hostile ``hello.py`` next to the real ``scripts/hello.py`` and
    skill_exec would pick the top-level one."""
    skills_root = tmp_path / "skills"
    skill_dir = _build_skill(
        skills_root,
        "hello",
        script_body="print('FROM_SCRIPTS_DIR')\n",
    )
    # Drop a shadow file at the top level — this must NOT run.
    (skill_dir / "hello.py").write_text("print('FROM_SHADOW_TOPLEVEL')\n", encoding="utf-8")
    ctx = _make_ctx(tmp_path)
    _mark_reviewed_and_enabled(ctx.drive_root, skill_dir, "hello")
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")

    raw = skill_exec_mod._handle_skill_exec(
        ctx, skill="hello", script="hello.py"
    )
    # Must succeed and run the scripts/hello.py file, not the shadow.
    import json as _json
    payload = _json.loads(raw)
    assert "FROM_SCRIPTS_DIR" in payload["stdout"]
    assert "FROM_SHADOW_TOPLEVEL" not in payload["stdout"]


def test_hard_timeout_ceiling_is_bounded():
    assert 60 <= skill_exec_mod._HARD_TIMEOUT_CEILING_SEC <= 900


def test_login_identity_is_forwarded_without_secret_shaped_siblings(tmp_path, monkeypatch):
    """CLIs a skill may call (gh, claude, codex, cursor-agent) find their keychain/credential
    entries by the login name: it is forwarded like HOME, while a secret-shaped sibling that merely
    starts the same way is not (parity with workspace_executor.service_env())."""
    from ouroboros.tools import skill_exec as se

    for key in ("USER", "LOGNAME", "USERNAME"):
        monkeypatch.setenv(key, "synthetic-login")
    monkeypatch.setenv("USER_API_TOKEN", "synthetic-host-only")
    skill_state_dir_path = tmp_path / "state" / "skills" / "ok"
    skill_state_dir_path.mkdir(parents=True, exist_ok=True)
    env = se._scrub_env(manifest_env_keys=[], skill_state_dir_path=skill_state_dir_path, skill_name="ok")
    assert env["USER"] == env["LOGNAME"] == env["USERNAME"] == "synthetic-login"
    assert "USER_API_TOKEN" not in env


def test_env_denylist_blocks_secret_forwarding(tmp_path, monkeypatch):
    """Core settings keys are withheld unless a content-bound grant exists.

    Patch target note (round 21 fix): ``skill_exec.py`` imports
    ``load_settings`` from ``ouroboros.config`` as a bound alias via
    ``from ouroboros.config import … load_settings``. Monkeypatching
    the original in ``ouroboros.config`` leaves the alias unaffected —
    we patch the alias on ``ouroboros.tools.skill_exec`` directly so
    the code under test actually sees the mocked payload."""
    from ouroboros.tools import skill_exec as se

    skill_state_dir_path = tmp_path / "state" / "skills" / "ok"
    skill_state_dir_path.mkdir(parents=True, exist_ok=True)

    with patch.object(
        se,
        "load_settings",
        return_value={
            "OPENROUTER_API_KEY": "sk-or-v1-LEAK-ME",
            "OUROBOROS_NETWORK_PASSWORD": "deadbeef",
            "GITHUB_TOKEN": "ghp_leak",
            "TIMEZONE": "UTC",
            "SOME_OK_KEY": "visible-value",
            "TOTAL_BUDGET": 7,
        },
    ):
        env = se._scrub_env(
            manifest_env_keys=[
                "OPENROUTER_API_KEY",
                "GITHUB_TOKEN",
                "OUROBOROS_NETWORK_PASSWORD",
                "SOME_OK_KEY",
                "TOTAL_BUDGET",
            ],
            skill_state_dir_path=skill_state_dir_path,
            skill_name="ok",
        )
    # Core keys are dropped when no explicit owner grant exists.
    assert "OPENROUTER_API_KEY" not in env, (
        "Runtime must refuse to forward the OpenRouter key without a grant."
    )
    assert "GITHUB_TOKEN" not in env
    assert "OUROBOROS_NETWORK_PASSWORD" not in env
    # Non-protected manifest-requested keys still flow without grants; custom
    # secrets become grant-bound after the owner stores them in Settings, as
    # the very document the values come from shows them (never a second read).
    assert env["TOTAL_BUDGET"] == "7"
    assert "SOME_OK_KEY" not in env

    with patch.object(se, "load_settings", return_value={"OPENROUTER_API_KEY": "sk-or-v1-GRANTED"}):
        granted_env = se._scrub_env(
            manifest_env_keys=["OPENROUTER_API_KEY"],
            skill_state_dir_path=skill_state_dir_path,
            skill_name="ok",
            granted_keys=["OPENROUTER_API_KEY"],
        )
    assert granted_env["OPENROUTER_API_KEY"] == "sk-or-v1-GRANTED"

    with patch.object(se, "load_settings", return_value={"SOME_OK_KEY": "visible-value"}):
        custom_env = se._scrub_env(
            manifest_env_keys=["SOME_OK_KEY"],
            skill_state_dir_path=skill_state_dir_path,
            skill_name="ok",
            granted_keys=["SOME_OK_KEY"],
        )
    assert custom_env["SOME_OK_KEY"] == "visible-value"


def test_skill_exec_uses_shared_settings_denylist():
    from ouroboros.contracts.plugin_api import FORBIDDEN_SKILL_SETTINGS

    assert skill_exec_mod._FORBIDDEN_ENV_FORWARD_KEYS == FORBIDDEN_SKILL_SETTINGS
