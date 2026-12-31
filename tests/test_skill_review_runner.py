from __future__ import annotations

import pathlib
from types import SimpleNamespace

import pytest
from tests._dialogue import chat_rows

import ouroboros.skill_lifecycle_queue as lifecycle_queue
from ouroboros.skill_loader import (
    SkillReviewState,
    compute_content_hash,
    load_enabled,
    load_review_state,
    load_skill_grants,
    save_skill_grants,
    save_review_state,
)
from ouroboros.skill_review import SkillReviewOutcome
from ouroboros.skill_review_runner import _review_result_message, run_skill_review_lifecycle_blocking

from tests._shared import reconcile_receipt


def _reset_queue() -> None:
    lifecycle_queue._events.clear()
    lifecycle_queue._active = None
    lifecycle_queue._lock = None
    lifecycle_queue._dedupe_jobs.clear()


def _build_extension(skills_root: pathlib.Path, name: str) -> pathlib.Path:
    skill_dir = skills_root / name
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        (
            "---\n"
            f"name: {name}\n"
            "description: Review runner test.\n"
            "version: 0.1.0\n"
            "type: extension\n"
            "entry: plugin.py\n"
            "permissions: []\n"
            "---\n"
            "body\n"
        ),
        encoding="utf-8",
    )
    (skill_dir / "plugin.py").write_text("def register(api):\n    return None\n", encoding="utf-8")
    return skill_dir


def _build_keyed_extension(skills_root: pathlib.Path, name: str) -> pathlib.Path:
    skill_dir = _build_extension(skills_root, name)
    manifest = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
    manifest = manifest.replace("permissions: []\n", "permissions: [read_settings]\nenv_from_settings: [OPENROUTER_API_KEY]\n")
    (skill_dir / "SKILL.md").write_text(manifest, encoding="utf-8")
    return skill_dir


def _mark_self_authored(skill_dir: pathlib.Path) -> None:
    payload = {
        "schema_version": 1,
        "origin": "self_authored",
        "task_id": "task-1",
        "created_at": "2026-05-07T00:00:00+00:00",
    }
    (skill_dir / ".self_authored.json").write_text(
        __import__("json").dumps(payload) + "\n",
        encoding="utf-8",
    )
    state = skill_dir.parents[2] / "state" / "skills" / skill_dir.name
    state.mkdir(parents=True, exist_ok=True)
    (state / "self_authored.json").write_text(__import__("json").dumps(payload) + "\n", encoding="utf-8")


def test_review_lifecycle_rejects_identity_collision_before_state_write(tmp_path):
    _reset_queue()
    drive_root = tmp_path / "drive"
    repo_dir = tmp_path / "repo"
    checkout = tmp_path / "checkout"
    repo_dir.mkdir()
    _build_extension(drive_root / "skills" / "external", "alpha")
    _build_extension(checkout, "alpha")
    ctx = SimpleNamespace(drive_root=drive_root, repo_dir=repo_dir, messages=[])

    def unexpected_review(_ctx, _skill_name):
        raise AssertionError("ambiguous skill reached the review implementation")

    payload = run_skill_review_lifecycle_blocking(
        ctx,
        "alpha",
        source="test",
        review_impl=unexpected_review,
        repo_path=str(checkout),
    )

    assert payload["status"] == "pending"
    assert payload["executable_review"] is False
    assert "collision" in payload["error"].lower()
    assert (payload["total_tokens"], payload["total_usd"]) == (0, 0.0)
    assert payload["deps_status"] == "not_run"
    assert not (drive_root / "state" / "skills" / "alpha").exists()


def test_missing_skill_review_shows_zero_usage(tmp_path):
    from ouroboros.skill_review import render_skill_review_block

    ctx = SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path, messages=[])
    payload = run_skill_review_lifecycle_blocking(ctx, "missing", repo_path=str(tmp_path / "checkout"))
    assert "not found" in payload["error"]
    assert "0 tokens, $0.00" in render_skill_review_block(payload)


def test_blocking_review_lifecycle_uses_single_progress_card(tmp_path, monkeypatch):
    _reset_queue()
    sent = []
    reconcile_calls = []
    drive_root = tmp_path / "drive"
    repo_dir = tmp_path / "repo"
    skills_root = tmp_path / "skills"
    drive_root.mkdir()
    repo_dir.mkdir()
    skills_root.mkdir()
    skill_dir = _build_extension(skills_root, "alpha")
    content_hash = compute_content_hash(skill_dir, manifest_entry="plugin.py")
    ctx = SimpleNamespace(drive_root=drive_root, repo_dir=repo_dir, messages=[])

    def fake_send(*args, **kwargs):
        sent.append((args, kwargs))

    def fake_review(_ctx, skill_name):
        save_review_state(drive_root, skill_name, SkillReviewState(status="clean", content_hash=content_hash))
        return SkillReviewOutcome(
            skill_name=skill_name,
            status="pass",
            content_hash=content_hash,
            reviewer_models=["fake/reviewer"],
            findings=[{"item": "manifest_schema", "verdict": "PASS"}],
            error="",
        )

    def fake_reconcile(_ctx, skill_name, **_kwargs):
        reconcile_calls.append(lifecycle_queue.queue_snapshot()["active"]["target"])
        return reconcile_receipt("extension_loaded", "review_passed")

    monkeypatch.setattr("supervisor.message_bus.send_with_budget", fake_send)
    def fake_prepare(*_args, progress, **_kwargs):
        progress("Installing packages…")
        return "installed", ""

    monkeypatch.setattr("ouroboros.skill_dependencies.ensure_skill_dependencies", fake_prepare)
    monkeypatch.setattr("ouroboros.skill_review_runner._reconcile_extension_payload", fake_reconcile)

    payload = run_skill_review_lifecycle_blocking(
        ctx,
        "alpha",
        source="test",
        review_impl=fake_review,
        repo_path=str(skills_root),
    )

    assert payload["status"] == "clean"
    assert payload["deps_status"] == "installed"
    assert payload["extension_action"] == "extension_loaded"
    assert reconcile_calls == ["alpha"]

    progress_messages = [
        args[1]
        for args, kwargs in sent
        if kwargs.get("is_progress")
        and str(kwargs.get("task_id") or "").startswith("skill_lifecycle_review_alpha_")
    ]
    assert any("Running skill review" in message for message in progress_messages)
    assert any("Installing packages" in message for message in progress_messages)
    assert any("Reloading extension" in message for message in progress_messages)
    assert any("completed" in message and "Review executable (clean): PASS manifest_schema" in message for message in progress_messages)
    assert not any(kwargs.get("task_id") in {"skill_lifecycle_review", "api_skill_review"} for _args, kwargs in sent)


@pytest.mark.parametrize("control", ["open", "pause", "end"])
def test_skill_review_setup_keeps_the_callers_launch_gate(tmp_path, monkeypatch, control):
    """A fresh catalog after package setup belongs to the tool, even on a reused verdict."""
    from contextlib import nullcontext
    from ouroboros import extension_process_runner as child, owner_pause, tool_custody
    from ouroboros.skill_loader import save_enabled
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.tools.tool_context import ToolContext

    _reset_queue()
    skill = _build_extension(tmp_path / "checkout", "alpha")
    digest = compute_content_hash(skill, manifest_entry="plugin.py")
    save_enabled(tmp_path, "alpha", True)
    save_review_state(tmp_path, "alpha", SkillReviewState(status="clean", content_hash=digest))
    write_task_result(tmp_path, "root", "running")
    write_task_result(tmp_path, "member", "running", root_task_id="root")
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path / "local", task_id="member", task_lifecycle_bound=True,
                      task_metadata={"budget_drive_root": str(tmp_path), "root_task_id": "root"})
    started, ended = [], None

    def claims():
        return load_task_result(tmp_path, "member", strict=True).get("launch_handoffs", {})

    def review(_ctx, name):
        assert not tool_custody.invocation_binding()
        return SkillReviewOutcome(skill_name=name, status="clean", content_hash=digest, reused=True)

    def dependencies(*args, **kwargs):
        nonlocal ended
        if control == "pause":
            owner_pause.install_fence(tmp_path, "root", request_id="during-deps")
        elif control == "end":
            ended = "owner_end"
        return "installed", ""

    def reconcile(name, drive, *_args, **kwargs):
        with child._child_process({"mode": "catalog", "skill_name": name}, skill_dir=skill,
                                  drive_root=drive, repo_dir=tmp_path, env={}):
            started.append((tool_custody.invocation_binding(), claims()))
        return {"action": "extension_loaded"}

    monkeypatch.setattr("supervisor.message_bus.send_with_budget", lambda *a, **kw: None)
    monkeypatch.setattr("ouroboros.skill_dependencies.ensure_skill_dependencies", dependencies)
    monkeypatch.setattr("ouroboros.extension_loader.reconcile_extension", reconcile)
    monkeypatch.setattr(child, "tracked_start", lambda: nullcontext(lambda proc: None))
    monkeypatch.setattr(child, "contained_popen", lambda *a, **kw: SimpleNamespace(
        poll=lambda: 0, stdin=None, stdout=None, stderr=None))
    monkeypatch.setattr(child, "retire_tracked", lambda *a, **kw: None)
    monkeypatch.setattr(child, "_kill_process_group", lambda *a, **kw: pytest.fail("unexpected process cleanup"))

    call = owner_pause.call_end_reader(ctx, lambda: ended) if control == "end" else nullcontext()
    with call, owner_pause.tool_handoff(ctx, "skill_review"):
        binding = tool_custody.invocation_binding()
        result = owner_pause.run_tool_handler(ctx, run_skill_review_lifecycle_blocking, ctx, "alpha",
                                              review_impl=review, repo_path=str(skill.parent))
        assert result["deps_status"] == "installed" and result["status"] == "clean"
        assert not claims()[binding["launch_operation_id"]].get("external_pending")
    assert not claims()
    if control == "open":
        [(owner, live)] = started
        assert owner == binding and result["extension_action"] == "extension_loaded"
        assert list(live[binding["launch_operation_id"]]["external_pending"].values()) == ["extension_process"]
    else:
        assert not started
        if control == "pause":
            assert result["extension_load_error"] == "OwnerPauseRefused: owner_pause"
        else:
            assert "owner_end" in result["extension_load_error"]


def test_review_lifecycle_installs_deps_after_warnings(tmp_path, monkeypatch):
    _reset_queue()
    deps_calls = []
    drive_root = tmp_path / "drive"
    repo_dir = tmp_path / "repo"
    skills_root = tmp_path / "skills"
    drive_root.mkdir()
    repo_dir.mkdir()
    skills_root.mkdir()
    skill_dir = _build_extension(skills_root, "alpha")
    content_hash = compute_content_hash(skill_dir, manifest_entry="plugin.py")
    ctx = SimpleNamespace(drive_root=drive_root, repo_dir=repo_dir, messages=[])

    def fake_review(_ctx, skill_name):
        save_review_state(drive_root, skill_name, SkillReviewState(status="warnings", content_hash=content_hash))
        return SkillReviewOutcome(
            skill_name=skill_name,
            status="warnings",
            content_hash=content_hash,
            reviewer_models=["fake/reviewer#1", "fake/reviewer#2"],
            findings=[{"item": "error_handling", "verdict": "FAIL", "severity": "advisory"}],
            error="",
        )

    def fake_deps(*_args, **_kwargs):
        deps_calls.append("alpha")
        return "installed", ""

    monkeypatch.setattr("supervisor.message_bus.send_with_budget", lambda *a, **kw: None)
    monkeypatch.setattr("ouroboros.skill_dependencies.ensure_skill_dependencies", fake_deps)
    monkeypatch.setattr("ouroboros.skill_review_runner._reconcile_extension_payload", lambda *_a, **_k: reconcile_receipt())

    payload = run_skill_review_lifecycle_blocking(
        ctx,
        "alpha",
        source="test",
        review_impl=fake_review,
        repo_path=str(skills_root),
    )

    assert payload["status"] == "warnings"
    assert payload["executable_review"] is True
    assert payload["review_gate"]["blocking_reason"] == "warnings_do_not_block_execution"
    assert payload["deps_status"] == "installed"
    assert deps_calls == ["alpha"]


def test_review_result_message_prefers_non_pass_findings_and_marks_omissions(monkeypatch):
    long_reason = "x" * 400
    outcome = SkillReviewOutcome(
        skill_name="alpha",
        status="blockers",
        findings=[
            {"item": "manifest_schema", "verdict": "PASS", "reason": "ok"},
            {"item": "extension_namespace_discipline", "verdict": "FAIL", "reason": long_reason},
        ],
    )

    message = _review_result_message(outcome)

    # Outside Cyber Pro blockers do not stop the skill: the outcome names its findings.
    assert message.startswith("Review executable with findings (blockers): FAIL extension_namespace_discipline")
    assert "manifest_schema" not in message
    assert "[omitted " in message
    assert "full findings in Skills page" in message


@pytest.mark.parametrize("facts, executable", [
    ({}, True), ({"strict_review": True}, False), ({"strict_review": True, "owner_edit_digest": "CURRENT"}, True),
], ids=["any_source", "source_that_reviews_each_skill", "owner_edit_of_these_bytes"])
def test_the_review_payload_and_its_line_say_what_the_persisted_gate_says_of_blockers(tmp_path, monkeypatch, facts,
                                                                                      executable):
    """Blockers keep a skill off only when its source reviews each skill and no basis admits these bytes (an owner
    edit of them does): the review's payload and its result line say what the persisted gate decided (REV8 F4,
    REV8D N1)."""
    _reset_queue()
    sent = []
    drive_root, repo_dir, skills_root = tmp_path / "drive", tmp_path / "repo", tmp_path / "skills"
    for path in (drive_root, repo_dir, skills_root):
        path.mkdir()
    skill_dir = _build_extension(skills_root, "alpha")
    content_hash = compute_content_hash(skill_dir, manifest_entry="plugin.py")
    ctx = SimpleNamespace(drive_root=drive_root, repo_dir=repo_dir, messages=[])
    findings = [{"item": "bug_hunting", "verdict": "FAIL", "severity": "critical", "reason": "unsafe path"}]

    def fake_review(_ctx, skill_name):
        save_review_state(drive_root, skill_name,
                          SkillReviewState(status="blockers", content_hash=content_hash, findings=findings))
        return SkillReviewOutcome(skill_name=skill_name, status="blockers", content_hash=content_hash,
                                  reviewer_models=["fake/reviewer"], findings=findings, error="")

    acceptance = {key: content_hash if value == "CURRENT" else value for key, value in facts.items()}
    monkeypatch.setattr("ouroboros.skill_acceptance.load_acceptance_facts", lambda *_a, **_k: dict(acceptance))
    # This fixture extension is not admitted by PluginAPI; admission is not what this test is about.
    monkeypatch.setattr("ouroboros.skill_acceptance.admitted_acceptance", lambda facts, _manifest: facts)
    monkeypatch.setattr("supervisor.message_bus.send_with_budget", lambda *a, **kw: sent.append((a, kw)))
    monkeypatch.setattr("ouroboros.skill_dependencies.ensure_skill_dependencies", lambda *_a, **_k: ("installed", ""))
    monkeypatch.setattr("ouroboros.skill_review_runner._reconcile_extension_payload",
                        lambda *_a, **_k: reconcile_receipt())

    payload = run_skill_review_lifecycle_blocking(ctx, "alpha", source="test", review_impl=fake_review,
                                                  repo_path=str(skills_root))

    assert payload["status"] == "blockers" and payload["executable_review"] is executable, payload["review_gate"]
    line = ("Review executable with findings (blockers)" if executable else "Review blocked: blocker findings (blockers)")
    completed = [str(args[1]) for args, kwargs in sent if kwargs.get("is_progress") and "completed" in str(args[1])]
    assert any(line in text for text in completed), completed


def test_review_result_message_allows_warnings_status(monkeypatch):
    outcome = SkillReviewOutcome(
        skill_name="alpha",
        status="warnings",
        findings=[{"item": "bug_hunting", "verdict": "FAIL", "reason": "soft"}],
    )

    assert _review_result_message(outcome).startswith(
        "Review executable with findings (warnings):"
    )


@pytest.mark.parametrize("access", ["advanced", "cyber_pro"], indirect=True)
@pytest.mark.parametrize("status", ["pending", "blockers"])
def test_review_result_message_keeps_cyber_permission_apart_from_the_critic_outcome(monkeypatch, access, status):
    """The chat summary never calls a pending or blocked review "executable" because Cyber Pro may run it."""
    outcome = SkillReviewOutcome(skill_name="alpha", status=status,
                                 findings=[{"item": "bug_hunting", "verdict": "FAIL", "reason": "unsafe path"}])
    message = _review_result_message(outcome)
    if access == "cyber_pro":
        expected = {"pending": "Review pending (pending)", "blockers": "Review found blockers (blockers)"}[status]
        assert message.startswith(expected) and "Review executable" not in message
        assert message.endswith(" | Cyber Pro: execution is Ouroboros's decision, not a review result")
    else:
        assert message.startswith({"pending": "Review pending", "blockers": "Review executable with findings (blockers)"}[status])
        assert "Cyber Pro" not in message


def test_review_result_message_includes_auto_granted_keys(monkeypatch):
    outcome = SkillReviewOutcome(
        skill_name="alpha",
        status="pass",
        findings=[{"item": "manifest_schema", "verdict": "PASS", "reason": "ok"}],
        auto_granted_keys=["OPENROUTER_API_KEY"],
    )

    assert _review_result_message(outcome).endswith(
        "| auto-granted: OPENROUTER_API_KEY"
    )


def test_review_result_message_includes_auto_granted_permissions(monkeypatch):
    outcome = SkillReviewOutcome(
        skill_name="alpha",
        status="pass",
        findings=[{"item": "manifest_schema", "verdict": "PASS", "reason": "ok"}],
        auto_granted_permissions=["inject_chat"],
    )

    assert _review_result_message(outcome).endswith(
        "| auto-granted: permissions: inject_chat"
    )


def test_self_authored_review_lifecycle_uses_triad(tmp_path, monkeypatch):
    _reset_queue()
    sent = []
    drive_root = tmp_path / "drive"
    repo_dir = tmp_path / "repo"
    skills_root = drive_root / "skills" / "external"
    drive_root.mkdir()
    repo_dir.mkdir()
    skills_root.mkdir(parents=True)
    skill_dir = _build_keyed_extension(skills_root, "alpha")
    _mark_self_authored(skill_dir)
    content_hash = compute_content_hash(skill_dir, manifest_entry="plugin.py")
    ctx = SimpleNamespace(drive_root=drive_root, repo_dir=repo_dir, messages=[])

    monkeypatch.setattr("supervisor.message_bus.send_with_budget", lambda *a, **kw: sent.append((a, kw)))
    monkeypatch.setattr(
        "ouroboros.skill_review_runner.load_settings",
        lambda: {"OPENROUTER_API_KEY": "sk-test"},
    )
    monkeypatch.setattr(
        "ouroboros.skill_dependencies.ensure_skill_dependencies",
        lambda *_a, **_k: ("not_required", ""),
    )
    monkeypatch.setattr(
        "ouroboros.skill_review_runner._reconcile_extension_payload",
        lambda *_a, **_k: reconcile_receipt("extension_loaded", "ready"),
    )

    def fake_review(_ctx, _skill_name):
        outcome = SkillReviewOutcome(
            skill_name="alpha",
            status="pass",
            content_hash=content_hash,
            reviewer_models=["reviewer-a", "reviewer-b", "reviewer-c"],
            findings=[],
        )
        save_review_state(
            drive_root,
            "alpha",
            SkillReviewState(
                status=outcome.status,
                content_hash=outcome.content_hash,
                findings=outcome.findings,
                reviewer_models=outcome.reviewer_models,
            ),
        )
        return outcome

    payload = run_skill_review_lifecycle_blocking(
        ctx,
        "alpha",
        source="test",
        review_impl=fake_review,
        repo_path=str(drive_root / "skills"),
    )

    assert payload["status"] == "clean"
    assert payload["auto_flow"] is False
    assert load_enabled(drive_root, "alpha") is False
    review = load_review_state(drive_root, "alpha")
    assert review.status == "clean"
    assert review.content_hash == content_hash
    assert review.reviewer_models == ["reviewer-a", "reviewer-b", "reviewer-c"]
    grants = load_skill_grants(drive_root, "alpha")
    assert grants["granted_keys"] == []


def test_review_lifecycle_payload_surfaces_auto_flow_grants(tmp_path, monkeypatch):
    _reset_queue()
    drive_root = tmp_path / "drive"
    repo_dir = tmp_path / "repo"
    skills_root = drive_root / "skills" / "external"
    drive_root.mkdir()
    repo_dir.mkdir()
    skills_root.mkdir(parents=True)
    skill_dir = _build_keyed_extension(skills_root, "alpha")
    manifest_path = skill_dir / "SKILL.md"
    manifest_path.write_text(manifest_path.read_text().replace(
        "permissions: [read_settings]", "permissions: [read_settings, inject_chat]",
    ), encoding="utf-8")
    _mark_self_authored(skill_dir)
    content_hash = compute_content_hash(skill_dir, manifest_entry="plugin.py")
    ctx = SimpleNamespace(drive_root=drive_root, repo_dir=repo_dir, messages=[])

    monkeypatch.setattr("supervisor.message_bus.send_with_budget", lambda *a, **kw: None)
    monkeypatch.setattr(
        "ouroboros.skill_dependencies.ensure_skill_dependencies",
        lambda *_a, **_k: ("not_required", ""),
    )
    monkeypatch.setattr(
        "ouroboros.skill_review_runner._reconcile_extension_payload",
        lambda *_a, **_k: reconcile_receipt("extension_loaded", "ready"),
    )

    def fake_review(_ctx, _skill_name):
        save_review_state(drive_root, "alpha", SkillReviewState(status="clean", content_hash=content_hash))
        save_skill_grants(
            drive_root, "alpha", ["OPENROUTER_API_KEY"], content_hash=content_hash,
            requested_keys=["OPENROUTER_API_KEY"], granted_permissions=["inject_chat"],
            requested_permissions=["inject_chat"],
        )
        return SkillReviewOutcome(
            skill_name="alpha",
            status="pass",
            content_hash=content_hash,
            reviewer_models=["reviewer"],
            auto_flow=True,
            requested_keys=["OPENROUTER_API_KEY"],
            auto_granted_keys=["OPENROUTER_API_KEY"],
            requested_permissions=["inject_chat"],
            auto_granted_permissions=["inject_chat"],
        )

    payload = run_skill_review_lifecycle_blocking(
        ctx,
        "alpha",
        source="test",
        review_impl=fake_review,
        repo_path=str(drive_root / "skills"),
    )

    assert payload["status"] == "clean"
    assert payload["auto_flow"] is True
    assert payload["requested_keys"] == ["OPENROUTER_API_KEY"]
    assert payload["auto_granted_keys"] == ["OPENROUTER_API_KEY"]
    assert payload["requested_permissions"] == ["inject_chat"]
    assert payload["auto_granted_permissions"] == ["inject_chat"]
    assert load_enabled(drive_root, "alpha") is True


def test_self_authored_review_does_not_enable_when_deps_fail(tmp_path, monkeypatch):
    _reset_queue()
    drive_root = tmp_path / "drive"
    repo_dir = tmp_path / "repo"
    skills_root = drive_root / "skills" / "external"
    drive_root.mkdir()
    repo_dir.mkdir()
    skills_root.mkdir(parents=True)
    skill_dir = _build_extension(skills_root, "alpha")
    _mark_self_authored(skill_dir)
    ctx = SimpleNamespace(drive_root=drive_root, repo_dir=repo_dir, messages=[])

    monkeypatch.setattr("supervisor.message_bus.send_with_budget", lambda *a, **kw: None)
    monkeypatch.setattr("ouroboros.skill_dependencies.ensure_skill_dependencies", lambda *_a, **_k: ("failed", "pip exploded"))

    def fake_review(_ctx, _skill):
        outcome = SkillReviewOutcome(
            skill_name="alpha",
            status="pass",
            content_hash=compute_content_hash(skill_dir, manifest_entry="plugin.py"),
            reviewer_models=["reviewer"],
        )
        outcome.auto_flow = True
        save_review_state(drive_root, "alpha", SkillReviewState(status="clean", content_hash=outcome.content_hash))
        return outcome

    payload = run_skill_review_lifecycle_blocking(
        ctx,
        "alpha",
        source="test",
        review_impl=fake_review,
        repo_path=str(drive_root / "skills"),
    )

    assert payload["status"] == "clean"
    assert load_review_state(drive_root, "alpha").status == "clean"
    assert payload["error"] == ""
    assert payload["deps_status"] == "failed"
    assert "pip exploded" in payload["deps_error"]
    assert load_enabled(drive_root, "alpha") is False


def test_lifecycle_finish_writes_compact_provenance_to_chat_jsonl(tmp_path, monkeypatch):
    import json

    _reset_queue()
    drive_root = tmp_path / "drive"
    repo_dir = tmp_path / "repo"
    skills_root = tmp_path / "skills"
    drive_root.mkdir()
    repo_dir.mkdir()
    skills_root.mkdir()
    skill_dir = _build_extension(skills_root, "alpha")
    content_hash = compute_content_hash(skill_dir, manifest_entry="plugin.py")
    ctx = SimpleNamespace(
        drive_root=drive_root,
        repo_dir=repo_dir,
        messages=[],
        task_id="child-task",
        current_chat_id=17,
        task_metadata={"root_task_id": "root-task"},
    )

    long_reason = (
        "ffmpeg invocation in handler.py:42 spawns a subprocess that exits within "
        "the request scope. Not a long-lived companion process — this finding "
        "should be advisory at most, see CHECKLISTS.md item 11."
    )
    raw_failure = "partial reviewer output that failed JSON parsing"

    def fake_review(_ctx, skill_name):
        return SkillReviewOutcome(
            skill_name=skill_name,
            status="fail",
            content_hash=content_hash,
            reviewer_models=["openai/gpt-5.5", "google/gemini-3.5-flash"],
            findings=[
                {
                    "item": "companion_process_safety",
                    "verdict": "FAIL",
                    "severity": "critical",
                    "reason": long_reason,
                    "model": "openai/gpt-5.5",
                },
                {
                    "item": "companion_process_safety",
                    "verdict": "PASS",
                    "severity": "critical",
                    "reason": "Transient subprocess in handler scope.",
                    "model": "google/gemini-3.5-flash",
                },
            ],
            raw_actor_records=[{
                "model_id": "anthropic/claude-opus-4.6",
                "status": "parse_failure",
                "raw_text": raw_failure,
            }],
            error="",
        )

    monkeypatch.setattr("supervisor.message_bus.send_with_budget", lambda *a, **k: None)
    monkeypatch.setattr(
        "ouroboros.skill_dependencies.ensure_skill_dependencies",
        lambda *_a, **_k: ("not_required", ""),
    )
    monkeypatch.setattr(
        "ouroboros.skill_review_runner._reconcile_extension_payload",
        lambda *_a, **_k: reconcile_receipt("noop", "review_failed"),
    )

    run_skill_review_lifecycle_blocking(
        ctx,
        "alpha",
        source="test",
        review_impl=fake_review,
        repo_path=str(skills_root),
    )

    rows_stored = chat_rows(drive_root)
    assert rows_stored, "Expected chat rows on lifecycle finish"
    lines = [json.dumps(row, ensure_ascii=False) for row in rows_stored]
    skill_rows = [
        json.loads(line) for line in lines
        if json.loads(line).get("type") == "skill_review"
    ]
    assert len(skill_rows) == 1
    row = skill_rows[0]
    assert row["direction"] == "system"
    assert row["skill"] == "alpha"
    assert row["status"] == "blockers"
    assert row["review_round"] == 1
    assert row["snapshot_attempt"] == 1
    assert row["task_id"] == "child-task"
    assert row["root_task_id"] == "root-task"
    assert row["origin_task_id"] == "child-task"
    assert row["origin_root_task_id"] == "root-task"
    assert row["presentation_owner_task_id"] == "root-task"
    assert row["group_id"] == "task:root-task:alpha"
    assert row["chat_id"] == 17
    assert row["source"] == "test"
    assert "Skill review round 1" in row["text"]
    assert long_reason not in row["text"]
    assert raw_failure not in row["text"]
    # No per-skill history row is appended any more: a real wave's durable record is its review ledger
    # record (surface="skill"); a stubbed review writes none, and the chat row stays the compact summary.
    assert not (drive_root / "state" / "skills" / "alpha" / "review_history.jsonl").exists()


def test_lifecycle_finish_keeps_raw_only_review_private(tmp_path, monkeypatch):
    import json

    _reset_queue()
    drive_root = tmp_path / "drive"
    repo_dir = tmp_path / "repo"
    skills_root = tmp_path / "skills"
    drive_root.mkdir()
    repo_dir.mkdir()
    skills_root.mkdir()
    skill_dir = _build_extension(skills_root, "alpha")
    content_hash = compute_content_hash(skill_dir, manifest_entry="plugin.py")
    ctx = SimpleNamespace(drive_root=drive_root, repo_dir=repo_dir, messages=[])
    raw_text = "raw reviewer text from a parse failure"

    def fake_review(_ctx, skill_name):
        return SkillReviewOutcome(
            skill_name=skill_name,
            status="pending",
            content_hash=content_hash,
            reviewer_models=["fake/reviewer"],
            findings=[],
            raw_actor_records=[{
                "model_id": "fake/reviewer",
                "status": "parse_failure",
                "raw_text": raw_text,
            }],
            error="quorum failure",
        )

    monkeypatch.setattr("supervisor.message_bus.send_with_budget", lambda *a, **k: None)
    monkeypatch.setattr(
        "ouroboros.skill_review_runner._reconcile_extension_payload",
        lambda *_a, **_k: reconcile_receipt("noop", "review_pending"),
    )
    run_skill_review_lifecycle_blocking(
        ctx, "alpha", source="test", review_impl=fake_review, repo_path=str(skills_root),
    )

    rows = chat_rows(drive_root)
    assert rows[-1]["type"] == "skill_review"
    assert raw_text not in json.dumps(rows[-1])
    assert not (drive_root / "state" / "skills" / "alpha" / "review_history.jsonl").exists()


def test_lifecycle_chat_summary_never_carries_secret_shaped_reviewer_prose(tmp_path, monkeypatch):
    import json

    _reset_queue()
    drive_root = tmp_path / "drive"
    repo_dir = tmp_path / "repo"
    skills_root = tmp_path / "skills"
    drive_root.mkdir()
    repo_dir.mkdir()
    skills_root.mkdir()
    skill_dir = _build_extension(skills_root, "alpha")
    content_hash = compute_content_hash(skill_dir, manifest_entry="plugin.py")
    candidate = "sk-" + "A1" * 20
    ctx = SimpleNamespace(drive_root=drive_root, repo_dir=repo_dir, messages=[])

    def fake_review(_ctx, skill_name):
        return SkillReviewOutcome(
            skill_name=skill_name,
            status="fail",
            content_hash=content_hash,
            reviewer_models=["fake/reviewer"],
            findings=[{
                "item": "secret_handling",
                "verdict": "FAIL",
                "severity": "critical",
                "reason": f"Remove {candidate} from the fixture.",
                "model": "fake/reviewer",
            }],
            raw_actor_records=[{
                "model_id": "fake/reviewer",
                "status": "ok",
                "raw_text": f"The candidate is {candidate}.",
            }],
        )

    monkeypatch.setattr("supervisor.message_bus.send_with_budget", lambda *a, **k: None)
    monkeypatch.setattr(
        "ouroboros.skill_review_runner._reconcile_extension_payload",
        lambda *_a, **_k: reconcile_receipt("noop", "review_failed"),
    )
    run_skill_review_lifecycle_blocking(
        ctx, "alpha", source="test", review_impl=fake_review, repo_path=str(skills_root),
    )

    rows = [row for row in chat_rows(drive_root) if row.get("type") == "skill_review"]
    assert len(rows) == 1 and rows[0]["status"] == "blockers"
    assert candidate not in json.dumps(rows, ensure_ascii=False)
    assert not (drive_root / "state" / "skills" / "alpha" / "review_history.jsonl").exists()


def test_self_authored_review_requires_configured_requested_keys(tmp_path, monkeypatch):
    _reset_queue()
    drive_root = tmp_path / "drive"
    repo_dir = tmp_path / "repo"
    skills_root = drive_root / "skills" / "external"
    drive_root.mkdir()
    repo_dir.mkdir()
    skills_root.mkdir(parents=True)
    skill_dir = _build_keyed_extension(skills_root, "alpha")
    _mark_self_authored(skill_dir)
    ctx = SimpleNamespace(drive_root=drive_root, repo_dir=repo_dir, messages=[])

    monkeypatch.setattr("supervisor.message_bus.send_with_budget", lambda *a, **kw: None)
    monkeypatch.setattr("ouroboros.skill_review_runner.load_settings", lambda: {})

    payload = run_skill_review_lifecycle_blocking(
        ctx,
        "alpha",
        source="test",
        review_impl=lambda _ctx, _skill: SkillReviewOutcome(
            skill_name="alpha",
            status="pass",
            content_hash=compute_content_hash(skill_dir, manifest_entry="plugin.py"),
            reviewer_models=["reviewer"],
        ),
        repo_path=str(drive_root / "skills"),
    )

    assert payload["status"] == "clean"
    assert load_enabled(drive_root, "alpha") is False


def test_review_round_and_snapshot_attempt_are_group_scoped(tmp_path, monkeypatch):
    _reset_queue()
    drive_root = tmp_path / "drive"
    repo_dir = tmp_path / "repo"
    skills_root = tmp_path / "skills"
    drive_root.mkdir()
    repo_dir.mkdir()
    skills_root.mkdir()
    skill_dir = _build_extension(skills_root, "alpha")
    monkeypatch.setattr("supervisor.message_bus.send_with_budget", lambda *a, **k: None)
    monkeypatch.setattr(
        "ouroboros.skill_dependencies.ensure_skill_dependencies",
        lambda *_a, **_k: ("not_required", ""),
    )
    monkeypatch.setattr(
        "ouroboros.skill_review_runner._reconcile_extension_payload",
        lambda *_a, **_k: reconcile_receipt("noop", "test"),
    )

    def fake_review(_ctx, skill_name):
        return SkillReviewOutcome(
            skill_name=skill_name,
            status="pass",
            content_hash=compute_content_hash(skill_dir, manifest_entry="plugin.py"),
            reviewer_models=["fake/reviewer"],
            findings=[{"item": "manifest_schema", "verdict": "PASS"}],
        )

    ctx = SimpleNamespace(
        drive_root=drive_root,
        repo_dir=repo_dir,
        messages=[],
        task_id="child-a",
        task_metadata={"root_task_id": "root-a"},
    )
    first = run_skill_review_lifecycle_blocking(
        ctx, "alpha", source="tool", review_impl=fake_review, repo_path=str(skills_root),
    )
    (skill_dir / "plugin.py").write_text("def register(api):\n    return 2\n", encoding="utf-8")
    second = run_skill_review_lifecycle_blocking(
        ctx, "alpha", source="tool", review_impl=fake_review, repo_path=str(skills_root),
    )
    third = run_skill_review_lifecycle_blocking(
        ctx, "alpha", source="tool", review_impl=fake_review, repo_path=str(skills_root),
    )

    other_ctx = SimpleNamespace(
        drive_root=drive_root,
        repo_dir=repo_dir,
        messages=[],
        task_id="child-b",
        task_metadata={"root_task_id": "root-b"},
    )
    other = run_skill_review_lifecycle_blocking(
        other_ctx, "alpha", source="tool", review_impl=fake_review,
        repo_path=str(skills_root),
    )

    assert (first["review_round"], first["snapshot_attempt"], first["snapshot_revised"]) == (1, 1, False)
    assert (second["review_round"], second["snapshot_attempt"], second["snapshot_revised"]) == (2, 1, True)
    assert (third["review_round"], third["snapshot_attempt"], third["snapshot_revised"]) == (3, 2, False)
    assert (other["review_round"], other["snapshot_attempt"], other["snapshot_revised"]) == (1, 1, False)
    assert first["group_id"] == "task:root-a:alpha"
    assert other["group_id"] == "task:root-b:alpha"


def test_review_rebinds_snapshot_hash_after_waiting_for_lifecycle_lock(tmp_path, monkeypatch):
    import json

    import ouroboros.skill_review_runner as review_runner

    _reset_queue()
    drive_root = tmp_path / "drive"
    repo_dir = tmp_path / "repo"
    skills_root = tmp_path / "skills"
    drive_root.mkdir()
    repo_dir.mkdir()
    skills_root.mkdir()
    skill_dir = _build_extension(skills_root, "alpha")
    plugin_path = skill_dir / "plugin.py"
    initial_hash = compute_content_hash(skill_dir, manifest_entry="plugin.py")
    real_skill_content_hash = review_runner._skill_content_hash
    observed_hashes = []

    def mutate_after_initial_hash(*args, **kwargs):
        current_hash = real_skill_content_hash(*args, **kwargs)
        observed_hashes.append(current_hash)
        if len(observed_hashes) == 1:
            plugin_path.write_text("def register(api):\n    return 2\n", encoding="utf-8")
        return current_hash

    monkeypatch.setattr(review_runner, "_skill_content_hash", mutate_after_initial_hash)
    monkeypatch.setattr("supervisor.message_bus.send_with_budget", lambda *a, **k: None)
    monkeypatch.setattr(
        "ouroboros.skill_dependencies.ensure_skill_dependencies",
        lambda *_a, **_k: ("not_required", ""),
    )
    monkeypatch.setattr(
        "ouroboros.skill_review_runner._reconcile_extension_payload",
        lambda *_a, **_k: reconcile_receipt("noop", "test"),
    )
    ctx = SimpleNamespace(drive_root=drive_root, repo_dir=repo_dir, messages=[])

    def fake_review(review_ctx, skill_name):
        current_hash = compute_content_hash(skill_dir, manifest_entry="plugin.py")
        assert review_ctx._skill_review_content_hash == current_hash
        return SkillReviewOutcome(
            skill_name=skill_name,
            status="pass",
            content_hash=current_hash,
            reviewer_models=["fake/reviewer"],
            findings=[{"item": "manifest_schema", "verdict": "PASS"}],
        )

    payload = run_skill_review_lifecycle_blocking(
        ctx,
        "alpha",
        source="skills",
        review_impl=fake_review,
        repo_path=str(skills_root),
    )

    rebound_hash = compute_content_hash(skill_dir, manifest_entry="plugin.py")
    assert initial_hash != rebound_hash
    assert observed_hashes == [initial_hash, rebound_hash]
    assert payload["content_hash"] == rebound_hash
    assert (payload["review_round"], payload["snapshot_attempt"]) == (1, 1)
    job = json.loads(
        (drive_root / "state" / "skills" / "alpha" / "review_job.json").read_text(
            encoding="utf-8",
        )
    )
    assert job["content_hash"] == rebound_hash
    assert (job["review_round"], job["snapshot_attempt"]) == (1, 1)
    [row] = [row for row in chat_rows(drive_root) if row.get("type") == "skill_review"]
    assert (row["content_hash"], row["review_round"], row["snapshot_attempt"]) == (rebound_hash, 1, 1)


def test_legacy_history_ordinals_are_computed_without_rewrite(tmp_path):
    import json

    from ouroboros.skill_review_history import load_history, review_history_path

    drive_root = tmp_path / "drive"
    path = review_history_path(drive_root, "alpha")
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps({"status": "pending", "content_hash": "hash-a"}) + "\n"
        + json.dumps({"status": "clean", "content_hash": "hash-b"}) + "\n",
        encoding="utf-8",
    )
    before = path.read_bytes()

    history = load_history(drive_root, "alpha", limit=10)

    assert [(row["review_round"], row["snapshot_attempt"]) for row in history] == [(1, 1), (2, 1)]
    assert history[1]["snapshot_revised"] is True
    assert all(row["group_id"] == "manual:alpha" for row in history)
    assert path.read_bytes() == before


def test_started_failure_consumes_one_round_and_one_terminal_row(tmp_path, monkeypatch):

    _reset_queue()
    drive_root = tmp_path / "drive"
    repo_dir = tmp_path / "repo"
    skills_root = tmp_path / "skills"
    drive_root.mkdir()
    repo_dir.mkdir()
    skills_root.mkdir()
    _build_extension(skills_root, "alpha")
    ctx = SimpleNamespace(drive_root=drive_root, repo_dir=repo_dir, messages=[])
    monkeypatch.setattr("supervisor.message_bus.send_with_budget", lambda *a, **k: None)

    def fail_review(_ctx, _skill_name):
        raise RuntimeError("review infrastructure failed")

    try:
        run_skill_review_lifecycle_blocking(
            ctx, "alpha", source="skills", review_impl=fail_review,
            repo_path=str(skills_root),
        )
    except RuntimeError as exc:
        assert "review infrastructure failed" in str(exc)
    else:  # pragma: no cover - lifecycle must propagate the runner failure
        raise AssertionError("expected lifecycle failure")

    from ouroboros.skill_review_runner import _read_review_job, review_job_state_path

    job = _read_review_job(review_job_state_path(drive_root, "alpha"))
    assert (job["review_round"], job["snapshot_attempt"], job["status"]) == (1, 1, "failed")
    assert "RuntimeError" in job["terminal_reason"]
    [row] = [row for row in chat_rows(drive_root) if row.get("type") == "skill_review"]
    assert row["job_id"] == job["job_id"] and row["job_status"] == "failed" and "RuntimeError" in row["terminal_reason"]


def test_skill_review_ui_projection_is_group_scoped_bounded_and_sanitized(tmp_path):
    import json

    from ouroboros.skill_review_runner import review_job_state_path, skill_review_ui_projection
    from ouroboros.utils import atomic_write_json

    drive_root = tmp_path / "drive"
    history_path = drive_root / "state" / "skills" / "alpha" / "review_history.jsonl"
    history_path.parent.mkdir(parents=True)
    rows = []
    for idx in range(12):
        rows.append({
            "status": "clean",
            "content_hash": f"hash-{idx}",
            "group_id": "manual:alpha",
            "review_round": idx + 1,
            "snapshot_attempt": 1,
            "job_id": f"job-{idx}",
            "raw_actor_records": [{"raw_text": "private"}],
        })
    rows.append({
        "status": "clean",
        "content_hash": "task-hash",
        "group_id": "task:root:alpha",
        "review_round": 1,
        "snapshot_attempt": 1,
        "job_id": "task-job",
    })
    history_path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8",
    )
    atomic_write_json(
        review_job_state_path(drive_root, "alpha"),
        {
            "status": "completed",
            "review_status": "clean",
            "content_hash": "hash-11",
            "group_id": "manual:alpha",
            "review_round": 12,
            "snapshot_attempt": 1,
            "job_id": "job-11",
        },
    )

    projection = skill_review_ui_projection(drive_root, "alpha")

    assert projection["current"]["review_round"] == 12
    assert len(projection["history"]) == 10
    assert projection["history"][0]["review_round"] == 3
    assert all(row["group_id"] == "manual:alpha" for row in projection["history"])
    assert all("raw_actor_records" not in row for row in projection["history"])
    # The ten-row window is a disclosed bound: 12 group rows minus 10 shown.
    # The foreign-group row must not count into the omitted number.
    assert projection["history_omitted"] == 2


def test_a_review_job_record_that_was_not_read_starts_no_second_review_and_costs_only_its_own_skill(tmp_path, monkeypatch):
    """Not read: another process may be paying for that very review. A damaged record names nobody, so a review can
    still start; an end nobody could record says why; and the other skills' dead jobs are settled all the same."""
    import json
    from pathlib import Path

    from ouroboros import skill_review_runner as runner
    from ouroboros.skill_lifecycle_queue import LifecycleJob
    from ouroboros.utils import atomic_write_json

    monkeypatch.setattr(runner, "_pid_alive", lambda _pid: False)
    paths = {skill: runner.review_job_state_path(tmp_path, skill) for skill in ("alpha", "beta")}
    for skill, path in paths.items():
        atomic_write_json(path, {"status": "running", "skill": skill, "content_hash": "h", "job_id": f"{skill}-dead", "pid": 1})
    before, real = paths["alpha"].read_bytes(), Path.read_text
    provenance = {"group_id": "manual:alpha", "source": "skills", "task_id": "t", "root_task_id": "", "chat_id": 0}
    job, clock = LifecycleJob(id="new-job", kind="review", target="alpha"), {}
    job.status = "running"

    def events():
        return [json.loads(line) for line in (tmp_path / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()]

    def not_read(patch):
        patch.setattr(Path, "read_text", lambda self, *a, **k: (_ for _ in ()).throw(OSError("injected"))
                      if self == paths["alpha"] else real(self, *a, **k))

    with monkeypatch.context() as patch:
        not_read(patch)
        with pytest.raises(OSError, match="injected"):
            runner._on_started(tmp_path, "alpha", "h", clock, provenance)(job)
        assert paths["alpha"].read_bytes() == before
        runner.reconcile_stale_review_jobs(tmp_path)
    assert json.loads(paths["beta"].read_bytes())["status"] == "interrupted"
    paths["alpha"].write_text('{"status": "runn', encoding="utf-8")
    runner._on_started(tmp_path, "alpha", "h", clock, provenance)(job)
    assert json.loads(paths["alpha"].read_bytes())["job_id"] == "new-job"
    assert runner._can_persist_review_outcome(tmp_path, "alpha", "h", expected_job_id="new-job")
    with monkeypatch.context() as patch:
        not_read(patch)  # another job may own these bytes by now: no verdict and no grant on a guess
        assert not runner._can_persist_review_outcome(tmp_path, "alpha", "h", expected_job_id="new-job")
    whole = paths["alpha"].read_bytes()
    paths["alpha"].write_bytes(whole[:20])  # nor on a record that no longer says
    assert not runner._can_persist_review_outcome(tmp_path, "alpha", "h", expected_job_id="new-job")
    paths["alpha"].write_bytes(whole)
    with monkeypatch.context() as patch:
        not_read(patch)
        job.status = "completed"
        runner._on_finished(tmp_path, "alpha", "h", clock)(job, None, None)
    said = [row["reason"] for row in events() if row["type"] == "skill_review_finish_skipped"]
    assert len(said) == 1 and "could not be updated: injected" in said[0]


def test_cancel_and_timeout_each_write_one_idempotent_terminal_row(tmp_path):
    import asyncio
    import json

    from ouroboros.skill_lifecycle_queue import LifecycleJob
    from ouroboros.skill_review_runner import (
        _mark_review_job_timeout,
        _on_finished,
        _on_started,
        review_job_state_path,
    )

    drive_root = tmp_path / "drive"
    drive_root.mkdir()
    provenance = {
        "group_id": "manual:alpha", "source": "skills", "task_id": "api_skill_review",
        "root_task_id": "", "chat_id": 0,
    }
    started = {}
    cancelled = LifecycleJob(id="cancel-job", kind="review", target="alpha")
    cancelled.status = "running"
    cancelled.started_at = "2026-07-16T00:00:00+00:00"
    _on_started(drive_root, "alpha", "hash-a", started, provenance)(cancelled)
    cancelled.status = "cancelled"
    cancelled.finished_at = "2026-07-16T00:00:01+00:00"
    finish = _on_finished(drive_root, "alpha", "hash-a", started)
    finish(cancelled, None, asyncio.CancelledError())
    finish(cancelled, None, asyncio.CancelledError())

    beta_job = {
        "status": "running", "lifecycle_status": "running", "skill": "beta",
        "content_hash": "hash-b", "job_id": "timeout-job", "group_id": "manual:beta",
        "review_round": 1, "snapshot_attempt": 1, "source": "skills",
    }
    from ouroboros.utils import atomic_write_json
    atomic_write_json(review_job_state_path(drive_root, "beta"), beta_job)
    _mark_review_job_timeout(
        drive_root, "beta", "hash-b", reason="TimeoutError: lifecycle deadline", job_id="timeout-job",
    )
    _mark_review_job_timeout(
        drive_root, "beta", "hash-b", reason="TimeoutError: lifecycle deadline", job_id="timeout-job",
    )

    for skill, expected_status, expected_job in (
        ("alpha", "cancelled", "cancel-job"),
        ("beta", "timeout", "timeout-job"),
    ):
        job = json.loads(review_job_state_path(drive_root, skill).read_text(encoding="utf-8"))
        assert (job["status"], job["job_id"]) == (expected_status, expected_job)
        rows = [row for row in chat_rows(drive_root) if row.get("type") == "skill_review" and row.get("skill") == skill]
        assert len(rows) == 1 and (rows[0]["status"], rows[0]["job_id"]) == (expected_status, expected_job)


def test_success_without_typed_verdict_stays_pending(tmp_path):
    """Lifecycle success is not a review verdict when the result omits one."""
    import json

    from ouroboros.skill_lifecycle_queue import LifecycleJob
    from ouroboros.skill_review_runner import (
        _on_finished,
        _on_started,
        review_job_state_path,
    )

    drive_root = tmp_path / "drive"
    drive_root.mkdir()
    started = {}
    provenance = {
        "group_id": "manual:alpha", "source": "skills", "task_id": "",
        "root_task_id": "", "chat_id": 0,
    }
    job = LifecycleJob(id="success-job", kind="review", target="alpha")
    job.status = "running"
    _on_started(drive_root, "alpha", "hash-a", started, provenance)(job)
    job.status = "succeeded"
    _on_finished(drive_root, "alpha", "hash-a", started)(job, None, None)

    state = json.loads(review_job_state_path(drive_root, "alpha").read_text())
    assert state["status"] == "completed"
    assert state["review_status"] == "pending"
    [row] = [row for row in chat_rows(drive_root) if row.get("type") == "skill_review"]
    assert row["status"] == "pending" and row["job_status"] == "succeeded"


def _passing_review_fixture(tmp_path, monkeypatch):
    """A reviewable skill whose post-pass dependency and extension steps are inert."""
    _reset_queue()
    drive_root = tmp_path / "drive"
    repo_dir = tmp_path / "repo"
    skills_root = tmp_path / "skills"
    for path in (drive_root, repo_dir, skills_root):
        path.mkdir()
    skill_dir = _build_extension(skills_root, "alpha")
    content_hash = compute_content_hash(skill_dir, manifest_entry="plugin.py")
    monkeypatch.setattr("supervisor.message_bus.send_with_budget", lambda *a, **k: None)
    monkeypatch.setattr("ouroboros.skill_dependencies.ensure_skill_dependencies", lambda *_a, **_k: ("installed", ""))
    monkeypatch.setattr(
        "ouroboros.skill_review_runner._reconcile_extension_payload",
        lambda *_a, **_k: reconcile_receipt("extension_loaded", "review_passed"),
    )

    def outcome(skill_name):
        return SkillReviewOutcome(
            skill_name=skill_name, status="pass", content_hash=content_hash,
            reviewer_models=["fake/reviewer"],
            findings=[{"item": "manifest_schema", "verdict": "PASS"}], error="",
        )

    return drive_root, repo_dir, skills_root, outcome


def _review_records(drive_root):
    import json

    def rows(path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []

    from ouroboros.tools.review_skill import skill_record_rows

    return (
        skill_record_rows(drive_root, "alpha"),  # a stubbed review_impl runs no wave: no ledger record
        [row["type"] for row in rows(drive_root / "logs" / "events.jsonl") if row["type"].startswith("skill_review_")],
        [row for row in chat_rows(drive_root) if row.get("type") == "skill_review"],
    )


def test_leftover_pending_job_file_does_not_block_a_new_review(tmp_path, monkeypatch):
    """PR #782: a job file left at a non-running word is no lock.

    The start hook refuses only a *running* claim of another job, so a new
    review takes the file over and is the only attempt recorded: the leftover
    claim gains no interrupted/terminal history row, event or chat summary.
    """
    import json
    import os

    from ouroboros.skill_review_runner import review_job_state_path

    drive_root, repo_dir, skills_root, outcome = _passing_review_fixture(tmp_path, monkeypatch)
    job_path = review_job_state_path(drive_root, "alpha")
    job_path.write_text(json.dumps({
        "status": "pending", "skill": "alpha", "job_id": "skill-job-leftover",
        "started_at": "2026-01-01T00:00:00+00:00",
        # A live pid as well: the word, not the owner's liveness, decides.
        "pid": os.getpid(),
    }), encoding="utf-8")

    payload = run_skill_review_lifecycle_blocking(
        SimpleNamespace(drive_root=drive_root, repo_dir=repo_dir, messages=[]), "alpha",
        source="skills", review_impl=lambda _ctx, name: outcome(name), repo_path=str(skills_root),
    )

    job = json.loads(job_path.read_text(encoding="utf-8"))
    records, events, chat = _review_records(drive_root)
    assert payload["status"] == "clean"
    assert job["status"] == "completed"
    assert job["review_status"] == "clean"
    assert job["job_id"] != "skill-job-leftover"
    assert job["review_predecessor_job_id"] == "skill-job-leftover"
    assert records == []
    assert [row["job_id"] for row in chat] == [job["job_id"]]
    assert events == ["skill_review_started", "skill_review_completed"]


@pytest.fixture
def access(request):
    from ouroboros import config

    config.reset_runtime_mode_baseline_for_tests()
    config.initialize_runtime_mode_baseline(request.param)
    yield request.param
    config.reset_runtime_mode_baseline_for_tests()


@pytest.mark.parametrize("access", ["advanced", "cyber_pro"], indirect=True)
@pytest.mark.parametrize("prior", ["missing", "clean", "author", "stale"])
def test_duplicate_review_points_at_the_live_job_and_persists_nothing(tmp_path, monkeypatch, access, prior):
    """A second request for the same skill and bytes answers with the live job.

    It is a pointer, not an attempt: the job file still belongs to the live
    review and no pending row, event or chat summary is written for it. Its
    executable fact is the current payload's, independent of this pending invocation.
    """
    import json
    import threading

    from ouroboros.skill_review_runner import review_job_state_path

    drive_root, repo_dir, skills_root, outcome = _passing_review_fixture(tmp_path, monkeypatch)
    started, release = threading.Event(), threading.Event()
    first = {}

    from ouroboros.skill_loader import SkillReviewState, save_review_state
    from ouroboros.review_records import build_author_disposition

    current_hash = outcome("alpha").content_hash
    if prior != "missing":
        author = build_author_disposition(
            disposition="accepted", rationale="Current bytes were checked; retained critic evidence stands.",
            subject_hash=current_hash, reviewer_signal="blockers", enforcement="advisory",
        ) if prior == "author" else None
        save_review_state(drive_root, "alpha", SkillReviewState(
            status="blockers" if prior == "author" else "clean",
            content_hash=current_hash if prior == "clean" else "older-payload",
            author_disposition=author,
        ))

    def slow_review(_ctx, skill_name):
        started.set()
        assert release.wait(30)
        return outcome(skill_name)

    def run_first():
        try:
            first["payload"] = run_skill_review_lifecycle_blocking(
                SimpleNamespace(drive_root=drive_root, repo_dir=repo_dir, messages=[]), "alpha",
                source="skills", review_impl=slow_review, repo_path=str(skills_root),
            )
        except BaseException as exc:  # surfaced by the assertion below
            first["error"] = exc

    thread = threading.Thread(target=run_first)
    thread.start()
    try:
        assert started.wait(30)
        job_path = review_job_state_path(drive_root, "alpha")
        live = json.loads(job_path.read_text(encoding="utf-8"))
        duplicate = run_skill_review_lifecycle_blocking(
            SimpleNamespace(drive_root=drive_root, repo_dir=repo_dir, messages=[]), "alpha",
            source="skills", review_impl=slow_review, repo_path=str(skills_root),
        )
        during = json.loads(job_path.read_text(encoding="utf-8"))
        records_during = _review_records(drive_root)
    finally:
        release.set()
        thread.join(30)

    assert "error" not in first and first["payload"]["status"] == "clean"
    assert live["status"] == "running"
    assert duplicate["status"] == "pending"
    executable = access == "cyber_pro" or prior in {"clean", "author"}
    assert duplicate["executable_review"] is duplicate["review_gate"]["executable_review"] is executable
    if access != "cyber_pro" and prior == "author":
        assert duplicate["review_gate"]["blocking_reason"] == "author_accepted_advisory"
    assert duplicate["job_id"] == live["job_id"]
    assert duplicate["job_status"] == "running"
    assert "review already running" in duplicate["error"]
    assert {key: during[key] for key in ("job_id", "status", "review_round", "snapshot_attempt")} == {
        key: live[key] for key in ("job_id", "status", "review_round", "snapshot_attempt")
    }
    assert records_during == ([], ["skill_review_started"], [])
    records, events, chat = _review_records(drive_root)
    assert records == []
    assert [row["job_id"] for row in chat] == [live["job_id"]]
    assert events == ["skill_review_started", "skill_review_completed"]
    assert json.loads(job_path.read_text(encoding="utf-8"))["status"] == "completed"


def test_busy_revision_does_not_report_its_progress_for_changed_files(tmp_path, monkeypatch):
    from ouroboros.skill_review_runner import _write_review_job, review_job_state_path
    from ouroboros.utils import utc_now_iso

    root, repo, skills, outcome = _passing_review_fixture(tmp_path, monkeypatch)
    digest = outcome("alpha").content_hash
    path = review_job_state_path(root, "alpha")
    _write_review_job(path, {"status": "running", "pid": 421, "job_id": "earlier",
                             "content_hash": "old-digest", "last_heartbeat_at": utc_now_iso(),
                             "task_id": "author", "progress": {"total_tokens": 120}})
    monkeypatch.setattr("ouroboros.skill_review_runner._pid_alive", lambda pid: pid == 421)
    result = run_skill_review_lifecycle_blocking(
        SimpleNamespace(drive_root=root, repo_dir=repo, task_id="author", messages=[]), "alpha",
        repo_path=str(skills), review_impl=lambda *_: pytest.fail("another panel started"))
    assert result["content_hash"] == digest and result["busy_content_hash"] == "old-digest"
    assert not result.get("progress") and not result.get("record_id") and not result.get("job_id")
    assert result["code"] == "skill_review_busy"
    assert result["error"] == "Review these files after the current review ends."


def test_detached_auth_failure_keeps_sign_in_action_in_card(tmp_path, monkeypatch):
    from ouroboros import skill_review_runner as runner
    from ouroboros.utils import atomic_write_json

    root = tmp_path / "drive"
    atomic_write_json(runner.review_job_state_path(root, "alpha"), {
        "status": "completed", "wave_pending": True, "job_id": "j", "record_id": "r", "content_hash": "digest"})
    record = {"surface": "skill", "state": "settled", "record_id": "r", "subject": {"skill": "alpha", "tree_sha": "digest"},
              "verdict": {"aggregate": "QUORUM_FAILED"}, "rows": [{"slot_id": "s1", "failure_code": "auth_required"}]}
    monkeypatch.setattr("ouroboros.tools.review_skill.skill_record_rows", lambda *a, **k: [record])
    monkeypatch.setattr("ouroboros.review_ledger.load_record", lambda *a: record)
    current = runner.skill_review_ui_projection(root, "alpha")["current"]
    assert current["dispatch_refusal_code"] == "missing_credential"
    assert current["content_hash"] == "digest"


def test_a_settled_wave_lends_its_ending_but_not_its_badges_to_another_job(tmp_path, monkeypatch):
    """An old-format checkpoint (wave_pending, completed) reads how its wave ended from the settled record. The
    record's execution badges stay with the job that record names: a continuation job j2 of record r, first run as
    j1, never shows the answer of a seat it did not run."""
    import json

    from ouroboros import skill_review_runner as runner
    from ouroboros.utils import atomic_write_json

    root = tmp_path / "drive"
    record = {"surface": "skill", "state": "settled", "record_id": "r", "subject": {"skill": "alpha", "tree_sha": "digest"},
              "brief": {"skill": {"job_id": "j1"}}, "verdict": {"aggregate": "PASS"},
              "rows": [{"seat_id": "s2", "status": "responded", "effective": {
                  "source": "reviewer_slot_last_execution", "route": "agent_session:codex", "model": "model-x"}}]}
    monkeypatch.setattr("ouroboros.tools.review_skill.skill_record_rows", lambda *a, **k: [record])
    monkeypatch.setattr("ouroboros.review_ledger.load_record", lambda *a: record)
    shown = {}
    for job_id in ("j1", "j2"):
        atomic_write_json(runner.review_job_state_path(root, "alpha"), {
            "status": "completed", "wave_pending": True, "job_id": job_id, "record_id": "r", "content_hash": "digest",
            "reused": False, "executions": [{"kind": "harness", "harness_id": "claude", "model": "model-own"}]})
        runner._UI_PROJECTION_CACHE.clear()
        shown[job_id] = runner.skill_review_ui_projection(root, "alpha")["current"]
    assert shown["j2"]["status"] == "completed" and shown["j2"]["review_status"] == shown["j1"]["review_status"]
    assert "model-x" in json.dumps(shown["j1"]["executions"]) and "model-own" not in json.dumps(shown["j1"]["executions"])
    assert "model-x" not in json.dumps(shown["j2"]["executions"]) and "model-own" in json.dumps(shown["j2"]["executions"])


@pytest.mark.parametrize("heartbeat_lag,awake_lag", [(360, None), (10800, 15)])
def test_maintenance_preserves_a_live_review_after_sleep(tmp_path, monkeypatch, heartbeat_lag, awake_lag):
    from datetime import datetime, timedelta, timezone
    from ouroboros import skill_review_runner as runner

    now = datetime.now(timezone.utc)
    path = runner.review_job_state_path(tmp_path, "weather")
    checkpoint = {"skill": "weather", "job_id": "job-1", "status": "running", "pid": 123,
                  "started_at": (now - timedelta(days=1)).isoformat(),
                  "last_heartbeat_at": (now - timedelta(seconds=heartbeat_lag)).isoformat()}
    if awake_lag is not None:
        checkpoint["heartbeat_monotonic"] = runner.time.monotonic() - awake_lag
    runner._write_review_job(path, checkpoint)
    original = path.read_bytes()
    monkeypatch.setattr(runner, "_pid_alive", lambda pid: pid == 123)

    assert runner.reconcile_stale_review_jobs(tmp_path, repo_path="") == 0
    assert path.read_bytes() == original
    runner._beat_review_job(tmp_path, "weather", tmp_path, "job-1")
    resumed = runner.read_review_job(tmp_path, "weather")
    assert resumed["status"] == "running" and resumed["last_heartbeat_at"] > checkpoint["last_heartbeat_at"]


@pytest.mark.parametrize(("alive", "age", "status", "reason"), [
    (True, 360, "running", "heartbeat_stale"), (True, 7300, "interrupted", "heartbeat_stale"),
    (False, 10, "interrupted", "owner_process_exited"), (None, 360, "interrupted", "heartbeat_stale"),
])
def test_card_projects_missed_heartbeat_until_job_can_be_retried(tmp_path, monkeypatch, alive, age, status, reason):
    from datetime import datetime, timedelta, timezone
    from ouroboros import skill_review_runner as runner

    path = runner.review_job_state_path(tmp_path, "alpha")
    runner._write_review_job(path, {"status": "running", "job_id": "job", "pid": 12 if alive is not None else None,
                                    "last_heartbeat_at": (datetime.now(timezone.utc) - timedelta(seconds=age)).isoformat()})
    monkeypatch.setattr(runner, "_pid_alive", lambda pid: alive)
    original = path.read_bytes()
    row = runner.skill_review_ui_projection(tmp_path, "alpha")["current"]
    assert row["status"] == row["lifecycle_status"] == status
    if status == "running":
        assert row["stale"] and row["stale_reason"] == reason and not row.get("terminal_reason")
        assert row["heartbeat_timeout_seconds"] == runner._STALE_REVIEW_JOB_SEC
    else:
        assert row["terminal_reason"] == reason
    assert path.read_bytes() == original
