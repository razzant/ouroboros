"""The runtime section and the user content the context builder emits.

Split verbatim out of ``tests/test_context.py`` by theme. This module owns the
legacy metadata that must not rewrite the user's text, the light-mode rule and filesystem affordances the runtime section states,
the workspace rules that preserve system review/commit authority, the host routing
manifest and manual contract, the improvement backlog digest, the runtime_env
block, and the setup facts (``context_first_hour``).
"""

from __future__ import annotations

import json
import os

import pytest

from ouroboros.context import build_runtime_section, build_user_content

from tests._context_shared import _make_health_env


@pytest.mark.parametrize(("attachment", "host_fact"), [
    (False, None),
    pytest.param(False, {"kind": "other"}, id='False-host_fact2'),
    pytest.param(True, {}, id='True-host_fact1'),
    pytest.param(True, {"kind": "call_open"}, id='True-host_fact3'),
])
def test_call_open_is_labelled_before_attachment_and_presence_rendering(monkeypatch, host_fact, attachment):
    from copy import deepcopy
    from ouroboros import context

    text = "  A live call opened.\n"
    task = {"text": text, "metadata": {"host_fact": host_fact}}
    original = deepcopy(task)
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,test"}}
    monkeypatch.setattr(context, "_build_attachment_image_blocks", lambda _task: [image] if attachment else [])
    seen = []
    monkeypatch.setattr("ouroboros.presence_context.frame_presence_user_content",
                        lambda source, content: seen.append((source, content)) or content)

    expected = ("[Host fact: a live call opened; not the owner's words]\n\n" + text
                if host_fact == {"kind": "call_open"} else text)
    expected = [{"type": "text", "text": expected}, image] if attachment else expected
    assert build_user_content(task) == expected
    assert seen == [(task, expected)]
    assert task == original  # attribution does not rewrite the source or choose different memory


@pytest.mark.parametrize("root_only", [False, True])
def test_schedule_digest_distinguishes_unreadable_from_empty(tmp_path, root_only):
    from types import SimpleNamespace
    from ouroboros.context import _scheduled_tasks_digest

    env = SimpleNamespace(drive_root=tmp_path) if root_only else SimpleNamespace(drive_path=lambda rel: tmp_path / rel)
    path = tmp_path / "state" / "scheduled_tasks.json"
    path.parent.mkdir()
    path.write_text("{unreadable", encoding="utf-8")
    unreadable = _scheduled_tasks_digest(env)
    assert unreadable["unavailable"] and "standing" not in unreadable
    assert unreadable["pointer"] == "manage_schedules(action='list')"
    path.write_text('{"tasks": []}', encoding="utf-8")
    assert _scheduled_tasks_digest(env) == {}  # nothing to show, which an unreadable table never reads as


def test_an_install_with_nothing_to_show_has_no_schedule_block(tmp_path):
    """No schedule, or only consumed history, prints no block; one switched-off standing row prints its count."""
    env = _make_health_env(tmp_path)
    path = tmp_path / "state" / "scheduled_tasks.json"

    def runtime():
        return json.loads(build_runtime_section(env, {"id": "turn", "type": "task"}).split("\n\n", 1)[1])

    assert "scheduled_tasks" not in runtime()  # no table at all
    history = {"id": "once", "enabled": False, "completed_at": "2026-09-30T03:00:00+00:00",
               "trigger": {"type": "once", "run_at": "2026-09-29T00:30:00+00:00"}}
    path.write_text(json.dumps({"tasks": [history]}), encoding="utf-8")
    assert "scheduled_tasks" not in runtime()
    idle = {"id": "idle", "enabled": False, "trigger": {"type": "cron", "expr": "0 9 * * *"}}
    path.write_text(json.dumps({"tasks": [history, idle]}), encoding="utf-8")
    assert runtime()["scheduled_tasks"] == {"standing": [], "attention": [], "one_shots": [], "omitted_count": 0,
                                            "inactive_standing_count": 1, "pointer": "manage_schedules(action='list')"}


@pytest.mark.parametrize("enforcement", ["blocking", "advisory"])
def test_legacy_force_plan_metadata_leaves_owner_content_unchanged(monkeypatch, enforcement):
    monkeypatch.setenv("OUROBOROS_REVIEW_ENFORCEMENT", enforcement)
    text = "Fix the marketplace retry flow."
    assert build_user_content({"text": text, "metadata": {"force_plan": True, "force_plan_source": "swarm"}}) == text


@pytest.mark.parametrize("obsolete_marker", [False, True])
def test_managed_legacy_force_plan_leaves_exact_owner_text(obsolete_marker):
    text = "  Investigate the alternatives.\nAsk about the actual constraints.\n"
    assert build_user_content({"text": text, "managed_task": obsolete_marker,
                              "metadata": {"force_plan": True, "force_plan_source": "swarm"}}) == text



def test_runtime_section_includes_light_runtime_mode_rule(tmp_path, monkeypatch):
    env = _make_health_env(tmp_path)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "light")
    section = build_runtime_section(env, {"id": "task-1", "type": "task"})
    payload = json.loads(section.split("\n\n", 1)[1])

    assert payload["runtime_mode"] == "light"
    assert "forbids Ouroboros repo mutation" in payload["runtime_mode_rule"]
    assert "user_files" in payload["runtime_mode_rule"]
    assert "artifact_store" in payload["runtime_mode_rule"]
    assert "explicit scoped skill-payload work/repair" in payload["runtime_mode_rule"]
    assert "runtime_data/uploads" in payload["runtime_mode_rule"]


@pytest.mark.parametrize(("previous", "trigger"), [
    (None, "once"),
    pytest.param({"task_id": "prior", "state": "pending_observation"}, "cron", id='previous1-cron'),
    pytest.param({"task_id": "prior", "state": "completed", "quiet": True, "line": ""}, "cron", id='previous2-cron'),
])
def test_runtime_keeps_the_admitted_occurrences_due_time_after_schedule_advances(tmp_path, trigger, previous):
    env = _make_health_env(tmp_path)
    due = "2026-09-29T00:30:00+00:00"
    claimed = "2026-09-30T03:00:00+00:00"
    (tmp_path / "state" / "scheduled_tasks.json").write_text(json.dumps({"tasks": [{
        "id": "follow-up", "enabled": trigger == "cron", "name": "Review results",
        "trigger": {"type": trigger, "run_at": due, "expr": "30 0 * * *"},
        "next_run_at": "2026-10-01T00:30:00+00:00",
        **({"completed_at": claimed} if trigger == "once" else {}),
    }]}), encoding="utf-8")
    task = {"id": "late-run", "type": "task", "metadata": {"schedule_occurrence": {
        "schedule_id": "follow-up", "token": "occurrence-token", "due_at": due, "claimed_at": claimed,
        **({"previous": previous} if previous is not None else {}),
    }}}
    runtime = json.loads(build_runtime_section(env, task).split("\n\n", 1)[1])
    assert runtime["task"]["schedule_occurrence"] == {
        "schedule_id": "follow-up", "due_at": due, "claimed_at": claimed,
        **({"previous": previous} if previous is not None else {}),
    }
    if trigger == "once":
        assert "scheduled_tasks" not in runtime  # its consumed row is history: nothing to show
    else:
        assert runtime["scheduled_tasks"]["standing"][0]["next_run_at"] != due


def test_runtime_does_not_invent_a_due_time_for_legacy_or_ordinary_work(tmp_path):
    env = _make_health_env(tmp_path)
    task = {"id": "legacy", "metadata": {"schedule_occurrence": {"schedule_id": "old", "token": "t"}}}
    legacy = json.loads(build_runtime_section(env, task).split("\n\n", 1)[1])
    assert legacy["task"]["schedule_occurrence"] == {"schedule_id": "old", "due_at": None, "claimed_at": None}
    ordinary = json.loads(build_runtime_section(env, {"id": "ordinary"}).split("\n\n", 1)[1])
    assert "schedule_occurrence" not in ordinary["task"]


def test_runtime_section_includes_filesystem_affordances_with_ctx(tmp_path, monkeypatch):
    from ouroboros.tools.registry import ToolContext

    env = _make_health_env(tmp_path)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "light")
    ctx = ToolContext(repo_dir=tmp_path / "repo", drive_root=tmp_path)

    section = build_runtime_section(env, {"id": "task-1", "type": "task"}, ctx=ctx)
    payload = json.loads(section.split("\n\n", 1)[1])
    fs = payload["capabilities"]["filesystem"]

    assert fs["profile"] == "self_modification"
    assert "runtime_data" in fs["searchable_roots"]
    assert "task_drive" in fs["searchable_roots"]  # read⇒search closure (TZ-1 E)
    assert "task_drive" in fs["allowed_shell_cwd_roots"]
    assert "status" in fs["git_readonly_subcommands"]
    assert "active_workspace" in fs["light_gated_roots"]


def test_runtime_section_external_workspace_includes_user_files_shell_affordance(tmp_path, monkeypatch):
    from ouroboros.tools.registry import ToolContext

    env = _make_health_env(tmp_path)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    drive = tmp_path / "data"
    repo = tmp_path / "repo"
    workspace = tmp_path / "workspace"
    drive.mkdir()
    repo.mkdir(exist_ok=True)
    workspace.mkdir(exist_ok=True)
    ctx = ToolContext(
        repo_dir=repo,
        drive_root=drive,
        workspace_root=workspace,
        workspace_mode="external",
    )

    section = build_runtime_section(env, {"id": "task-1", "type": "task"}, ctx=ctx)
    payload = json.loads(section.split("\n\n", 1)[1])
    fs = payload["capabilities"]["filesystem"]

    assert fs["profile"] == "external_workspace_task"
    assert "user_files" in fs["allowed_shell_cwd_roots"]


def test_runtime_section_workspace_rule_preserves_system_review_commit_authority(tmp_path, monkeypatch):
    env = _make_health_env(tmp_path)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    section = build_runtime_section(
        env,
        {
            "id": "task-1",
            "type": "task",
            "workspace_root": str(workspace),
            "workspace_mode": "external",
            "memory_mode": "forked",
        },
    )
    rule = json.loads(section.split("\n\n", 1)[1])["active_workspace"]["rule"]

    assert "default to the active workspace" in rule
    assert "explicit typed root/cwd" in rule
    assert "self-review/commit tools remain available" in rule
    assert "self-review/commit tools are unavailable" not in rule


def test_runtime_section_omits_light_rule_for_advanced(tmp_path, monkeypatch):
    env = _make_health_env(tmp_path)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    section = build_runtime_section(env, {"id": "task-1", "type": "task"})
    payload = json.loads(section.split("\n\n", 1)[1])

    assert payload["runtime_mode"] == "advanced"
    assert "runtime_mode_rule" not in payload


def test_runtime_section_includes_non_workspace_memory_boundary(tmp_path, monkeypatch):
    env = _make_health_env(tmp_path)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    section = build_runtime_section(
        env,
        {
            "id": "task-1",
            "type": "task",
            "memory_mode": "forked",
            "drive_root": str(tmp_path / "child"),
            "child_drive_root": str(tmp_path / "child"),
            "budget_drive_root": str(tmp_path / "data"),
        },
    )
    payload = json.loads(section.split("\n\n", 1)[1])
    assert payload["task"]["memory_mode"] == "forked"
    assert payload["task"]["child_drive_root"].endswith("child")
    assert payload["task"]["budget_drive_root"].endswith("data")


def test_runtime_section_exposes_host_routing_manifest_and_manual_contract(tmp_path, monkeypatch):
    env = _make_health_env(tmp_path)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    task = {
        "id": "decision-1",
        "type": "task",
        "metadata": {
            "current_chat": {
                "chat_id": 1,
                "running_tasks": [],
                "addressable_root_tasks": [{"task_id": "pending-1", "status": "pending"}],
            },
            "main_routing_manifest": {
                "projects": [{"project_id": "racer", "name": "Racer"}],
                "root_tasks": [{"task_id": "pending-1", "status": "pending"}],
            },
            "routing_contract": {
                "source_lane": "main",
                "on_uncertain_or_invalid_target": "needs_manual_target",
                "manual_options": [{"task_id": "pending-1"}],
            },
        },
    }

    payload = json.loads(build_runtime_section(env, task).split("\n\n", 1)[1])

    assert payload["current_chat"]["addressable_root_tasks"][0]["task_id"] == "pending-1"
    assert payload["main_routing_manifest"]["projects"][0]["project_id"] == "racer"
    assert payload["routing_contract"]["on_uncertain_or_invalid_target"] == "needs_manual_target"


def test_runtime_section_offers_the_rooms_own_continuation_hint(tmp_path, monkeypatch):
    """A project room's routing manifest has to REACH the decision turn.

    While only the pointer row travelled, a room saw exactly ONE continuation
    candidate; when a child had stamped that pointer the room could not name its
    own interrupted root at all and promoted again, minting a duplicate root.
    """
    env = _make_health_env(tmp_path)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    room = {
        "final_results": [{"task_id": "racer-old", "status": "completed"}],
        "active_roots": [{"task_id": "racer-live", "status": "running",
                          "cancel_state": "pending"}],
        "omissions": {"final_results": 3, "children": 2, "active_roots": 0},
    }
    task = {
        "id": "decision-room",
        "type": "task",
        "metadata": {
            "current_chat": {
                "chat_id": 7,
                "running_tasks": [],
                "addressable_root_tasks": [{"task_id": "racer-live", "status": "running"}],
            },
            "project_routing_manifest": room,
            "project_last_task_result": {"task_id": "racer-old", "status": "completed"},
        },
    }

    payload = json.loads(build_runtime_section(env, task).split("\n\n", 1)[1])
    assert payload["project_routing_manifest"] == room
    assert payload["project_last_task_result"]["task_id"] == "racer-old"

    # The quiet direction: a lane with nothing to offer states no empty hint.
    task["metadata"]["project_routing_manifest"] = {}
    quiet = json.loads(build_runtime_section(env, task).split("\n\n", 1)[1])
    assert "project_routing_manifest" not in quiet
    assert quiet["project_last_task_result"]["task_id"] == "racer-old"


def test_improvement_backlog_digest_is_actor_scoped(tmp_path):
    from ouroboros.context import build_llm_messages
    from ouroboros.memory import Memory

    class FakeEnv:
        def drive_path(self, p):
            return tmp_path / p

        def repo_path(self, p):
            return tmp_path / "repo" / p

        @property
        def repo_dir(self):
            return tmp_path / "repo"

        @property
        def drive_root(self):
            return tmp_path

    (tmp_path / "repo" / "prompts").mkdir(parents=True, exist_ok=True)
    (tmp_path / "repo" / "docs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "memory" / "knowledge").mkdir(parents=True, exist_ok=True)
    (tmp_path / "logs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "state").mkdir(parents=True, exist_ok=True)

    (tmp_path / "repo" / "prompts" / "SYSTEM.md").write_text("System prompt", encoding="utf-8")
    (tmp_path / "repo" / "BIBLE.md").write_text("Bible", encoding="utf-8")
    (tmp_path / "repo" / "README.md").write_text("README", encoding="utf-8")
    (tmp_path / "repo" / "docs" / "ARCHITECTURE.md").write_text('# Ouroboros v1.2.3', encoding="utf-8")
    (tmp_path / "repo" / "docs" / "DEVELOPMENT.md").write_text('# Dev', encoding="utf-8")
    (tmp_path / "repo" / "docs" / "CHECKLISTS.md").write_text('Checklist', encoding="utf-8")
    (tmp_path / "repo" / "VERSION").write_text("1.2.3", encoding="utf-8")
    (tmp_path / "repo" / "pyproject.toml").write_text('version = "1.2.3"', encoding="utf-8")
    (tmp_path / "state" / "state.json").write_text('{"spent_usd": 0}', encoding="utf-8")
    (tmp_path / "memory" / "identity.md").write_text("I am Ouroboros", encoding="utf-8")
    (tmp_path / "memory" / "scratchpad.md").write_text("scratchpad", encoding="utf-8")
    (tmp_path / "memory" / "knowledge" / "improvement-backlog.md").write_text(
        "# Improvement Backlog\n\n### ibl-1\n- status: open\n- created_at: 2026-04-14T09:00:00+00:00\n- source: execution_reflection\n- category: process\n- task_id: task-1\n- requires_plan_review: yes\n- fingerprint: fp-1\n- summary: Reduce recurring task friction around REVIEW_BLOCKED\n",
        encoding="utf-8",
    )

    ordinary = ({"id": "main", "type": "task", "_is_direct_chat": True},
                {"id": "project", "type": "task", "project_id": "p1"},
                {"id": "managed", "type": "task"},
                {"id": "child", "type": "task", "delegation_role": "subagent"})
    for task in ordinary:
        task["text"] = "hello"
        messages, _ = build_llm_messages(
            env=FakeEnv(), memory=Memory(drive_root=tmp_path), task=task,
        )
        assert "## Improvement Backlog" not in messages[0]["content"][-1]["text"]

    messages, _ = build_llm_messages(
        env=FakeEnv(), memory=Memory(drive_root=tmp_path),
        task={"id": "evolution", "type": "evolution", "text": "improve"})
    dynamic_text = messages[0]["content"][-1]["text"]
    assert "## Improvement Backlog" in dynamic_text
    assert "Reduce recurring task friction around REVIEW_BLOCKED" in dynamic_text
    # A deep self-review reads its own memory packet (deep_self_review), not this section.
    messages, _ = build_llm_messages(
        env=FakeEnv(), memory=Memory(drive_root=tmp_path),
        task={"id": "deep", "type": "deep_self_review", "text": "review"})
    assert "## Improvement Backlog" not in messages[0]["content"][-1]["text"]


class TestRuntimeEnvSection:
    """build_runtime_section: runtime_env carries presentation + platform, and
    the per-message owner_client fact renders beside it (is_desktop retired)."""

    def _make_env(self, tmp_path):
        class FakeEnv:
            repo_dir = tmp_path / "repo"
            drive_root = tmp_path

            def drive_path(self, p):
                return tmp_path / p

        (tmp_path / "state").mkdir(parents=True, exist_ok=True)
        (tmp_path / "state" / "state.json").write_text(
            '{"spent_usd": 0}', encoding="utf-8"
        )
        return FakeEnv()

    def test_runtime_env_presentation_absent_means_web(self, tmp_path, monkeypatch):
        from ouroboros.context import build_runtime_section

        monkeypatch.delenv("OUROBOROS_PRESENTATION", raising=False)
        env = self._make_env(tmp_path)
        section = build_runtime_section(env, {"id": "t1", "type": "task"})
        data = json.loads(section.split("## Runtime context\n\n", 1)[1])
        assert "runtime_env" in data
        assert "platform" in data["runtime_env"]
        assert isinstance(data["runtime_env"]["platform"], str)
        assert data["runtime_env"]["presentation"] == "web"
        # The dead is_desktop flag is retired; presentation replaced it.
        assert "is_desktop" not in data["runtime_env"]

    def test_runtime_env_presentation_from_launcher_export(self, tmp_path, monkeypatch):
        from ouroboros.context import build_runtime_section

        for value in ("desktop_window", "browser_fallback"):
            monkeypatch.setenv("OUROBOROS_PRESENTATION", value)
            env = self._make_env(tmp_path)
            section = build_runtime_section(env, {"id": "t2", "type": "task"})
            data = json.loads(section.split("## Runtime context\n\n", 1)[1])
            assert data["runtime_env"]["presentation"] == value

    def test_owner_client_rendered_from_metadata(self, tmp_path, monkeypatch):
        from ouroboros.context import build_runtime_section

        monkeypatch.delenv("OUROBOROS_PRESENTATION", raising=False)
        env = self._make_env(tmp_path)
        fact = {"pywebview": True, "ua": "TestShell/1.0", "viewport": {"w": 1200, "h": 800}}
        section = build_runtime_section(
            env, {"id": "t3", "type": "task", "metadata": {"client_surface": fact}}
        )
        data = json.loads(section.split("## Runtime context\n\n", 1)[1])
        assert data["owner_client"] == fact
        assert "SENT" in data["owner_client_note"]

    def test_owner_client_absent_is_a_gap_not_a_default(self, tmp_path, monkeypatch):
        from ouroboros.context import build_runtime_section

        env = self._make_env(tmp_path)
        section = build_runtime_section(env, {"id": "t4", "type": "task"})
        data = json.loads(section.split("## Runtime context\n\n", 1)[1])
        assert "owner_client" not in data
        assert "owner_client_note" not in data

    def test_ui_language_fact_names_the_tag_and_whether_it_was_chosen(self, tmp_path, monkeypatch):
        from ouroboros.context import build_runtime_section

        env = self._make_env(tmp_path)
        monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "")
        data = json.loads(build_runtime_section(env, {"id": "t5", "type": "task"}).split("## Runtime context\n\n", 1)[1])
        assert data["ui_language"] == {"tag": "en", "chosen": False}
        monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "ru")
        data = json.loads(build_runtime_section(env, {"id": "t6", "type": "task"}).split("## Runtime context\n\n", 1)[1])
        assert data["ui_language"] == {"tag": "ru", "chosen": True}

    def test_owner_client_channel_fact_stamped_by_external_admission(self, tmp_path):
        from ouroboros.context import build_runtime_section

        env = self._make_env(tmp_path)
        # /api/tasks and CLI STAMP the channel fact at admission; the renderer
        # reads only the producer-assembled fact.
        section = build_runtime_section(
            env, {"id": "t5", "type": "task", "metadata": {"client_surface": {"channel": "cli"}}}
        )
        data = json.loads(section.split("## Runtime context\n\n", 1)[1])
        assert data["owner_client"] == {"channel": "cli"}

    def test_owner_client_never_inferred_from_metadata_source(self, tmp_path):
        from ouroboros.context import build_runtime_section

        env = self._make_env(tmp_path)
        # metadata.source is OVERLOADED (scheduler writes scheduled_task /
        # skill_scheduled_task): the renderer must never dress it up as an
        # owner surface — no producer stamp, no fact (codex scope round 2 N1).
        for source in ("cli", "scheduled_task", "skill_scheduled_task", "web"):
            section = build_runtime_section(
                env, {"id": "t6", "type": "task", "metadata": {"source": source}}
            )
            data = json.loads(section.split("## Runtime context\n\n", 1)[1])
            assert "owner_client" not in data, f"source={source!r} must not render"
        # Internal producers use top-level task["source"], never rendered.
        section = build_runtime_section(
            env, {"id": "t7", "type": "task", "source": "promote_chat_to_task"}
        )
        data = json.loads(section.split("## Runtime context\n\n", 1)[1])
        assert "owner_client" not in data

    def test_the_block_is_compact_json_with_the_same_values(self, tmp_path):
        """No indentation or separator spaces (20.10.2026): the same values, about a fifth fewer tokens."""
        from ouroboros.context import build_runtime_section

        section = build_runtime_section(self._make_env(tmp_path), {"id": "t8", "type": "task"})
        body = section.split("## Runtime context\n\n", 1)[1]
        assert body == json.dumps(json.loads(body), ensure_ascii=False, separators=(",", ":"))


def _delegation_data_root(tmp_path, monkeypatch):
    root = tmp_path / "delegation_data_root"
    (root / "state").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("ouroboros.config.DATA_DIR", root)
    return root


def _delegation_fact(tmp_path, monkeypatch):
    env = _make_health_env(tmp_path)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    section = build_runtime_section(env, {"id": "task-1", "type": "task"})
    payload = json.loads(section.split("\n\n", 1)[1])
    return payload["capabilities"]


def test_delegation_fact_carries_historical_identities_and_profile_readers(tmp_path, monkeypatch):
    root = _delegation_data_root(tmp_path, monkeypatch)
    monkeypatch.setenv("OUROBOROS_SUBAGENT_HARNESS", "claudexor=opus-5:high")
    (root / "state" / "reviewer_slot_last_execution.json").write_text(json.dumps({
        "triad_1": {
            "ts": "2026-08-18T01:02:03+00:00",
            "surface": "triad",
            "status": "ok",
            "requested": {"profile_id": "requested-review-profile"},
            "effective": {
                "route": "agent_session:claudexor",
                "model": "opus-5",
                "profile_id": "applied-review-profile",
            },
        },
        "triad_2": {
            "ts": "2026-08-18T01:02:04+00:00",
            "surface": "triad",
            "status": "error",
            # B1 typed facts: a dated window carries reset_at, an undated one
            # only the code — both must surface independently.
            "failure_code": "subscription_window_exhausted",
            "reset_at": "2026-08-18T09:20:00+00:00",
        },
    }), encoding="utf-8")
    (root / "state" / "subagent_last_delegation.json").write_text(json.dumps({
        "ts": "2026-08-18T02:00:00+00:00",
        "route": "claudexor",
        "requested_model": "opus-5",
        "applied_model": "claude-opus-5",
        "requested_profile": "requested-delegate-profile",
        "applied_profile": "applied-delegate-profile",
        "selected_subagent_id": "builder",
        "run_id": "run-1",
    }), encoding="utf-8")

    capabilities = _delegation_fact(tmp_path, monkeypatch)
    delegation = capabilities["delegation"]

    assert "configured_route" not in delegation
    rows = {row["slot"]: row for row in delegation["reviewer_slots_last"]}
    assert rows["triad_1"] == {"slot": "triad_1", "outcome": "ok", "observed": "2026-08-18T01:02:03+00:00"}
    assert rows["triad_2"]["outcome"] == "error"
    (last,) = delegation["subagents_last_executions"]
    assert last["selected_subagent_id"] == "claudexor=opus-5" and last["run_id"] == "run-1"
    assert last["observed"] == "2026-08-18T02:00:00+00:00"
    assert "not live health" in delegation["note"]
    assert not any(key in json.dumps(delegation) for key in
                   ("requested_profile", "applied_profile", "failure_code", "reset_at"))
    # The exact readers retain the account and failure evidence instead of copying it inline.
    records = {}
    for reader in delegation["readers"]:
        assert reader["tool"] == "read_file" and reader["arguments"]["root"] == "runtime_data"
        path = reader["arguments"]["path"]
        records[path] = json.loads((root / path).read_text(encoding="utf-8"))
    reviews = records["state/reviewer_slot_last_execution.json"]
    assert reviews["triad_1"]["requested"]["profile_id"] == "requested-review-profile"
    assert reviews["triad_1"]["effective"]["profile_id"] == "applied-review-profile"
    assert reviews["triad_2"]["failure_code"] == "subscription_window_exhausted"
    assert reviews["triad_2"]["reset_at"] == "2026-08-18T09:20:00+00:00"
    saved = records["state/subagent_last_delegation.json"]
    assert saved["requested_profile"] == "requested-delegate-profile"
    assert saved["applied_profile"] == "applied-delegate-profile" and saved["applied_model"] == "claude-opus-5"


def test_delegation_fact_addresses_undated_window_code_without_inventing_reset(tmp_path, monkeypatch):
    root = _delegation_data_root(tmp_path, monkeypatch)
    monkeypatch.delenv("OUROBOROS_SUBAGENT_HARNESS", raising=False)
    (root / "state" / "reviewer_slot_last_execution.json").write_text(json.dumps({
        "scope": {
            "ts": "2026-08-18T03:00:00+00:00",
            "status": "error",
            "failure_code": "credential_pool_exhausted",
        },
    }), encoding="utf-8")

    delegation = _delegation_fact(tmp_path, monkeypatch)["delegation"]

    (row,) = delegation["reviewer_slots_last"]
    assert "failure_code" not in row and "reset_at" not in row
    assert row["outcome"] == "error"
    reader = delegation["readers"][0]
    stored = json.loads((root / reader["arguments"]["path"]).read_text(encoding="utf-8"))["scope"]
    assert stored["failure_code"] == "credential_pool_exhausted" and "reset_at" not in stored


def test_delegation_fact_absent_files_mean_absent_observations_not_health(tmp_path, monkeypatch):
    _delegation_data_root(tmp_path, monkeypatch)
    monkeypatch.delenv("OUROBOROS_SUBAGENT_HARNESS", raising=False)

    capabilities = _delegation_fact(tmp_path, monkeypatch)

    assert "delegation" not in capabilities


def test_delegation_fact_failure_never_drops_capability_digest(tmp_path, monkeypatch):
    _delegation_data_root(tmp_path, monkeypatch)

    def _boom():
        raise RuntimeError("reader exploded")

    monkeypatch.setattr(
        "ouroboros.reviewer_slot_config.reviewer_slot_last_executions", _boom)

    capabilities = _delegation_fact(tmp_path, monkeypatch)

    assert "delegation" not in capabilities
    # The surrounding digest survives intact.
    assert "allow_mutative_subagents" in capabilities
    assert "write_surfaces" in capabilities


def test_runtime_names_its_capture_instant_and_how_this_run_learns_the_time(tmp_path):
    """#1320: the runtime block is captured once; it says so instead of calling itself "now"."""
    env = _make_health_env(tmp_path)
    main = json.loads(build_runtime_section(env, {"id": "t1", "type": "task"}, captured_at="2027-01-15T12:00:00+00:00")
                      .split("\n\n", 1)[1])
    assert "utc_now" not in main and main["context_captured_at"] == "2027-01-15T12:00:00+00:00"
    assert "not the current time" in main["clock_note"] and "host clock line" in main["clock_note"]
    child = json.loads(build_runtime_section(env, {"id": "t2", "type": "task", "delegation_role": "subagent"})
                       .split("\n\n", 1)[1])
    assert "does not advance during this run" in child["clock_note"] and child["context_captured_at"]


def test_captured_recent_and_drive_sections_carry_one_capture_label(tmp_path, monkeypatch):
    """Recent*/Drive state are labelled with the core's single capture instant, below their headings,
    and are not refreshed: two projections of one core carry byte-identical labels."""
    from ouroboros import context as context_module
    from ouroboros.context import build_llm_messages
    from tests.test_cache_optimization import _make_env_and_memory

    monkeypatch.setattr(context_module, "utc_now_iso", lambda: "2027-01-15T12:00:00+00:00")
    env, memory = _make_env_and_memory(tmp_path)
    logs = memory.drive_root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "chat.jsonl").write_text(json.dumps({
        "ts": "2027-01-15T11:00:00+00:00", "direction": "in", "chat_id": 1, "text": "hello"}) + "\n",
        encoding="utf-8")
    messages, _info = build_llm_messages(env=env, memory=memory, task={
        "id": "t-labels", "type": "task", "text": "hi", "_is_direct_chat": True, "chat_id": 1, "metadata": {}})
    dynamic = messages[0]["content"][-1]["text"]
    label = "_Snapshot captured at 2027-01-15T12:00:00+00:00 when this context was built; not refreshed during this run._"
    assert "## Drive state\n" + label in dynamic
    # The chat row is the memory view's (the open conversation): no capture-labelled chat tail.
    assert "## Recent chat" not in dynamic and "] hello" in dynamic.split("## This room (Main [chat_id=1])", 1)[1]
    runtime = json.loads(dynamic.split("## Runtime context\n\n", 1)[1].split("\n\n## ", 1)[0])
    assert runtime["context_captured_at"] == "2027-01-15T12:00:00+00:00"
    headings = [line for line in dynamic.splitlines() if line.startswith(("## Recent ", "## Drive state"))]
    assert headings and all(dynamic.split(heading + "\n", 1)[1].startswith(label) for heading in headings)
    assert "## Runtime context\n" + label not in dynamic  # labels are for the captured snapshots only


class TestStorageFact:
    """The disk reaches the Runtime block as one compact fact (Commit 5 of the storage plan): free and
    total space every turn, in the Storage page's decimal GB with its read time, the last finished count
    with its growth once there is one, never a zero for what is unknown, and no threshold, tier or
    WARNING stands in for the mind's judgment."""

    def _env(self, tmp_path):
        class FakeEnv:
            repo_dir = tmp_path / "repo"
            drive_root = tmp_path

            def drive_path(self, p):
                return tmp_path / p

        (tmp_path / "state").mkdir(parents=True, exist_ok=True)
        (tmp_path / "state" / "state.json").write_text('{"spent_usd": 0}', encoding="utf-8")
        return FakeEnv()

    def _runtime(self, env):
        from ouroboros.context import build_runtime_section

        section = build_runtime_section(env, {"id": "t1", "type": "task"})
        return section, json.loads(section.split("## Runtime context\n\n", 1)[1])

    def test_free_space_every_turn_then_the_count_with_growth_once_counted(self, tmp_path, monkeypatch):
        from types import SimpleNamespace

        from ouroboros import storage

        env = self._env(tmp_path)
        _section, data = self._runtime(env)
        disk = data["storage"]
        assert set(disk) == {"free_bytes", "free_gb", "volume_total_bytes", "volume_total_gb", "disk_read_at"}, \
            "no count yet: the disk alone, never a zero count"
        assert disk["free_gb"] == round(disk["free_bytes"] / 1e9, 1) and disk["volume_total_gb"] == round(
            disk["volume_total_bytes"] / 1e9, 1), "the decimal GB the Storage page prints (storage_format.js)"
        assert disk["disk_read_at"] == data["context_captured_at"], "read in the build the section is dated by"

        (tmp_path / "observability").mkdir()
        (tmp_path / "observability" / "a.bin").write_bytes(b"x" * 4096)
        table = [{"id": "model_calls", "group": "records", "roots": [(str(tmp_path), ("observability",))]}]
        first = storage.measure(tmp_path, places=table, sleep=lambda _s: None)
        storage.save_count(tmp_path, first)
        section, data = self._runtime(env)
        fact = data["storage"]
        assert set(fact) - {"previous_free"} == {"counted_at", "bytes", "unreadable", "basis", "previous_at", "growth_bytes", "free_bytes",
                             "free_gb", "volume_total_bytes", "volume_total_gb", "disk_read_at"}
        assert fact.pop("previous_free") == {"free_bytes": first["volume"]["free_bytes"],
                                              "observed_at": first["volume"]["observed_at"]}
        assert fact["counted_at"] == first["finished_at"] and fact["bytes"] == first["bytes"] > 0
        assert fact["unreadable"] == 0 and "growth_flag" not in fact
        assert fact["previous_at"] is None and fact["growth_bytes"] is None
        assert isinstance(fact["free_bytes"], int) and isinstance(fact["volume_total_bytes"], int)
        for word in ("WARNING", "threshold", "tier", "HOT STORE"):
            assert word not in section

        (tmp_path / "observability" / "b.bin").write_bytes(b"y" * 8192)
        second = storage.measure(tmp_path, places=table, sleep=lambda _s: None)
        storage.save_count(tmp_path, second)
        _section, data = self._runtime(env)
        assert data["storage"]["previous_at"] == first["finished_at"]
        assert data["storage"]["growth_bytes"] == second["bytes"] - first["bytes"] > 0

        # A helper reads the installation's count; changing free space never needs another count.
        child_env = self._env(tmp_path / "child")
        child_env.budget_drive_root = tmp_path
        monkeypatch.setattr("shutil.disk_usage", lambda path: SimpleNamespace(free=123, total=1000))
        _section, child_data = self._runtime(child_env)
        assert child_data["storage"]["bytes"] == second["bytes"]
        assert child_data["storage"]["free_bytes"] == 123

        def unavailable(_path):
            raise OSError("volume not available")

        monkeypatch.setattr("shutil.disk_usage", unavailable)
        _section, child_data = self._runtime(child_env)
        assert child_data["storage"]["bytes"] == second["bytes"]
        for key in ("free_bytes", "free_gb", "volume_total_bytes", "volume_total_gb", "disk_read_at"):
            assert key not in child_data["storage"], f"an unreadable disk is absent, never zero: {key}"

    def test_an_unreadable_saved_count_is_no_count(self, tmp_path):
        from ouroboros import storage

        env = self._env(tmp_path)
        (tmp_path / storage.MEASUREMENT_FILE).write_bytes(b"not json")
        _section, data = self._runtime(env)
        assert set(data["storage"]) == {"free_bytes", "free_gb", "volume_total_bytes", "volume_total_gb", "disk_read_at"}, \
            "an unreadable count is no count fact; the disk is still read"

    @pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs a folder this user cannot list")
    def test_unreadable_items_qualify_the_headline_and_the_growth(self, tmp_path):
        """A count that could not read everything reaches the mind with its unreadable total, and
        a growth against a count that had unreadable items carries the same flag the gauge shows."""
        import stat

        from ouroboros import storage

        env = self._env(tmp_path)
        calls = tmp_path / "observability" / "calls"
        calls.mkdir(parents=True)
        (calls / "record.json").write_bytes(b"r" * 4096)
        table = [{"id": "model_calls", "group": "records", "roots": [(str(tmp_path), ("observability",))]}]
        first = storage.measure(tmp_path, places=table, sleep=lambda _s: None)
        storage.save_count(tmp_path, first)
        calls.chmod(0)
        try:
            second = storage.measure(tmp_path, places=table, sleep=lambda _s: None)
            storage.save_count(tmp_path, second)
            _section, data = self._runtime(env)
        finally:
            calls.chmod(stat.S_IRWXU)
        fact = data["storage"]
        assert second["unreadable"] == 1 and fact["unreadable"] == 1 and fact["bytes"] == second["bytes"]
        assert fact["growth_bytes"] == second["bytes"] - first["bytes"] < 0 and fact["growth_flag"] == "unreadable"

    def test_a_malformed_previous_is_no_growth_and_never_breaks_the_section(self, tmp_path):
        from ouroboros import storage
        from ouroboros.utils import atomic_write_json

        env = self._env(tmp_path)
        (tmp_path / "observability").mkdir()
        (tmp_path / "observability" / "a.bin").write_bytes(b"x" * 4096)
        table = [{"id": "model_calls", "group": "records", "roots": [(str(tmp_path), ("observability",))]}]
        latest = storage.measure(tmp_path, places=table, sleep=lambda _s: None)
        atomic_write_json(tmp_path / storage.MEASUREMENT_FILE, {"_schema_version": storage.SCHEMA_VERSION, "latest": latest, "previous": {}})
        section, data = self._runtime(env)
        assert "## Runtime context" in section
        assert data["storage"]["bytes"] == latest["bytes"] and data["storage"]["previous_at"] is None
        assert data["storage"]["growth_bytes"] is None


class TestVitalsFact:
    """The body's own dated facts reach the Runtime block beside ``storage``: the last owner turns from
    the serving process's receipt ring, stall onsets without an observed end, the last busy minute as
    sums/counts/maxima, the runtime, the retained update, the boot row, one reader and a note. Every
    absent source omits its key; nothing here is a verdict or a percentage."""

    def _env(self, tmp_path, monkeypatch):
        from collections import deque

        from supervisor import active_activity

        class FakeEnv:
            repo_dir = tmp_path / "repo"
            drive_root = tmp_path

            def drive_path(self, p):
                return tmp_path / p

        (tmp_path / "state").mkdir(parents=True, exist_ok=True)
        (tmp_path / "state" / "state.json").write_text('{"spent_usd": 0}', encoding="utf-8")
        monkeypatch.setattr(active_activity, "_DIRECT_TURNS", deque(maxlen=active_activity.DIRECT_TURNS_KEPT))
        monkeypatch.setattr("ouroboros.context_runtime_facts._JOURNAL_MODES", {})
        monkeypatch.delenv("OUROBOROS_IN_WORKER", raising=False)
        return FakeEnv()

    def _runtime(self, env, task=None):
        section = build_runtime_section(env, task or {"id": "t1", "type": "task", "_is_direct_chat": True},
                                        captured_at="2026-10-25T20:00:00+00:00")
        return section, json.loads(section.split("## Runtime context\n\n", 1)[1])

    @staticmethod
    def _journal(tmp_path, rows):
        path = tmp_path / "logs" / "supervisor.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_a_main_direct_turn_reads_its_bodys_dated_facts(self, tmp_path, monkeypatch):
        from supervisor.active_activity import record_direct_turn

        env = self._env(tmp_path, monkeypatch)
        self._journal(tmp_path, [
            {"ts": "2026-10-25T18:00:00+00:00", "type": "boot", "branch": "ouroboros", "sha": "abcdef1234567890"},
            {"ts": "2026-10-25T19:00:00+00:00", "type": "direct_turn_stall", "execution_id": "turn_a", "task_id": "t0",
             "phase": "context_building", "stood_sec": 30.0},
            {"ts": "2026-10-25T19:01:00+00:00", "type": "direct_turn_stall_end", "execution_id": "turn_a", "task_id": "t0",
             "phase": "context_building", "then": "context_built", "stood_sec": 61.0, "samples": 4,
             "top_frames": [{"frame": "ouroboros/memory_view.py:_live_rooms", "samples": 4}]},
            {"ts": "2026-10-25T19:30:00+00:00", "type": "host_duty_stall", "duty": "custody", "running_sec": 120.0},
            {"ts": "2026-10-25T19:40:00+00:00", "type": "direct_turn_stall", "execution_id": "turn_b", "task_id": "t9",
             "phase": "started", "stood_sec": 15.0},
            {"ts": "2026-10-25T19:59:00+00:00", "type": "supervisor_load", "window_sec": 60.0, "max_event_lag_sec": 0.4,
             "handlers": {"llm_usage": {"count": 3, "total_sec": 0.1, "max_sec": 0.05}},
             "store_locks": {"dialog": {"write": {"count": 12, "total_sec": 0.42, "max_sec": 0.2,
                                                   "max_site": "supervisor.message_bus:send:10"}}},
             "queue_lock": {"count": 5, "hold_total_sec": 0.3, "hold_max_sec": 0.2, "hold_max_site": "supervisor.queue:assign:10"}},
        ])
        monkeypatch.setattr("supervisor.state.append_jsonl", lambda path, row, *a, **k: True)
        monkeypatch.setattr("supervisor.active_activity.utc_now_iso", lambda: "2026-10-25T19:55:00+00:00")  # the receipt's stamp
        record_direct_turn({"type": "direct_turn", "execution_id": "turn_a", "chat_id": 1, "task_id": "t0",
                            "accepted_at": "2026-10-25T18:59:00+00:00", "owner_wait_sec": 91.2, "wait_before_entry_sec": 0.8,
                            "handler_wait_sec": 90.4, "phases": {"accepted": 0.1, "context_building": 61.0},
                            "slowest_phase": "context_building", "slowest_phase_sec": 61.0, "dispatch": "observed_send",
                            "meter": {"current.read": 2, "current.read.sec": 0.01, "current.read.max_sec": 0.008,
                                      "chronicle.locked": 7}, "census": {"direct_turns_at_entry": 0}})
        section, data = self._runtime(env)
        vitals = data["vitals"]
        # The fact's instant is the capture instant printed beside it: not written twice.
        assert "observed_at" not in vitals and data["context_captured_at"] == "2026-10-25T20:00:00+00:00"
        from ouroboros.context_runtime_facts import vitals_fact

        stale = vitals_fact(tmp_path, observed_at="2026-10-25T19:00:00+00:00", captured_at="2026-10-25T20:00:00+00:00")
        assert stale["observed_at"] == "2026-10-25T19:00:00+00:00"  # a snapshot older than the capture names its time
        assert all(isinstance(value, str) for key, value in vitals.items()
                   if key not in ("owner_turns", "stalls, no end in window"))
        assert vitals["owner_turns"] == [
            "19:55 chat 1 waited 91.2 s, slowest context_building 61.0 s; txns current 2r · chronicle 7 locked; top memory_view.py:_live_rooms"]
        turn = vitals["owner_turns"][0]
        assert "observed_send" not in turn and "not written" not in turn  # a seen send is the default basis
        assert vitals["stalls, no end in window"] == ["duty custody since 19:30", "turn t9 started since 19:40"]
        assert vitals["busy_minute"] == "19:59: lag ≤0.4 s; holds dialog w12/0.4 s (message_bus:send:10); queue 5/0.3 s"
        assert vitals["runtime"].startswith("python ") and ", sqlite " in vitals["runtime"]
        assert vitals["boot"] == "18:00 ouroboros@abcdef123456"
        assert vitals["note"] == ("No verdict here, the weighing is mine; clocks UTC; "
                                  "rows: query_data(kind='supervisor_log', op='jsonl', plane='canonical')")
        assert "last_update" not in vitals
        for word in ("WARNING", "CRITICAL", "% busy", "current\"", "threshold"):
            assert word not in json.dumps(vitals), word
        assert "## Supervisor" not in section

    def test_program_facts_in_real_context_use_only_the_saved_observation_and_date_both_reads(self, tmp_path, monkeypatch):
        from ouroboros.harness_program_facts import record_inventory
        from ouroboros.context_runtime_facts import vitals_line
        from tests.test_harness_program_facts import inventory

        env = self._env(tmp_path, monkeypatch)
        record_inventory(inventory(), root=tmp_path)
        # The pre-existing repository fact runs git twice. Isolate that unrelated
        # owner; the real vitals/context path below must acquire nothing itself.
        monkeypatch.setattr("ouroboros.context.get_git_info", lambda *_: ("branch", "sha"))
        called = []

        def forbidden(*_a, **_k):
            called.append("forbidden acquisition")
            raise RuntimeError("context must read local evidence only")

        for target in ("subprocess.Popen", "os.system", "socket.socket", "socket.create_connection",
                       "httpx.Client.send", "threading.Thread.start",
                       "ouroboros.claudexor_daemon.ensure_owned_gateway", "ouroboros.claudexor_daemon.read_owned_gateway"):
            monkeypatch.setattr(target, forbidden)
        lines = []
        for day in ("2026-11-10", "2026-12-12"):
            record_inventory(inventory(day), root=tmp_path)
            section = build_runtime_section(env, {"id": day, "type": "task", "_is_direct_chat": True},
                                            captured_at=day + "T14:00:00+00:00")
            data = json.loads(section.split("## Runtime context\n\n", 1)[1])
            line = data["vitals"]["vendor_programs"]
            assert line in vitals_line(data["vitals"])
            lines.append(line)
        assert lines[0] == "Harness programs (observed 2026-11-10; newest read 2026-11-10): future-program 2.1.319 (2.1.321 available)."
        assert lines[1] == lines[0].replace("observed 2026-11-10", "observed 2026-12-12")
        assert not called

    def test_absent_sources_omit_their_keys_and_a_pooled_worker_reads_the_journals_receipts(self, tmp_path, monkeypatch):
        env = self._env(tmp_path, monkeypatch)
        _section, data = self._runtime(env)
        vitals = data["vitals"]
        assert set(vitals) <= {"owner_turns_note", "runtime", "wal_gate", "note", "engine_pool", "vendor_programs"}
        assert {"owner_turns_note", "runtime", "note", "engine_pool", "vendor_programs"} <= set(vitals)
        assert vitals["vendor_programs"] == "Harness programs: not observed."
        assert "engine" in vitals["engine_pool"]  # the one key that stays: it names the sources it could not read
        assert vitals["owner_turns_note"] == "none since this process started"
        monkeypatch.setenv("OUROBOROS_IN_WORKER", "1")  # a deep self-review's pooled worker: no ring of its own
        _section, data = self._runtime(env)
        assert data["vitals"]["owner_turns_note"] == "none in the journal's tail" and "owner_turns" not in data["vitals"]
        resumed = {"resumed": "exact_pause", "origin_accepted_at": "2026-10-24T14:00:00+00:00", "handler_wait_sec": 33.9}
        self._journal(tmp_path, [{"ts": f"2026-10-25T19:5{n}:00+00:00", "type": "direct_turn", "execution_id": f"turn_{n}",
                                  "chat_id": 1, **(resumed if n == 2 else {"owner_wait_sec": float(n)}),
                                  "dispatch": "observed_send"} for n in range(3)])
        _section, data = self._runtime(env)
        assert data["vitals"]["owner_turns"] == ["19:51 chat 1 waited 1.0 s",
                                                 "19:52 chat 1 resumed (exact_pause) 33.9 s from its own entry, its message accepted 10-24 14:00"]
        assert "owner_turns_note" not in data["vitals"]

    def test_the_journal_per_store_and_the_wal_gate_only_for_a_rollback_store(self, tmp_path, monkeypatch):
        from ouroboros import context_runtime_facts
        from ouroboros.task_results import write_task_result

        env = self._env(tmp_path, monkeypatch)
        write_task_result(tmp_path, "seed", "running")  # a present store, in this test runtime's journal mode
        _section, data = self._runtime(env)
        vitals = data["vitals"]
        journal = vitals["runtime"].split(", journal ", 1)[1]
        assert "current=wal" in journal or "current=rollback" in journal
        assert ("wal_gate" in vitals) == ("=rollback" in journal)
        if "wal_gate" in vitals:
            assert vitals["wal_gate"] == context_runtime_facts.WAL_GATE and "reinstall" not in vitals["wal_gate"]

    def test_the_engine_off_this_versions_pin_reaches_a_fresh_process_without_an_engine_call(self, tmp_path, monkeypatch):
        """Item 28b/28d: the build recorded as having served this data (``claudexor_served_engine``) above this
        version's pin, and this pin's standing start refusal on that data, are runtime facts every process's mind
        reads, a fresh carrier that never handshook the engine included (DESIGN: a host fact goes to its carrier; the
        mind decides whether and how to tell its owner); preparing the turn asks the engine nothing. A later start or
        attach ends a refusal's episode, so a historical refusal never shadows the record."""
        from types import SimpleNamespace

        from ouroboros import claudexor_daemon, claudexor_runtime, engine_pin_policy
        from ouroboros.claudexor_served_engine import SERVED_ENGINE_FILE
        from ouroboros.context_runtime_facts import vitals_line
        from ouroboros.gateways.claudexor import ClaudexorGateway

        def no_call(*_a, **_k):
            raise AssertionError("preparing a turn never calls the engine nor asks this process's daemon manager")

        for name in ("read_owned_gateway", "ensure_owned_gateway", "get_owned_daemon"):
            monkeypatch.setattr(claudexor_daemon, name, no_call)
        monkeypatch.setattr(claudexor_daemon.OwnedClaudexorDaemon, "_classify_liveness", no_call)
        monkeypatch.setattr(ClaudexorGateway, "handshake", no_call)
        home = tmp_path / "claudexor"
        descriptor = home / "daemon" / "control-api.json"
        monkeypatch.setattr(claudexor_daemon, "owned_config_dir", lambda: home)
        monkeypatch.setattr(claudexor_daemon, "owned_descriptor_path", lambda: descriptor)
        pin = SimpleNamespace(version="6.6.3", build_sha="c" * 40, protocol_major=3)
        monkeypatch.setattr(claudexor_runtime, "get_runtime_manager", lambda: SimpleNamespace(pin=pin))
        monkeypatch.setattr(engine_pin_policy, "main_on_owned_engine", lambda: False)
        env = self._env(tmp_path, monkeypatch)
        assert "engine_pin" not in self._runtime(env)[1]["vitals"], "no record and no refusal: nothing to say"

        def served(version, major=3):
            home.mkdir(parents=True, exist_ok=True)
            (home / SERVED_ENGINE_FILE).write_text(json.dumps({
                "schema_version": 1, "version": version, "build_sha": "d" * 40, "protocol_major": major,
                "recorded_at": "2026-12-08T01:00:00+00:00"}), encoding="utf-8")

        served("6.6.4")
        vitals = self._runtime(env)[1]["vitals"]
        line = vitals["engine_pin"]
        assert line.startswith("Claudexor 6.6.4 served this computer's engine data (recorded 2026-12-08T01:00:00+00:00). "
                               "This version pins the older 6.6.3; a restart keeps 6.6.4 serving while it runs.")
        assert "an Ouroboros crash does not stop it" in line and "a version that pins 6.6.4 or newer" in line
        assert "Main runs on another route and keeps answering." in line and line in vitals_line(vitals)
        assert "is serving now" not in line, "the record says what served this data, never that it serves now"
        for version, major in (("6.6.3", 3), ("6.6.2", 3), ("6.6.4", 4)):  # the pin itself, older, another protocol
            served(version, major)
            assert "engine_pin" not in self._runtime(env)[1]["vitals"]
        served("6.6.4")
        # This pin's start refused on that data: the trap sprung, read from the start-failure facts.
        refused = {"ts": "2026-12-08T02:00:00+00:00", "at": "2026-12-08T02:00:00+00:00",
                   "type": "claudexor_daemon_start_failed", "classification": "engine_floor", "pin_version": "6.6.3",
                   "pin_build": "c" * 40, "latched": True, "descriptor_written": False, "descriptor": None}
        self._journal(tmp_path, [refused])
        line = self._runtime(env)[1]["vitals"]["engine_pin"]
        assert line.startswith("Claudexor 6.6.3, which this version pins, could not open its data: a newer Claudexor "
                               "already used it. Nothing runs on this engine until an update")
        assert "Main runs on another route" in line and line.endswith("(start refused, observed 2026-12-08T02:00:00+00:00)")
        # A later live attach ends that episode (its matched release): the refusal is history, the record speaks.
        self._journal(tmp_path, [refused, {"ts": "2026-12-08T02:05:00+00:00", "type": "claudexor_daemon_start_latch_cleared",
                                           "cleared_by": "live_daemon_attached", "classification": "engine_floor",
                                           "pin_version": "6.6.3", "pin_build": "c" * 40,
                                           "failed_at": "2026-12-08T02:00:00+00:00"}])
        assert self._runtime(env)[1]["vitals"]["engine_pin"].startswith("Claudexor 6.6.4 served this computer's engine data")
        # So does a start that published control since, in any process or generation (the sweep's retry is no end).
        self._journal(tmp_path, [refused, {"ts": "2026-12-08T02:10:00+00:00", "type": "claudexor_daemon_start_latch_cleared",
                                           "cleared_by": "supervisor_sweep", "classification": "engine_floor",
                                           "pin_version": "6.6.3", "pin_build": "c" * 40,
                                           "failed_at": "2026-12-08T02:00:00+00:00"}])
        assert self._runtime(env)[1]["vitals"]["engine_pin"].startswith("Claudexor 6.6.3, which this version pins")
        descriptor.parent.mkdir(parents=True)
        descriptor.write_text("{}", encoding="utf-8")
        assert self._runtime(env)[1]["vitals"]["engine_pin"].startswith("Claudexor 6.6.4 served this computer's engine data")
        descriptor.unlink()
        for row in ({"classification": "heap_exhausted"}, {"pin_version": "6.6.2"}):  # another class; an earlier pin's
            self._journal(tmp_path, [{**refused, **row}])
            assert self._runtime(env)[1]["vitals"]["engine_pin"].startswith("Claudexor 6.6.4 served")

    def test_an_unreadable_journal_or_a_failing_source_never_breaks_the_section(self, tmp_path, monkeypatch):
        env = self._env(tmp_path, monkeypatch)
        (tmp_path / "logs").mkdir()
        (tmp_path / "logs" / "supervisor.jsonl").write_bytes(b"\xff{not json\n")
        _section, data = self._runtime(env)
        assert "boot" not in data["vitals"] and "stalls" not in data["vitals"]

        def broken(*_a, **_k):
            raise RuntimeError("ring unavailable")

        monkeypatch.setattr("supervisor.active_activity.direct_turns", broken)
        section, data = self._runtime(env)
        assert "vitals" not in data and '"context_captured_at"' in section

    def test_vitals_line_renders_the_same_facts_in_one_line(self):
        from ouroboros.context_runtime_facts import vitals_line

        assert vitals_line(None) == ""
        line = vitals_line({"observed_at": "T", "owner_turns": ["turn one", "turn two"],
                            "stalls, no end in window": ["a stall"], "busy_minute": "M: lag",
                            "runtime": "python 3.10.22, sqlite 3.51.3", "wal_gate": "",
                            "last_update": "applied abc: first request before B → after A", "boot": "B o@s", "note": "n"})
        assert line == ("body as of T; owner turns turn one | turn two; stalls, no end in window a stall; "
                        "busy minute M: lag; runtime python 3.10.22, sqlite 3.51.3; "
                        "last update applied abc: first request before B → after A; boot B o@s")
        assert vitals_line({"runtime": "r", "note": "n"}) == "body; runtime r"  # the capture instant stands beside it


@pytest.mark.skipif(os.name == "nt", reason="kept-service custody is read by the POSIX launch census")
def test_runtime_names_the_kept_services_custody_reads_now(tmp_path, monkeypatch):
    """Every focus sees what tasks left running now, with the launch id a stop names; none: no key at all."""
    from tests._launch_stop_shared import _ledgered_service, _settle, write_scripts

    env = _make_health_env(tmp_path)
    task = {"id": "task-1", "type": "task"}
    assert "kept_services" not in json.loads(build_runtime_section(env, task).split("\n\n", 1)[1])
    leader, (_port, pid, birth) = _ledgered_service(tmp_path, write_scripts(tmp_path), "preview",
                                                    owner_task="producer", drive=tmp_path)
    try:
        fact = json.loads(build_runtime_section(env, task).split("\n\n", 1)[1])["kept_services"]
        (service,) = fact["services"]
        assert service["name"] == "preview" and service["task_id"] == "producer" and service["state"] == "running"
        assert service["launch_id"].startswith("launch-") and "stop_service(service_id=" in fact["stop"]
        assert "incomplete" not in fact
    finally:
        _settle(leader, identities=[(pid, birth)])


# --- setup: how this install began and whether my human and I have met (context_first_hour.setup_fact) ---

def _born(root, **state):
    """A data root whose first state its first boot minted. An owner Reset's new state is read only after a Reset that
    really ran: tests/test_settings_policy_browser.py
    ``test_reset_from_about_shows_the_successors_completed_receipt_in_the_same_tab``."""
    from supervisor import state_initialization as witness

    identity = witness.initialization_decision(root)["initialization_id"]
    (root / "state" / "state.json").write_text(json.dumps({"initialization_id": identity, **state}), encoding="utf-8")
    assert witness.complete(root, identity, adopted=False)


def _said(root, *rows, chat_id=1, kind=None):
    from ouroboros import dialogue_store

    for stamp, direction in rows:
        dialogue_store.append(root, "chat", {"ts": f"2026-11-21T{stamp}:00.000000+00:00", "direction": direction,
                                             "chat_id": chat_id, "text": direction, **({"type": kind} if kind else {})})


@pytest.mark.parametrize("shape", ["first_boot", "talked", "unread_binding"])
def test_setup_tells_a_fresh_install_from_a_reset_a_bound_one_that_talked_and_an_unreadable_binding(tmp_path, shape):
    """Facts only, every line from its own source: a fresh first boot with an empty binding and no messages, a bound
    install where my message followed my human's first one, and a binding that cannot be read, kept apart from a known
    empty slot; none of them says what a Reset deletes. A Reset's new state (what a Reset deletes, never history), with
    nothing bound and no word of my human after the earlier profile's binding and words, is read after a Reset that
    really ran: tests/test_settings_policy_browser.py
    ``test_reset_from_about_shows_the_successors_completed_receipt_in_the_same_tab``."""
    from ouroboros.context_first_hour import setup_fact

    (tmp_path / "state").mkdir()
    (tmp_path / "settings.json").write_text(json.dumps({"OUROBOROS_ONBOARDING_COMPLETED_AT": "2026-11-21T09:58:12.000000+00:00"}),
                                            encoding="utf-8")
    bound = {"talked": 1, "unread_binding": 1}.get(shape)
    _born(tmp_path, owner_id=bound, owner_chat_id=bound,
          bg_consciousness_enabled=shape != "talked",
          **({"_recovery": {"unconfirmed": ["owner_chat_id"]}} if shape == "unread_binding" else {}))
    if shape == "talked":
        _said(tmp_path, ("10:00", "in"), ("10:01", "system"), ("10:02", "out"))
    elif shape == "unread_binding":
        _said(tmp_path, ("10:00", "in"))
    fact = setup_fact(tmp_path)
    assert fact["finished_at"] == "2026-11-21 09:58 UTC"
    assert fact["state"].startswith("first_boot: the first state of this data root, born")
    assert "a Reset deletes memory, chats" not in fact["state"]
    assert fact["owner_chat"] == {"talked": "Main (chat 1)",
                                  "unread_binding": "unknown: the owner chat binding is not confirmed",
                                  }.get(shape, "none bound yet: no owner message has bound one")
    assert fact["consciousness"] == ("off" if shape == "talked" else "on")
    assert fact["exchange"] == {
        "talked": "my human and I have both written",
        "unread_binding": "my human has written to me; I have not written to them yet",
    }.get(shape, "my human and I have not written to each other yet")
    assert "starter_skills" not in fact and "startup_problems" not in fact  # never ran here, nothing recorded


def test_setup_names_what_setup_left_running_and_a_first_message_of_mine_before_theirs(tmp_path):
    """The starter installer's counts and the newest startup verification's problems join only once recorded; a wake
    that spoke before my human wrote is my first message there, not a reply; an unreadable source says unknown."""
    from ouroboros.context_first_hour import setup_fact

    (tmp_path / "state").mkdir()
    (tmp_path / "logs").mkdir()
    _born(tmp_path, owner_id=None, owner_chat_id=None, bg_consciousness_enabled=True)
    _said(tmp_path, ("10:05", "out"))
    (tmp_path / "state" / "skill_starter.json").write_text(json.dumps({"state": "pending", "requested": ["a", "b", "c"],
        "results": {"a": {"status": "installed"}, "b": {"status": "failed"}, "c": {"status": "pending"}}}), encoding="utf-8")
    verification = {"type": "startup_verification", "ts": "2026-11-21T09:59:00.000000+00:00", "issues_count": 2,
                    "checks": {"model": {"configured": "(not set)"}, "version_sync": {"status": "warning"},
                               "budget": {"status": "skipped"}, "identity": {"exists": True, "non_empty": True}}}
    (tmp_path / "logs" / "events.jsonl").write_text(json.dumps(verification) + "\n", encoding="utf-8")
    fact = setup_fact(tmp_path)
    assert fact["exchange"] == "I have written to my human; they have not written to me yet"
    assert fact["starter_skills"] == "waiting to retry: 3 chosen; 1 installed, 1 pending, 1 failed (state/skill_starter.json)"
    assert fact["startup_problems"] == ("2026-11-21 09:59 UTC, 2 issues: model not set, version_sync warning "
                                        "(its startup_verification row in logs/events.jsonl)")
    assert fact["finished_at"] == "none recorded"  # no setup ran here (Colab, headless, a preset)
    clean = {**verification, "issues_count": 0, "checks": {"version_sync": {"status": "ok"}}}
    (tmp_path / "logs" / "events.jsonl").write_text(json.dumps(clean) + "\n", encoding="utf-8")
    (tmp_path / "state" / "skill_starter.json").write_text(json.dumps({"state": "upgrade"}), encoding="utf-8")
    (tmp_path / "settings.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "state" / "state.initialized.json").write_text("{not json", encoding="utf-8")
    fact = setup_fact(tmp_path)
    assert "startup_problems" not in fact and "starter_skills" not in fact  # a clean check; an install older than it
    assert fact["finished_at"] == "unknown: the settings document cannot be read"
    assert fact["state"] == "unknown: the initialization record is invalid"
    assert fact["owner_chat"].startswith("unknown: runtime state unavailable") and fact["consciousness"] == "unknown"


def test_the_exchange_counts_only_the_words_of_my_human_and_mine_in_rooms_they_read(tmp_path):
    """One statement of two indexed existence probes (``dialogue_store.owner_exchange``): host rows, the hidden
    partition and correspondents' place rooms are no exchange; an untyped answer or a typed message of mine to my human
    is one; a store that cannot be read is unknown, never no."""
    from ouroboros import dialogue_store
    from ouroboros.context_first_hour import setup_fact
    from ouroboros.places import conversation_chat_id
    from ouroboros.store import StoreLost

    (tmp_path / "state").mkdir()
    assert dialogue_store.owner_exchange(tmp_path) == (False, False)  # no store at all: nothing was written
    _said(tmp_path, ("10:00", "system"), ("10:01", "out"), kind="task_summary")  # host rows in Main
    _said(tmp_path, ("10:02", "out"), ("10:03", "in"), chat_id=0)  # the hidden partition
    _said(tmp_path, ("10:04", "out"), ("10:05", "in"), chat_id=conversation_chat_id("slack:c1"))  # a place's room
    assert dialogue_store.owner_exchange(tmp_path) == (False, False)
    _said(tmp_path, ("10:06", "out"), chat_id=1000 + 7, kind="proactive_message")  # a message of mine, in a Project room
    assert dialogue_store.owner_exchange(tmp_path) == (False, True)
    _said(tmp_path, ("10:07", "in"))
    assert dialogue_store.owner_exchange(tmp_path) == (True, True)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(dialogue_store, "owner_exchange", lambda root: (_ for _ in ()).throw(StoreLost("torn page")))
        assert setup_fact(tmp_path)["exchange"] == "unknown: the dialogue could not be read (StoreLost)"
    # Known both ways, the answer sticks: the store is not asked again (no walk of Main's history per context).
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(dialogue_store, "transaction", lambda *a, **k: pytest.fail("asked again after both wrote"))
        assert dialogue_store.owner_exchange(tmp_path) == (True, True)


@pytest.mark.parametrize("kind", ["document", "photo", "video", "links", "card", "model_narration"])
def test_what_the_message_bus_delivers_for_me_and_my_spoken_words_in_a_call_are_messages_of_mine(tmp_path, kind):
    """A first message of mine may be a file with my caption, a links card or what I said in a live call: each is a
    message of mine to my human; what the call heard (System) is not, nor a file in the hidden partition."""
    from ouroboros import dialogue_store

    (tmp_path / "state").mkdir()
    _said(tmp_path, ("10:00", "out"), kind="call_heard")
    _said(tmp_path, ("10:01", "out"), chat_id=0, kind=kind)
    assert dialogue_store.owner_exchange(tmp_path) == (False, False)
    _said(tmp_path, ("10:02", "out"), kind=kind)
    assert dialogue_store.owner_exchange(tmp_path) == (False, True)


def test_a_living_card_i_show_my_human_is_a_message_of_mine(tmp_path, monkeypatch):
    """``show_card`` may be my first message: the supervisor's real delivery of its card into Main is a message of mine
    to my human; the same delivery into the hidden partition is not."""
    from types import SimpleNamespace

    from ouroboros import dialogue_store
    from ouroboros.card_store import write_card
    from supervisor import card_delivery, message_bus, state

    (tmp_path / "state").mkdir()
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(state, "load_state", lambda: {"owner_id": 1})
    monkeypatch.setattr(card_delivery, "publish_event", lambda *a, **k: None)
    frames = []
    bridge = SimpleNamespace(broadcast=frames.append, chat_transport=lambda chat: {})
    for chat_id, expected in ((0, (False, False)), (1, (False, True))):
        record = write_card(tmp_path, chat_id=chat_id, task_id="first-task", title="Your setup",
                            fallback_text="I can help connect the repository.", kind="components", body={"components": []})
        assert card_delivery.send_card(bridge, record, chat_id, task_id="first-task", interactive=False) == (True, "ok")
        assert frames[-1]["role"] == "assistant" and frames[-1]["row_address"]
        assert dialogue_store.owner_exchange(tmp_path) == expected, chat_id


def test_a_no_while_the_history_is_still_importing_is_unknown_and_a_yes_stands(tmp_path):
    """A store whose cutover was not planned yet (a cutover that failed after ``create``) may still hold my older
    messages: «not written» is then unknown, never no; a message already found stands."""
    from ouroboros import dialogue_store
    from ouroboros.context_first_hour import setup_fact
    from ouroboros.store import StoreMigrating

    (tmp_path / "state").mkdir()
    _said(tmp_path, ("10:00", "system"), kind="task_summary")
    assert dialogue_store.owner_exchange(tmp_path) == (False, False)  # the history is complete: a no is a no
    with dialogue_store.transaction(tmp_path, write=True) as conn:
        conn.execute("DELETE FROM meta WHERE key='cutover'")
    dialogue_store._PLANNED.discard(str(dialogue_store.path(tmp_path)))
    with pytest.raises(StoreMigrating):
        dialogue_store.owner_exchange(tmp_path)
    assert setup_fact(tmp_path)["exchange"] == "unknown: the dialogue could not be read (StoreMigrating)"
    with pytest.MonkeyPatch.context() as patch:  # a message of mine found while still importing: a yes stands
        patch.setattr(dialogue_store, "_unimported", lambda *a, **k: pytest.fail("a yes needs no full history"))
        with dialogue_store.transaction(tmp_path, write=True) as conn:
            conn.execute("INSERT INTO dialogue (stream, seq, length, segment, ordinal, ts, chat_id, direction, body) "
                         "VALUES ('chat', 999999, 1, 0, 999999, '', 1, 'out', '{}')")
            conn.execute("INSERT INTO dialogue (stream, seq, length, segment, ordinal, ts, chat_id, direction, body) "
                         "VALUES ('chat', 1999999, 1, 0, 1999999, '', 1, 'in', '{}')")
        assert dialogue_store.owner_exchange(tmp_path) == (True, True)


def test_a_no_and_the_history_s_import_are_read_in_one_snapshot(tmp_path, monkeypatch):
    """«Not written» stands only on the read that also finds the history imported: ONE transaction holds the two probes
    and the import ledger's, so a segment whose import commits between them cannot certify an answer it holds (rv2 C4);
    a pending import read there is unknown."""
    from ouroboros import dialogue_store
    from ouroboros.store import StoreMigrating

    (tmp_path / "state").mkdir()
    _said(tmp_path, ("10:00", "system"), kind="task_summary")
    real, opened = dialogue_store.transaction, []
    monkeypatch.setattr(dialogue_store, "transaction", lambda *a, **k: opened.append(k.get("write")) or real(*a, **k))
    assert dialogue_store.owner_exchange(tmp_path) == (False, False)
    assert opened == [False], "the probes and the import ledger: one read"
    with real(tmp_path, write=True) as conn:
        conn.execute("DELETE FROM meta WHERE key='cutover'")
    dialogue_store._PLANNED.discard(str(dialogue_store.path(tmp_path)))
    opened.clear()
    with pytest.raises(StoreMigrating):
        dialogue_store.owner_exchange(tmp_path)
    assert opened == [False]


@pytest.mark.parametrize("shape", ["pressed", "requested", "written", "no_press", "unknown_exchange", "no_witness"])
def test_setup_carries_the_first_meeting_guidance_only_after_a_press_while_i_know_i_have_not_written(
        tmp_path, shape):
    """``prompts/FIRST_MEETING.md`` rides by file existence: absent, nothing is carried; present, its guidance
    rides the setup facts only while a press of Start is on record (the state's ``first_meeting`` record) and I
    know I have not written to my human (whether or not they have written first: a request still carries it). No press
    (Colab, headless, a legacy-adopted root) or an exchange that cannot be read carries none, and once I have written
    they leave. The same press in a state whose initialization record is
    missing is unknown: none either (rv2 C5)."""
    from ouroboros import dialogue_store
    from ouroboros.context_first_hour import setup_fact
    from ouroboros.store import StoreLost

    data, repo = tmp_path / "data", tmp_path / "repo"
    (data / "state").mkdir(parents=True)
    _born(data, **({} if shape == "no_press" else
                   {"first_meeting": {"state": "admitted", "pressed_at": "2026-11-21T10:00:00Z"}}))
    if shape == "requested":
        _said(data, ("10:00", "in"))  # my human asked first; I have not answered yet
    if shape == "written":
        _said(data, ("10:00", "out"))
    if shape == "no_witness":
        (data / "state" / "state.initialized.json").unlink()
        assert setup_fact(data)["state"] == "unknown: no initialization record"
    assert "first_meeting" not in setup_fact(data, repo)  # no file: nothing
    (repo / "prompts").mkdir(parents=True)
    (repo / "prompts" / "FIRST_MEETING.md").write_text("First-meeting guidance.\n", encoding="utf-8")
    with pytest.MonkeyPatch.context() as patch:
        if shape == "unknown_exchange":
            patch.setattr(dialogue_store, "owner_exchange", lambda root: (_ for _ in ()).throw(StoreLost("torn page")))
        fact = setup_fact(data, repo)
    assert fact.get("first_meeting") == ("First-meeting guidance." if shape in ("pressed", "requested") else None)
    assert "first_meeting" not in setup_fact(data)  # a caller that names no repository carries none


def test_runtime_carries_setup_for_shared_inputs_and_not_for_declared_ones(tmp_path):
    env = _make_health_env(tmp_path)
    shared = json.loads(build_runtime_section(env, {"id": "task-1", "type": "task"}).split("\n\n", 1)[1])
    assert shared["setup"]["owner_chat"].startswith("unknown: runtime state unavailable")  # the helper env has no witness
    declared = json.loads(build_runtime_section(env, {"id": "task-2", "type": "task", "input_sources": "declared"})
                          .split("\n\n", 1)[1])
    assert "setup" not in declared


def test_runtime_budget_block_shows_the_addressed_works_effective_cap(tmp_path, monkeypatch):
    """#4267 area C: a newly started helper must be told the cap its tree is admitted
    against — the addressed work's money snapshot, which an owner amendment may have
    raised past the per-task default — not the default itself."""
    from types import SimpleNamespace

    from ouroboros import usage_admission
    from ouroboros.context_runtime_facts import _runtime_budget_info

    monkeypatch.setenv("OUROBOROS_PER_TASK_COST_USD", "10")
    seen = {}

    def snapshot(root, task, root_id, *, root_limit=None):
        seen.update(root=root, task=task, root_id=root_id, root_limit=root_limit)
        # A GROUP-basis snapshot: sibling roots' spend rides in the allowance, and the
        # root has its own (here looser) limit — the runtime block must co-observe it.
        return {"root_limit_usd": 15.0, "settled_usd": 9.0, "remaining_known_usd": 6.0,
                "binding_axis": "group",
                "root_axis": {"limit_usd": 20.0, "settled_usd": 2.0, "accounted_usd": 2.0,
                              "source": "", "revision": None},
                "group_axis": {"limit_usd": 15.0, "settled_usd": 9.0, "accounted_usd": 9.0,
                               "source": "initial_task_admission", "revision": None}}

    monkeypatch.setattr(usage_admission, "task_money_snapshot", snapshot)
    env = SimpleNamespace(drive_root=tmp_path)
    task = {"id": "t-helper", "root_task_id": "t-root", "budget_drive_root": str(tmp_path)}
    info = _runtime_budget_info(env, task)
    assert info["per_task_tree_cap_usd"] == 15.0  # group-basis allowance, sibling spend included
    assert info["per_task_tree_cap_basis"] == "task_money_snapshot"
    assert info["per_task_tree_group_spent_usd"] == 9.0  # the whole billing group's known spend
    assert info["per_task_tree_room_usd"] == 6.0  # what THIS tree can still add on that basis
    assert info["per_task_root_limit_usd"] == 20.0  # the root's own cap, labelled separately
    assert "Effective hard cap for THIS task's WHOLE tree" in info["per_task_tree_cap_rule"]
    assert "whole billing GROUP's KNOWN spend" in info["per_task_tree_cap_rule"]
    assert "set_task_cost_cap" in info["per_task_tree_cap_rule"]
    assert seen["root_id"] == "t-root" and seen["root_limit"] == 10.0  # the default is the fallback input


def test_runtime_budget_block_labels_the_default_separately_when_the_work_cap_is_unknown(
        tmp_path, monkeypatch):
    """Unknown is never the default shown as measured (P1): when the work's own cap
    cannot be read, the setting is named as the DEFAULT for new works and no number is
    shown for this task; the two endings at the real cap keep their exact contract."""
    from types import SimpleNamespace

    from ouroboros import usage_admission
    from ouroboros.context_runtime_facts import _runtime_budget_info

    monkeypatch.setenv("OUROBOROS_PER_TASK_COST_USD", "10")
    monkeypatch.setattr(usage_admission, "task_money_snapshot",
                        lambda *a, **k: {"root_limit_usd": None})
    env = SimpleNamespace(drive_root=tmp_path)
    info = _runtime_budget_info(env, {"id": "t2", "root_task_id": "t2"})
    assert "per_task_tree_cap_usd" not in info
    assert info["per_task_tree_cap_default_usd"] == 10.0
    rule = info["per_task_tree_cap_rule"]
    assert "DEFAULT cap for new works" in rule and "could not be read" in rule
    assert "pauses with its work saved" in rule and "budget_exhausted" in rule
    assert "no paid recap" in rule and "the task pauses" not in rule
    # A task with no id at all never reaches for the store.
    calls = []
    monkeypatch.setattr(usage_admission, "task_money_snapshot",
                        lambda *a, **k: calls.append(1) or {"root_limit_usd": None})
    info2 = _runtime_budget_info(env, {})
    assert calls == [] and info2["per_task_tree_cap_default_usd"] == 10.0
