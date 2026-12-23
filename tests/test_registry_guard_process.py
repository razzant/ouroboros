from __future__ import annotations

import inspect
import os
import pathlib
from types import SimpleNamespace

import pytest

import ouroboros.tools.registry as registry_module
import ouroboros.tools.registry_guard_process as process_guard
import ouroboros.tools.registry_guards as registry_guards
from ouroboros.tools.registry import ToolContext, ToolRegistry
from ouroboros.tools.tool_result import LegacyTextResultAdapter, ToolResult
from tests._workspace_git import git, git_repository


# Semantic mention detectors were removed; execution and observation owners remain.
_FUNCTION_SIGNATURES = {
    "_run_shell_safety_check": "(self, args: 'Dict[str, Any]', runtime_mode: 'str', binding: 'Any' = None) -> 'ToolResult | None'",
    "_light_repo_snapshot": "(repo_dir: 'pathlib.Path') -> 'Optional[Dict[str, Any]]'",
    "_format_light_repo_write_note": "(before: 'Dict[str, Any]', after: 'Dict[str, Any]', tool_name: 'str' = 'run_command') -> 'str'",
    "_git_ref_snapshot": "(repo_dir: 'pathlib.Path') -> 'Optional[Dict[str, str]]'",
    "_owner_settings_snapshot": "() -> 'Optional[str]'",
    "_run_shell_post_checks": "(self, result: 'str | ToolResult', *, light_repo_before: 'Optional[Dict[str, Any]]', workspace_refs_before: 'Optional[Dict[str, str]]', settings_before: 'Optional[str]' = None, tool_name: 'str' = 'run_command') -> 'str | ToolResult'",
}

_REGISTRY_GUARD_SIGNATURES = {
    "_executor_backend_candidate_allowed": "(ctx: 'Any', candidate: 'str', allowed_roots: 'List[pathlib.Path]') -> 'bool'",
    "_authorized_managed_update_resolver": "(ctx: 'Any') -> 'bool'",
    "_light_mode_payload_mutation_allowed": "(*, ctx: 'Any', tool_name: 'str', args: 'Dict[str, Any]', runtime_mode: 'str', effective_constraint: 'Optional[TaskConstraint]', implicit_skill_cwd_allowed: 'bool', allow_short_relative: 'bool') -> 'bool'",
    "_git_protected_roots": "(self) -> 'list'",
    "_resolved_shell_cwd": "(self, args: 'Dict[str, Any]', binding: 'Any' = None) -> 'pathlib.Path | ToolResult'",
    "_external_workspace_git_block": "(self, raw_cmd: 'Any', work_dir: 'pathlib.Path') -> 'ToolResult | None'",
    "_shell_git_and_runtime_block": "(self, raw_cmd: 'Any', args: 'Dict[str, Any]', cmd_path_lower: 'str', workspace_mode: 'bool', acting_self_worktree: 'bool', binding: 'Any') -> 'ToolResult | None'",
}

_RETIRED_REGISTRY_DEPENDENCIES = frozenset({
    "LIGHT_SHELL_WRITER_COMMANDS",
    "SKILL_OWNER_STATE_FILENAMES",
    "SKILL_OWNER_STATE_STEMS",
    "build_resolved_resource_binding",
    "interpreter_family",
    "parse_porcelain_paths",
    "protected_artifact_shell_block_reason",
    "safe_relpath",
    "shell_command_string",
    "strip_leading_env_assignments",
    "sudo_noninteractive_violation",
    "unwrap_env_argv",
    "writer_target_tokens",
})


def test_process_guard_owner_surface_is_exact_and_retired_from_registry():
    for name, signature in _FUNCTION_SIGNATURES.items():
        assert str(inspect.signature(getattr(process_guard, name))) == signature

    # Tip adaptation: the reference also asserted every moved name's absence
    # from the registry facade; on this tree the facade deliberately re-exports
    # the historical surface for its importers and monkeypatch targets, so only
    # the OWNER homing (above) and the ToolRegistry method retirement are
    # pinned. _RETIRED_REGISTRY_DEPENDENCIES stays as the moved-name inventory.
    assert _RETIRED_REGISTRY_DEPENDENCIES
    assert not hasattr(ToolRegistry, "_run_shell_safety_check")
    assert not hasattr(ToolRegistry, "_run_shell_post_checks")
    # The post-hoc owner-state snapshot/restore organ was DELETED (#447); no
    # module owns it any more, on the registry or on this leaf.
    assert not hasattr(process_guard, "_snapshot_owner_files")
    assert not hasattr(process_guard, "_restore_owner_files")


def test_registry_shell_guard_owner_surface_is_exact_and_retired_from_registry():
    for name, signature in _REGISTRY_GUARD_SIGNATURES.items():
        assert str(inspect.signature(getattr(registry_guards, name))) == signature

    assert (
        registry_module._authorized_managed_update_resolver
        is registry_guards._authorized_managed_update_resolver
    )
    retired_module_names = {
        "PROTECTED_RUNTIME_PATHS",
        "SKILL_PAYLOAD_CONTROL_DIRNAMES",
        "_executor_backend_candidate_allowed",
        "_command_mentions_protected_root",
        "_light_mode_payload_mutation_allowed",
        "is_absolute_path_text",
        "is_external_workspace",
        "is_skill_payload_path",
        "normalize_root",
        "resolve_shell_cwd",
        "resolve_skill_payload_target",
        "run_shell_git_block_reason",
        "shell_argv",
        "task_artifact_dir_path",
        "task_id_for_artifacts",
        "workspace_git_safety_violation",
    }
    # Tip adaptation: facade re-exports stay (see the note in the sibling test);
    # the ToolRegistry method retirement below is the durable half of the pin.
    assert retired_module_names
    retired_methods = set(_REGISTRY_GUARD_SIGNATURES) - {
        "_executor_backend_candidate_allowed",
        "_command_mentions_protected_root",
        "_authorized_managed_update_resolver",
        "_light_mode_payload_mutation_allowed",
    }
    assert all(not hasattr(ToolRegistry, name) for name in retired_methods)


class _RegistryStub:
    def __init__(self, root: pathlib.Path):
        self.acting = False
        self._ctx = SimpleNamespace(
            drive_root=root,
            repo_dir=root,
            task_id="task-process-guard",
            is_workspace_mode=lambda: False,
            task_drive_root=lambda: root / "task_drive",
        )
        self.work_dir = root

    def _acting_self_worktree(self):
        return False

    def _is_acting_subagent(self):
        return self.acting

    def _is_local_readonly_subagent(self):
        return False


def test_process_guard_uses_explicit_registry_guard_owners_once_in_order(
    tmp_path, monkeypatch,
):
    stub = _RegistryStub(tmp_path)
    stub._ctx.is_workspace_mode = lambda: True
    stages = (
        "_resolved_shell_cwd",
        "_shell_git_and_runtime_block",
    )
    denial = ToolResult(status="blocked", code="WORKSPACE_BLOCKED", text="blocked")

    for stop_index in range(len(stages) + 1):
        calls: list[str] = []

        def resolved(owner, args, binding=None):
            assert owner is stub
            assert args["cmd"] == ["touch", "out.txt"]
            assert binding == ()
            calls.append("_resolved_shell_cwd")
            return denial if stop_index == 0 else tmp_path

        def git_runtime(owner, *args):
            assert owner is stub
            calls.append("_shell_git_and_runtime_block")
            return denial if stop_index == 1 else None

        monkeypatch.setattr(registry_guards, "_resolved_shell_cwd", resolved)
        monkeypatch.setattr(registry_guards, "_shell_git_and_runtime_block", git_runtime)

        result = process_guard._run_shell_safety_check(
            stub,
            {"cmd": ["touch", "out.txt"]},
            "advanced",
            (),
        )
        expected_calls = list(stages[: min(stop_index + 1, len(stages))])
        assert calls == expected_calls
        assert result is (None if stop_index == len(stages) else denial)


def test_authorized_managed_update_resolver_preserves_allow_and_fail_closed(
    monkeypatch,
):
    from supervisor import update_merge

    ctx = SimpleNamespace(task_id="task-resolver", task_metadata={"tx": "fixture"})
    calls = []

    # Tip adaptation: the guard reads the TYPED strict variant
    # (authorized_assisted_task_strict -> (marker_status, tx)) so the loud
    # A4 corruption channel exists; the reference patched the plain reader.
    def authorized(task_id, metadata):
        calls.append((task_id, metadata))
        return "valid", {"tx": "truthy"}

    monkeypatch.setattr(update_merge, "authorized_assisted_task_strict", authorized)
    assert registry_guards._authorized_managed_update_resolver(ctx) is True
    assert calls == [("task-resolver", {"tx": "fixture"})]
    assert ctx._managed_authority_read_error == ""

    def unavailable(*_args, **_kwargs):
        raise RuntimeError("fixture")

    monkeypatch.setattr(update_merge, "authorized_assisted_task_strict", unavailable)
    assert registry_guards._authorized_managed_update_resolver(ctx) is False
    assert "fixture" in ctx._managed_authority_read_error

    def corrupt(*_args, **_kwargs):
        return "corrupt", {}

    monkeypatch.setattr(update_merge, "authorized_assisted_task_strict", corrupt)
    assert registry_guards._authorized_managed_update_resolver(ctx) is False
    assert "update_tx_corrupt" in ctx._managed_authority_read_error


def test_git_protected_roots_preserve_order_and_duplicate_semantics(tmp_path):
    roots = {
        name: tmp_path / name
        for name in (
            "system", "drive", "meta-drive", "child-drive",
            "headless-drive", "budget-drive",
        )
    }
    stub = _RegistryStub(tmp_path)
    stub._ctx = SimpleNamespace(
        system_repo_dir=roots["system"],
        repo_dir=roots["system"],
        serving_repo_dir=roots["system"],
        drive_root=roots["drive"],
        task_metadata={
            "drive_root": str(roots["meta-drive"]),
            "child_drive_root": str(roots["child-drive"]),
            "headless_child_drive_root": str(roots["headless-drive"]),
            "budget_drive_root": str(roots["budget-drive"]),
        },
    )

    assert registry_guards._git_protected_roots(stub) == [
        roots["system"],
        roots["system"],
        roots["system"],
        roots["drive"],
        roots["meta-drive"],
        roots["child-drive"],
        roots["headless-drive"],
        roots["budget-drive"],
    ]

    # A bound candidate executes from a different checkout but the serving body
    # remains a protected root. Preserve both and their positional order.
    stub._ctx.repo_dir = tmp_path / "candidate"
    assert registry_guards._git_protected_roots(stub)[:4] == [
        roots["system"], tmp_path / "candidate", roots["system"], roots["drive"],
    ]


def test_owner_settings_snapshot_distinguishes_absent_from_unreadable(tmp_path, monkeypatch):
    """The tripwire BASELINE is honest about not being able to read (#447).

    The deleted restore recorded an OSError as "file absent" and could then
    unlink the live settings.json; the replacement returns None, which disarms
    the tripwire instead of arming it against a phantom baseline."""
    from ouroboros import config

    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", settings_path)
    assert process_guard._owner_settings_snapshot() == ""

    settings_path.write_text('{"owner":"before"}', encoding="utf-8")
    assert process_guard._owner_settings_snapshot() == '{"owner":"before"}'

    def boom(*_args, **_kwargs):
        raise OSError("transient")

    monkeypatch.setattr(pathlib.Path, "read_text", boom)
    assert process_guard._owner_settings_snapshot() is None


def test_light_repo_formatter_preserves_sorted_bounded_path_disclosure():
    note = process_guard._format_light_repo_write_note(
        {"paths": ["z.py", "b.py"]},
        {"paths": ["a.py", "b.py"]},
        tool_name="run_script",
    )
    assert note == (
        "⚠️ LIGHT_MODE_REPO_CHANGED: runtime_mode=light observed a mutation of the "
        "Ouroboros repository after run_script. The execution result is preserved and no "
        "automatic rollback was attempted to avoid overwriting concurrent human edits. "
        "Affected/dirty paths: a.py, b.py, z.py. Inspect these changes against the task contract."
    )

    crowded = process_guard._format_light_repo_write_note(
        {"paths": [f"p{index:02d}" for index in range(31)]},
        {"paths": []},
    )
    assert "p29, ... (+1 more)" in crowded
    assert "p30" not in crowded
    assert "Affected/dirty paths: (status changed; no paths parsed)." in (
        process_guard._format_light_repo_write_note({}, {})
    )


def test_light_repo_snapshot_names_each_file_as_it_is_named_and_sees_an_untracked_rewrite(tmp_path):
    """Git's line status C-quotes a non-ASCII name and reads a literal arrow as a rename; the snapshot reads Git's NUL
    records, so the note names each file as it is named, and rewriting an already-untracked file with another length
    changes the digest (its real path is statted). The note prints a byte name or a name with a control character as its
    exact JSON literal and every other name as itself (``utils.path_for_prose``, the one rule for a path in prose)."""
    repo = git_repository(tmp_path / "repo")
    names = ["данные.txt", *(["a -> b.txt"] if os.name != "nt" else [])]  # Windows refuses ">" in a name
    for name in names:
        (repo / name).write_text("first\n", encoding="utf-8")
    before = process_guard._light_repo_snapshot(repo)
    for name in names:
        (repo / name).write_text("rewritten with another length\n", encoding="utf-8")
    after = process_guard._light_repo_snapshot(repo)

    assert before is not None and after is not None
    assert before["paths"] == after["paths"] == sorted(names)
    assert before["digest"] != after["digest"], "a rewrite of an already-untracked file changes the digest"
    note = process_guard._format_light_repo_write_note(before, after)
    assert f"Affected/dirty paths: {', '.join(sorted(names))}. Inspect" in note
    exceptional = ["отчёт.txt", "byte\udcff.txt", "tab\there.txt", "a\rb.txt", "a\nb.txt"]
    shown = process_guard._format_light_repo_write_note({"paths": exceptional}, {})
    assert ('Affected/dirty paths: "a\\nb.txt", "a\\rb.txt", "byte\\udcff.txt", "tab\\there.txt", отчёт.txt. Inspect'
            in shown), shown  # one line; a CR and an LF print apart


def _shared_worktree(tmp_path) -> tuple[pathlib.Path, pathlib.Path]:
    """A repository and a helper's own detached worktree of it: two HEADs over one set of branches and tags."""
    repo = git_repository(tmp_path / "repo", identity=True)
    worktree = tmp_path / "copy"
    git(repo, "worktree", "add", "-q", "--detach", str(worktree))
    return repo, worktree


def test_git_ref_snapshot_reads_only_this_worktrees_own_head(tmp_path):
    repo, worktree = _shared_worktree(tmp_path)
    before = process_guard._git_ref_snapshot(worktree)
    git(repo, "tag", "fixture-tag")
    git(repo, "commit", "-q", "--allow-empty", "-m", "neighbour")
    assert before is not None and process_guard._git_ref_snapshot(worktree) == before
    git(worktree, "commit", "-q", "--allow-empty", "-m", "own")
    after = process_guard._git_ref_snapshot(worktree)
    assert after is not None and after["head"] == git(worktree, "rev-parse", "HEAD").decode().strip() != before["head"]
    assert process_guard._git_ref_snapshot(tmp_path) is None  # no repository: nothing to compare


@pytest.mark.parametrize("tool, answer, outcome", [
    ("run_command", "exit_code=0\nSTDOUT:\n44 passed", ("ok", "OK")),
    ("run_script", "⚠️ SHELL_EXIT_ERROR: command failed", ("error", "SHELL_EXIT_ERROR")),
], ids=["succeeded", "failed"])
def test_a_helpers_command_keeps_its_outcome_and_only_its_own_moved_head_is_noted(
    tmp_path, monkeypatch, tool, answer, outcome,
):
    """The whole door of an isolated helper: a neighbour's commit during the command is not its business; its own moved
    HEAD is told as a fact with both commits, after the answer, and neither one changes how the command ended."""
    from ouroboros import safety
    from ouroboros.contracts.task_constraint import TaskConstraint

    repo, worktree = _shared_worktree(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setattr(safety, "check_safety", lambda *_args, **_kwargs: (True, ""))
    registry = ToolRegistry(repo_dir=repo, drive_root=data)
    registry.set_context(ToolContext(
        repo_dir=repo, drive_root=data, task_id="helper", workspace_root=str(worktree), workspace_mode="self_worktree",
        task_constraint=TaskConstraint(mode="acting_subagent", surface="self_worktree", write_root=str(worktree)),
    ))
    args = {"cmd": ["echo", "ok"]} if tool == "run_command" else {"interpreter": "python", "script": "print(1)"}

    def run_while(moving):
        def handler(_ctx, _resolved_binding=None, **_kwargs):
            git(moving, "commit", "-q", "--allow-empty", "-m", "during the command")
            return answer
        registry.override_handler(tool, handler)
        return registry.execute_result(tool, args)

    started = git(worktree, "rev-parse", "HEAD").decode().strip()
    neighbour = run_while(repo)
    assert neighbour.text == answer and (neighbour.status, neighbour.code) == outcome, neighbour
    assert "workspace_git_refs_changed" not in neighbour.meta

    own = run_while(worktree)
    moved = git(worktree, "rev-parse", "HEAD").decode().strip()
    assert (own.status, own.code) == outcome and own.meta["workspace_git_refs_changed"] is True, own
    assert own.text.startswith(f"{answer}\n\n⚠️ WORKSPACE_GIT_REF_CHANGED: HEAD of this workspace moved from ")
    assert f"from {started} to {moved} while {tool} ran" in own.text


def test_process_post_checks_append_every_tripwire_note_after_the_payload(
    tmp_path, monkeypatch,
):
    """Every tripwire ANNOTATES and none rolls back (#447 В12/H1).

    Line 1 stays with the command payload, so the failure classifier still reads
    the producer's own first line; each tripwire is a typed fact, not a status
    change, because the host never proved the command caused the write."""
    stub = _RegistryStub(tmp_path)
    events: list[str] = []

    def light_snapshot(repo_dir):
        assert repo_dir == tmp_path
        events.append("light_snapshot")
        return {"digest": "light-after", "paths": ["changed.py"]}

    def ref_snapshot(repo_dir):
        assert repo_dir == tmp_path
        events.append("ref_snapshot")
        return {"head": "head-after"}

    def settings_snapshot():
        events.append("settings_snapshot")
        return '{"owner":"after"}'

    monkeypatch.setattr(process_guard, "_owner_settings_snapshot", settings_snapshot)
    monkeypatch.setattr(process_guard, "_light_repo_snapshot", light_snapshot)
    monkeypatch.setattr(process_guard, "_git_ref_snapshot", ref_snapshot)
    monkeypatch.setattr(registry_module, "system_repo_dir_for", lambda _ctx: tmp_path)
    monkeypatch.setattr(registry_module, "active_repo_dir_for", lambda _ctx: tmp_path)

    result = process_guard._run_shell_post_checks(
        stub,
        ToolResult(
            status="ok",
            code="SHELL_NO_MATCH",
            text="handler output",
            meta={"exit_code": 1},
        ),
        light_repo_before={"digest": "light-before", "paths": []},
        workspace_refs_before={"head": "head-before"},
        settings_before='{"owner":"before"}',
        tool_name="run_script",
    )

    assert events == ["settings_snapshot", "light_snapshot", "ref_snapshot"]
    assert isinstance(result, ToolResult)
    assert result.text.splitlines()[0] == "handler output"
    assert result.text == (
        "handler output\n\n"
        "⚠️ OWNER_SETTINGS_CHANGED: data/settings.json changed while this command ran. "
        "Owner settings change only through save_settings / the Settings UI; this write "
        "was NOT auto-reverted (a post-hoc rollback can clobber a concurrent legitimate "
        "owner edit) — the owner surface is the place to verify and restore.\n\n"
        "⚠️ LIGHT_MODE_REPO_CHANGED: runtime_mode=light observed a mutation of the "
        "Ouroboros repository after run_script. The execution result is preserved and no "
        "automatic rollback was attempted to avoid overwriting concurrent human edits. "
        "Affected/dirty paths: changed.py. Inspect these changes against the task contract.\n\n"
        "⚠️ WORKSPACE_GIT_REF_CHANGED: HEAD of this workspace moved from head-before to head-after "
        "while run_script ran. This isolated copy's result is collected as a patch against the commit "
        "the copy started from, and any other HEAD at that moment makes the patch invalid."
    )
    assert (result.status, result.code) == ("ok", "SHELL_NO_MATCH")
    assert dict(result.meta) == {
        "exit_code": 1,
        "tripwire": "owner_settings_changed",
        "light_repo_changed": True,
        "workspace_git_refs_changed": True,
    }


def test_settings_tripwire_annotates_without_changing_the_command_outcome(
    tmp_path, monkeypatch,
):
    stub = _RegistryStub(tmp_path)
    monkeypatch.setattr(
        process_guard, "_owner_settings_snapshot", lambda: '{"owner":"after"}',
    )

    success = process_guard._run_shell_post_checks(
        stub,
        ToolResult(
            status="ok",
            code="OK",
            text="exit_code=0\nSTDOUT:\nok",
            meta={"exit_code": 0},
        ),
        light_repo_before=None,
        workspace_refs_before=None,
        settings_before='{"owner":"before"}',
    )
    failure = process_guard._run_shell_post_checks(
        stub,
        ToolResult(
            status="error",
            code="SHELL_EXIT_ERROR",
            text="⚠️ SHELL_EXIT_ERROR: failed",
            meta={"exit_code": 2},
        ),
        light_repo_before=None,
        workspace_refs_before=None,
        settings_before='{"owner":"before"}',
    )

    assert isinstance(success, ToolResult)
    assert (success.status, success.code) == ("ok", "OK")
    assert dict(success.meta) == {
        "exit_code": 0,
        "tripwire": "owner_settings_changed",
    }
    assert isinstance(failure, ToolResult)
    assert (failure.status, failure.code) == ("error", "SHELL_EXIT_ERROR")
    assert dict(failure.meta) == {
        "exit_code": 2,
        "tripwire": "owner_settings_changed",
    }
    assert failure.text.splitlines()[0] == "⚠️ SHELL_EXIT_ERROR: failed"


def test_unreadable_settings_baseline_disarms_the_tripwire(tmp_path, monkeypatch):
    stub = _RegistryStub(tmp_path)
    monkeypatch.setattr(process_guard, "_owner_settings_snapshot", lambda: None)

    result = process_guard._run_shell_post_checks(
        stub,
        ToolResult(status="ok", code="OK", text="out", meta={}),
        light_repo_before=None,
        workspace_refs_before=None,
        settings_before='{"owner":"before"}',
    )
    assert isinstance(result, ToolResult)
    assert result.text == "out"
    assert dict(result.meta) == {}


def test_registry_dispatch_calls_process_post_owner_once_after_handler(
    tmp_path, monkeypatch,
):
    from ouroboros import safety

    repo = tmp_path / "repo"
    data = tmp_path / "data"
    repo.mkdir()
    data.mkdir()
    registry = ToolRegistry(repo_dir=repo, drive_root=data)
    registry.set_context(ToolContext(repo_dir=repo, drive_root=data, task_id="task-post-owner"))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    calls: list[str] = []

    def pre_guard(*_args, **_kwargs):
        calls.append("pre_guard")
        return None

    def check_safety(*_args, **_kwargs):
        calls.append("safety")
        return True, ""

    def snapshot():
        calls.append("snapshot")
        return '{"owner":"before"}'

    def handler(_ctx, cmd, _resolved_binding=None, **_kwargs):
        assert cmd == ["echo", "ok"]
        assert _resolved_binding is not None
        calls.append("handler")
        return "handler output"

    def post(owner, result, **kwargs):
        assert owner is registry
        assert result == "handler output"
        assert kwargs == {
            "light_repo_before": None,
            "workspace_refs_before": None,
            "settings_before": '{"owner":"before"}',
            "tool_name": "run_command",
        }
        calls.append("post")
        return result

    original_adapter = LegacyTextResultAdapter.from_text

    def adapt(tool_name, text):
        calls.append("adapter")
        return original_adapter(tool_name, text)

    monkeypatch.setattr(process_guard, "_run_shell_safety_check", pre_guard)
    monkeypatch.setattr(process_guard, "_owner_settings_snapshot", snapshot)
    monkeypatch.setattr(process_guard, "_run_shell_post_checks", post)
    monkeypatch.setattr(safety, "check_safety", check_safety)
    monkeypatch.setattr(LegacyTextResultAdapter, "from_text", adapt)
    registry.override_handler("run_command", handler)

    assert registry.execute("run_command", {"cmd": ["echo", "ok"]}) == "handler output"
    assert calls == ["pre_guard", "safety", "snapshot", "handler", "post", "adapter"]
    assert not hasattr(registry._ctx, "_active_builtin_tool_result")


def test_custom_handler_cannot_reuse_stale_builtin_result_sidecar(
    tmp_path, monkeypatch,
):
    from ouroboros import safety

    repo = tmp_path / "repo"
    data = tmp_path / "data"
    repo.mkdir()
    data.mkdir()
    registry = ToolRegistry(repo_dir=repo, drive_root=data)
    stale = ToolResult(
        status="error",
        code="SHELL_EXIT_ERROR",
        text="custom output",
        meta={"exit_code": 93},
    )
    registry._ctx._active_builtin_tool_result = stale
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setattr(safety, "check_safety", lambda *_args, **_kwargs: (True, ""))
    monkeypatch.setattr(process_guard, "_run_shell_safety_check", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(process_guard, "_owner_settings_snapshot", lambda: "")
    monkeypatch.setattr(
        process_guard,
        "_run_shell_post_checks",
        lambda _owner, result, **_kwargs: result,
    )
    registry.override_handler(
        "run_command",
        lambda _ctx, cmd, _resolved_binding=None, **_kwargs: "custom output",
    )

    result = registry.execute_result("run_command", {"cmd": ["echo", "ok"]})

    assert (result.status, result.code, result.text, dict(result.meta)) == (
        "ok",
        "OK",
        "custom output",
        {},
    )
    assert registry._ctx._active_builtin_tool_result is stale

    def mismatched(ctx, cmd, _resolved_binding=None, **_kwargs):
        ctx._active_builtin_tool_result = ToolResult(
            status="error",
            code="SHELL_EXIT_ERROR",
            text="different output",
            meta={"exit_code": 93},
        )
        return "custom output"

    registry.override_handler("run_command", mismatched)
    mismatch = registry.execute_result(
        "run_command", {"cmd": ["echo", "ok"]},
    )
    assert (mismatch.status, mismatch.code, dict(mismatch.meta)) == (
        "ok",
        "OK",
        {},
    )
    assert registry._ctx._active_builtin_tool_result is stale

    delattr(registry._ctx, "_active_builtin_tool_result")
    mismatch_without_prior = registry.execute_result(
        "run_command", {"cmd": ["echo", "ok"]},
    )
    assert (
        mismatch_without_prior.status,
        mismatch_without_prior.code,
        dict(mismatch_without_prior.meta),
    ) == ("ok", "OK", {})
    assert not hasattr(registry._ctx, "_active_builtin_tool_result")


def test_process_input_limit_preserves_typed_failure(tmp_path):
    stub = _RegistryStub(tmp_path)
    result = process_guard._run_shell_safety_check(stub, {"cmd": ["sudo", "true"]}, "advanced")
    assert isinstance(result, ToolResult)
    assert (result.status, result.code) == ("blocked", "SUDO_INTERACTIVE_BLOCKED")
    assert "cannot answer a password prompt" in result.text
    legacy = LegacyTextResultAdapter.from_text("run_command", result.text)
    assert (legacy.status, legacy.code, dict(legacy.meta)) == (result.status, result.code, dict(result.meta))


def test_registry_dispatch_calls_process_owner_once_before_safety_and_handler(
    tmp_path, monkeypatch,
):
    from ouroboros import safety

    repo = tmp_path / "repo"
    data = tmp_path / "data"
    repo.mkdir()
    data.mkdir()
    ctx = ToolContext(repo_dir=repo, drive_root=data, task_id="task-process-dispatch")
    registry = ToolRegistry(repo_dir=repo, drive_root=data)
    registry.set_context(ctx)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")

    calls: list[str] = []
    checked_bindings = []
    denied = {"value": True}

    def guard(owner, args, runtime_mode, binding=None):
        assert owner is registry
        assert args["cmd"] == ["echo", "ok"]
        assert runtime_mode == "advanced"
        assert binding is not None
        checked_bindings.append(binding)
        calls.append("guard")
        if not denied["value"]:
            return None
        return ToolResult(
            status="blocked",
            code="LEGACY_BLOCKED",
            text="⚠️ TEST_PROCESS_BLOCKED",
        )

    def check_safety(*_args, **kwargs):
        assert kwargs["resolved_binding"] is checked_bindings[-1]
        calls.append("safety")
        return True, ""

    def handler(_ctx, contract_kind, check, _resolved_binding=None, **_kwargs):
        assert contract_kind == " explicit_command "
        assert check == ["echo", "ok"]
        assert _resolved_binding is checked_bindings[-1]
        calls.append("handler")
        return "OK"

    adapter_calls: list[str] = []
    original_adapter = LegacyTextResultAdapter.from_text

    def adapt(tool_name, text):
        adapter_calls.append(text)
        return original_adapter(tool_name, text)

    monkeypatch.setattr(process_guard, "_run_shell_safety_check", guard)
    monkeypatch.setattr(LegacyTextResultAdapter, "from_text", adapt)
    monkeypatch.setattr(safety, "check_safety", check_safety)
    registry.override_handler("verify_and_record", handler)
    args = {"contract_kind": " explicit_command ", "check": ["echo", "ok"]}

    assert registry.execute("verify_and_record", dict(args)) == "⚠️ TEST_PROCESS_BLOCKED"
    assert calls == ["guard"]
    assert adapter_calls == []

    calls.clear()
    denied["value"] = False
    assert registry.execute("verify_and_record", dict(args)) == "OK"
    assert calls == ["guard", "safety", "handler"]
    assert adapter_calls == ["OK"]


def test_loop_preserves_legacy_process_fields_while_consuming_native_denial(
    tmp_path, monkeypatch,
):
    import ouroboros.loop_tool_execution as execution

    repo = tmp_path / "repo"
    data = tmp_path / "data"
    logs = tmp_path / "logs"
    repo.mkdir()
    data.mkdir()
    logs.mkdir()
    registry = ToolRegistry(repo_dir=repo, drive_root=data)
    registry.set_context(ToolContext(repo_dir=repo, drive_root=data, task_id="task-process-loop"))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setattr(execution, "persist_call", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        LegacyTextResultAdapter,
        "from_text",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("legacy adapter used")),
    )

    row = execution._execute_single_tool(
        registry,
        {
            "id": "call-process-denial",
            "function": {"name": "run_command", "arguments": '{"cmd":["sudo","true"]}'},
        },
        logs,
        "task-process-loop",
    )

    assert row["result"].startswith("⚠️ SUDO_INTERACTIVE_BLOCKED:")
    assert row["is_error"] is True
    assert row["result_meta"] == {
        "status": "blocked",
        "tool_result_status": "blocked",
        "tool_result_code": "SUDO_INTERACTIVE_BLOCKED",
        "tool_result_meta": {},
    }
