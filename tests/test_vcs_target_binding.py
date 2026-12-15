from __future__ import annotations

import functools
import pathlib
import subprocess

import pytest

from tests._workspace_git import commit, git_repository, world_git
from tests._worlds import clone_repository, world


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=repo, text=True, stderr=subprocess.STDOUT,
    ).strip()


def _lay_repo(folder: pathlib.Path, marker: str) -> None:
    path = git_repository(folder / "repo", unborn=True)
    world_git(path, "config", "user.email", "test@example.com")
    world_git(path, "config", "user.name", "Test")
    (path / "BIBLE.md").write_text(f"{marker} base\n", encoding="utf-8")
    (path / f"{marker}.txt").write_text("base\n", encoding="utf-8")
    world_git(path, "add", ".")
    world_git(path, "commit", "-qm", "base")


def _repo(path: pathlib.Path, marker: str) -> pathlib.Path:
    """One commit "base" of the marker's two files, copied from that marker's world."""
    template = world(f"vcs-target-binding-{marker}", functools.partial(_lay_repo, marker=marker))
    return clone_repository(template / "repo", path)


def _registry(tmp_path: pathlib.Path, *, plain_install: bool = False):
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    if plain_install:
        system = tmp_path / "plain-install"
        system.mkdir()
    else:
        system = _repo(tmp_path / "system", "system")
    project = _repo(tmp_path / "project", "project")
    data = tmp_path / "data"
    data.mkdir()
    ctx = ToolContext(
        repo_dir=system,
        system_repo_dir=system,
        drive_root=data,
        workspace_root=project,
        workspace_mode="external",
        task_id="vcs-binding-test",
    )
    registry = ToolRegistry(system, data)
    registry.set_context(ctx)
    return registry, ctx, system, project


def _plain_registry(tmp_path: pathlib.Path):
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    system = _repo(tmp_path / "plain-system", "plain-system")
    data = tmp_path / "plain-data"
    data.mkdir()
    ctx = ToolContext(
        repo_dir=system,
        system_repo_dir=system,
        drive_root=data,
        task_id="plain-vcs-binding-test",
    )
    registry = ToolRegistry(system, data)
    registry.set_context(ctx)
    return registry, system


@pytest.fixture(autouse=True)
def _allow_safety(monkeypatch):
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_a, **_k: (True, ""))


def test_generic_vcs_schema_has_only_active_or_system_root(tmp_path):
    registry, _ctx, _system, _project = _registry(tmp_path)
    for name in ("vcs_read", "vcs_pull_ff", "vcs_restore", "vcs_revert"):
        schema = registry.get_schema_by_name(name)
        root = schema["function"]["parameters"]["properties"]["root"]
        assert root == {
            "type": "string",
            "enum": ["active_workspace", "system_repo"],
            "default": "active_workspace",
            "description": "Omit for the active project workspace; use system_repo for Ouroboros source.",
        }


def test_delegated_child_profiles_keep_their_specialized_vcs_surface(tmp_path):
    from ouroboros.contracts.task_constraint import TaskConstraint

    registry, ctx, _system, _project = _registry(tmp_path)
    ctx.task_constraint = TaskConstraint(
        mode="acting_subagent",
        allow_enable=False,
        surface="external_workspace",
    )
    status_schema = registry.get_schema_by_name("vcs_read")
    assert status_schema["function"]["parameters"]["properties"]["root"]["enum"] == [
        "active_workspace"
    ]
    assert registry.get_schema_by_name("vcs_restore") is None

    ctx.task_constraint = TaskConstraint(mode="local_readonly_subagent", allow_enable=False)
    readonly_status = registry.get_schema_by_name("vcs_read")
    assert readonly_status["function"]["parameters"]["properties"]["root"]["enum"] == [
        "active_workspace", "system_repo"
    ]
    assert registry.get_schema_by_name("vcs_restore") is None


def test_status_and_diff_default_to_project_and_explicit_system_is_distinct(tmp_path):
    registry, _ctx, system, project = _registry(tmp_path)
    (project / "project.txt").write_text("project changed\n", encoding="utf-8")
    (system / "system.txt").write_text("system changed\n", encoding="utf-8")

    project_status = registry.execute("vcs_read", {"action": "status"})
    system_status = registry.execute("vcs_read", {"action": "status", "root": "system_repo"})
    project_diff = registry.execute("vcs_read", {"action": "diff"})
    system_diff = registry.execute("vcs_read", {"action": "diff", "root": "system_repo"})

    assert "project.txt" in project_status and "system.txt" not in project_status
    assert "system.txt" in system_status and "project.txt" not in system_status
    assert "project changed" in project_diff and "system changed" not in project_diff
    assert "system changed" in system_diff and "project changed" not in system_diff
    assert f"root=active_workspace; repo={project}" in project_status
    assert f"root=system_repo; repo={system}" in system_status


@pytest.mark.parametrize("plain_install", [False, True], ids=["body-checkout", "plain-install"])
def test_restore_protects_names_only_for_explicit_system_root(tmp_path, monkeypatch, plain_install):
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    registry, _ctx, system, project = _registry(tmp_path, plain_install=plain_install)
    (project / "BIBLE.md").write_text("ordinary project change\n", encoding="utf-8")
    (system / "BIBLE.md").write_text("system change\n", encoding="utf-8")

    project_result = registry.execute(
        "vcs_restore", {"paths": ["BIBLE.md"], "confirm": True},
    )
    assert "Restored 1 path(s)" in project_result and "safety-critical" not in project_result, project_result
    assert (project / "BIBLE.md").read_text(encoding="utf-8") == "project base\n"
    if not plain_install:
        system_result = registry.execute(
            "vcs_restore", {"root": "system_repo", "paths": ["BIBLE.md"], "confirm": True},
        )
        assert "RESTORE_BLOCKED" in system_result, system_result
    assert (system / "BIBLE.md").read_text(encoding="utf-8") == "system change\n"


@pytest.mark.parametrize("mode", ["advanced", "pro"])
def test_restore_applies_body_rights_to_a_linked_checkout_opened_as_a_project(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", mode)
    registry, ctx, system, _project = _registry(tmp_path)
    linked = tmp_path / "linked"
    _git(system, "worktree", "add", "--detach", str(linked), "HEAD")
    ctx.workspace_root = linked
    bible = linked / "BIBLE.md"
    bible.write_bytes(b"linked edit\n")
    result = registry.execute("vcs_restore", {"paths": [bible.name], "confirm": True})

    assert "safety-critical" in result, result
    assert ("RESTORE_BLOCKED" in result) is (mode == "advanced"), result
    assert bible.read_bytes() == (b"linked edit\n" if mode == "advanced" else (system / bible.name).read_bytes())
    assert (system / bible.name).read_text(encoding="utf-8") == "system base\n"


@pytest.mark.parametrize("selector", ["*/", "BIBLE.md/", "BIBLE.md/.", "./BIBLE.md//"])
def test_restore_directory_only_selection_never_selects_the_body_file(tmp_path, monkeypatch, selector):
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    registry, repo = _plain_registry(tmp_path)
    bible = repo / "BIBLE.md"
    bible.write_bytes(b"staged edit\n")
    _git(repo, "add", "--", bible.name)
    bible.write_bytes(b"different working edit\n")
    index = _git(repo, "ls-files", "-s", "--", bible.name)
    assert _git(repo, "status", "--porcelain", "--", selector) == ""
    for confirm in (False, True):
        result = registry.execute("vcs_restore", {"paths": [selector], "confirm": confirm})
        assert "Nothing to restore" in result and bible.name not in result, result
        assert bible.read_bytes() == b"different working edit\n"
        assert _git(repo, "ls-files", "-s", "--", bible.name) == index


@pytest.mark.parametrize("mode,cap,admitted", [
    ("advanced", "", False), ("pro", "", True), ("cyber_pro", "", True), ("cyber_pro", "advanced", False),
])
def test_restore_body_index_and_files_follow_effective_write_authority(tmp_path, monkeypatch, mode, cap, admitted):
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", mode)
    registry, system = _plain_registry(tmp_path)
    registry._ctx.task_metadata = {"runtime_mode_cap": cap}
    constitution, neighbor = system / "BIBLE.md", system / "plain-system.txt"
    base = constitution.read_bytes()
    constitution.write_bytes(b"staged-only work\n")
    _git(system, "add", "BIBLE.md")
    constitution.write_bytes(base)  # diff HEAD vs files alone is empty, but the index still holds the edit
    neighbor.write_bytes(b"unselected\n")
    sha = _git(system, "rev-parse", "HEAD")
    index = _git(system, "ls-files", "-s")
    paths = ["BIB*.md"]
    preview = registry.execute("vcs_restore", {"paths": paths, "confirm": False})
    assert "BIBLE.md" in preview and "safety-critical" in preview and sha in preview
    assert "M / M" in preview and "plain-system.txt" not in preview
    assert _git(system, "ls-files", "-s") == index and constitution.read_bytes() == base

    result = registry.execute("vcs_restore", {"paths": paths, "confirm": True})

    assert "BIBLE.md" in result and sha in result
    assert ("RESTORE_BLOCKED" not in result) is admitted, result
    if admitted:
        assert _git(system, "diff", "--cached", "--name-only") == ""
        assert "P9" in preview and "Restored 1 path(s)" in result
    else:
        assert _git(system, "ls-files", "-s") == index and "held" in result
    assert _git(system, "rev-parse", "HEAD") == sha
    assert constitution.read_bytes() == base and neighbor.read_bytes() == b"unselected\n"


def test_clean_protected_name_in_mixed_selection_does_not_block_other_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    registry, repo = _plain_registry(tmp_path)
    ordinary = repo / "plain-system.txt"
    ordinary.write_bytes(b"change\n")

    result = registry.execute("vcs_restore", {"paths": ["BIBLE.md", ordinary.name], "confirm": True})

    assert "Restored 1 path(s)" in result and "BIBLE.md" not in result, result
    assert _git(repo, "status", "--porcelain") == ""


@pytest.mark.parametrize("body", [True, False], ids=["body", "external"])
def test_restore_one_case_rename_side_keeps_the_body_constitution_and_its_index(tmp_path, monkeypatch, body):
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    registry, _ctx, system, project = _registry(tmp_path)
    repo, root = (system, "system_repo") if body else (project, "active_workspace")
    original = (repo / "BIBLE.md").read_bytes()
    original_index = _git(repo, "ls-files", "-s")
    _git(repo, "mv", "-f", "BIBLE.md", "bible.md")
    renamed = repo / "bible.md"
    renamed.write_bytes(b"working version after the rename\n")
    index = _git(repo, "ls-files", "-s")
    assert "\tbible.md" in index and "\tBIBLE.md" not in index
    args = {"root": root, "paths": ["bible.md"]}

    preview = registry.execute("vcs_restore", {**args, "confirm": False})
    narrow = registry.execute("vcs_restore", {**args, "confirm": True})

    if body:
        assert all("bible.md" in text and "held" in text and "Constitution" in text
                   for text in (preview, narrow)), (preview, narrow)
        assert "RESTORE_PARTIAL" in narrow and "index entry selected for removal" not in narrow, narrow
        assert renamed.read_bytes() == b"working version after the rename\n"
        assert _git(repo, "ls-files", "-s") == index
    else:
        assert "Restored 1 path(s)" in narrow and not renamed.exists(), narrow
        assert _git(repo, "ls-files", "--", "bible.md") == ""
    full = registry.execute("vcs_restore", {"root": root, "paths": ["BIBLE.md", "bible.md"], "confirm": True})
    assert "RESTORE_" not in full and not _git(repo, "status", "--porcelain"), full
    assert _git(repo, "ls-files", "-s") == original_index
    assert (repo / "BIBLE.md").read_bytes() == original
    assert {p.name for p in repo.iterdir()} & {"BIBLE.md", "bible.md"} == {"BIBLE.md"}


def test_pro_case_rename_keeps_working_constitution_until_checkout(tmp_path, monkeypatch):
    from ouroboros.tools import git_vcs_ops

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    registry, repo = _plain_registry(tmp_path)
    renamed, neighbor = repo / "bible.md", repo / "plain-system.txt"
    insensitive = renamed.exists()  # The fixture has only BIBLE.md before the rename.
    _git(repo, "config", "core.ignorecase", "true" if insensitive else "false")
    _git(repo, "mv", "-f", "BIBLE.md", renamed.name)
    edit = b"working version after the rename\n"
    renamed.write_bytes(edit)
    neighbor.write_bytes(b"staged neighbor\n")
    _git(repo, "add", "--", neighbor.name)
    neighbor_index = _git(repo, "ls-files", "-s", "--", neighbor.name)
    neighbor.write_bytes(b"unstaged neighbor\n")
    bible_index = _git(repo, "ls-files", "-s", "--", "BIBLE.md", "bible.md")
    assert "\tbible.md" in bible_index and "\tBIBLE.md" not in bible_index
    restore_git = git_vcs_ops._restore_git

    def fail_before_checkout(top, args, **kwargs):
        if args[0] == "checkout":
            assert args[args.index("--") + 1:] == [":(literal)BIBLE.md"]
            raise OSError("fixture failure before checkout")
        return restore_git(top, args, **kwargs)

    monkeypatch.setattr(git_vcs_ops, "_restore_git", fail_before_checkout)
    outcome = registry.execute_result("vcs_restore", {
        "root": "system_repo", "paths": ["BIBLE.md", "bible.md"], "confirm": True,
    })
    result = outcome.text

    if insensitive:
        code, completed, phase = "RESTORE_PARTIAL", "index removal: bible.md", "later checkout"
    else:
        code, completed, phase = "RESTORE_ERROR", "none", "early checkout"
    assert (outcome.status, outcome.code) == ("error", "TOOL_ERROR" if insensitive else "LEGACY_TOOL_ERROR")
    assert f"{code}: fixture failure before checkout" in result and "to HEAD." not in result, result
    assert (f"Git batches that returned success:\n  {completed}\n"
            f"Stopped at {phase} (effect unconfirmed): BIBLE.md.") in result, result
    assert "No subsequent Git batches started. Inspect both staged and working changes" in result, result
    assert _git(repo, "ls-files", "-s", "--", "BIBLE.md", "bible.md") == ("" if insensitive else bible_index)
    assert renamed.read_bytes() == edit
    assert {p.name for p in repo.iterdir()} & {"BIBLE.md", "bible.md"} == {"bible.md"}
    assert _git(repo, "ls-files", "-s", "--", neighbor.name) == neighbor_index
    assert neighbor.read_bytes() == b"unstaged neighbor\n"


@pytest.mark.parametrize("missing", [False, True], ids=["present", "missing"])
@pytest.mark.parametrize("flag", ["assume-unchanged", "skip-worktree"])
def test_pro_restore_names_an_unchecked_working_entry_beside_the_visible_body_edit(tmp_path, monkeypatch, flag, missing):
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    registry, repo = _plain_registry(tmp_path)
    bible, hidden = repo / "BIBLE.md", repo / "plain-system.txt"
    original = bible.read_bytes()
    hidden_bytes = b"live bytes hidden from status\n"
    _git(repo, "update-index", f"--{flag}", "--", hidden.name)
    if missing:
        hidden.unlink()
    else:
        hidden.write_bytes(hidden_bytes)
    flag_entry = _git(repo, "ls-files", "-v", "--", hidden.name)
    bible.write_bytes(b"visible body edit\n")
    if not missing:
        assert _git(repo, "status", "--porcelain") == "M BIBLE.md"

    preview = registry.execute("vcs_restore", {"confirm": False})
    result = registry.execute("vcs_restore", {"confirm": True})

    if missing and flag == "skip-worktree":
        assert hidden.name not in preview and "matches HEAD" in result, (preview, result)
    else:
        state = "missing" if missing else "unchecked"
        for text in (preview, result):
            assert f"{hidden.name}; held: working entry {state} ({flag})" in text, text
        assert "RESTORE_PARTIAL" in result and "matches HEAD" not in result, result
    assert bible.read_bytes() == original
    if missing:
        assert not hidden.exists()
    else:
        assert hidden.read_bytes() == hidden_bytes
    assert _git(repo, "ls-files", "-v", "--", hidden.name) == flag_entry


@pytest.mark.parametrize("cap,grant,body,admitted", [
    ("", False, True, True), ("pro", False, True, False), ("pro", True, True, True),
    ("light", True, True, False), ("advanced", False, False, True),
])
def test_restore_in_an_acting_copy_uses_admitted_source_and_grant(tmp_path, monkeypatch, cap, grant, body, admitted):
    from ouroboros.contracts.task_constraint import TaskConstraint

    # Only a Cyber installation exposes this entry to an acting child; its task cap is independent.
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    registry, ctx, system, project = _registry(tmp_path)
    ctx.workspace_mode = "self_worktree"
    ctx.task_constraint = TaskConstraint(mode="acting_subagent", surface="self_worktree", write_root=str(project),
                                         protected_paths_grant=grant)
    ctx.task_metadata = {"runtime_mode_cap": cap, "workspace_copy": {
        "execution_root": str(project), "source_is_system_repo": body,
    }}
    base = (project / "BIBLE.md").read_bytes()
    (project / "BIBLE.md").write_bytes(b"child working edit\n")
    (system / "BIBLE.md").write_bytes(b"other checkout\n")

    result = registry.execute("vcs_restore", {"paths": ["BIBLE.md"], "confirm": True})

    if admitted:
        assert "Restored 1 path(s)" in result and (project / "BIBLE.md").read_bytes() == base, result
        assert ("safety-critical" in result) is body  # also covers confirmation without a preview
    else:
        assert ("LIGHT_MODE_BLOCKED" if cap == "light" else "protected_paths_grant") in result, result
        assert (project / "BIBLE.md").read_bytes() == b"child working edit\n"
    assert (system / "BIBLE.md").read_bytes() == b"other checkout\n"


@pytest.mark.parametrize("mode", ["advanced", "pro", "cyber_pro"])
def test_revert_respects_system_mode_and_external_project_authority(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", mode)
    registry, _ctx, system, project = _registry(tmp_path)
    for repo, text in ((system, "system commit\n"), (project, "project commit\n")):
        (repo / "BIBLE.md").write_text(text, encoding="utf-8")
        _git(repo, "add", "BIBLE.md")
        _git(repo, "commit", "-qm", "change Bible")

    system_sha = _git(system, "rev-parse", "HEAD")
    project_sha = _git(project, "rev-parse", "HEAD")
    system_result = registry.execute(
        "vcs_revert", {"root": "system_repo", "sha": system_sha, "confirm": True},
    )
    project_result = registry.execute(
        "vcs_revert", {"sha": project_sha, "confirm": True},
    )

    if mode == "advanced":
        assert "CORE_PROTECTION_BLOCKED" in system_result
        assert _git(system, "rev-parse", "HEAD") == system_sha
        assert (system / "BIBLE.md").read_text(encoding="utf-8") == "system commit\n"
    else:
        assert "New revert commit created" in system_result
        assert (system / "BIBLE.md").read_text(encoding="utf-8") == "system base\n"
    assert "New revert commit created" in project_result
    assert (project / "BIBLE.md").read_text(encoding="utf-8") == "project base\n"


@pytest.mark.parametrize("mode,cap", [("advanced", ""), ("pro", ""), ("cyber_pro", ""),
                                    ("pro", "advanced"), ("cyber_pro", "advanced")])
def test_revert_default_system_binding_keeps_effective_mode(tmp_path, monkeypatch, mode, cap):
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", mode)
    registry, system = _plain_registry(tmp_path)
    registry._ctx.task_metadata = {"runtime_mode_cap": cap}
    (system / "BIBLE.md").write_text("system commit\n", encoding="utf-8")
    _git(system, "add", "BIBLE.md")
    _git(system, "commit", "-qm", "change Bible")
    sha = _git(system, "rev-parse", "HEAD")

    result = registry.execute("vcs_revert", {"sha": sha, "confirm": True})

    blocked = mode == "advanced" or cap == "advanced"
    if blocked:
        assert "CORE_PROTECTION_BLOCKED" in result
        assert _git(system, "rev-parse", "HEAD") == sha
    else:
        assert "New revert commit created" in result
    assert (system / "BIBLE.md").read_text(encoding="utf-8") == ("system commit\n" if blocked else "plain-system base\n")


def test_protected_revert_still_previews_and_requires_a_clean_tree(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    registry, system = _plain_registry(tmp_path)
    (system / "BIBLE.md").write_text("system commit\n", encoding="utf-8")
    _git(system, "commit", "-qam", "change Bible")
    sha = _git(system, "rev-parse", "HEAD")
    preview = registry.execute("vcs_revert", {"sha": sha, "confirm": False})
    assert "Call again with confirm=true" in preview and sha[:8] in preview
    assert _git(system, "rev-parse", "HEAD") == sha
    (system / "plain-system.txt").write_text("uncommitted\n", encoding="utf-8")
    refused = registry.execute("vcs_revert", {"sha": sha, "confirm": True})
    assert "Working directory is not clean" in refused
    assert _git(system, "rev-parse", "HEAD") == sha
    assert (system / "BIBLE.md").read_text(encoding="utf-8") == "system commit\n"


@pytest.mark.parametrize("constraint", ["acting_subagent", "local_readonly_subagent"])
def test_review_exempt_revert_keeps_child_authority(tmp_path, monkeypatch, constraint):
    from ouroboros.contracts.task_constraint import TaskConstraint

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    registry, ctx, system, project = _registry(tmp_path)
    ctx.task_constraint = TaskConstraint(mode=constraint, allow_enable=False,
                                         surface="external_workspace", write_root=str(project))
    sha = _git(system, "rev-parse", "HEAD")
    result = registry.execute("vcs_revert", {"root": "system_repo", "sha": sha, "confirm": True})
    assert f"{constraint.upper()}_BLOCKED" in result
    assert _git(system, "rev-parse", "HEAD") == sha


def test_pull_uses_the_same_selected_binding_as_other_generic_vcs(tmp_path, monkeypatch):
    from ouroboros.tools import git_vcs_ops

    registry, _ctx, system, project = _registry(tmp_path)
    seen = []
    monkeypatch.setattr(
        git_vcs_ops,
        "_ff_pull",
        lambda repo: seen.append(pathlib.Path(repo)) or "pull simulated",
    )

    project_result = registry.execute("vcs_pull_ff", {})
    system_result = registry.execute("vcs_pull_ff", {"root": "system_repo"})

    assert seen == [project, system]
    assert f"root=active_workspace; repo={project}" in project_result
    assert f"root=system_repo; repo={system}" in system_result


@pytest.mark.parametrize("diverged", [False, True], ids=["fast-forward", "diverged"])
def test_pull_fetches_and_only_fast_forwards_the_selected_working_copy(tmp_path, monkeypatch, diverged):
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    registry, _ctx, system, working = _registry(tmp_path)
    origin = _repo(tmp_path / "origin", "project")  # Same immutable base as the working copy.
    _git(working, "remote", "add", "origin", origin.as_uri())
    system_sha = _git(system, "rev-parse", "HEAD")

    if diverged:
        # An ordinary merge could succeed: the two branches edit different files.
        (working / "local.txt").write_text("local work\n", encoding="utf-8")
        local_sha = commit(working)
    (origin / "project.txt").write_text("origin advanced\n", encoding="utf-8")
    origin_sha = commit(origin)
    assert subprocess.check_output(
        ["git", "cat-file", "--batch-check"], cwd=working, input=f"{origin_sha}\n", text=True,
    ).strip() == f"{origin_sha} missing"

    result = registry.execute("vcs_pull_ff", {})

    assert f"root=active_workspace; repo={working}" in result
    assert _git(working, "symbolic-ref", "--short", "HEAD") == "master"
    assert _git(working, "rev-parse", "origin/master") == origin_sha
    if diverged:
        assert "PULL_ERROR" in result
        assert local_sha[:8] in result and origin_sha[:8] in result
        assert _git(working, "rev-parse", "HEAD") == local_sha
        assert (working / "local.txt").read_text(encoding="utf-8") == "local work\n"
        assert (working / "project.txt").read_text(encoding="utf-8") == "base\n"
        assert _git(working, "status", "--porcelain") == ""
    else:
        assert "PULL_ERROR" not in result and origin_sha[:8] in result
        assert _git(working, "rev-parse", "HEAD") == origin_sha
        assert (working / "project.txt").read_text(encoding="utf-8") == "origin advanced\n"
    assert _git(system, "rev-parse", "HEAD") == system_sha
    assert (system / "BIBLE.md").read_text(encoding="utf-8") == "system base\n"


def test_light_mode_uses_selected_vcs_target_and_commit_stays_system_intrinsic(
    tmp_path, monkeypatch,
):
    registry, ctx, system, project = _registry(tmp_path)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "light")
    (project / "project.txt").write_text("project changed\n", encoding="utf-8")
    (system / "system.txt").write_text("system changed\n", encoding="utf-8")

    project_preview = registry.execute("vcs_restore", {"confirm": False})
    system_preview = registry.execute(
        "vcs_restore", {"root": "system_repo", "confirm": False},
    )
    system_commit = registry.execute(
        "commit_reviewed", {"commit_message": "must remain system governed"},
    )
    system_revert = registry.execute(
        "vcs_revert", {"root": "system_repo", "sha": "HEAD", "confirm": False},
    )

    assert "LIGHT_MODE_BLOCKED" not in project_preview
    assert f"root=active_workspace; repo={project}" in project_preview
    assert "LIGHT_MODE_BLOCKED" in system_preview
    assert "LIGHT_MODE_BLOCKED" in system_commit
    assert "LIGHT_MODE_BLOCKED" in system_revert

    project_restore = registry.execute_result("vcs_restore", {"paths": ["project.txt"], "confirm": True})
    assert "Restored 1 path(s)" in project_restore.text, project_restore.text
    linked = tmp_path / "linked"
    _git(system, "worktree", "add", "--detach", str(linked), "HEAD")
    ctx.workspace_root = linked
    ordinary = linked / "system.txt"
    ordinary.write_bytes(b"staged ordinary edit\n")
    _git(linked, "add", "--", ordinary.name)
    ordinary.write_bytes(b"working ordinary edit\n")
    index = _git(linked, "ls-files", "-s", "--", ordinary.name)
    refused = registry.execute_result("vcs_restore", {"paths": [ordinary.name], "confirm": True})
    assert refused.code == "LIGHT_MODE_BLOCKED", refused.text
    assert ordinary.read_bytes() == b"working ordinary edit\n"
    assert _git(linked, "ls-files", "-s", "--", ordinary.name) == index


def test_workspace_focus_exposes_but_does_not_retarget_system_review_lifecycle(tmp_path):
    import inspect

    from ouroboros.tools import git as git_tools, preflight_review

    registry, _ctx, _system, _project = _registry(tmp_path)
    assert registry.get_schema_by_name("preflight_review") is not None
    assert registry.get_schema_by_name("commit_reviewed") is not None
    assert 'root="system_repo"' in inspect.getsource(preflight_review._handle_preflight_review)
    assert "ctx.repo_dir" in inspect.getsource(git_tools._repo_commit_push)
