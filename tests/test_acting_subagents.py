"""Tests for mutative ("acting") subagents: authority, fail-closed profile,
registry gating, worktree lifecycle, spawn gate, and patch integration."""

import json
import pathlib
import subprocess
from types import SimpleNamespace

import pytest

from ouroboros.contracts.task_constraint import (
    VALID_WRITE_SURFACES,
    TaskConstraint,
    normalize_task_constraint,
)
from ouroboros.tool_access import active_tool_profile
from ouroboros.tool_capabilities import ACTING_SUBAGENT_MODE, ACTING_SUBAGENT_TOOL_NAMES, META_TOOL_NAMES
from ouroboros.runtime_mode_policy import mode_allows_protected_write
from ouroboros.tool_policy import initial_tool_schemas
from ouroboros.tools.registry import ToolContext, ToolRegistry
from ouroboros import genesis_project, subagent_worktrees as sw
from tests._store_shared import seed_result
from tests._workspace_git import capture_manifest_fields, git_repository, publish_capture


def _git(repo, *args, check=True, text=True):
    return subprocess.run(["git", *args], cwd=str(repo), capture_output=True, text=text, check=check)


def _init_repo(path: pathlib.Path, files: dict) -> str:
    git_repository(path, unborn=True, identity=True)
    for rel, content in files.items():
        fp = path / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
    _git(path, "add", "-A")
    _git(path, "commit", "-q", "-m", "init")
    return _git(path, "rev-parse", "HEAD").stdout.strip()


# 1. TaskConstraint normalization
def test_acting_constraint_normalize_forces_invariants():
    c = normalize_task_constraint({
        "mode": "acting_subagent",
        "surface": "self_worktree",
        "write_root": "/tmp/wt",
        "base_sha": "abc",
        "protected_paths_grant": True,
        "external_tool_grants": ["mcp_x", "", "  "],
        "allow_enable": True,
        "allow_review": True,
    })
    assert c.mode == ACTING_SUBAGENT_MODE
    assert c.surface == "self_worktree"
    assert c.allow_enable is False and c.allow_review is False
    assert c.parent_only_commit is True
    assert c.external_tool_grants == ("mcp_x",)
    assert c.return_kind == "workspace_patch"


def test_acting_constraint_invalid_surface_blanked():
    c = normalize_task_constraint({"mode": "acting_subagent", "surface": "bogus"})
    assert c.mode == ACTING_SUBAGENT_MODE
    assert c.surface == ""


def test_acting_constraint_instance_repins_flags():
    c = normalize_task_constraint(TaskConstraint(mode="acting_subagent", allow_enable=True, allow_review=True))
    assert c.allow_enable is False and c.allow_review is False and c.parent_only_commit is True


# 2. Fail-closed profile (the core safety invariant)
def _profile_ctx(tmp_path, *, constraint=None, metadata=None):
    repo = tmp_path / "repo"; repo.mkdir(exist_ok=True)
    drive = tmp_path / "data"; drive.mkdir(exist_ok=True)
    return ToolContext(
        repo_dir=repo, drive_root=drive,
        task_constraint=constraint,
        task_metadata=metadata or {},
    )


def test_profile_acting_valid_surface(tmp_path):
    ctx = _profile_ctx(tmp_path, constraint=TaskConstraint(mode="acting_subagent", surface="self_worktree"))
    assert active_tool_profile(ctx) == "acting_subagent"


def test_profile_acting_invalid_surface_fails_closed(tmp_path):
    ctx = _profile_ctx(tmp_path, constraint=TaskConstraint(mode="acting_subagent", surface=""))
    assert active_tool_profile(ctx) == "local_readonly_subagent"


def test_profile_readonly(tmp_path):
    ctx = _profile_ctx(tmp_path, constraint=TaskConstraint(mode="local_readonly_subagent"))
    assert active_tool_profile(ctx) == "local_readonly_subagent"


def test_profile_subagent_without_constraint_fails_closed(tmp_path):
    # Delegated subagent with a missing constraint must NEVER inherit self_modification.
    ctx = _profile_ctx(tmp_path, constraint=None, metadata={"delegation_role": "subagent"})
    assert active_tool_profile(ctx) == "local_readonly_subagent"


def test_profile_normal_task_is_self_modification(tmp_path):
    ctx = _profile_ctx(tmp_path, constraint=None, metadata={})
    assert active_tool_profile(ctx) == "self_modification"


def _enable_cyber_mode_for_test(monkeypatch):
    import ouroboros.config as config
    import ouroboros.runtime_mode_policy as policy
    import ouroboros.settings_scales as scales

    monkeypatch.setattr(scales, "VALID_RUNTIME_MODES", (*scales.VALID_RUNTIME_MODES, "cyber_pro"))
    monkeypatch.setattr(config, "VALID_RUNTIME_MODES", (*config.VALID_RUNTIME_MODES, "cyber_pro"))
    monkeypatch.setitem(policy._RUNTIME_MODE_RANK, "cyber_pro", 3)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")


def test_cyber_acting_child_inherits_owner_resource_matrix(tmp_path, monkeypatch):
    from ouroboros.tool_access import decide_tool_access

    _enable_cyber_mode_for_test(monkeypatch)
    ctx = _profile_ctx(
        tmp_path,
        constraint=TaskConstraint(mode="acting_subagent", surface="external_workspace"),
    )
    assert active_tool_profile(ctx) == "acting_subagent"
    assert decide_tool_access(
        profile="acting_subagent", root="user_files", operation="write",
    ).allow
    assert decide_tool_access(
        profile="acting_subagent", root="task_drive", operation="shell",
    ).allow
    assert not decide_tool_access(
        profile="local_readonly_subagent", root="user_files", operation="write",
    ).allow


def test_cyber_acting_child_can_use_owner_credential_file_path(tmp_path, monkeypatch):
    from ouroboros.tool_access_user_files import user_files_path_block_reason

    _enable_cyber_mode_for_test(monkeypatch)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(home))
    ctx = _profile_ctx(
        tmp_path,
        constraint=TaskConstraint(mode="acting_subagent", surface="external_workspace"),
    )
    credential = home / ".ssh" / "id_rsa"
    credential.parent.mkdir()
    credential.write_text("owner key", encoding="utf-8")
    assert user_files_path_block_reason(ctx, credential, operation="write") == ""
    readonly_root = tmp_path / "readonly"
    readonly_root.mkdir()
    readonly = _profile_ctx(
        readonly_root,
        constraint=TaskConstraint(mode="local_readonly_subagent"),
    )
    assert user_files_path_block_reason(readonly, credential, operation="write")


def test_cyber_acting_registry_exposes_review_skill_and_runtime_tools(tmp_path, monkeypatch):
    _enable_cyber_mode_for_test(monkeypatch)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    ctx = _profile_ctx(
        tmp_path,
        constraint=TaskConstraint(
            mode="acting_subagent", surface="external_workspace", write_root=str(workspace),
        ),
    )
    reg = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    reg._ctx = ctx

    standing = {schema["function"]["name"] for schema in initial_tool_schemas(reg)}
    assert "call_tool" in standing
    schemas = {
        item["function"]["name"] for item in reg.schemas()
        if item.get("function")
    }
    assert {"review_status", "plan_task", "skill_review", "skill_exec", "toggle_evolution", "commit_reviewed"} <= schemas
    assert reg.get_schema_by_name("review_status") is not None
    assert "TOOL_ACCESS_BLOCKED" not in reg.execute("review_status", {})


# 3. Registry gating for acting subagents
def _acting_registry(tmp_path, *, surface="self_worktree", grant=False, grants=()):
    repo = tmp_path / "repo"; repo.mkdir(exist_ok=True)
    drive = tmp_path / "data"; drive.mkdir(exist_ok=True)
    worktree = tmp_path / "wt"; worktree.mkdir(exist_ok=True)
    ctx = ToolContext(
        repo_dir=repo, drive_root=drive,
        workspace_root=str(worktree), workspace_mode=surface,
        task_constraint=TaskConstraint(
            mode="acting_subagent", surface=surface, write_root=str(worktree),
            protected_paths_grant=grant, external_tool_grants=tuple(grants),
        ),
    )
    reg = ToolRegistry(repo_dir=repo, drive_root=drive)
    reg._ctx = ctx
    return reg, ctx, worktree


def test_acting_blocks_commit(tmp_path):
    reg, _ctx, _wt = _acting_registry(tmp_path)
    out = reg.execute("commit_reviewed", {"message": "x"})
    assert "ACTING_SUBAGENT_BLOCKED" in out


def test_acting_allows_write_in_worktree(tmp_path):
    reg, _ctx, worktree = _acting_registry(tmp_path)
    out = reg.execute("write_file", {"root": "active_workspace", "path": "feature.txt", "content": "hi\n"})
    assert "ACTING_SUBAGENT_BLOCKED" not in out
    assert (worktree / "feature.txt").read_text(encoding="utf-8") == "hi\n"


def test_acting_protected_write_blocked_without_pro_grant(tmp_path):
    reg, _ctx, _wt = _acting_registry(tmp_path, surface="self_worktree", grant=False)
    out = reg.execute("write_file", {"root": "active_workspace", "path": "ouroboros/safety.py", "content": "x\n"})
    # advanced (default) + no grant => protected block, regardless of grant.
    assert "protected" in out.lower() or "PROTECTED" in out


@pytest.mark.parametrize(("mode", "grant", "written"), [
    ("pro", False, False), ("pro", True, True), ("cyber_pro", False, True),
])
def test_acting_protected_write_follows_the_one_rule(tmp_path, monkeypatch, mode, grant, written):
    """The dispatcher reads the same ``protected_write_admitted`` as the integration doors: Pro needs the
    child's own grant, Cyber Pro none (11.09, capability parity), so the doors' answers can no longer differ."""
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", mode)
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **kw: (True, ""))
    reg, _ctx, worktree = _acting_registry(tmp_path, surface="self_worktree", grant=grant)
    (worktree / "ouroboros").mkdir(exist_ok=True)
    out = reg.execute("write_file", {"root": "active_workspace", "path": "ouroboros/safety.py", "content": "x\n"})
    assert ("CORE_PROTECTION_BLOCKED" in out) is not written, out
    assert (worktree / "ouroboros" / "safety.py").exists() is written, out
    if not written:  # the mode admits the path; what is missing is the grant its parent gives
        assert "this helper has no grant for it" in out and "protected_paths_grant=true" in out and "Switch to" not in out, out


def test_protected_write_guard_covers_redundant_root_prefix(tmp_path, monkeypatch):
    """Redundant repo-basename prefixes must use dispatch's protected-path normalization."""
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    base = tmp_path / "repo"
    (base / "ouroboros").mkdir(parents=True)
    (base / "BIBLE.md").write_text("# real\n", encoding="utf-8")
    (base / "ouroboros" / "safety.py").write_text("# real\n", encoding="utf-8")
    reg = ToolRegistry(repo_dir=base, drive_root=tmp_path / "data")
    (tmp_path / "data").mkdir(exist_ok=True)
    reg.set_context(ToolContext(repo_dir=base, drive_root=tmp_path / "data"))

    for path in ("repo/BIBLE.md", "BIBLE.md", "repo/ouroboros/safety.py", "ouroboros/safety.py"):
        out = reg.execute("write_file", {"root": "active_workspace", "path": path, "content": "HACK"})
        assert "CORE_PROTECTION_BLOCKED" in out or "protected" in out.lower(), f"{path} not blocked: {out[:80]}"
    # The real protected files were never overwritten.
    assert (base / "BIBLE.md").read_text() == "# real\n"
    assert (base / "ouroboros" / "safety.py").read_text() == "# real\n"
    # A genuinely non-protected redundant-prefix write still succeeds.
    ok = reg.execute("write_file", {"root": "active_workspace", "path": "repo/notes.txt", "content": "hi\n"})
    assert "Written" in ok or "written" in ok


def test_shrink_guard_covers_redundant_root_prefix(tmp_path, monkeypatch):
    """Redundant repo-basename prefixes must preserve the tracked-file shrink guard."""
    import subprocess

    from ouroboros.tools.registry import ToolContext, ToolRegistry

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    base = tmp_path / "repo"
    git_repository(base, unborn=True)
    (base / "large.py").write_text("\n".join(f"line {i}" for i in range(300)), encoding="utf-8")
    subprocess.run(["git", "add", "large.py"], cwd=base, check=True, capture_output=True)
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-m", "i"],
                   cwd=base, check=True, capture_output=True)
    reg = ToolRegistry(repo_dir=base, drive_root=tmp_path / "d")
    (tmp_path / "d").mkdir(exist_ok=True)
    reg.set_context(ToolContext(repo_dir=base, drive_root=tmp_path / "d"))

    out = reg.execute("write_file", {"root": "active_workspace", "path": "repo/large.py", "content": "tiny\n"})
    assert "WRITE_BLOCKED" in out or "%" in out  # shrink guard fired
    assert len((base / "large.py").read_text(encoding="utf-8")) > 1000  # original NOT truncated


def test_acting_tool_visibility_is_acting_set(tmp_path):
    reg, _ctx, _wt = _acting_registry(tmp_path)
    # The actor's permitted capability catalog is the acting set less compat aliases and hidden legacy doors;
    # its first request carries the standing subset plus call_tool so cold acting tools stay callable round 1.
    all_names = {schema["function"]["name"] for schema in reg.schemas()}
    names = {schema["function"]["name"] for schema in initial_tool_schemas(reg)}
    aliases = {entry.name for entry in reg._entries.values() if entry.alias_for} | {"call_mcp_tool"}
    # The schema selectors ride every role (#1860): they load schemas and grant nothing.
    assert META_TOOL_NAMES <= names and "call_tool" in names
    assert all_names == (set(ACTING_SUBAGENT_TOOL_NAMES) | META_TOOL_NAMES) - aliases
    assert names <= all_names
    assert "commit_reviewed" not in all_names
    assert "integrate_subagent_patch" in all_names


# 4. Worktree lifecycle
def test_worktree_provision_remove(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    head = _init_repo(repo, {"a.txt": "hi\n"})
    data = tmp_path / "data"; data.mkdir()
    wtroot = tmp_path / "wtroot"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    h = sw.provision_worktree(repo_dir=repo, task_id="t1", worktree_root=wtroot, data_dir=data)
    assert pathlib.Path(h.path).exists()
    assert h.base_sha == head
    assert sw.list_worktrees(data_dir=data)[0]["task_id"] == "t1"
    assert sw.remove_worktree(task_id="t1", worktree_root=wtroot, data_dir=data)
    assert not pathlib.Path(h.path).exists()
    assert sw.list_worktrees(data_dir=data) == []


def test_worktree_root_isolation_guard(tmp_path):
    repo = tmp_path / "repo"
    _init_repo(repo, {"a.txt": "hi\n"})
    with pytest.raises(ValueError):
        sw.provision_worktree(repo_dir=repo, task_id="t", worktree_root=repo / "inside", data_dir=tmp_path / "d")


def test_worktree_prune_guards_outside_root(tmp_path):
    # A record pointing OUTSIDE the worktree root (corrupt, or left by a root that moved) must
    # never cause deletion, even once its task is proven over. Nor is it forgotten (#1239): the
    # record stays with a removal stamp, and the next pass of this process does not retry it.
    from ouroboros.task_results import write_task_result
    repo = tmp_path / "repo"
    _init_repo(repo, {"a.txt": "hi\n"})
    data = tmp_path / "data"; data.mkdir()
    wtroot = tmp_path / "wtroot"
    outside = tmp_path / "precious"; outside.mkdir()
    (outside / "keep.txt").write_text("x", encoding="utf-8")
    sw._put_record({"task_id": "evil", "path": str(outside), "branch": "", "repo_dir": str(repo),
                    "created_at": 0.0}, data_dir=data)
    write_task_result(data, "evil", "completed")
    report = sw.prune_orphans(worktree_root=wtroot, data_dir=data, retention_days=0, live=lambda _task: False)
    assert outside.exists() and (outside / "keep.txt").exists()  # guard prevented deletion
    assert report == {"removed": 0, "kept": 1}
    (row,) = sw.list_worktrees(data_dir=data)
    assert row["path"] == str(outside) and row.get("removal_failed")
    assert sw.prune_orphans(worktree_root=wtroot, data_dir=data, retention_days=0,
                            live=lambda _task: False) == {"removed": 0, "kept": 1}


def test_worktree_prune_missing(tmp_path):
    repo = tmp_path / "repo"
    _init_repo(repo, {"a.txt": "hi\n"})
    data = tmp_path / "data"; data.mkdir()
    wtroot = tmp_path / "wtroot"
    h = sw.provision_worktree(repo_dir=repo, task_id="t2", worktree_root=wtroot, data_dir=data)
    import shutil
    from ouroboros.task_results import write_task_result
    shutil.rmtree(h.path)
    # A missing checkout is forgotten only once its task is proven over (C10: terminal row, negative probe).
    kept = sw.prune_orphans(worktree_root=wtroot, data_dir=data, retention_days=9999, live=lambda _task: True)
    assert kept["removed"] == 0 and kept["kept"] == 1
    write_task_result(data, "t2", "completed")
    res = sw.prune_orphans(worktree_root=wtroot, data_dir=data, retention_days=9999, live=lambda _task: False)
    assert res["removed"] == 1 and res["kept"] == 0


# 5. control._build_acting_constraint
def test_build_acting_constraint_toggle(monkeypatch):
    from ouroboros.tools.control import _build_acting_constraint
    monkeypatch.setenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "false")
    err = _build_acting_constraint(write_surface="self_worktree", write_root="", protected_paths_grant=False, external_tool_grants=None, parent_workspace_root="")
    assert isinstance(err, str) and "MUTATIVE_SUBAGENTS_DISABLED" in err
    monkeypatch.setenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "true")
    c = _build_acting_constraint(write_surface="self_worktree", write_root="", protected_paths_grant=False, external_tool_grants=["x"], parent_workspace_root="")
    assert isinstance(c, dict) and c["mode"] == ACTING_SUBAGENT_MODE and c["external_tool_grants"] == ["x"]


def test_build_acting_constraint_bad_surface(monkeypatch):
    from ouroboros.tools.control import _build_acting_constraint
    monkeypatch.setenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "true")
    err = _build_acting_constraint(write_surface="bogus", write_root="", protected_paths_grant=False, external_tool_grants=None, parent_workspace_root="")
    assert isinstance(err, str) and "write_surface" in err


def test_build_acting_external_requires_root(monkeypatch):
    from ouroboros.tools.control import _build_acting_constraint
    monkeypatch.setenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "true")
    err = _build_acting_constraint(write_surface="external_workspace", write_root="", protected_paths_grant=False, external_tool_grants=None, parent_workspace_root="")
    assert isinstance(err, str) and "external_workspace" in err


# 6. events._resolve_subagent_constraint (authoritative gate + provisioning)
def test_resolve_readonly_passthrough(tmp_path):
    from supervisor.events import _resolve_subagent_constraint
    ctx = SimpleNamespace(REPO_DIR=tmp_path / "repo")
    c, wr, wm, detail = _resolve_subagent_constraint(
        ctx, tid="t", requested_constraint={"mode": "local_readonly_subagent"},
        workspace_root="", workspace_mode="", base_sha="", parent_task_id="",
    )
    assert c["mode"] == "local_readonly_subagent" and detail == ""


def test_resolve_acting_disabled_rejects(tmp_path, monkeypatch):
    from supervisor.events import _resolve_subagent_constraint
    monkeypatch.setenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "false")
    ctx = SimpleNamespace(REPO_DIR=tmp_path / "repo")
    c, wr, wm, detail = _resolve_subagent_constraint(
        ctx, tid="t", requested_constraint={"mode": "acting_subagent", "surface": "self_worktree"},
        workspace_root="", workspace_mode="", base_sha="", parent_task_id="",
    )
    assert c["mode"] == "local_readonly_subagent" and "disabled" in detail.lower()


def test_resolve_acting_self_worktree_provisions(tmp_path, monkeypatch):
    from supervisor.events import _resolve_subagent_constraint
    repo = tmp_path / "repo"
    _init_repo(repo, {"a.txt": "hi\n"})
    monkeypatch.setenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "true")
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(tmp_path / "wtroot"))
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "data"))
    ctx = SimpleNamespace(REPO_DIR=repo)
    c, wr, wm, detail = _resolve_subagent_constraint(
        ctx, tid="tw", requested_constraint={"mode": "acting_subagent", "surface": "self_worktree"},
        workspace_root="", workspace_mode="", base_sha="", parent_task_id="p",
    )
    assert detail == ""
    assert c["mode"] == "acting_subagent" and c["surface"] == "self_worktree"
    assert wr and pathlib.Path(wr).exists() and wm == "self_worktree"
    assert c["write_root"] == wr and c["base_sha"]


def test_reject_cleans_up_provisioned_worktree(tmp_path, monkeypatch):
    from supervisor.events import _resolve_subagent_constraint, _cleanup_rejected_worktree
    repo = tmp_path / "repo"
    _init_repo(repo, {"a.txt": "hi\n"})
    monkeypatch.setenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "true")
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(tmp_path / "wtroot"))
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "data"))
    ctx = SimpleNamespace(REPO_DIR=repo)
    c, wr, wm, detail = _resolve_subagent_constraint(
        ctx, tid="leak1", requested_constraint={"mode": "acting_subagent", "surface": "self_worktree"},
        workspace_root="", workspace_mode="", base_sha="", parent_task_id="p",
    )
    assert pathlib.Path(wr).exists()  # provisioned
    # A later rejection gate fires -> _reject_schedule_task tears the worktree down.
    _cleanup_rejected_worktree("leak1", {"task_constraint": c})
    assert not pathlib.Path(wr).exists()  # no leak


# 7. integrate_subagent_patch
def _make_child_patch(target_repo: pathlib.Path, drive: pathlib.Path, child_id: str, rel: str, new_content: str, parent_task_id: str = "parent1", surface: str = ""):
    """Produce a real workspace.patch + manifest + lineage task_result for ``rel``."""
    from ouroboros.artifacts import task_artifact_dir_path
    from hashlib import sha256
    (target_repo / rel).parent.mkdir(parents=True, exist_ok=True)
    original = (target_repo / rel).read_text(encoding="utf-8") if (target_repo / rel).exists() else ""
    (target_repo / rel).write_text(new_content, encoding="utf-8")
    patch = _git(target_repo, "diff", "--binary", "HEAD", "--", text=False).stdout
    # revert working tree so the patch can be applied fresh by the tool
    _git(target_repo, "checkout", "--", rel) if original else (target_repo / rel).unlink()
    art = task_artifact_dir_path(drive, child_id, create=True)
    # Mirror production (headless.write workspace.patch): write the exact bytes we
    # hash. write_text() would translate "\n" -> "\r\n" on Windows, so the file's
    # sha256 (read back as bytes by the integrate tool) would diverge from the
    # manifest digest and trip INTEGRATE_PATCH_CORRUPT. Binary write keeps parity.
    patch_bytes = patch
    (art / "workspace.patch").write_bytes(patch_bytes)
    digest = sha256(patch_bytes).hexdigest()
    manifest = {
        "schema_version": 1, "status": "ready_with_changes",
        "patch_name": "workspace.patch", "sha256": digest,
        "tracked_changed": [rel] if original else [], "untracked_included": [] if original else [rel],
        "diffstat": f"{rel} | 1 +",
    }
    (art / "workspace_patch.json").write_text(json.dumps(manifest), encoding="utf-8")
    result = {
        "_schema_version": 1,
        "id": child_id,
        "task_id": child_id,
        "parent_task_id": parent_task_id,
        "root_task_id": parent_task_id,
        "delegation_role": "subagent",
        "status": "done",
    }
    if surface:
        result["task_constraint"] = {"mode": "acting_subagent", "surface": surface}
    seed_result(drive, child_id, result)
    return art


def _publish_external_child(drive, child_id, workspace, base):
    _, manifest = publish_capture(drive, {
        "id": child_id, "parent_task_id": "parent-ext", "root_task_id": "parent-ext", "delegation_role": "subagent",
        "workspace_root": str(workspace), "workspace_mode": "external",
        "task_constraint": {"mode": "acting_subagent", "surface": "external_workspace",
                            "write_root": str(workspace), "base_sha": base},
    })
    assert manifest["status"] == "ready_with_changes", manifest


def _integrate_ctx(target_repo, drive, **constraint_kw):
    tc = TaskConstraint(**constraint_kw) if constraint_kw else None
    return ToolContext(repo_dir=target_repo, drive_root=drive, task_constraint=tc, task_id="parent1")


def test_integrate_apply_happy(tmp_path):
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch
    from ouroboros.task_results import load_task_result
    from ouroboros.task_status import load_effective_task_result
    repo = tmp_path / "repo"
    _init_repo(repo, {"a.txt": "hi\n"})
    drive = tmp_path / "data"; drive.mkdir()
    _make_child_patch(repo, drive, "child1", "a.txt", "hi\nworld\n")
    ctx = _integrate_ctx(repo, drive)
    out = _integrate_subagent_patch(ctx, task_id="child1", reason="best of N")
    assert "Integrated subagent patch" in out
    assert out.endswith("\nDecision recorded: integrated; no separate tree_note is needed."), out
    assert (repo / "a.txt").read_text(encoding="utf-8") == "hi\nworld\n"
    # verdict artifact written
    from ouroboros.artifacts import task_artifact_dir_path
    vp = task_artifact_dir_path(drive, "parent1") / "subagent_patch_verdict_child1.json"
    assert vp.exists() and json.loads(vp.read_text())["outcome"] == "applied"
    assert "child_result_disposition" not in (load_task_result(drive, "child1") or {})
    child = load_effective_task_result(drive, "child1")
    assert child.get("child_result_disposition") == "integrated"
    assert len(str(child.get("child_result_disposition_sha256") or "")) == 64


def test_integrate_discloses_capture_excluded_files(tmp_path):
    """#447 C2: integration success must disclose per-file capture exclusions."""
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch

    repo = tmp_path / "repo"
    _init_repo(repo, {"a.txt": "hi\n"})
    drive = tmp_path / "data"; drive.mkdir()
    art = _make_child_patch(repo, drive, "child1", "a.txt", "hi\nworld\n")
    manifest = json.loads((art / "workspace_patch.json").read_text(encoding="utf-8"))
    manifest["sensitive_blocked"] = [
        {"path": "token_report.json", "reason": "credential-like filename"},
    ]
    manifest["untracked_excluded"] = [
        {"path": "fixtures/dummy_key.pem", "reason": "private key material"},
    ]
    (art / "workspace_patch.json").write_text(json.dumps(manifest), encoding="utf-8")

    out = _integrate_subagent_patch(_integrate_ctx(repo, drive), task_id="child1", reason="best of N")

    assert "Integrated subagent patch" in out
    assert "EXCLUDED from this patch by capture policy" in out, out[:400]
    assert "token_report.json (credential-like filename)" in out
    assert "fixtures/dummy_key.pem (private key material)" in out


def test_reject_branch_also_discloses_exclusions(tmp_path):
    """#447 R2-B: a run whose ONLY output was excluded files reads as no-changes/rejected - those branches must disclose the exclusions too, or the sole copy vanishes behind an affirmative nothing-happened line."""
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch

    repo = tmp_path / "repo"
    _init_repo(repo, {"a.txt": "hi\n"})
    drive = tmp_path / "data"; drive.mkdir()
    art = _make_child_patch(repo, drive, "child1", "a.txt", "hi\nworld\n")
    manifest = json.loads((art / "workspace_patch.json").read_text(encoding="utf-8"))
    manifest["sensitive_blocked"] = [{"path": "token_report.json", "reason": "credential-like filename"}]
    (art / "workspace_patch.json").write_text(json.dumps(manifest), encoding="utf-8")

    out = _integrate_subagent_patch(
        _integrate_ctx(repo, drive), task_id="child1", decision="reject", reason="not needed",
    )
    assert "Rejected subagent patch" in out, out[:300]
    assert "EXCLUDED from this patch by capture policy" in out, out[:400]


def test_integrate_empty_result_succeeds_unless_capture_left_a_file_out(tmp_path):
    """Nothing to apply is no failure: the call succeeds and records the decision it carries. A file the capture policy
    left out means the empty patch is not the whole result, and an older manifest's ``ready`` may still carry a patch:
    there the warning stays and nothing is decided."""
    from ouroboros.task_status import load_effective_task_result
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch
    from ouroboros.tools.tool_result import LegacyTextResultAdapter

    repo = tmp_path / "repo"
    _init_repo(repo, {"a.txt": "hi\n"})
    drive = tmp_path / "data"; drive.mkdir()
    left_out = [{"path": "token_report.json", "reason": "credential-like filename"}]
    for child_id, status, excluded in (("clean", "ready_no_changes", []), ("partial", "ready_no_changes", left_out),
                                       ("older", "ready", [])):
        art = _make_child_patch(repo, drive, child_id, "a.txt", "hi\nworld\n")
        manifest = {**json.loads((art / "workspace_patch.json").read_text(encoding="utf-8")), "status": status}
        if status == "ready_no_changes":
            (art / "workspace.patch").unlink()
            manifest.update(sha256="", patch_size=0, tracked_changed=[], diffstat="", sensitive_blocked=excluded)
        (art / "workspace_patch.json").write_text(json.dumps(manifest), encoding="utf-8")
        out = _integrate_subagent_patch(_integrate_ctx(repo, drive), task_id=child_id)
        typed = LegacyTextResultAdapter.from_text("integrate_subagent_patch", out)
        decision = load_effective_task_result(drive, child_id).get("child_result_disposition")
        if child_id != "clean":
            assert (typed.status, typed.code, decision) == ("blocked", "INTEGRATION_BLOCKED", None), out
            assert out.startswith("⚠️ INTEGRATE_NO_CHANGES") and ("token_report.json" in out) == bool(excluded), out
        else:
            assert (typed.status, typed.code, decision) == ("ok", "OK", "integrated"), out
            assert out.startswith("OK: child clean has no changes to apply.") and "Decision recorded: integrated" in out, out
    assert (repo / "a.txt").read_text(encoding="utf-8") == "hi\n"


def test_integrate_reject_records_verdict(tmp_path):
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch
    from ouroboros.task_results import load_task_result
    from ouroboros.task_status import load_effective_task_result
    repo = tmp_path / "repo"
    _init_repo(repo, {"a.txt": "hi\n"})
    drive = tmp_path / "data"; drive.mkdir()
    _make_child_patch(repo, drive, "child2", "a.txt", "hi\nx\n")
    ctx = _integrate_ctx(repo, drive)
    out = _integrate_subagent_patch(ctx, task_id="child2", decision="reject", reason="worse")
    assert "Rejected subagent patch" in out
    assert (repo / "a.txt").read_text(encoding="utf-8") == "hi\n"  # unchanged
    assert "child_result_disposition" not in (load_task_result(drive, "child2") or {})
    child = load_effective_task_result(drive, "child2")
    assert child.get("child_result_disposition") == "irrelevant"


@pytest.mark.parametrize(("mode", "caller", "applies"), [
    ("advanced", "parent", False), ("advanced", "acting", False), ("pro", "acting", False), ("pro", "granted", True),
    # Owner decision 6A (21.11.2026): Cyber Pro holds the dispatcher's rule here too. The acting child that may
    # write ouroboros/safety.py itself applies its nested child's patch to it without a grant of its own.
    ("cyber_pro", "acting", True),
    # ...while a consciousness Act/Observe tree stays capped to light on any install.
    ("cyber_pro", "capped", False),
])
def test_integrate_protected_refusal_names_its_actual_cause(tmp_path, monkeypatch, mode, caller, applies):
    """The door reads the dispatcher's own protected-path rule (``workspace_copies.protected_write_admitted``):
    Pro admits protected paths with the applying task's own protected_paths_grant, Cyber Pro without one;
    advanced and a tree capped to light refuse. What the refusal used to protect in Cyber Pro (a nested
    child's changes reaching protected files without the delegator's own look) is the cost the owner accepted.
    #2734: a missing grant is named as the integrating task's own, never as a mode to switch to, and the
    captured result stays for its parent; a mode refusal keeps the policy's advice."""
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", mode)
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch
    repo = tmp_path / "repo"
    _init_repo(repo, {"ouroboros/safety.py": "X = 1\n"})
    drive = tmp_path / "data"; drive.mkdir()
    _make_child_patch(repo, drive, "child3", "ouroboros/safety.py", "X = 2\n")
    acting = {} if caller == "parent" else {"mode": ACTING_SUBAGENT_MODE, "surface": "self_worktree",
                                            "protected_paths_grant": caller == "granted"}
    ctx = _integrate_ctx(repo, drive, **acting)
    if caller == "capped":
        ctx.task_metadata = {"initiator": "consciousness", "consciousness_autonomy": "act", "runtime_mode_cap": "light"}
    out = _integrate_subagent_patch(ctx, task_id="child3")
    if applies:
        assert "Integrated subagent patch" in out, out
        assert (repo / "ouroboros/safety.py").read_text(encoding="utf-8") == "X = 2\n"
        return
    assert out.startswith("⚠️ CORE_PROTECTION_BLOCKED") and "ouroboros/safety.py" in out, out
    assert ("protected_paths_grant" in out) == (caller in ("acting", "capped")), out
    assert ("Switch to runtime_mode" in out) == (caller == "parent"), out
    if caller in ("acting", "capped"):
        shown = "light" if caller == "capped" else mode
        assert f"runtime_mode={shown!r}" in out and "kept unapplied" in out and "your parent" in out, out
    from ouroboros.task_status import load_effective_task_result
    assert not load_effective_task_result(drive, "child3").get("child_result_disposition")  # the result stays
    assert (repo / "ouroboros/safety.py").read_text(encoding="utf-8") == "X = 1\n"  # unchanged


def test_integrate_corrupt_sha_refused(tmp_path):
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch
    repo = tmp_path / "repo"
    _init_repo(repo, {"a.txt": "hi\n"})
    drive = tmp_path / "data"; drive.mkdir()
    art = _make_child_patch(repo, drive, "child4", "a.txt", "hi\nz\n")
    manifest = json.loads((art / "workspace_patch.json").read_text())
    manifest["sha256"] = "deadbeef"
    (art / "workspace_patch.json").write_text(json.dumps(manifest), encoding="utf-8")
    ctx = _integrate_ctx(repo, drive)
    out = _integrate_subagent_patch(ctx, task_id="child4")
    assert "INTEGRATE_PATCH_CORRUPT" in out


def test_mode_allows_protected_write_matrix():
    assert mode_allows_protected_write("pro") is True
    assert mode_allows_protected_write("advanced") is False
    assert mode_allows_protected_write("light") is False


# 8. Adversarial round-1 fixes: ext/MCP schema deny-by-default + top-only target
def test_acting_schemas_subset_of_acting_set(tmp_path):
    reg, _ctx, _wt = _acting_registry(tmp_path, grants=("mcp_foo",))
    names = {s["function"]["name"] for s in reg.schemas()}
    # No first-party tool outside the acting set and its selectors; ungranted ext/MCP never leak.
    assert names <= set(ACTING_SUBAGENT_TOOL_NAMES) | META_TOOL_NAMES
    assert reg._acting_tool_grants() == {"mcp_foo"}


def test_integrate_acting_rejects_foreign_target_root(tmp_path):
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch
    live = tmp_path / "live"
    _init_repo(live, {"a.txt": "hi\n"})
    worktree = tmp_path / "wt"
    _init_repo(worktree, {"a.txt": "hi\n"})
    drive = tmp_path / "data"; drive.mkdir()
    _make_child_patch(worktree, drive, "gc1", "a.txt", "hi\nx\n", parent_task_id="acting_parent")
    ctx = ToolContext(
        repo_dir=live, drive_root=drive, workspace_root=str(worktree), workspace_mode="self_worktree",
        task_constraint=TaskConstraint(mode="acting_subagent", surface="self_worktree", write_root=str(worktree)),
        task_id="acting_parent",
    )
    out = _integrate_subagent_patch(ctx, task_id="gc1", target_root=str(live))
    assert "INTEGRATE_TARGET_FORBIDDEN" in out
    assert (live / "a.txt").read_text(encoding="utf-8") == "hi\n"  # live repo untouched


def test_integrate_self_worktree_patch_refused_under_external_workspace(tmp_path):
    """A self-worktree patch targets the system repo, never an external workspace."""
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch
    system_repo = tmp_path / "system_repo"
    _init_repo(system_repo, {"a.txt": "hi\n"})
    workspace = tmp_path / "workspace"
    _init_repo(workspace, {"app.txt": "x\n"})
    drive = tmp_path / "data"; drive.mkdir()
    _make_child_patch(system_repo, drive, "childw", "a.txt", "hi\npatched\n", surface="self_worktree")
    ctx = ToolContext(
        repo_dir=system_repo, drive_root=drive, task_id="parent1",
        workspace_root=str(workspace), workspace_mode="external",
    )
    out = _integrate_subagent_patch(ctx, task_id="childw")
    assert "INTEGRATE_SELF_WORKTREE_UNDER_WORKSPACE" in out
    assert not (workspace / "a.txt").exists()  # nothing applied into the workspace
    # A nested acting parent integrating into its OWN self_worktree stays allowed
    # (top-only routing): same child surface, workspace_mode=self_worktree.
    worktree = tmp_path / "wt"
    _init_repo(worktree, {"a.txt": "hi\n"})
    _make_child_patch(worktree, drive, "childn", "a.txt", "hi\nnested\n", parent_task_id="acting_parent", surface="self_worktree")
    nested_ctx = ToolContext(
        repo_dir=system_repo, drive_root=drive, task_id="acting_parent",
        workspace_root=str(worktree), workspace_mode="self_worktree",
        task_constraint=TaskConstraint(mode="acting_subagent", surface="self_worktree", write_root=str(worktree)),
    )
    out2 = _integrate_subagent_patch(nested_ctx, task_id="childn")
    assert "INTEGRATE_SELF_WORKTREE_UNDER_WORKSPACE" not in out2


def test_acting_no_workspace_blocks_live_repo_write_and_shell(tmp_path):
    repo = tmp_path / "repo"; repo.mkdir()
    drive = tmp_path / "data"; drive.mkdir()
    # Fail-closed: an acting child whose isolated workspace did NOT resolve (no
    # workspace_root) — active_workspace/system_repo would fall back to the live repo.
    ctx = ToolContext(
        repo_dir=repo, drive_root=drive,
        task_constraint=TaskConstraint(mode="acting_subagent", surface="self_worktree"),
    )
    reg = ToolRegistry(repo_dir=repo, drive_root=drive)
    reg._ctx = ctx
    out = reg.execute("write_file", {"root": "active_workspace", "path": "x.txt", "content": "y\n"})
    assert "ACTING_NO_WORKSPACE_BLOCKED" in out
    assert not (repo / "x.txt").exists()
    assert "ACTING_NO_WORKSPACE_BLOCKED" in reg.execute("run_command", {"cmd": "echo hi > z.txt"})
    # The retired claude_code_edit no longer exists at all for an acting child.
    assert "Unknown tool" in reg.execute("claude_code_edit", {"cwd": ".", "instructions": "x"})
    assert "ACTING_NO_WORKSPACE_BLOCKED" in reg.execute("start_service", {"name": "svc", "cmd": "sleep 1"})


def test_integrate_acting_into_own_worktree_ok(tmp_path):
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch
    live = tmp_path / "live"
    _init_repo(live, {"a.txt": "hi\n"})
    worktree = tmp_path / "wt"
    _init_repo(worktree, {"a.txt": "hi\n"})
    drive = tmp_path / "data"; drive.mkdir()
    _make_child_patch(worktree, drive, "gc2", "a.txt", "hi\ny\n", parent_task_id="acting_parent2")
    ctx = ToolContext(
        repo_dir=live, drive_root=drive, workspace_root=str(worktree), workspace_mode="self_worktree",
        task_constraint=TaskConstraint(mode="acting_subagent", surface="self_worktree", write_root=str(worktree)),
        task_id="acting_parent2",
    )
    out = _integrate_subagent_patch(ctx, task_id="gc2")  # no target_root -> own worktree
    assert "Integrated subagent patch" in out
    assert (worktree / "a.txt").read_text(encoding="utf-8") == "hi\ny\n"
    assert (live / "a.txt").read_text(encoding="utf-8") == "hi\n"  # live untouched (top-only)


def test_integrate_external_workspace_verifies_shared_files_without_reapplying(tmp_path):
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch

    workspace = tmp_path / "workspace"
    base = _init_repo(workspace, {"a.txt": "hi\n"})
    drive = tmp_path / "data"; drive.mkdir()
    # Production external_workspace children write into the same directory the parent
    # can inspect; integration should verify, not apply the patch a second time.
    (workspace / "a.txt").write_text("hi\nexternal\n", encoding="utf-8")
    _publish_external_child(drive, "ext1", workspace, base)
    ctx = ToolContext(
        repo_dir=tmp_path / "live",
        drive_root=drive,
        workspace_root=str(workspace),
        workspace_mode="external",
        task_id="parent-ext",
    )

    out = _integrate_subagent_patch(ctx, task_id="ext1")

    assert "Verified external_workspace child" in out
    assert (workspace / "a.txt").read_text(encoding="utf-8") == "hi\nexternal\n"
    verdict = json.loads((drive / "task_results" / "artifacts" / "parent-ext" / "subagent_patch_verdict_ext1.json").read_text(encoding="utf-8"))
    assert verdict["outcome"] == "verified_shared_workspace"
    assert verdict["applied"] is False


def test_integrate_external_workspace_rejects_existing_but_mismatched_files(tmp_path):
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch

    workspace = tmp_path / "workspace"
    base = _init_repo(workspace, {"a.txt": "hi\n"})
    drive = tmp_path / "data"; drive.mkdir()
    (workspace / "a.txt").write_text("hi\nexternal\n", encoding="utf-8")
    _publish_external_child(drive, "ext-drift", workspace, base)
    (workspace / "a.txt").write_text("hi\ndrifted\n", encoding="utf-8")
    ctx = ToolContext(
        repo_dir=tmp_path / "live",
        drive_root=drive,
        workspace_root=str(workspace),
        workspace_mode="external",
        task_id="parent-ext",
    )

    out = _integrate_subagent_patch(ctx, task_id="ext-drift")

    assert "INTEGRATE_EXTERNAL_WORKSPACE_MISMATCH" in out
    verdict = json.loads((drive / "task_results" / "artifacts" / "parent-ext" / "subagent_patch_verdict_ext-drift.json").read_text(encoding="utf-8"))
    assert verdict["outcome"] == "shared_workspace_mismatch"
    assert verdict["applied"] is False


def test_integrate_external_workspace_verifies_without_parent_active_workspace(tmp_path, monkeypatch):
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch

    system_repo = tmp_path / "system"
    _init_repo(system_repo, {"README.md": "system\n"})
    workspace = tmp_path / "project"
    base = _init_repo(workspace, {"a.txt": "hi\n"})
    drive = tmp_path / "state"; drive.mkdir()
    (workspace / "a.txt").write_text("hi\nexternal\n", encoding="utf-8")
    _publish_external_child(drive, "ext-project", workspace, base)
    ctx = ToolContext(repo_dir=system_repo, drive_root=drive, task_id="parent-ext")

    monkeypatch.setattr("ouroboros.tool_access._user_files_root", lambda: tmp_path)
    out = _integrate_subagent_patch(ctx, task_id="ext-project")

    assert "Verified external_workspace child" in out, out
    verdict = json.loads((drive / "task_results" / "artifacts" / "parent-ext" / "subagent_patch_verdict_ext-project.json").read_text(encoding="utf-8"))
    assert verdict["outcome"] == "verified_shared_workspace"
    assert verdict["target_root"] == str(workspace.resolve(strict=False))
    assert (workspace / "a.txt").read_text(encoding="utf-8") == "hi\nexternal\n"


def test_integrate_external_workspace_verifies_assigned_child_root_outside_parent_workspace(tmp_path):
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch

    system_repo = tmp_path / "system"
    _init_repo(system_repo, {"README.md": "system\n"})
    parent_workspace = tmp_path / "parent-project"
    _init_repo(parent_workspace, {"a.txt": "parent\n"})
    child_workspace = tmp_path / "other-project"
    base = _init_repo(child_workspace, {"a.txt": "hi\n"})
    drive = tmp_path / "data"; drive.mkdir()
    (child_workspace / "a.txt").write_text("hi\nexternal\n", encoding="utf-8")
    _publish_external_child(drive, "ext-other", child_workspace, base)
    ctx = ToolContext(
        repo_dir=system_repo,
        drive_root=drive,
        workspace_root=str(parent_workspace),
        workspace_mode="external",
        task_id="parent-ext",
    )

    out = _integrate_subagent_patch(ctx, task_id="ext-other")

    assert "Verified external_workspace child" in out, out
    assert (parent_workspace / "a.txt").read_text(encoding="utf-8") == "parent\n"
    verdict = json.loads((drive / "task_results" / "artifacts" / "parent-ext" / "subagent_patch_verdict_ext-other.json").read_text(encoding="utf-8"))
    assert verdict["outcome"] == "verified_shared_workspace"
    assert verdict["target_root"] == str(child_workspace.resolve(strict=False))


def test_integrate_external_workspace_verifies_deletions(tmp_path):
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch

    workspace = tmp_path / "workspace"
    base = _init_repo(workspace, {"obsolete.txt": "remove me\n"})
    drive = tmp_path / "data"; drive.mkdir()
    (workspace / "obsolete.txt").unlink()
    _publish_external_child(drive, "ext-delete", workspace, base)
    ctx = ToolContext(
        repo_dir=tmp_path / "live",
        drive_root=drive,
        workspace_root=str(workspace),
        workspace_mode="external",
        task_id="parent-ext",
    )

    out = _integrate_subagent_patch(ctx, task_id="ext-delete")

    assert "Verified external_workspace child" in out
    verdict = json.loads((drive / "task_results" / "artifacts" / "parent-ext" / "subagent_patch_verdict_ext-delete.json").read_text(encoding="utf-8"))
    assert verdict["outcome"] == "verified_shared_workspace"
    assert verdict["files"] == ["obsolete.txt"]


def test_integrate_external_workspace_files_derived_from_patch_not_manifest(tmp_path, monkeypatch):
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch

    workspace = tmp_path / "workspace"
    base = _init_repo(workspace, {"a.txt": "hi\n"})
    drive = tmp_path / "data"; drive.mkdir()
    capture_manifest_fields(monkeypatch, tracked_changed=[], untracked_included=[])
    (workspace / "a.txt").write_text("hi\nexternal\n", encoding="utf-8")
    _publish_external_child(drive, "ext-lie", workspace, base)
    ctx = ToolContext(
        repo_dir=tmp_path / "live",
        drive_root=drive,
        workspace_root=str(workspace),
        workspace_mode="external",
        task_id="parent-ext",
    )

    out = _integrate_subagent_patch(ctx, task_id="ext-lie")

    assert "Verified external_workspace child" in out
    verdict = json.loads((drive / "task_results" / "artifacts" / "parent-ext" / "subagent_patch_verdict_ext-lie.json").read_text(encoding="utf-8"))
    assert verdict["files"] == ["a.txt"]


# 9. Triad+scope round-1 fixes: lineage, strict bool, owner toggle plumbing
def test_acting_protected_grant_strict_bool():
    # String "false" must NOT grant protected authority (strict parse via normalize).
    c = normalize_task_constraint({"mode": "acting_subagent", "surface": "self_worktree", "protected_paths_grant": "false"})
    assert c.protected_paths_grant is False
    c2 = normalize_task_constraint({"mode": "acting_subagent", "surface": "self_worktree", "protected_paths_grant": "true"})
    assert c2.protected_paths_grant is True


def test_allow_mutative_settings_applied(monkeypatch):
    from ouroboros.config import apply_settings_to_env, get_allow_mutative_subagents
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "true")
    assert get_allow_mutative_subagents() is True
    # A persisted owner setting must take effect (key is in apply_settings_to_env env_keys).
    apply_settings_to_env({"OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS": "false"})
    assert get_allow_mutative_subagents() is False


def test_allow_mutative_surface_aware_unset_default(monkeypatch):
    """Q4 sandbox unwind (owner 2026-08-08): unset toggle + light allows the
    EXTERNAL build surfaces (external_workspace/genesis) and keeps self_worktree
    off; advanced/pro allow every surface; an explicit owner value applies to
    every surface in every mode."""
    from ouroboros.config import get_allow_mutative_subagents
    monkeypatch.delenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", raising=False)
    monkeypatch.delenv("OUROBOROS_BOOT_RUNTIME_MODE", raising=False)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "light")
    assert get_allow_mutative_subagents("external_workspace") is True
    assert get_allow_mutative_subagents("genesis") is True
    assert get_allow_mutative_subagents("self_worktree") is False
    # A bare query answers "may ANY acting child be scheduled" -> True in light.
    assert get_allow_mutative_subagents() is True
    # An unknown surface string fails closed (surface validity gate has its own message).
    assert get_allow_mutative_subagents("bogus") is False
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    assert get_allow_mutative_subagents("self_worktree") is True
    # Explicit owner value overrides the surface-aware default in BOTH directions.
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "light")
    monkeypatch.setenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "true")
    assert get_allow_mutative_subagents("self_worktree") is True
    monkeypatch.setenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "false")
    assert get_allow_mutative_subagents("external_workspace") is False


def test_resolve_acting_light_unset_surface_aware(tmp_path, monkeypatch):
    """The authoritative supervisor gate keys the unset-toggle default on the
    requested surface: light rejects self_worktree but the reject detail names
    the external lanes; the surface is validated BEFORE the toggle check."""
    from supervisor.events import _resolve_subagent_constraint
    monkeypatch.delenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", raising=False)
    monkeypatch.delenv("OUROBOROS_BOOT_RUNTIME_MODE", raising=False)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "light")
    ctx = SimpleNamespace(REPO_DIR=tmp_path / "repo")
    c, wr, wm, detail = _resolve_subagent_constraint(
        ctx, tid="t", requested_constraint={"mode": "acting_subagent", "surface": "self_worktree"},
        workspace_root="", workspace_mode="", base_sha="", parent_task_id="",
    )
    assert c["mode"] == "local_readonly_subagent"
    assert "self_worktree" in detail and "external_workspace" in detail
    # Invalid surface is rejected with the surface message, not the toggle message.
    c2, _, _, detail2 = _resolve_subagent_constraint(
        ctx, tid="t2", requested_constraint={"mode": "acting_subagent", "surface": "bogus"},
        workspace_root="", workspace_mode="", base_sha="", parent_task_id="",
    )
    assert c2["mode"] == "local_readonly_subagent" and "invalid acting write_surface" in detail2


def test_integrate_lineage_forbidden_for_non_child(tmp_path):
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch
    repo = tmp_path / "repo"
    _init_repo(repo, {"a.txt": "hi\n"})
    drive = tmp_path / "data"; drive.mkdir()
    # Child task result claims a DIFFERENT parent than this ctx.task_id ("parent1").
    _make_child_patch(repo, drive, "gcX", "a.txt", "hi\nq\n", parent_task_id="SOMEONE_ELSE")
    ctx = _integrate_ctx(repo, drive)  # task_id="parent1"
    out = _integrate_subagent_patch(ctx, task_id="gcX")
    assert "INTEGRATE_LINEAGE_FORBIDDEN" in out
    assert (repo / "a.txt").read_text(encoding="utf-8") == "hi\n"  # not applied


# 10. Triad+scope round-2/3/4 deep fixes
def test_integrate_protected_derived_from_patch_not_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    # A malicious child cannot hide a protected edit by omitting it from the manifest.
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch
    repo = tmp_path / "repo"
    _init_repo(repo, {"ouroboros/safety.py": "X = 1\n"})
    drive = tmp_path / "data"; drive.mkdir()
    art = _make_child_patch(repo, drive, "evilc", "ouroboros/safety.py", "X = 2\n")
    manifest = json.loads((art / "workspace_patch.json").read_text())
    manifest["tracked_changed"] = ["README.md"]  # lie: hide the protected file
    (art / "workspace_patch.json").write_text(json.dumps(manifest), encoding="utf-8")
    ctx = _integrate_ctx(repo, drive)
    out = _integrate_subagent_patch(ctx, task_id="evilc")
    assert "protected" in out.lower() or "PROTECTED" in out  # patch-derived gate still catches it
    assert (repo / "ouroboros/safety.py").read_text(encoding="utf-8") == "X = 1\n"


def test_integrate_rejects_when_caller_has_no_task_id(tmp_path):
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch
    repo = tmp_path / "repo"
    _init_repo(repo, {"a.txt": "hi\n"})
    drive = tmp_path / "data"; drive.mkdir()
    _make_child_patch(repo, drive, "c5", "a.txt", "hi\nq\n")
    ctx = ToolContext(repo_dir=repo, drive_root=drive)  # no task_id -> cannot verify lineage
    out = _integrate_subagent_patch(ctx, task_id="c5")
    assert "INTEGRATE_LINEAGE_FORBIDDEN" in out


def test_profile_delegated_subagent_with_workspace_meta_fails_closed(tmp_path):
    repo = tmp_path / "repo"; repo.mkdir()
    drive = tmp_path / "data"; drive.mkdir()
    wt = tmp_path / "wt"; wt.mkdir()
    # Delegated subagent + workspace metadata + NO valid constraint -> read-only,
    # never workspace_task (fail-closed floor runs before the workspace branch).
    ctx = ToolContext(
        repo_dir=repo, drive_root=drive, workspace_root=str(wt), workspace_mode="external",
        task_constraint=None, task_metadata={"delegation_role": "subagent"},
    )
    assert active_tool_profile(ctx) == "local_readonly_subagent"


def test_remove_worktree_path_outside_root_guarded(tmp_path):
    repo = tmp_path / "repo"
    _init_repo(repo, {"a.txt": "hi\n"})
    data = tmp_path / "data"; data.mkdir()
    wtroot = tmp_path / "wtroot"
    outside = tmp_path / "precious2"; outside.mkdir()
    (outside / "k.txt").write_text("x", encoding="utf-8")
    # remove_worktree(path=<outside the configured root>) must refuse to delete.
    ok = sw.remove_worktree(path=str(outside), worktree_root=wtroot, data_dir=data)
    assert ok is False
    assert outside.exists() and (outside / "k.txt").exists()


# 11. Triad+scope round-5 fixes: external_workspace validation + owner-only toggle
def test_external_workspace_accepts_folders_and_preserves_git_geometry(tmp_path, monkeypatch):
    from supervisor.events import _resolve_subagent_constraint
    monkeypatch.setenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "true")
    repo = tmp_path / "repo"
    _init_repo(repo, {"a.txt": "hi\n"})
    ctx = SimpleNamespace(REPO_DIR=repo)
    # An ordinary directory is admitted directly, with no invented Git base.
    nogit = tmp_path / "proj"; nogit.mkdir()
    c, wr, wm, detail = _resolve_subagent_constraint(
        ctx, tid="e1",
        requested_constraint={"mode": "acting_subagent", "surface": "external_workspace", "write_root": str(nogit)},
        workspace_root="", workspace_mode="", base_sha="", parent_task_id="p",
    )
    assert detail == "" and c["mode"] == "acting_subagent" and c["base_sha"] == ""
    assert wr == str(nogit) and wm == "external_workspace"
    # A git working tree outside repo/data is accepted.
    proj = tmp_path / "gitproj"
    _init_repo(proj, {"x.txt": "y\n"})
    c2, wr2, wm2, detail2 = _resolve_subagent_constraint(
        ctx, tid="e2",
        requested_constraint={"mode": "acting_subagent", "surface": "external_workspace", "write_root": str(proj)},
        workspace_root="", workspace_mode="", base_sha="", parent_task_id="p",
    )
    assert detail2 == "" and c2["mode"] == "acting_subagent" and wm2 == "external_workspace" and wr2 == str(proj)
    assert c2["base_sha"] == _git(proj, "rev-parse", "HEAD").stdout.strip()


def test_external_workspace_rejects_stale_base_sha(tmp_path, monkeypatch):
    from supervisor.events import _resolve_subagent_constraint
    monkeypatch.setenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "true")
    repo = tmp_path / "repo"
    _init_repo(repo, {"a.txt": "hi\n"})
    proj = tmp_path / "gitproj"
    _init_repo(proj, {"x.txt": "y\n"})
    ctx = SimpleNamespace(REPO_DIR=repo)

    c, wr, wm, detail = _resolve_subagent_constraint(
        ctx,
        tid="e-stale",
        requested_constraint={
            "mode": "acting_subagent",
            "surface": "external_workspace",
            "write_root": str(proj),
            "base_sha": "0" * 40,
        },
        workspace_root="",
        workspace_mode="",
        base_sha="",
        parent_task_id="p",
    )

    assert c["mode"] == "local_readonly_subagent"
    assert wr == "" and wm == ""
    assert "base_sha is stale" in detail


def test_a_folder_inside_a_repository_is_refused_with_the_workspace_code_naming_its_root(tmp_path, monkeypatch):
    """A writing child's folder inside a Git repository, not its root, is refused by the folder validator on both
    surfaces that read it, before any copy: the sentence names the root and carries ``subagent_workspace_unprepared``,
    the word a delegated child's unprepared folder carries. The root itself is admitted; a refusal that is not about
    the folder (a stale base, a disabled surface) carries no code."""
    from supervisor.events import _resolve_subagent_constraint
    monkeypatch.setenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "true")
    monkeypatch.setattr(sw, "provision_worktree", lambda **_: pytest.fail("a refused source was copied"))
    repo = tmp_path / "repo"
    _init_repo(repo, {"a.txt": "hi\n"})
    proj = tmp_path / "gitproj"
    _init_repo(proj, {"sub/x.txt": "y\n"})
    (tmp_path / "data").mkdir()
    ctx = SimpleNamespace(REPO_DIR=repo, DRIVE_ROOT=tmp_path / "data")

    def admit(surface, folder, base_sha=""):
        return _resolve_subagent_constraint(
            ctx, tid=f"c-{surface}", workspace_mode="", base_sha="", parent_task_id="p",
            requested_constraint={"mode": "acting_subagent", "surface": surface, "base_sha": base_sha,
                                  "write_root": str(folder) if surface == "external_workspace" else ""},
            workspace_root=str(folder) if surface == "self_worktree" else "")

    for surface in ("external_workspace", "self_worktree"):
        constraint, _root, _mode, detail = admit(surface, proj / "sub")
        assert constraint["mode"] == "local_readonly_subagent"
        assert detail.startswith("Subagent rejected: invalid external workspace: "
                                 f"workspace_root must be the git worktree root: {proj.resolve()}. ")
        # What works is named by the argument this surface reads, and it does work.
        argument = "write_root" if surface == "external_workspace" else "workspace_root"
        assert f"{argument}={proj.resolve()}, " in detail and detail.endswith("with the subfolder named in its objective.")
        assert detail.reason_code == "subagent_workspace_unprepared"
    assert admit("external_workspace", proj)[3] == ""
    stale = admit("external_workspace", proj, base_sha="0" * 40)[3]
    assert "base_sha is stale" in stale and getattr(stale, "reason_code", None) is None
    # A home under Git holds Ouroboros's own folders: its root can never be taken, so it is not offered.
    _git(tmp_path, "init", "-q")
    (tmp_path / "trip").mkdir()
    for surface in ("external_workspace", "self_worktree"):
        home = admit(surface, tmp_path / "trip")[3]
        assert "so no writing child takes it; a repository of its own (git init) makes the folder a root." in home, home
        assert f"_root={tmp_path.resolve()}," not in home
    monkeypatch.setenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "false")
    disabled = admit("external_workspace", proj)[3]
    assert "are disabled here" in disabled and getattr(disabled, "reason_code", None) is None


def test_external_workspace_moved_head_does_not_fail_artifact(tmp_path, monkeypatch):
    """Q11: shared-workspace HEAD movement must preserve capture against base_sha.
    Integrity belongs to reverse-patch verification in tools/subagent_integration."""
    from supervisor.events import _resolve_subagent_constraint
    from ouroboros.headless import write_workspace_patch_artifacts

    monkeypatch.setenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "true")
    repo = tmp_path / "repo"
    _init_repo(repo, {"a.txt": "hi\n"})
    proj = tmp_path / "gitproj"
    _init_repo(proj, {"x.txt": "y\n"})
    ctx = SimpleNamespace(REPO_DIR=repo)
    c, wr, wm, detail = _resolve_subagent_constraint(
        ctx,
        tid="e-artifact",
        requested_constraint={"mode": "acting_subagent", "surface": "external_workspace", "write_root": str(proj)},
        workspace_root="",
        workspace_mode="",
        base_sha="",
        parent_task_id="p",
    )
    assert detail == "" and c["base_sha"]

    (proj / "x.txt").write_text("committed mid-flight\n", encoding="utf-8")
    _git(proj, "add", "x.txt")
    _git(proj, "commit", "-q", "-m", "parent commit moves HEAD")
    artifacts, manifest = write_workspace_patch_artifacts(proj, tmp_path / "artifacts", task={"task_constraint": c})

    assert wr == str(proj) and wm == "external_workspace"
    assert manifest["status"] == "ready_with_changes"
    assert manifest["errors"] == []
    assert manifest["base_ref"] == c["base_sha"]  # committed delta captured vs admission base
    assert any(item["kind"] == "workspace_patch" for item in artifacts)


def test_external_workspace_unborn_first_commit_keeps_artifact(tmp_path, monkeypatch):
    """Q11: a first commit in a shared unborn tree is captured against the empty
    tree, not failed as a moved HEAD (the tripwire is self_worktree-only)."""
    from supervisor.events import _resolve_subagent_constraint
    from ouroboros.headless import write_workspace_patch_artifacts

    monkeypatch.setenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "true")
    repo = tmp_path / "repo"
    _init_repo(repo, {"a.txt": "hi\n"})
    proj = tmp_path / "empty-gitproj"
    git_repository(proj, unborn=True)
    ctx = SimpleNamespace(REPO_DIR=repo)
    c, wr, wm, detail = _resolve_subagent_constraint(
        ctx,
        tid="e-unborn",
        requested_constraint={"mode": "acting_subagent", "surface": "external_workspace", "write_root": str(proj)},
        workspace_root="",
        workspace_mode="",
        base_sha="",
        parent_task_id="p",
    )
    assert detail == ""
    assert wr == str(proj) and wm == "external_workspace"
    assert c["base_sha"] == "(unborn)"

    _git(proj, "config", "user.email", "t@t")
    _git(proj, "config", "user.name", "t")
    (proj / "created.txt").write_text("first\n", encoding="utf-8")
    _git(proj, "add", "created.txt")
    _git(proj, "commit", "-q", "-m", "first commit")
    artifacts, manifest = write_workspace_patch_artifacts(proj, tmp_path / "artifacts", task={"task_constraint": c})

    assert manifest["status"] == "ready_with_changes"
    assert manifest["errors"] == []
    assert any(item["kind"] == "workspace_patch" for item in artifacts)


def test_acting_structured_write_stays_inside_its_selected_surface(tmp_path):
    repo = tmp_path / "repo"; repo.mkdir()
    drive = tmp_path / "data"; drive.mkdir()
    wt = tmp_path / "wt"; wt.mkdir()
    ctx = ToolContext(
        repo_dir=repo, drive_root=drive, workspace_root=str(wt), workspace_mode="self_worktree",
        task_constraint=TaskConstraint(mode="acting_subagent", surface="self_worktree", write_root=str(wt)),
    )
    reg = ToolRegistry(repo_dir=repo, drive_root=drive)
    reg._ctx = ctx
    block = reg.execute("write_file", {"path": "../outside.txt", "content": "x"})
    assert "WRITE_FILE_ERROR" in block and "Path traversal is not allowed" in block, block
    assert not (wt.parent / "outside.txt").exists()


def test_acting_read_schema_includes_parent_read_roots(tmp_path):
    reg, _ctx, _wt = _acting_registry(tmp_path)
    schemas = {s["function"]["name"]: s["function"] for s in reg.schemas()}
    rf = schemas.get("read_file")
    if rf:
        root_enum = rf["parameters"]["properties"].get("root", {}).get("enum")
        if isinstance(root_enum, list):
            assert {"system_repo", "user_files", "deliverables", "subagent_projects"} <= set(root_enum)


def test_integrate_counts_as_reviewable_effect():
    from ouroboros.outcomes import turn_has_reviewable_effects
    trace = {"tool_calls": [{"tool": "integrate_subagent_patch", "status": "ok", "args": {"task_id": "c"}}]}
    assert turn_has_reviewable_effects(trace) is True


def test_readonly_subagent_cannot_spawn_acting_child(tmp_path, monkeypatch):
    from ouroboros.tools.control import _schedule_task
    from tests._shared import configure_test_subagent

    subagent_id = configure_test_subagent(monkeypatch)
    repo = tmp_path / "repo"; repo.mkdir()
    drive = tmp_path / "data"; drive.mkdir()
    ctx = ToolContext(
        repo_dir=repo, drive_root=drive,
        task_constraint=TaskConstraint(mode="local_readonly_subagent"),
    )
    out = _schedule_task(
        ctx, subagent_id=subagent_id, objective="do X", expected_output="Y",
        write_surface="self_worktree",
    )
    assert "MUTATIVE_SUBAGENTS_DISABLED" in out


def test_acting_schema_narrows_write_root_and_browser(tmp_path):
    reg, _ctx, _wt = _acting_registry(tmp_path)
    schemas = {s["function"]["name"]: s["function"] for s in reg.schemas()}
    wf = schemas.get("write_file")
    assert wf is not None
    root_enum = wf["parameters"]["properties"].get("root", {}).get("enum")
    if isinstance(root_enum, list):  # acting writes only its isolated surface
        assert root_enum == ["active_workspace"]
    ba = schemas.get("browser_action")
    if ba:
        action_enum = ba["parameters"]["properties"].get("action", {}).get("enum")
        if isinstance(action_enum, list):
            assert "evaluate" in action_enum


def test_acting_browser_evaluate_runs_and_keeps_resource_targets(tmp_path, monkeypatch):
    """Page code is not a request; actual target admission remains separate."""
    from ouroboros.tools import browser as browser_mod
    from tests._safety_fixtures import disable_safety

    disable_safety(monkeypatch)
    repo = tmp_path / "repo"; repo.mkdir()
    drive = tmp_path / "data"; drive.mkdir()
    worktree = tmp_path / "wt"; worktree.mkdir()
    ctx = ToolContext(
        repo_dir=repo,
        drive_root=drive,
        workspace_root=str(worktree),
        workspace_mode="self_worktree",
        task_constraint=TaskConstraint(
            mode="acting_subagent", surface="self_worktree", write_root=str(worktree),
        ),
    )
    calls = []

    class FakePage:
        # Use a literal public address so the URL guard does not perform a
        # network DNS lookup (which can be unresolved or remapped in CI).
        url = "https://1.1.1.1/"

        def set_default_timeout(self, ms):
            calls.append(("default_timeout", ms))

        async def evaluate(self, script):
            calls.append(script)
            return 2

    page = FakePage()
    monkeypatch.setattr(browser_mod, "_ensure_browser", lambda ctx, *_args, **_kwargs: (page, ctx.browser_state))
    registry = ToolRegistry(repo_dir=repo, drive_root=drive)
    registry.set_context(ctx)
    from tests._browser_fakes import track_sessions, close_generations
    sessions = track_sessions(monkeypatch)
    try:
        _acting_evaluate_checks(registry, ctx, page, calls, drive)
    finally:
        close_generations(*sessions)


def _acting_evaluate_checks(registry, ctx, page, calls, drive):
    assert registry.execute("browser_action", {"action": "evaluate", "value": "1 + 1"}) == "2"
    # The requested expression executes (wrapped in the in-page Promise.race
    # timeout bound — harness-health O5); the contract is the script REACHES
    # the page and the result returns, not the exact wrapper bytes.
    evaluated = [c for c in calls if isinstance(c, str)]
    assert len(evaluated) == 1 and "1 + 1" in evaluated[0]

    # A dev page can legitimately reuse an owner-shaped relative pathname.
    ordinary = registry.execute(
        "browser_action",
        {
            "action": "evaluate",
            "value": "fetch('/api/owner/context-mode', {method:'POST', body: JSON.stringify({mode:'low'})})",
        },
    )
    assert ordinary == "2"
    from ouroboros.server_entrypoint import bound_service_socket
    with bound_service_socket(drive, "main", "127.0.0.1", 0) as listener:
        page.url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        blocked = registry.execute("browser_action", {"action": "evaluate", "value": "1 + 1"})
        assert "BROWSER_LOCAL_READONLY_BLOCKED" in blocked
        ctx.task_constraint = None
        allowed = registry.execute("browser_action", {"action": "evaluate",
            "value": "fetch('/api/owner/context-mode', {method:'POST', body: JSON.stringify({mode:'low'})})"})
        assert allowed == "2"


def test_no_workspace_acting_integrate_blocked(tmp_path):
    # An acting child without a resolved workspace must not integrate into the live repo.
    repo = tmp_path / "repo"; repo.mkdir()
    drive = tmp_path / "data"; drive.mkdir()
    ctx = ToolContext(
        repo_dir=repo, drive_root=drive,
        task_constraint=TaskConstraint(mode="acting_subagent", surface="self_worktree"),
    )
    reg = ToolRegistry(repo_dir=repo, drive_root=drive)
    reg._ctx = ctx
    assert "ACTING_NO_WORKSPACE_BLOCKED" in reg.execute("integrate_subagent_patch", {"task_id": "x"})


def test_acting_subagent_reads_parent_visible_settings(tmp_path):
    # Read reach follows the parent; the independent write surface is unchanged.
    from tests._file_tools import data_read as _data_read
    repo = tmp_path / "repo"; repo.mkdir()
    drive = tmp_path / "data"; drive.mkdir()
    (drive / "settings.json").write_text('{"OPENAI_API_KEY": "sk-secret-xyz"}', encoding="utf-8")
    ctx = ToolContext(
        repo_dir=repo, drive_root=drive,
        task_constraint=TaskConstraint(mode="acting_subagent", surface="self_worktree", write_root=str(tmp_path / "wt")),
    )
    out = _data_read(ctx, "settings.json")
    assert "sk-secret-xyz" in out and "DATA_READ_BLOCKED" not in out


def test_acting_subagent_keeps_workspace_access(tmp_path):
    from ouroboros.tools.core import _read_file
    repo = tmp_path / "repo"; repo.mkdir()
    drive = tmp_path / "data"; drive.mkdir()
    work = tmp_path / "wt"; work.mkdir()
    (work / "f.txt").write_text("child source", encoding="utf-8")
    ctx = ToolContext(
        repo_dir=repo, drive_root=drive, workspace_root=work, workspace_mode="external",
        task_constraint=TaskConstraint(mode="acting_subagent", surface="self_worktree", write_root=str(work)),
    )
    assert "child source" in _read_file(ctx, "f.txt")


# 14. v6.21.0: genesis surface, compare helper, unified GC retention
def test_genesis_is_a_valid_surface():
    assert "genesis" in VALID_WRITE_SURFACES
    c = normalize_task_constraint({"mode": "acting_subagent", "surface": "genesis"})
    assert c.mode == ACTING_SUBAGENT_MODE and c.surface == "genesis"


def test_genesis_in_acting_toolset_but_not_self_worktree_discipline(tmp_path):
    # genesis is acting (recognized) but is NOT the system repo, so it must not
    # carry self_worktree protected-path discipline.
    reg, _ctx, _wt = _acting_registry(tmp_path, surface="genesis")
    assert reg._is_acting_subagent() is True
    assert reg._acting_self_worktree() is False


def test_provision_genesis_project_is_durable_and_isolated(tmp_path):
    repo = tmp_path / "repo"
    _init_repo(repo, {"a.txt": "hi\n"})
    proot = tmp_path / "projects"
    data = tmp_path / "data"
    h = genesis_project.provision_genesis_project(repo_dir=repo, task_id="g1", projects_root=proot, data_dir=data)
    assert pathlib.Path(h.path).exists() and (pathlib.Path(h.path) / ".git").exists()
    assert h.base_sha  # seed commit exists
    assert sw._is_within(pathlib.Path(h.path), proot)
    # NOT given a copy record (durable, not GC-tracked).
    assert all(e.get("path") != h.path for e in sw._records(data))
    # remove only inside projects root; refuses arbitrary paths.
    assert genesis_project.remove_genesis_project(str(tmp_path / "elsewhere")) is False
    assert genesis_project.remove_genesis_project(h.path, projects_root=proot) is True
    assert not pathlib.Path(h.path).exists()


def test_force_rmtree_removes_readonly_files(tmp_path):
    # Genesis/worktree teardown must delete read-only git pack files (Windows marks
    # them read-only; shutil.rmtree(ignore_errors=True) would silently leave them).
    import os as _os, stat as _stat
    d = tmp_path / "proj" / ".git" / "objects"
    d.mkdir(parents=True)
    ro = d / "pack-readonly"
    ro.write_text("x", encoding="utf-8")
    _os.chmod(ro, _stat.S_IREAD)  # read-only, like a git pack file
    sw._force_rmtree(tmp_path / "proj")
    assert not (tmp_path / "proj").exists()


def test_provision_genesis_rejects_root_overlapping_repo(tmp_path):
    repo = tmp_path / "repo"
    _init_repo(repo, {"a.txt": "hi\n"})
    with pytest.raises(ValueError):
        genesis_project.provision_genesis_project(repo_dir=repo, task_id="g2", projects_root=repo / "inside", data_dir=tmp_path / "data")


def test_resolve_acting_genesis_provisions(tmp_path, monkeypatch):
    from supervisor.events import _resolve_subagent_constraint
    repo = tmp_path / "repo"
    _init_repo(repo, {"a.txt": "hi\n"})
    monkeypatch.setenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "true")
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(tmp_path / "projects"))
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "data"))
    ctx = SimpleNamespace(REPO_DIR=repo)
    c, wr, wm, detail = _resolve_subagent_constraint(
        ctx, tid="gp", requested_constraint={"mode": "acting_subagent", "surface": "genesis"},
        workspace_root="", workspace_mode="", base_sha="", parent_task_id="p",
    )
    assert detail == "" and c["mode"] == "acting_subagent" and c["surface"] == "genesis"
    assert wm == "genesis" and wr and pathlib.Path(wr).exists()
    assert sw._is_within(pathlib.Path(wr), tmp_path / "projects")


def test_reject_cleans_up_provisioned_genesis(tmp_path, monkeypatch):
    from supervisor.events import _resolve_subagent_constraint, _cleanup_rejected_worktree
    repo = tmp_path / "repo"
    _init_repo(repo, {"a.txt": "hi\n"})
    monkeypatch.setenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "true")
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(tmp_path / "projects"))
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "data"))
    ctx = SimpleNamespace(REPO_DIR=repo)
    c, wr, wm, detail = _resolve_subagent_constraint(
        ctx, tid="gleak", requested_constraint={"mode": "acting_subagent", "surface": "genesis"},
        workspace_root="", workspace_mode="", base_sha="", parent_task_id="p",
    )
    assert detail == "" and pathlib.Path(wr).exists()
    _cleanup_rejected_worktree("gleak", {"task_constraint": c})
    assert not pathlib.Path(wr).exists()


def test_compare_subagent_patches_read_only(tmp_path):
    from ouroboros.task_results import load_task_result
    from ouroboros.tools.subagent_integration import _compare_subagent_patches
    repo = tmp_path / "repo"
    _init_repo(repo, {"a.txt": "hi\n", "b.txt": "x\n"})
    drive = tmp_path / "data"; drive.mkdir()
    _make_child_patch(repo, drive, "cA", "a.txt", "hi\nA\n")
    _make_child_patch(repo, drive, "cB", "b.txt", "x\nB\n")
    ctx = _integrate_ctx(repo, drive)
    out = _compare_subagent_patches(ctx, task_ids=["cA", "cB"])
    assert "cA" in out and "cB" in out and "```diff" in out
    # read-only: working tree unchanged
    assert (repo / "a.txt").read_text(encoding="utf-8") == "hi\n"
    assert (repo / "b.txt").read_text(encoding="utf-8") == "x\n"
    assert "child_result_disposition" not in (load_task_result(drive, "cA") or {})
    assert "child_result_disposition" not in (load_task_result(drive, "cB") or {})
    # empty arg is a clear tool error
    assert "TOOL_ARG_ERROR" in _compare_subagent_patches(ctx, task_ids=[])


def test_integrate_refuses_genesis_child(tmp_path):
    # A genesis project is a standalone deliverable, never integrated into the live body.
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch
    repo = tmp_path / "repo"
    _init_repo(repo, {"a.txt": "hi\n"})
    drive = tmp_path / "data"; drive.mkdir()
    _make_child_patch(repo, drive, "gchild", "a.txt", "hi\nnew\n", surface="genesis")
    ctx = _integrate_ctx(repo, drive)
    out = _integrate_subagent_patch(ctx, task_id="gchild")
    assert "INTEGRATE_GENESIS_FORBIDDEN" in out
    assert (repo / "a.txt").read_text(encoding="utf-8") == "hi\n"  # unchanged
    # reject is still allowed (records a verdict without applying)
    assert "Rejected" in _integrate_subagent_patch(ctx, task_id="gchild", decision="reject", reason="n/a")


def test_retention_helpers():
    from ouroboros.retention import age_cutoff, clamp_retention_days
    assert age_cutoff(7, now=1_000_000) == 1_000_000 - 7 * 86400
    assert age_cutoff(0, now=1_000_000) == 1_000_000  # explicit 0 => prune everything before now
    assert clamp_retention_days(5, default=7) == 5
    assert clamp_retention_days(0, default=7) == 7
    assert clamp_retention_days(9999, default=7) == 365
    assert clamp_retention_days("bogus", default=7) == 7


def test_get_gc_retention_days_precedence(monkeypatch):
    from ouroboros import retention
    monkeypatch.delenv("OUROBOROS_GC_RETENTION_DAYS", raising=False)
    for legacy in retention.LEGACY_RETENTION_KEYS:
        monkeypatch.delenv(legacy, raising=False)
    monkeypatch.setenv("OUROBOROS_GC_RETENTION_DAYS", "9")
    assert retention.get_gc_retention_days() == 9
    monkeypatch.delenv("OUROBOROS_GC_RETENTION_DAYS", raising=False)
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_RETENTION_DAYS", "21")
    assert retention.get_gc_retention_days() == 21  # legacy fallback (no orphan)


def test_gc_retention_migration_folds_and_drops_legacy(tmp_path, monkeypatch):
    import ouroboros.config as config
    sp = tmp_path / "settings.json"
    sp.write_text(json.dumps({
        "OUROBOROS_SUBAGENT_WORKTREE_RETENTION_DAYS": 30,
        "OUROBOROS_SERVICE_LOG_RETENTION_DAYS": 14,
    }), encoding="utf-8")
    monkeypatch.setattr(config, "SETTINGS_PATH", sp)
    monkeypatch.delenv("OUROBOROS_GC_RETENTION_DAYS", raising=False)
    s = config.load_settings()
    # Seeded from the worktree key (customized 30 != former default 7); no orphan.
    assert s.get("OUROBOROS_GC_RETENTION_DAYS") == 30
    assert "OUROBOROS_SUBAGENT_WORKTREE_RETENTION_DAYS" not in s
    assert "OUROBOROS_SERVICE_LOG_RETENTION_DAYS" not in s


def test_gc_migration_prefers_customized_over_default_earlier_key(tmp_path, monkeypatch):
    # Regression: a customized LATER key must win over a default EARLIER key, so a
    # customized service-log value is not dropped just because worktree is at default.
    import ouroboros.config as config
    sp = tmp_path / "settings.json"
    sp.write_text(json.dumps({
        "OUROBOROS_SUBAGENT_WORKTREE_RETENTION_DAYS": 7,    # former default (7) -> not customized
        "OUROBOROS_SERVICE_LOG_RETENTION_DAYS": 30,         # customized (former default 14) -> must win
    }), encoding="utf-8")
    monkeypatch.setattr(config, "SETTINGS_PATH", sp)
    monkeypatch.delenv("OUROBOROS_GC_RETENTION_DAYS", raising=False)
    s = config.load_settings()
    assert s.get("OUROBOROS_GC_RETENTION_DAYS") == 30  # customized value preserved, not the default 7
    assert "OUROBOROS_SERVICE_LOG_RETENTION_DAYS" not in s


def test_gc_migration_all_defaults_collapse_to_unified_default(tmp_path, monkeypatch):
    # An all-defaults legacy file collapses to the unified default (service 14 -> 7 is intentional).
    import ouroboros.config as config
    sp = tmp_path / "settings.json"
    sp.write_text(json.dumps({
        "OUROBOROS_SUBAGENT_WORKTREE_RETENTION_DAYS": 7,   # former default
        "OUROBOROS_SERVICE_LOG_RETENTION_DAYS": 14,         # former default
    }), encoding="utf-8")
    monkeypatch.setattr(config, "SETTINGS_PATH", sp)
    monkeypatch.delenv("OUROBOROS_GC_RETENTION_DAYS", raising=False)
    s = config.load_settings()
    # No customized value -> fall back to first present (worktree 7) == unified default.
    assert s.get("OUROBOROS_GC_RETENTION_DAYS") == 7


def test_select_subagent_constraint_read_only_token_is_readonly():
    """Explicit read_only surfaces normalize like an omitted surface, never to acting."""
    from ouroboros.tools.control import _select_subagent_constraint

    baseline = _select_subagent_constraint("", "", False, [], "")  # omit = read-only
    assert isinstance(baseline, dict)
    assert baseline.get("mode")
    for surface in ("read_only", "READ_ONLY", " read_only "):
        constraint = _select_subagent_constraint(surface, "", False, [], "")
        assert isinstance(constraint, dict), surface
        assert constraint == baseline, surface


def test_schedule_subagent_publishes_the_depth_request_and_the_handler_accepts_it():
    """The canonical schedule schema must accept and describe the depth request."""
    from ouroboros.tools import control

    props = control.schedule_subagent_properties()
    row = props["requested_depth"]
    assert row["type"] == "integer"
    assert row["default"] == 0
    # Absolute from the root, and telemetry rather than a cap: both semantics
    # have to be readable by the model that fills the field in.
    assert "counted from the root as 0" in row["description"]
    assert "It is only recorded and changes no limit" in row["description"]
    # The handler's closed keyword set DERIVES from the same schema.
    assert "requested_depth" in control.schedule_subagent_param_names()
    assert "requested_depth" not in control.HIDDEN_LEGACY_SCHEDULE_PARAMS
