"""v6.58.0 (Phase 2) — projects foundation: registry-first identity, admission SSOT,
room-workspace wiring with the loud-fail invariant, the §3.4 mirror truncation fix,
and the coop no-op / checkpoint-commit pair.
"""
from __future__ import annotations

import pathlib
import subprocess

import pytest

from tests._workspace_git import git_repository, world_git
from tests._worlds import clone_repository, world


def _lay_git_repo(folder: pathlib.Path) -> None:
    path = git_repository(folder / "repo", unborn=True)
    (path / "README.md").write_text("x\n", encoding="utf-8")
    world_git(path, "add", "-A")
    world_git(path, "-c", "user.name=t", "-c", "user.email=t@local", "-c", "maintenance.auto=false", "-c", "gc.auto=0",
              "commit", "-qm", "init")


def _init_git_repo(path: pathlib.Path) -> None:
    clone_repository(world("v6580-projects-readme", _lay_git_repo) / "repo", path)


# --- 2.1 registry-first identity ----------------------------------------------

def test_resolve_project_id_registry_first(tmp_path, monkeypatch):
    """A workspace task whose folder IS a registered project's working_dir resolves
    to the REGISTRY id (one folder = one identity/lease/store), not a proj_<hash>."""
    import ouroboros.config as cfg
    from ouroboros.project_facts import resolve_project_id
    from ouroboros.projects_registry import create_project, update_project

    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(cfg, "DATA_DIR", data, raising=True)
    ws = tmp_path / "mysite"
    _init_git_repo(ws)

    create_project(data, "mysite", name="My Site", origin="test")
    update_project(data, "mysite", working_dir=str(ws))

    resolved = resolve_project_id({"workspace_root": str(ws)})
    assert resolved == "mysite"

    # An UNregistered folder still derives the stable hash id.
    other = tmp_path / "other"
    _init_git_repo(other)
    derived = resolve_project_id({"workspace_root": str(other)})
    assert derived.startswith("proj_") and len(derived) == len("proj_") + 12

    # Explicit project_id always wins.
    assert resolve_project_id({"project_id": "explicit", "workspace_root": str(ws)}) == "explicit"


# --- 2.2 admission SSOT + loud-fail -------------------------------------------


def test_workspace_admission_plain_folder_does_not_require_git_binary(tmp_path, monkeypatch):
    from ouroboros.workspace_admission import validate_workspace_root

    ws = tmp_path / "documents"
    ws.mkdir()

    def missing_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr("ouroboros.workspace_admission.subprocess.run", missing_git)
    assert validate_workspace_root(
        ws, system_repo_dir=tmp_path / "sys", drive_root=tmp_path / "data",
    ) == ws.resolve()


@pytest.mark.parametrize("kind", ["broken_linked", "bare"])
def test_workspace_admission_does_not_disguise_invalid_git_as_plain(tmp_path, kind):
    from ouroboros.workspace_admission import WorkspaceRootError, validate_workspace_root

    ws = tmp_path / "workspace"
    ws.mkdir()
    if kind == "bare":
        subprocess.run(["git", "init", "--bare", "-q"], cwd=ws, check=True)
    else:
        (ws / ".git").write_text("gitdir: /missing/worktree/gitdir\n", encoding="utf-8")
    with pytest.raises(WorkspaceRootError):
        validate_workspace_root(ws, system_repo_dir=tmp_path / "sys", drive_root=tmp_path / "data")


@pytest.mark.parametrize("insensitive", [True, False], ids=["case-insensitive", "case-sensitive"])
@pytest.mark.parametrize("evidence", ["kept-spelling", "file-id"])
def test_a_git_root_in_another_spelling_is_admitted_only_where_its_volume_keeps_it_as_that_root(tmp_path, monkeypatch,
                                                                                               insensitive, evidence):
    """The volume, not Git's spelling or the host running this test, decides if the root has another name."""
    from ouroboros import workspace_admission
    from ouroboros.workspace_admission import WorkspaceRootError, validate_workspace_root

    held, variant = tmp_path.resolve() / "Shared", tmp_path.resolve() / "sHARED"
    for folder in (held, variant, held / "inside"):
        folder.mkdir(exist_ok=True)
    # Windows may canonicalize case during resolve, before the simulated volume answers either read.
    resolve = pathlib.Path.resolve
    monkeypatch.setattr(pathlib.Path, "resolve", lambda path, *a, **k: path if str(path) == str(variant)
                        else resolve(path, *a, **k))
    same_id = insensitive and evidence == "file-id"
    identities = {str(held): (2, 9), str(variant): (2, 9 if same_id else 10), str(held / "inside"): (2, 11)}
    monkeypatch.setattr(workspace_admission, "directory_file_id", lambda path: identities.get(str(path)))
    monkeypatch.setattr(workspace_admission, "kept_path", lambda path: held
                        if insensitive and evidence == "kept-spelling" and str(path) == str(variant) else path)
    monkeypatch.setattr("ouroboros.workspace_admission.subprocess.run",
                        lambda args, **kw: subprocess.CompletedProcess(args, 0, f"false\n{held}\n".encode(), b""))
    admit = {"system_repo_dir": tmp_path / "sys", "drive_root": tmp_path / "data"}
    if insensitive:
        assert validate_workspace_root(str(variant), **admit) == variant, "Git's root, in the spelling it was given"
    else:
        with pytest.raises(WorkspaceRootError, match="git worktree root"):
            validate_workspace_root(str(variant), **admit)
    with pytest.raises(WorkspaceRootError, match="git worktree root"):
        validate_workspace_root(str(held / "inside"), **admit)
    assert validate_workspace_root(str(held), **admit) == held


def test_a_real_git_root_named_in_its_other_case_is_admitted_where_this_volume_reads_both_as_it(tmp_path):
    """#5153 on the volume these tests run on, asked, never assumed: a repository made as ``Shared`` and admitted as
    ``sHARED``. Where both open one directory it is Git's root, even without a kept spelling; a subfolder refuses."""
    import os

    from ouroboros.workspace_admission import WorkspaceRootError, validate_workspace_root

    made = git_repository(tmp_path / "Shared", unborn=True)
    swapped = made.parent / "sHARED"
    if not (swapped.exists() and os.path.samefile(made, swapped)):
        pytest.skip("a case-sensitive volume: sHARED is another folder, nothing to admit as Git's root")
    (made / "inside").mkdir()
    admit = {"system_repo_dir": tmp_path / "sys", "drive_root": tmp_path / "data"}
    admitted = validate_workspace_root(str(swapped), **admit)
    assert admitted is not None and os.path.samefile(admitted, made)
    with pytest.raises(WorkspaceRootError, match="git worktree root"):
        validate_workspace_root(str(swapped / "inside"), **admit)


def test_resolve_room_workspace_loud_fails_when_registry_is_unreadable(tmp_path, monkeypatch):
    """An UNREADABLE registry is not the same fact as "no working_dir".

    Swallowing the read error returned ("", "") — indistinguishable from a file-less
    project — so admission continued and the task ran workspace-less on the
    self_modification profile over the SYSTEM repo. That is the same silent
    degradation the v6.58.0 loud-fail invariant exists to kill."""
    import ouroboros.projects_registry as projects_registry
    from ouroboros.workspace_admission import resolve_room_workspace

    data = tmp_path / "data"
    data.mkdir()

    def _boom(*_a, **_kw):
        raise OSError("registry unreadable")

    monkeypatch.setattr(projects_registry, "get_project", _boom)

    resolved, error = resolve_room_workspace(
        drive_root=data, system_repo_dir=tmp_path / "sys", project_id="room"
    )
    assert resolved == ""
    assert error, "an unreadable registry must NOT resolve to a silent workspace-less task"
    assert "unreadable" in error and "room" in error

    # An explicit workspace_root never consults the registry, so it is unaffected.
    ws = tmp_path / "explicit"
    _init_git_repo(ws)
    resolved_x, error_x = resolve_room_workspace(
        drive_root=data, system_repo_dir=tmp_path / "sys", project_id="room",
        explicit_workspace=str(ws),
    )
    assert error_x == "" and resolved_x == str(ws.resolve())


# --- 2.4 coop no-op + checkpoint-commit ----------------------------------------


def test_checkpoint_commit_coop_roots_commits_dirty_tree_and_skips_secrets(tmp_path, monkeypatch):
    from ouroboros.coop_checkpoint import checkpoint_commit_coop_roots
    from ouroboros.task_results import write_task_result

    projects_root = tmp_path / "projects"
    projects_root.mkdir()
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(projects_root))
    data = tmp_path / "data"
    data.mkdir()

    tree = projects_root / "coop_root1"
    _init_git_repo(tree)
    # Child result records the coop tree as its write_root.
    write_task_result(
        data, "child1", "completed",
        delegation_role="subagent", parent_task_id="root1", root_task_id="root1",
        task_constraint={"mode": "acting_subagent", "surface": "external_workspace", "write_root": str(tree)},
    )
    # Dirty tree: one normal file + one credential-shaped file.
    (tree / "feature.txt").write_text("new work\n", encoding="utf-8")
    (tree / ".env").write_text("SECRET=x\n", encoding="utf-8")

    receipts = checkpoint_commit_coop_roots(data, "root1", title="Site build")
    assert len(receipts) == 1
    receipt = receipts[0]
    assert receipt["committed"] is True and receipt.get("sha")
    assert any(s["path"] == ".env" for s in receipt["skipped_sensitive"])
    # The commit exists with the expected message; .env stayed uncommitted.
    # encoding pinned: Windows decodes subprocess text with the ANSI code page,
    # mangling the em-dash in the commit subject.
    log_out = subprocess.run(
        ["git", "log", "-1", "--format=%s"], cwd=str(tree),
        capture_output=True, text=True, encoding="utf-8",
    ).stdout
    assert "ouroboros: checkpoint after task root1 — Site build" in log_out
    status = subprocess.run(["git", "status", "--porcelain"], cwd=str(tree), capture_output=True, text=True).stdout
    assert ".env" in status  # still dirty/untracked — never baked into history

    # Live tree tasks -> the checkpoint is skipped entirely.
    (tree / "more.txt").write_text("y\n", encoding="utf-8")
    assert checkpoint_commit_coop_roots(data, "root1", has_live_tree_tasks=True) == []


def test_checkpoint_ignores_readonly_children_and_bare_workspace_roots(tmp_path, monkeypatch):
    """Delegation-usefulness fix (owner 2026-08-30): a READ-ONLY child's
    workspace_root must never qualify a coop tree for the checkpoint commit -
    a research task auto-committed the owner's pre-existing dirty tree it never
    wrote to. Mutative authority (constraint write_root, non-readonly mode) is
    the only qualifier."""
    from ouroboros.coop_checkpoint import checkpoint_commit_coop_roots
    from ouroboros.task_results import write_task_result

    projects_root = tmp_path / "projects"
    projects_root.mkdir()
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(projects_root))
    data = tmp_path / "data"
    data.mkdir()

    tree = projects_root / "coop_ro"
    _init_git_repo(tree)
    # Pre-existing dirt the readonly child had nothing to do with.
    (tree / "owner_wip.txt").write_text("uncommitted owner work\n", encoding="utf-8")

    # 1) A readonly child that merely OBSERVED the tree (workspace_root, no
    #    write_root, local_readonly mode) never qualifies it.
    write_task_result(
        data, "child-ro", "completed",
        delegation_role="subagent", parent_task_id="root-ro", root_task_id="root-ro",
        workspace_root=str(tree),
        task_constraint={"mode": "local_readonly_subagent", "surface": "external_workspace"},
    )
    assert checkpoint_commit_coop_roots(data, "root-ro") == []
    status = subprocess.run(["git", "status", "--porcelain"], cwd=str(tree),
                            capture_output=True, text=True).stdout
    assert "owner_wip.txt" in status, "the dirty tree stays exactly as the owner left it"

    # 2) A mutative child qualifying via bare workspace_root only (no granted
    #    write_root) does not qualify either: authority, not presence.
    write_task_result(
        data, "child-ws", "completed",
        delegation_role="subagent", parent_task_id="root-ro", root_task_id="root-ro",
        workspace_root=str(tree),
        task_constraint={"mode": "acting_subagent", "surface": "external_workspace"},
    )
    assert checkpoint_commit_coop_roots(data, "root-ro") == []

    # 3) The readonly PREDICATE itself must skip: a readonly child whose
    #    constraint somehow carries a write_root still never qualifies.
    write_task_result(
        data, "child-ro-wr", "completed",
        delegation_role="subagent", parent_task_id="root-ro", root_task_id="root-ro",
        workspace_root=str(tree),
        task_constraint={"mode": "local_readonly_subagent",
                         "surface": "external_workspace", "write_root": str(tree)},
    )
    assert checkpoint_commit_coop_roots(data, "root-ro") == []

    # 4) Positive control: a MUTATIVE child granted write_root still gets its
    #    coop tree checkpointed - the fix narrows attribution, not capability.
    write_task_result(
        data, "child-mut", "completed",
        delegation_role="subagent", parent_task_id="root-ro", root_task_id="root-ro",
        workspace_root=str(tree),
        task_constraint={"mode": "acting_subagent",
                         "surface": "external_workspace", "write_root": str(tree)},
    )
    committed = checkpoint_commit_coop_roots(data, "root-ro")
    assert [row["root"] for row in committed] == [str(tree)]
    status = subprocess.run(["git", "status", "--porcelain"], cwd=str(tree),
                            capture_output=True, text=True).stdout
    assert "owner_wip.txt" not in status, "the granted tree got its checkpoint commit"


def test_checkpoint_never_commits_a_folder_a_project_holds_attached(tmp_path, monkeypatch):
    """#6668 defect 1: the under-projects-root check ALONE qualified an
    OWNER-ATTACHED repository for the checkpoint commit — a Project holding the
    folder as its ``working_dir`` had the owner's half-done edits and staging
    baked into a local commit by ``git add -A``. The registry is read strictly:
    an attached folder (or a repository inside one) is never committed, and an
    unreadable registry — an owner that cannot be read — qualifies nothing
    (fail-closed)."""
    from ouroboros.coop_checkpoint import checkpoint_commit_coop_roots
    from ouroboros.projects_registry import create_project, update_project
    from ouroboros.task_results import write_task_result

    projects_root = tmp_path / "projects"
    projects_root.mkdir()
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(projects_root))
    data = tmp_path / "data"
    data.mkdir()

    attached = projects_root / "owner_repo"
    _init_git_repo(attached)
    (attached / "half-done.txt").write_text("the owner's unfinished edits\n", encoding="utf-8")
    create_project(data, "owner_repo", name="Owner Repo", origin="test")
    update_project(data, "owner_repo", working_dir=str(attached))
    write_task_result(
        data, "child-attached", "completed",
        delegation_role="subagent", parent_task_id="root-att", root_task_id="root-att",
        workspace_root=str(attached),
        task_constraint={"mode": "acting_subagent", "surface": "external_workspace",
                         "write_root": str(attached)},
    )

    def _porcelain(folder):
        return subprocess.run(["git", "status", "--porcelain"], cwd=str(folder),
                              capture_output=True, text=True).stdout

    # 1) The attached folder itself: a granted write_root under the projects root
    #    does NOT make it host-minted. No commit; the owner's pile stays untouched.
    assert checkpoint_commit_coop_roots(data, "root-att") == []
    assert "half-done.txt" in _porcelain(attached), "the attached folder stays exactly as the owner left it"

    # 2) A repository INSIDE the attached folder is the owner's territory too.
    inside = attached / "nested"
    _init_git_repo(inside)
    (inside / "wip.txt").write_text("half-done inside\n", encoding="utf-8")
    write_task_result(
        data, "child-inside", "completed",
        delegation_role="subagent", parent_task_id="root-att", root_task_id="root-att",
        workspace_root=str(inside),
        task_constraint={"mode": "acting_subagent", "surface": "external_workspace",
                         "write_root": str(inside)},
    )
    assert checkpoint_commit_coop_roots(data, "root-att") == []
    assert "wip.txt" in _porcelain(inside), "the owner's repo inside the attached folder stays untouched"

    # 3) An UNREADABLE registry: the owner of the folder cannot be read, so no
    #    tree is proven host-minted — the checkpoint fails closed over everything.
    registry = data / "state" / "projects.json"
    saved = registry.read_bytes()
    registry.write_text("{ not json", encoding="utf-8")
    assert checkpoint_commit_coop_roots(data, "root-att") == []
    assert "half-done.txt" in _porcelain(attached), "an unreadable registry commits nothing"

    # 4) The fix narrows attribution, not capability: once the registry reads
    #    clean again, a tree it does NOT hold as attached keeps its checkpoint.
    registry.write_bytes(saved)
    plain = projects_root / "coop_plain"
    _init_git_repo(plain)
    (plain / "work.txt").write_text("host-minted work\n", encoding="utf-8")
    write_task_result(
        data, "child-plain", "completed",
        delegation_role="subagent", parent_task_id="root-plain", root_task_id="root-plain",
        task_constraint={"mode": "acting_subagent", "surface": "external_workspace",
                         "write_root": str(plain)},
    )
    committed = checkpoint_commit_coop_roots(data, "root-plain")
    assert [row["root"] for row in committed] == [str(plain)] and committed[0]["committed"] is True
