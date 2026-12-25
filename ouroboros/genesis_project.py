"""Durable, standalone projects for a genesis acting child: not a checkout, not in the private-copy
records and never pruned by age."""

from __future__ import annotations

import logging
import os
import posixpath
import stat
import time
from functools import partial
from pathlib import Path
from subprocess import SubprocessError
from typing import Any, Optional

from ouroboros import subagent_worktrees as sw

log = logging.getLogger(__name__)


def provision_genesis_project(
    *,
    repo_dir: Any,
    task_id: Any,
    parent_task_id: str = "",
    projects_root: Optional[Any] = None,
    data_dir: Optional[Any] = None,
    dir_name: str = "",
) -> sw.WorktreeHandle:
    """Provision a durable, isolated, EMPTY git project for a genesis acting child.

    Unlike a worktree this is a standalone repo (not a checkout of the live body)
    under the durable projects root. It is the deliverable itself and is NEVER
    GC-pruned, so it is intentionally not added to the worktree registry. The
    child builds the whole project here and returns a ``workspace.patch`` that is
    a diff from the empty initial commit (``base_sha``).

    ``dir_name`` names the genesis directory meaningfully (e.g. the project name,
    readable Unicode via ``project_folder_basename``) instead of the raw task id, so
    sibling builders share a recognizable project root; the handle's binding
    identity stays ``task_id`` (I, v6.39). Existing folders are never renamed.
    """
    from ouroboros import work_domain
    from ouroboros.project_facts import project_folder_basename
    from ouroboros.project_sources import (
        project_allocation_occupied, project_allocation_root, require_mapped_project_directory,
        require_project_allocation,
    )
    from ouroboros.project_volume import registered_project_children

    geometry = {"system_repo_dir": repo_dir, "drive_root": sw._data_dir(data_dir)}
    root = project_allocation_root(projects_root)
    # A copies subtree elsewhere under the parent is fine; check the actual claimed path below.
    require_project_allocation(root, whole_root=True, **geometry)
    safe_task = project_folder_basename(dir_name) or sw._safe_name(task_id)
    # Occupied names include dangling links. Skip them without resolving their targets,
    # then claim a checked address exclusively so a concurrent claimant still wins.
    backend_root = work_domain.container_path(root) if work_domain.is_work(root) else ""
    registered = registered_project_children(root, drive_root=geometry["drive_root"], mapped=bool(backend_root))
    _suffix = 0
    while True:
        proj = root / (f"{safe_task}_{_suffix}" if _suffix else safe_task)
        if backend_root and posixpath.dirname(work_domain.container_path(proj)) != backend_root:
            from ouroboros.launch_roots import WorkRootUnavailable

            raise WorkRootUnavailable("The new project folder must stay inside Folder for new projects in the execution domain.")
        if registered(proj.name) or project_allocation_occupied(proj, mapped=bool(backend_root)):
            _suffix += 1
            continue
        require_project_allocation(proj, **geometry)
        work_domain.make_dirs(root)
        try:
            (work_domain.make_dir if backend_root else os.mkdir)(proj)
            break
        except FileExistsError:
            _suffix += 1
        except OSError as exc:
            if not backend_root or work_domain.exit_unconfirmed(exc):
                raise
            try:
                occupied = project_allocation_occupied(proj, mapped=True)
            except (OSError, RuntimeError, ValueError, SubprocessError):
                occupied = False  # a failed observation cannot replace the original mkdir error
            if not occupied:
                raise
            _suffix += 1
    if backend_root:
        # The service cannot account for a claim it cannot see. Keep it and do not start Git.
        require_mapped_project_directory(proj)
    else:
        proj = proj.resolve()
        if proj.parent != root:
            raise RuntimeError(f"genesis project escaped its root: {proj}")
    git = partial(sw._git, proj, run=partial(work_domain.run, timeout=30)) if backend_root else partial(sw._git, proj)
    try:
        git("init")
        # A fresh repo may have no commit identity; set a local one for the seed
        # commit only (does not touch the user's global git config).
        git(
            "-c", "user.email=ouroboros@localhost",
            "-c", "user.name=Ouroboros",
            "commit", "--allow-empty", "-m", "genesis: empty project",
        )
        base_sha = git("rev-parse", "HEAD").stdout.strip()
    except Exception as exc:
        # Remove only our own claim, once Git no longer has custody of it.
        if not work_domain.exit_unconfirmed(exc):
            try:
                work_domain.remove_tree(proj, local=sw._force_rmtree)
            except (OSError, RuntimeError, ValueError, SubprocessError):
                log.warning("Could not clean up failed genesis project %s", proj, exc_info=True)
        raise
    return sw.WorktreeHandle(
        task_id=str(task_id),
        path=str(proj),
        branch="",
        base_sha=base_sha,
        repo_dir=str(proj),
        created_at=time.time(),
        parent_task_id=str(parent_task_id or ""),
    )


def genesis_head(path: str) -> str:
    """The standalone checkout's HEAD in its own domain, "" when it is not there. Unconfirmed execution raises."""
    from ouroboros import work_domain

    target = Path(path)
    if work_domain.managed():
        target = work_domain.project_path(work_domain.settle(path))
        work_domain.project_git_address(target)
        try:
            if not stat.S_ISDIR(work_domain.lstat(target / ".git", pinned=True).st_mode):
                return ""
        except (FileNotFoundError, NotADirectoryError):
            return ""
    elif not target.is_dir():
        return ""
    result = sw._git(target, "--git-dir=.git", "rev-parse", "HEAD", check=False,
                     run=partial(work_domain.run, timeout=5))
    return result.stdout.strip() if result.returncode == 0 else ""


def remove_genesis_project(path: str, *, projects_root: Optional[Any] = None, task_id: str = "",
                           data_dir: Optional[Any] = None) -> bool:
    """Best-effort removal of a provisioned-but-unused genesis project.

    Only removes a path strictly INSIDE the configured projects root (never an
    arbitrary caller path). Used to clean up a genesis project whose schedule was
    rejected before the child ran; genesis projects are otherwise durable. With
    ``task_id``, the owner's keep of that task (``owner_keep``) keeps it.
    """
    from ouroboros.config import get_subagent_projects_root
    from ouroboros import owner_keep, work_domain

    if task_id:
        with owner_keep.gate(sw._data_dir(data_dir), task_id, timeout_sec=0) as why:
            return False if why else remove_genesis_project(path, projects_root=projects_root, data_dir=data_dir)

    if not str(path or "").strip():
        return False
    root = Path(projects_root) if projects_root else Path(get_subagent_projects_root())
    root = work_domain.settle(root.expanduser())
    target = work_domain.settle(path)
    if work_domain.managed():
        try:
            # Compare the same pinned spelling as provision does. Check both geometries so a
            # nested mapping cannot redirect disposal to a different directory in the executor.
            root, target = work_domain.project_path(root), work_domain.project_path(target)
            if target.parent != root or posixpath.dirname(work_domain.container_path(target)) != work_domain.container_path(root):
                return False
            work_domain.require_unshadowed_tree(target)
            try:
                if not stat.S_ISDIR(work_domain.lstat(target, pinned=True).st_mode):
                    return False
            except FileNotFoundError:
                return not work_domain.lexists(target)  # both views must agree it is gone
            work_domain.remove_tree(target)
            return not work_domain.lexists(target)
        except (OSError, RuntimeError, ValueError, SubprocessError):
            log.warning("Mapped genesis folder removal not confirmed for %s", target, exc_info=True)
            return False
    if target == root or not target.is_relative_to(root):
        return False
    if target.exists():
        sw._force_rmtree(target)
    return True
