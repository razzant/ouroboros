"""Workspace-task admission SSOT (v6.58.0, slice 1).

ONE validator + room-workspace resolver shared by the surfaces that turn a
folder into a task's active workspace:

- ``gateway/tasks.py::api_tasks_create`` (the `/api/tasks` HTTP path),
- ``supervisor/workers.py::promote_chat_to_task`` (the in-agent promote/route
  path — previously a DEGRADED twin that set ``workspace_root`` as a raw string
  with no validation), and
- owner-selected Presence folders (local configuration and turn admission).

Two invariants this module enforces (BIBLE P3/P5):

1. **One admission path.** These surfaces call ``validate_workspace_root`` — the
   SAME folder + Git geometry + repo/data-overlap check — so they cannot drift.
2. **Loud fail over silent self_modification.** A task born in a project ROOM
   whose ``working_dir`` is SET-but-unusable (deleted/moved/invalid Git root)
   must fail LOUDLY at admission, never silently run workspace-less — a
   workspace-less task resolves to the ``self_modification`` tool profile over the
   system repo (``tool_access.active_tool_profile``), which is exactly the danger
   the projects feature exists to steer work AWAY from.

The heavy per-task preflight (git snapshot + toolchain probes) stays on the
creation surface that can afford it: the async gateway handler runs it inline;
the promote path runs it under a hard time cap. ``resolve_room_workspace`` does
only the registry read and the folder validation. For a folder inside a
deployment's mapping, whichever surface names it, that validation includes a
bounded Git check in the work container: ``git rev-parse``, and a look for Git
itself when that exits 127, each with a 5-second timeout.
"""
from __future__ import annotations

import logging
import os
import pathlib
import stat
import subprocess
from typing import Any, NamedTuple, Optional

from ouroboros.git_selection import without_repository_overrides
from ouroboros.platform_layer import bootstrap_process_path

log = logging.getLogger(__name__)


class WorkspaceRootError(ValueError):
    """A workspace_root that is missing, overlapping, or has invalid Git geometry. An overlap refusal keeps the guard's
    own reason (``overlap``): the Ouroboros root it overlaps and whether the path lies ``inside`` it or holds it
    (``around``); a folder inside a repository keeps that repository's root (``git_root``) and the overlap that would
    refuse that root in turn (``git_root_holds``), if any. So a caller names what works instead without resolving the
    path again (``child_source_hint``)."""

    def __init__(self, message: str, *, overlap: tuple[str, str] = ("", ""), git_root: str = "", git_root_holds: str = "") -> None:
        super().__init__(message)
        self.overlap, self.git_root, self.git_root_holds = overlap, git_root, git_root_holds


def package_git_ceiling(folder: Any) -> str:
    """The folder above which Git started in ``folder`` looks for no repository, else "". Only an installed package sets
    one: the library that holds its body, and its data folder. Both may lie inside a person's project, whose repository
    no task there chose (#6067). A repository or worktree in the data, a task's own among them, and a project's folder
    are found as ever. Git compares the entry with the spelling its volume keeps (``kept_path``)."""
    from ouroboros.launch_roots import data_dir, packaged_body

    if not packaged_body():
        return ""
    place, data = (kept_path(pathlib.Path(os.path.realpath(path))) for path in (folder, data_dir()))
    if packaged_body(place):
        return str(next(above for above in place.parents if not packaged_body(above)))
    return str(data if data in place.parents else data.parent) if place.is_relative_to(data) else ""


def package_git_env(folder: Any, env: Any = None) -> Any:
    """``env`` (None: this process's own) for a command in ``folder`` that may start Git: ``package_git_ceiling`` ahead
    of the ceilings it already has, and the very same ``env`` where there is none. Git follows a repository it is named
    past every ceiling, so one named to this program's own start (``GIT_DIR`` and its like) is dropped; what the caller
    names for its command, a private index for one, stays. A path that holds the separator of Git's list cannot stand in
    it. There Git started outside a repository (``_repository_below``) reads the folder it runs in and searches none
    (``GIT_DIR=.git``, as Git itself starts one in a submodule)."""
    ceiling = package_git_ceiling(folder) if folder is not None else ""
    if not ceiling:
        return env
    given = os.environ if env is None else env
    kept = without_repository_overrides(given)
    env = {name: value for name, value in given.items() if name in kept or os.environ.get(name) != value}
    if os.pathsep not in ceiling:
        env["GIT_CEILING_DIRECTORIES"] = os.pathsep.join(filter(None, (ceiling, env.get("GIT_CEILING_DIRECTORIES"))))
    elif "GIT_DIR" not in env and not _repository_below(folder, pathlib.Path(ceiling), env):
        env["GIT_DIR"] = ".git"
    return env


def _repository_below(folder: Any, ceiling: pathlib.Path, env: dict) -> bool:
    """Whether Git's own search from ``folder`` ends below ``ceiling``. Git passes over a ``.git`` that is no repository
    (an empty folder, one half made) and searches on above, so a marker (``has_git_metadata``) proves nothing here: Git
    is asked about each by its path, which starts no search. One it does not confirm counts as none."""
    start = kept_path(pathlib.Path(os.path.realpath(folder)))
    for place in (start, *start.parents):
        if place == ceiling or not place.is_relative_to(ceiling):
            break
        if os.path.lexists(place / ".git"):
            try:
                subprocess.run(["git", "rev-parse", "--resolve-git-dir", str(place / ".git")], cwd=start, check=True,
                               capture_output=True, timeout=5, env={**env, "GIT_DIR": ".git"})
                return True
            except (OSError, subprocess.SubprocessError):
                continue
    return False


def has_git_metadata(root: pathlib.Path, *, mount_boundary: Optional[pathlib.Path] = None) -> bool:
    """Match Git's ancestor search. ``GIT_CEILING_DIRECTORIES`` reads as Git's setup.c
    (``canonicalize_ceiling_entry``) does: only absolute entries count; an entry before an empty
    one is resolved (dropped if it cannot be), one after it is compared literally in Git's own
    ``/`` spelling. A ceiling is excluded with its ancestors and only as a strict ancestor of
    ``root``. A ``mount_boundary`` Git reported and an installed package's own ceiling
    (``package_git_ceiling``) stop the search separately, at the strict ancestor
    that is the same physical directory (``workspace_copies.same_directory``): Git names that folder
    physically, so another spelling of it (a case alias) stops the search too. An installed package's
    folder has none, whatever lies above the library: ``launch_roots.package_git_answer``."""
    from ouroboros.launch_roots import packaged_body
    from ouroboros.workspace_copies import same_directory

    if packaged_body(root):
        return False
    stops = [stop for stop in (mount_boundary, package_git_ceiling(root)) if stop]
    resolved: set = set()
    literal: set = set()
    after_empty = False
    for entry in os.environ.get("GIT_CEILING_DIRECTORIES", "").split(os.pathsep):
        if not entry:
            after_empty = True
        elif not os.path.isabs(entry):
            continue
        elif after_empty:  # Git drops one trailing slash and nothing else ("//", ".", ".." stay)
            literal.add(entry[:-1] if len(entry) > 1 and entry.endswith("/") else entry)
        else:
            try:  # strict, as Git drops an entry it cannot resolve (a missing end names no ancestor)
                resolved.add(pathlib.Path(entry).resolve(strict=True))
            except (OSError, RuntimeError):
                continue
    for parent in (root, *root.parents):
        if parent != root and (parent in resolved or parent.as_posix() in literal
                               or any(same_directory(parent, stop) for stop in stops)):
            break
        if (parent / ".git").exists() or (parent / ".git").is_symlink():
            return True
    return False


def _git_root_probe_failure(result: subprocess.CompletedProcess[str]) -> str:
    if result.returncode == 0:
        return "git rev-parse did not report a worktree root"
    from ouroboros.redaction import redact_projection

    # Redact before clipping, so the clip does not turn a whole secret into an unmatched fragment.
    redacted = redact_projection(result.stderr or "").value
    detail = " ".join(redacted.split())
    detail = "".join(char for char in detail if char.isprintable())
    if len(detail) > 600:
        detail = detail[:600] + "…"
    return f"git rev-parse exited {result.returncode}" + (f": {detail}" if detail else "")


def _run_work_probe(argv: list[str], root: pathlib.Path, **kwargs: Any) -> subprocess.CompletedProcess:
    """One Git probe of a mapped folder, run where its work runs and never on the service. A refusal that says nothing
    started there refuses the folder; any other failure keeps its type, since a command may have run."""
    from ouroboros import work_domain

    def refuse_local(*_args: Any, **_kwargs: Any) -> None:
        raise WorkspaceRootError("workspace_root is no longer mapped")

    try:
        return work_domain.run(argv, cwd=str(root), capture_output=True, timeout=5, local_run=refuse_local, **kwargs)
    except (work_domain.WorkDomainRefused, RuntimeError) as exc:
        if getattr(exc, "process_not_started", None) is not True:
            raise
        raise WorkspaceRootError(f"workspace_root Git probe did not start: {exc}") from exc


def _managed_git_metadata(address: str, *, check_bare: bool = False, unsearched: str = "") -> bool:
    """Check mapped Git markers along the executor's directory ancestry, up to the folder Git named as the first one
    on another filesystem (``unsearched``): a ``.git`` there or above belongs to a tree Git never examined. The folder's
    own marker must round-trip through the mappings; an ancestor's is read at the host path its container address names
    (the most specific backend mapping), even when another mapping of that host folder spells it first."""
    from ouroboros import work_domain
    from ouroboros.confined_files import confined_directory
    from ouroboros.execution_domain import managed_executor_ref
    from ouroboros.workspace_executor_paths import BackendPathNoMatch, map_backend_path_lexical

    backend = pathlib.PurePosixPath(address)
    for parent in (backend, *backend.parents):
        if parent != backend and str(parent) == unsearched:
            break
        try:
            marker_address = str(parent / ".git")
            if parent == backend:
                work_domain.lstat(work_domain.mapped_host_path(marker_address), pinned=True)
            else:
                # Git searched this backend ancestor. Do not choose a new backend from its host spelling.
                marker = map_backend_path_lexical(managed_executor_ref(), marker_address, posix_names=True)
                with confined_directory(marker.anchor, marker.parts[1:-1], search_only=True) as held:
                    os.stat(marker.name, dir_fd=held.handle, follow_symlinks=False)
        except (BackendPathNoMatch, FileNotFoundError):
            continue
        return True
    if not check_bare:
        return False
    # Bare repositories have no .git marker. Require their layout as Git does (HEAD, objects/ and refs/), so a plain
    # folder with a file called HEAD beside a folder called objects can still be attached.
    try:
        head, objects, refs = (work_domain.mapped_host_path(str(backend / name))
                               for name in ("HEAD", "objects", "refs"))
        return (stat.S_ISREG(work_domain.lstat(head, pinned=True).st_mode)
                and all(stat.S_ISDIR(work_domain.lstat(path, pinned=True).st_mode) for path in (objects, refs)))
    except FileNotFoundError:
        return False


def _check_managed_git_root(address: str, git_root: str,
                            result: Optional[subprocess.CompletedProcess[str]], failure: str,
                            *, git_missing: bool) -> bool:
    if git_root:
        if git_root != address:
            from ouroboros import work_domain
            try:  # a call names folders as the service does; a root outside the mappings is none it can name
                named = str(work_domain.mapped_host_path(git_root))
            except ValueError:
                named = ""
            raise WorkspaceRootError(f"workspace_root must be the git worktree root: {git_root}", git_root=named)
        return True
    stderr = (result.stderr or "") if result is not None else ""
    if git_missing or stderr.strip().startswith("fatal: not a git repository"):
        from ouroboros.body_candidate import _PROBE_NO_REPO

        miss = _PROBE_NO_REPO.fullmatch(stderr)  # only Git's whole message names where its search stopped
        unsearched = (miss["unsearched"] or "") if miss else ""
        try:
            if not _managed_git_metadata(address, check_bare=git_missing, unsearched=unsearched):
                return False
        except OSError as exc:
            raise WorkspaceRootError(f"workspace_root Git metadata could not be examined: {exc}") from exc
    reason = _git_root_probe_failure(result) if result is not None else failure
    raise WorkspaceRootError(f"workspace_root Git worktree could not be resolved: {reason}")


def _mapped_project_path(root: pathlib.Path) -> pathlib.Path:
    """The deployment's spelling of a mapped Project folder (``work_domain.project_path``). An older row may name its
    folder through a link of the service's own, outside every mapping: it answers as the mapped folder that link
    leads to (``work_domain.work_spelling``), and links inside the work stay unresolved."""
    from ouroboros import work_domain

    direct = root.is_absolute() and ".." not in root.parts and "\0" not in str(root)
    spelling = work_domain.work_spelling(root) if direct else ""
    return work_domain.project_path(pathlib.Path(spelling) if spelling else root)


def validate_project_workspace(value: Any, *, system_repo_dir: Any, drive_root: Any,
                               owner_picker: bool = False) -> Optional[pathlib.Path]:
    """Classify a Project's folder as every reader does (``validate_workspace_root``); the owner's picker also refuses
    one outside the deployment's mappings."""
    return validate_workspace_root(value, system_repo_dir=system_repo_dir, drive_root=drive_root,
                                   project_picker=owner_picker)


class WorkspaceAdmission(NamedTuple):
    """Validated folder with the executor's Git classification (None for the service's own folders)."""

    root: pathlib.Path
    managed_git: bool | None = None


def validate_workspace_root(
    value: Any,
    *,
    system_repo_dir: Any,
    drive_root: Any,
    copy_source_area: Any = None,
    project_picker: bool = False,
) -> Optional[pathlib.Path]:
    """Return just the admitted folder (or None); see ``inspect_workspace_root`` for geometry and refusals."""
    admitted = inspect_workspace_root(value, system_repo_dir=system_repo_dir, drive_root=drive_root,
                                      copy_source_area=copy_source_area, project_picker=project_picker)
    return admitted.root if admitted else None


def inspect_workspace_root(
    value: Any,
    *,
    system_repo_dir: Any,
    drive_root: Any,
    copy_source_area: Any = None,
    project_picker: bool = False,
) -> WorkspaceAdmission | None:
    """Admit an existing ordinary folder or Git worktree root, return ``None`` for
    empty input, or raise ``WorkspaceRootError``. Git is optional, but an
    existing repository must resolve to its worktree root, not a subdirectory:
    the root Git names or another name of that same directory (#5153). The
    folder keeps the spelling it was given; a mapped folder takes the
    deployment's own (``work_domain.project_path``). Repo/data overlap and broken
    addresses never become workspace-less tasks.

    One domain for every reader: under a managed deployment a folder inside its mappings is examined where its work
    runs, by Git there and held metadata here, whichever surface names it (a Project's folder view, an explicit
    ``workspace_root``, a promotion, a due follow-up, a delegated child's folder). ``project_picker`` (the owner's
    choice in a picker) also refuses a folder outside the mappings; any other unmapped folder is a task's own, checked
    by the service's Git.

    ``copy_source_area`` is the one folder of runtime data a worktree child's copy SOURCE may lie in: the
    scheduling work's own task drive. The child writes its copy outside runtime data (its destination keeps
    ``subagent_worktrees._provision_git_copy``'s own refusal); only the copy's Git records reach the source's
    repository: a worktree entry and a branch, removed when the child's copy is retired, and the snapshot's
    objects, which that repository's own gc or the drive's pruning removes. Every other overlap still refuses.
    A mapping never overlaps runtime data (DEPLOYMENT), so that area is always the service's own.
    """
    text = str(value or "").strip()
    if not text:
        return None
    from ouroboros import work_domain
    from ouroboros.git_observation import git_output_line

    root = pathlib.Path(text).expanduser()
    try:
        in_work = work_domain.managed() and (project_picker or work_domain.is_work(root))
    except work_domain.WorkDomainRefused as exc:
        raise WorkspaceRootError(str(exc)) from exc
    if in_work:
        # Recheck the named folder without following work links, in the deployment's spelling (a configured alias,
        # an older row's link of the service's own).
        try:
            root = _mapped_project_path(root)
            address = work_domain.project_git_address(root)
            directory = stat.S_ISDIR(work_domain.lstat(root, pinned=True).st_mode)
        except (OSError, ValueError) as exc:
            raise WorkspaceRootError(f"workspace_root is not an available mapped directory: {text}: {exc}") from exc
    else:
        root = root.resolve(strict=False)
        directory = root.is_dir()
    _refuse_protected_overlap(root, system_repo_dir=system_repo_dir, drive_root=drive_root, admitted=copy_source_area)
    if not directory:
        raise WorkspaceRootError(f"workspace_root is not a directory: {text}")
    if not in_work:
        bootstrap_process_path()

    failure = ""
    argv = ["git", "rev-parse", "--is-bare-repository", "--show-toplevel"]
    try:
        if in_work:
            # Set the locale in the executor even if the service already uses C.
            res = _run_work_probe(["env", "LC_ALL=C", *argv], root)
        else:
            res = subprocess.run(argv, cwd=str(root), capture_output=True, timeout=5, env=package_git_env(root))
        # Keep the previous diagnostic text behavior. The reported path stays in bytes until parsed below.
        res.stderr = (res.stderr or b"").decode("utf-8", "strict" if in_work else "replace").replace(
            "\r\n", "\n").replace("\r", "\n")
    except work_domain.WorkDomainUnsettled:
        raise  # Git may have run: its exit is unconfirmed, never "could not start" (``_run_work_probe``)
    except FileNotFoundError:
        res, failure = None, "could not start git: executable or working directory not found"
    except subprocess.TimeoutExpired:
        res, failure = None, "git rev-parse timed out after 5 seconds"
    except OSError as exc:
        errno_info = f", errno {exc.errno}" if exc.errno is not None else ""
        res, failure = None, f"could not start git ({type(exc).__name__}{errno_info})"
    except (subprocess.SubprocessError, UnicodeError) as exc:
        failure = f"git rev-parse could not complete ({type(exc).__name__})"
        res = None
    bare, _, raw_root = ((res.stdout or b"") if res is not None else b"").partition(b"\n")
    if bare.strip() == b"true":
        raise WorkspaceRootError("workspace_root must be a Git worktree, not a bare repository")
    git_root_text = git_output_line(raw_root) if res is not None and res.returncode == 0 else ""
    if any("\udc80" <= char <= "\udcff" for char in git_root_text):
        raise WorkspaceRootError("workspace_root must be the git worktree root: Git reported a path that is not UTF-8")
    if in_work:
        try:
            git_missing = False
            if res is not None and res.returncode == 127:
                # The launch and Git can both return 127. Ask the same executor
                # whether Git is on PATH without depending on env's diagnostic locale.
                probe = _run_work_probe(["sh", "-c", "command -v git >/dev/null || printf '%s\\n' git-missing"], root)
                git_missing = probe.returncode == 0 and probe.stdout == b"git-missing\n"
            managed_git = _check_managed_git_root(address, git_root_text, res, failure, git_missing=git_missing)
        except work_domain.WorkDomainRefused as exc:
            raise WorkspaceRootError(str(exc)) from exc
        except work_domain.WorkDomainUnsettled:
            raise
        except (OSError, subprocess.SubprocessError) as exc:
            raise WorkspaceRootError(f"workspace_root Git availability could not be checked: {exc}") from exc
        return WorkspaceAdmission(root, managed_git)
    git_root = pathlib.Path(git_root_text).resolve(strict=False) if git_root_text else None
    if git_root is None:
        # A failed probe must not reclassify an existing/broken Git worktree
        # as an ordinary folder (including linked worktrees with a .git file).
        if has_git_metadata(root):
            reason = _git_root_probe_failure(res) if res is not None else failure
            raise WorkspaceRootError(f"workspace_root Git worktree could not be resolved: {reason}")
        return WorkspaceAdmission(root)
    if not matches_git_root(root, git_root):
        holds = ""
        try:  # would the root itself be admitted: asked as for the folder above, a copy source's own area included
            _refuse_protected_overlap(git_root, system_repo_dir=system_repo_dir, drive_root=drive_root, admitted=copy_source_area)
        except WorkspaceRootError as refused:
            holds = refused.overlap[0]
        raise WorkspaceRootError(f"workspace_root must be the git worktree root: {git_root}",
                                 git_root=str(git_root), git_root_holds=holds)
    if str(git_root) != str(root):
        _refuse_protected_overlap(git_root, system_repo_dir=system_repo_dir, drive_root=drive_root,
                                  admitted=copy_source_area)
    if copy_source_area and folders_overlap(root, drive_root) == "inside":
        _refuse_foreign_git_store(root, system_repo_dir=system_repo_dir, drive_root=drive_root, area=copy_source_area)
    return WorkspaceAdmission(root)


def _refuse_foreign_git_store(root: pathlib.Path, *, system_repo_dir: Any, drive_root: Any, area: Any) -> None:
    """A source ``copy_source_area`` admitted keeps its Git directories (``--git-dir``, ``--git-common-dir``) in that
    area or outside runtime data: preparing the copy writes the child's branch, worktree entry and snapshot into them,
    and a ``gitdir:`` file in the area may name any repository. One in another place of runtime data refuses as that
    overlap. Read as the copy primitive reads them, with the service's repository-location variables removed
    (``subagent_worktrees._host_env``)."""
    from ouroboros.subagent_worktrees import _host_env

    for flag in ("--git-dir", "--git-common-dir"):  # one call each, as bytes: a folder name may hold a line break
        try:
            res = subprocess.run(["git", "rev-parse", flag], cwd=str(root), capture_output=True, timeout=5,
                                 env=_host_env())
        except (OSError, subprocess.SubprocessError) as exc:
            reason = type(exc).__name__
            raise WorkspaceRootError(f"workspace_root Git directories could not be resolved ({reason})") from exc
        if res.returncode != 0:
            reason = _git_root_probe_failure(subprocess.CompletedProcess(
                res.args, res.returncode, "", os.fsdecode(res.stderr or b"")))
            raise WorkspaceRootError(f"workspace_root Git directories could not be resolved: {reason}")
        path = pathlib.Path(os.fsdecode((res.stdout or b"").removesuffix(b"\n")))
        git_dir = (path if path.is_absolute() else root / path).resolve(strict=False)
        label, side = _own_root_overlap(git_dir, system_repo_dir=system_repo_dir, drive_root=drive_root)
        in_area = label == "Ouroboros data drive" and side == "inside" and folders_overlap(git_dir, area) == "inside"
        if label and not in_area:
            raise WorkspaceRootError(f"workspace_root keeps its Git directory {git_dir} in the {label}",
                                     overlap=(label, side))


def kept_path(path: pathlib.Path) -> pathlib.Path:
    """``path`` (resolved; a work path by its spelling, ``work_domain.settle``) as its volume keeps it: on macOS
    its deepest existing folder's kept spelling (``platform_darwin_abi.kept_spelling``) followed by the
    not-yet-existing rest as given. Elsewhere, or where no folder answers, the given spelling stays: an error is
    never taken for a physical fact. A work folder is read from a descriptor held without following a link."""
    from ouroboros import work_domain
    from ouroboros.confined_files import confined_directory
    from ouroboros.platform_darwin_abi import IS_DARWIN, kept_spelling

    for depth, folder in enumerate((path, *path.parents) if IS_DARWIN else ()):
        if not work_domain.is_work(folder):
            kept = kept_spelling(str(folder))
        else:
            try:
                with confined_directory(folder.anchor, folder.parts[1:], search_ancestors=True) as held:
                    kept = kept_spelling(str(folder), directory_fd=held.handle)
            except OSError:
                kept = None
        if kept:
            return pathlib.Path(kept, *path.parts[len(path.parts) - depth:])
    return path


def directory_file_id(path: pathlib.Path) -> tuple[int, int] | None:
    """Current device and inode of an existing directory, not a persistent identity."""
    try:
        info = path.expanduser().stat()
    except (OSError, RuntimeError, ValueError):
        return None
    return (info.st_dev, info.st_ino) if info.st_ino and stat.S_ISDIR(info.st_mode) else None


def matches_git_root(workspace: pathlib.Path, toplevel: pathlib.Path) -> bool:
    """Compare resolved paths for an admitted Git worktree or its read tools, not ancestor containment.

    Path equality alone folds case on Windows even where the directory distinguishes it. Read the volume
    only when the strings differ, and never treat missing file IDs as equal.
    """
    if str(workspace) == str(toplevel) or str(kept_path(workspace)) == str(toplevel):
        return True
    identity = directory_file_id(workspace)
    return identity is not None and identity == directory_file_id(toplevel)


def folders_overlap(folder: pathlib.Path, target: pathlib.Path) -> str:
    """Whether two paths name one folder or hold one another, in either direction, and how: ``"inside"`` when
    ``folder`` is ``target`` or lies in it, ``"around"`` when it holds ``target``, else ``""``. Resolved (a work path
    keeps its spelling: the service never follows the work's links), compared case-folded as tool access compares
    spellings, and as one physical folder however the volume keeps it (``kept_path``: case, Unicode form, firmlink).
    This is the geometry ``protected_overlap`` applies to Ouroboros's own roots, as one predicate for any pair; a
    spelling that agrees is never read as proof of an alias the volume does not confirm."""
    from ouroboros import work_domain
    from ouroboros.deliverables_paths import lexical_path_is_relative_to_casefold as within

    left, right = (work_domain.settle(pathlib.Path(path).expanduser()) for path in (folder, target))
    kept, guard = kept_path(left), kept_path(right)
    if within(left, right) or kept.is_relative_to(guard):
        return "inside"
    return "around" if within(right, left) or guard.is_relative_to(kept) else ""


def child_source_hint(exc: BaseException, *, operation: str = "in_place", own_task_drive: Any = "") -> str:
    """What works instead for a writing child's folder the guard refused: inside a repository, the argument that takes its
    root; for overlapping runtime data, worded for its
    geometry (``WorkspaceRootError.overlap``) and the ``operation`` that would use it: ``copy`` (a worktree child's copy
    source, which may lie in this work's own task drive ``own_task_drive``: ``validate_workspace_root``), ``in_place``
    (a child writing the folder itself) or ``delegated`` (a delegated writer, whose results land in the folder); else
    ``""``: every other refusal keeps its own text."""
    git_root = getattr(exc, "git_root", "")
    if git_root and git_root == git_root.strip() and operation != "delegated":  # a call's folder is read without its outer spaces
        if held := exc.git_root_holds:  # a home under Git, say: its root is no folder a child can take
            return f". {git_root} overlaps the {held}, so no writing child takes it; a repository of its own (git init) makes the folder a root."
        takes = (f"A worktree child copies the whole repository: workspace_root={git_root}" if operation == "copy" else
                 f"A child writing in place takes the whole worktree: write_root={git_root}, workspace_root the same or omitted")
        return f". {takes}, with the subfolder named in its objective."
    label, side = getattr(exc, "overlap", ("", ""))
    if label != "Ouroboros data drive" or side not in ("inside", "around"):
        return ""
    instead = ("start a worktree child (write_surface='self_worktree') from a Git copy in this work's own task drive "
               "instead, which writes its own copy outside runtime data and returns its patch")
    if side == "around":
        refused = ("A folder that holds runtime data cannot be a writing child's source, since its copy or its writes "
                   "would take runtime data in: put the exact revision in this work's own candidate that does not "
                   "overlap runtime data (prepare_self_change for Ouroboros's body, the project's own folder for "
                   "another repository) and start the child from it")
    elif operation == "copy" and own_task_drive:
        refused = (f"In runtime data a worktree child copies only from this work's own task drive ({own_task_drive}), "
                   "since preparing the copy writes the child's Git records (a worktree entry, a branch, the snapshot "
                   "commit) into the source's repository: clone the repository into that drive (a clone has its own "
                   "Git store, a copied .git pointer keeps the old one) and start the child from the clone")
    elif operation == "copy":
        refused = ("In runtime data a worktree child copies only from its work's own task drive, and this child has no "
                   "parent work whose drive answers: start it from a Git copy outside runtime data")
    elif operation == "delegated":
        refused = ("A delegated writer's results land in this folder (written in place, or applied back from its "
                   f"copy), and every writing child's writes stay outside runtime data: {instead}")
    else:
        refused = ("A child working in place writes this folder itself, and every writing child's writes stay outside "
                   f"runtime data: {instead}")
    return f". {refused}, or give a read-only child the exact files as input_files."


def _own_root_overlap(root: pathlib.Path, *, system_repo_dir: Any, drive_root: Any) -> tuple[str, str]:
    for value, label in ((system_repo_dir, "Ouroboros system repo"), (drive_root, "Ouroboros data drive")):
        if side := folders_overlap(root, value):
            return label, side
    return "", ""


def protected_overlap(root: pathlib.Path, *, system_repo_dir: Any, drive_root: Any) -> str:
    """Which of Ouroboros's own roots ``root`` (resolved) is inside or around, else ``""``: its system repo or
    data drive, by the one two-way geometry this module owns (``folders_overlap``: case-folded
    spellings and the volume's kept spelling). Attach applies it before ``init_git`` writes anything."""
    return _own_root_overlap(root, system_repo_dir=system_repo_dir, drive_root=drive_root)[0]


def _refuse_protected_overlap(root: pathlib.Path, *, system_repo_dir: Any, drive_root: Any,
                              admitted: Any = None) -> None:
    """Refuse ``root`` overlapping the system repo or the data drive; a folder inside ``admitted`` (a folder in the data
    drive, ``validate_workspace_root``'s ``copy_source_area``) passes the data drive's refusal alone."""
    label, side = _own_root_overlap(root, system_repo_dir=system_repo_dir, drive_root=drive_root)
    if (label == "Ouroboros data drive" and side == "inside" and admitted
            and folders_overlap(root, admitted) == "inside"):
        return
    if label:
        raise WorkspaceRootError(f"workspace_root must not overlap the {label}", overlap=(label, side))


def _mapped_folder_gap(folder: pathlib.Path) -> str:
    """What keeps a mapped folder from serving now, by its own held metadata (no link the work made is followed):
    ``""`` for a directory, ``"missing"`` only when nothing is there. A link, a file or a folder that cannot be
    examined is never taken for absence."""
    from ouroboros import work_domain

    try:
        mode = work_domain.lstat(folder, pinned=True).st_mode
    except FileNotFoundError:
        return "missing"
    except (OSError, ValueError) as exc:
        return f"cannot be examined: {type(exc).__name__}: {exc}"
    return "" if stat.S_ISDIR(mode) else "not a directory"


def unavailable_workspace_address(value: Any, *, system_repo_dir: Any, drive_root: Any) -> str:
    """The resolved address of a selected folder that is merely absent now, else ``""``.

    Work that keeps a known folder (#1799, owner choice A) starts with that address
    instead of waiting or falling back, as a direct room keeps its missing folder
    (``room_chat_lens_dir``). Only absence qualifies: the repo/data overlap refusal of
    ``validate_workspace_root`` still applies, and anything at the path (a file, a bare
    or non-root Git tree) keeps its own refusal. A mapped folder answers by its held metadata.
    """
    text = str(value or "").strip()
    if not text:
        return ""
    from ouroboros import work_domain

    try:
        root = pathlib.Path(text).expanduser()
        mapped = work_domain.is_work(root)
        if not mapped and root.is_symlink():
            return ""  # A broken link is present and needs repair. Never substitute its missing destination.
        root = _mapped_project_path(root) if mapped else root.resolve(strict=False)
        _refuse_protected_overlap(root, system_repo_dir=system_repo_dir, drive_root=drive_root)
        absent = _mapped_folder_gap(root) == "missing" if mapped else not (root.exists() or root.is_symlink())
    except (OSError, ValueError, RuntimeError):
        return ""
    return str(root) if absent else ""


def admitted_absent_workspace(task: Any, *, system_repo_dir: Any, drive_root: Any) -> bool:
    """Whether ``task`` was admitted with its kept folder absent (``workspace_availability``)
    and that exact address is still merely absent, so restore revalidation keeps the original
    admission instead of holding the row for that folder. Anything now at the path, another
    resolution or a protected overlap answers ``False`` and keeps the prepared-folder check."""
    row = task if isinstance(task, dict) else {}
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    availability = meta.get("workspace_availability")
    workspace = str(row.get("workspace_root") or "")
    if not workspace or not isinstance(availability, dict) or availability.get("state") != "missing":
        return False
    current = unavailable_workspace_address(workspace, system_repo_dir=system_repo_dir, drive_root=drive_root)
    return bool(current) and os.path.normcase(current) == os.path.normcase(workspace)


# Sentinel: an explicit "no workspace" for a task born in a project room — distinct
# from an unset/empty value (which means "use the room's working_dir by default").
WORKSPACE_NONE = "none"


def resolve_room_workspace(
    *,
    drive_root: Any,
    system_repo_dir: Any,
    project_id: str,
    explicit_workspace: str = "",
    workspace_sentinel: str = "",
    project_admission: Optional[dict] = None,
) -> tuple[str, str]:
    """Resolve the workspace_root for a task born in a project room (promote/route).

    Precedence (P5 — the semantic "this work belongs to project X" is already the
    LLM's/owner's decision; this only supplies the room's folder as transport):

    - ``workspace_sentinel == "none"`` → no workspace (explicit opt-out), returns ("","").
    - an ``explicit_workspace`` the caller passed → validated and used as-is.
    - else the project's registered ``working_dir`` (if any) → validated and used.
    - else no workspace (a file-less project), returns ("","").

    Returns ``(workspace_root, error)``. ``error`` is non-empty when a workspace was
    REQUESTED (explicit path or a set project working_dir) but is unusable, AND when
    the project's registry entry cannot be READ at all — the caller MUST fail the task
    loudly rather than fall back to a workspace-less self_modification profile (the
    loud-fail invariant). A check whose Git the work container did not confirm ended is
    such an error too: it keeps that diagnostic, and the caller's refusal (with its
    cleanup) runs as for an unusable folder."""
    if str(workspace_sentinel or "").strip().lower() == WORKSPACE_NONE:
        return "", ""

    requested = str(explicit_workspace or "").strip()
    source, validate = "explicit workspace_root", validate_workspace_root
    if not requested and str(project_id or "").strip():
        try:
            from ouroboros.projects_registry import project_admission_view

            view = project_admission if project_admission is not None else project_admission_view(drive_root, project_id)
            project = view["project"]
            if project is None:
                raise ValueError("Registered Project is missing")
        except Exception as exc:
            # BIND-OR-LOUD-FAIL. "The registry could not be read" is NOT the same
            # fact as "this project has no working_dir", and collapsing the two was a
            # silent re-entry of the very regression this SSOT exists to kill: the
            # swallowed exception returned ("", "") — indistinguishable from a
            # file-less project — so admission continued and the task ran
            # workspace-less on the self_modification profile over the SYSTEM repo.
            # An unreadable registry is an error; the caller fails the task loudly.
            log.warning(
                "resolve_room_workspace: project registry read failed for %r", project_id, exc_info=True
            )
            return "", (
                f"project {project_id!r} registry entry is unreadable "
                f"({type(exc).__name__}: {exc}) — cannot determine the task's workspace"
            )
        requested = str(project.get("working_dir") or "").strip()
        source, validate = f"project {project_id!r} working_dir", validate_project_workspace
    if not requested:
        return "", ""  # file-less project (or no working_dir): a non-workspace task

    from ouroboros.work_domain import WorkDomainUnsettled

    try:
        resolved = validate(
            requested, system_repo_dir=system_repo_dir, drive_root=drive_root
        )
    except WorkspaceRootError as exc:
        # LOUD FAIL: a set-but-broken working_dir must never silently degrade to a
        # workspace-less (self_modification-profile) task over the system repo.
        return "", f"{source} is unusable: {exc}"
    except WorkDomainUnsettled as exc:  # Git may still run there: neither a usable folder nor a broken one
        return "", f"{source} could not be checked: {exc}"
    return (str(resolved) if resolved else ""), ""


def workspace_repair_hint(
    *,
    ws_error: str,
    explicit_workspace: str = "",
    project_id: str = "",
    project_folder: str = "",
    presence: bool = False,
    retired_worktree: bool = False,
    drive_root: Any = None,
    system_repo_dir: Any = None,
) -> str:
    """The MODEL-facing repair for one refused workspace: the typed cause plus
    the one move that fixes it, following the SOURCE of the refused folder.

    ``resolve_room_workspace`` already types the source, so the repair follows
    it instead of sending the caller to a Projects setting the failure never
    read: a Presence profile's folder is fixed in the profile; a path the
    REQUEST named is re-promoted against the project's folder or with
    ``workspace='none'`` (a subfolder of the Ouroboros repository can never be a
    workspace, and a delegated-run worktree is gone once its run ends); a
    project ``working_dir`` — or a failed auto-provision — is fixed in Projects.
    The project folder is named only when the registry can be read; the
    worktree/repo facts are derived here unless the caller already knows them.
    Never raises; this text rides ``detail`` into the typed refusal.
    """
    cause = str(ws_error or "").strip().rstrip(".")
    if presence:
        return (
            f"The folder configured in the Presence profile is unusable: {cause}. "
            "Fix the Presence profile's workspace_root or clear it."
        )
    explicit = str(explicit_workspace or "").strip()
    if not explicit:
        return (
            f"{cause}. Fix the project's working folder (Projects → this project) "
            "or re-promote with workspace='none' for a folder-less task."
        )
    requested = pathlib.Path(explicit).expanduser()
    if system_repo_dir is not None:
        try:
            under_repo = bool(folders_overlap(requested, pathlib.Path(system_repo_dir)))
        except Exception:
            under_repo = False
            log.debug("workspace repair hint: repo-overlap check failed for %r", explicit, exc_info=True)
        if under_repo:
            return (
                f"{cause}. workspace_root must be a folder outside the Ouroboros repository, "
                "or empty (or workspace='none') to work in the repository itself."
            )
    if not retired_worktree:
        try:
            from ouroboros import work_domain
            from ouroboros.config import get_subagent_worktree_root

            retired_worktree = work_domain.settle(requested).is_relative_to(
                work_domain.settle(pathlib.Path(get_subagent_worktree_root())))
        except Exception:
            log.debug("workspace repair hint: worktree-root check failed for %r", explicit, exc_info=True)
    folder = str(project_folder or "").strip()
    if not folder and str(project_id or "").strip() and drive_root is not None:
        try:
            from ouroboros.projects_registry import get_project

            folder = str((get_project(drive_root, project_id) or {}).get("working_dir") or "").strip()
        except Exception:
            log.debug("workspace repair hint: project working_dir unreadable for %s", project_id, exc_info=True)
    named_folder = f" ({folder})" if folder else ""
    if retired_worktree:
        return (
            f"{cause}. That path is inside a delegated-run worktree, which is removed when "
            f"its run ends; re-promote with the project's folder{named_folder} or with workspace='none'."
        )
    return (
        f"{cause}. This task asked for {explicit} explicitly; re-promote it against the "
        f"project folder{named_folder} or with workspace='none' for a folder-less task."
    )


def room_chat_lens_dir(drive_root: Any, project_id: str, *, basis: Any = None,
                      system_repo_dir: Any = None, protected_drive_root: Any = None) -> tuple[str, str]:
    """The selected folder for a direct conversation, with an availability note.

    Ordinary folders need no Git admission. A missing folder keeps its address;
    a protected overlap or unreadable registry returns only a note, never a new
    default. A carried ``basis`` selects the folder for resumed work; otherwise
    the current room row does. Workers pass their runtime roots (the canonical
    data drive may differ from the drive used to read the registry).
    """
    pid = str(project_id or "").strip()
    if not pid:
        return "", ""
    from ouroboros.project_admission import admitted_folder

    raw = admitted_folder(basis, pid)
    if raw is None:
        try:
            from ouroboros.projects_registry import get_reserved_project

            # Strict: an unreadable registry is a note, never a folderless room (#1315).
            project = get_reserved_project(drive_root, pid, strict=True) or {}
            if str(project.get("lifecycle") or "active") != "active":
                project = {}
            raw = str(project.get("working_dir") or "").strip()
        except Exception as exc:
            return "", (
                f"project {pid!r} registry entry is unreadable ({type(exc).__name__}: {exc}) — "
                "cannot determine the room's repository"
            )
    if not raw:
        return "", ""
    from ouroboros import work_domain

    try:
        resolved = pathlib.Path(raw).expanduser()
        mapped = work_domain.is_work(resolved)
        resolved = _mapped_project_path(resolved) if mapped else resolved.resolve(strict=False)
        if system_repo_dir is None:
            from ouroboros.config import REPO_DIR

            system_repo_dir = REPO_DIR
        overlap = protected_overlap(resolved, system_repo_dir=system_repo_dir,
                                    drive_root=protected_drive_root or drive_root)
        if overlap:
            return "", (f"project {pid!r} working_dir {raw!r} overlaps the {overlap}. "
                        "Keep the original. Choose an independent copy without agent state via ‘Working folder…’ in the project. "
                        "With managed execution use a work mapping: an agent can attach an unmapped local folder, "
                        "but the executor cannot run commands there.")
        gap = _mapped_folder_gap(resolved) if mapped else "" if resolved.is_dir() else "missing or not a directory"
    except (OSError, ValueError, RuntimeError) as exc:
        return "", f"project {pid!r} working_dir is unusable: {type(exc).__name__}: {exc}"
    if gap:
        return str(resolved), (
            f"project {pid!r} working_dir {raw} is unusable ({gap}) — "
            "the selected folder remains the active target; fix or re-attach the folder"
        )
    return str(resolved), ""


def room_lens_applies(task: dict) -> bool:
    """Whether a room's folder (``room_chat_lens_dir``) is this direct turn's default.

    A room default never replaces a resource the work keeps: its own workspace, or a
    recorded ``system_repo``/``explicit_none`` intent. Ordinary direct turns record no
    intent; readmission records ``system_repo`` for placed body work (``project_placement``).
    """
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    intent = metadata.get("resource_intent") if isinstance(metadata.get("resource_intent"), dict) else {}
    return (bool(task.get("_is_direct_chat")) and not str(task.get("workspace_root") or "").strip()
            and intent.get("kind") not in {"system_repo", "explicit_none"})


def compose_workspace_block(
    *,
    workspace_root: Any,
    workspace_mode: str,
    memory_mode: str,
    workspace_preflight: dict,
    unavailable: str = "",
) -> str:
    """The ``[HEADLESS_WORKSPACE]`` guidance block both admission surfaces embed in the
    task text (SSOT — previously gateway-only, so promoted room tasks ran with no
    workspace context at all). Returns the inner lines WITHOUT the wrapper markers.
    ``unavailable`` names why a kept address is absent (``unavailable_workspace_address``)."""
    from ouroboros.workspace_preflight import render_workspace_preflight_summary

    return (
        f"workspace_root: {workspace_root}\n"
        + (f"workspace_availability: missing when this work was admitted ({unavailable}). It is still this "
           "work's selected folder and nothing else was substituted; commands that run inside it fail "
           "until it exists again.\n" if unavailable else "")
        + f"workspace_mode: {workspace_mode or 'external'}\n"
        f"memory_mode: {memory_mode}\n"
        f"{render_workspace_preflight_summary(workspace_preflight)}\n"
        "Before editing, account for target-repo docs or root-level instructions if present.\n"
        "Dependencies may be installed inside the project; a system-wide or global install is for runtime_mode=pro or cyber_pro and must run without prompts.\n"
        "Task-local Git (clone, branch, commit, push to task-local remotes) is allowed when the task needs it; Ouroboros still protects its own repo and data paths.\n"
        "A Git folder's changes are compared with the preflight base; an ordinary folder's stay in place with captured output references, without a Git patch or a promise of full rollback.\n"
        "The account of the work belongs in the final answer; a summary file nobody asked for is one more change to the project.\n"
    )


def bounded_workspace_preflight(workspace_root: Any, *, timeout_sec: float = 8.0) -> dict:
    """Collect + summarize the workspace preflight under a HARD wall-clock cap.

    The promote path runs on the supervisor event-drain thread, which must stay
    responsive (the gateway path is an async handler and can afford the full run).
    The collection runs in a daemon thread and fills ``report`` part by part, the starting
    commit first; what was measured by the timeout is summarized with a DISCLOSED ``error``
    instead of blocking event delivery (P1 — the cut is visible, the task still admits).
    Never raises."""
    import threading

    from ouroboros.workspace_preflight import collect_workspace_preflight, summarize_workspace_preflight

    report: dict = {"workspace_root": str(workspace_root)}

    def _run() -> None:
        try:
            collect_workspace_preflight(pathlib.Path(str(workspace_root)), report)
        except Exception as exc:  # noqa: BLE001 — preflight is advisory context
            report["error"] = f"{type(exc).__name__}: {exc}"

    worker = threading.Thread(target=_run, name="room-workspace-preflight", daemon=True)
    worker.start()
    worker.join(timeout=max(1.0, float(timeout_sec)))
    late = {"error": f"preflight exceeded {timeout_sec:.0f}s cap at admission; the rest of the snapshot skipped"
            } if worker.is_alive() else {}
    return summarize_workspace_preflight({**report, **late})  # a copy: the late thread still writes into its own


def _workspace_insertion(description: str) -> tuple[str, str] | None:
    """Where an existing workspace frame takes its additional lines, including any caller text after it."""
    end = description.rfind("[END_HEADLESS_WORKSPACE]")
    if end >= 0 and "[HEADLESS_WORKSPACE]" in description:
        return description[:end].rstrip(), description[end:]
    return None


def compose_task_text(
    description: str,
    *,
    workspace_root: Optional[pathlib.Path],
    workspace_mode: str,
    memory_mode: str,
    workspace_preflight: dict[str, Any],
    attachments: Any,
) -> str:
    """The text of a task the HTTP door admits (``gateway.tasks``): its description, then the
    ``[HEADLESS_WORKSPACE]`` block (``compose_workspace_block``; folded into a block the description
    already carries) and its ``[ATTACHMENTS]`` lines (``artifacts.render_attachment_lines``).
    Recognised by ``description_then_host_blocks`` below; keep both in sync if markers change."""
    from ouroboros.artifacts import render_attachment_lines

    parts = [description]
    if workspace_root is not None:
        # SSOT block (v6.58.0): the same [HEADLESS_WORKSPACE] guidance the promote
        # path embeds, so the two admission surfaces render identical context.
        workspace_lines = compose_workspace_block(
            workspace_root=workspace_root,
            workspace_mode=workspace_mode,
            memory_mode=memory_mode,
            workspace_preflight=workspace_preflight,
        )
        if split := _workspace_insertion(description):
            parts = [split[0], "\n", workspace_lines, split[1]]
        else:
            parts.append(f"\n\n[HEADLESS_WORKSPACE]\n{workspace_lines}[END_HEADLESS_WORKSPACE]")
    rendered = render_attachment_lines(attachments)
    if rendered:
        parts.append(f"\n\n[ATTACHMENTS]\n{rendered}\n[END_ATTACHMENTS]")
    return "".join(parts)


def description_then_host_blocks(description: str, text: str) -> bool:
    """Whether ``text`` is ``description`` followed only by the blocks ``compose_task_text`` appends; its
    folded-in branch, where workspace lines land inside the description's own block, never qualifies."""
    import re

    if not description or not text.startswith(description) or len(text) == len(description):
        return False
    if "[HEADLESS_WORKSPACE]" in description and "[END_HEADLESS_WORKSPACE]" in description:
        return False
    return re.fullmatch(r"(\n\n\[HEADLESS_WORKSPACE\]\n.*?\[END_HEADLESS_WORKSPACE\])?"
                        r"(\n\n\[ATTACHMENTS\]\n.*\n\[END_ATTACHMENTS\])?", text[len(description):], re.S) is not None


def opening_additions(description: str, text: str) -> tuple[str, dict] | None:
    """The rest of the delivered opening, referring only to exact spans in the displayed API request.
    A reference records equal text, not a claim that caller-supplied markers attest an author."""
    source = "occasion.sources[0].description"
    if text == description or description_then_host_blocks(description, text):
        return text[len(description):], {"follows": source}
    if split := _workspace_insertion(description):
        before, after = split
        if text.startswith(description):  # the caller already included a frame and only files were appended
            return text[len(description):], {"follows": source}
        if text.startswith(before + "\n") and (end := text.find(after, len(before) + 1)) >= 0:
            return text[len(before):end], {"insert_into": source, "replace_chars": [len(before), len(description) - len(after)],
                                          "appended": text[end + len(after):]}
    return None
