"""Project working-folder sources (v6.59.0, Phase 3): attach an existing folder or
clone a git URL as a project's working_dir.

Both entry points return the ATTACHED/CLONED path plus a typed error, never raise,
and stamp NO registry state themselves — the gateway/tool caller registers the
project and records provenance (attached | cloned | genesis | none) + `clone_url`
as HISTORICAL facts. Operational git data (branch, remotes, dirtiness) is always
read from the live ``.git``, never cached in the registry.

Attach doctrine (quiz 13 "notification" model): attaching is the OWNER'S explicit
act in the UI/tool, so `trusted_at` is stamped automatically and the dialog carries
the honest "the agent gets write+shell in this folder" text — no second
confirmation gate. `init_git` is OPT-IN ONLY: an attach NEVER auto-runs `git init`
on the owner's folder without the flag (the folder belongs to the owner; mutating
it is a decision, not a default).

Clone doctrine: server-side, atomic and exclusive (each call clones into a hidden staging
folder of its own in the projects root and publishes it under a name nobody holds, never
replacing an entry), never interactive (``GIT_TERMINAL_PROMPT=0``
+ null askpass), with a TYPED ``auth_required`` classification so the UI can say
"this repo needs credentials" instead of dumping a git stderr blob.

Durable-folder doctrine: a Project's ``working_dir`` outlives every task of its room,
so it never names a copy whose life the host manages (``temporary_copy_refusal``).
A task may still run in such a copy; the registry refuses only the lasting binding,
on every write of a new folder (``require_durable_folder``).

No-folder doctrine: ``no_folder`` ({at, by}) is the recorded choice that a Project keeps
no folder, apart from ``provenance`` (how a folder once came). It stands until a folder
is chosen for the Project itself; a folder a task merely runs in never replaces it
(``apply_folder``). A row without it and without a folder made no choice: its first
promoted task still provisions one.
"""
from __future__ import annotations

import logging
import os
import pathlib
import posixpath
import re
import stat
import subprocess
import uuid
from itertools import count
from subprocess import SubprocessError
from typing import Any, Optional

from ouroboros.launch_roots import WorkRootUnavailable
from ouroboros.platform_layer import bootstrap_process_path
from ouroboros.project_volume import allocation_side, local_allocation_overlap, registered_project_children

log = logging.getLogger(__name__)

# https://host/path(.git) | ssh://user@host/path | user@host:path(.git)
_HTTPS_URL_RE = re.compile(r"^https?://[\w.\-]+(:\d+)?/\S+$")
_SSH_URL_RE = re.compile(r"^ssh://[\w.\-@]+(:\d+)?/\S+$")
_SCP_LIKE_RE = re.compile(r"^[\w.\-]+@[\w.\-]+:\S+$")

_AUTH_MARKERS = (
    "authentication failed",
    "could not read username",
    "could not read password",
    "permission denied (publickey",
    "terminal prompts disabled",
    "invalid username or password",
    "authentication required",
    "access denied",
)

CLONE_TIMEOUT_SEC = 900


class _ClonePublicationUnconfirmed(RuntimeError):
    """The mapped move returned no reliable receipt; the checkout may already be at the destination."""


def valid_git_url(url: str) -> bool:
    text = str(url or "").strip()
    return bool(
        _HTTPS_URL_RE.match(text) or _SSH_URL_RE.match(text) or _SCP_LIKE_RE.match(text)
    )


def derive_repo_dir_name(url: str) -> str:
    """Directory name from a git URL's last path segment (sans .git)."""
    tail = str(url or "").rstrip("/").rsplit("/", 1)[-1].rsplit(":", 1)[-1]
    if tail.endswith(".git"):
        tail = tail[: -len(".git")]
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]", "-", tail).strip("-.")
    return cleaned or "cloned-project"


class TemporaryCopyRefused(ValueError):
    """A host-managed temporary copy offered as a Project's lasting folder."""


def _one_folder(left: pathlib.Path, right: pathlib.Path, *, matches=None) -> bool:
    """Whether two paths name one existing folder, for a refusal's wording only (an error reads as two)."""
    try:
        return matches(left, str(right)) if matches is not None else os.path.samefile(left, right)
    except OSError:
        return False


def project_picker_path(text: str, *, pasted: bool = False) -> pathlib.Path:
    """Parse an absolute server path without changing any filesystem name."""
    from ouroboros.confined_files import native_name

    if pasted and text.startswith('"') and text.endswith('"'):
        text = text[1:-1]  # Explorer's Copy as path
    if pasted and os.name == "nt" and re.fullmatch(r"[a-zA-Z]:", text):
        text += "\\"  # Open the drive root, never its process-relative current directory.
    path = pathlib.Path(text)
    if not path.is_absolute():
        if path.drive and path == path.parent:
            raise ValueError("refusing to attach a drive or filesystem root; pick a project folder")
        raise ValueError("enter an absolute folder path on the server")
    if (text != text.strip() or any(not native_name(part) for part in path.parts[1:] if part != "..")
            or any(ord(char) < 32 or 0xD800 <= ord(char) <= 0xDFFF for char in text)):
        raise ValueError("this folder path cannot be used as written")
    return path


def temporary_copy_refusal(path: Any, *, drive_root: Any, observed: Optional[os.stat_result] = None,
                           allocation: bool = False) -> str:
    """Why ``path`` cannot be a Project's lasting ``working_dir``, else "" (empty names no folder).

    The host manages the life of everything inside its working-copies root
    (``config.get_subagent_worktree_root``: acting checkouts, delegated snapshots, own-body
    candidates and their scratch) and of every copy a private-copy record names wherever it
    lives (an earlier root, a managed deployment's staging copies), its subfolders included.
    Local paths compare by directory identity, including paths awaiting creation. Allocation also
    refuses a folder that would contain the copies root. Mapped paths keep their pinned spelling.
    Unusable mapped staging blocks allocation before writing. An existing folder can still be bound
    when its path is separate from the shadowed staging area in both namespaces.
    Each spelling of the folder and its ancestors is looked up by its own record file; when
    all miss, a passive read proves alternate spellings by held directory identities (``records_naming``).
    An unreadable record of one of these spellings, or an
    unlistable records folder, refuses as unknown, never as a copy; an unreadable file that merely
    shares a folder's name ties nothing to it and is logged. These are the host's own root and
    records, never a folder's name. Merely containing that root or a copy is not a temporary-copy binding.
    Clones and genesis projects (the durable projects root) and owner folders pass."""
    text = str(path or "").strip()
    if not text:
        return ""
    from ouroboros import work_domain
    from ouroboros.config import get_subagent_worktree_root
    from ouroboros.private_copy_read import checkout_registration, mapped_project_match, records_naming
    from ouroboros.workspace_admission import kept_path

    spelling = work_domain.work_spelling(text)
    folder = pathlib.Path(spelling or text).expanduser()
    try:
        folder = work_domain.project_path(folder) if spelling else folder.resolve(strict=False)
    except work_domain.WorkDomainRefused as exc:
        return f"whether {path} is a host-managed temporary copy is unknown: {exc}"
    kept = kept_path(folder)
    try:
        copies: Optional[pathlib.Path] = pathlib.Path(get_subagent_worktree_root()).expanduser()
    except WorkRootUnavailable:
        copies = None  # an undecided default root holds no copy; the records still answer
    if copies is not None:
        copies_spelling = work_domain.work_spelling(copies) if spelling else ""
        if copies_spelling:
            copies = pathlib.Path(copies_spelling)
            try:
                copies = work_domain.project_path(copies)
            except work_domain.WorkDomainRefused:
                pass  # A shadowed path is no Project address; still check the configured root's spelling.
        else:
            copies = copies.resolve(strict=False)
        if work_domain.managed():
            side = allocation_side(kept.parts, kept_path(copies).parts)
        else:
            side = local_allocation_overlap(folder, copies)
        if side == "inside":
            return f"{folder} is inside the host's working-copies root {copies}, whose copies are removed when their work ends"
        if side == "around" and allocation:
            return f"{folder} would contain the host's working-copies root {copies}"
    if spelling:
        if reason := _mapped_copy_staging_refusal(folder, kept, observed=observed, allocation=allocation):
            return reason
    # One record file per spelling of each folder up the tree, the given spelling first, never the filesystem root.
    spellings = list(dict.fromkeys((folder, *folder.parents[:-1], kept, *kept.parents[:-1])))
    found = {copy: checkout_registration(copy, drive_root, canonical=bool(spelling)) for copy in spellings}
    copy = next((copy for copy, registration in found.items() if registration == "registered"), None)
    matches = mapped_project_match(folder, observed) if spelling and copy is None else None
    read = records_naming(spellings, drive_root, matches=matches) if copy is None else None
    if read is not None and read.rows:
        copy = pathlib.Path(str(read.rows[0]["path"]))
    if copy is not None:
        if copy in (folder, kept) or (read is not None and _one_folder(copy, folder, matches=matches)):
            what = "a host-managed private copy" + ("" if copy == folder else f" (recorded as {copy})")
        else:
            what = f"inside the host-managed private copy {copy}"
        return f"{folder} is {what}, removed when its work ends"
    unread = next((copy for copy, registration in found.items() if registration == "unknown"), None)
    if unread is not None or read.unlistable:
        cause = f"the private-copy record of {unread}" if unread is not None else "the private-copy records folder"
        return f"whether {folder} is a host-managed temporary copy is unknown: {cause} cannot be read"
    gaps = ([f"unreadable records sharing a folder's name, tied to none: {', '.join(sorted(read.unreadable))}"]
            if read.unreadable else []) + (["the legacy registry awaits its import"] if read.import_pending else [])
    if gaps:  # passing, never as proof the folder has no record
        log.warning("%s passes as a lasting Project folder on an incomplete read of the copy records: %s",
                    folder, "; ".join(gaps))
    return ""


def require_durable_folder(path: Any, *, drive_root: Any) -> None:
    """The registry's one check before it writes a new ``working_dir``: raise
    ``TemporaryCopyRefused`` with ``temporary_copy_refusal``'s reason."""
    reason = temporary_copy_refusal(path, drive_root=drive_root)
    if reason:
        raise TemporaryCopyRefused(reason)


_PROJECTS_FOLDER_SETTING = "Settings → Agents → More: subagent limits and folders → Folder for new projects"


def _allocation_refusal(cause: str) -> WorkRootUnavailable:
    return WorkRootUnavailable(
        f"{cause}. Choose a separate location in {_PROJECTS_FOLDER_SETTING}, "
        "or ask the deployment operator to set one."
    )


def _mapped_copy_staging_refusal(folder: pathlib.Path, kept: pathlib.Path, *,
                                observed: Optional[os.stat_result], allocation: bool) -> str:
    from ouroboros import work_domain
    from ouroboros.workspace_admission import kept_path

    try:
        raw = work_domain.staging_path("copies")
    except work_domain.WorkDomainRefused:
        return ""  # no staging area on this deployment
    staging = pathlib.Path(work_domain.work_spelling(raw) or raw)
    try:
        staging = work_domain.project_path(staging)
    except work_domain.WorkDomainRefused as exc:
        if allocation:
            raise WorkRootUnavailable(
                "<staging_root>/copies has no usable work-domain mapping. "
                "Ask the deployment operator to correct the staging mapping before creating a project folder."
            ) from exc
        if _separate_from_shadowed_staging(folder, kept, staging, observed):
            return ""
        return f"whether {folder} overlaps the working-copies staging area is unknown: {exc}"
    side = allocation_side(kept.parts, kept_path(staging).parts)
    if side == "inside":
        return f"{folder} is inside the working-copies staging area {staging}, removed when its work ends"
    if allocation:
        if side == "around":
            return f"{folder} would contain the working-copies staging area {staging}"
        _require_copy_staging_directory(staging)
    return ""


def _separate_from_shadowed_staging(folder: pathlib.Path, kept: pathlib.Path, staging: pathlib.Path,
                                  observed: Optional[os.stat_result]) -> bool:
    """A hidden service path and the mount replacing it can both name a working-copy location."""
    from ouroboros import work_domain
    from ouroboros.workspace_admission import kept_path

    try:
        parent = work_domain.project_path(staging.parent)
        address = pathlib.PurePosixPath(work_domain.exact_mapped_address(parent)) / staging.name
        if str(address) != work_domain.container_path(staging):
            return False  # the staging writer would use a different address
        backing = work_domain.mapped_host_path(str(address))
        selected = pathlib.PurePosixPath(work_domain.exact_mapped_address(folder))
        if allocation_side(selected.parts, address.parts):
            return False
        # A recursive write refuses replacement mounts; a lasting binding may include independent mounts.
        # Compare their service sources too: separate executor trees can still share a directory there.
        project_roots = (kept, *(kept_path(root) for root in work_domain.mount_sources_below(str(selected))))
        staging_roots = tuple(kept_path(root) for root in (
            parent / staging.name, backing, *work_domain.mount_sources_below(str(address))))
        if any(allocation_side(project.parts, copy.parts) for project in project_roots for copy in staging_roots):
            return False
        copy_info = work_domain.lstat(backing, pinned=True)
        folder_info = observed if observed is not None else work_domain.lstat(folder, pinned=True)
        return (stat.S_ISDIR(copy_info.st_mode) and stat.S_ISDIR(folder_info.st_mode)
                and bool(copy_info.st_ino and folder_info.st_ino) and not os.path.samestat(copy_info, folder_info))
    except (OSError, ValueError):
        return False  # a mapping/read failure supplies no separation proof


def _require_copy_staging_directory(staging: pathlib.Path) -> None:
    """Verify that spelling describes a directory or absent path, without following work-side links."""
    from ouroboros import work_domain

    reason = ("The working-copies staging folder must be reachable as a directory without symbolic links. "
              "Ask the deployment operator to check the staging folder before creating new project folders.")
    try:
        info = work_domain.lstat(staging, pinned=True)
    except FileNotFoundError:
        return  # The executor can create the missing directories.
    except (OSError, work_domain.WorkDomainRefused) as exc:
        raise WorkRootUnavailable(reason) from exc
    if not stat.S_ISDIR(info.st_mode):
        raise WorkRootUnavailable(reason)


def project_allocation_root(configured: Any = None) -> pathlib.Path:
    """Resolve the configured parent, retaining the spelling owned by a managed execution domain."""
    from ouroboros import work_domain
    from ouroboros.config import get_subagent_projects_root

    try:
        configured = configured or get_subagent_projects_root()
    except WorkRootUnavailable as exc:
        raise WorkRootUnavailable(f"Choose a folder in {_PROJECTS_FOLDER_SETTING}: {exc}") from exc
    try:
        root = work_domain.settle(pathlib.Path(configured).expanduser())
        if work_domain.managed():
            if not work_domain.is_work(root):
                raise _allocation_refusal("The folder for new projects is outside the deployment's execution domain")
            root = work_domain.project_path(root)
            try:
                if not stat.S_ISDIR(work_domain.lstat(root, pinned=True).st_mode):
                    raise _allocation_refusal("The folder for new projects must be a directory in the execution domain")
            except FileNotFoundError:
                pass  # the executor creates a missing parent
    except WorkRootUnavailable:
        raise
    except (OSError, RuntimeError, ValueError, SubprocessError) as exc:
        log.warning("Could not resolve the folder for new projects", exc_info=True)
        raise _allocation_refusal("Ouroboros could not resolve the folder for new projects") from exc
    return root


def require_project_allocation(path: pathlib.Path, *, system_repo_dir: Any, drive_root: Any,
                               whole_root: bool = False) -> None:
    """Refuse an unusable managed allocation before a folder or Git process is created.

    Check working copies against the concrete destination and any staging folder, so a sibling
    is usable. Genesis additionally checks its whole parent for overlap with the repo or data.
    """
    from ouroboros import work_domain
    from ouroboros.workspace_admission import protected_overlap

    subject = "The folder for new projects" if whole_root else "The new project location"
    try:
        spelling = work_domain.work_spelling(path)
        if spelling and not whole_root:
            work_domain.require_unshadowed_tree(path)
            work_domain.project_git_address(path)
        overlap = protected_overlap(path, system_repo_dir=system_repo_dir, drive_root=drive_root)
        if not overlap and not work_domain.managed():
            resolved = path.resolve(strict=False)
            for root, label in ((system_repo_dir, "Ouroboros system repo"), (drive_root, "Ouroboros data drive")):
                if local_allocation_overlap(resolved, pathlib.Path(root).expanduser().resolve(strict=False)):
                    overlap = label
                    break
        temporary = "" if overlap or whole_root else temporary_copy_refusal(path, drive_root=drive_root, allocation=True)
        outside = not (overlap or temporary or spelling) and work_domain.managed()
    except WorkRootUnavailable:
        raise
    except (OSError, RuntimeError, ValueError, SubprocessError) as exc:
        log.warning("Could not check project folder placement at %s", path, exc_info=True)
        raise _allocation_refusal(f"{subject} could not be verified") from exc
    if overlap:
        raise _allocation_refusal(f"{subject} would overlap the {overlap}")
    if temporary:
        log.warning("Project folder unavailable: %s", temporary)
        raise _allocation_refusal("Ouroboros could not keep a lasting project folder at this working-copy location")
    if outside:
        raise _allocation_refusal(f"{subject} is outside the deployment's execution domain")


def project_allocation_occupied(path: pathlib.Path, *, mapped: bool) -> bool:
    """A taken name includes a dangling link. A mapped Project needs the service's pinned view."""
    if not mapped:
        return os.path.lexists(path)
    from ouroboros import work_domain

    try:
        work_domain.lstat(path, pinned=True)
    except FileNotFoundError:
        return False
    except (OSError, ValueError) as exc:
        raise _allocation_refusal("The new project location could not be verified") from exc
    return True


def require_mapped_project_directory(path: pathlib.Path) -> None:
    """After the executor creates a folder, require the service to reach it before running Git."""
    from ouroboros import work_domain

    try:
        if not stat.S_ISDIR(work_domain.lstat(path, pinned=True).st_mode):
            raise NotADirectoryError(str(path))
    except (OSError, ValueError) as exc:
        raise _allocation_refusal("Ouroboros could not verify the new project location after preparing it") from exc


class NoFolderChosen(ValueError):
    """A folder offered to a Project whose recorded choice is to keep none, by a writer that is not choosing its folder."""


def apply_folder(entry: dict, key: str, value: Any, *, chosen: bool, drive_root: Any) -> None:
    """The registry's one transition of a room's default resource, on its row and before the save.

    ``working_dir``: a new address is never a host-managed temporary copy and ends ``no_folder``. Only a
    writer choosing the Project's folder may end it (``chosen``: its update names ``no_folder`` too);
    any other raises ``NoFolderChosen`` and writes nothing. ``no_folder``: ``{at, by}`` records the
    choice to keep none and empties the folder, a repeat keeping the first record; ``None`` withdraws it.
    Each change starts a new routing generation: preparation that read the old default is refused."""
    before = (str(entry.get("working_dir") or ""), entry.get("no_folder"))
    if key == "no_folder":
        if value is None:
            entry.pop("no_folder", None)
        elif (not isinstance(value, dict) or set(value) != {"at", "by"}
              or any(not isinstance(item, str) or not item.strip() for item in value.values())):
            raise ValueError("no_folder must be None or {at, by} of nonempty strings")
        elif "no_folder" not in entry:
            entry.update(no_folder=dict(value), working_dir="")
    elif value != entry.get("working_dir"):
        if value and "no_folder" in entry and not chosen:
            raise NoFolderChosen("the Project keeps no folder by a recorded choice; choose its folder to change that")
        require_durable_folder(value, drive_root=drive_root)
        entry["working_dir"] = value
        if value:
            entry.pop("no_folder", None)
    if (str(entry.get("working_dir") or ""), entry.get("no_folder")) != before:
        entry["routing_generation"] = int(entry.get("routing_generation") or 0) + 1


def _project_folder_jail(path: pathlib.Path) -> pathlib.Path:
    """In a deployment, use only pinned mapping aliases and held traversal of the configured root."""
    from ouroboros import work_domain
    from ouroboros.confined_files import confined_directory
    from ouroboros.execution_domain import current

    domain = current()
    if domain is None:
        return path.resolve()
    if ".." in path.parts:
        raise ValueError("Use a direct configured user files root for a managed Project folder")
    try:
        if any(path.is_relative_to(root) for root, _backend in domain.work_roots):
            root = work_domain.project_path(path)
            if not stat.S_ISDIR(work_domain.lstat(root, pinned=True).st_mode):
                raise ValueError("The configured user files root is not a direct mapped directory")
            return root
        # A genuine service ancestor can still contain mappings. Do not let a live alias outside
        # the policy enter a work suffix and lead back to a broader ancestor.
        with confined_directory(path.anchor, path.parts[1:], search_ancestors=True, search_only=True):
            return path
    except OSError as exc:
        raise ValueError("The configured user files root is not an available direct directory") from exc


def within_project_folder_jail(path: pathlib.Path, jail: pathlib.Path) -> bool:
    """Check containment of resolved paths, including missing targets and file markers."""
    depth = len(path.parts) - len(jail.parts)
    if depth < 0:
        return False
    ancestor = path.parents[depth - 1] if depth else path
    if ancestor.parts == jail.parts:
        return True

    # Path equality can disagree with the volume's case rules in either direction.
    from ouroboros.workspace_admission import directory_file_id

    identity = directory_file_id(ancestor)
    return identity is not None and identity == directory_file_id(jail)


class OutsideProjectFolderJail(ValueError):
    """The address leaves the configured root; its existence must not change the refusal."""


class ProjectFolderBoundary:
    """One read of the owner picker's jail and deployment mappings."""

    def __init__(self, *, owner_picker: bool = True):
        from ouroboros.execution_domain import managed_executor_ref

        raw = (os.environ.get("OUROBOROS_USER_FILES_ROOT") or "").strip()
        self._jail_input = pathlib.Path(raw).expanduser().absolute() if raw else None
        self.jail = _project_folder_jail(self._jail_input) if self._jail_input is not None else None
        executor = managed_executor_ref() if owner_picker else None
        self.mapped = None if executor is None else tuple(mapping.host_path for mapping in executor.mappings)

    def jail_refusal(self, path: pathlib.Path) -> str:
        """Check the optional user-files jail after resolving the Project address."""
        if self.jail is None:
            return ""
        if self.mapped is not None:
            inside = path.parts[:len(self.jail.parts)] == self.jail.parts
        else:
            inside = within_project_folder_jail(path, self.jail)
        return "" if inside else "path is outside the configured user files root"

    def allows(self, path: pathlib.Path) -> bool:
        """Check a derived picker address (already resolved for local paths)."""
        if self.mapped is not None:
            try:
                path = self.resolve(path)
            except ValueError:
                return False
        return not self.jail_refusal(path)

    def start(self, home: pathlib.Path) -> pathlib.Path:
        if self.mapped is None:
            return self.jail if self.jail is not None else home
        from ouroboros import work_domain

        # A jail inside a mapping contributes its own root. A mapping inside the jail contributes its root.
        candidates = sorted(set(self.mapped) | ({self.jail} if self.jail is not None else set()),
                            key=lambda path: (len(path.parts), str(path)))
        for root in candidates:
            try:
                project_picker_path(str(root))
                root = self.resolve(root)
                if self.jail_refusal(root):
                    continue
                work_domain.probe_directory(root, pinned=True)
            except (OSError, RuntimeError, ValueError):
                continue
            return root
        raise ValueError("No mapped work folder is available within the Project folder boundary")

    def resolve(self, path: pathlib.Path) -> pathlib.Path:
        """Resolve local aliases. A managed path takes its mapping's canonical spelling, refusing
        ``..``, a shadowed and an unmapped address alike."""
        if self.mapped is not None:
            from ouroboros import work_domain

            return work_domain.project_path(path)
        return path.resolve()

    def inspect(self, path: pathlib.Path) -> tuple[pathlib.Path, os.stat_result]:
        """Inspect the same traversable directory for opening and attaching, before either consumer acts."""
        ascents = []
        if self.mapped is None and ".." in path.parts:
            parts = path.absolute().parts
            ascents = [pathlib.Path(*parts[:index]) for index, part in enumerate(parts) if part == ".."]
            if self.jail is not None:
                self._check_ascent_boundary(ascents)
        resolved = self.resolve(path)
        self._require_inside_jail(resolved)
        project_picker_path(str(resolved))  # never stage a spelling the save would rewrite
        if self.mapped is not None:
            from ouroboros import work_domain

            info = work_domain.lstat(resolved, pinned=True)
        else:
            if os.name == "nt":
                # Win32 can erase a prefix before walking it. Prove each erased folder exists.
                for prefix in ascents:
                    if not prefix.is_dir():
                        raise NotADirectoryError(str(path))
            try:
                info = path.stat()  # resolve(strict=False) cannot establish traversal, even through a link's target
            except FileNotFoundError as exc:
                if ascents:
                    raise NotADirectoryError(str(path)) from exc
                raise
            if path.parts != resolved.parts and (not info.st_ino or not os.path.samestat(info, resolved.stat())):
                raise ValueError("The folder path does not name the resolved directory")
        if not stat.S_ISDIR(info.st_mode):
            raise NotADirectoryError(str(path))
        return resolved, info

    def _require_inside_jail(self, path: pathlib.Path) -> None:
        if error := self.jail_refusal(path):
            raise OutsideProjectFolderJail(error)

    def _check_ascent_boundary(self, ascents: list[pathlib.Path]) -> None:
        # Reject lexical excursions before any lookup. A Windows case match only nominates a root:
        # a case-sensitive directory can hold distinct names, so prove the matching ancestor's identity.
        roots = tuple(root for root in (self.jail, self._jail_input) if root is not None)
        parents = [pathlib.Path(os.path.normpath(prefix)).parent for prefix in ascents]
        candidates = [[root for root in roots if parent.is_relative_to(root)] for parent in parents]
        if not all(candidates) or not all(
            any(within_project_folder_jail(parent, root) for root in matching)
            for parent, matching in zip(parents, candidates)
        ):
            raise OutsideProjectFolderJail("path is outside the configured user files root")
        for prefix in ascents:
            self._require_inside_jail(prefix.resolve().parent)

    @staticmethod
    def is_home(path: pathlib.Path, home: pathlib.Path, info: os.stat_result) -> bool:
        from ouroboros.workspace_admission import directory_file_id

        return path.parts == home.parts or bool(info.st_ino and (info.st_dev, info.st_ino) == directory_file_id(home))


def validate_attach_path(
    raw_path: Any, *, system_repo_dir: Any, drive_root: Any, owner_picker: bool = False
) -> tuple[Optional[pathlib.Path], str]:
    """Validate an owner folder for attach. Local paths are resolved, and managed
    picker paths are checked through the work domain's held directory descent.
    Before the path is handed to workspace admission, it
    must exist, be a directory, stay inside a configured user-files root,
    be below a filesystem root and not be home itself, not overlap the
    Ouroboros system repo or data drive, and not be a host-managed temporary copy
    (refused here, before ``init_git`` or a registry row). Ordinary directories need no Git;
    ``init_git`` remains an explicit optional operation. A folder an agent names that lies in a
    mapped work folder gets the owner picker's held-descent checks; one outside stays an ordinary
    local attach. A local spelling must lead to the same directory the server would bind.
    Returns (resolved, error)."""
    text = str(raw_path or "")
    if not text.strip():
        return None, "path is required"  # whitespace names no folder: never the process's own
    try:
        from ouroboros import work_domain

        path = project_picker_path(text) if owner_picker else pathlib.Path(text.strip()).expanduser()
        # A folder an agent names may itself be a mapped work folder: it then gets the owner picker's held-descent
        # checks, while a folder outside the mappings stays the agent's ordinary local attach.
        spelling = ("" if owner_picker or not work_domain.managed() else work_domain.work_spelling(path))
        if spelling and ".." in path.parts:
            raise ValueError("use a direct path within a mapped work folder")
        boundary = ProjectFolderBoundary(owner_picker=owner_picker or bool(spelling))
        resolved, info = boundary.inspect(pathlib.Path(spelling) if spelling else path)
        if (path.anchor and path == path.parent) or resolved == resolved.parent:
            return None, "refusing to attach a drive or filesystem root; pick a project folder"
        home = pathlib.Path.home()
        if boundary.is_home(resolved, home, info):
            return None, "refusing to attach the home directory itself; pick a project folder"
    except OutsideProjectFolderJail as exc:
        return None, str(exc)
    except FileNotFoundError:
        return None, f"path does not exist: {text}"
    except NotADirectoryError:
        return None, f"path is not a directory: {text}"
    except (OSError, RuntimeError, ValueError) as exc:
        return None, f"path is not usable: {type(exc).__name__}: {exc}"
    from ouroboros.workspace_admission import protected_overlap

    overlap = protected_overlap(resolved, system_repo_dir=system_repo_dir, drive_root=drive_root)
    if overlap:  # the rule admission applies after init_git, here before it writes anything
        return None, f"path must not overlap the {overlap}"
    temporary = temporary_copy_refusal(resolved, drive_root=drive_root, observed=info)
    if temporary:
        return None, f"{temporary}; a Project folder outlives its tasks: attach your own folder or clone the repository"
    return resolved, ""


def _unstage_sensitive_paths(path: pathlib.Path, git, *, managed: bool, warnings=None) -> list[str]:
    """Unstage credential files after ``git add -A`` and keep them untracked
    via `.git/info/exclude` (local-only — the owner's folder files are never edited).
    Same two checks the workspace patch and the coop checkpoint apply: the names of
    environment files (`_sensitive_untracked_reason`) and the private-key content
    evidence of `pem_private_key_reason`. Effective Cyber keeps PEM findings in
    ``warnings`` without unstaging those bytes. Returns genuinely skipped paths."""
    from ouroboros.workspace_patch_capture import pem_capture_refusal
    from ouroboros.workspace_patch_rules import _sensitive_untracked_reason

    staged = git("diff", "--cached", "--name-only", "-z", timeout=60, check=True)
    skipped = [
        rel for rel in staged.stdout.decode("utf-8", "surrogateescape").split("\0")
        if rel and (_sensitive_untracked_reason(rel) or pem_capture_refusal(path, rel, warnings=warnings))
    ]
    if not skipped:
        return []
    # These are exact index names, kept out of argv (including Docker's single shell argument).
    git("-c", "core.precomposeunicode=false", "update-index", "-z", "--force-remove", "--stdin",
        input=b"".join(rel.encode("utf-8", "surrogateescape") + b"\0" for rel in skipped), timeout=60, check=True)
    exclude = path / ".git" / "info" / "exclude"
    suffix = "\n# ouroboros attach-snapshot: credential-shaped files stay untracked\n"
    if any("\n" in rel or "\r" in rel for rel in skipped):
        raise ValueError("a credential-shaped path contains a newline and cannot be written to Git's exclude file")
    escape = str.maketrans({char: "\\" + char for char in "\\*?[] "})
    suffix += "".join(f"/{rel.translate(escape)}\n" for rel in skipped)
    if managed:
        from ouroboros import work_domain

        work_domain.write_file(exclude, suffix.encode("utf-8", "surrogateescape"), append=True)
    else:
        exclude.parent.mkdir(parents=True, exist_ok=True)
        with exclude.open("ab") as fh:
            fh.write(suffix.encode("utf-8", "surrogateescape"))
    return skipped


def attach_snapshot_init(path: pathlib.Path, *, warnings=None) -> tuple[str, list[str]]:
    """OPT-IN ``init_git``: initialize git in an attached non-git folder and commit an
    attach-snapshot of the CURRENT state with a local identity (no global config
    touched). The existing credential policy governs exclusion; PEM findings
    remain advisory in effective Cyber mode and are returned through ``warnings``.
    A worktree at the selected root is left alone, even if Git finds its
    metadata in a parent. Its HEAD must resolve to a commit when the caller
    explicitly requests a snapshot. Returns
    ``(error, skipped_sensitive)``: error "" on success. An unconfirmed work
    process raises ``WorkDomainUnsettled``; its effect may have happened."""
    from ouroboros import work_domain

    try:
        from ouroboros.git_observation import git_output_line
        from ouroboros.workspace_admission import matches_git_root

        managed = work_domain.managed()
        if managed:
            work_domain.require_unshadowed_tree(path)
        else:
            bootstrap_process_path()

        def refuse_local(*_args, **_kwargs):
            raise work_domain.WorkDomainRefused("the snapshot folder is no longer mapped")

        def git(*args, c_locale=False, **options):
            if managed:
                work_domain.require_unshadowed_tree(path)
            argv = ["git", *args]
            if c_locale:
                if managed:
                    argv[:0] = ["env", "LC_ALL=C"]
                else:
                    options["env"] = {**os.environ, "LC_ALL": "C"}
            return work_domain.run(argv, cwd=str(path), capture_output=True,
                                   local_run=refuse_local if managed else None, **options)

        marker = path / ".git"
        if managed:
            try:
                work_domain.lstat(marker, pinned=True)
            except FileNotFoundError:
                # This may be a missing ancestor, so prove the directory still exists before Git starts.
                if not stat.S_ISDIR(work_domain.lstat(path, pinned=True).st_mode):
                    raise NotADirectoryError(str(path))
                present = False
            else:
                present = True
        else:
            present = os.path.lexists(marker)
        if not present:
            # Name the selected folder as the Git directory itself so a parent repository cannot answer for it.
            probe = git("--git-dir=.", "rev-parse", "--is-bare-repository", timeout=30, check=False, c_locale=True)
            if probe.returncode == 0:
                what = ("a bare Git repository with no working files" if probe.stdout.strip() == b"true"
                        else "a Git metadata directory; choose its working folder instead")
                return f"This folder is {what}. The snapshot was not created and no nested repository was initialized.", []
            if not (probe.returncode == 128 and probe.stderr.startswith(b"fatal: not a git repository:")):
                probe.check_returncode()
            # With core.worktree, Git can name this exact folder even when a parent's .git owns it.
            # A different root still permits the owner's opt-in to create a separate nested repository.
            probe = git("rev-parse", "--show-toplevel", timeout=30, check=False, c_locale=True)
            if probe.returncode == 0:
                root = git_output_line(probe.stdout)
                if not root:
                    return "Git did not report a worktree root. The snapshot was not created.", []
                present = (root == work_domain.exact_mapped_address(path) if managed else
                           matches_git_root(path, pathlib.Path(root).resolve(strict=False)))
            elif not (probe.returncode == 128 and probe.stderr.startswith(b"fatal: not a git repository (or any ")):
                probe.check_returncode()
        if present:
            head = git("rev-parse", "--verify", "--quiet", "HEAD^{commit}", timeout=30, check=False)
            if head.returncode != 0:
                return "Existing Git metadata has no confirmed HEAD commit. The snapshot was not created.", []
            return "", []
        git("init", "-q", timeout=30, check=True)
        git("add", "-A", timeout=120, check=True)
        skipped = _unstage_sensitive_paths(path, git, managed=managed, warnings=warnings)
        git("-c", "user.name=Ouroboros", "-c", "user.email=ouroboros@local",
            "commit", "-q", "--allow-empty", "-m", "ouroboros: attach snapshot", timeout=120, check=True)
        return "", skipped
    except work_domain.WorkDomainUnsettled:
        raise
    except subprocess.CalledProcessError as exc:
        output = (exc.stderr or exc.stdout or b"").decode("utf-8", "replace").strip()
        return (output or str(exc))[:300], []
    except Exception as exc:  # noqa: BLE001 — preserve the reported snapshot failure
        return f"{type(exc).__name__}: {exc}", []


def clone_project_repo(git_url: str, dest_name: str = "", *, drive_root: Any = None,
                       system_repo_dir: Any = None) -> tuple[str, str, str]:
    """Clone ``git_url`` into the durable projects root. Returns
    ``(path, error_code, error_detail)`` — error_code is "" on success,
    ``invalid_url`` / ``exists`` / ``auth_required`` / ``clone_failed`` /
    ``work_root_unavailable`` otherwise.

    Ownership: each call creates its own hidden staging folder, an ordinary direct child of the
    projects root (same volume and inherited permissions as any folder made there, skipped by
    readers of dot names), clones into it and publishes that folder itself. It removes or
    publishes no other preparation's tree, so concurrent calls for one destination cannot corrupt
    each other; on return it tries to remove its own unpublished staging (read-only Git objects
    included) and logs a leftover. A hard stop or unconfirmed execution-domain exit can still
    leave a hidden ``.clone-*`` folder; it owns no Project row.
    A registered folder name, even absent on disk, selects an unused suffix. Publication still
    refuses an occupied destination (including a concurrent claim) with ``exists``; see ``_publish``. Non-interactive:
    ``GIT_TERMINAL_PROMPT=0`` + null askpass — a private repo fails FAST with the
    typed ``auth_required`` instead of hanging on a hidden prompt."""
    url = str(git_url or "").strip()
    if not valid_git_url(url):
        return "", "invalid_url", "git_url must be an https://, ssh:// or user@host:path git URL"
    from ouroboros import work_domain
    from ouroboros.config import DATA_DIR, REPO_DIR
    from ouroboros.force_remove import force_rmtree

    drive_root = DATA_DIR if drive_root is None else drive_root
    system_repo_dir = REPO_DIR if system_repo_dir is None else system_repo_dir
    name = re.sub(r"[^a-zA-Z0-9_.-]", "-", str(dest_name or "").strip()).strip("-.") or derive_repo_dir_name(url)
    try:
        projects_root = project_allocation_root()
        mapped = work_domain.managed()
        dest, staging = projects_root / name, projects_root / f".clone-{uuid.uuid4().hex}"
        registered = registered_project_children(projects_root, drive_root=drive_root, mapped=mapped)
        if registered(name):
            for suffix in count(1):
                dest = projects_root / f"{name}_{suffix}"
                if not registered(dest.name) and not project_allocation_occupied(dest, mapped=mapped):
                    break
        for folder in (dest, staging):
            require_project_allocation(folder, system_repo_dir=system_repo_dir, drive_root=drive_root)
        if mapped:
            backend_parent = work_domain.container_path(projects_root) if work_domain.is_work(projects_root) else ""
            if not backend_parent or any(posixpath.dirname(work_domain.container_path(p)) != backend_parent
                                         for p in (dest, staging)):
                raise _allocation_refusal("The new project and its staging folder must share a directory in the "
                                          "deployment's execution domain")
        if project_allocation_occupied(dest, mapped=mapped):
            return "", "exists", f"destination already exists: {dest}"
    except WorkRootUnavailable as exc:
        return "", "work_root_unavailable", str(exc)
    except (OSError, RuntimeError, ValueError, SubprocessError):
        log.warning("Could not verify the clone's allocation", exc_info=True)
        return "", "work_root_unavailable", str(_allocation_refusal("Ouroboros could not verify the clone's allocation"))
    try:
        work_domain.make_dirs(projects_root)
        (work_domain.make_dir if mapped else os.mkdir)(staging)  # exclusive and ordinary
    except (OSError, RuntimeError, ValueError, SubprocessError) as exc:
        if mapped:
            log.warning("Could not prepare work-domain clone staging folder %s", staging, exc_info=True)
            if work_domain.exit_unconfirmed(exc) or isinstance(exc, SubprocessError):
                return "", "clone_failed", ("The execution domain did not confirm preparation of the staging folder. "
                                            "A staging folder may already exist; check the domain before retrying.")
            return "", "clone_failed", "Could not prepare the clone's staging folder in the execution domain."
        return "", "clone_failed", f"could not prepare a staging folder in {projects_root}: {exc}"
    if mapped:
        try:
            require_mapped_project_directory(staging)
        except WorkRootUnavailable as exc:
            # A successful executor mkdir does not prove that the service sees the same folder.
            log.warning("Could not verify clone staging at %s; leaving it in place", staging, exc_info=True)
            return "", "work_root_unavailable", str(exc)
    keep_staging = False
    try:
        result = _clone_and_publish(url, staging, dest, mapped=mapped)
        keep_staging = bool(result[0])  # published, so this preparation no longer owns the staging name
        return result
    except _ClonePublicationUnconfirmed:
        keep_staging = True  # a completed move relinquished this name; otherwise preserve the checkout
        log.warning("Publication of clone at %s was not confirmed; keeping any staging folder %s", dest, staging,
                    exc_info=True)
        return "", "clone_failed", (f"The execution domain did not confirm the final move. The checkout may already "
                                    f"exist at {dest}; check the domain before retrying.")
    except work_domain.WorkDomainUnsettled:
        keep_staging = True  # the container might still use it; never clean up from the service instead
        log.warning("Git clone exit was not confirmed; keeping staging folder %s", staging)
        return "", "clone_failed", ("The execution domain did not confirm that Git stopped. A staging folder may "
                                    "still be in use; check the domain before retrying.")
    finally:
        if not keep_staging:
            try:
                if work_domain.lexists(staging):
                    work_domain.remove_tree(staging, local=force_rmtree)
                if work_domain.lexists(staging):
                    log.warning("Could not remove the clone staging folder %s; it holds no Project and can be deleted",
                                staging)
            except (OSError, RuntimeError, ValueError, SubprocessError):
                log.warning("Clone staging cleanup was not confirmed for %s", staging, exc_info=True)


def _clone_and_publish(url: str, staging: pathlib.Path, dest: pathlib.Path, *, mapped: bool) -> tuple[str, str, str]:
    """``clone_project_repo``'s clone into its own empty staging and the publication of that folder."""
    from ouroboros import work_domain

    try:
        if mapped:
            proc = work_domain.run(
                ["env", "GIT_TERMINAL_PROMPT=0", "GIT_ASKPASS=", "git", "-c", "core.sshCommand=ssh -oBatchMode=yes",
                 "clone", "--", url, "."],
                cwd=staging, capture_output=True, text=True, timeout=CLONE_TIMEOUT_SEC,
            )
        else:
            bootstrap_process_path()
            env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": ""}
            env.setdefault("GIT_SSH_COMMAND", "ssh -oBatchMode=yes")
            proc = subprocess.run(
                ["git", "clone", "--", url, str(staging)],
                capture_output=True, text=True, timeout=CLONE_TIMEOUT_SEC, env=env,
            )
    except work_domain.WorkDomainUnsettled:
        raise
    except work_domain.WorkDomainRefused:
        return "", "clone_failed", "The deployment's execution domain refused to start Git. Ask the deployment operator to check it."
    except Exception as exc:  # noqa: BLE001 — keep clone's typed result, including unexpected launch errors
        if work_domain.exit_unconfirmed(exc):
            raise work_domain.WorkDomainUnsettled("Git clone exit was not confirmed") from exc
        if isinstance(exc, subprocess.TimeoutExpired):
            return "", "clone_failed", f"clone timed out after {CLONE_TIMEOUT_SEC}s"
        if mapped:
            if getattr(exc, "process_not_started", False):
                return "", "clone_failed", ("The execution domain refused to start Git. "
                                            "Ask the deployment operator to check it.")
            return "", "clone_failed", f"Git clone failed in the execution domain ({type(exc).__name__})."
        return "", "clone_failed", f"{type(exc).__name__}: {exc}"
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        lowered = detail.lower()
        if any(marker in lowered for marker in _AUTH_MARKERS):
            return "", "auth_required", detail[:600]
        return "", "clone_failed", detail[:600] or "git clone failed"
    try:
        published = _publish_in_work(staging, dest) if mapped else _publish(staging, dest)
    except (OSError, RuntimeError, ValueError, SubprocessError) as exc:
        if mapped:
            if getattr(exc, "process_not_started", False):
                log.warning("The executor refused publication of the clone at %s", dest, exc_info=True)
                return "", "clone_failed", "The execution domain refused to publish the clone."
            # A settled timeout/Stop says the mover is gone, not whether it did the rename.
            if work_domain.exit_unconfirmed(exc) or isinstance(exc, (SubprocessError, RuntimeError)):
                raise _ClonePublicationUnconfirmed from exc
        return "", "clone_failed", f"could not move the clone into place: {exc}"
    if not published:
        return "", "exists", f"destination already exists: {dest}"
    return str(dest), "", ""


def _publish_in_work(staging: pathlib.Path, dest: pathlib.Path) -> bool:
    """Linux's native no-replace rename in the mapped domain; no check-then-overwrite fallback."""
    from ouroboros import work_domain

    script = """import ctypes, errno, os, sys
rename = getattr(ctypes.CDLL(None, use_errno=True), 'renameat2', None)
if rename is None:
    sys.exit(2)
rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
rc = rename(-100, os.fsencode(sys.argv[1]), -100, os.fsencode(sys.argv[2]), 1)  # AT_FDCWD, RENAME_NOREPLACE
sys.exit(0 if rc == 0 else 17 if ctypes.get_errno() == errno.EEXIST else 2)
"""
    result = work_domain.run(["python3", "-I", "-B", "-c", script, str(staging), str(dest)],
                             cwd=staging.parent, capture_output=True, timeout=30)
    if result.returncode in (126, 127):  # the launcher could not execute the helper
        raise OSError("Python 3 is missing or not executable in the work container")
    if result.returncode == 2:  # the helper's explicit failed-rename receipt
        raise OSError("the execution domain could not publish the clone without replacement; check Python 3 and "
                      "native Linux no-replace rename support for its filesystem")
    if result.returncode not in (0, 17):  # the CLI can exit after the move without returning its receipt
        raise SubprocessError(f"the final move returned no publication receipt (status {result.returncode})")
    return result.returncode == 0


def _publish(staging: pathlib.Path, dest: pathlib.Path) -> bool:
    """Move the finished checkout to ``dest`` without replacing an entry; False when ``dest`` is taken.

    Normally one native no-replace rename. On Windows that is its own rename, so any error there but an
    occupied name is the failure, EINVAL (CPython's reading of unlisted codes) included. Where a POSIX
    volume lacks it (``UNAVAILABLE_ERRNOS``: exFAT, NFS, some FUSE mounts), the name is claimed by an
    exclusive ``mkdir``, as Genesis claims its folders, and the checkout renamed over this call's own
    empty claim: a claim that gained
    content refuses that rename and stays. On failure only the still-empty claim is removed; if even
    that fails, the failure stands and the leftover claim is logged. A hard stop between the two
    steps can leave that empty folder, which later preparations read as taken."""
    from ouroboros.platform_file_rename import UNAVAILABLE_ERRNOS, rename_exclusive

    try:
        rename_exclusive(staging, dest)
        return True
    except FileExistsError:
        return False
    except OSError as exc:
        if os.name == "nt" or exc.errno not in UNAVAILABLE_ERRNOS:
            raise
    try:
        os.mkdir(dest)
    except FileExistsError:
        return False
    try:
        os.rename(staging, dest)
    except OSError:
        try:
            os.rmdir(dest)  # refuses a claim that gained content: someone else's now
        except OSError:
            if _holds_foreign_entry(dest):
                return False
            if os.path.lexists(dest):
                log.warning("Could not remove the folder %s this clone claimed before its publication failed; "
                            "it holds no Project and can be deleted while empty", dest)
        raise
    return True


def _holds_foreign_entry(dest: pathlib.Path) -> bool:
    """After a failed publication: whether ``dest`` now holds what this call did not make (content in its
    claim, or another entry in its place) rather than its own still-empty claim."""
    try:
        return os.path.islink(dest) or (os.path.lexists(dest) and not os.path.isdir(dest)) or bool(os.listdir(dest))
    except OSError:
        return False
