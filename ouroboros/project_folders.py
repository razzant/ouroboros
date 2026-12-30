"""Find the nearest Project rooms for a note or a terminal, in registry order."""
from __future__ import annotations

import errno
import os
import pathlib
import stat
from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class FolderQuery:
    path: str
    include_closed: bool


def _absolute_folder(folder: str) -> None:
    if not pathlib.PurePath(str(folder or "")).is_absolute():
        raise ValueError("workspace_path must be an absolute path")


def folder_candidates(root: Any, query: FolderQuery) -> tuple[list[dict], bool]:
    """One strict snapshot in registry order. Only proven first use can return absent.

    Every eligible local folder can be an alias of the requested path or a parent, even
    through a link redirected since registration. No spelling or activity filter.
    """
    from ouroboros.project_admission import _strict_admission_snapshot
    from ouroboros.project_registry_recovery import PROJECT_ACTIVE

    _absolute_folder(query.path)
    data, present = _strict_admission_snapshot(root, allow_missing=True)
    return [row for row in data["projects"] if row["lifecycle"] == PROJECT_ACTIVE and row["working_dir"]
            and (query.include_closed or "closed" not in row)], present


def _normalized_workspace(workspace: str) -> str:
    """The normcase(realpath) spelling used by exact task admission and the workspace id hash."""
    return os.path.normcase(str(pathlib.Path(workspace).resolve(strict=False)))


def _folder_entry(path: pathlib.Path) -> tuple[bool, pathlib.Path | None]:
    """Only absence permits continuing through '..' past a failed component."""
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return False, None
    if stat.S_ISLNK(mode):
        return True, path.readlink()
    if not stat.S_ISDIR(mode):
        raise NotADirectoryError(str(path))
    return True, None


class NotAFolder(ValueError):
    """A supplied address crosses or names a file."""


class _FolderLookup:
    """One caller's ancestry, nearest first. Only the caller's keys need buckets."""

    def __init__(self, folder: str, *, for_note: bool = False):
        from ouroboros import execution_domain, work_domain
        from ouroboros.project_sources import ProjectFolderBoundary

        _absolute_folder(folder)
        self.domain = execution_domain.current()
        self.boundary = ProjectFolderBoundary() if self.domain and not for_note else None
        path = pathlib.Path(folder)
        self.keys = []
        try:
            here, mapped = (path, True) if self.boundary else self._address(path)
            if mapped:
                here = work_domain.project_path(here)
            # A pinned descent can report ENOTDIR for either a file or a forbidden
            # link. The same ancestor reads distinguish them without following links.
            refused = False
            for ancestor in (here, *here.parents):
                if mapped and not any(ancestor.is_relative_to(root) for root, _ in self.domain.work_roots):
                    if self.boundary or refused:
                        break
                    mapped = False  # Only a note may reach a service room above a mapping.
                key = self._key(ancestor, mapped=mapped)
                if key is not None:
                    self.keys.append(key)
                elif ancestor == here:
                    refused = True
            if refused:
                raise work_domain.WorkDomainRefused("Use a direct folder inside the Project folder boundary")
        except NotADirectoryError as exc:
            raise NotAFolder("The workspace path must name a directory.") from exc
        self.key_domains = {key[0] for key in self.keys}

    def _address(self, path: pathlib.Path) -> tuple[pathlib.Path, bool]:
        """Expand service links before '..'. A mapped suffix goes intact to project_path."""
        from ouroboros import work_domain

        if os.name != "posix":
            try:
                return pathlib.Path(os.path.realpath(path, strict=getattr(os.path, "ALLOW_MISSING", True))), False
            except FileNotFoundError:
                return path.resolve(strict=False), False
        if self.domain is None:
            path = path.absolute()
        if not path.is_absolute() or "\0" in str(path):
            raise ValueError("Cannot determine the domain of an indirect folder")
        try:
            return work_domain.resolve_service_prefix(self.domain, path, _folder_entry, check_ascent=True)
        except work_domain.WorkDomainRefused as exc:
            raise OSError("Cannot determine the Project folder's execution domain") from exc

    def _key(self, path: pathlib.Path, *, mapped: bool = False, registered: bool = False) -> Any:
        """An excluded mapping, link or non-directory cannot compete. An unreadable identity might."""
        if registered and self.domain:
            try:
                path, mapped = self._address(path)
            except NotADirectoryError:
                # Admission retains a legacy service alias to a mapping even when a prefix
                # before '..' in the link target became a file. Never grant this to a caller.
                from ouroboros import work_domain

                try:
                    if ".." in path.parts or not (saved := work_domain.work_spelling(path)):
                        return None
                except work_domain.WorkDomainRefused as exc:
                    raise OSError("Cannot determine the registered folder's execution domain") from exc
                path, mapped = pathlib.Path(saved), True
            if mapped not in self.key_domains:
                return None
        if mapped:
            from ouroboros import work_domain

            try:
                path = work_domain.project_path(path)
                if self.boundary and self.boundary.jail_refusal(path):
                    return None
                info = work_domain.lstat(path, pinned=True)
                if stat.S_ISLNK(info.st_mode):
                    return None
            except FileNotFoundError:
                return mapped, path
            except (work_domain.WorkDomainRefused, NotADirectoryError):
                return None
            except OSError as exc:
                if exc.errno == errno.ELOOP:  # a link in the held descent
                    return None
                raise
        else:
            try:
                # Check the original registration before realpath can erase a file followed by '..'.
                info = os.stat(str(path))
            except FileNotFoundError:
                if registered and self.domain is None:
                    # missing/../repo can name an existing folder with an inode key.
                    resolved, _ = self._address(path)
                    if resolved != path:
                        return self._key(resolved)
                return mapped, path
        if not stat.S_ISDIR(info.st_mode):
            raise NotADirectoryError(str(path))
        if not info.st_ino:
            raise OSError("Folder identity unavailable")
        return mapped, info.st_dev, info.st_ino

    def nearest(self, projects: Iterable[dict]) -> tuple[str, list[dict]]:
        matches = {key: [] for key in self.keys}
        for project in projects:
            if working_dir := project.get("working_dir"):
                try:
                    key = self._key(pathlib.Path(working_dir), registered=True)
                except NotADirectoryError:
                    continue
                if key in matches:
                    matches[key].append(project)
        for depth, rows in enumerate(matches.values()):
            if rows:
                return ("ambiguous" if len(rows) > 1 else "ancestor" if depth else "exact"), rows
        return "no_match", []


def nearest_folder(projects: Iterable[dict], folder: str, *, for_note: bool = False) -> tuple[str, list[dict]]:
    """Keep ties in input order at the closest whole path component, without following Git worktrees."""
    return _FolderLookup(folder, for_note=for_note).nearest(projects)


def resolve_folder(root: Any, path: str) -> dict:
    """Terminal choices. Consult closed rooms only if no open room matched in the same read."""
    lookup = _FolderLookup(path)
    rows, _ = folder_candidates(root, FolderQuery(path, include_closed=True))

    def match(closed: bool) -> dict:
        status, found = lookup.nearest(row for row in rows if ("closed" in row) == closed)
        return {"status": status, "candidates": [
            {"id": row["id"], "name": str(row.get("name") or ""), "chat_id": row["chat_id"],
             "working_dir": row["working_dir"], "routing_generation": row["routing_generation"]}
            for row in found]}

    found = match(False)
    return {"found": found, "closed_match": match(True) if found["status"] == "no_match" else None,
            "complete": True}
