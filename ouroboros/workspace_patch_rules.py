"""Eligibility rules for workspace patches (SSOT).

These are the static rules for workspace patches: env/cache directories, junk
artifacts, incidental lockfiles and the names of environment files. The capture
supplies bounded pnpm ownership evidence. Result-commit snapshots do not filter
incidental lockfiles. This module also owns the exact wording of the exclusion
reasons, the projection every answer names them with, and the comparison that lets a
manifest an earlier version saved match a fresh capture of the same copy.
"""

from __future__ import annotations

import os
import pathlib
import stat
from contextlib import ExitStack
from typing import Any, Callable, Iterable, List

# Version 3: generated output directories are no longer excluded by NAME. The
# project's own `.gitignore` (honoured through `--exclude-standard`), the 5 MiB
# per-file cap below, git's own binary verdict and the credential-name check
# decide what a workspace.patch may carry; a project whose deliverable IS its
# build output must not have it silently dropped. The benchmark capture script
# owns its own any-depth rule and does not import this module. This is
# patch-transport hygiene only (artifact path/extension + git's binary
# verdict), never code/content inference (Bible P5).
# Version 4: a pnpm lockfile may own a changed manifest below its directory.
# Version 5: a folder is a tool's own store by a name only that tool uses or by the marker it writes, not by a
# likeness; environment files are the loaders' own spellings (``credential_shapes.is_env_file_name``).
_PATCH_EXCLUDE_RULES_VERSION = 5
_PATCH_MAX_UNTRACKED_FILE_BYTES = 5 * 1024 * 1024  # 5 MiB per untracked file
_LOCKFILE_METADATA_BYTES = 5 * 1024 * 1024  # bound YAML parsing and baseline blob reads
_INCIDENTAL_LOCKFILE_REASON = "incidental lockfile: no matching changed manifest found"
_TOP_LEVEL_EXCLUDE_DIRS = {".ouroboros"}
# Names their tools reserve for what they can build again, at any depth; a link by such a name is one too.
_ANY_SEGMENT_EXCLUDE_DIRS = {
    ".cache",
    ".mypy_cache",
    ".npm",
    ".pnpm-store",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "appendonlydir",
    "htmlcov",
    "node_modules",
}
_ALSO_PLAIN_FILES = {"appendonlydir", "htmlcov"}  # of these, names a plain file may bear: then it is only a file
# Yarn keeps the project's own patches, plugins, releases and SDKs beside its machine-local state.
_YARN_STORES = {"cache", "unplugged", "install-state.gz", "build-state.yml"}
# Runtime dumps, compiled bytecode and coverage output by the file's own name; generated-output
# directories are the project's own .gitignore decision, not a name rule here.
_JUNK_NAMES = {".DS_Store", ".coverage", "coverage.xml"}
_JUNK_SUFFIXES = (".rdb", ".aof", ".tmp", ".pid", ".sock", ".pyc", ".pyo")
_LOCKFILE_MANIFESTS = {
    "package-lock.json": "package.json",
    "npm-shrinkwrap.json": "package.json",
    "yarn.lock": "package.json",
    "pnpm-lock.yaml": "package.json",
    "go.sum": "go.mod",
    "Cargo.lock": "Cargo.toml",
    "poetry.lock": "pyproject.toml",
    "Pipfile.lock": "Pipfile",
    "composer.lock": "composer.json",
    "Gemfile.lock": "Gemfile",
}
# A delegated copy's NEW files under its named evidence folder: retained beside the
# capture by their owner (``subagent_integration_delegated.run_named_evidence``).
NAMED_EVIDENCE_EXCLUSION = "named evidence, see the host's retention record"
# Made for the moment, by the work or by its open database: a person misses neither.
SCRATCH_EXCLUSION = "declared ephemeral scratch (v6.52.2)"
WAL_INDEX_EXCLUSION = "SQLite WAL index (shared memory a database copy rebuilds from its log)"
_TOP_LEVEL_STORE, _NESTED_STORE = "top-level env/cache directory: ", "env/cache directory segment: "
_JUNK = "junk artifact: "
_ENVIRONMENT_MARKS = ("pyvenv.cfg", "conda-meta/history")  # what venv, virtualenv and uv, and conda write into one


def environment_roots(paths: Iterable[str]) -> frozenset[str]:
    """The folders of this inventory that are Python environments, whatever they are called: by the marker the tool
    that made one writes into it. A project's own ``env/`` has none. Where only names are at hand: a whole listing."""
    roots = set()
    for path in paths:
        posix = "/" + str(path).replace("\\", "/")
        roots.update(posix[1:-len(mark) - 1] for mark in _ENVIRONMENT_MARKS if posix.endswith("/" + mark))
    return frozenset(roots - {""})


def store_folder_reason(rel: str, environments: Iterable[str] = ()) -> str:
    """Why this path is, or lies inside, a folder some tool keeps for itself ("" when it does not). ``environments``:
    ``environment_roots`` of the inventory; a plain file called ``env`` is a file and a project's ``env/`` a folder."""
    posix = str(rel).replace("\\", "/")
    parts = pathlib.PurePosixPath(posix).parts
    folders = len(parts) - (not posix.endswith("/"))
    if parts and parts[0] in _TOP_LEVEL_EXCLUDE_DIRS:
        return _TOP_LEVEL_STORE + parts[0]
    for depth, name in enumerate(parts):
        if name in _ANY_SEGMENT_EXCLUDE_DIRS and (depth < folders or name not in _ALSO_PLAIN_FILES):
            return _NESTED_STORE + name
        if name in _YARN_STORES and depth and parts[depth - 1] == ".yarn":
            return f"{_NESTED_STORE}.yarn/{name}"
        if environments and (folder := "/".join(parts[:depth + 1])) in environments:
            return (_NESTED_STORE if depth else _TOP_LEVEL_STORE) + folder
    return ""


def _is_environment(folder: pathlib.Path) -> bool:
    from ouroboros import work_domain

    for mark in _ENVIRONMENT_MARKS:
        try:
            if stat.S_ISREG(work_domain.lstat(folder / mark).st_mode):
                return True
        except OSError:
            continue
    return False


def standing_environments(root: pathlib.Path, paths: Iterable[str]) -> frozenset[str]:
    """``environment_roots`` for files of a folder that is at hand: the marker is looked for where it stands, because
    Git lists one that is already committed, or ignored, among no new files. Each folder is asked once."""
    asked: dict[str, bool] = {}
    for path in paths:
        folder = ""
        for name in str(path).replace("\\", "/").split("/")[:-1]:
            folder = f"{folder}/{name}" if folder else name
            if name in _ANY_SEGMENT_EXCLUDE_DIRS or asked.get(folder):
                break
            if folder not in asked:
                asked[folder] = _is_environment(root / folder)
    return frozenset(folder for folder, found in asked.items() if found)


def standing_store_reason(root: pathlib.Path, folder: pathlib.Path) -> str:
    """``store_folder_reason`` of a folder that can be looked into."""
    rel = folder.relative_to(root).as_posix()
    return store_folder_reason(rel + "/") or (store_folder_reason(rel, [rel]) if _is_environment(folder) else "")


def _patch_exclude_reason(rel: str, environments: Iterable[str] = ()) -> str:
    if reason := store_folder_reason(rel, environments):
        return reason
    posix = str(rel).replace("\\", "/")
    name = pathlib.PurePosixPath(posix).name
    if not posix.endswith("/") and (name in _JUNK_NAMES or name.endswith(_JUNK_SUFFIXES)):
        return _JUNK + posix
    return ""


def _lockfile_manifest_for(rel: str) -> str:
    posix = str(rel).replace("\\", "/")
    path = pathlib.PurePosixPath(posix)
    manifest = _LOCKFILE_MANIFESTS.get(path.name)
    return path.with_name(manifest).as_posix() if manifest else ""


def _pnpm_importer_manifests(lockfile: str, raw: bytes) -> set[str]:
    # Compose nodes, not objects: pnpm importer labels are paths, not YAML values
    # (such as `no` or `123`); do not expand YAML aliases/merges into data.
    import yaml

    if len(raw) > _LOCKFILE_METADATA_BYTES:
        raise ValueError(f"lockfile exceeds the {_LOCKFILE_METADATA_BYTES}-byte metadata limit")
    try:
        document = yaml.compose(raw, Loader=getattr(yaml, "CBaseLoader", yaml.BaseLoader))
    except (yaml.YAMLError, UnicodeError, RecursionError) as exc:
        raise ValueError("lockfile YAML could not be read") from exc
    if not isinstance(document, yaml.MappingNode):
        raise ValueError("lockfile has no top-level mapping")
    fields = {}
    for key, value in document.value:
        if not isinstance(key, yaml.ScalarNode) or key.value in fields:
            raise ValueError("lockfile fields are ambiguous")
        fields[key.value] = value
    importers = fields.get("importers")
    if not isinstance(fields.get("lockfileVersion"), yaml.ScalarNode) or not isinstance(importers, yaml.MappingNode):
        raise ValueError("lockfile has no identifiable importer map")
    directory = pathlib.PurePosixPath(lockfile).parent
    manifests = set()
    for name, importer in importers.value:
        if not isinstance(name, yaml.ScalarNode) or not isinstance(importer, yaml.MappingNode):
            raise ValueError("lockfile importer map is incomplete")
        path = pathlib.PurePosixPath(name.value)
        if not path.is_absolute() and ".." not in path.parts and "\\" not in name.value:
            manifests.add((directory / path / "package.json").as_posix())
    return manifests


def _incidental_lockfile_excludes(
    changed_paths: List[str], *, pnpm_lock_sources: Callable[[str], Iterable[bytes]] | None = None,
    diagnostics: list[dict] | None = None,
) -> set[str]:
    changed = {str(path or "").replace("\\", "/") for path in changed_paths if str(path or "").strip()}
    lock_to_manifest = {
        path: manifest
        for path in changed
        for manifest in [_lockfile_manifest_for(path)]
        if manifest
    }
    if not (changed - set(lock_to_manifest)):
        return set()
    incidental = {path for path, manifest in lock_to_manifest.items() if manifest not in changed}
    if pnpm_lock_sources is None or not incidental:
        return incidental
    manifests = {path for path in changed if pathlib.PurePosixPath(path).name == "package.json"}
    for lockfile in sorted(incidental):
        path = pathlib.PurePosixPath(lockfile)
        if path.name != "pnpm-lock.yaml" or not any(
            pathlib.PurePosixPath(manifest).is_relative_to(path.parent) for manifest in manifests
        ):
            continue
        try:
            keep = any(manifests & _pnpm_importer_manifests(lockfile, raw) for raw in pnpm_lock_sources(lockfile))
        except (ValueError, OSError) as exc:
            keep = True
            if diagnostics is not None:
                diagnostics.append({"reason": "pnpm_membership_unknown", "path": lockfile,
                                    "detail": str(exc), "advisory": True})
        if keep:
            incidental.remove(lockfile)
    return incidental


def _sensitive_untracked_reason(rel: str) -> str:
    from ouroboros.config import get_runtime_mode
    from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency

    if mode_has_unrestricted_agency(get_runtime_mode()):
        return ""
    # Asked here only: no root read decision may reach that module (``tests/test_credential_shapes.py``).
    from ouroboros.credential_shapes import ENV_EXAMPLE_SUFFIXES, is_env_file_name

    name = pathlib.PurePosixPath(str(rel).replace("\\", "/")).name
    if is_env_file_name(name) and not name.lower().endswith(ENV_EXAMPLE_SUFFIXES):
        return "dotenv secret"
    return ""


# An ignored folder listed unopened shows no marker (``environment_roots``): for one of these names its project's own
# ignore rule is the second sign that it is an environment. Any other is walked, and its files are judged one by one.
_USUAL_ENVIRONMENTS = frozenset({"venv", "env"})


def exclude_reason_by_name(rel: str, environments: Iterable[str] = ()) -> str:
    """The same rules where only names are at hand: another computer's copy, an engine's record of a folder."""
    if rel.endswith("/") and pathlib.PurePosixPath(rel).name in _USUAL_ENVIRONMENTS:
        return f"ignored environment directory, by its usual name: {rel.rstrip('/')}"
    return _sensitive_untracked_reason(rel) or _patch_exclude_reason(rel, environments)


# Capture-time facts only: an archive names its scratch bytes (the members are read
# instead) and diffstat is --stat display text. The rules' stamped version decides nothing by itself.
_LEGACY_UNBOUND = frozenset({"created_at", "diffstat", "file_outputs", "diagnostics", "exclude_rules_version"})


def _without_reasons(rows: Any) -> Any:
    return [{key: value for key, value in row.items() if key != "reason"} if isinstance(row, dict) else row
            for row in rows] if isinstance(rows, list) else rows


def legacy_manifest_mismatch(fresh: dict, saved: dict) -> bool:
    """Whether a fresh capture of the same copy differs from a manifest an earlier version saved of it.

    The copy is captured again by today's rules, so what counts is what they yield: every key is strict, and of a file
    left out its path, order and other fields are, but not the words of its reason, which versions have changed. Rules
    that judge a file of the copy otherwise yield other files, and the saved bytes stay unproven.
    """
    return any((_without_reasons(fresh.get(key)) != _without_reasons(saved.get(key))
                if key in ("untracked_excluded", "tracked_excluded", "sensitive_blocked") else fresh.get(key) != saved.get(key))
               for key in (fresh.keys() | saved.keys()) - _LEGACY_UNBOUND)


__all__ = [
    "SCRATCH_EXCLUSION",
    "WAL_INDEX_EXCLUSION",
    "NAMED_EVIDENCE_EXCLUSION",
    "_ANY_SEGMENT_EXCLUDE_DIRS",
    "_LOCKFILE_MANIFESTS",
    "_PATCH_EXCLUDE_RULES_VERSION",
    "_PATCH_MAX_UNTRACKED_FILE_BYTES",
    "_TOP_LEVEL_EXCLUDE_DIRS",
    "_incidental_lockfile_excludes",
    "_lockfile_manifest_for",
    "environment_roots",
    "exclude_reason_by_name",
    "head_moved",
    "left_out_line",
    "left_out_rows",
    "legacy_manifest_mismatch",
    "recovery_overlaps",
    "standing_environments",
    "standing_store_reason",
    "store_folder_reason",
    "_patch_exclude_reason",
    "_sensitive_untracked_reason",
]


def declared_capture_paths(manifest: dict) -> list[str]:
    """Paths this Git capture intended to deliver, including independent file results.

    A rejection records the selection without staging it. Applying still uses Git's
    own patch reader and verified file-result rows for its authority and path set.
    """
    text_paths = set(manifest.get("tracked_changed") or ()) | set(manifest.get("untracked_included") or ())
    text_paths.difference_update(row["path"] for row in manifest.get("tracked_excluded") or ()
                                 if isinstance(row, dict) and row.get("path"))
    text_paths.difference_update(row["path"] for row in unapplied_file_rows(manifest))
    return sorted(text_paths | {row["path"] for row in manifest.get("file_output_changes") or ()
                                if isinstance(row, dict) and row.get("path")})


def unapplied_file_rows(manifest):
    """Capture exclusions with an independent recovery record (including a deleted postimage)."""
    return (row for key in ("untracked_excluded", "tracked_excluded") for row in manifest.get(key) or ()
            if isinstance(row, dict) and "unapplied_postimage" in row)


def _recovery_slot(top, path, listings):
    """Return the held parent identity and the possible entry names for this spelling."""
    from ouroboros.confined_files import IS_WINDOWS, native_name

    parts = path.split("/")
    if not all(map(native_name, parts)):
        raise ValueError(f"invalid target path: {path!r}")
    with ExitStack() as held:
        parent = top
        for part in parts[:-1]:
            try:
                parent = held.enter_context(parent.child(part))
            except FileNotFoundError:
                return None
            except NotADirectoryError:
                # A no-follow directory open can return ENOTDIR for a link too.
                if not IS_WINDOWS and stat.S_ISREG(
                    os.stat(part, dir_fd=parent.handle, follow_symlinks=False).st_mode
                ):
                    return None
                raise

        revision = parent.revision()
        parent_id = revision[:2]
        if not parent_id[1]:
            raise OSError("target directory has no observable identity")
        if parent_id not in listings:
            listings[parent_id] = revision, {name for name, _ in parent.entries(include_links=True)}, {}
        previous, names, by_identity = listings[parent_id]
        if revision != previous:
            raise OSError("target directory changed during the recovery-path check")
        name = parts[-1]
        slots = {name}
        if name not in names:
            try:
                found = parent.identity(name)
            except FileNotFoundError:
                pass  # Keep the literal slot under the actual parent, even if absent.
            else:
                if not any(found[1:]):
                    raise OSError(f"target entry has no observable identity: {name!r}")
                if not by_identity:
                    for entry in names:
                        by_identity.setdefault(parent.identity(entry), set()).add(entry)
                slots = by_identity.get(found)
                if not slots:
                    raise ValueError(f"cannot identify a target directory entry for {name!r}")
        if parent.revision() != revision:
            raise OSError("target directory changed during the recovery-path check")
        return parent_id, slots


def recovery_overlaps(
    root: pathlib.Path, recovery_paths: Iterable[str], candidate_paths: Iterable[str],
) -> set[str]:
    """Return candidate spellings of recovery paths or their current target aliases.

    Compare literal POSIX names first. Alternate spellings require evidence from
    the target filesystem. Refuse an ambiguous match only when it can overlap.
    Never descend through a link or guess on I/O failure.
    """
    recovery = set(recovery_paths)
    if not recovery:
        return set()
    candidates = set(candidate_paths)
    overlaps = recovery & candidates
    remaining = candidates - overlaps
    if not remaining:
        return overlaps

    from ouroboros import work_domain
    from ouroboros.confined_files import IS_WINDOWS, confined_directory

    if IS_WINDOWS:
        # Literal backslashes have no native Windows entry. Never reinterpret them as separators.
        recovery = {path for path in recovery if "\\" not in path}
        if not recovery:
            return overlaps
    spelling = work_domain.work_spelling(root)
    anchor, prefix = work_domain._anchor(spelling) if spelling else (root, ())
    listings = {}
    reserved: dict[tuple, tuple[set[str], set[str]]] = {}
    with confined_directory(anchor, prefix) as top:
        for path in recovery:
            if slot := _recovery_slot(top, path, listings):
                parent_id, names = slot
                definite, ambiguous = reserved.setdefault(parent_id, (set(), set()))
                (definite if len(names) == 1 else ambiguous).update(names)
        for path in remaining if reserved else ():
            if (slot := _recovery_slot(top, path, listings)) is None:
                continue
            parent_id, names = slot
            if parent_id not in reserved:
                continue
            definite, ambiguous = reserved[parent_id]
            if len(names) == 1 and not names.isdisjoint(definite):
                overlaps.add(path)
            elif not names.isdisjoint(definite) or not names.isdisjoint(ambiguous):
                raise ValueError(f"cannot identify one target directory entry for {path!r}")
    return overlaps


def recovery_path_apply_refusal(root: pathlib.Path, manifest: dict, apply_paths: set[str]) -> str:
    """A saved capture can name one target in both the patch and recovery rows."""
    try:
        paths = (row["path"] for row in unapplied_file_rows(manifest))
        overlap = min(recovery_overlaps(root, paths, apply_paths), default=None)
    except (OSError, ValueError) as exc:
        refusal = f"INTEGRATE_RECOVERY_PATH_UNVERIFIABLE: cannot check recovery-only targets ({str(exc)[:300]})."
    else:
        if overlap is None:
            return ""
        refusal = f"INTEGRATE_RECOVERY_PATH_OVERLAP: {overlap!r} names a recovery-only entry in the target."
    return (
        f"⚠️ {refusal} This call changed no target files and recorded no disposition. "
        "Inspect workspace.patch and workspace_patch.json to carry over independent changes, "
        "or explicitly reject this capture."
    )


def saved_file_paths(manifest):
    """Both file routes can hold recovery records even when the Git diff failed."""
    return [row["path"] for row in [*(manifest.get("file_output_changes") or ()), *unapplied_file_rows(manifest)]]


def left_out_rows(manifest: Any, held: Iterable[str] = (), made: Callable[[str], bool] | None = None) -> List[dict]:
    """What this capture left out by its rules, as a reader needs it named: each file with its reason, temporary files
    of one kind in one folder as one row with their number (``files``), then what no person looks for: what was made for
    the moment, and what tools leave behind (their own folders, system files), one row for each kind, named by its place
    or, found in several, by its pattern. From the reasons the capture recorded, whichever version wrote them: nothing
    is decided again. ``held``: files that came as their own results. ``made``: for a person's card, which files are this
    task's; the last group is left out of it."""
    held, kinds = set(held), {}
    for key in ("sensitive_blocked", "untracked_excluded", "tracked_excluded"):
        for item in (manifest or {}).get(key) or ():
            path, reason = (item.get("path"), item.get("reason") or "") if isinstance(item, dict) else (item, "")
            if (not path or path in held or reason == NAMED_EVIDENCE_EXCLUSION
                    or isinstance(item, dict) and "unapplied_postimage" in item):
                continue
            store = next((reason[len(prefix):] for prefix in (_TOP_LEVEL_STORE, _NESTED_STORE)
                          if reason.startswith(prefix)), "")
            name, kind, place = path.rsplit("/", 1)[-1], path, path
            aside = bool(store) or reason in (SCRATCH_EXCLUSION, WAL_INDEX_EXCLUSION)
            if store:
                at = f"/{path}".find(f"/{store}/")
                kind, reason = f"**/{store}/", "env/cache directory"
                place = path if at < 0 else path[:at + len(store)] + "/"
            elif reason.startswith(_JUNK):
                reason = "junk artifact"
                if name in _JUNK_NAMES:
                    kind, aside = f"**/{name}", True
                elif name.endswith(_JUNK_SUFFIXES):
                    kind = f"{path[:-len(name)]}*{pathlib.PurePosixPath(name).suffix or name}"
            if made and (aside or not made(path)):
                continue
            row = kinds.setdefault(kind, {"places": set(), "files": 0, "reason": reason, "aside": aside})
            row["places"].add(place)
            row["files"] += 1
    return [{"path": next(iter(row["places"])) if len(row["places"]) == 1 else kind, "reason": row["reason"],
             **({"files": row["files"]} if row["files"] > 1 else {})}
            for kind, row in sorted(kinds.items(), key=lambda item: item[1]["aside"])]


def left_out_line(result: dict) -> str:
    """The files of this task that its result does not hold, in the words of the card's Files row
    (``web/modules/result_files.js::leftOutHtml``), for a reader who has a terminal and no card."""
    record = next((row for row in result.get("artifacts") or ()
                   if isinstance(row, dict) and row.get("kind") == "workspace_patch_manifest"), {})
    rows = record.get("left_out") or ()
    names = [row["path"] + (f" ({row['files']:,} files)" if row.get("files") else "") for row in rows[:8]]
    if (more := (record.get("left_out_total") or len(rows)) - len(names)) > 0:
        names.append(f"… {more:,} more")
    return f"Not included in the result: {', '.join(names)}" if names else ""


def head_moved(baseline: str, current: str) -> dict:
    """What a reader of a private copy's result is told when HEAD there left the baseline the patch is measured from."""
    return {"baseline": baseline, "current": current,
            "note": "HEAD moved inside this private copy despite instructions; the patch compares the final files with "
                    "the starting commit and may include merged work"}


def format_patch_exclusions(manifest: Any, carried=None, outcome: str = "retained", unstaged=()) -> str:
    """Disclose exclusions alongside the verified file results and this call's effects.

    New evidence belongs to its own retention owner. A policy exclusion without a
    verified file result still needs recovery advice, even after a successful apply.
    """
    manifest = manifest or {}
    verified = manifest.get("file_results_carried", ()) if carried is None else carried
    held = {str(row["path"] if isinstance(row, dict) else row) for row in verified}
    reasons, unapplied, evidence, excluded = {}, [], 0, left_out_rows(manifest, held)
    for key in ("sensitive_blocked", "untracked_excluded", "tracked_excluded"):
        for item in manifest.get(key) or ():
            path, reason = (item.get("path"), item.get("reason")) if isinstance(item, dict) else (item, "")
            if isinstance(item, dict) and "unapplied_postimage" in item:
                side = item["unapplied_postimage"]
                where = ("deleted in the copy" if side is None else "see its record in workspace_patch.json")
                if isinstance(side, dict) and side.get("name"):
                    where = f"recovery artifact {side['name']} beside workspace_patch.json"
                unapplied.append(f"{path!r} ({reason}; {where})")
            elif path and reason == NAMED_EVIDENCE_EXCLUSION:
                evidence += 1
            elif path in held:
                reasons[path] = f"{path} ({reason})" if reason else path

    def listed(names):
        suffix = f" and {len(names) - 8} more (see workspace_patch.json)" if len(names) > 8 else ""
        return "; ".join(names[:8]) + suffix

    lines = [f"⚠️ {manifest['head_moved']['note']}."] if manifest.get("head_moved") else []
    if excluded:  # every one, however many: a list cut by count once hid the one file that mattered
        names = [f"{row['path']} ({row['files']} files: {row['reason']})" if "files" in row else
                 f"{row['path']} ({row['reason']})" if row["reason"] else row["path"] for row in excluded]
        lines.append(f"⚠️ {sum(row.get('files', 1) for row in excluded)} file(s) EXCLUDED from this patch by capture "
                     f"policy: {'; '.join(names)}. "
                     "If one is a deliverable, recover it from the child workspace or reproduce it.")
    if unapplied:
        lines.append(f"{len(unapplied)} path(s) left out of apply: {'; '.join(unapplied)}.")
    if held:
        action = {"retained": "retained; this call applied and staged none",
                  "applied": "delivered and staged except where marked",
                  "reverted": "rolled back with the rest of the attempted transfer",
                  "incomplete": "with an incomplete transfer; inspect the working tree and index"}[outcome]
        labels = [reasons.get(path, path) + (" [unstaged]" if outcome == "applied" and path in unstaged else "")
                  for path in sorted(held)]
        lines.append(f"{len(held)} separate file result(s) {action}: {listed(labels)}.")
    if evidence:
        lines.append(f"{evidence} new file(s) under the copy's named evidence folder are evidence, not part of "
                     "this patch: named_evidence reports their retention.")
    if error := manifest.get("file_results_unverified"):
        lines.append(f"Separate file results could not be verified: {error}.")
    for row in manifest.get("other_artifact_faults") or ():
        name = row.get("relpath") or row.get("name") or row.get("path")
        errors = "; ".join(map(str, row.get("errors") or ()))
        lines.append(f"⚠️ Other artifact in the result bundle: {name} is {row['status']}: {errors or 'no error recorded'}.")
    return "".join("\n" + line for line in lines)
