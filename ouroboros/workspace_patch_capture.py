"""Workspace patch capture: the patch artifact, its manifest, and its git plumbing.

Owns the streamed `workspace.patch` and `workspace_patch.json` pair — patch
baseline resolution (including the unborn-HEAD empty-tree case and the acting
subagent `base_sha` binding), the bounded git process helpers the capture runs
on, the declared-scratch and untracked eligibility filtering (git's binary
verdict for a whole inventory in one process), the included untracked files'
new-file diffs (at the worktree's top every regular file's from one index diff,
byte for byte what one ``git diff --no-index`` per file printed), the moved-HEAD
tripwire for a private self worktree, and the empty manifest a failed
finalization falls back to. The static eligibility rules live in
``workspace_patch_rules``; the task-drive, child-result and artifact
finalization owners stay with ``headless``.
"""

from __future__ import annotations

import codecs
import json
import mmap
import os
import pathlib
import re
import stat
import subprocess
import tempfile
import threading
from contextlib import ExitStack
from hashlib import sha256
from datetime import datetime
from typing import Any, BinaryIO, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from ouroboros import work_domain
from ouroboros.delegate_named_evidence import _held_named_evidence as _held_named_evidence, workspace_evidence_exclusions
from ouroboros.artifact_storage import compress_in_place
from ouroboros.contracts.task_constraint import normalize_task_constraint
from ouroboros.git_observation import RawProofError, host_git_env, numstat_paths, raw_unchanged_paths
from ouroboros.headless_status import (
    ARTIFACT_STATUS_FAILED,
    ARTIFACT_STATUS_READY_NO_CHANGES,
    ARTIFACT_STATUS_READY_WITH_CHANGES,
)
from ouroboros.utils import atomic_write_json, utc_now_iso
from ouroboros.workspace_patch_rules import (
    SCRATCH_EXCLUSION,
    WAL_INDEX_EXCLUSION,
    _INCIDENTAL_LOCKFILE_REASON, _LOCKFILE_METADATA_BYTES,
    _PATCH_EXCLUDE_RULES_VERSION,
    _PATCH_MAX_UNTRACKED_FILE_BYTES,
    _incidental_lockfile_excludes,
    _patch_exclude_reason,
    _sensitive_untracked_reason,
    head_moved,
    left_out_rows,
    standing_environments,
)


# v6.52.2: the task-scoped manifest of {ABSOLUTE_path: sha256} fingerprints the agent declared via
# run_command/run_script `scratch=[...]` (ephemeral verification files). The patch capture below
# EXCLUDES a matching untracked path ONLY while its current content still matches the recorded sha
# (so a later real file at the same path is not dropped). SSOT for the name; ouroboros.artifacts
# imports this (headless is the lower-level module).
SCRATCH_MANIFEST_NAME = ".scratch_manifest.json"
_GIT_UNBORN_HEAD = "(unborn)"
_LEFT_OUT_SHOWN = 50  # skipped files one stored result row names; the manifest holds every one
_PATCH_FILE_REFERENCE_BYTES = 50 * 1024 * 1024


def build_workspace_patch(workspace_root: pathlib.Path) -> str:
    """Return a git patch for tracked changes plus untracked files."""

    with tempfile.TemporaryDirectory() as tmp:
        folder = pathlib.Path(tmp)
        _, manifest = write_workspace_patch_artifacts(pathlib.Path(workspace_root), folder, task={})
        path = folder / manifest["patch_name"]
        if manifest["status"] == ARTIFACT_STATUS_READY_WITH_CHANGES and path.is_file():
            return path.read_text(encoding="utf-8")
        return ""


def _evidence_summary(summary: Dict[str, Any]) -> Dict[str, Any]:
    """The manifest's compact row for a retained (or unretained) evidence folder."""
    return {**{key: summary[key] for key in ("status", "evidence_dir", "summary_path", "error", "retained_bytes") if key in summary},
            "files": len(summary.get("files") or []), "gaps": len(summary.get("gaps") or [])}


def _changed_since(root: pathlib.Path, started_at: Any) -> Callable[[str], bool]:
    """Whether a file of the folder changed after the task began: a person's own old ``.env`` is not its doing. Unknown
    says yes: no start on record, or a folder of another domain, where every look is a call of its own."""
    try:
        began = 0.0 if work_domain.managed() else datetime.fromisoformat(str(started_at)).timestamp()
    except ValueError:
        began = 0.0

    def changed(rel: str) -> bool:
        try:
            seen = os.lstat(root / rel)
            return max(seen.st_mtime, seen.st_ctime) >= began  # a copy can keep the date of its source
        except OSError:
            return True

    return changed if began else lambda _rel: True


def _publish_manifest(manifest: Dict[str, Any], path: pathlib.Path, root: pathlib.Path, task: Dict[str, Any]) -> Dict[str, Any]:
    """The written manifest's artifact row: successful and failed manifests both carry the measured identity of the
    bytes we publish, and for the person's card the files of this task that its result does not hold (``left_out``)."""
    from ouroboros.artifacts import stream_artifact_file

    atomic_write_json(path, manifest, trailing_newline=True)
    left_out = left_out_rows(manifest, (row.get("path") for row in manifest.get("file_output_changes") or ()),
                             made=_changed_since(root, task.get("started_at")))
    return {"kind": "workspace_patch_manifest", "name": path.name, "path": str(path),
            **stream_artifact_file(path), "workspace_root": str(root),
            **({"left_out": left_out[:_LEFT_OUT_SHOWN], "left_out_total": len(left_out)} if left_out else {})}


def write_workspace_patch_artifacts(
    workspace_root: pathlib.Path,
    artifact_dir: pathlib.Path,
    *,
    task: Dict[str, Any],
    scratch_dir: Optional[pathlib.Path] = None,
    retain_evidence_dir: Optional[pathlib.Path] = None, retained_evidence: Optional[Dict[str, Any]] = None,
    legacy_raw_projection: Optional[bool] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Stream workspace patch and manifest artifacts into ``artifact_dir``; the copy's evidence folder is held out
    (``workspace_evidence_exclusions``) and, given ``retain_evidence_dir``, retained once (``retained_evidence``: last summary)."""

    from ouroboros.artifacts import stream_artifact_file
    from ouroboros.workspace_file_outputs import _capture_file_results, changed_file_inputs, received_diff_index

    root = work_domain.settle(workspace_root)  # a work tree keeps its spelling; its Git and probes are the work's
    artifact_dir.mkdir(parents=True, exist_ok=True)
    patch_path = artifact_dir / "workspace.patch"
    manifest_path = artifact_dir / "workspace_patch.json"

    errors: List[Dict[str, Any]] = []
    diagnostics: List[Dict[str, Any]] = []
    excluded: List[Dict[str, str]] = []
    tracked_excluded: List[Dict[str, str]] = []
    sensitive: List[Dict[str, str]] = []
    included_untracked: List[str] = []
    file_output_paths: List[str] = []
    received = task.get("received_file_outputs") or {}
    acting_constraint = _acting_constraint_from_task(task)
    task_base_sha = str(acting_constraint.base_sha or "").strip() if acting_constraint else ""
    preflight_head = _preflight_head_from_task(task)
    if not task_base_sha and not preflight_head and (acting_constraint or _preflight_head_present(task)):
        manifest = _empty_patch_manifest(root, status=ARTIFACT_STATUS_FAILED, errors=[{
            "type": "workspace_base_unknown",
            "message": "The required original Git basis was not recorded; the workspace is retained without a patch.",
            "paths": sorted(received),
        }])
        manifest.update(base_provenance="unknown", note=manifest["errors"][0]["message"])
        patch_path.unlink(missing_ok=True)
        return [_publish_manifest(manifest, manifest_path, root, task)], manifest
    base_ref, base_head, base_is_empty_tree = _workspace_patch_base(
        root,
        errors,
        expected_base_sha=task_base_sha or preflight_head,
    )
    if received:
        for error in errors:
            error["paths"] = sorted(received)
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    workspace_copy = metadata.get("workspace_copy") or task.get("workspace_copy") or {}
    file_baseline = metadata.get("file_baseline") or workspace_copy.get("file_baseline") or {}
    base_entries: Dict[str, str] = {}
    base_sizes = baseline_blob_sizes(root, base_ref, errors=errors, entries=base_entries)
    source_preimages = workspace_copy.get("received_git_preimages")
    copied = file_baseline.keys() if isinstance(file_baseline, dict) else set()
    selected_files = set(received) | copied
    # Confirm binary rows too, keeping unchanged large files out of outputs without index writes.
    cmd = ["git", "diff", "--numstat", "--no-renames", "-z", "--no-ext-diff", "--no-color", base_ref, "--"]
    changed_tracked = numstat_paths(_git_bytes(cmd, root, errors=errors), cmd,
                                   lambda args: _git_bytes(args, root, errors=errors))
    # A tracked WAL index (committed beside its database, or staged in a copy) is shared memory as an
    # untracked one is: never diffed, and never named for an integration to stage over the target's own.
    untracked = _git_path_list(["git", "ls-files", "-z", "--others", "--exclude-standard"], root, errors)
    environments = standing_environments(root, [*untracked, *selected_files])
    tracked_names = set(changed_tracked)
    wal_candidates = tracked_names | (selected_files & set(untracked)) | (selected_files & base_sizes.keys())
    wal_indexes = {rel: reason for rel in sorted(wal_candidates) if (reason := _wal_index_reason(root, rel))}
    for rel, reason in wal_indexes.items():
        records = tracked_excluded if rel in tracked_names or rel in base_sizes else excluded
        records.append({"path": rel, "reason": reason})
    changed_tracked = [rel for rel in changed_tracked if rel not in wal_indexes]
    untracked = [rel for rel in untracked if rel not in selected_files]
    scratch = _declared_scratch(scratch_dir or artifact_dir, root)
    held, named_evidence = workspace_evidence_exclusions(
        root, metadata.get("host_evidence"), set(untracked + changed_tracked),
        base_sizes.keys() | selected_files, retain_evidence_dir, retained_evidence)
    excluded.extend(held[rel] for rel in untracked if rel in held)
    held_tracked = sorted(held.keys() - set(untracked))
    tracked_excluded.extend(held[rel] for rel in held_tracked)
    file_input_paths, received_preimages, git_received = [], {}, set()
    if not errors:
        try:
            if source_preimages is not None and not isinstance(source_preimages, dict):
                raise ValueError("received Git preimages are not a path map")
            eligible = selected_files - wal_indexes.keys() - held.keys()
            if source_preimages is not None:
                # A literal backslash goes through the recovery-only file route, never a Git return.
                git_received = {p for p in (eligible & base_sizes.keys()) - copied - source_preimages.keys() if "\\" not in p}
            selected_files.difference_update(git_received)
            eligible_copies = ({p: file_baseline[p] for p in copied & eligible}
                               if isinstance(file_baseline, dict) else file_baseline)
            file_input_paths = changed_file_inputs(root, eligible_copies, base_ref=base_ref,
                                                   received=(set(received) & eligible) - git_received,
                                                   received_preimages=received_preimages,
                                                   source_preimages=source_preimages, base_paths=base_sizes)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            errors.append({"type": "file_capture_failed", "message": f"{type(exc).__name__}: {exc}",
                           "paths": sorted(selected_files | git_received)})
    unchanged: set[str] = set()
    if not errors and not legacy_raw_projection:
        try:
            unchanged = raw_unchanged_paths(
                lambda *args, stdin=b"": work_domain.run(["git", *args], cwd=str(root), env=host_git_env(),
                                                        capture_output=True, check=True, input=stdin, timeout=30).stdout,
                lambda rel: work_domain.lstat(root / rel), base_ref,
                set(changed_tracked) - held.keys() - selected_files, base_sizes=base_sizes)
        except RawProofError as exc:
            errors.append({"type": "raw_proof_failed", "message": str(exc), "paths": exc.paths})
    changed_tracked = [rel for rel in changed_tracked if rel not in held and rel not in unchanged]
    untracked = [rel for rel in untracked if rel not in held]
    # Batch git's binary verdicts, preserving per-file policy order without one process per path.
    # Empty files may need a second batch for their attribute verdict (#1241).
    binary_verdicts = untracked_binary_verdicts(
        root, binary_verdict_candidates(root, untracked, environments), warnings=diagnostics)
    for rel in untracked:
        if _is_declared_scratch(root, rel, *scratch):
            excluded.append({"path": rel, "reason": SCRATCH_EXCLUSION})
            continue
        reason = untracked_capture_veto_reason(
            root, rel, file_outputs=file_output_paths, warnings=diagnostics, binary_verdicts=binary_verdicts,
            environments=environments)
        if reason:
            records = sensitive if _sensitive_untracked_reason(rel) else excluded
            records.append({"path": rel, "reason": reason})
        else:
            included_untracked.append(rel)
    captured_inputs: List[str] = []
    for rel in sorted(set(file_input_paths) | git_received):
        if rel not in base_sizes and (reason := _patch_exclude_reason(rel, environments)):
            excluded.append({"path": rel, "reason": reason})
        elif reason := _sensitive_untracked_reason(rel) or pem_capture_refusal(root, rel, warnings=diagnostics):
            sensitive.append({"path": rel, "reason": reason})
            git_received.discard(rel)
            selected_files.add(rel)
        elif rel not in git_received:
            captured_inputs.append(rel)
            if work_domain.kind(root / rel) == "file":
                file_output_paths.append(rel)
    def pnpm_lock_sources(rel: str) -> Iterable[bytes]:
        kind = work_domain.kind(root / rel)
        if kind == "file":
            yield work_domain.read_bytes(root / rel, limit=_LOCKFILE_METADATA_BYTES + 1)
        elif kind != "missing" or rel not in base_sizes:
            raise ValueError("current lockfile is unavailable")
        if rel in base_sizes:  # An importer may have been removed in this change.
            if base_sizes[rel] > _LOCKFILE_METADATA_BYTES:
                raise ValueError(f"baseline lockfile exceeds the {_LOCKFILE_METADATA_BYTES}-byte metadata limit")
            original = _git_bytes(["git", "cat-file", "blob", f"{base_ref}:{rel}"], root)
            if len(original) != base_sizes[rel]:
                raise ValueError("could not read the baseline lockfile")
            yield original

    captured_packages = [rel for rel in captured_inputs if pathlib.PurePosixPath(rel).name == "package.json"]
    incidental_lock_excludes = _incidental_lockfile_excludes(
        [*changed_tracked, *included_untracked, *captured_packages],
        pnpm_lock_sources=pnpm_lock_sources, diagnostics=diagnostics)
    excluded.extend({"path": rel, "reason": _INCIDENTAL_LOCKFILE_REASON}
                    for rel in included_untracked if rel in incidental_lock_excludes)
    included_untracked = [rel for rel in included_untracked if rel not in incidental_lock_excludes]
    # One sensitive untracked name cannot suppress unrelated product changes (#447).

    # Large generated data rides a file artifact, never a giant binary Git patch.
    large_tracked = []
    for rel in changed_tracked:
        if rel in selected_files:
            continue
        path = root / rel
        present = (what := work_domain.kind(path)) == "file"  # its own metadata (a work path: confined), unfollowed
        size = work_domain.lstat(path).st_size if present else 0
        if max(size, base_sizes.get(rel, 0)) > _PATCH_FILE_REFERENCE_BYTES:
            large_tracked.append(rel)
            if present:
                file_output_paths.append(rel)
            tracked_excluded.append({"path": rel, "reason": "captured as file-reference artifact",
                                     "size": size, "base_size": base_sizes.get(rel, 0),
                                     "deleted": what == "missing",
                                     "symlink": what == "link",
                                     "link_target": work_domain.readlink(path) if what == "link" else ""})
    file_outputs, retained_files, file_changes = _capture_file_results(
        root, base_ref, artifact_dir, file_baseline, file_output_paths, large_tracked, captured_inputs,
        excluded, tracked_excluded, errors, tracked=changed_tracked,
        received_preimages=received_preimages, source_preimages=source_preimages)
    recovery = _recovery_patch_paths(root, tracked_names, included_untracked, excluded, tracked_excluded,
                                     errors, legacy=legacy_raw_projection)
    included_untracked = [rel for rel in included_untracked if rel not in recovery]
    total_size, diffstat = 0, ""
    tracked_lock_excludes = set(changed_tracked) & incidental_lock_excludes
    # Batch native received lockfile omissions through the private index, not argv.
    received_locks = ((tracked_lock_excludes & set(received)) - recovery
                      if source_preimages is not None and not legacy_raw_projection else set())
    with patch_path.open("wb") as fh, ExitStack() as scratch_index:
        diff_base, env = base_ref, None
        omit = (selected_files.intersection(changed_tracked) - recovery) | received_locks
        restore = git_received - set(large_tracked) - recovery - omit
        if not errors and (omit or restore or unchanged):
            try:
                diff_base, env = received_diff_index(scratch_index, root, base_ref, restore=restore,
                                                    omit=omit, unchanged=unchanged)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                errors.append({"type": "raw_capture_index_failed", "message": str(exc),
                               "paths": sorted(omit | restore | unchanged)})
        if not errors:
            exclusions = sorted((tracked_lock_excludes - received_locks) | set(large_tracked) | wal_indexes.keys()
                                | set(held_tracked) | (recovery & tracked_names))
            tracked_pathspec = ["--", ".", *(f":(exclude,literal){rel}" for rel in exclusions)] if exclusions else ["--"]
            tracked_excluded.extend({"path": rel, "reason": _INCIDENTAL_LOCKFILE_REASON} for rel in sorted(tracked_lock_excludes))
            scope = ["--no-ext-diff", "--no-textconv", "--no-color", diff_base, *tracked_pathspec]
            diffstat = _git_stdout(["git", "-c", "core.quotePath=false", "diff", "--stat", *scope], root, errors=errors, env=env)
            total_size += _append_git_output(["git", "diff", "--binary", *scope], root, fh, allow_rc={0},
                                             errors=errors, diagnostics=diagnostics, env=env)
            total_size, unprinted = _append_untracked_patches(root, included_untracked, fh, total_size, errors=errors,
                                                              diagnostics=diagnostics)
            excluded.extend({"path": rel, "reason": _unprinted_reason(root, rel)} for rel in unprinted)
            included_untracked = [rel for rel in included_untracked if rel not in unprinted]
    head_errors: List[Dict[str, Any]] = []
    current_head = _git_stdout(["git", "rev-parse", "--verify", "HEAD"], root, allow_rc={0}, errors=head_errors).strip()
    # Only isolated copies keep HEAD on the line of their provisioned baseline: the patch, measured from it, then holds
    # what was committed on top, disclosed. Shared external/genesis trees may receive legitimate parent commits;
    # integration verifies their postimages instead of calling that drift.
    moved: Dict[str, Any] = {}
    if (task_base_sha and acting_constraint is not None
            and acting_constraint.surface == "self_worktree" and current_head != base_head):
        if _descends_from(root, base_head, current_head, head_errors):
            moved = {"head_moved": head_moved(base_head, current_head)}
        else:
            errors.extend(head_errors)
            errors.append({
                "type": "workspace_head_changed" if current_head else "workspace_head_unverified",
                "message": ("workspace HEAD left the recorded baseline during task execution; patch artifact is invalid"
                            if current_head else "workspace HEAD could not be verified at artifact finalization"),
                "expected_head": base_head, "current_head": current_head,
            })
    if errors:
        total_size, digest = 0, ""
        status = ARTIFACT_STATUS_FAILED
    elif total_size > 0 or file_changes:
        status = ARTIFACT_STATUS_READY_WITH_CHANGES
    else:
        status = ARTIFACT_STATUS_READY_NO_CHANGES
    if not total_size:
        try:
            patch_path.unlink()
        except OSError:
            pass
        digest = ""
    else:
        compress_in_place(patch_path)
        measured = stream_artifact_file(patch_path)
        total_size, digest = measured["size"], measured["sha256"]
    manifest = {
        "schema_version": 1,
        "created_at": utc_now_iso(),
        "status": status,
        "workspace_root": str(root),
        **({"workspace_copy": workspace_copy} if workspace_copy else {}),
        "patch_name": "workspace.patch",
        "manifest_name": "workspace_patch.json",
        "base_provenance": ("task_constraint" if task_base_sha else "admission_head" if preflight_head
                            else "empty_tree" if base_is_empty_tree else "capture_head"),
        "base_explanation": ("Current workspace at capture time relative to the recorded base; may include branch differences and later unrelated changes. It does not attribute authorship."
                             if task_base_sha or preflight_head else
                             "Current workspace comparison at capture time; no original admission basis was recorded. It may include later unrelated changes and does not attribute authorship."),
        "comparison_note": "No auxiliary comparison target was selected. Use vcs_read(action=diff, base=..., head=...) for two trees, or base only for the current worktree.",
        "current_branch": _git_stdout(["git", "symbolic-ref", "--quiet", "--short", "HEAD"], root, allow_rc={0, 1}, errors=diagnostics).strip(),
        "tracking_upstream": _git_stdout(["git", "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}"], root, allow_rc={0, 128}, errors=diagnostics).strip(),
        "base_ref": base_ref,
        "base_head": base_head,
        "base_is_empty_tree": base_is_empty_tree,
        **({"baseline_entries": _captured_base(base_entries, file_changes, changed_tracked, included_untracked, git_received)} if workspace_copy else {}),
        "current_head": current_head or (_GIT_UNBORN_HEAD if base_is_empty_tree else ""),
        **moved,
        "patch_size": total_size,
        "sha256": digest,
        "diffstat": diffstat,
        "counts": {
            "tracked_changed": len(changed_tracked),
            "tracked_excluded": len(tracked_excluded),
            "untracked_included": len(included_untracked),
            "untracked_excluded": len(excluded),
            "sensitive_blocked": len(sensitive),
        },
        "file_outputs": file_outputs,
        "file_output_changes": file_changes,
        "tracked_changed": changed_tracked,
        "tracked_excluded": tracked_excluded,
        "untracked_included": included_untracked,
        "untracked_excluded": excluded,
        "sensitive_blocked": sensitive,
        "exclude_rules_version": _PATCH_EXCLUDE_RULES_VERSION,
        **({"raw_capture_version": 1} if legacy_raw_projection is False else {}),
        "diagnostics": diagnostics,
        "errors": errors,
        # Where this capture retained the evidence folder, or why not; absent when a run owns it or nothing is new.
        **({"named_evidence": _evidence_summary(named_evidence)} if named_evidence is not None else {}),
    }
    artifacts = [_publish_manifest(manifest, manifest_path, root, task)]
    if total_size:  # Failure and file-only results have no text patch.
        artifacts.insert(0, {"kind": "workspace_patch", "name": patch_path.name, "path": str(patch_path),
                             "size": total_size, "sha256": digest, "workspace_root": str(root)})
    return [*artifacts, *file_outputs, *retained_files], manifest


def _descends_from(root: pathlib.Path, base: str, head: str, errors: List[Dict[str, Any]]) -> bool:
    """Whether HEAD was read and holds BASE in its history (then the two's merge base is BASE itself)."""
    return bool(head) and _git_stdout(["git", "merge-base", base, head], root, allow_rc={0, 1}, errors=errors).strip() == base


def _recovery_patch_paths(root, tracked, untracked, excluded, tracked_excluded, errors, *, legacy):
    """Keep recovery-only entries out of the Git projection, not out of the record."""
    from ouroboros.workspace_patch_rules import unapplied_file_rows

    recovery = {row["path"] for row in unapplied_file_rows({
        "untracked_excluded": excluded, "tracked_excluded": tracked_excluded,
    })}
    if not recovery or errors or legacy:  # Exact replay does not reclassify a saved patch.
        return recovery

    from ouroboros.workspace_patch_rules import recovery_overlaps

    try:
        candidates = tracked.difference(row["path"] for row in tracked_excluded).union(untracked)
        aliases = recovery_overlaps(root, recovery, candidates) - recovery
    except (OSError, ValueError) as exc:
        errors.append({"type": "recovery_path_unverifiable", "paths": sorted(recovery),
                       "message": f"Could not verify recovery-only entries: {exc}"})
        return recovery

    for rel in sorted(aliases):
        (tracked_excluded if rel in tracked else excluded).append({
            "path": rel, "reason": "same workspace entry as a recovery-only path",
        })
    return recovery | aliases


def _declared_scratch(artifact_dir: pathlib.Path, root: pathlib.Path) -> Tuple[Dict[str, str], Dict[str, str]]:
    """The declared scratch of ``artifact_dir``'s manifest as ``({rel: sha256}, {normcased abs: sha256})``.

    The manifest stores {abs_path: sha256}; a file is excluded ONLY while its CURRENT content
    still matches the recorded scratch sha — so a LATER real file written to the same path
    (different content) is NOT dropped. Empty/absent/mismatched => included (no regression).
    """
    by_rel: Dict[str, str] = {}
    by_abs: Dict[str, str] = {}
    try:
        scratch_map = json.loads((artifact_dir / SCRATCH_MANIFEST_NAME).read_text(encoding="utf-8")).get("scratch")
        if isinstance(scratch_map, dict):
            for raw_abs, sha in scratch_map.items():
                try:
                    resolved = pathlib.Path(str(raw_abs)).resolve(strict=False)
                    by_abs[os.path.normcase(str(resolved))] = str(sha)
                    by_rel[resolved.relative_to(root).as_posix()] = str(sha)
                except Exception:
                    continue
    except Exception:
        return {}, {}
    return by_rel, by_abs


def _is_declared_scratch(root: pathlib.Path, rel: str, by_rel: Dict[str, str], by_abs: Dict[str, str]) -> bool:
    """Whether untracked ``rel`` is declared scratch whose current content still has its recorded sha."""
    want_sha = by_rel.get(rel)
    if not want_sha and by_abs:  # resolved only to match a declared scratch path
        try:
            want_sha = by_abs.get(os.path.normcase(str(work_domain.settle(root / rel))))
        except (OSError, RuntimeError):  # a link that cannot be resolved (a loop) is no scratch file
            want_sha = None
    if not want_sha:
        return False
    try:
        return sha256(work_domain.read_bytes(root / rel)).hexdigest() == want_sha
    except OSError:
        return False


def _git_stdout(cmd: Sequence[str], cwd: pathlib.Path, **options: Any) -> str:
    """Text projection of ``_git_bytes`` (same environment, rc and error handling)."""
    return _git_bytes(cmd, cwd, **options).decode("utf-8", errors="replace")


def _workspace_patch_base(
    root: pathlib.Path,
    errors: List[Dict[str, Any]],
    *,
    expected_base_sha: str = "",
) -> Tuple[str, str, bool]:
    """Return the git tree-ish used as the patch baseline.

    A freshly initialized external workspace is a valid git worktree even when
    it has no commits. In that state ``git diff HEAD`` fails, so patch capture
    compares against Git's canonical empty tree instead of forcing adapters to
    create a synthetic target commit in the user's workspace.
    """

    if expected_base_sha:
        if expected_base_sha == _GIT_UNBORN_HEAD:
            empty_tree = _git_empty_tree_oid(root, errors)
            if empty_tree:
                return empty_tree, _GIT_UNBORN_HEAD, True
            return "HEAD", _GIT_UNBORN_HEAD, False
        if not _looks_like_git_oid(expected_base_sha):
            errors.append({
                "type": "workspace_base_sha_invalid",
                "message": "acting subagent base_sha is not a git object id; refusing to build patch artifact",
                "base_sha": expected_base_sha,
            })
            return "HEAD", expected_base_sha, False
        verify_errors: List[Dict[str, Any]] = []
        resolved = _git_stdout(
            ["git", "rev-parse", "--verify", f"{expected_base_sha}^{{commit}}"],
            root,
            allow_rc={0},
            errors=verify_errors,
        ).strip()
        if not resolved:
            errors.extend(verify_errors)
            errors.append({
                "type": "workspace_base_sha_missing",
                "message": "acting subagent base_sha is not available in workspace git history",
                "base_sha": expected_base_sha,
            })
            return expected_base_sha, expected_base_sha, False
        return resolved, resolved, False

    from ouroboros.workspace_preflight import git_head_basis

    head, state = git_head_basis(root)
    if state == "known":
        return head, head, False
    if state == "unborn":
        empty_tree = _git_empty_tree_oid(root, errors)
        if empty_tree:
            return empty_tree, _GIT_UNBORN_HEAD, True
    errors.append({"type": "git_invalid_head", "message": "HEAD could not be verified; unborn state is unproven"})
    return "HEAD", "", False


def _git_empty_tree_oid(root: pathlib.Path, errors: List[Dict[str, Any]]) -> str:
    try:
        result = work_domain.run(
            ["git", "hash-object", "-t", "tree", "--stdin"],
            cwd=str(root),
            input="",
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception as exc:
        errors.append({"type": "git_exception", "command": ["git", "hash-object", "-t", "tree", "--stdin"], "message": f"{type(exc).__name__}: {exc}"})
        return ""
    if result.returncode != 0:
        errors.append({
            "type": "git_error",
            "command": ["git", "hash-object", "-t", "tree", "--stdin"],
            "returncode": result.returncode,
            "stderr": (result.stderr or "")[-2000:],
        })
        return ""
    return (result.stdout or "").strip()


def _captured_base(entries: Dict[str, str], file_changes: List[Dict[str, Any]], *captured: Iterable[str]) -> Dict[str, str]:
    """What the base held at each captured path; one missing here was absent there. An apply proves drift by it once
    the copy is retired and Git collected a base only the copy's branch held."""
    paths = {row["path"] for row in file_changes}.union(*captured)
    return {rel: entries[rel] for rel in sorted(entries.keys() & paths)}


def baseline_blob_sizes(root: pathlib.Path, base_ref: str, *, errors: List[Dict[str, Any]],
                        entries: Optional[Dict[str, str]] = None) -> Dict[str, int]:
    """The recorded baseline's blobs (symlink entries included), shared by capture and retention; ``entries`` receives
    ``<mode> <object>`` of every path in the same listing, a submodule's too."""
    sizes: Dict[str, int] = {}
    for row in _git_bytes(["git", "ls-tree", "-r", "-l", "-z", base_ref, "--"], root, errors=errors).split(b"\0"):
        header, separator, raw_path = row.partition(b"\t")
        fields = header.split()
        if separator and len(fields) == 4 and fields[3].isdigit():
            sizes[raw_path.decode("utf-8", errors="replace")] = int(fields[3])
        if separator and entries is not None:
            entries[raw_path.decode("utf-8", "surrogateescape")] = f"{fields[0].decode('ascii')} {fields[2].decode('ascii')}"
    return sizes


def _looks_like_git_oid(value: str) -> bool:
    text = str(value or "").strip()
    return 7 <= len(text) <= 64 and all(ch in "0123456789abcdefABCDEF" for ch in text)


def _git_path_list(cmd: Sequence[str], root: pathlib.Path, errors: Optional[List[Dict[str, Any]]] = None) -> List[str]:
    output = _git_bytes(cmd, root, errors=errors)
    return [part.decode("utf-8", errors="replace") for part in output.split(b"\0") if part]


def _git_bytes(
    cmd: Sequence[str],
    cwd: pathlib.Path,
    *,
    allow_rc: Iterable[int] = (0,),
    errors: Optional[List[Dict[str, Any]]] = None,
    env: Optional[Dict[str, str]] = None, data: Optional[bytes] = None, timeout: float = 30,
) -> bytes:
    """``cmd``'s standard output; ``env`` adds variables to the host Git environment, ``data`` is its input."""
    try:
        result = work_domain.run(list(cmd), cwd=str(cwd), capture_output=True, timeout=timeout,
                                 env=host_git_env({**os.environ, **env} if env else None), input=data)
    except subprocess.TimeoutExpired:
        if errors is not None:
            errors.append({"type": "git_timeout", "command": list(cmd), "message": "git command timed out"})
        return b""
    except Exception as exc:
        if errors is not None:
            errors.append({"type": "git_exception", "command": list(cmd), "message": f"{type(exc).__name__}: {exc}"})
        return b""
    if result.returncode not in set(allow_rc):
        if errors is not None:
            errors.append({
                "type": "git_error",
                "command": list(cmd),
                "returncode": result.returncode,
                "stderr": (result.stderr or b"").decode("utf-8", errors="replace")[-2000:],
            })
        return b""
    return result.stdout or b""


def _append_git_output(
    cmd: Sequence[str],
    cwd: pathlib.Path,
    fh: BinaryIO,
    *,
    allow_rc: set[int],
    errors: List[Dict[str, Any]],
    diagnostics: List[Dict[str, Any]],
    env: Optional[Dict[str, str]] = None, timeout: float = 30,
) -> int:
    if work_domain.is_work(cwd):  # the same command, run as the work domain
        return _append_work_git_output(cmd, cwd, fh, allow_rc=allow_rc, errors=errors, diagnostics=diagnostics,
                                       env=env, timeout=timeout)
    written_box = {"value": 0}
    read_errors: List[str] = []
    try:
        with tempfile.TemporaryFile() as stderr_fh:
            proc = subprocess.Popen(
                list(cmd),
                cwd=str(cwd),
                stdout=subprocess.PIPE,
                stderr=stderr_fh,
                env=host_git_env({**os.environ, **env} if env else None),
            )
            assert proc.stdout is not None

            def _reader() -> None:
                try:
                    while True:
                        chunk = proc.stdout.read(1024 * 128)
                        if not chunk:
                            break
                        fh.write(chunk)
                        written_box["value"] += len(chunk)
                except Exception as exc:
                    read_errors.append(f"{type(exc).__name__}: {exc}")

            reader = threading.Thread(target=_reader, name="workspace-patch-git-stdout", daemon=True)
            reader.start()
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=5)
                except Exception:
                    pass
                reader.join(timeout=5)
                if reader.is_alive():
                    errors.append({"type": "git_timeout", "command": list(cmd), "message": "git stdout reader timed out"})
                errors.append({"type": "git_timeout", "command": list(cmd), "message": "git command timed out"})
                return int(written_box["value"])
            reader.join(timeout=5)
            if reader.is_alive():
                errors.append({"type": "git_timeout", "command": list(cmd), "message": "git stdout reader timed out"})
            for read_error in read_errors:
                errors.append({"type": "git_exception", "command": list(cmd), "message": read_error})
            stderr_fh.seek(0)
            stderr = stderr_fh.read() or b""
    except subprocess.TimeoutExpired:
        try:
            proc.kill()  # type: ignore[possibly-undefined]
        except Exception:
            pass
        errors.append({"type": "git_timeout", "command": list(cmd), "message": "git command timed out"})
        return int(written_box["value"])
    except Exception as exc:
        errors.append({"type": "git_exception", "command": list(cmd), "message": f"{type(exc).__name__}: {exc}"})
        return int(written_box["value"])
    if proc.returncode not in allow_rc:
        errors.append({
            "type": "git_error",
            "command": list(cmd),
            "returncode": proc.returncode,
            "stderr": stderr.decode("utf-8", errors="replace")[-2000:],
        })
    written = int(written_box["value"])
    diagnostics.append({"command": list(cmd), "returncode": proc.returncode, "bytes": written})
    return written


def _append_work_git_output(cmd: Sequence[str], cwd: pathlib.Path, fh: BinaryIO, *, allow_rc: set[int],
                            errors: List[Dict[str, Any]], diagnostics: List[Dict[str, Any]],
                            env: Optional[Dict[str, str]] = None, timeout: float = 30) -> int:
    """``_append_git_output`` for a work tree: the command runs as the work domain, its output appended once it ended."""
    try:
        done, written = work_domain.run_into(fh, list(cmd), cwd=str(cwd), stderr=subprocess.PIPE,
                                             env=host_git_env({**os.environ, **env} if env else None), timeout=timeout)
    except subprocess.TimeoutExpired:
        errors.append({"type": "git_timeout", "command": list(cmd), "message": "git command timed out"})
        return 0
    except Exception as exc:
        errors.append({"type": "git_exception", "command": list(cmd), "message": f"{type(exc).__name__}: {exc}"})
        return 0
    if done.returncode not in allow_rc:
        errors.append({"type": "git_error", "command": list(cmd), "returncode": done.returncode,
                       "stderr": (done.stderr or b"").decode("utf-8", errors="replace")[-2000:]})
    diagnostics.append({"command": list(cmd), "returncode": done.returncode, "bytes": written})
    return written


def _write_patch_separator(fh: BinaryIO) -> int:
    data = b"\n"
    fh.write(data)
    return len(data)


# The per-path command's diff options; the one batched diff keeps them (``_new_file_spans``).
_NEW_FILE_DIFF = ("--binary", "--no-ext-diff", "--no-textconv", "--no-color")


def _unprinted_reason(root: pathlib.Path, rel: str) -> str:
    """Why a new entry that no rule keeps out is not in the patch all the same."""
    try:
        what = work_domain.kind(root / rel)
    except OSError:
        what = ""
    return {"dir": "a folder with a Git repository of its own: no patch carries it",
            "link": "a link to a folder: this patch does not carry it"}.get(what, "gone or unreadable when the patch was made")


def _append_untracked_patches(root: pathlib.Path, rels: Sequence[str], fh: BinaryIO, total: int, *,
                              errors: List[Dict[str, Any]], diagnostics: List[Dict[str, Any]]) -> Tuple[int, List[str]]:
    """Append each untracked path's new-file diff in ``rels`` order, a separator before each once anything precedes
    it: the bytes ``git diff --no-index -- <null> <path>`` prints path by path. One index diff prints the regular
    files where it can (``_new_file_spans``); a path it did not print as a new file (a link, a folder such as an
    untracked nested repository, a path gone since the listing, or every path where the batch cannot run) keeps that
    per-path command, whose meaning there an index diff does not share: it follows a link to a folder and compares
    ``<folder>/null``, and prints nothing for a path it cannot open. The batch's bytes wait beside the patch, on its
    volume. Returns the running total and the paths nothing was printed for, which the patch does not hold; after a
    recorded error nothing more is written (the capture publishes none)."""
    unprinted: List[str] = []
    regular = [rel for rel in rels if _regular_file(root / rel)]
    name = getattr(fh, "name", None)
    with tempfile.TemporaryFile(dir=os.path.dirname(name) if isinstance(name, str) and os.path.isabs(name) else None) as batch:
        spans = _new_file_spans(root, regular, batch, diagnostics=diagnostics) if regular and not errors else {}
        for rel in rels:
            if errors:
                break
            if total:
                total += _write_patch_separator(fh)
            if rel in spans:
                total += _copy_span(batch, fh, *spans[rel])
            else:
                printed = _append_git_output(["git", "diff", "--no-index", *_NEW_FILE_DIFF, "--", os.devnull, rel], root,
                                             fh, allow_rc={0, 1}, errors=errors, diagnostics=diagnostics)
                total += printed
                if not printed:
                    unprinted.append(rel)
    return total, unprinted


def _regular_file(path: pathlib.Path) -> bool:
    try:
        return stat.S_ISREG(work_domain.lstat(path).st_mode)
    except OSError:
        return False


def _new_file_spans(root: pathlib.Path, rels: Sequence[str], out: BinaryIO, *,
                    diagnostics: List[Dict[str, Any]]) -> Dict[str, Tuple[int, int]]:
    """One ``git diff`` printing the regular files ``rels`` as new files into ``out``: each one's segment as
    ``(offset, size)``, byte for byte what the per-path command prints at the worktree's top. They are intent-to-add
    entries of a private index (``add -N`` reads no content; it writes at most the empty blob into the repository's
    store); ``core.filemode=true`` reads an executable's mode from the disk as the per-path command does; sparse rules
    and a split index stay off the private index at both steps (Git crashes reading it as a sparse one); the name
    prefixes are the per-path command's, read from its own header for a stdin input (``diff.mnemonicPrefix`` prints
    ``1/``/``2/`` there, ``i/``/``w/`` in an index diff). Only at the top: below it the per-path command reads
    attributes and abbreviates object names differently by Git version (2.53 as if the workspace were the top), so no
    batch matches it there. One file differs on purpose: a file named ``-``, which the per-path command read from its
    standard input and the batch prints as the file. Whatever keeps the batch from running or from matching (below the top, a managed domain naming no
    staging root, a Git before 2.26, a file gone before ``add -N``, a failed diff, a header naming a path it was not
    given, prefixes it cannot tell apart) leaves every path to the per-path command with an advisory note."""
    def unavailable(detail: str) -> Dict[str, Tuple[int, int]]:
        out.seek(0)
        out.truncate()
        diagnostics.append({"reason": "untracked_patch_batch_unavailable", "advisory": True, "detail": detail[:300]})
        return {}

    setup: List[Dict[str, Any]] = []
    if _git_bytes(["git", "rev-parse", "--show-prefix"], root, errors=setup).strip() or setup:
        return unavailable(json.dumps(setup[:1]) if setup else "the workspace is a folder below its worktree's top")
    prefixes = _diff_prefixes(_git_bytes(["git", "diff", "--no-index", *_NEW_FILE_DIFF, "--", os.devnull, "-"], root,
                                         allow_rc={0, 1}, errors=setup, data=b"\n"))
    if setup or not prefixes:
        return unavailable(json.dumps(setup[:1] or [{"prefixes": False}]))
    try:
        folder = work_domain.private_dir(root, "ouroboros-untracked-patch-")
    except (OSError, ValueError) as exc:
        return unavailable(f"{type(exc).__name__}: {exc}")
    try:
        env = {"GIT_INDEX_FILE": str(folder / "index"), "GIT_LITERAL_PATHSPECS": "1"}
        bound = 30.0 * len(rels)  # the 30 s each per-path command had, for the one call that replaces them
        private = ("-c", "core.filemode=true", "-c", "core.sparseCheckout=false", "-c", "core.splitIndex=false")
        _git_bytes(["git", *private, "add", "-f", "-N", "--pathspec-from-file=-", "--pathspec-file-nul"], root,
                   errors=setup, env=env, timeout=bound,
                   data=b"".join(rel.encode("utf-8", "surrogateescape") + b"\0" for rel in rels))
        if setup:
            return unavailable(json.dumps(setup[:1]))
        source, target = (os.fsdecode(prefix) for prefix in prefixes)
        failed: List[Dict[str, Any]] = []
        _append_git_output(["git", *private, "diff", "--ita-invisible-in-index", "--no-renames", f"--src-prefix={source}",
                            f"--dst-prefix={target}", *_NEW_FILE_DIFF], root, out, allow_rc={0}, errors=failed,
                           diagnostics=diagnostics, env=env, timeout=bound)
        if failed:
            return unavailable(json.dumps(failed[:1]))
        spans = _segment_spans(out, {rel.encode("utf-8", "surrogateescape"): rel for rel in rels}, prefixes)
        return spans if spans is not None else unavailable("a batched diff header named a path it was not given")
    finally:
        work_domain.discard(folder)


def _segment_spans(out: BinaryIO, wanted: Dict[bytes, str],
                   prefixes: Tuple[bytes, bytes]) -> Optional[Dict[str, Tuple[int, int]]]:
    """Each wanted path's new-file segment of the batched diff in ``out`` as ``(offset, size)``. A segment that is no
    new file (a file deleted after ``add -N`` reads as removed) is left to the per-path command; ``None`` when a
    segment names no wanted path, or one twice."""
    out.flush()
    size = out.seek(0, os.SEEK_END)
    if not size:
        return {}
    spans: Dict[str, Tuple[int, int]] = {}
    seen = set()
    with mmap.mmap(out.fileno(), 0, access=mmap.ACCESS_READ) as view:
        starts = [0]
        while (found := view.find(b"\ndiff --git ", starts[-1])) >= 0:
            starts.append(found + 1)
        for begin, end in zip(starts, [*starts[1:], size]):
            line_end = view.find(b"\n", begin, end)
            rel = wanted.get(_header_path(view[begin:line_end], prefixes)) if line_end > begin else None
            if rel is None or rel in seen or view[begin:begin + 11] != b"diff --git ":
                return None
            seen.add(rel)
            if view[line_end + 1:line_end + 15] == b"new file mode ":
                spans[rel] = (begin, end - begin)
    return spans


def _diff_prefixes(probe: bytes) -> Optional[Tuple[bytes, bytes]]:
    """The two name prefixes the per-path command prints, from its header for a stdin input (named ``-``); ``None``
    for prefixes Git quotes or one header splits two ways (a prefix holding ``- ``), which leaves every path to it."""
    line = probe.partition(b"\n")[0]
    rest = line[len(b"diff --git "):]
    first, sep, second = rest.partition(b"- ")
    usable = (line.startswith(b"diff --git ") and sep and second.endswith(b"-") and b'"' not in line
              and rest.count(b"- ") == 1)
    return (first, second[:-1]) if usable else None


def _header_path(line: bytes, prefixes: Tuple[bytes, bytes]) -> bytes:
    """The path a ``diff --git`` line names under its command's two prefixes, or ``b""``. A name Git quotes (a
    control character, a quote, a backslash, or a non-ASCII byte under ``core.quotePath``) is decoded."""
    (source, target), rest = prefixes, line[len(b"diff --git "):]
    if rest[:1] == b'"':
        end = 1
        while end < len(rest) and rest[end:end + 1] != b'"':
            end += 2 if rest[end:end + 1] == b"\\" else 1
        name = codecs.escape_decode(rest[1:end])[0] if end < len(rest) else b""
        return name[len(source):] if name.startswith(source) else b""
    size, odd = divmod(len(rest) - len(source) - len(target) - 1, 2)
    name = rest[len(source):len(source) + size]
    return name if not odd and rest == source + name + b" " + target + name else b""


def _copy_span(source: BinaryIO, sink: BinaryIO, offset: int, size: int) -> int:
    source.seek(offset)
    written = 0
    while written < size and (chunk := source.read(min(size - written, 1024 * 1024))):
        sink.write(chunk)
        written += len(chunk)
    return written


# PEM private-key header (any label: RSA/EC/DSA/OPENSSH/ENCRYPTED/none). This is
# CONTENT evidence — the filename-shape rules in workspace_patch_rules miss real
# key material under an innocent name (notes.txt) while flagging public.pem; a
# bounded head read catches the former on evidence, not on spelling (#447).
_PEM_PRIVATE_KEY_RE = re.compile(rb"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
_PEM_HEAD_READ_BYTES = 4096


def pem_private_key_reason(root: pathlib.Path, rel: str) -> str:
    """Reason a file carries private-key CONTENT, or ``""`` when it does not.

    The bounded head read is the evidence every git lane shares: the patch,
    the cooperative checkpoint and the attached-folder snapshot. Unreadable
    heads are treated as ordinary content (fail-soft: git still decides).
    """
    try:  # a work file's head through the confined intake (a link on its path: the work domain's own read)
        head = work_domain.read_bytes(root / rel, limit=_PEM_HEAD_READ_BYTES)
    except OSError:
        return ""
    return "private key material (PEM private-key header)" if _PEM_PRIVATE_KEY_RE.search(head) else ""


def pem_capture_refusal(root: pathlib.Path, rel: str, *, warnings=None) -> str:
    """Keep the observed PEM finding while the shared effective mode decides its effect."""
    from ouroboros.config import get_runtime_mode
    from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency

    reason = pem_private_key_reason(root, rel)
    if reason and mode_has_unrestricted_agency(get_runtime_mode()):
        finding = {"path": rel, "reason": reason, "advisory": True}
        if warnings is not None:
            warnings.append(finding)
        else:
            import logging
            logging.getLogger(__name__).warning("PEM capture finding retained as advisory: %s", finding)
        return ""
    return reason


def _wal_index_reason(root: pathlib.Path, rel: str) -> str:
    """A SQLite WAL index never enters a capture: no raw reader opens it (``store.is_wal_index``:
    its bytes are shared memory under the holders' locks), and a copy of its database rebuilds its
    own from the log at the first open. It is excluded before any read, the PEM head included."""
    return WAL_INDEX_EXCLUSION if work_domain.is_wal_index(root / rel) else ""


def _untracked_blob_exclude_reason(root: pathlib.Path, rel: str, *, file_outputs: Optional[List[str]] = None,
                                   warnings=None, binary_verdicts: Optional[Dict[str, bool]] = None) -> str:
    """Reason to drop an untracked file from the workspace patch when it is a
    build/runtime BINARY, exceeds the per-file size cap, or carries a PEM
    private-key header in its head bytes. Keeps real-usage patches
    source-shaped without losing data (the file stays in the workspace
    and is recorded under ``untracked_excluded``). On any git/stat failure the
    file is INCLUDED (conservative — the main binary diff still applies).

    ``binary_verdicts`` is one :func:`untracked_binary_verdicts` batch over the whole
    inventory; ``None`` keeps git's per-file ``--numstat`` verdict (one subprocess per
    file) for a caller that did not batch."""

    try:
        size = work_domain.lstat(root / rel).st_size
    except OSError:
        return ""  # unreadable/symlink races: include and let git decide
    if reason := pem_capture_refusal(root, rel, warnings=warnings):
        return reason
    if size > _PATCH_MAX_UNTRACKED_FILE_BYTES:
        if file_outputs is not None:
            file_outputs.append(rel)
        return f"untracked file exceeds size cap ({size}B > {_PATCH_MAX_UNTRACKED_FILE_BYTES}B)"
    if binary_verdicts is None:
        numstat = _git_stdout(
            ["git", "diff", "--no-index", "--numstat", "--no-ext-diff", "--no-color", "--", os.devnull, rel],
            root,
            allow_rc={0, 1},
            errors=None,
        )
        first = numstat.strip().splitlines()[0] if numstat.strip() else ""
        binary = first.startswith("-\t-")
    else:
        binary = bool(binary_verdicts.get(rel, False))
    if binary:
        if file_outputs is not None:
            file_outputs.append(rel)
        return "binary file"
    return ""


def binary_verdict_candidates(root: pathlib.Path, rels: Sequence[str], environments: Iterable[str] = ()) -> List[str]:
    """The untracked paths that still need git's binary verdict.

    The per-file predicate decides the dotenv policy, the name rules, the PEM head
    and the size cap BEFORE it ever asks git; the batch keeps that order, so a
    vetoed or oversized file is never handed to git — its clean filters and
    encodings run only over files that may become Git inputs, exactly as before."""
    from ouroboros.config import get_runtime_mode
    from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency

    unrestricted = mode_has_unrestricted_agency(get_runtime_mode())
    out: List[str] = []
    for rel in rels:
        if (not rel or _sensitive_untracked_reason(rel) or _patch_exclude_reason(rel, environments)
                or _wal_index_reason(root, rel)):
            continue
        try:
            info = work_domain.lstat(root / rel)
        except OSError:
            continue
        if not stat.S_ISREG(info.st_mode):
            continue
        if not unrestricted and pem_private_key_reason(root, rel):  # PEM before the size cap, as the predicate orders them
            continue
        if info.st_size > _PATCH_MAX_UNTRACKED_FILE_BYTES:
            continue
        out.append(rel)
    return out


def untracked_binary_verdicts(root: pathlib.Path, rels: Sequence[str], *, warnings=None) -> Optional[Dict[str, bool]]:
    """git's own binary verdict for every path in ``rels`` from ONE ``git diff``.

    Every REGULAR file is staged as the empty blob into a scratch index
    (``update-index --index-info`` touches no file and writes no content object), and
    one index-versus-worktree ``git diff --numstat -z`` then runs exactly the machinery
    a per-file ``git diff --no-index --numstat`` ran — attributes, diff drivers, clean
    filters and working-tree encodings included — so the answer is git's, not a
    re-implementation (parity probed on git 2.53 for 19 path classes). ``-\\t-`` is
    binary; a text file and a file that vanished meanwhile (``0\\t0``) are text, exactly
    as the per-file verdict reads them. A path the diff OMITS is identical to the staged
    blob — an empty file — which git still classifies by attribute (an empty ``*.dat``
    under ``-diff`` is binary): those are asked once more, staged as a one-byte blob, so
    the empty-file set costs a second process, never one per file. Symlinks and other
    non-regular paths are text (git diffs the link text). One inventory of tens of
    thousands of files therefore costs one or two processes (#1241). ``None`` — the
    "did not batch" signal — when git cannot answer, after an advisory warning: the
    callers keep the per-file verdict (the same answer, one process per file), never a
    new refusal."""
    regular: List[str] = []
    for rel in rels:
        try:
            if rel and stat.S_ISREG(work_domain.lstat(root / rel).st_mode):
                regular.append(rel)
        except OSError:
            continue
    if not regular:
        return {}
    env = dict(os.environ)
    scratch = ""
    work = work_domain.is_work(root)  # a work tree's scratch index lives in the staging root, beside its Git

    def _git(*args: str, data: bytes = b"") -> bytes:
        return work_domain.run(["git", *args], cwd=str(root), capture_output=True, input=data,
                               env=env, timeout=300, check=True).stdout

    def _diff_against(staged: bytes, paths: List[str]) -> Dict[str, bool]:
        """One index-versus-worktree diff with every path staged as ``staged``: the
        verdict of each path that produced a row (absent = identical to ``staged``)."""
        blob = _git("hash-object", "-w", "--stdin", data=staged).strip()
        _git("read-tree", "--empty")
        _git("update-index", "-z", "--index-info",
             data=b"".join(b"100644 " + blob + b"\t" + os.fsencode(rel) + b"\0" for rel in paths))
        seen: Dict[str, bool] = {}
        for row in _git("diff", "--numstat", "-z", "--no-renames", "--no-ext-diff", "--no-color").split(b"\0"):
            added, sep, rest = row.partition(b"\t")
            deleted, sep2, path = rest.partition(b"\t")
            if sep and sep2:
                seen[os.fsdecode(path)] = added == b"-" and deleted == b"-"
        return seen

    try:
        if work:
            scratch = str(work_domain.private_dir(root, "ouroboros-binary-verdict-") / "index")
        else:
            fd, scratch = tempfile.mkstemp(prefix="ouroboros-binary-verdict-", suffix=".index")
            os.close(fd)
        env["GIT_INDEX_FILE"] = scratch
        verdicts = _diff_against(b"", regular)
        omitted = [rel for rel in regular if rel not in verdicts]
        if omitted:  # empty files: a second batch, staged as a one-byte blob
            verdicts.update(_diff_against(b"\n", omitted))
    except Exception as exc:
        if warnings is not None:
            warnings.append({"reason": "binary_verdict_batch_unavailable", "advisory": True,
                             "detail": f"{type(exc).__name__}: {exc}"[:300]})
        return None
    finally:
        if scratch:
            try:
                work_domain.discard(os.path.dirname(scratch)) if work else os.unlink(scratch)
            except OSError:
                pass
    return {rel: verdicts.get(rel, False) for rel in regular}


def untracked_capture_veto_reason(root: pathlib.Path, rel: str, *, file_outputs: Optional[List[str]] = None,
                                  warnings=None, binary_verdicts: Optional[Dict[str, bool]] = None,
                                  environments: Iterable[str] = ()) -> str:
    """Classify an untracked file for Git, file-reference transfer, or exclusion.

    In order: the environment-file spellings, the tools' own folders and junk names, then the
    blob veto, which reads the head bytes for a PEM private-key header before the size cap and
    the binary check. A delegated run's result commit asks none of this: it carries what the
    copy's Git does not ignore (``subagent_worktrees.snapshot_commit``).
    Returns the human-readable patch exclusion reason, or "" for a Git input.
    ``file_outputs`` receives eligible binary/large files which use file
    artifacts rather than Git blobs; an excluded file never enters it.
    ``binary_verdicts`` comes from one :func:`untracked_binary_verdicts` batch over
    the whole inventory (``None`` = per-file git verdict, see the blob check), and
    ``environments`` from one ``standing_environments`` over it.
    """
    reason = (_sensitive_untracked_reason(rel) or _patch_exclude_reason(rel, environments)
              or _wal_index_reason(root, rel))
    if reason:
        return reason
    return _untracked_blob_exclude_reason(root, rel, file_outputs=file_outputs, warnings=warnings,
                                          binary_verdicts=binary_verdicts)


def _preflight_head_from_task(task: Dict[str, Any]) -> str:
    meta = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    preflight = meta.get("workspace_preflight") if isinstance(meta.get("workspace_preflight"), dict) else {}
    git = preflight.get("git") if isinstance(preflight.get("git"), dict) else {}
    return str(git.get("head") or (_GIT_UNBORN_HEAD if git.get("head_state") == "unborn" else ""))


def _preflight_head_present(task: Dict[str, Any]) -> bool:
    meta = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    return "workspace_preflight" in meta


def _acting_constraint_from_task(task: Dict[str, Any]):
    """Normalized acting-subagent constraint carried by ``task``, or None."""
    raw = task.get("task_constraint") if isinstance(task.get("task_constraint"), dict) else {}
    if not raw:
        meta = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
        raw = meta.get("task_constraint") if isinstance(meta.get("task_constraint"), dict) else {}
    try:
        constraint = normalize_task_constraint(raw)
    except Exception:
        return None
    return constraint if constraint and constraint.mode == "acting_subagent" else None


def _empty_patch_manifest(
    workspace_root: pathlib.Path,
    *,
    status: str,
    errors: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "schema_version": 1,
        "created_at": utc_now_iso(),
        "status": status,
        "workspace_root": str(workspace_root),
        "patch_name": "workspace.patch",
        "manifest_name": "workspace_patch.json",
        "base_ref": "",
        "base_head": "",
        "base_is_empty_tree": False,
        "current_head": "",
        "patch_size": 0,
        "sha256": "",
        "diffstat": "",
        "counts": {
            "tracked_changed": 0,
            "untracked_included": 0,
            "untracked_excluded": 0,
            "sensitive_blocked": 0,
        },
        "tracked_changed": [],
        "untracked_included": [],
        "untracked_excluded": [],
        "sensitive_blocked": [],
        "exclude_rules_version": _PATCH_EXCLUDE_RULES_VERSION,
        "diagnostics": [],
        "errors": errors,
    }
