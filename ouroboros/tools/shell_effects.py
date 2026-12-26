"""What a command did to its working tree, and which of it was throwaway.

Owns the git-worktree discovery and its changed-paths projection, the bounded
shallow listing and tree fingerprints used to notice a filesystem effect in a
non-git cwd, the effect gate behind the user_files artifact nudge, and the declared ``scratch`` lifecycle
(confinement and git-untracked preconditions plus the sha fingerprints that let
workspace patch capture exclude an ephemeral verification file). The handlers
that call this surface stay with ``tools/shell.py``.
"""

from __future__ import annotations

import hashlib
from hashlib import sha256
import logging
import os
import pathlib
import stat
import time
from typing import List

from ouroboros import work_domain

from ouroboros.artifacts import record_task_scratch
from ouroboros.tools.registry import (
    ToolContext,
)
from ouroboros.tool_access import (
    path_is_relative_to,
)
from ouroboros.utils import safe_relpath
from ouroboros.tree_reading import changed_tree, last_unread

_COMMAND_LOOK_SEC = 8.0  # one look at the command's work tree, before it and after it


def _resolve_git_root(path: pathlib.Path) -> pathlib.Path | None:
    try:
        if work_domain.is_work(path):
            root = work_domain.settle(path)
            while work_domain.is_work(root) and not work_domain.lexists(root / ".git"):
                root = root.parent
            if not work_domain.is_work(root):
                return None
        else:
            from ouroboros.workspace_admission import has_git_metadata
            if not has_git_metadata(path.resolve()):
                return None
            from ouroboros.review_state import discover_repo_root
            root = discover_repo_root(path)
            if not (root / ".git").exists():
                return None
        probe = work_domain.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=5,
        )
        return root if probe.returncode == 0 and probe.stdout.strip() == "true" else None
    except Exception:
        return None


def _status_snapshot(repo_dir: pathlib.Path | None, listed: set[str] | None = None) -> list[str] | None:
    """The sorted paths that may have changed, which freshness and notices compare; ``listed`` receives those Git did
    list as changed, the only ones that prove a repository output was generated."""
    if repo_dir is None:
        return []
    changed = _get_changed_files(repo_dir, listed)
    return None if changed is None else sorted(changed)


def _tree_may_have_changed(before: list[str] | None, after: list[str] | None) -> bool:
    """Whether the two looks differ, or one of them could not be taken: unknown is never "nothing changed"."""
    return before is None or after is None or before != after


UNLISTED_NOTE = ("\n\n⚠️ CHANGED_FILES_UNKNOWN: Git did not list this folder's changed files, so whether the "
                 "command changed any of them is unknown.")


def _shallow_listing(work_dir: pathlib.Path, cap: int = 5000) -> dict:
    """Bounded immediate-children {name: (mtime_ns, size)} snapshot of a cwd. One
    directory level, capped — NOT a recursive filesystem monitor (R5). Used to
    detect a non-git user_files cwd actually producing a top-level deliverable."""
    out: dict = {}
    try:
        if work_domain.is_work(work_dir):
            for name, _kind in work_domain.entries(work_dir)[:cap]:
                try:
                    st = work_domain.lstat(work_dir / name)
                    out[name] = (int(st.st_mtime_ns), int(st.st_size))
                except OSError:
                    continue
            return out
        with os.scandir(work_dir) as it:
            for entry in it:
                if len(out) >= cap:
                    break
                try:
                    st = entry.stat(follow_symlinks=False)
                    attributes = getattr(st, "st_file_attributes", 0)
                    if (attributes & stat.FILE_ATTRIBUTE_DIRECTORY) and not (
                        attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
                    ):
                        # Windows enumeration can report a plain directory's stale mtime; read it by path.
                        st = os.lstat(entry.path)
                    out[entry.name] = (int(st.st_mtime_ns), int(st.st_size))
                except OSError:
                    continue
    except OSError:
        return {}
    return out


def _user_files_run_had_effect(
    before_changed: list[str] | None,
    after_changed: list[str] | None,
    before_listing: dict | None,
    work_dir: pathlib.Path,
) -> bool:
    """Effect-based gate for the ARTIFACT_AUDIT_GAP nudge (R5): warn only when the
    command produced an OBSERVABLE filesystem change in the cwd, not merely
    because it ran in a user_files cwd. Git-tracked cwd (e.g. dig-direct /app) →
    a status delta (modified or new untracked file). Non-git cwd → a bounded
    shallow immediate-children snapshot delta. A read-only command (ls/cat/grep)
    changes neither and is no longer falsely flagged; neither is one whose look failed,
    which says so itself (``UNLISTED_NOTE``)."""
    if before_changed is None or after_changed is None:
        return False
    if after_changed != before_changed:
        return True
    if before_listing is not None:
        return _shallow_listing(work_dir) != before_listing
    return False


def _tree_fingerprint(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    root = pathlib.Path(path)
    if not work_domain.exists(root):
        return ""
    children = ((pathlib.Path(folder) / name for folder, rows in work_domain.walk_entries(root) for name, _kind in rows)
                if work_domain.is_work(root) else root.rglob("*"))
    for child in sorted(children, key=lambda item: item.as_posix()):
        try:
            st = work_domain.lstat(child)
        except OSError:
            continue
        try:
            rel = child.relative_to(root).as_posix()
        except ValueError:
            rel = safe_relpath(str(child))
        digest.update(rel.encode("utf-8", errors="replace"))
        digest.update(str(st.st_mode).encode())
        digest.update(str(st.st_size).encode())
        digest.update(str(st.st_mtime_ns).encode())
        if stat.S_ISLNK(st.st_mode):
            try:
                digest.update(work_domain.readlink(child).encode("utf-8", errors="replace"))
            except OSError:
                pass
    return digest.hexdigest()


def _resolve_scratch_abs(scratch: List[str] | None, work_dir) -> list[pathlib.Path]:
    """Resolve declared ephemeral `scratch=[...]` paths to absolute host paths (relative ones
    against the command cwd). Blank entries dropped. (v6.52.2)"""
    base = work_domain.settle(work_dir) if work_dir else None
    out: list[pathlib.Path] = []
    for raw in (scratch or []):
        text = str(raw or "").strip()
        if not text:
            continue
        p = pathlib.Path(text).expanduser()
        out.append(work_domain.settle(p if p.is_absolute() else ((base / p) if base is not None else p)))
    return out


def _scratch_safety_reason(ctx: ToolContext, scratch_abs: list[pathlib.Path], work_dir, repo_root) -> str:
    """Pre-exec gate for declared scratch (v6.52.2; v6.56.0 adoptable): the cwd must be inside a git
    worktree (so the git-untracked proof is meaningful and the patch-exclusion contract applies), and
    each path must be CONFINED to the command cwd and git-UNTRACKED — so an ephemeral verification
    file can never mask a real TRACKED edit. Returns a refusal reason or ''.

    v6.56.0: a path is no longer blocked merely because it already EXISTS. Re-declaring the same
    throwaway across commands, or adopting an untracked file created earlier in THIS task (e.g. via
    write_file, or a prior command), is a normal verification loop — the git-tracked check still
    blocks masking a real edit, and headless patch exclusion stays sha-gated (a later real rewrite
    diverges the sha and is NOT dropped). On adoption we record the current sha through the SSOT
    writer so the manifest reflects the adopted state at declaration time."""
    if not scratch_abs:
        return ""
    if repo_root is None:
        # No git worktree at the cwd: we cannot prove a path is git-untracked, and there is no
        # workspace patch to exclude it from — so scratch is not meaningful here.
        return "scratch requires a git-worktree cwd (it is for in-repo verification); use outputs= for a deliverable"
    base = work_domain.settle(work_dir) if work_dir else None
    tracked: set[str] = set()
    try:
        res = work_domain.run(["git", "ls-files", "-z"], cwd=str(repo_root), capture_output=True, timeout=20)
        if res.returncode == 0:  # NUL-delimited names as Git stores them, decoded as the status parser does
            root = work_domain.settle(repo_root)
            tracked = {str(work_domain.settle(root / name.decode("utf-8", errors="surrogateescape")))
                       for name in (res.stdout or b"").split(b"\0") if name}
        elif work_domain.is_work(repo_root):
            return "scratch could not establish the work repository's tracked files; nothing was started"
    except Exception:
        if work_domain.is_work(repo_root):
            return "scratch could not establish the work repository's tracked files; nothing was started"
        tracked = set()
    adopt: dict = {}
    for cand in scratch_abs:
        if base is not None and not (cand == base or path_is_relative_to(cand, base)):
            return f"scratch path escapes the command cwd ({base}): {cand}"
        if str(cand) in tracked:
            return f"scratch path is git-tracked — not a throwaway (use outputs=, or edit it as a real change): {cand}"
        # A directory can neither be sha-fingerprinted nor excluded from the patch
        # file-by-file — silently adopting one would let its contents leak into the
        # deliverable while SCRATCH_REMAINS nags forever. Refuse explicitly.
        try:
            if work_domain.is_dir(cand):
                return f"scratch path is a directory — declare the throwaway FILES, not their parent dir: {cand}"
        except OSError:
            pass
        # Adoptable: an existing untracked+confined file — record its current sha now so a
        # re-declaration is idempotent and the adopted state is captured at declaration.
        try:
            if work_domain.is_file(cand):
                adopt[str(cand)] = sha256(work_domain.read_bytes(cand)).hexdigest()
        except OSError:
            continue
    if adopt:
        record_task_scratch(ctx, adopt)
    return ""


def _record_scratch_fingerprints(ctx: ToolContext, scratch_abs: list[pathlib.Path]) -> None:
    """Record sha256 of declared scratch files that exist NOW (post-exec) so workspace patch
    capture can exclude them while they still match. Called on EVERY exit path — normal, nonzero,
    timeout, and exception — so a file created by a command that then times out is still managed
    (v6.52.2). Fail-soft; only records files that currently exist."""
    if not scratch_abs:
        return
    fingerprints: dict = {}
    for sp in scratch_abs:
        try:
            if work_domain.is_file(sp):
                fingerprints[str(sp)] = sha256(work_domain.read_bytes(sp)).hexdigest()
        except OSError:
            continue
    if fingerprints:
        record_task_scratch(ctx, fingerprints)


def _get_changed_files(repo_dir: pathlib.Path, listed: set[str] | None = None) -> list | None:
    """The paths ``git status`` lists as changed, each as Git names it, one per record field: NUL-delimited records
    carry no C-quoting, and a rename's or copy's source rides beside its destination, so a deletion Git pairs into a
    rename still reads as a change, and a copy's source that also changed is named twice, so the before/after
    comparison sees a record that changes. Untracked files follow the repository's own ``status.showUntrackedFiles``.
    A file nobody could read in time is among them, as one that may have changed, but not added to ``listed``; one that
    was silent a moment ago is not waited for again. ``None`` when there is no list, whatever the reason: unknown, not
    empty. A look is no part of the command: its failure neither keeps one from starting nor replaces what one that has
    ended returned."""
    try:
        look = changed_tree(repo_dir, deadline=time.monotonic() + _COMMAND_LOOK_SEC, options=(),
                            known=last_unread(repo_dir), attributing=False)
    except Exception:
        logging.getLogger(__name__).debug("the changed files of %s are unknown", repo_dir, exc_info=True)
        return None
    if listed is not None:
        listed.update(look.names)
    return [*look.names, *look.unread]


def _pre_spawn_refusal(ctx, text: str, *, tool: str = "run_command") -> str:
    """This producer refused before submission; arbitrary errors carry no such fact. Both shell handlers and the
    process leaf refuse through this one owner, so no leaf imports the handler module back."""
    from ouroboros.tools.tool_result import LegacyTextResultAdapter, _publish_tool_result, _replace_tool_result

    result = LegacyTextResultAdapter.from_text(tool, text)
    return _publish_tool_result(ctx, _replace_tool_result(
        result, meta_updates={"operation_outcome": "completed_no_effect"}))
