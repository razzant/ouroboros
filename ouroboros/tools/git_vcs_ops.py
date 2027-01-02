"""Git status, diff, fast-forward pull, restore and revert.

``vcs_read`` calls the status and diff handlers here. ``git`` re-exports these
operations and supplies their shared command, lock and policy bindings.
Displayed status and diffs use the bytes runner, and parsed output uses ``run_cmd``.
"""

from __future__ import annotations

import json
import pathlib
import posixpath
import stat
import unicodedata
from bisect import bisect_left
from dataclasses import dataclass, field
from functools import cache
from typing import List, Optional

from ouroboros import tool_access, work_domain
from ouroboros.git_observation import _pathspec_batches, git_output_line, host_git_env, numstat_paths
from ouroboros.platform_layer import IS_WINDOWS
from ouroboros.runtime_mode_policy import format_protected_paths
from ouroboros.tools.registry import ToolContext
from ouroboros.tool_access import ResolvedResourceBinding
from ouroboros.tools.git_plumbing import _publish_git_error, _sanitize_git_error
from ouroboros.tools.tool_result import ToolResult, LegacyTextResultAdapter, _publish_tool_result, _replace_tool_result
from ouroboros.tools.vcs_read import READ_GIT
from ouroboros.utils import path_for_prose


def _git():
    """Read the shared Git dependencies at call time so their bindings can be replaced."""
    from ouroboros.tools import git

    return git


def _limit_git_output(text: str, max_chars: int = 0) -> str:
    limit = int(max_chars or 0)
    if limit <= 0 or len(text) <= limit:
        return text
    return text[:limit] + f"\n⚠️ OUTPUT_TRUNCATED: git output limited to {limit} characters by max_chars. Narrow with path, or ref/max_count for history."


_NOT_UTF8_NOTE = (
    "\n⚠️ OUTPUT_NOT_UTF8: Git's output contained bytes that are not valid UTF-8, rendered as \\xNN "
    "escapes. Git can produce them itself, for example by cutting a combined diff's hunk-header context "
    "mid-character, so they do not by themselves mean a file is invalid UTF-8."
)


def _shown(raw: bytes) -> tuple[str, str]:
    """Git's bytes as ``(text, note)``. They are not one file's text: the combined diff of an unmerged path cuts its
    hunk-header context at a byte count, even through a character of a valid UTF-8 file. Strict UTF-8 comes first, with
    text-mode newlines. Otherwise the bytes that are not UTF-8 become backslash escapes and the note discloses them, the
    policy of ``capture_staged_diff``; the caller appends the note after any ``max_chars`` cut."""
    try:
        text, note = raw.decode("utf-8"), ""
    except UnicodeDecodeError:
        text, note = raw.decode("utf-8", "backslashreplace"), _NOT_UTF8_NOTE
    return text.replace("\r\n", "\n").replace("\r", "\n"), note


def _git_bytes(cmd: List[str], repo_dir: pathlib.Path) -> bytes:
    """Run ``cmd`` as ``run_cmd`` does, with the shared Git environment and failure text and no timeout, but return
    its bytes: Python's own decoding follows the computer's encoding. Filters run in the work's own domain."""
    res = work_domain.run([*READ_GIT, *cmd[1:]], cwd=str(repo_dir), capture_output=True, env=host_git_env())
    if res.returncode != 0:
        (stdout, note), (stderr, stderr_note) = _shown(res.stdout), _shown(res.stderr)
        raise RuntimeError(
            f"Command failed: {' '.join(cmd)}\n\nSTDOUT:\n{stdout}\n\nSTDERR:\n{stderr}{note or stderr_note}"
        )
    return res.stdout


def _git_display_text(cmd: List[str], repo_dir: pathlib.Path) -> tuple[str, str]:
    """``cmd``'s answer as ``(text, note)``. Only the final newlines go: a porcelain row's first column can be a space,
    which says the change is not staged."""
    text, note = _shown(_git_bytes(cmd, repo_dir))
    return text.rstrip("\n"), note


def _vcs_binding(
    ctx: ToolContext,
    binding: Optional[ResolvedResourceBinding],
    *,
    root: str = "system_repo",
    path: str = ".",
) -> ResolvedResourceBinding:
    """Return the dispatch binding, with a system-repo fallback for direct callers.

    Public Tool API calls always receive a registry-built binding. The fallback
    preserves the historical system-repo target for internal/direct helper calls
    without making handler-local target selection part of the public contract.
    """

    resolved = binding or tool_access.build_resolved_resource_binding(
        ctx,
        root=root,
        operation="vcs",
        path=path or ".",
    )
    if resolved.operation != "vcs" or resolved.root not in {"active_workspace", "system_repo"}:
        raise ValueError(
            "generic VCS tools require a vcs binding on active_workspace or system_repo"
        )
    return resolved


def _vcs_result(text: str, binding: ResolvedResourceBinding, *, preserve_text: bool = False) -> str:
    receipt = f"VCS target: root={binding.root}; repo={binding.repository_path or binding.base_path}"
    rendered = str(text or "") if preserve_text else str(text or "").rstrip()
    return f"{rendered}\n\n{receipt}" if rendered or preserve_text else receipt


def _vcs_validation_refusal(ctx: ToolContext, text: str) -> str:
    """Only explicit argument checks before Git dispatch own no-effect proof."""
    result = LegacyTextResultAdapter.from_text("vcs", text)
    return _publish_tool_result(ctx, _replace_tool_result(
        result, meta_updates={"operation_outcome": "completed_no_effect"}))


def _binding_relative_path(ctx: ToolContext, binding: ResolvedResourceBinding, requested: str) -> str:
    from ouroboros.tools.vcs_read import _literal_path

    return _literal_path(ctx, binding, requested, worktree_spelling=True)


def _git_status(
    ctx: ToolContext,
    path: str = "",
    max_chars: int = 0,
    root: str = "system_repo",
    _resolved_binding: Optional[ResolvedResourceBinding] = None,
) -> str:
    try:
        binding = _vcs_binding(ctx, _resolved_binding, root=root, path=path or ".")
        cmd = ["git", "status", "--porcelain"]
        if relative := _binding_relative_path(ctx, binding, path):
            cmd.extend(["--", relative])  # an ordinary pathspec, as before: globs keep working
        output, note = _git_display_text(cmd, binding.repository_path or binding.base_path)
        return _vcs_result(_limit_git_output(output, max_chars) + note, binding)
    except Exception as e:
        return _publish_git_error(
            ctx,
            f"⚠️ GIT_ERROR: {_sanitize_git_error(str(e))}",
        )


def _git_diff(
    ctx: ToolContext,
    staged: bool = False,
    path: str = "",
    stat: bool = False,
    name_only: bool = False,
    max_chars: int = 0,
    root: str = "system_repo",
    _resolved_binding: Optional[ResolvedResourceBinding] = None,
    **kwargs,
) -> str:
    try:
        binding = _vcs_binding(ctx, _resolved_binding, root=root, path=path or ".")
        repo_dir = binding.repository_path or binding.base_path
        base, head = str(kwargs.get("base") or ""), str(kwargs.get("head") or "")
        # vcs_read refused head without base, or with staged, among the call's other argument problems.
        from ouroboros.tools.vcs_read import _object, _protected_content_reason

        # A folder's own tree gives a protected file another path, as with action=file: where a
        # protected path denies static introspection, base and head name commits only, so a bare
        # tree id cannot re-root the diff under the protected folder.
        kind = "commit" if (base or head) and _protected_content_reason(ctx, binding, "", "show") else "tree"
        comparison = {}
        revisions = []
        for name, ref in (("base", base), ("head", head)):
            if ref:
                resolved = _object(repo_dir, ref, kind, field=name)  # an unresolved one is named with Git's answer
                tree = _object(repo_dir, resolved, "tree") if kind == "commit" else resolved
                revisions.append(tree)
                comparison.update({f"{name}_ref": ref, f"{name}_tree": tree})
        cmd = ["git", "diff", "--no-ext-diff", "--no-textconv", "--no-color"]
        if staged:
            cmd.append("--staged")
        if name_only:
            # With index refresh disabled, name-only can mistake stat dirt for edits.
            cmd.extend(["--numstat", "-z"])
        elif stat:
            cmd.append("--stat")
        cmd.extend(revisions)
        if relative := _binding_relative_path(ctx, binding, path):
            cmd.extend(["--", relative])
        if not (stat or name_only):
            from ouroboros.tools.vcs_read import _protected_content_reason

            # A pathspec pattern can reach protected files its literal target does not name.
            scope = "" if any(ch in relative for ch in "*?[") else relative
            if reason := _protected_content_reason(ctx, binding, scope, "show"):
                return _vcs_result(reason, binding)
        from ouroboros.protected_artifacts import shell_block_reason as protected_artifact_shell_block_reason

        protected_block = protected_artifact_shell_block_reason(
            ctx, cmd, cwd=str(repo_dir), default_cwd=repo_dir, binding=binding,
        )
        if protected_block:
            return _vcs_result(protected_block, binding)
        if name_only:  # parsed as exact names, then displayed
            paths = numstat_paths(_git_bytes(cmd, repo_dir), cmd, lambda args: _git_bytes(args, repo_dir))
            names = (json.dumps(path, ensure_ascii=False) if any(ord(c) < 32 or c in '\\"' for c in path) else path
                     for path in paths)
            output, note = _shown("\n".join(names).encode("utf-8", "surrogateescape"))
        else:
            output, note = _git_display_text(cmd, repo_dir)
        text = _vcs_result(_limit_git_output(output, max_chars) + note, binding)
        if comparison:
            comparison["kind"] = "tree_to_tree" if head else "tree_to_index" if staged else "tree_to_worktree"
            text += "\nComparison: " + json.dumps(comparison, ensure_ascii=False, sort_keys=True)
            return _publish_tool_result(ctx, ToolResult(status="ok", code="OK", text=text, meta={"comparison": comparison}))
        return text
    except Exception as e:
        return _publish_git_error(
            ctx,
            f"⚠️ GIT_ERROR: {_sanitize_git_error(str(e))}",
        )


def _ff_pull(repo_dir: pathlib.Path) -> str:
    try:
        branch = _git().run_cmd(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_dir,
        ).strip()
    except Exception as e:
        return f"⚠️ PULL_ERROR: Could not determine current branch: {e}"
    if not branch or branch == "HEAD":
        return ("⚠️ PULL_ERROR: Not on a named branch (detached HEAD). Cannot pull. "
                "Inspect HEAD and local branches first. Use `git switch -c <new-branch> HEAD` "
                "with an unused name, or `git switch <existing-branch>` to select an existing branch; "
                "neither force-resets it.")
    try:
        _git()._run_git_network_cmd(["git", "fetch", "origin"], cwd=repo_dir)
    except Exception as e:
        return f"⚠️ PULL_ERROR: git fetch failed: {_sanitize_git_error(str(e))}"
    try:
        before_sha = _git().run_cmd(["git", "rev-parse", "HEAD"], cwd=repo_dir).strip()
        remote_sha = _git().run_cmd(
            ["git", "rev-parse", f"origin/{branch}"], cwd=repo_dir,
        ).strip()
    except Exception as e:
        return f"⚠️ PULL_ERROR: Could not resolve SHAs: {e}"
    if before_sha == remote_sha:
        return f"Already up to date. HEAD={before_sha[:8]} matches origin/{branch}."
    try:
        new_commits = _git().run_cmd(
            ["git", "log", "--oneline", f"HEAD..origin/{branch}"], cwd=repo_dir,
        ).strip()
    except Exception:
        new_commits = "(could not list commits)"
    try:
        _git().run_cmd(["git", "merge", "--ff-only", f"origin/{branch}"], cwd=repo_dir)
    except Exception as e:
        err = str(e).strip()
        if "Not possible to fast-forward" in err or "diverged" in err.lower():
            return (
                f"⚠️ PULL_ERROR: Branches have diverged — cannot fast-forward.\n"
                f"Local HEAD: {before_sha[:8]}, origin/{branch}: {remote_sha[:8]}\n"
                "Manual resolution needed."
            )
        return f"⚠️ PULL_ERROR: git merge --ff-only failed: {_sanitize_git_error(err)}"
    try:
        after_sha = _git().run_cmd(["git", "rev-parse", "HEAD"], cwd=repo_dir).strip()
    except Exception:
        after_sha = remote_sha
    lines = [
        f"Pulled origin/{branch}: {before_sha[:8]} → {after_sha[:8]}",
        "", "New commits:",
    ]
    for line in (new_commits or "(none)").splitlines():
        lines.append(f"  {line}")
    return "\n".join(lines)


def _pull_from_remote(
    ctx: ToolContext,
    root: str = "system_repo",
    _resolved_binding: Optional[ResolvedResourceBinding] = None,
) -> str:
    try:
        binding = _vcs_binding(ctx, _resolved_binding, root=root)
        return _vcs_result(_ff_pull(binding.base_path), binding)
    except Exception as e:
        return f"⚠️ PULL_ERROR: {_sanitize_git_error(str(e))}"


_PATHS_OMITTED = object()
_RESTORE_GIT = ("git", "-c", "core.precomposeunicode=false")  # use the spellings the index holds
_P9_RESTORE_NOTE = "Before restoring BIBLE.md or P3 rules, record whether the target text was reviewed (BIBLE P9)."


def _restore_scope(paths: object) -> list[str]:
    if paths is _PATHS_OMITTED:
        return []
    if not isinstance(paths, list) or any(not isinstance(p, str) or not p.strip() or "\0" in p for p in paths):
        raise ValueError("paths must be a list of nonblank paths without NUL bytes.")
    scope = []
    for path in paths:
        operand = path.replace("\\", "/") if IS_WINDOWS else path
        spec = posixpath.normpath(operand)
        if path.startswith(":") or spec.startswith(":"):
            raise ValueError(f"pathspec magic is not supported: {path_for_prose(path)}")
        windows_drive = IS_WINDOWS and (pathlib.PureWindowsPath(spec).drive or pathlib.PureWindowsPath(path).drive)
        if spec == ".." or spec.startswith(("/", "../")) or windows_drive:
            raise ValueError(f"path escapes the repository root: {path_for_prose(path)}")
        # Normalization only validates. Git keeps directory suffixes; POSIX backslashes name themselves.
        scope.append(f":(literal){operand}" if "\\" in operand else operand)
    return scope


def _restore_git(repo: pathlib.Path, args: list[str], *, input: bytes | None = None, missing_ok: bool = False,
                 native_names: bool = False) -> bytes:
    env = host_git_env()
    # Preserve user globs and internal literal pathspecs. The work domain forwards only changes
    # from the service environment, so use another false spelling when the key is already "0".
    for key in ("GIT_LITERAL_PATHSPECS", "GIT_GLOB_PATHSPECS", "GIT_NOGLOB_PATHSPECS", "GIT_ICASE_PATHSPECS"):
        env[key] = "false" if env.get(key) == "0" else "0"
    prefix = ("git",) if native_names else _RESTORE_GIT
    result = work_domain.run([*prefix, *args], cwd=repo, capture_output=True, env=env,
                             timeout=30, **({"input": input} if input is not None else {}))
    if result.returncode and not (missing_ok and result.returncode == 1):
        detail = (result.stderr or result.stdout or b"").decode("utf-8", "backslashreplace").strip()
        raise RuntimeError(_sanitize_git_error(f"git {args[0]} failed (exit {result.returncode}): {detail}"))
    return result.stdout


def _restore_target(folder: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """Bind the scope folder to the physical Git top in the same execution domain."""
    def read(option):
        return git_output_line(_restore_git(folder, ["rev-parse", option]))

    # Separate replies preserve spaces and embedded or trailing newlines in either path.
    address = read("--show-toplevel")
    top, prefix = pathlib.Path(address), pathlib.PurePosixPath(read("--show-prefix"))
    if not top.is_absolute() or prefix.is_absolute() or ".." in prefix.parts:
        raise RuntimeError("Git did not report a usable worktree root and prefix.")
    if work_domain.is_work(folder):
        top = work_domain.mapped_host_path(address)
        scoped = top.joinpath(*prefix.parts)
        matches = (scoped == folder and work_domain.container_path(folder) == posixpath.join(address, *prefix.parts)
                   and stat.S_ISDIR(work_domain.lstat(folder).st_mode))
    else:
        from ouroboros.workspace_admission import matches_git_root

        scoped = top.joinpath(*prefix.parts)
        matches = not work_domain.is_work(top) and matches_git_root(folder, scoped)
    if not matches:
        raise RuntimeError("Git worktree and prefix do not match the bound folder.")
    return top, scoped


_RESTORE_STATUS = ("status", "--porcelain=v1", "-z", "--no-renames", "--ignore-submodules=dirty")
_UNMERGED_CODES = frozenset({"DD", "AU", "UD", "UA", "DU", "AA", "UU"})


def _scope_changes(repo_dir: pathlib.Path, args: list[str], *, native_names: bool = False) -> list[tuple[str, str]]:
    """NUL porcelain keeps both columns, both rename sides, and individual non-ignored names from Git's top."""
    raw = _restore_git(repo_dir, [*_RESTORE_STATUS, *args], native_names=native_names)
    return [(row[:2].decode("ascii", "replace"), row[3:].decode("utf-8", "surrogateescape"))
            for row in raw.split(b"\0") if len(row) > 3]


def _ancestors(path: str) -> list[str]:
    return [p.as_posix() for p in pathlib.PurePosixPath(path).parents if p != pathlib.PurePosixPath(".")]


def _directory_names(parent):
    if work_domain.is_work(parent):
        return (name for name, _ in work_domain.entries(parent))
    return (p.name for p in parent.iterdir())


def _restore_name_key(name: str) -> str:
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", name).casefold())


def _working_entry_matcher(top):
    @cache
    def directory_names(parent):
        groups = {}
        for name in _directory_names(parent):
            groups.setdefault(_restore_name_key(name), set()).add(name)
        return groups

    @cache
    def entry(parent, name):
        found = work_domain.lstat(parent / name)
        names = directory_names(parent).get(_restore_name_key(name), ())
        if name in names:
            return name, found  # distinct directory names stay distinct, even for hard links
        identity = (found.st_dev, found.st_ino)
        matches = [other for other in names
                   if ((info := work_domain.lstat(parent / other)).st_dev, info.st_ino) == identity]
        if len(matches) != 1:
            raise RuntimeError(f"Cannot resolve the working entry for {path_for_prose(str(parent / name))}.")
        return matches[0], found

    @cache
    def working_name(path):
        parent, parts = top, path.split("/")
        for i, part in enumerate(parts):
            name, info = entry(parent, part)
            parent /= name
            if i + 1 < len(parts) and (not stat.S_ISDIR(info.st_mode) or
                    getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                raise NotADirectoryError(f"Cannot descend through {path_for_prose(str(parent))}.")
        return parent.relative_to(top).as_posix()

    def same_entry(left, right):
        try:
            return working_name(left) == working_name(right)
        except (FileNotFoundError, NotADirectoryError):
            return False

    return working_name, same_entry


def _resolved_scope_changes(top, folder, head, paths, *, recheck=()):
    """Native Git owns scope and ignore decisions; raw probes only confirm selected index aliases."""
    working_name, same_entry = _working_entry_matcher(top)
    rows = {(xy, working_name(p) if xy == "??" and not p.endswith("/") else p)
            for xy, p in _scope_changes(folder, ["--untracked-files=all", "--", *paths], native_names=True)}
    exact = set(recheck)
    literals = {}
    for spec in paths:
        operand = spec.removeprefix(":(literal)")
        if operand != spec or not any(c in spec for c in "*?["):
            name = posixpath.normpath(posixpath.join(folder.relative_to(top).as_posix(), operand))
            if not name.isascii():
                directory_only = operand == "." or operand.endswith(("/", "/.", "/.."))
                literals.setdefault(_restore_name_key(name), set()).add((name, directory_only))

    replacements = set()
    if literals or any(xy == "??" or not p.isascii() for xy, p in rows if not p.endswith("/")):
        # Candidate spellings only: include HEAD-only paths as well as index entries.
        # Status below still owns each selected effect, including staged deletions.
        args = ["ls-files", "-z", *([f"--with-tree={head}"] if head else []), "--"]
        known = _restore_git(top, args).decode("utf-8", "surrogateescape").split("\0")
        if literals:
            prefixes = {}
            for name in filter(None, known):
                for prefix in (name, *_ancestors(name)):
                    if (key := _restore_name_key(prefix)) in literals:
                        prefixes.setdefault(key, {}).setdefault(prefix, set()).add(name)
            for key, choices in prefixes.items():
                for requested, directory_only in sorted(row for row in literals[key] if row[0] not in choices):
                    matches = [p for p, names in choices.items() if (not directory_only or names - {p})
                               and same_entry(requested, p)]
                    if all(p.casefold() == requested.casefold() for p in matches):
                        continue  # leave ordinary case-only operands to Git
                    if len(matches) != 1:
                        raise RuntimeError(f"Multiple Git prefixes name {path_for_prose(requested)}.")
                    prefix = matches[0]
                    exact.update(p for p in choices[prefix] if not directory_only or p != prefix)

        selected = {p for _, p in rows if not p.endswith("/")} | exact
        groups = {}
        keys = {_restore_name_key(p) for p in selected}
        for name in known:
            if (key := _restore_name_key(name)) in keys:
                groups.setdefault(key, set()).add(name)

        for name in sorted(selected):
            candidates = groups.get(_restore_name_key(name), ())
            loose = ("??", name) in rows
            if not loose and all(p.casefold() == name.casefold() for p in candidates):
                continue  # Git's selected D/A rows already describe a case-only rename
            matches = {p for p in candidates if p == name or same_entry(name, p)}
            if len(matches) > 1 and (loose or any(p.casefold() != name.casefold() for p in matches)):
                raise RuntimeError(f"Multiple Git paths name the same working entry: {path_for_prose(name)}.")
            if loose and matches:
                # The native untracked row can already resolve to the exact index spelling.
                target = next(iter(matches))
                rows.remove(("??", name))
                exact.add(target)
                replacements.add(target)

    probe = ["--untracked-files=no", "--"]
    for batch in _pathspec_batches([*_RESTORE_GIT, *_RESTORE_STATUS, *probe], sorted(exact)):
        # Literal pathspecs can still include descendants. Keep only the exact names.
        rows.update(row for row in _scope_changes(top, [*probe, *batch]) if row[1] in exact)
    rows.update(("??", p) for p in replacements if ("D ", p) in rows)
    return sorted(rows, key=lambda row: (row[1], row[0] == "??", row[0])), exact


def _restore_index_paths(top: pathlib.Path, names: set[str], *, ignore_case: bool) -> set[str]:
    """Include the current index's ancestors, descendants and case aliases, even without a working file."""
    specs = names | {parent for name in names for parent in _ancestors(name)}
    cmd = [*(["--icase-pathspecs"] if ignore_case else []), "ls-files", "-z", "--"]
    return {row.decode("utf-8", "surrogateescape")
            for batch in _pathspec_batches([*_RESTORE_GIT, *cmd], sorted(specs))
            for row in _restore_git(top, [*cmd, *batch]).split(b"\0") if row}


def _disk_entry(top: pathlib.Path, path: str) -> tuple[str, str]:
    """The leaf's kind, or the first absent/non-directory ancestor (never follow a directory link)."""
    for parent in reversed(_ancestors(path)):
        kind = work_domain.kind(top / parent)
        if kind != "dir":
            return parent, kind
    return path, work_domain.kind(top / path)


def _restore_index_observation(top, folder, scope, exact):
    """Name selected gitlinks and working state ordinary status can hide."""
    cmd = ["ls-files", "-v", "--stage", "-z", "--full-name", "--"]
    unchecked, gitlinks = {}, set()

    def collect(raw, *, exact_only=False):
        for row in filter(None, raw.split(b"\0")):
            metadata, path = row.split(b"\t", 1)
            tag, mode, _, _ = metadata.split()
            name = path.decode("utf-8", "surrogateescape")
            if exact_only and name not in exact:
                continue
            if mode == b"160000":
                gitlinks.add(name)
            flags = []
            if tag in (b"S", b"s"):
                flags.append("skip-worktree")
            if tag.islower():
                flags.append("assume-unchanged")
            if flags:
                at, kind = _disk_entry(top, name)
                if tag in (b"S", b"s") and (at != name or kind == "missing"):
                    continue  # Sparse exclusion permits an absent working entry.
                state = "missing" if kind == "missing" else "unchecked"
                unchecked[name] = f"working entry {state} ({', '.join(flags)})"

    collect(_restore_git(folder, [*cmd, *scope], native_names=True))
    for batch in _pathspec_batches([*_RESTORE_GIT, *cmd], sorted(exact)):
        collect(_restore_git(top, [*cmd, *batch]), exact_only=True)
    return unchecked, gitlinks


def _restore_disk_hold(top, path, states, key=str, removing=frozenset(), emptying=frozenset(),
                       *, replacing_entry=False) -> str:
    at, kind = _disk_entry(top, path)
    if kind == "missing" or key(at) in removing:
        return ""
    if at != path or kind == "other":
        return "a file, link or special entry blocks this path"
    if kind == "dir":
        # Only walk directories our selected leaf removals could empty; ignored entries and nested repos stay.
        folders = [path]
        while folders:
            name = folders.pop()
            directory = top / name
            for child in _directory_names(directory):
                entry = f"{name}/{child}"
                if key(entry) in removing:
                    continue
                if key(entry) in emptying and _disk_entry(top, entry) == (entry, "dir"):
                    folders.append(entry)
                else:
                    return "the directory holds unselected or ignored entries"
    elif "D " in states and "??" not in states and not replacing_entry:
        return "a staged deletion has a working entry outside the discard set"
    return ""


@dataclass
class _RestorePlan:
    early: list[str] = field(default_factory=list)
    later: list[str] = field(default_factory=list)
    drop_index: list[str] = field(default_factory=list)
    clean: list[str] = field(default_factory=list)
    checkout_aliases: dict[str, str] = field(default_factory=dict)  # selected alias -> canonical HEAD path
    held: dict[str, str] = field(default_factory=dict)


def _plan_restore(top: pathlib.Path, head: str, changes: dict[str, list[str]],
                  unchecked: dict[str, str], gitlinks: set[str], constitutions: set[str]) -> _RestorePlan:
    tracked = {p for p, states in changes.items() if any(state != "??" for state in states)}
    # A literal Git pathspec is still recursive. Checkout only exact HEAD entries; remove new entries
    # from the index separately, including intent-to-add and conflict stages at paths absent in HEAD.
    tree = ["ls-tree", "-rz", "--full-tree", head, "--"]
    head_modes = {}
    for batch in _pathspec_batches([*_RESTORE_GIT, *tree], sorted(tracked) if head else []):
        for row in filter(None, _restore_git(top, [*tree, *batch]).split(b"\0")):
            metadata, path = row.split(b"\t", 1)
            head_modes[path.decode("utf-8", "surrogateescape")] = metadata.split(b" ", 1)[0]
    held = dict(unchecked)
    for path in changes.keys() & (gitlinks | {p for p, mode in head_modes.items() if mode == b"160000"}):
        if _disk_entry(top, path) == (path, "dir") and next(_directory_names(top / path), None) is not None:
            held.setdefault(path, "occupied submodule checkout is not restored")
    tracked -= held.keys()
    restore = tracked & head_modes.keys()
    ignore_case = _restore_git(top, ["config", "--bool", "--get", "core.ignorecase"], missing_ok=True).strip() == b"true"
    key = str.casefold if ignore_case else str
    index = _restore_index_paths(top, {p.rstrip("/") for p in changes}, ignore_case=ignore_case)
    remove_index = tracked - restore
    kept = sorted((key(p), p) for p in index - remove_index)

    def index_hold(path: str, *, descendants: bool) -> bool:
        name = key(path)
        for candidate in (name, *(_ancestors(name) if descendants else ())):
            i = bisect_left(kept, (candidate, ""))
            if i < len(kept) and kept[i] == (candidate, path):
                i += 1  # exact entry is selected, a different spelling is not
            if i < len(kept) and kept[i][0] == candidate:
                return True
        prefix = name + "/"
        i = bisect_left(kept, (prefix, ""))
        return descendants and i < len(kept) and kept[i][0].startswith(prefix)

    plan = _RestorePlan(drop_index=sorted(remove_index & index), held=held)
    for path in sorted(changes.keys() - restore - held.keys()):
        at, kind = _disk_entry(top, path.rstrip("/"))
        if path.endswith("/") or (at == path and kind == "other"):
            plan.held[path] = "not an ordinary file or link"
        elif at == path and kind in {"file", "link"}:
            if index_hold(path, descendants=False):
                plan.held[path] = "a different spelling is still in the index"
            else:
                plan.clean.append(path)
    removing = {key(p) for p in plan.clean}
    emptying = {parent for p in removing for parent in _ancestors(p)}
    dropping = {key(p) for p in plan.drop_index} | removing
    waits_below = dropping | {parent for p in dropping for parent in _ancestors(p)}
    _, same_entry = _working_entry_matcher(top)
    for path in sorted(restore):
        if index_hold(path, descendants=True):
            plan.held[path] = "an unselected index entry would be displaced"
            continue
        aliases = []
        if path in constitutions:
            # Two Git spellings can name one working entry. Do not unlink it in a separate phase.
            aliases = [p for p in plan.clean if p.casefold() == path.casefold() and same_entry(p, path)]
        if reason := _restore_disk_hold(top, path, changes[path], key, removing, emptying,
                                        replacing_entry=bool(aliases)):
            plan.held[path] = reason
        else:
            plan.checkout_aliases.update(dict.fromkeys(aliases, path))
            name = key(path)
            waits = aliases or name in waits_below or any(p in dropping for p in _ancestors(name))
            (plan.later if waits else plan.early).append(path)
    _keep_constitution(top, constitutions, plan, same_entry)
    if plan.checkout_aliases:
        plan.clean = [p for p in plan.clean if p not in plan.checkout_aliases]
    return plan


def _keep_constitution(top, constitutions, plan, same_entry):
    """Keep both sides of a removal if this plan does not restore the body's canonical name."""
    candidates = set(plan.drop_index) | set(plan.clean)
    keep = set()
    for bible in constitutions - set(plan.early) - set(plan.later):
        for path in candidates:
            if path.casefold() == bible.casefold() and (
                path == bible or same_entry(path, bible) or _disk_entry(top, bible)[1] == "missing"
            ):
                keep.add(path)
                plan.held[path] = f"would leave the Constitution absent; include {path_for_prose(bible)} in the restore"
    if keep:
        plan.drop_index = [p for p in plan.drop_index if p not in keep]
        plan.clean = [p for p in plan.clean if p not in keep]


def _prune_emptied(top: pathlib.Path, names: list[str], folder: pathlib.Path) -> None:
    """Remove only now-empty ancestors of selected leaves, within the bound folder."""
    for path in sorted({p for name in names for p in _ancestors(name)}, key=lambda p: -p.count("/")):
        parent = top / path
        if folder not in parent.parents or _disk_entry(top, path) != (path, "dir"):
            continue
        try:
            if work_domain.is_work(parent):
                work_domain.remove_empty_dir(parent)
            else:
                parent.rmdir()
        except work_domain.WorkDomainUnsettled:
            raise
        except OSError:
            pass  # nonempty, including ignored entries; checkout will not replace it


def _restore_protection(ctx: ToolContext, binding: ResolvedResourceBinding, top: pathlib.Path,
                        paths: dict[str, list[str]]) -> tuple[dict[str, str], str, set[str]]:
    from ouroboros.body_candidate import serving_repo_dir_for
    from ouroboros.consciousness_authority import effective_runtime_mode
    from ouroboros.contracts.task_constraint import normalize_task_constraint
    from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency, protected_path_category
    from ouroboros.tools.tool_resolution import active_repo_dir_for
    from ouroboros.workspace_copies import is_system_copy, protected_write_admitted, same_directory, source_is_system_repo

    if work_domain.is_work(top):  # a container's work repository is not the service's body
        return {}, "", set()
    mode = effective_runtime_mode(_git()._current_runtime_mode(), getattr(ctx, "task_metadata", None))
    roots = [tool_access.resource_root_path(ctx, "system_repo"), serving_repo_dir_for(ctx)]
    acting = binding.profile == "acting_subagent"
    if acting and is_system_copy(ctx):
        roots.append(active_repo_dir_for(ctx))
    protected, constitutions = {}, set()
    for base in roots:
        if same_directory(top, base):
            prefix = ""
        elif base.is_relative_to(top):
            prefix = base.relative_to(top).as_posix() + "/"
        else:
            continue
        constitutions.add(prefix + "BIBLE.md")
        for path in paths:
            if path.startswith(prefix) and (category := protected_path_category(path[len(prefix):])):
                protected[path] = category
    if not constitutions:
        protected = {p: category for p in paths if (category := protected_path_category(p))}
        if (protected or mode == "light") and source_is_system_repo(top, roots[0], require_known=True):
            constitutions.add("BIBLE.md")
        else:
            protected.clear()
    if mode == "light" and constitutions:
        return protected, "⚠️ LIGHT_MODE_BLOCKED: Light cannot restore an Ouroboros checkout.", set()
    if not protected:
        return {}, "", set()
    constraint = normalize_task_constraint(getattr(ctx, "task_constraint", None))
    grant = bool(constraint and constraint.protected_paths_grant)
    if protected_write_admitted(mode, acting=acting, grant=grant):
        return protected, "", set() if mode_has_unrestricted_agency(mode) else constitutions
    return protected, (f"⚠️ RESTORE_BLOCKED: Effective runtime mode {mode!r} does not admit this protected restore"
                       + (" for this acting subagent without its own protected_paths_grant" if acting and not grant else "")
                       + ". Select only allowed paths."), set()


def _restore_details(top, head, changes, conflicts, protected, plan) -> str:
    lines = [f"Worktree: {path_for_prose(str(top))}\nTarget HEAD: {head or '(no commit)'}",
             "Selected paths (before: index vs HEAD / files vs index, or conflict and disk entry; planned effects):"]
    checkout = set(plan.early) | set(plan.later)
    index, files = set(plan.drop_index), set(plan.clean)
    for p in sorted(changes.keys() | plan.held.keys()):
        status = ", ".join(
            f"conflict {xy} (working entry: {conflicts[p]})" if xy in _UNMERGED_CODES
            else "- / untracked" if xy == "??" else f"{xy[0].strip() or '-'} / {xy[1].strip() or '-'}"
            for xy in changes.get(p, ())
        ) or "unchecked"
        note = f" [{protected[p]}]" if p in protected else ""
        if p in plan.held:
            note += f"; held: {plan.held[p]}"
            if p in index:
                note += " (worktree only; index entry selected for removal)"
        elif p in checkout:
            note += "; restore index and file"
        elif p in plan.checkout_aliases:
            if p in index:
                note += "; remove index entry"
            note += f"; replace working entry during checkout of {path_for_prose(plan.checkout_aliases[p])}"
        elif p in index or p in files:
            note += "; remove " + ("index entry and file" if p in index and p in files else
                                   "index entry" if p in index else "file")
        lines.append(f"  {status}  {path_for_prose(p)}{note}")
    return "\n".join(lines)


def _apply_restore(top, folder, head, changes, plan) -> str:
    """Apply the planned phases; a failed batch never certifies what it changed."""
    checkout = ["checkout", "--no-overlay", "--no-recurse-submodules", head, "--"]
    completed, batch = [], []
    phases = (("early checkout", checkout, plan.early),
              ("index removal", ["update-index", "-z", "--force-remove", "--stdin"], plan.drop_index),
              ("file cleanup", ["clean", "-fx", "--"], plan.clean),
              ("later checkout", checkout, plan.later))
    try:
        for stage, cmd, group in phases:
            if not group:
                continue
            if cmd[0] == "update-index":
                raw = b"".join(p.encode("utf-8", "surrogateescape") + b"\0" for p in group)
                batch = group
                _restore_git(top, cmd, input=raw)
                completed.append((stage, batch))
                batch = []
                continue
            if group is plan.clean:
                # Never send a directory to Git clean, even with a literal pathspec.
                for path in group:
                    at, kind = _disk_entry(top, path)
                    if kind != "missing" and (at != path or kind not in {"file", "link"}):
                        plan.held[path] = "the working entry changed before cleanup"
            if group is plan.later:
                _, same_entry = _working_entry_matcher(top)
                replacing = {path for alias, path in plan.checkout_aliases.items() if same_entry(alias, path)}
                for path in group:
                    if reason := _restore_disk_hold(top, path, changes[path], replacing_entry=path in replacing):
                        plan.held[path] = reason
            names = [p for p in group if p not in plan.held]
            for specs in _pathspec_batches([*_RESTORE_GIT, *cmd], names):
                batch = [spec.removeprefix(":(literal)") for spec in specs]
                _restore_git(top, [*cmd, *specs])
                completed.append((stage, batch))
                batch = []
            if cmd[0] == "clean":
                stage = "post-cleanup checks"
                # Verify removal before a case-only restore can recreate this spelling's physical file.
                for path in names:
                    if _disk_entry(top, path)[1] != "missing":
                        plan.held[path] = "the selected working entry remains after cleanup"
                _prune_emptied(top, names, folder)
    except Exception as exc:
        done = "\n".join(f"  {phase}: {', '.join(map(path_for_prose, paths))}" for phase, paths in completed)
        if batch:
            state = "not started" if getattr(exc, "process_not_started", False) else "effect unconfirmed"
            stage += f" ({state}): {', '.join(map(path_for_prose, batch))}"
        report = (f"{_sanitize_git_error(str(exc))}\nGit batches that returned success:\n{done or '  none'}\nStopped at {stage}.\n"
                  "No subsequent Git batches started. Inspect both staged and working changes before retrying.")
        if completed:
            return f"⚠️ RESTORE_PARTIAL: {report}"
        return f"⚠️ RESTORE_ERROR: {report}"
    return ""


def _restore_to_head(ctx: ToolContext, confirm: bool = False, paths: object = _PATHS_OMITTED,
                     root: str = "system_repo", _resolved_binding: Optional[ResolvedResourceBinding] = None) -> str:
    from ouroboros.workspace_preflight import git_head_basis

    try:
        binding = _vcs_binding(ctx, _resolved_binding, root=root)
    except Exception as exc:
        return f"⚠️ RESTORE_ERROR: {_sanitize_git_error(str(exc))}"
    try:
        if type(confirm) is not bool:
            raise ValueError("confirm must be a boolean.")
        normalized = _restore_scope(paths)
    except ValueError as exc:
        return _vcs_validation_refusal(ctx, _vcs_result(f"⚠️ RESTORE_ERROR: {exc}", binding))
    scope = normalized or ["."]  # the bound folder, not the enclosing repo
    try:
        top, folder = _restore_target(binding.base_path)
        head, basis = git_head_basis(top)
        if basis not in {"known", "unborn"}:
            raise RuntimeError("Target HEAD could not be read or verified as unborn; nothing was restored.")
        changes: dict[str, list[str]] = {}
        rows, alias_names = _resolved_scope_changes(top, folder, head, scope)
        for state, path in rows:
            changes.setdefault(path, []).append(state)  # staged deletion and untracked file can share a name
        unchecked, gitlinks = _restore_index_observation(top, folder, scope, alias_names)
        if not changes and not unchecked:
            target = head or "(no commit)"
            return _vcs_result(f"Nothing to restore — no visible change matches this scope.\nTarget HEAD: {target}", binding)
        if not head and (_restore_git(folder, ["ls-files", "-z", "--", *scope], native_names=True)
                         or any(states != ["??"] for states in changes.values())):
            return _vcs_result("⚠️ RESTORE_BLOCKED: HEAD has no commit. Select only untracked paths; "
                               "no files or index entries were discarded.", binding)
        conflicts = {}
        for path, states in changes.items():
            if _UNMERGED_CODES.intersection(states):
                at, kind = _disk_entry(top, path)
                conflicts[path] = kind if at == path or kind == "missing" else f"blocked by {kind} at {path_for_prose(at)}"
        protected, refusal, constitutions = _restore_protection(ctx, binding, top, changes)
        if refusal:
            plan = _RestorePlan(held={**dict.fromkeys(changes, "restore not admitted"), **unchecked})
            details = _restore_details(top, head, changes, conflicts, protected, plan)
            return _vcs_result(f"{refusal}\n{details}", binding)
        plan = (_plan_restore(top, head, changes, unchecked, gitlinks, constitutions)
                if changes else _RestorePlan(held=unchecked))
        if confirm and _restore_target(binding.base_path) != (top, folder):
            return _vcs_result("⚠️ RESTORE_BLOCKED: The bound Git folder changed. Preview again.", binding)
        if git_head_basis(top) != (head, basis):
            return _vcs_result("⚠️ RESTORE_BLOCKED: Target HEAD changed or could not be read. Preview again.", binding)
    except Exception as exc:
        return _vcs_result(f"⚠️ RESTORE_ERROR: {_sanitize_git_error(str(exc))}", binding)
    if not confirm:
        details = _restore_details(top, head, changes, conflicts, protected, plan)
        if not (plan.early or plan.later or plan.drop_index or plan.clean):
            return _vcs_result("No selected effect can be applied.\n" + details, binding)
        if protected:
            details += "\n" + _P9_RESTORE_NOTE
        return _vcs_result(f"{details}\nCall again with confirm=true to apply the listed effects. "
                           "Confirmation reads the selection again; preview locks nothing and keeps no backup.", binding)
    outcome = _apply_restore(top, folder, head, changes, plan)
    if not outcome:
        try:
            if _restore_target(binding.base_path) != (top, folder):
                raise RuntimeError("The bound Git folder changed after applying the plan.")
            rows, exact = _resolved_scope_changes(top, folder, head, scope, recheck=alias_names)
            remaining = {path for _, path in rows}
            post_unchecked, _ = _restore_index_observation(top, folder, scope, exact)
            if git_head_basis(top) != (head, basis):
                outcome = "⚠️ RESTORE_PARTIAL: HEAD changed or could not be read after applying the plan."
            elif remaining or plan.held or post_unchecked:
                outcome = "⚠️ RESTORE_PARTIAL: some paths were kept, remain changed, or could not be checked."
                if remaining:
                    outcome += "\nStill changed in scope: " + ", ".join(map(path_for_prose, sorted(remaining)))
                for path in sorted(post_unchecked):
                    if post_unchecked[path] != plan.held.get(path):
                        outcome += f"\nAfter apply: {path_for_prose(path)}: {post_unchecked[path]}"
        except Exception as exc:
            outcome = f"⚠️ RESTORE_PARTIAL: the final state could not be read: {_sanitize_git_error(str(exc))}"
    if not outcome:
        if not head:
            outcome = f"Removed {len(plan.clean)} untracked path(s). HEAD has no commit."
        else:
            outcome = (f"Restored {len(changes)} path(s) to HEAD." if normalized else
                       "Working directory matches HEAD in the observed scope, excluding ignored files and submodule contents.")
    return _vcs_result(f"{outcome}\n{_restore_details(top, head, changes, conflicts, protected, plan)}", binding)


def _revert_commit(
    ctx: ToolContext,
    sha: str,
    confirm: bool = False,
    root: str = "system_repo",
    _resolved_binding: Optional[ResolvedResourceBinding] = None,
) -> str:
    try:
        binding = _vcs_binding(ctx, _resolved_binding, root=root)
    except Exception as e:
        return f"⚠️ REVERT_ERROR: {_sanitize_git_error(str(e))}"
    repo_dir = binding.base_path
    sha = sha.strip()
    if not sha:
        return _vcs_validation_refusal(ctx, _vcs_result("⚠️ REVERT_ERROR: sha parameter is required.", binding))
    try:
        full_sha = _git().run_cmd(
            ["git", "rev-parse", "--verify", sha], cwd=repo_dir,
        ).strip()
    except Exception as e:
        return _vcs_result(f"⚠️ REVERT_ERROR: Commit '{sha}' not found. {_sanitize_git_error(str(e))}", binding)
    try:
        parents = _git().run_cmd(
            ["git", "rev-list", "--parents", "-1", full_sha], cwd=repo_dir,
        ).strip().split()
    except Exception:
        parents = [full_sha]
    if len(parents) > 2:
        return _vcs_result(
            f"⚠️ REVERT_ERROR: Commit {sha[:8]} is a merge commit ({len(parents)-1} parents). "
            "git revert on merge commits requires specifying a parent.",
            binding,
        )
    try:
        changed_files = _git().run_cmd(
            ["git", "diff-tree", "--no-commit-id", "--name-only", "-r", full_sha],
            cwd=repo_dir,
        ).strip().splitlines()
    except Exception:
        changed_files = []
    protected_changes = (
        _git().protected_paths_in(changed_files)
        if _git().binding_targets_system_repo(ctx, binding)
        else []
    )
    from ouroboros.consciousness_authority import effective_runtime_mode
    from ouroboros.runtime_mode_policy import mode_allows_protected_write

    mode = effective_runtime_mode(_git()._current_runtime_mode(), getattr(ctx, "task_metadata", None))
    if protected_changes and not (mode_allows_protected_write(mode) or _git()._authorized_managed_update_resolver(ctx)):
        return _vcs_result(
            f"⚠️ CORE_PROTECTION_BLOCKED: Runtime mode {mode} cannot revert protected file(s): "
            f"{format_protected_paths(protected_changes)}. "
            "Mechanical revert is review-exempt, but retains the caller's runtime-mode authority.",
            binding,
        )
    try:
        commit_msg = _git().run_cmd(
            ["git", "log", "-1", "--format=%s", full_sha], cwd=repo_dir,
        ).strip()
    except Exception:
        commit_msg = "(unknown)"
    if not confirm:
        try:
            diff_stat = "".join(_git_display_text(["git", "diff", f"{full_sha}^..{full_sha}", "--stat"], repo_dir))
        except Exception:
            diff_stat = "(could not generate diff)"
        return _vcs_result(
            f"This will revert commit {full_sha[:8]}:\n"
            f"  Message: {commit_msg}\n"
            f"  Files changed:\n{diff_stat}\n\n"
            "A new commit will be created that undoes these changes.\n"
            "Call again with confirm=true to proceed.",
            binding,
        )
    try:
        status = _git().run_cmd(["git", "status", "--porcelain"], cwd=repo_dir).strip()
    except Exception:
        status = ""
    if status:
        return _vcs_result(
            "⚠️ REVERT_ERROR: Working directory is not clean.\n"
            "Commit or discard changes first (use vcs_restore), then retry.",
            binding,
        )
    lock = _git()._acquire_git_lock(ctx, repo_dir=repo_dir)  # the tree this revert writes, never the serving one
    try:
        try:
            _git().run_cmd(["git", "revert", "--no-edit", full_sha], cwd=repo_dir)
        except Exception as e:
            try:
                _git().run_cmd(["git", "revert", "--abort"], cwd=repo_dir)
            except Exception:
                pass
            return _vcs_result(f"⚠️ REVERT_ERROR: git revert failed: {e}", binding)
    finally:
        _git()._release_git_lock(lock)
    return _vcs_result(
        f"Reverted commit {full_sha[:8]}: {commit_msg}\nNew revert commit created.",
        binding,
    )
