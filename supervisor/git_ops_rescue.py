"""Rescue/snapshot machinery for destructive tree movement, split out of
``supervisor/git_ops.py`` (module-size discipline, v7 G1 split).

Owns the ignored-file transition check, the repo sync-state probe and the rescue
snapshot: porcelain status, binary diff, stash-created rescue ref, copied untracked
files with completeness metadata, merge topology, the evolution-transaction
link, and the rescue hooks the managed-update rollback path calls. The
parent keeps the rebindable module state (``init`` REBINDS
REPO_DIR/DRIVE_ROOT/BRANCH_* and friends), the capture plumbing and the
marker/meta probes, and re-exports the existing rescue entry points. Transition
callers import the local check here. Parent members and rebindable globals are
read through the call-time handle ``_go()``; a from-import would freeze them.
"""

from __future__ import annotations

import datetime
import logging
import os
import pathlib
import stat
import subprocess
import unicodedata
import uuid
from collections.abc import Iterable
from contextlib import ExitStack
from typing import Any, Dict, NamedTuple

from ouroboros.confined_files import ConfinedDirectory, native_name
from ouroboros.git_observation import git_directory_scan_warning, git_output_line, local_git_objects, nul_git_rows
from ouroboros.utils import json_dumps_utf8
from supervisor.git_ignore_transition import (
    _fold_path, changed_rule_link, checkout_relative_parts, configured_excludes_links, first_unignored,
    hidden_directory_writes, is_attribute_path, is_ignore_path, is_rule_source, literal_rows, may_move_stash_paths,
    path_parts as _transition_parts, path_preview as _rescue_preview, preview_exposed, rule_path_dependencies,
    stash_replay, tree_changes,
)


def _go():
    """The parent module, read at call time.

    ``supervisor.git_ops`` owns the rebindable module state (``init`` REBINDS
    REPO_DIR, DRIVE_ROOT and BRANCH_*) and the helpers tests monkeypatch on
    the parent (``rescue_git_capture``, ``append_jsonl``, the sibling
    re-exports). Reading them through the module keeps one binding: a
    from-import here would freeze the value this module saw at import time.
    """
    from supervisor import git_ops

    return git_ops


# The parent's logger name is pinned so moved log records keep their `%(name)s`
# in server.log/stdout — the same logger object the parent binds.
log = logging.getLogger("supervisor.git_ops")
_RESCUE_MAX_FILES = 200
_RESCUE_MAX_BYTES = 12_000_000


def _collect_repo_sync_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "current_branch": "unknown",
        "dirty_lines": [],
        "unpushed_lines": [],
        "warnings": [],
    }

    rc, branch, err = _go().rescue_git_capture(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    if rc == 0 and branch:
        state["current_branch"] = branch
    elif err:
        state["warnings"].append(f"branch_error:{err}")

    rc, dirty, err = _go().rescue_git_capture(["git", "status", "--porcelain"])
    if rc == 0 and dirty:
        state["dirty_lines"] = [ln for ln in dirty.splitlines() if ln.strip()]
    elif rc != 0:
        detail = err or f"git status exited {rc} without stderr"
        state["warnings"].append(f"status_error:{detail}")

    remotes = set(_go()._list_remotes(
        capture=_go().rescue_git_capture,
        warnings=state["warnings"],
    ))
    upstream = ""
    current_branch = str(state.get("current_branch") or "")
    managed_meta = _go()._read_managed_repo_meta()
    if managed_meta and current_branch not in ("", "HEAD", "unknown"):
        managed_remote = _go()._managed_remote_name(managed_meta)
        managed_branch = _go()._managed_remote_branch_for(current_branch, managed_meta)
        if managed_branch and managed_remote in remotes:
            upstream = f"{managed_remote}/{managed_branch}"

    if not upstream and "origin" in remotes:
        rc, up, err = _go().rescue_git_capture(["git", "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"])
        if rc == 0 and up:
            upstream = up
        else:
            if current_branch not in ("", "HEAD", "unknown"):
                upstream = f"origin/{current_branch}"
            elif err:
                state["warnings"].append(f"upstream_error:{err}")

    if upstream:
        rc, unpushed, err = _go().rescue_git_capture(["git", "log", "--oneline", f"{upstream}..HEAD"])
        if rc == 0 and unpushed:
            state["unpushed_lines"] = [ln for ln in unpushed.splitlines() if ln.strip()]
        elif rc != 0 and err:
            state["warnings"].append(f"unpushed_error:{err}")

    return state


def _transition_collisions(repo: pathlib.Path, paths: Iterable[bytes], *, embedded=True,
                           directory_leaves=False) -> dict[bytes, tuple[str, bool]]:
    """Find present names at incoming leaves, blocking prefixes and embedded repositories."""
    def key(name):
        return unicodedata.normalize("NFC", name).casefold()

    observed, names, collisions = {}, {}, {}
    for raw in paths:
        parts = _transition_parts(raw)
        parent = repo
        for n, part in enumerate(parts, 1):
            slot = (str(parent), part)
            if slot not in observed:
                try:
                    info = (parent / part).lstat()
                except FileNotFoundError:
                    observed[slot] = None
                else:
                    # Lookup must succeed before considering aliases: on a case-sensitive
                    # volume, an unrelated sibling that folds to this spelling is not a hit.
                    if str(parent) not in names:
                        names[str(parent)] = set(os.listdir(parent))
                    siblings = names[str(parent)]
                    actual = part
                    if part not in siblings:
                        same = [name for name in siblings if key(name) == key(part)
                                and os.path.samestat(info, (parent / name).lstat())]
                        if len(same) != 1:
                            raise ValueError(f"Cannot establish disk spelling for {_rescue_preview(raw)}")
                        actual = same[0]
                    reparse = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                    plain_dir = stat.S_ISDIR(info.st_mode) and not reparse
                    observed[slot] = (actual, plain_dir)
            if (entry := observed[slot]) is None:
                break
            name, plain_dir = entry
            parent /= name
            if not plain_dir or n == len(parts) or embedded and _has_git_marker(parent):
                if not directory_leaves or (plain_dir if n == len(parts) else not plain_dir):
                    collisions[raw] = (parent.relative_to(repo).as_posix(), plain_dir)
                break
    return collisions


def _has_git_marker(path: pathlib.Path) -> bool:
    try:
        (path / ".git").lstat()
    except FileNotFoundError:
        return False
    return True


def _embedded_checkout(repo, raw, git):
    """A nested repository Git itself recognizes, reached through ordinary directory entries."""
    parts = _transition_parts(raw)
    with ConfinedDirectory(repo) as root, ExitStack() as held:
        for part in parts:
            root = held.enter_context(root.child(part))
        nested = repo.joinpath(*parts)
        marker = (nested / ".git").lstat()
        if (not (stat.S_ISREG(marker.st_mode) or stat.S_ISDIR(marker.st_mode)) or
                getattr(marker, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError(f"Cannot verify embedded Git checkout at {_rescue_preview(raw)}")
        top = git_output_line(git("rev-parse", "--show-toplevel", cwd=nested))
        head = git("rev-parse", "--verify", "HEAD^{commit}", cwd=nested).strip()
        if not top or len(head) not in (40, 64) or pathlib.Path(top).resolve() != nested.resolve():
            raise ValueError(f"Cannot verify embedded Git checkout at {_rescue_preview(raw)}")


def _plain_inventory(repo, rows, git):
    """A single-force Git clean and stash -u leave whole embedded repositories in place."""
    files = []
    for raw in rows:
        if raw.endswith(b"/"):
            _embedded_checkout(repo, raw[:-1], git)
        else:
            files.append(raw)
    return files


def _checkout_rule_name(repo, location, index_rows):
    parts = checkout_relative_parts(repo, location)
    if not parts or parts[0].casefold() == ".git":
        return None  # The tree transition cannot change the Git administration area.
    raw = os.fsencode("/".join(parts))
    hit = _transition_collisions(repo, (raw,), embedded=False).get(raw)
    complete = hit and len(pathlib.PurePosixPath(hit[0]).parts) == len(parts)
    if complete:
        raw = os.fsencode(hit[0])
    disk = repo.joinpath(*_transition_parts(raw))
    if complete and not hit[1]:
        folded = _fold_path(raw)
        # Git can precompose names on macOS. Folding finds candidates,
        # but only the same directory entry proves a spelling alias.
        candidates = (key for row in index_rows if (key := row.partition(b"\t")[2]) and _fold_path(key) == folded)
        aliases = _transition_collisions(repo, candidates, embedded=False)
        keys = [name for name, match in aliases.items() if match == hit]
        if len(keys) > 1:
            raise ValueError(f"Conflicting Git names for configured rule {_rescue_preview(raw)}")
        if keys:
            raw = keys[0]
    return disk, raw


def _transition_rule_file(git, repo: pathlib.Path, env: dict, setting, default, *,
                          dependencies=None, index_rows=(), linked_targets=None, links=None) -> tuple[pathlib.Path | None, bytes | None]:
    """Resolve a rule file from the real worktree, not the projection's cwd."""
    configured = git("config", "--null", "--path", "--get", setting, allow_missing=True)
    if configured == b"\0":
        return pathlib.Path(os.devnull), None
    if configured:
        (raw,) = nul_git_rows(configured)
        path = pathlib.Path(os.fsdecode(raw))
    elif env.get("XDG_CONFIG_HOME"):
        path = pathlib.Path(env["XDG_CONFIG_HOME"]) / "git" / default
    elif env.get("HOME"):
        path = pathlib.Path(env["HOME"]) / ".config" / "git" / default
    else:
        return None, None
    path = repo / path
    if dependencies is not None and (dirs := rule_path_dependencies(repo, path)):
        dependencies[path] = dirs
    if links is not None:
        links.update(dict(configured_excludes_links(repo, path, lambda loc: _checkout_rule_name(repo, loc, index_rows))))
    # Normalize a redundant sub/../ spelling only after resolving it through
    # the filesystem (a link in 'sub' could otherwise change the meaning).
    resolved = path.resolve()
    lexical = pathlib.Path(os.path.abspath(path))
    for location in (lexical, resolved):
        if name := _checkout_rule_name(repo, location, index_rows):
            disk, raw = name
            if resolved != lexical and resolved != disk and linked_targets is not None:
                if linked := _checkout_rule_name(repo, resolved, index_rows):
                    linked_targets.add(linked[1])
            return disk, raw
    return path, None


def _transition_git(repo):
    from ouroboros.update_channels import get_rescue_git_timeout_sec

    with local_git_objects():
        env = {key: value for key, value in _go().host_git_env().items()
               if not key.startswith("GIT_TRACE") and key not in {
                   "GIT_ATTR_SOURCE", "GIT_LITERAL_PATHSPECS", "GIT_GLOB_PATHSPECS",
                   "GIT_NOGLOB_PATHSPECS", "GIT_ICASE_PATHSPECS"}}
    env["LANGUAGE"] = "C"
    timeout = get_rescue_git_timeout_sec()

    def git(*args, cwd=repo, stdin=None, allow_missing=False, report_conflict=False, projection_index=None):
        rc, out, err = _go()._run_git_process_bounded(
            ["git", "-c", "core.fsmonitor=false", *args], cwd=cwd, text=False,
            env={**env, "GIT_INDEX_FILE": str(projection_index)} if projection_index else env,
            timeout=timeout, input_data=stdin,
        )
        if rc == 1 and allow_missing and not out and not err:
            return b""
        if report_conflict and 1 <= rc <= 127 and isinstance(out, bytes) and out and not err:
            return out, True  # merge-file caps the conflict count at 127
        stderr = err.decode("utf-8", "backslashreplace") if isinstance(err, bytes) else str(err or "")
        detail = (stderr or f"exit {rc}") if rc else git_directory_scan_warning(stderr)
        if detail or not isinstance(out, bytes):
            raise ValueError(f"Git {args[0]}: {_rescue_preview(detail or 'invalid byte output', 200)}")
        return (out, False) if report_conflict else out
    return git, env


def _transition_index(git):
    rows = nul_git_rows(git("ls-files", "-v", "--stage", "-z"))
    hidden = {}
    for row in rows:
        if row[:1].islower() or row.startswith(b"S "):
            header, _, raw = row.partition(b"\t")
            tag, mode, oid, stage = header.split()
            if not raw:
                raise ValueError("Git returned an incomplete index entry")
            if stage == b"0":
                hidden[raw] = (tag, mode, oid)
    return rows, hidden


def ignored_transition_refusal(target_ref: str | None = "HEAD", *, local_dirty: bool = True,
                               via_head: bool = True, stash_sha: str = "", conflict_trees: tuple[str, ...] = (),
                               conflict_paths: tuple[bytes, ...] = (), before_stash: bool = False,
                               assisted: bool = False, merge_heads: tuple[str, str] | None = None) -> str:
    """Check a fenced checkout before a reset/checkout/stash/merge; return '' or a refusal reason.

    The caller owns serialization, pins HEAD or an exact commit/tree ID and attests
    a clean tree before passing local_dirty=False. None checks only capture of
    current bytes, with no change to the live tree's rules. Restore skips intermediate
    HEAD rules. Before stash -u, visible untracked rules are removed under the
    current rules, before the HEAD reset. Late Apply supplies a stash and each projected merge resolution.
    Assisted additionally checks the live merge attributes and the fresh index used to stage M0.
    Pinned merge heads (local, incoming) can prove a rule edit never enters a merge driver.
    A clean porcelain result still requires checking index flags for hidden rule edits and directory collisions.
    """
    try:
        refs_to_check = [ref for ref in (None if target_ref == "HEAD" else target_ref, stash_sha or None)
                         if ref is not None]
        for ref in (*refs_to_check, *conflict_trees, *(merge_heads or ())):
            if len(ref) not in (40, 64) or any(c not in "0123456789abcdef" for c in ref):
                raise ValueError("Git target must be HEAD or an exact object ID")
        repo = pathlib.Path(_go().REPO_DIR).resolve()
        git, env = _transition_git(repo)
        inventory = ("ls-files", "--others", "--ignored", "--exclude-standard", "-z")
        diff = ("--no-renames", "--no-ext-diff", "--no-textconv", "-z")
        introduced = [path for path in conflict_paths if path]
        if b"" in conflict_paths and (present := nul_git_rows(git(*inventory))):
            return f"Unresolved repository-wide Git rules may expose ignored path {_rescue_preview(present[0])}."
        if local_dirty:
            # Compare disk+index to HEAD, not just the index: a directory can
            # occupy a tracked leaf without any staged deletion.
            introduced.extend(nul_git_rows(git("diff", "--name-only", "--diff-filter=D", *diff, "HEAD", "--")))
        index_rows, hidden = _transition_index(git)
        if target_ref is None:
            if reason := _transition_collision_refusal(git, repo, inventory, _transition_collisions(repo, introduced),
                                                       capture=True):
                return reason
            git("status", "--porcelain=v1", "--no-renames", "--untracked-files=all", "-z")
            if exposed := preview_exposed(git, repo, hidden, inventory):
                return (f"Git may capture ignored path {_rescue_preview(exposed)} without its sparse ignore rule; "
                        "move it outside the checkout or restore the rule before retrying.")
            return ""

        dependencies, linked_excludes, exclude_links = {}, set(), {}
        try:
            excludes, local_excludes = _transition_rule_file(git, repo, env, "core.excludesFile", "ignore",
                                                             dependencies=dependencies, index_rows=index_rows,
                                                             linked_targets=linked_excludes, links=exclude_links)
        except InterruptedError:
            raise
        except (OSError, ValueError, RuntimeError) as exc:
            if present := _plain_inventory(repo, nul_git_rows(git(*inventory)), git):
                return (f"Cannot verify configured Git excludes (core.excludesFile): {_rescue_preview(str(exc), 160)}. "
                        f"Use a direct rules path or move ignored path {_rescue_preview(present[0])} outside the checkout.")
            excludes, local_excludes = None, None
            dependencies.clear()
            exclude_links.clear()
            linked_excludes.clear()
        attributes = _transition_rule_file(git, repo, env, "core.attributesFile", "attributes",
                                           dependencies=dependencies, index_rows=index_rows)
        configured = (local_excludes, attributes[1])
        effective_paths = (*configured, *linked_excludes)
        changes = tree_changes(git, "HEAD", target_ref)
        introduced.extend(raw for raw, status in changes.items() if status in (b"A", b"T"))
        hidden_dirs = _transition_collisions(repo, hidden, embedded=False, directory_leaves=True)
        intermediate_refs = ("HEAD", target_ref) if via_head else (target_ref,)
        introduced.extend(hidden_directory_writes(git, hidden, hidden_dirs, intermediate_refs))
        effective_excludes = next(iter(linked_excludes), local_excludes)
        stash = stash_replay(git, stash_sha, effective_excludes, attributes[1]) if stash_sha else None
        # The tracked merge may overwrite ignored files, even for a modified path
        # deleted by the target; the untracked stash parent cannot overwrite them.
        stash_writes = (raw for raw, status in stash.changes.items() if status != b"D") if stash else ()
        collisions = _transition_collisions(repo, (*introduced, *stash_writes))
        if reason := _transition_collision_refusal(git, repo, inventory, collisions):
            return reason

        rule_specs = [":(icase,glob)**/.gitignore", ":(icase,glob)**/.gitattributes"]
        rule_specs.extend(f":(literal){os.fsdecode(raw)}" for raw in effective_paths if raw)
        local_rules = local_dirty and bool(nul_git_rows(git("status", "--porcelain=v1", "--no-renames",
                                                          "--untracked-files=all", "-z", "--", *rule_specs)))
        flagged_rules = {raw: entry for raw, entry in hidden.items() if is_rule_source(raw, *effective_paths)}
        local_rules |= bool(flagged_rules)
        refs = tuple(dict.fromkeys((target_ref, *conflict_trees)))
        landings = {ref: tree_changes(git, stash.base, ref) for ref in refs} if stash and stash.changes else {}
        check_replay = stash and (stash.needs_rules(*effective_paths) or any(
            may_move_stash_paths(delta, stash.changes) or may_move_stash_paths(stash.changes, delta)
            for delta in landings.values()))
        target_rules = any(is_rule_source(raw, *effective_paths) for raw in changes)
        changed_link = changed_rule_link(git, exclude_links, (*intermediate_refs, *conflict_trees), stash, landings)
        check = local_rules or target_rules or conflict_trees or check_replay or dependencies or changed_link
        ignored = _plain_inventory(repo, nul_git_rows(git(*inventory)), git) if check else []
        if ignored:
            if changed_link:
                return (f"Git cannot prove it will keep configured excludes link {_rescue_preview(changed_link)}; "
                        f"keep the link or move ignored path {_rescue_preview(ignored[0])} outside the checkout before retrying.")
            visible_rules = set()
            if local_rules:
                visible_rules = {raw for raw in nul_git_rows(git("ls-files", "--others", "--exclude-standard",
                                                                "-z", "--", *rule_specs))
                                 if raw in configured or is_ignore_path(raw) or is_attribute_path(raw)}
            clobbered = {collisions[raw][0] for raw in set(introduced) & collisions.keys()}
            # Compare actual disk spellings, not folded Git names of potentially distinct POSIX files.
            overwritten = {raw for raw, (disk, _directory) in _transition_collisions(
                repo, visible_rules if clobbered and not before_stash else (), embedded=False).items()
                if any(disk == path or disk.startswith(path + "/") for path in clobbered)}
            live_rules = ({raw for row in index_rows if (raw := row.partition(b"\t")[2])
                           and (raw == local_excludes or is_ignore_path(raw))} if before_stash else None)
            skipped_rules = {raw: (mode, b"blob", oid) for raw, (tag, mode, oid) in flagged_rules.items()
                             if tag.upper() == b"S"}
            intermediate = "HEAD" if local_rules and via_head and target_ref != "HEAD" and not before_stash else ""
            local_paths = {raw: path.relative_to(repo).parts for path, raw in ((excludes, local_excludes), attributes) if raw}
            with ConfinedDirectory(repo) as root:
                spellings = {}
                if exposed := first_unignored(
                    git, repo, refs, ignored, excludes=excludes, local_excludes=local_excludes,
                    attributes=attributes, stash=stash if check_replay else None, landings=landings,
                    preclean=(intermediate, visible_rules), dependencies=dependencies, overwritten=overwritten,
                    skipped_rules=skipped_rules, before_stash=live_rules, assisted=assisted,
                    merge_heads=None if local_rules else merge_heads,
                    read_rule=lambda raw: _read_projection_rule(repo, root, raw, local_paths, spellings),
                ):
                    return (f"Git's next rules could expose ignored path {_rescue_preview(exposed)}; "
                            "move it outside the checkout or keep its ignore rule before retrying.")
    except InterruptedError:
        raise
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return f"Could not verify that Git will keep ignored files: {_rescue_preview(str(exc), 240)}."
    return ""


def _transition_collision_refusal(git, repo, inventory, collisions, *, capture=False):
    hits = dict(collisions.values())
    # Scope the ignored inventory to real disk names, not a folded approximation.
    if overlap := next(literal_rows(git, inventory, sorted(hits)), None):
        effect = "capture" if capture else "overwrite"
        return (f"Git may {effect} ignored path {_rescue_preview(overlap)}; "
                "move it outside the checkout before retrying.")
    if not capture and (dirs := sorted(name for name, directory in hits.items() if directory)):
        embedded = next((os.fsencode(name) for name in dirs if _has_git_marker(repo / name)), None)
        if embedded is None:
            rows = literal_rows(git, ("ls-files", "--others", "--exclude-standard", "-z"), dirs)
            embedded = next((raw[:-1] for raw in rows if raw.endswith(b"/")), None)
        if embedded is not None:
            return (f"Git may overwrite embedded Git checkout {_rescue_preview(embedded)}; "
                    "move it outside the checkout before retrying.")
    return ""


def _untracked_inventory(repo: pathlib.Path) -> list[bytes]:
    from ouroboros.update_channels import get_rescue_git_timeout_sec

    rc, raw, error = _go()._run_git_process_bounded(
        ["git", "ls-files", "--others", "--exclude-standard", "-z"], cwd=repo,
        env={**_go().host_git_env(), "LANGUAGE": "C"}, text=False, timeout=get_rescue_git_timeout_sec(),
    )
    stderr = error.decode("utf-8", "backslashreplace")
    detail = (stderr.strip() or f"exit {rc}") if rc else git_directory_scan_warning(stderr)
    if detail:
        raise ValueError(f"git ls-files failed: {detail}")
    rows = nul_git_rows(raw)
    if any(path.endswith(b"/") for path in rows):
        git, _ = _transition_git(repo)
        return _plain_inventory(repo, rows, git)
    return rows


def _disk_spelling(directory: ConfinedDirectory, name: str, spellings: dict) -> str:
    revision = directory.revision()
    if revision not in spellings:
        spellings[revision] = {entry for entry, _ in directory.entries(include_links=True)}
    entries = spellings[revision]
    if name in entries:
        return name
    # Git on macOS can precompose even -z output. A spelling alone cannot prove an alias.
    key = unicodedata.normalize("NFC", name)
    matches = [entry for entry in entries if unicodedata.normalize("NFC", entry) == key]
    if not matches:
        raise FileNotFoundError("source name was not found in its directory")
    if len(matches) != 1 or not native_name(matches[0]):
        raise ValueError("no unique on-disk spelling")
    return matches[0]


def _require_rescue_directory(parent: ConfinedDirectory, name: str, identity: tuple) -> None:
    with parent.child(name) as named:
        if named.revision()[:2] != identity:
            raise ValueError("source directory identity changed")


class _RescueFileProof(NamedTuple):
    parts: tuple[str, ...]
    directories: tuple[tuple, ...]
    identity: tuple
    revision: tuple[int, int, int, int]


def _rescue_file_revision(info: os.stat_result) -> tuple[int, int, int, int]:
    return info.st_size, info.st_mode, info.st_mtime_ns, info.st_ctime_ns


def _read_rescue_file(root: ConfinedDirectory, parts: tuple[str, ...], spellings: dict, remaining: int | None):
    """Read one regular entry and its proof; remaining=None samples metadata without reading file bytes."""
    with ExitStack() as held:
        parent, ancestors = root, []
        for part in parts[:-1]:
            name = _disk_spelling(parent, part, spellings)
            child = held.enter_context(parent.child(name))
            identity = child.revision()[:2]
            if part != name:
                _require_rescue_directory(parent, part, identity)
            ancestors.append((parent, name, identity))
            parent = child
        name = _disk_spelling(parent, parts[-1], spellings)
        # The supervisor can hold SQLite connections; use the confined, store-safe raw reader.
        stream, before = parent.open_for_read(name)
        with stream:
            identity = parent.identity(held=stream)
            if parts[-1] != name and parent.identity(parts[-1]) != identity:
                raise ValueError("source name addresses another file")
            if remaining is not None and before.st_size > remaining:
                return None
            data = stream.read(before.st_size + 1) if remaining is not None else b""
            if parent.identity(name) != identity:
                raise ValueError("source file identity changed")
            for entry in reversed(ancestors):
                _require_rescue_directory(*entry)
            revision = _rescue_file_revision(before)
            if ((remaining is not None and len(data) != before.st_size)
                    or revision != _rescue_file_revision(os.fstat(stream.fileno()))):
                raise ValueError("source file changed while it was open")
        exact = (*[entry[1] for entry in ancestors], name)
        proof = _RescueFileProof(exact, tuple(entry[2] for entry in ancestors), identity, revision)
        return proof, data, before


def _read_projection_rule(repo, root, raw, configured, spellings):
    parts = configured[raw] if raw in configured else _transition_parts(raw)
    if raw not in configured and repo.joinpath(*parts).is_symlink():
        return None  # Git does not follow per-directory ignore/attribute symlinks.
    captured = _read_rescue_file(root, parts, spellings, 12_000_000)
    if captured is None:
        raise ValueError(f"Ignore rules are too large: {_rescue_preview(raw)}")
    return captured[1]


def _write_rescue_file(root: pathlib.Path, created: set, parts: tuple[str, ...],
                       data: bytes, info: os.stat_result) -> None:
    # Reuse only the exact directory names this capture created, never an existing alias.
    parent = root
    for depth, name in enumerate(parts[:-1], 1):
        prefix = parts[:depth]
        child = parent / name
        if prefix not in created:
            child.mkdir(mode=0o700)
            if name not in os.listdir(parent):
                child.rmdir()
                raise ValueError("archive filesystem changed a directory name")
            created.add(prefix)
        parent = child
    dst = parent / parts[-1]
    # Prepare and prove source bytes first. Exclusive creation cannot replace a colliding entry.
    writer = dst.open("xb")
    try:
        with writer:
            if writer.write(data) != len(data):
                raise OSError("short write to rescue copy")
        if parts[-1] not in os.listdir(parent):
            raise ValueError("archive filesystem changed a file name")
        os.utime(dst, ns=(info.st_atime_ns, info.st_mtime_ns))
        dst.chmod(stat.S_IMODE(info.st_mode) & 0o777)
    except BaseException:
        dst.unlink(missing_ok=True)  # A failed file is not recoverable evidence.
        raise


def _rescue_file_problem(raw: bytes, exc: OSError | ValueError) -> str:
    detail = (exc.strerror if isinstance(exc, OSError) else None) or str(exc)
    return f"{_rescue_preview(raw)}: {_rescue_preview(detail)}"


def _verify_rescue_batch(repo: pathlib.Path, root_identity: tuple,
                         copied: list[tuple[bytes, tuple[str, ...], _RescueFileProof]]) -> str:
    """After the last archive write, reopen source paths one by one, comparing metadata only."""
    with ConfinedDirectory(repo) as root:
        if root.revision()[:2] != root_identity:
            return "Source checkout directory changed during rescue copy."
        spellings = {}
        for raw, parts, proof in copied:
            try:
                observed, _, _ = _read_rescue_file(root, parts, spellings, None)
                if observed.parts != proof.parts or observed.directories != proof.directories:
                    raise ValueError("source path or parent directory changed after reading")
                if observed.identity != proof.identity:
                    raise ValueError("source file was replaced after reading")
                if observed.revision != proof.revision:
                    raise ValueError("source size, mode or timestamps changed after reading")
            except InterruptedError:
                raise
            except (OSError, ValueError) as exc:
                return f"Source could not be verified after copying: {_rescue_file_problem(raw, exc)}"
    return ""


def _copy_untracked_for_rescue(dst_root: pathlib.Path, max_files: int = _RESCUE_MAX_FILES,
                                max_total_bytes: int = _RESCUE_MAX_BYTES) -> Dict[str, Any]:
    out: Dict[str, Any] = {"copied_files": 0, "skipped_files": 0, "copied_bytes": 0, "truncated": False}
    repo = _go().REPO_DIR
    spellings, created = {}, set()
    copied: list[tuple[bytes, tuple[str, ...], _RescueFileProof]] = []
    try:
        if not (rows := _untracked_inventory(repo)):
            return out
        dst_root.mkdir(mode=0o700)
        with ConfinedDirectory(repo) as root:
            root_identity = root.revision()[:2]
            for raw in rows:
                try:
                    parts = tuple(os.fsdecode(raw).split("/"))  # '/' is Git's wire separator, including on Windows.
                    if not all(native_name(part) and part != ".git" for part in parts):
                        raise ValueError("invalid untracked path")
                    if out["copied_files"] >= max_files:
                        out.update(truncated=True, detail=f"file limit at {_rescue_preview(raw)}")
                        break
                    result = _read_rescue_file(root, parts, spellings, max_total_bytes - out["copied_bytes"])
                    if result is None:
                        out.update(truncated=True, detail=f"byte limit at {_rescue_preview(raw)}")
                        break
                    proof, data, info = result
                    _write_rescue_file(dst_root, created, proof.parts, data, info)
                    copied.append((raw, parts, proof))
                    out["copied_files"] += 1
                    out["copied_bytes"] += len(data)
                except InterruptedError:
                    raise
                except (OSError, ValueError) as exc:
                    out["skipped_files"] += 1
                    out.setdefault("detail", _rescue_file_problem(raw, exc))
        # Keep successfully written files even if a later recheck finds a newer source.
        # All ordinary destructive callers already refuse this incomplete rescue.
        spellings.clear()
        if copied and (error := _verify_rescue_batch(repo, root_identity, copied)):
            out["error"] = error
        elif not out["skipped_files"] and not out["truncated"]:
            # Source metadata checks cannot see a new path or a change in Git visibility.
            final_rows = _untracked_inventory(repo)
            before, after = set(rows), set(final_rows)
            if changed := min(before ^ after, default=None):
                out["error"] = f"Untracked inventory changed during rescue copy at {_rescue_preview(changed)}."
            elif len(final_rows) != len(rows):
                out["error"] = "Git returned duplicate paths while verifying the untracked rescue inventory."
    except InterruptedError:
        raise
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        out["error"] = _rescue_preview(str(exc), limit=240)
    return out


def _create_rescue_snapshot(branch: str, reason: str,
                             repo_state: Dict[str, Any], *,
                             link_evolution: bool = True) -> Dict[str, Any]:
    now = datetime.datetime.now(datetime.timezone.utc)
    ts = now.strftime("%Y%m%d_%H%M%S")
    rescue_dir = _go().DRIVE_ROOT / "archive" / "rescue" / f"{ts}_{uuid.uuid4().hex[:8]}"
    rescue_dir.mkdir(mode=0o700, parents=True)

    info: Dict[str, Any] = {
        "ts": now.isoformat(),
        "target_branch": branch,
        "reason": reason,
        "current_branch": repo_state.get("current_branch"),
        "dirty_count": len(repo_state.get("dirty_lines") or []),
        "unpushed_count": len(repo_state.get("unpushed_lines") or []),
        "warnings": list(repo_state.get("warnings") or []),
        "path": str(rescue_dir),
    }

    rc_status, status_txt, status_error = _go().rescue_git_capture(
        ["git", "status", "--porcelain"]
    )
    if rc_status == 0:
        _go().atomic_write_text(rescue_dir / "status.porcelain.txt",
                          status_txt + ("\n" if status_txt else ""))
    else:
        info["warnings"].append(
            f"snapshot_status_error:{status_error or f'git status exited {rc_status} without stderr'}"
        )

    # changes.diff must survive BYTES end-to-end: on an unmerged index it is the
    # ONLY carrier of in-progress resolutions, and text-mode capture would corrupt
    # non-UTF-8 content into U+FFFD. The flag tail pins away operator config that
    # reshapes diff output into something `git apply` cannot re-apply: external
    # diff drivers (--no-ext-diff), textconv filters (--no-textconv), colour
    # escapes (--no-color) and prefix rewrites (--src-prefix/--dst-prefix beat
    # diff.noprefix). GIT_DIFF_OPTS is dropped from the environment because it
    # can carry a context-width override that beats the flags.
    try:
        from ouroboros.update_channels import get_rescue_git_timeout_sec

        capture_env = {k: v for k, v in os.environ.items() if k != "GIT_DIFF_OPTS"}
        capture_env = _go().host_git_env(capture_env)
        diff_rc, diff_stdout, diff_stderr = _go()._run_git_process_bounded(
            ["git", "diff", "--binary", "--no-ext-diff", "--no-textconv", "--no-color",
             "--src-prefix=a/", "--dst-prefix=b/", "HEAD"],
            cwd=_go().REPO_DIR,
            env=capture_env,
            text=False,
            timeout=get_rescue_git_timeout_sec(),
        )
        if diff_rc == 0:
            _go()._atomic_write_bytes(rescue_dir / "changes.diff", diff_stdout or b"")
        else:
            raw_error = diff_stderr or b""
            info["diff_error"] = (
                raw_error.decode("utf-8", "replace").strip()
                if isinstance(raw_error, bytes)
                else str(raw_error).strip()
            ) or "git diff failed"
    except Exception as diff_exc:
        log.warning("Rescue diff capture failed", exc_info=True)
        info["diff_error"] = repr(diff_exc)

    # Also capture tracked changes as a real, recoverable git object so recovery
    # is `git stash apply <sha>` / `git checkout <ref> -- .` rather than only a
    # loose diff file. `git stash create` snapshots staged+unstaged tracked
    # changes (it omits untracked files, which the copy below preserves). Purely
    # additive: failure here never blocks the reset and the diff/untracked copy
    # remain the primary recovery artifacts.
    rc_stash, stash_sha, stash_err = _go().rescue_git_capture(["git", "stash", "create", f"rescue:{reason}"])
    stash_sha = stash_sha.strip()
    if rc_stash != 0:
        # rc==0 with an empty sha is LEGITIMATE (nothing to stash / untracked-only
        # dirt); a nonzero rc — e.g. "needs merge" on an unmerged index — is
        # disclosed instead of silently omitting rescue_ref.
        info["rescue_stash_error"] = stash_err or "git stash create failed"
    elif stash_sha:
        ref_name = f"refs/rescue/{rescue_dir.name}"
        rc_ref, _, ref_err = _go().rescue_git_capture(["git", "update-ref", ref_name, stash_sha])
        if rc_ref == 0:
            info["rescue_ref"] = ref_name
            info["rescue_commit"] = stash_sha
        else:
            info["rescue_ref_error"] = ref_err or "git update-ref failed"

    # Merge topology (best-effort): an in-progress merge cannot be stash-captured,
    # so record MERGE_HEAD, the unmerged index entries, and the merge message —
    # together with changes.diff (a plain worktree-vs-HEAD diff that DOES carry
    # in-progress resolutions) they make the merge state operator-recoverable.
    try:
        rc_mh, merge_head, mh_error = _go().rescue_git_capture(
            ["git", "rev-parse", "-q", "--verify", "MERGE_HEAD"]
        )
        if rc_mh == 0 and merge_head.strip():
            info["merge_head"] = merge_head.strip()
            rc_u, unmerged_txt, unmerged_error = _go().rescue_git_capture(
                ["git", "ls-files", "-u"]
            )
            if rc_u == 0 and unmerged_txt:
                _go().atomic_write_text(rescue_dir / "unmerged.txt", unmerged_txt + "\n")
                # Unique conflicted PATHS (stage 1/2/3 rows collapse to one path).
                info["unmerged_count"] = len({
                    ln.split("\t", 1)[-1] for ln in unmerged_txt.splitlines() if ln.strip()
                })
            elif rc_u != 0:
                info["warnings"].append(
                    f"unmerged_index_error:{unmerged_error or f'git ls-files exited {rc_u} without stderr'}"
                )
            # --git-path: in a linked worktree .git is a FILE, so a naive
            # .git/MERGE_MSG probe would silently drop the message.
            rc_p, msg_rel, msg_path_error = _go().rescue_git_capture(
                ["git", "rev-parse", "--git-path", "MERGE_MSG"]
            )
            if rc_p != 0:
                info["warnings"].append(
                    f"merge_msg_path_error:{msg_path_error or f'git rev-parse exited {rc_p} without stderr'}"
                )
            merge_msg_path = (_go().REPO_DIR / msg_rel) if rc_p == 0 and msg_rel else (
                _go()._git_dir() / "MERGE_MSG"
            )
            if merge_msg_path.is_file():
                _go().atomic_write_text(rescue_dir / "merge_msg.txt",
                                  merge_msg_path.read_text(encoding="utf-8", errors="replace"))
        elif rc_mh != 1 or bool(mh_error.strip()):
            info["warnings"].append(
                f"merge_head_error:{mh_error or f'git rev-parse exited {rc_mh} without stderr'}"
            )
    except Exception as exc:
        log.warning("Failed to capture merge topology into rescue snapshot", exc_info=True)
        info["warnings"].append(f"merge_topology_error:{exc!r}")

    untracked_meta = _go()._copy_untracked_for_rescue(rescue_dir / "untracked")
    info["untracked"] = untracked_meta

    unpushed_lines = [ln for ln in (repo_state.get("unpushed_lines") or []) if str(ln).strip()]
    if unpushed_lines:
        _go().atomic_write_text(rescue_dir / "unpushed_commits.txt",
                          "\n".join(unpushed_lines) + "\n")

    _go().atomic_write_text(rescue_dir / "rescue_meta.json",
                      json_dumps_utf8(info, ensure_ascii=False, indent=2))
    if link_evolution:
        _go()._link_rescue_to_evolution_transaction(info, reason)
    return info


def checked_update_rescue(branch: str, reason: str, *, repo_state: dict | None = None,
                          link_evolution: bool = False) -> tuple[str, str]:
    """Return a recovery path and any capture gap before an ordinary destructive step."""
    try:
        if repo_state is None:
            repo_state = _go()._collect_repo_sync_state()
        if warning := next((str(w) for w in repo_state.get("warnings", ())
                            if str(w).startswith("status_error:")), ""):
            return "", warning
        snapshot = _go()._create_rescue_snapshot(branch, reason, repo_state, link_evolution=link_evolution)
        path = str(snapshot.get("path") or "")
        error = (snapshot.get("error") or snapshot.get("diff_error") or _go()._rescue_untracked_incomplete(snapshot)
                 or ("" if path else "Rescue snapshot returned no recovery path."))
        return path, str(error)
    except InterruptedError:
        raise
    except Exception as exc:
        return "", _rescue_preview(str(exc), 240)


def _link_rescue_to_evolution_transaction(rescue_info: Dict[str, Any], reason: str) -> None:
    """Attach rescue recovery pointers to the active evolution transaction."""
    try:
        from supervisor.evolution_lifecycle import link_evolution_rescue

        linked = link_evolution_rescue(pathlib.Path(_go().DRIVE_ROOT), rescue_info)
        if not linked:
            return
        _go().append_jsonl(
            pathlib.Path(_go().DRIVE_ROOT) / "logs" / "supervisor.jsonl",
            {
                "ts": _go().utc_now_iso(),
                "type": "evolution_transaction_rescue_linked",
                "reason": reason,
                "transaction_id": linked.get("transaction_id"),
                "task_id": linked.get("task_id"),
                "rescue_ref": linked.get("rescue_ref"),
                "rescue_path": linked.get("rescue_path"),
            },
        )
    except Exception:
        log.debug("Failed to link rescue snapshot to evolution transaction", exc_info=True)


def rescue_before_destructive_rollback(reason: str, *, context: str = "rollback") -> Dict[str, Any]:
    """Best-effort rescue snapshot before a destructive managed-update step.

    Returns a pointer ``{path, ref, ts}`` on capture, ``{}`` when the tree is
    clean and no merge is in progress — nothing to rescue, so a replayed
    ``rolling_back`` boot stays idempotent — and ``{"error": ...}`` on failure.
    A git-status failure counts as a DIRTY tree: an unreadable tree is rescued,
    not skipped. ``context`` only labels the durable reason (``rollback`` →
    ``managed_update_rollback:*``, anything else → ``managed_update_rescue:*``,
    e.g. the boot re-materialization path). FAIL-OPEN by owner decision
    (2026-08-10, 4=A): failures never block the rollback — they are logged and
    returned as the typed ``error`` marker. One durable supervisor.jsonl line
    records the capture (or its failure) before the destructive step; that
    write itself never branches the flow. The snapshot is NOT linked to the
    active evolution transaction — it documents a managed-update rollback, and
    the link would flip a live evolution cycle to "abandoned". Transaction
    bookkeeping stays with the caller (update_merge); this helper only talks to
    git and the supervisor log."""
    try:
        rc_status, dirty, status_error = _go().rescue_git_capture(
            ["git", "status", "--porcelain"]
        )
        rc_mh, merge_head, merge_head_error = _go().rescue_git_capture(
            ["git", "rev-parse", "-q", "--verify", "MERGE_HEAD"]
        )
        merge_in_progress = rc_mh == 0 and bool(merge_head.strip())
        merge_absent = rc_mh == 1 and not merge_head_error.strip()
        if rc_status == 0 and not dirty.strip() and merge_absent:
            return {}
        repo_state = _go()._collect_repo_sync_state()
        warnings = repo_state.setdefault("warnings", [])
        if rc_status != 0:
            warnings.append(
                f"rollback_status_error:{status_error or f'git status exited {rc_status} without stderr'}"
            )
        if not merge_in_progress and not merge_absent:
            warnings.append(
                f"merge_head_error:{merge_head_error or f'git rev-parse exited {rc_mh} without a merge head'}"
            )
        branch = str(repo_state.get("current_branch") or _go().BRANCH_DEV)
        prefix = "managed_update_rollback" if context == "rollback" else "managed_update_rescue"
        info = _go()._create_rescue_snapshot(
            branch, f"{prefix}:{reason}", repo_state, link_evolution=False,
        )
        result: Dict[str, Any] = {
            "path": str(info.get("path") or ""),
            "ref": str(info.get("rescue_ref") or ""),
            "ts": str(info.get("ts") or ""),
        }
        warnings = list(info.get("warnings") or [])
        if incomplete := _rescue_untracked_incomplete(info):
            warnings.append(f"untracked_rescue_incomplete:{incomplete}")
        event = {
            "ts": _go().utc_now_iso(), "type": "managed_update_rescue_captured",
            "reason": reason, "rescue_path": result["path"],
            **({"rescue_ref": result["ref"]} if result["ref"] else {}),
            **({"warnings": warnings} if warnings else {}),
        }
    except Exception as exc:
        log.warning(
            "rescue before destructive rollback failed (rollback continues)", exc_info=True
        )
        result = {"error": repr(exc)}
        event = {"ts": _go().utc_now_iso(), "type": "managed_update_rescue_failed",
                 "reason": reason, "error": repr(exc)}
    try:
        if not _go().append_jsonl(_go().DRIVE_ROOT / "logs" / "supervisor.jsonl", event):
            log.warning(
                "rescue disclosure could not be written to supervisor.jsonl "
                "(rescue itself is at %s)", result.get("path") or "<none>",
            )
    except Exception:
        log.warning("rescue disclosure raised (continuing)", exc_info=True)
    return result


def rescue_into_tx(tx: Dict[str, Any], *, key: str, reason: str, context: str,
                   writer) -> Dict[str, Any]:
    """Take a pre-destructive rescue and record its outcome in the update tx.

    A captured pointer lands under *key* as ``{path, ref?, ts, reason, count}``
    and is persisted via *writer* (``update_merge.write_update_tx``) BEFORE the
    caller's destructive step — the persisted pointer doubles as the replay
    guard against duplicate rescues. ``count`` increments when a previous
    pointer is overwritten (each re-materialization takes a fresh rescue), so
    the objective renderer can honestly say "latest of N". A capture failure is
    recorded in-memory under ``<key>_error`` for the caller's terminal event and
    is NOT persisted, so a retried rollback re-attempts the rescue. Fail-open
    throughout: a failed tx write is logged and never blocks the caller."""
    rescue_info = _go().rescue_before_destructive_rollback(reason, context=context)
    if rescue_info.get("path"):
        prior = tx.get(key)
        count = (int(prior.get("count") or 1) + 1) if isinstance(prior, dict) else 1
        pointer = {"path": rescue_info["path"], "ts": rescue_info.get("ts") or "",
                   "reason": reason, "count": count}
        if rescue_info.get("ref"):
            pointer["ref"] = rescue_info["ref"]
        tx[key] = pointer
        try:
            writer(tx)
        except Exception:
            log.warning("could not persist the %s rescue pointer into the update tx",
                        key, exc_info=True)
    elif rescue_info.get("error"):
        tx[f"{key}_error"] = str(rescue_info["error"])
    return rescue_info


def _atomic_write_bytes(path: pathlib.Path, data: bytes) -> None:
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_bytes(data)
    tmp.replace(path)


def _rescue_untracked_incomplete(rescue_info: Dict[str, Any]) -> str:
    """Return a human-readable reason when untracked rescue capture is incomplete."""
    meta = rescue_info.get("untracked")
    if not isinstance(meta, dict):
        return ""
    if error := meta.get("error"):
        reason = str(error)
    elif meta.get("truncated"):
        reason = "untracked rescue copy was truncated"
    elif skipped := int(meta.get("skipped_files") or 0):
        reason = f"{skipped} untracked file(s) were skipped"
    else:
        return ""
    if not error and meta.get("detail"):
        reason += f": {meta['detail']}"
    return (f"{reason.rstrip('.')}. Rescue can copy up to {_RESCUE_MAX_FILES} untracked files and "
            f"{_RESCUE_MAX_BYTES // 1_000_000} MB total. Move files that could not be copied outside the checkout before retrying")
