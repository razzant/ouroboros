"""Managed-update merge planning and live materialization (P2), split out of
``supervisor/update_merge.py`` (module-size discipline; the split is re-cut
from the update-flow redesign's two-module form, not the pre-redesign shape).

Owns the isolated temp-worktree dry-run planner, the durable clean-plan merge
commit builder, and the live assisted-merge materializer — the three insertion
points of the carrier-aware span resolver (``supervisor/update_carriers.py``,
owner-ratified spec §1.9-10 / v7next answers 5.12-5.14=A). The parent keeps the
tx marker, lock, rollback and boot-recovery primitives and re-exports every
name here, so ``supervisor.update_merge`` stays the one public surface.

Binding discipline (the module-handle rule the git_ops split pinned): candidate
primitives are read through the ``supervisor.update_candidate`` module object
(``_uc.X``) and the parent's own members through the call-time ``_um()`` handle
— never from-imports, which would freeze the binding this module saw at import
time and silently kill the test surface that monkeypatches those names on their
owner modules (e.g. ``update_merge.managed_update_constitution_present``,
``update_candidate.worktree_snapshot_tree``)."""

from __future__ import annotations

import os
import stat
import subprocess
from functools import cache
from itertools import product
from math import prod
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from ouroboros.git_observation import git_directory_scan_warning, local_git_objects, nul_git_rows
from supervisor import git_ops as _g
from supervisor import update_candidate as _uc
from supervisor.update_carriers import resolve_carrier_conflicts


def _um():
    """The parent module, read at call time.

    ``supervisor.update_merge`` owns ``managed_update_constitution_present``
    and tests monkeypatch it on the parent. Reading it through the module keeps
    one binding; a from-import here would freeze the value this module saw at
    import time."""
    from supervisor import update_merge

    return update_merge


def _build_clean_merge_commit(
    tmp_wt: str,
    base_sha: str,
    target_sha: str,
    *,
    fast_forwardable: bool,
    local_dirty_count: int,
    write_git: Callable[..., Tuple[int, str, str]],
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Build the durable merge commit for a CLEAN plan inside the temp worktree.

    Owner decision (2026-08, Q1=C): local dirty work NEVER enters committed
    history on a clean auto-update. The commit merges the reviewed HEAD (base)
    and the official target only; the apply path stashes dirty work and
    restores it as uncommitted content after the update. clean(snapshot,
    target) implies clean(base, target) for ordinary hunk overlaps, but
    file/directory-type collisions CAN break the implication — a conflicting
    base re-merge is returned as ``{"base_conflicts": [...]}`` so the caller
    routes it to the assisted lane. Returns (merge_commit, failure|None). The planner
    supplies its custody-aware Git writer, including for nested carrier writes."""
    if local_dirty_count:
        if fast_forwardable:
            # Base is an ancestor of the target: pure official history,
            # no merge commit needed at all.
            return target_sha, None
        rc_r, _ro, reset_error = write_git(["git", "-C", tmp_wt, "reset", "--hard", base_sha])
        if rc_r != 0:
            return "", {"error": reset_error or "could not reset plan worktree to base"}
        rc_bm, _bo, base_merge_error = write_git(
            ["git", *_uc._MERGE_NEUTRAL_FLAGS, "-C", tmp_wt, "merge", "--no-commit", "--no-ff", target_sha]
        )
        if rc_bm == 1:
            rc_u, unmerged_out, _ue = _uc._git_run(
                ["git", "-C", tmp_wt, "diff", "--name-only", "--diff-filter=U"]
            )
            base_conflicts = (
                [ln.strip() for ln in unmerged_out.splitlines() if ln.strip()]
                if rc_u == 0 else []
            )
            if not base_conflicts:
                return "", {"error": base_merge_error or "base merge failed without an inventory"}
            # Carrier engine insertion point 2 of 3 (spec §1.9-10, owner batch
            # №8 answer 6=A): the base re-merge, applied BEFORE write-tree. A
            # base conflict confined to declared version-carrier spans adopts
            # the official side of the span and stays on the clean path;
            # anything else routes to the assisted lane exactly as before.
            resolution = resolve_carrier_conflicts(tmp_wt, base_conflicts, prefer="theirs", stage_git=write_git)
            carrier_resolved = set(resolution["resolved"])
            remaining = [path for path in base_conflicts if path not in carrier_resolved]
            if remaining:
                return "", {"base_conflicts": remaining}
        elif rc_bm != 0:
            return "", {"error": base_merge_error or "clean base merge unexpectedly failed"}
    # Q8 is unconditional on BOTH lanes: project VERSION + mechanical carrier
    # tokens inside the temp worktree before serializing the merge commit, so a
    # clean divergence can never ship the fork's version token. Typed failure —
    # never a silently half-projected commit.
    ok_p, _p_note, p_error = _uc.project_version_carriers(target_sha, cwd=tmp_wt, write_git=write_git)
    if not ok_p:
        return "", {"error": f"carrier projection failed: {p_error}"}
    rc_mt, merged_tree, _mte = write_git(["git", "-C", tmp_wt, "write-tree"])
    if rc_mt != 0 or not merged_tree:
        return "", {"error": "could not build merged tree"}
    rc_mc, built, commit_error = write_git([
        "git", "commit-tree", merged_tree,
        "-p", base_sha, "-p", target_sha,
        "-m", f"Merge official Ouroboros update {target_sha[:12]} (auto)",
    ])
    if rc_mc != 0 or not built:
        return "", {"error": commit_error or "could not build merge commit"}
    return built, None


def _release_planning_worktree(tmp_wt: str, ended: bool) -> None:
    """Release exactly this registration then its folder, only with custody of every writer settled."""
    import shutil

    from ouroboros.worktree_removal import remove_worktree_registration

    if not ended:
        _g.log.warning("Update-planning worktree %s kept: the end of the Git that wrote into it is not proven", tmp_wt)
        return

    def tracked(args, timeout=None):
        return _g.git_capture(["git", *args], timeout=timeout, require_settled=True)

    why = remove_worktree_registration(_g.REPO_DIR, tmp_wt, git=tracked, override_initializing=True)
    if why:
        _g.log.warning("Update-planning worktree %s kept (Git still lists it): %s", tmp_wt, why)
        return
    shutil.rmtree(os.path.dirname(tmp_wt), ignore_errors=True)


_RULE_VIEW_LIMIT = 16  # Independently cover each rule ancestry in the same set of views.
_RULE_MARKER_WIDTH = 32  # Different from Git's default; reject any literal copy of our framing.
_RULE_HUNK_MARKERS = {
    marker * _RULE_MARKER_WIDTH + label: marker
    for marker, label in ((b"<", b" local"), (b"|", b" base"), (b"=", b""), (b">", b" incoming"))
}


def _rule_choice_slots(paths, *, count_choices=None) -> tuple[dict[bytes, int], list[bytes]]:
    """Pack choices along each ancestry. A slot plus one is its stride through the shared views."""
    from supervisor.git_ignore_transition import _fold_path, is_attribute_path, is_ignore_path
    from supervisor.git_ops_rescue import _transition_git, _transition_rule_file

    repo = Path(_g.REPO_DIR).resolve()
    git, env = _transition_git(repo)
    _, excludes = _transition_rule_file(git, repo, env, "core.excludesFile", "ignore")
    _, attributes = _transition_rule_file(git, repo, env, "core.attributesFile", "attributes")
    configured = tuple(_fold_path(raw) for raw in (excludes, attributes) if raw)
    groups: dict[str, list[bytes]] = {}
    for raw in sorted(paths):
        name = _fold_path(raw)
        global_rule = any(name == rule or name.startswith(rule + "/") or rule.startswith(name + "/")
                          for rule in configured)
        if global_rule or is_ignore_path(raw) or is_attribute_path(raw):
            scope = "" if global_rule else name.rpartition("/")[0]
            groups.setdefault(scope, []).append(raw)

    slots, used, unproved = {}, {}, []
    for scope, names in sorted(groups.items()):
        parts = scope.split("/") if scope else ()
        inherited = prod(used.get("/".join(parts[:depth]), 1) for depth in range(len(parts)))
        stride = inherited
        for raw in names:
            count, complete = count_choices(raw) if count_choices else (2, True)
            fits = stride * count <= _RULE_VIEW_LIMIT
            if not complete or not fits:
                # An empty path denotes repository-wide uncertainty. The late guard
                # checks the real ignored inventory there, or only below this scope.
                unproved.append(raw.rpartition(b"/")[0] if scope else b"")
            if fits:
                slots[raw] = stride - 1
                stride *= count
        used[scope] = stride // inherited
    return slots, unproved


def _resolved_rule_hunk_choices(framed: bytes, actual: bytes, conflicts: int) -> tuple[bytes, ...] | None:
    """Translate only merge-file's own frames, witnessing every other line in the real merge."""
    generated, observed = framed.split(b"\n"), actual.split(b"\n")
    if len(generated) != len(observed):
        return None
    sections = [([],)]
    current = sections[0][0]
    width, seen = 0, 0
    for line, real in zip(generated, observed):
        marker = _RULE_HUNK_MARKERS.get(line.removesuffix(b"\r"))
        if marker is None:
            if line != real:
                return None
            if current is not None:
                current.append(line)
            continue
        real = real.removesuffix(b"\r")
        size = len(real) - len(real.lstrip(marker))
        suffix = real[size:]
        if marker == b"<":
            if width:
                return None
            width = size
            seen += 1
            sections.append(([], []))
            current = sections[-1][0]
        framed_line = suffix == b"" if marker == b"=" else suffix.startswith(b" ")
        if not width or size != width or not framed_line:
            return None
        if marker == b"|":
            current = None
        elif marker == b"=":
            current = sections[-1][1]
        elif marker == b">":
            width = 0
            sections.append(([],))
            current = sections[-1][0]
    if width or seen != conflicts:
        return None
    return tuple(b"\n".join(line for section in choice for line in section) for choice in product(*sections))


def _conflicted_rule_hunks(tmp_wt, tree, path, stages, write_git, merge_style_args):
    """Return ordinary per-hunk resolutions plus their stage data, or unproved when replay differs."""
    import tempfile

    regular = (b"100644", b"100755")
    if any(stage not in stages or stages[stage][0] not in regular for stage in (b"2", b"3")):
        return (), ()  # Only whole-sided choices for deletion and type conflicts.
    base = stages.get(b"1")
    oids = (stages[b"2"][1], base[1] if base and base[0] in regular else b"", stages[b"3"][1])
    names = [oid.decode("ascii") for oid in oids] + [f"{tree}:{os.fsdecode(path)}"]
    contents = []
    with local_git_objects():
        for name in names:
            if not name:
                contents.append(b"")  # Git's add/add common base.
                continue
            rc, data, error = _uc._git_run(["git", "-C", tmp_wt, "cat-file", "blob", name], text=False)
            if rc or error:
                return None, ()
            contents.append(data)
    ours, ancestor, theirs, actual = contents
    if actual in (ours, theirs) and not any(line.startswith(b"<") for line in actual.split(b"\n")):
        return (), ()  # Whole side, without a possible Git conflict opener.
    if (base and not oids[1]) or any(
            line.removesuffix(b"\r") in _RULE_HUNK_MARKERS for data in contents[:3] for line in data.split(b"\n")):
        return None, ()
    style_args = merge_style_args()
    if style_args is None:
        return None, ()
    # Lifetime follows the enclosing planning worktree's writer custody.
    scratch = Path(tempfile.mkdtemp(prefix="rule-hunks-", dir=Path(tmp_wt).parent))
    inputs = [scratch / label for label in ("local", "base", "incoming")]
    for name, data in zip(inputs, (ours, ancestor, theirs)):
        name.write_bytes(data)
    rc, framed, error = write_git(["git", "-C", tmp_wt, "merge-file", "-p", *style_args,
                                  f"--marker-size={_RULE_MARKER_WIDTH}", "-L", "local", "-L", "base", "-L",
                                  "incoming", *map(str, inputs)], text=False)
    if error or not 1 <= rc <= _RULE_VIEW_LIMIT.bit_length() - 1:
        return None, ()
    return _resolved_rule_hunk_choices(framed, actual, rc), (ours, theirs)


def _project_rule_choices(tmp_wt, tree, paths, write_git):
    """Check whole sides as well as combinations taken from the actual merge's conflicting hunks."""
    options = {}

    @cache
    def merge_style_args():
        rc, style, error = _uc._git_run(["git", "-C", tmp_wt, "config", "--get", "merge.conflictStyle"])
        if rc == 1 and not error:
            return ()
        if rc or error:
            return None
        style = style.lower()
        if style == "merge":
            return ()
        return (f"--{style}",) if style in ("diff3", "zdiff3") else None

    def load(path):
        stages = paths[path]
        whole = [stages.get(stage) for stage in (b"2", b"3")]
        hunks, side_bytes = _conflicted_rule_hunks(tmp_wt, tree, path, stages, write_git, merge_style_args)
        # Keep unmaterialized hunk bytes until the ancestry's choice budget is known.
        options[path] = list(dict.fromkeys(whole + [data for data in (hunks or ()) if data not in side_bytes]))
        return len(options[path]), hunks is not None

    slots, unproved = _rule_choice_slots(paths, count_choices=load)
    if not slots:
        return (), unproved
    for path in slots:
        for index, choice in enumerate(options[path]):
            if isinstance(choice, bytes):
                rc, blob, _ = write_git(["git", "-C", tmp_wt, "hash-object", "-w", "--stdin", "--no-filters"],
                                        input_data=choice, text=False)
                blob = blob.strip()
                if rc or len(blob) != len(tree):
                    raise ValueError(f"could not store a conflicted rule projection (Git exit {rc})")
                options[path][index] = (paths[path][b"2"][0], blob)

    # Reuse the normalized scratch index; it has no remaining consumers.
    removals = [b"0 " + b"0" * len(tree) + b"\t" + path for path in slots]
    packed = [(path, slot + 1, options[path]) for path, slot in slots.items()]
    sides = []
    for view in range(max(stride * len(choices) for _path, stride, choices in packed)):
        entries = removals.copy()
        for path, stride, choices in packed:
            if entry := choices[view // stride % len(choices)]:
                mode, blob = entry
                entries.append(mode + b" " + blob + b"\t" + path)
        rc, _, _ = write_git(["git", "-C", tmp_wt, "update-index", "-z", "--index-info"],
                             input_data=b"\0".join(entries) + b"\0", text=False)
        if rc:
            raise ValueError(f"could not overlay conflicted ignore rules (Git exit {rc})")
        rc, side, _ = write_git(["git", "-C", tmp_wt, "write-tree"])
        if rc or not side:
            raise ValueError(f"could not write the ignore-rule side (Git exit {rc})")
        sides.append(side)
    return tuple(dict.fromkeys(sides)), unproved


def _carrier_write_paths(tmp_wt: str, target_sha: str) -> list[bytes]:
    """Live Q8 can write carriers even when the disposable merged index leaves them absent."""
    from ouroboros.tools.release_sync import CARRIER_SPAN_PATHS

    rc, rows, _ = _uc._git_run(
        ["git", "-C", tmp_wt, "ls-tree", "--full-tree", "-z", target_sha, "--", "VERSION"], text=False)
    if rc:
        raise ValueError(f"Could not verify the target's VERSION carrier (Git exit {rc}).")
    return [os.fsencode(path) for path in sorted(CARRIER_SPAN_PATHS)] if rows else []


def _ignored_merge_projection(tmp_wt: str, write_git) -> dict[str, Any]:
    """Capture the disposable merge's tracked paths and rule choices, not the live M0."""
    rc, rows, _ = _uc._git_run(["git", "-C", tmp_wt, "ls-files", "--unmerged", "-z"], text=False)
    if rc:
        raise ValueError(f"could not read the merged index (Git exit {rc})")
    paths: dict[bytes, dict[bytes, tuple[bytes, bytes]]] = {}
    for row in nul_git_rows(rows):
        header, _, path = row.partition(b"\t")
        mode, oid, stage = header.split()
        if not path or stage not in (b"1", b"2", b"3"):
            raise ValueError("Git returned an invalid unmerged index entry")
        oid_len = len(oid)
        paths.setdefault(path, {})[stage] = (mode, oid)
    if not paths:
        raise ValueError("Git returned no unresolved entries for a conflicting merge")
    worktree_paths, updates, displaced = [], [], []
    for path, tips in sorted(paths.items()):
        modes = {mode for stage, (mode, _) in tips.items() if stage != b"1"}
        if modes == {b"160000"}:
            # An uninitialized submodule directory cannot tell Git its HEAD; only its path and mode matter here.
            _, oid = tips[b"2"] if b"2" in tips else tips[b"3"]
            updates.extend([b"0 " + b"0" * len(oid) + b"\t" + path, b"160000 " + oid + b"\t" + path])
            continue
        try:
            directory = stat.S_ISDIR(os.lstat(os.path.join(tmp_wt, os.fsdecode(path))).st_mode)
        except (FileNotFoundError, NotADirectoryError):
            directory = False
        if not directory and b"160000" not in modes:
            worktree_paths.append(path)
            continue
        # Leave any merged children intact, and still check the unresolved leaf for collisions.
        displaced.append(path)
        updates.append(b"0 " + b"0" * oid_len + b"\t" + path)
    if updates:
        rc, _, _ = write_git(["git", "-C", tmp_wt, "update-index", "-z", "--index-info"],
                             input_data=b"\0".join(updates) + b"\0", text=False)
        if rc:
            raise ValueError(f"could not project conflicted entry types (Git exit {rc})")
    # Only normalize remaining conflicts. A rebuilt index would miss paths force-added by a parent;
    # a whole-tree add could refresh otherwise resolved gitlinks from the disposable worktree.
    if worktree_paths:
        rc, _, _ = write_git(["git", "--literal-pathspecs", "-C", tmp_wt, "add", "-u",
                              "--pathspec-from-file=-", "--pathspec-file-nul"],
                             input_data=b"\0".join(worktree_paths) + b"\0", text=False)
        if rc:
            raise ValueError(f"could not project unmerged paths (Git exit {rc})")
    rc, tree, _ = write_git(["git", "-C", tmp_wt, "write-tree"])
    if rc or not tree:
        raise ValueError(f"could not build the merged tree projection (Git exit {rc})")
    sides, unproved = _project_rule_choices(tmp_wt, tree, paths, write_git)
    return {"_ignored_merge_tree": tree, "_ignored_conflict_trees": sides,
            "_ignored_displaced_paths": tuple(dict.fromkeys(displaced + unproved))}


# Local-only commits worth scanning with ``git cherry`` before giving up on the
# duplicate probe. Past this size the scan costs more than its disclosure is worth.
_DUPLICATE_SCAN_CAP = 500


def detect_duplicate_local_commits(
    base_sha: str, target_sha: str, *, cwd: Optional[str] = None
) -> Dict[str, Any]:
    """Local-only commits whose diff already exists on the target side under another hash.

    Managed updates conflict when upstream re-lands commits that are already local:
    a rebased or squashed merge rewrites the hash, Git sees neither side as "already
    applied" and produces a conflict surface built from work that is, semantically,
    done twice (the 2026-12-26 incident: three locally landed PR commits re-applied
    upstream produced seventeen conflicts resolved by a mechanical reset).
    ``git cherry`` compares patch ids and marks every local-only commit whose
    patch-equivalent exists on the target side with ``-``. This is best-effort
    disclosure data for plan consumers — never a gate, and any Git failure or an
    oversized range simply reports no duplicates (``scan`` says why). Exact patch-id
    equivalence only: near-duplicates rewritten during review stay invisible here.
    """
    result: Dict[str, Any] = {
        "scan": "ok", "duplicates": [], "local_non_merge_count": None, "all_duplicated": False,
    }

    def git(args: List[str]) -> Tuple[int, str]:
        cmd = ["git", *(["-C", cwd] if cwd else []), *args]
        try:
            rc, out, _err = _g.git_capture(cmd, require_settled=True)
        except Exception:
            return 1, ""
        return rc, out.strip()

    rc_n, count_out = git(["rev-list", "--no-merges", "--count", f"{target_sha}..{base_sha}"])
    if rc_n != 0 or not count_out.isdigit():
        result["scan"] = "git_error"
        return result
    count = int(count_out)
    result["local_non_merge_count"] = count
    if count == 0:
        return result
    if count > _DUPLICATE_SCAN_CAP:
        result["scan"] = "skip_cap"
        return result
    rc_c, cherry_out = git(["cherry", target_sha, base_sha])
    if rc_c != 0:
        result["scan"] = "git_error"
        return result
    dup_shas = {
        parts[1]
        for parts in (ln.split(maxsplit=2) for ln in cherry_out.splitlines())
        if len(parts) >= 2 and parts[0] == "-"
    }
    if dup_shas:
        rc_m, merge_out = git(["rev-list", "--merges", f"{target_sha}..{base_sha}"])
        if rc_m == 0 and merge_out:
            dup_shas -= set(merge_out.split())
    result["duplicates"] = sorted(dup_shas)
    result["all_duplicated"] = len(result["duplicates"]) == count
    return result


def plan_managed_update_merge(
    fetch: bool = False, branch: Optional[str] = None, build: bool = False
) -> Dict[str, Any]:
    """Dry-run the managed update as a REAL 3-way merge in an ISOLATED temp worktree and
    classify the result (P2). NEVER touches the live worktree or index. Returns a
    ``merge_plan`` dict with pins, conflict labels and recommended strategy. A writer
    that timed out or died by a signal fails the plan; its scratch tree goes only once
    that writer's whole tree was measured gone, else it stays (``_release_planning_worktree``).

    When ``build=True`` AND the merge is clean, the merged tree is committed as a real
    merge commit (parents = [reviewed HEAD, target]; a fast-forwardable base lands the
    official target itself) whose sha is returned as ``merge_commit`` — a durable
    object in the shared DB that survives temp-worktree removal, ready for
    ``apply_managed_merge_update`` to land on the live repo. Dirty local work is used
    only to CLASSIFY conflicts (via the synthetic snapshot); it never enters the built
    commit — the apply path stashes and restores it (owner decision Q1=C).
    A conflicting build returns private ``_ignored_merge_tree`` and ``_ignored_conflict_trees``
    for the pre-apply safety check; the materializer still owns the live M0."""
    import tempfile

    from ouroboros.update_channels import get_update_channel
    from supervisor.git_ops_rescue import ignored_transition_refusal
    from supervisor.update_merge_policy import classify_conflicts
    if reason := _g._update_checkout.boot_checkout_refusal(_g.current_repo_dir()):
        return {"available": False, "kind": "unavailable", "error": reason, "reason": "git_checkout_unverified"}
    branch_dev = branch or _g.BRANCH_DEV
    update_channel = get_update_channel()
    remote_name, remote_branch, branch_ref = _g._managed_update_target(update_channel)
    identity = {
        "remote": remote_name,
        "remote_branch": remote_branch,
        "target_ref": branch_ref,
        "update_channel": update_channel,
    }
    rc_b, current_branch, branch_error = _g.git_capture(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"]
    )
    if rc_b != 0 or current_branch != branch_dev:
        return {
            "available": False,
            "kind": "unavailable",
            "error": branch_error or f"managed update requires local branch {branch_dev}",
            "current_branch": current_branch if rc_b == 0 else "unknown",
            **identity,
        }
    if not branch_ref:
        return {
            "available": False,
            "kind": "unavailable",
            "error": "no managed update remote",
            **identity,
        }
    if fetch and remote_name:
        remote_ok, remote_error = _g.ensure_official_update_remote()
        if not remote_ok:
            return {
                "available": False,
                "kind": "unavailable",
                "error": remote_error or "could not configure official update remote",
                **identity,
            }
        fetch_rc, _fetch_out, fetch_error = _g.git_fetch_bounded(remote_name, update_channel=update_channel)
        if fetch_rc != 0:
            return {
                "available": False,
                "kind": "unavailable",
                "error": fetch_error or f"git fetch {remote_name} failed",
                **identity,
            }

    target_ref, target_sha, target_error = _g._resolve_managed_update_target(
        remote_name, remote_branch, branch_ref, update_channel
    )
    identity["target_ref"] = target_ref or branch_ref
    if not target_ref or not target_sha:
        return {
            "available": False,
            "kind": "unavailable",
            "error": target_error or "could not resolve managed update target",
            **identity,
        }

    rc_h, base_sha, head_error = _g.git_capture(
        ["git", "rev-parse", "--verify", "HEAD"]
    )
    pins = {"target_sha": target_sha, "base_sha": base_sha, **identity}
    if rc_h != 0 or not base_sha:
        return {
            "available": False,
            "kind": "unavailable",
            "error": target_error or head_error or "could not resolve target/HEAD",
            **pins,
        }
    # Duplicate-commit detection rides along on EVERY plan outcome through ``pins``:
    # consumers see which local-only commits upstream already re-landed under other
    # hashes, so a conflict surface can be read as history-already-applied rather
    # than fresh local work. Disclosure only — the strategy stays Git's decision.
    pins["duplicate_local_commits"] = detect_duplicate_local_commits(base_sha, target_sha)
    if not _um().managed_update_constitution_present(target_sha):
        return {
            "available": False,
            "kind": "unavailable",
            "error": "official update target does not preserve BIBLE.md",
            **pins,
        }
    status_rc, dirty_out, status_error = _g.git_capture(["git", "status", "--porcelain"])
    if status_rc != 0:
        return {
            "available": target_sha != base_sha,
            "kind": "unknown",
            "error": status_error or "git status failed",
            **({"reason": "ignored_files_at_risk"} if git_directory_scan_warning(status_error) else {}),
            **pins,
        }
    local_dirty_count = len([ln for ln in dirty_out.splitlines() if ln.strip()])
    pins["local_dirty_count"] = local_dirty_count
    if target_sha == base_sha:
        return {"available": False, "kind": "current", **pins}
    ancestor_rc, _ancestor_out, ancestor_error = _g.git_capture(
        ["git", "merge-base", "--is-ancestor", target_sha, base_sha]
    )
    if ancestor_rc == 0:
        return {"available": False, "kind": "current", **pins}
    if ancestor_rc not in (0, 1):
        return {
            "available": False,
            "kind": "unknown",
            "error": ancestor_error or "could not compare target with HEAD",
            **pins,
        }

    def unknown_offer(error: str) -> Dict[str, Any]:
        return {"available": True, "kind": "unknown", "error": error, **pins}

    fast_forward_rc, _ff_out, fast_forward_error = _g.git_capture(
        ["git", "merge-base", "--is-ancestor", base_sha, target_sha]
    )
    if fast_forward_rc not in (0, 1):
        return unknown_offer(fast_forward_error or "could not compare HEAD with target")
    if fast_forward_rc == 0 and local_dirty_count == 0:
        return {
            "available": True,
            "kind": "clean",
            "auto_mergeable": True,
            "doc_conflict_paths": [],
            "code_conflict_paths": [],
            "hot_code_paths": [],
            "local_snapshot": base_sha,
            "merge_commit": target_sha if build else "",
            "carrier_resolved_paths": [],
            "recommended_strategy": "auto_merge",
            **pins,
        }

    tmp_wt, ended = None, False

    def write_git(cmd, **kwargs):
        nonlocal ended
        ended = False
        try:
            result = _uc._git_run(cmd, **kwargs, require_settled=True)
        except subprocess.SubprocessError as exc:
            ended = getattr(exc, "tree_ended", False) is True  # a failed plan, but its scratch may go
            raise
        except Exception as exc:
            # The carrier resolver degrades ordinary per-file errors, never an escaped writer.
            raise subprocess.SubprocessError(f"Git writer did not return: {exc}") from exc
        ended = True
        return result

    try:
        # A clean, diverged branch can merge directly from HEAD. A synthetic
        # snapshot commit is needed only when it is the sole durable carrier of
        # dirty/untracked local work (the informational/preview path; the apply
        # path stashes first and re-plans from a clean tree).
        local_snapshot = base_sha
        if local_dirty_count:
            if at_risk := ignored_transition_refusal(None):
                return {**unknown_offer(at_risk), "reason": "ignored_files_at_risk"}
            local_tree, snapshot_error = _uc.worktree_snapshot_tree("HEAD")
            if not local_tree:
                return unknown_offer(snapshot_error or "worktree snapshot failed")
            rc_ct, local_snapshot, _ce = _uc._git_run(
                ["git", "commit-tree", local_tree, "-p", base_sha,
                 "-m", "ouroboros local snapshot (update merge plan)"],
            )
            if rc_ct != 0 or not local_snapshot:
                return unknown_offer("commit-tree failed")

        # 2. Isolated temp worktree at the snapshot; merge the target THERE (never live).
        #    Use a NON-existent child path (git worktree add refuses an existing dir).
        tmp_wt = os.path.join(tempfile.mkdtemp(prefix="ouro-update-wt-"), "wt")
        try:
            rc_add, _ao, add_err = _g.git_capture(
                ["git", "worktree", "add", "--detach", tmp_wt, local_snapshot], require_settled=True)
        except subprocess.SubprocessError as exc:
            ended = getattr(exc, "tree_ended", False) is True
            raise
        ended = True
        if rc_add != 0:
            return unknown_offer(f"worktree add failed: {add_err}")
        # --no-commit --no-ff: leave the merged/conflicted index in place to inspect.
        merge_rc, _merge_out, merge_error = write_git(
            ["git", *_uc._MERGE_NEUTRAL_FLAGS, "-C", tmp_wt, "merge", "--no-commit", "--no-ff", target_sha]
        )
        if merge_rc not in (0, 1):
            return unknown_offer(merge_error or f"git merge failed with exit {merge_rc}")
        rc_u, unmerged_out, unmerged_error = _uc._git_run(
            ["git", "-C", tmp_wt, "diff", "--name-only", "--diff-filter=U"]
        )
        if rc_u != 0:
            return unknown_offer(unmerged_error or "could not inspect merge conflicts")
        unmerged = [ln.strip() for ln in unmerged_out.splitlines() if ln.strip()]
        if (merge_rc == 0 and unmerged) or (merge_rc == 1 and not unmerged):
            return unknown_offer("git merge result and conflict inventory disagree")

        # Carrier engine insertion point 1 of 3 (spec §1.9-10, owner batch №8
        # answer 6=A): the planner merge, applied BEFORE classification and
        # write-tree — the same body serves the preview plan AND the stash-first
        # authoritative build=True replan. Conflicts confined to declared
        # version-carrier spans adopt the official side of the span (staged in
        # the ISOLATED temp worktree) and leave the plan's conflict inventory;
        # every other conflict classifies exactly as before.
        carrier_resolved: List[str] = []
        if unmerged:
            resolution = resolve_carrier_conflicts(tmp_wt, unmerged, prefer="theirs", stage_git=write_git)
            carrier_resolved = list(resolution["resolved"])
            if carrier_resolved:
                unmerged = [path for path in unmerged if path not in set(carrier_resolved)]

        plan = classify_conflicts(unmerged)
        kind = str(plan["kind"])
        merge_commit = ""
        if build and kind == "clean":
            ended = False  # an escaping synchronous builder also preserves its scratch
            built, failure = _build_clean_merge_commit(
                tmp_wt, base_sha, target_sha,
                fast_forwardable=(fast_forward_rc == 0),
                local_dirty_count=local_dirty_count,
                write_git=write_git,
            )
            ended = True
            if failure is not None:
                if not failure.get("base_conflicts"):
                    return unknown_offer(failure.get("error") or "could not build merge commit")
                # Dirty snapshot merged cleanly, but the base re-merge found a real conflict.
                plan = classify_conflicts(failure["base_conflicts"])
                kind = str(plan["kind"])
            merge_commit = built
        projected = {}
        if build and kind == "conflicting":
            try:
                projected = _ignored_merge_projection(tmp_wt, write_git)
                projected["_ignored_displaced_paths"] += tuple(_carrier_write_paths(tmp_wt, target_sha))
            except ValueError as exc:
                return {**unknown_offer(str(exc)), "reason": "ignored_files_at_risk"}
        return {
            "available": True,
            "kind": kind,
            "auto_mergeable": kind == "clean",
            "doc_conflict_paths": plan["doc_conflict_paths"],
            "code_conflict_paths": plan["code_conflict_paths"],
            "hot_code_paths": plan["hot_code_paths"],
            "local_dirty_count": local_dirty_count,
            "local_snapshot": local_snapshot,
            "merge_commit": merge_commit,
            "carrier_resolved_paths": carrier_resolved,
            # Git owns clean merges. Ouroboros is needed only for a real conflict.
            "recommended_strategy": "auto_merge" if kind == "clean" else "assisted",
            **pins,
            **projected,
        }
    except Exception as exc:  # pragma: no cover — planning is best-effort
        _g.log.warning("plan_managed_update_merge failed", exc_info=True)
        return unknown_offer(f"{type(exc).__name__}: {exc}")
    finally:
        if tmp_wt:
            _release_planning_worktree(tmp_wt, ended)


def materialize_assisted_merge_live(
    branch: str, local_snapshot: str, target_sha: str, pre_update_sha: str, *, recovering: bool = False,
) -> Tuple[bool, str, str]:
    """Stage a REAL ``git merge --no-commit --no-ff target`` into the LIVE worktree (MERGE_HEAD +
    a conflicted index + markers) for the agent to resolve and the unmodified ``commit_reviewed``
    to finalize as a reviewed 2-parent commit. Caller MUST hold the update lock with workers
    stopped. Conflicts make ``git merge`` exit nonzero — that is EXPECTED, not failure: success is
    judged by MERGE_HEAD == target_sha. Returns ``(ok, message, m0_tree)`` where ``m0_tree`` is
    the pinned MECHANICAL MERGE BASELINE — the just-materialized worktree's tree (conflict
    markers as content) captured ONCE, before any resolver edit; reviewers diff m0_tree →
    candidate, and a later re-merge (rerere, config drift) is never authority. The carrier-span
    resolution below is applied BEFORE the M0 pin (owner decision Ф-2=A): span policy is part
    of the mechanical baseline, so the resolver and reviewers only face real conflicts.

    Since the stash-first apply order (Q9) ``local_snapshot`` normally equals ``pre_update_sha``
    (uncommitted work rides a stash). Legacy transactions whose snapshot still carries dirty
    work keep working: the merge is computed FROM ``local_snapshot``, then the first parent is
    re-based to ``pre_update_sha`` (the last REVIEWED committed state), so the reviewed diff
    includes that work — none of it reaches history as an unreviewed parent."""
    if not local_snapshot or not target_sha or not pre_update_sha:
        return False, "missing local_snapshot/target_sha/pre_update_sha", ""
    # Clean the worktree first (dirty + untracked are all captured in the stash — legacy: in
    # local_snapshot — plus the rescue snapshot) so `checkout -B` cannot fail on "untracked file
    # would be overwritten". A real 3-way merge needs a clean tree to run.
    rc_reset, _ro, reset_error = _uc.capture_update_step(["git", "reset", "--hard", "HEAD"], first=True)
    if rc_reset != 0:
        return False, f"could not clean tracked files before assisted merge: {reset_error}", ""
    rc_clean, _co, clean_error = _uc.capture_update_step(["git", "clean", "-fd"])
    if rc_clean != 0:
        return False, f"could not clean untracked files before assisted merge: {clean_error}", ""
    rc_c, _o, e_c = _uc.capture_update_step(["git", "checkout", "-B", branch, local_snapshot])
    if rc_c != 0:
        return False, f"checkout -B {branch} {local_snapshot[:12]} failed: {e_c}", ""
    # Ignore the merge return code; conflicts are expected. Judge by MERGE_HEAD.
    rc_m, _mo, merge_error = _uc.capture_update_step(
        ["git", *_uc._MERGE_NEUTRAL_FLAGS, "merge", "--no-commit", "--no-ff", target_sha]
    )
    if rc_m not in (0, 1):
        return False, f"merge failed before conflict resolution: {merge_error or rc_m}", ""
    read_merge_head = _um()._assisted_boot_merge_head if recovering else _uc._merge_head_sha
    mh = read_merge_head()
    if not mh:
        return False, "merge produced no MERGE_HEAD (nothing to merge or fatal error)", ""
    if mh != target_sha:
        if recovering:
            raise ValueError("The re-staged MERGE_HEAD does not belong to this update")
        return False, f"MERGE_HEAD {mh[:12]} != target {target_sha[:12]}", ""
    # Carrier engine insertion point 3 of 3 (spec §1.9-10, owner batch №8
    # answer 6=A): the live materializer, applied BEFORE the Q8 projection and
    # the M0 pin (Ф-2=A). Version-carrier spans in the staged merge adopt the
    # official side so the assisted resolver only faces real conflicts;
    # best-effort — whatever stays unresolved remains for the assisted lane
    # exactly as before.
    rc_cu, carrier_unmerged_out, _cue = _g.git_capture(
        ["git", "diff", "--name-only", "--diff-filter=U"]
    )
    if rc_cu == 0:
        carrier_conflicted = [
            ln.strip() for ln in carrier_unmerged_out.splitlines() if ln.strip()
        ]
        if carrier_conflicted:
            resolve_carrier_conflicts(
                str(_g.REPO_DIR), carrier_conflicted, prefer="theirs"
            )
    # Re-base the first parent to the reviewed pre-update state WITHOUT disturbing the merge
    # result: `git reset --soft` is refused mid-merge, so move the branch ref directly with
    # update-ref (HEAD follows the symbolic ref) — the index (conflicted/merged entries), the
    # worktree, and MERGE_HEAD are all untouched, so commit_reviewed still makes a 2-parent
    # commit [pre_update_sha, target].
    # P9 projection (Q8, shared typed helper): VERSION := target, mechanical
    # carrier tokens synced for non-conflicted files. MANDATORY: a failed
    # projection aborts materialization — a half-projected tree must never be
    # frozen as the M0 baseline (the caller rolls back and the owner retries).
    if not recovering:
        ok_p, projected_note, projection_error = _uc.project_version_carriers(target_sha)
        if not ok_p:
            return False, f"carrier projection failed: {projection_error}", ""
    # CAS: expected-old = the snapshot we just checked out; a concurrently moved
    # ref (late human commit) must fail the re-parent instead of being clobbered.
    rc_r, _ro, e_r = _g.git_capture(["git", "update-ref", f"refs/heads/{branch}", pre_update_sha, local_snapshot])
    if rc_r != 0:
        return False, f"update-ref {branch} -> {pre_update_sha[:12]} failed: {e_r}", ""
    if read_merge_head() != target_sha:
        if recovering:
            raise ValueError("Could not confirm MERGE_HEAD after re-parenting the branch")
        return False, "MERGE_HEAD lost after re-parenting the branch", ""
    if recovering:
        # If inventory stops projection here, the next boot can continue on the proved parents
        # without replaying the reset/merge, including for a legacy snapshot on a different SHA.
        ok_p, projected_note, projection_error = _uc.project_version_carriers(target_sha, recovering=True)
        if not ok_p:
            return False, f"carrier projection failed: {projection_error}", ""
    m0_tree, m0_error = _uc.worktree_snapshot_tree(pre_update_sha)
    if not m0_tree:
        return False, f"could not pin the mechanical merge baseline (M0): {m0_error}", ""
    return (
        True,
        f"materialized merge of {target_sha[:12]} (parent={pre_update_sha[:12]}, "
        f"MERGE_HEAD set, M0 {m0_tree[:12]}{projected_note})",
        m0_tree,
    )
