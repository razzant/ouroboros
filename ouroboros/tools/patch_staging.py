"""How an applied patch result reaches a Git index, for both patch pipelines.

Both tools apply and stage under their target lock here. A settled failure undoes
only what it can prove is ours; an unsettled process stops mutation and keeps
any preimages. The callers own admission and receipts.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
from typing import Any, Dict, List, Sequence

from ouroboros import work_domain  # a work target's Git and files are the work domain's (its container)


def git_apply(target: pathlib.Path, patch_path: Any, flags: List[str], **options: Any) -> Any:
    """``git apply FLAGS <patch>`` in TARGET. A work target cannot see the service's patch file, so the open file
    streams on stdin there (``-``), never read whole; any other target reads the file by its path, as before."""
    if work_domain.is_work(target):
        try:
            patch = open(patch_path, "rb")
        except OSError as exc:  # the service could not open the input for dispatch
            exc.process_not_started = True
            raise
        with patch:
            return work_domain.run(["git", "apply", *flags, "-"], cwd=str(target), stdin=patch, capture_output=True,
                                   **{key: value for key, value in options.items() if key in ("text", "env")})
    try:
        return subprocess.run(["git", "apply", *flags, str(patch_path)], cwd=str(target), capture_output=True, **options)
    except OSError as exc:
        if exc.filename in ("git", str(target)):  # exec or chdir failed, not a pipe error after spawn
            exc.process_not_started = True
        raise


def _git_paths(target: pathlib.Path, args: List[str], paths: List[str], prefix: bytes = b"") -> Any:
    """One Git command reading NUL-delimited paths on stdin: byte-safe, immune to argv limits."""
    return work_domain.run(["git", *args], cwd=str(target), capture_output=True, input=b"".join(
        prefix + path.encode("utf-8", errors="surrogateescape") + b"\0" for path in paths))


def _git_failure(proc: Any) -> str:
    """A failed Git command's own words; never empty, so a silent failure cannot read as success."""
    detail = proc.stderr or proc.stdout or ""
    if isinstance(detail, bytes):
        detail = detail.decode("utf-8", errors="replace")
    return detail.strip() or f"Git exited {proc.returncode} without a message"


# An intent-to-add entry lists as the empty blob (SHA-1 or SHA-256); only such entries need the second look.
_EMPTY_BLOBS = {"e69de29bb2d1d6434b8b29ae775ad8c2e48c5391",
                "473a0f4c3be8a93681a267e3b1e9a7dcda1185436fe141f7749120a303721813"}


def index_entries(target: pathlib.Path, paths: List[str]) -> Dict[str, tuple]:
    """Each of PATHS the target's index holds: every stage as ``ls-files --stage`` prints it (and ``update-index
    --index-info`` takes back), then the flags Git keeps beside it, ``+assume-unchanged``, ``+skip-worktree``
    and ``+intent-to-add``. Raises when the index cannot be read: unknown is not untracked."""
    wanted, entries, flags, listed = set(paths), {}, {}, b""
    # Only PATHS are listed, as literal pathspecs (the exact match below drops a directory's other entries),
    # in argv batches well under Windows' command-line limit: never a whole-index inventory. Both argv lookups
    # disable core.precomposeunicode so macOS Git matches decomposed (NFD) index names verbatim.
    batch: List[str] = []
    for path in [*sorted(wanted), None]:
        if batch and (path is None or sum(len(item) + 1 for item in batch) + len(path) > 16000):
            listed += work_domain.run(["git", "-c", "core.precomposeunicode=false", "--literal-pathspecs",
                                       "ls-files", "--stage", "-v", "-z", "--", *batch],
                                      cwd=str(target), capture_output=True, check=True).stdout
            batch = []
        if path is not None:
            batch.append(path)
    for line in listed.split(b"\0"):
        meta, _, raw = line.partition(b"\t")
        if (path := raw.decode("utf-8", errors="surrogateescape")) in wanted:
            tag, _, entry = meta.decode("ascii").partition(" ")
            entries.setdefault(path, []).append(entry)
            flags.setdefault(path, set()).update(
                {"+assume-unchanged"} if tag.islower() else set(), {"+skip-worktree"} if tag.upper() == "S" else set())
    # Porcelain status alone tells intent-to-add (index mode 000000) from a staged empty file; it writes no index.
    if candidates := [path for path, rows in entries.items() if len(rows) == 1 and rows[0].split()[1] in _EMPTY_BLOBS]:
        status = work_domain.run(["git", "-c", "core.precomposeunicode=false", "--no-optional-locks",
                                 "--literal-pathspecs", "status", "--porcelain=v2", "-z",
                                 "--untracked-files=no", "--ignore-submodules=all", "--no-renames", "--", *candidates],
                                cwd=str(target), capture_output=True, check=True)
        for record in status.stdout.split(b"\0"):
            fields = record.split(b" ", 8)
            if len(fields) == 9 and fields[0] == b"1" and fields[4] == b"000000":
                flags.get(fields[8].decode("utf-8", errors="surrogateescape"), set()).add("+intent-to-add")
    return {path: (*entries[path], *sorted(flags[path])) for path in entries}


def _mark_flags(target: pathlib.Path, flagged: Dict[str, tuple], prefix: str = "") -> str:
    """Set (``prefix="no-"``: clear) the assume-unchanged and skip-worktree flags each record of FLAGGED holds,
    on entries the index holds now. A failed Git command's own words, else ""."""
    for option in ("assume-unchanged", "skip-worktree"):
        group = [path for path, record in flagged.items() if f"+{option}" in record]
        if group and (proc := _git_paths(target, ["update-index", "-z", f"--{prefix}{option}", "--stdin"], group)).returncode:
            return _git_failure(proc)
    return ""


def staged_postimage(target: pathlib.Path, paths: List[str]) -> str:
    """One digest of what an apply left, read under the caller's repo lock: the target folder's and its
    ``.git``'s identity, HEAD (a commit, or a positively unborn branch of a new repository), each touched
    path's raw file side and its index entries (stages and flags). ``""`` when any part is unknown: no
    recovery proof, while the original apply's own outcome stands."""
    import hashlib
    import json

    from ouroboros.workspace_file_outputs import _path, _side
    from ouroboros.workspace_preflight import git_head_basis

    try:
        if not paths:
            return ""
        identity = [(s.st_dev, s.st_ino) for s in map(work_domain.lstat, (target, target / ".git"))]
        head, basis = git_head_basis(target)
        # The branch HEAD names, read here: an unborn branch has no commit to compare, so its ref is its identity.
        symref = work_domain.run(["git", "symbolic-ref", "--quiet", "HEAD"], cwd=str(target), capture_output=True)
        if basis not in {"known", "unborn"} or symref.returncode not in (0, 1) or (basis == "unborn" and symref.returncode):
            return ""
        ref = symref.stdout.decode("utf-8", errors="surrogateescape").strip() if symref.returncode == 0 else "(detached)"
        files = {path: _side(_path(target, path)) for path in paths}
        state = [identity, [basis, head, ref], files, index_entries(target, paths)]
        return hashlib.sha256(json.dumps(state, sort_keys=True).encode("ascii")).hexdigest()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        return ""


def stage_applied(target: pathlib.Path, paths: List[str], indexed: Dict[str, tuple]) -> tuple[str, List[str]]:
    """Stage an applied result by each path's index membership BEFORE the apply (``indexed``).

    A path the index tracked stages its new state, deletion included, under any ignore rule:
    ``add -u`` never consults them, and tracking was the project's own choice. An assume-unchanged or
    skip-worktree entry would not stage that way (``add -u`` skips the first silently and refuses the
    second), so its flag is cleared, ``update-index`` stages it, and the recorded flag returns on the
    entry the index still holds, a three-way apply's rewritten one included. A new path stages
    ordinarily unless the target's ignore rules, as the apply left them, exclude it: it stays
    delivered in the working tree and out of the index (a three-way apply's own entry is removed),
    returned by name; forcing it in would rewrite the project's policy. A path neither present nor
    tracked (an untracked file the result deleted), or a deletion a three-way apply already staged,
    has nothing to stage. Pathspecs are literal. Returns ``(git_failure, delivered_unindexed)``."""
    tracked = [path for path in paths if path in indexed]
    if gone := [path for path in tracked if not os.path.lexists(target / path)]:
        held = index_entries(target, gone)
        tracked = [path for path in tracked if path not in gone or path in held]
    flagged = {path: indexed[path] for path in tracked
               if {"+assume-unchanged", "+skip-worktree"} & set(indexed[path])}
    new = [path for path in paths if path not in indexed and os.path.lexists(target / path)]
    ignored: List[str] = []
    if new:  # check-ignore refuses literal pathspecs; a ./ spelling keeps a leading ':' a plain name
        probe = _git_paths(target, ["check-ignore", "--no-index", "-z", "--stdin"], new, b"./")
        if probe.returncode not in (0, 1):
            return _git_failure(probe), []
        ignored = sorted(item.decode("utf-8", errors="surrogateescape")[2:]
                         for item in probe.stdout.split(b"\0") if item)
    if failure := _mark_flags(target, flagged, "no-"):
        return failure, []
    stdin_specs = ["--pathspec-from-file=-", "--pathspec-file-nul"]
    for args, group in ((["update-index", "-z", "--add", "--remove", "--replace", "--stdin"], list(flagged)),
                        (["add", "-u", *stdin_specs], [path for path in tracked if path not in flagged]),
                        (["add", *stdin_specs], sorted(set(new) - set(ignored))),
                        (["update-index", "-z", "--force-remove", "--stdin"], ignored)):
        if group and (proc := _git_paths(target, ["--literal-pathspecs", *args], group)).returncode:
            return _git_failure(proc), []
    held = index_entries(target, list(flagged)) if flagged else {}  # no flag on a deleted entry
    failure = _mark_flags(target, {path: record for path, record in flagged.items() if path in held})
    return failure, [] if failure else ignored


def beyond_symlink(target: pathlib.Path, path: str) -> bool:
    """Whether a directory on PATH's way (relative to TARGET) is a symbolic link, read top-down as Git reads it
    (``has_symlink_leading_path``: the walk ends at the first name that is no directory). Git keeps no file beyond
    such a link, and its pathspec commands (``add``, ``add --refresh``) refuse the name."""
    parts = pathlib.PurePosixPath(path).parts[:-1]
    for depth in range(1, len(parts) + 1):
        if (found := work_domain.kind(target.joinpath(*parts[:depth]))) != "dir":
            return found == "link"
    return False


def restore_index(target: pathlib.Path, paths: List[str], indexed: Dict[str, tuple], *, require_settled=False) -> str:
    """Return every path of PATHS whose index record differs from INDEXED to it, then prove it: all stages in
    one ``--index-info`` write (absent before means removed), the written entries' stat cache refreshed for
    exactly those paths, then the flags Git kept beside them. An intent-to-add entry has no content to write:
    ``add -N`` recreates exactly that intent, ``-f`` only because ignore rules may cover the name. No other
    entry, staged or not, is written. "" once the index holds INDEXED again, else what is still wrong. Integration
    also carries an unsettled work-domain process to its apply receipt (``require_settled``)."""
    try:
        now = index_entries(target, paths)
        if not (changed := [path for path in paths if now.get(path) != indexed.get(path)]):
            return ""
        before = {path: indexed.get(path, ()) for path in changed}
        null = "0" * len((now.get(changed[0]) or indexed[changed[0]])[0].split()[1])
        lines = [f"0 {null}\t{path}" for path in changed]
        lines += [f"{entry}\t{path}" for path, record in before.items() if "+intent-to-add" not in record
                  for entry in record if not entry.startswith("+")]
        restore = work_domain.run(["git", "update-index", "-z", "--index-info"], cwd=str(target), capture_output=True,
                                 input="".join(f"{line}\0" for line in lines).encode("utf-8", errors="surrogateescape"))
        if restore.returncode:
            return _git_failure(restore)
        specs = ["--literal-pathspecs", "add", "--pathspec-from-file=-", "--pathspec-file-nul"]
        # A name beyond a symbolic link has no file for Git to refresh, and its pathspec is refused.
        fresh = [path for path, record in before.items() if record and not {"+intent-to-add", "+skip-worktree"}
                 & set(record) and not beyond_symlink(target, path)]
        for args, group in (([*specs, "--refresh"], fresh),
                            ([*specs, "-N", "-f"], [path for path, record in before.items() if "+intent-to-add" in record])):
            if group and (proc := _git_paths(target, args, group)).returncode:
                return _git_failure(proc)
        if failure := _mark_flags(target, before):
            return failure
        now = index_entries(target, changed)
    except (OSError, subprocess.SubprocessError) as exc:
        if require_settled and isinstance(exc, work_domain.WorkDomainUnsettled):
            raise
        return f"{type(exc).__name__}: {exc}"
    return "" if all(now.get(path) == indexed.get(path) for path in changed) else "the index still differs"


def sparse_absent(target: pathlib.Path, paths: List[str], indexed: Dict[str, tuple]) -> List[str]:
    """Skip-worktree paths absent from the tree before the apply: a three-way apply materializes them."""
    return [path for path in paths if "+skip-worktree" in indexed.get(path, ()) and not (
        work_domain.exists(target / path) if work_domain.is_work(target) else os.path.lexists(target / path))]


def undo_applied(target: pathlib.Path, patch_path: Any, prepared: Any, paths: List[str], indexed: Dict[str, tuple],
                 sparse: List[str], unproven: Sequence[str] = ()) -> tuple[bool, str]:
    """Undo an applied result whose staging failed: file results, then the patch (PATCH_PATH, None when there
    is none) reversed in the tree after a check, the SPARSE files it materialized removed once that holds,
    then exactly the index entries and flags it changed. ``(reverted, problems)``: reverted only when all are
    back; PROBLEMS names what is not. Unproven three-way preimages keep the patch and index as they stand;
    a reverse check proves applicability, not whether a hunk was already the parent's. An unsettled
    process stops the remaining rollback steps."""
    problems: List[str] = []

    def attempt(label, action):
        try:
            detail = action()
        except work_domain.WorkDomainUnsettled as exc:
            detail = "; ".join([*problems, f"{label}: {exc}"])
            raise work_domain.WorkDomainUnsettled(detail, exc.result) from exc
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
        if detail:
            problems.append(f"{label}: {detail}")
        return not detail

    def reverse():
        for flags in (["--check", "--reverse"], ["--reverse"]):
            if (proc := git_apply(target, patch_path, flags)).returncode:
                return _git_failure(proc)
        return ""

    if prepared:
        attempt("file rollback", prepared.rollback)
    if patch_path is not None and unproven:
        problems.append(f"patch and index left for inspection: three-way preimages differ from the patch base "
                        f"or could not be proved for {', '.join(map(repr, unproven))}")
        return False, "; ".join(problems)
    if patch_path is not None and attempt("patch reversal", reverse):
        for name in sparse:
            path = target / name  # the sparse checkout had no file at this name
            attempt(f"sparse file {name}", lambda: work_domain.remove(path) if work_domain.is_work(target)
                    else path.unlink(missing_ok=True))
    if paths:
        attempt("index restore", lambda: restore_index(target, paths, indexed, require_settled=True))
    return not problems, "; ".join(problems)


def apply_and_stage(target, patch_path, prepared, paths, indexed, sparse, *, three_way, verify_files=False,
                    unproven=()):
    """Own the mutation and compensation shared by both tools. ``patch_path=None`` means file-only.

    ``transfer_reached`` records positive evidence even if the final file effects are unknown;
    ``transfer_complete`` requires all patch and file transfers before staging.
    A failed Git apply is not reversed by guessing which hunks ran. Ordinary later staging failures
    use the existing undo, preserving originals on any incomplete rollback. No extra reads on success.
    """
    result = dict(proc=None, staging_failure="", unindexed=[], reverted=False)
    phase = "patch apply"
    try:
        proc = (git_apply(target, patch_path, ["--3way", "--index"] if three_way else [], text=True)
                if patch_path is not None else subprocess.CompletedProcess([], 0, "", ""))
        result["proc"] = proc
        if proc.returncode != 0:
            failure = f"{phase} failed: {_git_failure(proc)}"
            # Direct, single-input Git apply without --3way or --reject returns 1 for a pre-write
            # rejection (apply.c: apply_patch, apply_all_patches); write errors return 128.
            # With --3way --index a written conflict also writes the unmerged index, so prove
            # whether it changed. A transport code is not Git's.
            try:
                if proc.returncode == 1 and not work_domain.is_work(target):
                    if not three_way or index_entries(target, paths) == indexed:
                        return result
                    result["transfer_reached"] = True
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                failure += f"; could not verify the index: {type(exc).__name__}: {exc}"
            result["uncertain"] = True
            # Never implement an inverse over a patch that may have been partly applied.
            return _retain_failed_apply(result, prepared, failure)
        result["transfer_reached"] = patch_path is not None
        phase = "file result apply"
        if prepared:
            prepared.apply()
            result["transfer_reached"] |= prepared.write_confirmed
            if verify_files and not prepared.verify_applied():
                raise OSError("file outputs changed before staging")
        result["transfer_complete"] = True
        phase = "Git staging"
        failure, result["unindexed"] = stage_applied(target, paths, indexed)
        if not failure:
            return result
    except Exception as exc:
        failure = f"{phase} failed: {type(exc).__name__}: {exc}"
        not_started = getattr(exc, "process_not_started", None) is True
        if not_started and (
            phase == "patch apply" or (phase == "file result apply" and patch_path is None and not prepared.applied)
        ):
            return {**result, "proc": None, "not_started": failure}
        if phase == "file result apply" and prepared and prepared.write_confirmed:
            result["transfer_reached"] = True
        if result["proc"] is None or work_domain.exit_unconfirmed(exc):
            result.update(uncertain=True, process_unconfirmed=True)

    if not result.get("uncertain"):
        try:
            result["reverted"], problems = undo_applied(
                target, patch_path, prepared, paths if patch_path is not None or phase == "Git staging" else [],
                indexed, sparse, sorted(set(unproven) - set(sparse)))
            if problems:
                result["rollback_problem"] = problems
        except work_domain.WorkDomainUnsettled as exc:
            result.update(rollback_problem=str(exc), uncertain=True, process_unconfirmed=True)
    return _retain_failed_apply(result, prepared, failure)


def _retain_failed_apply(result, prepared, failure):
    if prepared and not result["reverted"]:
        prepared.keep_preimages()
        result["file_recovery"] = prepared.recovery
    return {**result, "staging_failure": failure}


def apply_failure_receipt(ctx, text, target, paths, *, reached=None, no_effect=False, **facts):
    """Count attempted paths without making an unobserved write a reviewable effect."""
    from ouroboros.tools.tool_result import ToolResult, _publish_tool_result

    meta = ({"operation_outcome": "completed_no_effect", "target_files_changed": False} if no_effect else
            {"operation_outcome": "unknown", "target_files_changed": True if reached else None,
             "files_attempted": len(paths), "files_changed": None})
    return _publish_tool_result(ctx, ToolResult("blocked", "INTEGRATION_BLOCKED", text,
                                {**meta, **target_root_facts(target), **facts}))


def target_root_facts(target):
    """A target's typed address stays in its share of the meta envelope; text may name it whole."""
    import json

    root = str(target)
    return {"target_root": root} if len(json.dumps(root, ensure_ascii=True)) <= 2048 else {"target_root_omitted": True}


def apply_failure_detail(outcome):
    """The whole diagnostic for the verdict and tool result, including any later rollback failure."""
    failure = outcome.get("staging_failure", "")
    problems = outcome.get("rollback_problem", "")
    return f"{failure}; rollback incomplete: {problems}" if problems else failure


def staging_receipt(count: int, unindexed: List[str]) -> tuple[str, str, str]:
    """A receipt's staging words, delivery and indexing apart: the parenthetical count, a line naming the
    delivered files the target's ignore rules keep out of the index (the verdict lists every one), and how
    the closing sentence names what is staged."""
    if not unindexed:
        return f"{count} file(s), staged", "", "Changes are staged but NOT committed"
    shown = ", ".join(unindexed[:20]) + (f" (+{len(unindexed) - 20} more)" if len(unindexed) > 20 else "")
    return (f"{count} file(s), {count - len(unindexed)} staged",
            f"\nDelivered, not indexed by the project's ignore rules: {len(unindexed)} new file(s) stay "
            f"unstaged in the working tree, out of any commit unless added deliberately: {shown}.",
            "The other changes are staged but NOT committed; the files named above are not staged at all")
