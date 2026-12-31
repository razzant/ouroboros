"""How an applied patch result reaches a Git index, for both patch pipelines.

The callers own admission, the target lock and the receipts. Here both apply and
stage against the observed index, leaving independently selected entries alone.
Only proved effects may be undone, and an unsettled process stops mutation.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
import pathlib
import subprocess
from typing import Any, Dict, List

from ouroboros import work_domain  # a work target's Git and files are the work domain's (its container)
from ouroboros.git_observation import _pathspec_batches, host_git_env
from ouroboros.utils import path_for_prose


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
        return work_domain.run(["git", "apply", *flags, str(patch_path)], cwd=str(target), local_run=subprocess.run,
                               capture_output=True, **options)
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


def git_records(git, command, paths):
    """Literal Git path selections with bounded argv and NUL-delimited records, from the worktree top."""
    for batch in _pathspec_batches(["git", *command, "--"], sorted(set(paths))):
        for row in git("--literal-pathspecs", *command, "--",
                       *(name.removeprefix(":(literal)") for name in batch)).split(b"\0"):
            if row:
                yield row


def _index_read(target, *args):
    return work_domain.run(["git", "-c", "core.precomposeunicode=false", *args], cwd=str(target),
                           env=host_git_env(), capture_output=True, check=True).stdout


@contextmanager
def private_index_environment(target, *, private_objects=False, prefix="ouro_git_observation_"):
    """Disposable Git observation with no writes to the real index or object store."""
    scratch = work_domain.private_dir(target, prefix)
    env = host_git_env({**os.environ, "GIT_INDEX_FILE": str(scratch / "index")})
    try:
        if private_objects:
            src = _index_read(target, "rev-parse", "--git-path", "objects")
            alt = src.decode("utf-8", "surrogateescape").removesuffix("\n")
            if os.name == "nt":
                alt = alt.removesuffix("\r")  # no literal CR is legal in a Windows path
            # Git spells absolute paths in its own domain; a relative address is relative to its cwd.
            if not pathlib.PurePosixPath(alt).is_absolute() and not pathlib.Path(alt).is_absolute():
                alt = (work_domain.container_path(target).rstrip("/") + "/" + alt if work_domain.is_work(target)
                       else str(target / alt))
            # One C-quoted entry keeps path-list separators literal.
            alt = '"' + alt.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'
            # A composed value would also forward the service's inherited list into the work domain.
            if not work_domain.is_work(target) and (inherited := env.get("GIT_ALTERNATE_OBJECT_DIRECTORIES")):
                alt += os.pathsep + inherited
            objects = scratch / "objects"
            work_domain.make_dirs(objects)
            env.update(GIT_OBJECT_DIRECTORY=str(objects), GIT_ALTERNATE_OBJECT_DIRECTORIES=alt)
        yield env
    finally:
        work_domain.discard(scratch)


@contextmanager
def observed_index(target, *, private_objects=False):
    with private_index_environment(target, private_objects=private_objects) as env:
        def git(*args, stdin=None, source=None):
            return work_domain.run(["git", "-c", "core.splitIndex=false", "-c", "core.precomposeunicode=false", *args],
                                   cwd=str(target), capture_output=True, check=True, env=env,
                                   **({"stdin": source} if source is not None else {"input": stdin})).stdout

        yield git

def observed_entries(git, paths):
    wanted, found = set(paths), {}
    for row in git_records(git, ["ls-files", "--stage", "-z"], wanted):
        meta, _, raw = row.partition(b"\t")
        if (path := raw.decode("utf-8", "surrogateescape")) in wanted:
            found[path] = meta.decode("ascii").removesuffix(" 0")
    return found


def stage_index_info(git, choices):
    if choices:
        git("update-index", "-z", "--index-info", stdin="".join(
            f"{entry}\t{path}\0" for path, entry in choices.items()).encode("utf-8", "surrogateescape"))


def stage_worktree(git, paths):
    if paths:  # ask Git for its clean form, without making blobs or using a live index's cached stat or flags
        git("update-index", "-z", "--add", "--remove", "--replace", "--info-only", "--stdin",
            stdin="".join(p + "\0" for p in paths).encode("utf-8", "surrogateescape"))
    return observed_entries(git, paths)


def index_neighbours(target, names, *, include_touched=False) -> set[str]:
    """Entries a write could displace as file/directory names; optionally include a touched neighbour."""
    names = set(names)
    ancestors = {str(q) for p in names for q in pathlib.PurePosixPath(p).parents if str(q) != "."}
    found = set(index_entries(target, sorted(ancestors)))
    for raw in git_records(lambda *args: _index_read(target, *args), ["ls-files", "-z"], names):
        path = raw.decode("utf-8", "surrogateescape")
        if path not in names or any(str(q) in names for q in pathlib.PurePosixPath(path).parents):
            found.add(path)
    return found if include_touched else found - names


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
            listed += work_domain.run(["git", "-c", "core.precomposeunicode=false", "--no-optional-locks", "--literal-pathspecs",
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


_FLAGS = {"+assume-unchanged", "+skip-worktree"}


def _choice(record):
    """The selected mode/blob, not stat, flags, or intent-to-add's empty placeholder."""
    return record[0].removesuffix(" 0") if record and "+intent-to-add" not in record else None


def _unmerged(record):
    return bool(record and not record[0].endswith(" 0"))


def _head_entries(target, paths):
    from ouroboros.workspace_preflight import git_head_basis

    if not paths:
        return {}
    head, state = git_head_basis(target)
    if state == "unborn":
        return {}
    if state != "known":
        raise OSError("the target's HEAD could not be read")
    wanted = set(paths)
    found = {}
    for row in git_records(lambda *args: _index_read(target, *args), ["ls-tree", "-r", "-z", head], wanted):
        meta, _, raw = row.partition(b"\t")
        if (path := raw.decode("utf-8", "surrogateescape")) in wanted:
            mode, _, oid = meta.decode("ascii").split()
            found[path] = f"{mode} {oid}"
    return found


def apply_index_choices(target, paths, indexed, base, disk, *, require_index_match, file_rows, file_baseline, sparse, neighbours):
    """Admit one apply before writing. Plain apply already proved W=B; a clean dispatch requires I=W.

    File results have exact preimages and do not merge. Preserve a private index selection, a staged removal or
    conflict stages on the plain door. A flagged selection would hide the result, so refuse it before writing.
    """
    from ouroboros.workspace_file_outputs import _git_blob_side, _matches

    files = {row["path"]: row["before"] for row in file_rows or ()}
    exact = files.keys() & (file_baseline or {}).keys()
    candidates = {p for p in paths if _choice(indexed.get(p, ())) != base.get(p)} | exact
    head = _head_entries(target, candidates | neighbours)
    kept = {}
    for path in paths:
        record = indexed.get(path, ())
        entry = _choice(record)
        if _unmerged(record):
            if require_index_match:
                raise ValueError(f"unmerged index stages: {path_for_prose(path)}")
            kept[path] = "unmerged"
        elif require_index_match:
            reference = base if path in files else disk
            sparse_entry = path in sparse and entry == base.get(path) and path not in files
            matches = (entry == head.get(path) or _matches(_git_blob_side(target, entry), files[path])
                       if path in exact else entry == reference.get(path))
            if not matches and not sparse_entry and "+intent-to-add" not in record:
                raise ValueError(f"index and source changed since copy: {path_for_prose(path)}")
        elif path in candidates and entry != head.get(path) and "+intent-to-add" not in record:
            if path in exact and _matches(_git_blob_side(target, entry), files[path]):
                continue  # the copied-file preimage, not B, says what the helper really received
            if flags := _FLAGS.intersection(record):
                raise ValueError(f"separate index selection under {', '.join(sorted(flags))}: {path_for_prose(path)}")
            kept[path] = "staged version" if record else "staged removal"
    # A path that will not stage cannot itself displace a neighbour on the plain door.
    survivors = set(paths) - kept.keys() - {row["path"] for row in file_rows or () if row["after"] is None}
    parents = {str(q) for p in survivors for q in pathlib.PurePosixPath(p).parents}
    for path in sorted(neighbours):
        if path not in parents and not any(str(q) in survivors for q in pathlib.PurePosixPath(path).parents):
            continue
        if not (record := indexed.get(path)):  # a neighbouring entry seen twice may have been removed meanwhile
            raise ValueError(f"the index changed while reading {path_for_prose(path)}")
        if (_FLAGS.intersection(record) or _unmerged(record)
                or "+intent-to-add" not in record and _choice(record) not in (head.get(path), base.get(path))):
            raise ValueError(f"a file/directory change would displace the index entry for {path_for_prose(path)}")
    return kept


def _mark_flags(target: pathlib.Path, flagged: Dict[str, tuple], prefix: str = "", *, write=None) -> str:
    """Set (``prefix="no-"``: clear) the assume-unchanged and skip-worktree flags each record of FLAGGED holds,
    on entries the index holds now. A failed Git command's own words, else ""."""
    for option in ("assume-unchanged", "skip-worktree"):
        group = [path for path, record in flagged.items() if f"+{option}" in record]
        if group:
            args = ["update-index", "-z", f"--{prefix}{option}", "--stdin"]
            proc = (write(args, group, flag=f"+{option}", enabled=not prefix) if write else
                    _git_paths(target, args, group))
            if proc.returncode:
                return _git_failure(proc)
    return ""


def staged_postimage(target: pathlib.Path, paths: List[str], written=None) -> str:
    """One digest of what an apply left, read under the caller's repo lock: the target folder's and its
    ``.git``'s identity, HEAD (a commit, or a positively unborn branch of a new repository), each touched
    path's raw file side and its index entries (stages and flags). ``""`` when any part is unknown: no
    recovery proof, while the original apply's own outcome stands."""
    import hashlib
    import json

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
        files = patch_sides(target, paths)
        entries = index_entries(target, paths)
        if written is not None and entries != {p: written[p] for p in paths if written.get(p) is not None}:
            return ""  # do not let receipt recovery certify a later index selection
        state = [identity, [basis, head, ref], files, entries]
        return hashlib.sha256(json.dumps(state, sort_keys=True).encode("ascii")).hexdigest()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        return ""


def stage_applied(target: pathlib.Path, paths: List[str], indexed: Dict[str, tuple], *,
                  written=None, already_staged=()) -> tuple[str, List[str]]:
    """Stage an applied result by each path's index membership BEFORE the apply (``indexed``).

    A path the index tracked stages its new state, deletion included, under any ignore rule:
    ``add -u`` never consults them, and tracking was the project's own choice. An assume-unchanged or
    skip-worktree entry would not stage that way (``add -u`` skips the first silently and refuses the
    second), so its flag is cleared, ``update-index`` stages it, and the recorded flag returns on the
    entry the index still holds. The entries Git already staged only need ignore policy and flag restoration. A new path stages
    ordinarily unless the target's ignore rules, as the apply left them, exclude it: it stays
    delivered in the working tree and out of the index (a three-way apply's own entry is removed),
    returned by name; forcing it in would rewrite the project's policy. A path neither present nor
    tracked (an untracked file the result deleted), or a deletion a three-way apply already staged,
    has nothing to stage. Pathspecs are literal. Returns ``(git_failure, delivered_unindexed)``."""
    def write(args, group, *, flag=None, enabled=False, remove=False):
        if written is None:
            return _git_paths(target, args, group)
        before = {p: written[p] for p in write_footprint(group, written)}
        if not index_matches(target, before, group):
            raise ValueError("the index changed before staging; its newer entries were left alone")
        if flag is not None:
            changes = {p: _set_index_flag(before[p], flag, enabled) for p in group}
        else:
            changes = _index_changes({p: None if remove else choices[p] for p in group}, before)
        expected = {**before, **changes}
        proc = _git_paths(target, args, group)
        if not proc.returncode:
            if not index_matches(target, expected, group):
                raise ValueError("Git did not stage the result: the index changed or the write did not land")
            written.update(expected)
        return proc

    tracked = [path for path in paths if path in indexed]
    if gone := [path for path in tracked if not work_domain.lexists(target / path)]:
        held = {p for p in gone if written[p]} if written is not None else index_entries(target, gone)
        tracked = [path for path in tracked if path not in gone or path in held]
    flagged = {path: indexed[path] for path in tracked
               if {"+assume-unchanged", "+skip-worktree"} & set(indexed[path])}
    new = [path for path in paths if path not in indexed and work_domain.lexists(target / path)]
    ignored: List[str] = []
    if new:  # check-ignore refuses literal pathspecs; a ./ spelling keeps a leading ':' a plain name
        probe = _git_paths(target, ["check-ignore", "--no-index", "-z", "--stdin"], new, b"./")
        if probe.returncode not in (0, 1):
            return _git_failure(probe), []
        ignored = sorted(item.decode("utf-8", errors="surrogateescape")[2:]
                         for item in probe.stdout.split(b"\0") if item)
    content = set(paths) - set(already_staged) - set(ignored)
    choices = (_worktree_records(target, sorted(content), written, _index_assume_flag(target))
               if written is not None and content else {})
    to_clear = {p: indexed[p] for p in flagged if p in content}
    if failure := _mark_flags(target, to_clear, "no-", write=write):
        return failure, []
    stdin_specs = ["--pathspec-from-file=-", "--pathspec-file-nul"]
    for args, group, remove in (
        (["update-index", "-z", "--add", "--remove", "--replace", "--stdin"], list(to_clear), False),
        (["add", "-u", *stdin_specs], [p for p in tracked if p in content and p not in flagged], False),
        (["add", *stdin_specs], sorted(content.intersection(new)), False),
        (["update-index", "-z", "--force-remove", "--stdin"],
         [p for p in ignored if written is None or written[p] is not None], True),
    ):
        if group and (proc := write(["--literal-pathspecs", *args], group, remove=remove)).returncode:
            return _git_failure(proc), []
    held = written if written is not None else index_entries(target, list(flagged)) if flagged else {}
    failure = _mark_flags(target, {p: record for p, record in flagged.items() if held.get(p)}, write=write)
    return failure, [] if failure else ignored


def write_footprint(names, known):
    """A successful write can also displace a known entry at the same file/directory name."""
    names = set(names)
    parents = {str(q) for path in names for q in pathlib.PurePosixPath(path).parents}
    return sorted(p for p in known if p in names or p in parents
                  or any(str(q) in names for q in pathlib.PurePosixPath(p).parents))


def index_matches(target, expected, paths):
    """Positive scope proof, including neighbours newly added by a different Git writer."""
    scope = set(expected) | index_neighbours(target, paths, include_touched=True)
    return index_entries(target, sorted(scope)) == {p: record for p, record in expected.items() if record is not None}


def _index_changes(changes, known):
    """An inserted entry can displace file/directory neighbours; flag commands never supply an insertion."""
    return {**dict.fromkeys(write_footprint((p for p, row in changes.items() if row), known)), **changes}


def _set_index_flag(row, flag, enabled):
    if not row:
        return row
    others = set(row[1:]) - {flag}
    return (row[0], *sorted(others | ({flag} if enabled else set())))


def _index_assume_flag(target):
    proc = work_domain.run(["git", "config", "--type=bool", "--get", "core.ignorestat"],
                           cwd=str(target), capture_output=True)
    if proc.returncode not in (0, 1) or (proc.returncode and proc.stderr):
        raise ValueError(_git_failure(proc))
    return ("+assume-unchanged",) if proc.stdout.strip() == b"true" else ()


def expected_indexed_patch(target, patch_path, paths, written, *, merge):
    """Use Git's disposable index to derive the postimage before the real apply.

    Without drift plain cached apply suffices, including on Git without cached three-way support. With drift,
    unmerged entries prove a projected conflict, not failed preparation: leave the real conflict to Git.
    """
    paths = set(paths)
    relevant = write_footprint(paths, written)
    choices = {p: entry for p in relevant if (entry := _choice(written[p]))}
    with observed_index(target, private_objects=True) as git:
        git("read-tree", "--empty")
        stage_index_info(git, choices)
        try:
            with patch_path.open("rb") as patch:
                args = ("--cached", "--3way") if merge else ("--cached",)
                git("apply", *args, "-", source=patch)
        except subprocess.CalledProcessError as exc:
            if merge and git("ls-files", "--unmerged", "-z"):
                return None
            raise ValueError(f"Git could not prepare the indexed patch: {_git_failure(exc)}") from exc
        projected = observed_entries(git, relevant)
    flags = _index_assume_flag(target)
    expected = dict(written)
    for path in relevant:
        entry = projected.get(path)
        if path in paths or entry != choices.get(path):
            expected[path] = (f"{entry} 0", *flags) if entry else None
    return expected


def record_indexed_patch(target, paths, written, expected, *, verify_files):
    """Recognize only the precomputed result; never take ownership of a later index write."""
    if expected is None:
        raise ValueError("Git reported success for an unmerged patch projection")
    if verify_files:  # a genuine merge need not pass a textual inverse check
        disk = _worktree_records(target, sorted(paths), expected, ())
        if any(_choice(disk[p]) != _choice(expected[p]) for p in paths):
            raise ValueError("working files do not match Git's merged patch result")
    if not index_matches(target, expected, paths):
        raise ValueError("the index changed or does not match Git's patch result; no rollback was attempted")
    written.update(expected)


def patch_sides(target, paths):
    """Raw touched leaves, not Git's filtered view; do not follow a replaced directory's symlink."""
    from ouroboros.workspace_file_outputs import _side

    sides = {}
    for p in paths:
        rel = pathlib.Path(p)
        if not rel.parts or rel.anchor or ".." in rel.parts:
            raise ValueError(f"not a patch path under the target: {p!r}")
        kind = patch_kind(target, p)
        path = target / rel
        if kind != "missing" and not work_domain.settle(path.parent).is_relative_to(work_domain.settle(target)):
            raise ValueError(f"patch path no longer names a file under the target: {p!r}")
        sides[p] = "directory" if kind == "dir" else _side(path) if kind != "missing" else None
    return sides


def patch_kind(target, path):
    try:
        return "missing" if beyond_symlink(target, path) else work_domain.kind(target / path)
    except NotADirectoryError:
        return "missing"  # a file already stands where the path's parent would be


def _worktree_records(target, paths, basis, flags):
    """Derive mode and filtered blob from the file and the known index mode (core.filemode may be false)."""
    choices = {p: entry for p in paths if (entry := _choice(basis.get(p)))}
    # A tracked file removed for a directory counts as a deletion; Gitlinks keep their own form.
    check = [p for p in paths if (kind := patch_kind(target, p)) != "missing"
             and (kind != "dir" or choices.get(p, "").startswith("160000 "))]
    actual = {}
    if check:
        with observed_index(target) as git:
            git("read-tree", "--empty")
            stage_index_info(git, {p: choices[p] for p in check if p in choices})
            actual = stage_worktree(git, check)
    return {p: (f"{actual[p]} 0", *flags) if p in actual else None for p in paths}


def beyond_symlink(target: pathlib.Path, path: str) -> bool:
    """Whether a directory on PATH's way (relative to TARGET) is a symbolic link, read top-down as Git reads it
    (``has_symlink_leading_path``: the walk ends at the first name that is no directory). Git keeps no file beyond
    such a link, and its pathspec commands (``add``, ``add --refresh``) refuse the name."""
    parts = pathlib.PurePosixPath(path).parts[:-1]
    for depth in range(1, len(parts) + 1):
        if (found := work_domain.kind(target.joinpath(*parts[:depth]))) != "dir":
            return found == "link"
    return False


def restore_index(target: pathlib.Path, paths: List[str], indexed: Dict[str, tuple], *, written=None, require_settled=False) -> str:
    """Return every path of PATHS whose index record differs from INDEXED to it, then prove it: all stages in
    one ``--index-info`` write (absent before means removed), the written entries' stat cache refreshed for
    exactly those paths, then the flags Git kept beside them. An intent-to-add entry has no content to write:
    ``add -N`` recreates exactly that intent, ``-f`` only because ignore rules may cover the name. No other
    entry is written. Integration carries an unsettled rollback process to its receipt. Returns a diagnostic
    unless the index holds INDEXED again."""
    try:
        now = index_entries(target, paths)
        if written is not None and now != {p: row for p, row in written.items() if row is not None}:
            return "the index changed; no index restore was attempted"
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
        if require_settled and work_domain.exit_unconfirmed(exc):
            raise
        return f"{type(exc).__name__}: {exc}"
    return "" if all(now.get(path) == indexed.get(path) for path in changed) else "the index still differs"


def sparse_absent(target: pathlib.Path, paths: List[str], indexed: Dict[str, tuple]) -> List[str]:
    """Skip-worktree paths absent from the tree before the apply: a three-way apply materializes them."""
    return [path for path in paths if "+skip-worktree" in indexed.get(path, ()) and not (
        work_domain.exists(target / path) if work_domain.is_work(target) else os.path.lexists(target / path))]


def undo_applied(target, patch_path, prepared, paths, indexed, sparse, *, observed, unproven=()):
    """Reverse only the effects that still match the attempt's witnesses, never a guess at a partial apply."""
    from ouroboros.workspace_preflight import git_head_basis

    head, before, after, written = observed
    problems = []

    def owns_index():
        return git_head_basis(target) == head and index_matches(target, written, paths)

    def attempt(label, action):
        try:
            detail = action()
        except Exception as exc:
            if work_domain.exit_unconfirmed(exc):
                detail = "; ".join([*problems, f"{label}: {exc}"])
                raise work_domain.WorkDomainUnsettled(detail, getattr(exc, "result", None)) from exc
            detail = f"{type(exc).__name__}: {exc}"
        if detail:
            problems.append(f"{label}: {detail}")
        return not detail

    def reverse():
        if (proc := git_apply(target, patch_path, ["--check", "--reverse"])).returncode:
            return _git_failure(proc)
        if not owns_index() or patch_sides(target, after) != after:
            return "working files, HEAD or the index changed; no reverse patch was applied"
        proc = git_apply(target, patch_path, ["--reverse"])
        return _git_failure(proc) if proc.returncode else ""

    def remove_sparse(path):
        path = target / path
        if work_domain.is_work(path):
            work_domain.remove(path)
        else:
            path.unlink(missing_ok=True)

    if not owns_index():
        return False, "HEAD or the index changed; no rollback was attempted"
    if patch_sides(target, after) != after:
        return False, "working files changed; no rollback was attempted"
    if prepared:
        attempt("file rollback", prepared.rollback)
    if unproven:
        problems.append("patch and index left for inspection: the merge used pre-existing edits or its preimages could "
                        f"not be proved for {', '.join(map(repr, unproven))}")
        return False, "; ".join(problems)
    if patch_path is not None and attempt("patch reversal", reverse):
        for p in sparse:  # the indexed apply materialized an omitted file
            attempt(f"sparse file {p}", lambda: remove_sparse(p))
    if patch_sides(target, before) != before or (prepared and not prepared.verify_restored()):
        problems.append("working files did not return to their original state")
    if not owns_index():
        problems.append("HEAD or the index changed; no index restore was attempted")
    else:
        attempt("index restore", lambda: restore_index(target, paths, indexed, written=written, require_settled=True))
    return not problems, "; ".join(problems)


def apply_and_stage(target, patch_path, prepared, paths, indexed, sparse, *, three_way, patch_names=None,
                    drifted=(), index_preserved=None, observe_completion=False, admission_check=None):
    """The common write boundary: one Git apply, exact file transfers, then observed staging.

    PATHS includes the kept index choices; INDEXED may include index neighbours. DRIFTED names preimages
    that a three-way apply may synthesize but cannot safely reverse, except proven sparse absences.
    """
    from ouroboros.workspace_preflight import git_head_basis

    result = dict(proc=None, staging_failure="", unindexed=[], reverted=False)
    names = ([] if patch_path is None else list(patch_names) if patch_names is not None else
             [p for p in paths if not prepared or p not in prepared.paths])
    kept = index_preserved or {}
    footprint = sorted(set(paths) | set(indexed))
    written = {p: indexed.get(p) for p in footprint}
    try:
        head = git_head_basis(target)
        if head[1] == "unknown":
            raise OSError("the target's HEAD could not be read")
        before = patch_sides(target, names)
        sparse = [p for p in sparse if p in before and before[p] is None]
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {**result, "drift_error": f"the target's preimages could not be read: {exc}"}
    unproven = sorted(set(drifted).difference(sparse))
    try:
        expected = (expected_indexed_patch(target, patch_path, names, written, merge=bool(unproven))
                    if patch_path is not None and three_way else None)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {**result, "index_refusal": f"could not verify the indexed patch before apply: {exc}"}
    if admission_check and (refusal := admission_check()):
        return {**result, "admission_refusal": refusal}
    try:
        if git_head_basis(target) != head or not index_matches(target, written, paths):
            return {**result, "index_refusal": "HEAD or the index changed before apply"}
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {**result, "drift_error": f"the target's index could not be rechecked: {exc}"}

    phase = "patch apply"
    after = {}
    try:
        proc = (git_apply(target, patch_path, ["--3way", "--index"] if three_way else [], text=True)
                if patch_path is not None else subprocess.CompletedProcess([], 0, "", ""))
        result["proc"] = proc
        phase = "patch verification"
        if proc.returncode:
            failure = f"patch apply failed: {_git_failure(proc)}"
            if proc.returncode in (1, 128) and not work_domain.is_work(target):
                if (patch_sides(target, names) == before and git_head_basis(target) == head
                        and index_matches(target, written, paths)):
                    return result  # a direct Git refusal left the touched files and index as they were
                if proc.returncode == 1 and three_way:  # also reports a conflict Git wrote to the index
                    result["transfer_reached"] = any(_unmerged(row) and row != indexed.get(p)
                                                     for p, row in index_entries(target, names).items())
            return _retain_failed_apply({**result, "uncertain": True}, prepared, failure)
        if patch_path is not None:
            after = patch_sides(target, names)
            # A direct inverse check detects missed writes (e.g. a Windows unlink denial with exit 0).
            # A genuine three-way merge instead proves its postimage against Git's index projection.
            if not drifted and git_apply(target, patch_path, ["--reverse", "--check"]).returncode:
                failure = "Git exited 0, but its patch result could not be verified"
                if after == before and git_head_basis(target) == head and index_matches(target, written, paths):
                    return {**result, "proc": subprocess.CompletedProcess(proc.args, 1, "", failure)}
                return _retain_failed_apply({**result, "uncertain": True}, prepared, failure)
            if three_way:
                record_indexed_patch(target, names, written, expected, verify_files=bool(drifted))
            result["transfer_reached"] = True
        phase = "file result apply"
        if prepared:
            prepared.apply()
            result["transfer_reached"] = bool(result.get("transfer_reached") or prepared.write_confirmed)
            if not prepared.verify_applied():
                raise OSError("file outputs changed before staging")
        result["transfer_complete"] = True
        phase = "Git staging"
        failure, ignored = stage_applied(target, [p for p in paths if p not in kept], indexed,
                                        written=written, already_staged=names if three_way else ())
        if not failure:
            if not index_matches(target, written, paths):
                raise ValueError("the index changed during staging")
            result["index_preserved"] = kept
            # Present staged removals also go through the existing nested received-file channel.
            result["unindexed"] = sorted(set(ignored) | {p for p in kept if p not in indexed
                                                        and patch_kind(target, p) in ("file", "link")})
            if observe_completion:
                result["postimage_sha256"] = staged_postimage(target, paths, written)
            return result
    except Exception as exc:
        failure = f"{phase} failed: {type(exc).__name__}: {exc}"
        if getattr(exc, "process_not_started", None) is True and (
            phase == "patch apply" or (phase == "file result apply" and patch_path is None and not prepared.applied)
        ):
            return {**result, "proc": None, "not_started": failure}
        if phase == "file result apply" and prepared and prepared.write_confirmed:
            result["transfer_reached"] = True
        if result["proc"] is None or work_domain.exit_unconfirmed(exc):
            result.update(uncertain=True, process_unconfirmed=True)
        if phase == "patch verification":
            result["uncertain"] = True  # neither complete transfer nor owned reversal is established

    if not result.get("uncertain"):
        try:
            result["reverted"], problems = undo_applied(
                target, patch_path, prepared, footprint, indexed, sparse,
                observed=(head, before, after, written), unproven=unproven if three_way else ())
            if problems:
                result["rollback_problem"] = problems
        except Exception as exc:
            result["rollback_problem"] = f"rollback could not be verified: {exc}"
            if work_domain.exit_unconfirmed(exc):
                result.update(uncertain=True, process_unconfirmed=True)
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


def staging_receipt(count: int, unindexed: List[str], kept=None, *, has_verdict=False) -> tuple[str, str, str]:
    """Only shorten kept names when their full list has a delivered verdict address."""
    if kept:
        ignored = sorted(set(unindexed) - kept.keys())  # unindexed also carries present staged removals to native capture
        _, ignored_note, _ = staging_receipt(count, ignored)
        shown = list(kept.items())[:20] if has_verdict else kept.items()
        names = [f"{path_for_prose(p)} ({why})" for p, why in shown]
        suffix = f" (+{len(kept) - len(names)} more in the verdict)" if len(kept) > len(names) else ""
        staged = count - len(ignored) - len(kept)
        staged_count = f"{staged} staged, " if staged else ""
        return (f"{count} file(s), {staged_count}{len(kept)} index entries left unchanged",
                ignored_note + f"\nIndex left unchanged for {', '.join(names)}{suffix}; helper edits reached the working tree. "
                "A plain git commit takes what is currently in the index, once any unmerged entries are resolved.",
                "Nothing was committed; review working and staged changes separately")
    if not unindexed:
        return f"{count} file(s), staged", "", "Changes are staged but NOT committed"
    shown = ", ".join(unindexed[:20]) + (f" (+{len(unindexed) - 20} more)" if len(unindexed) > 20 else "")
    return (f"{count} file(s), {count - len(unindexed)} staged",
            f"\nDelivered, not indexed by the project's ignore rules: {len(unindexed)} new file(s) stay "
            f"unstaged in the working tree, out of any commit unless added deliberately: {shown}.",
            "The other changes are staged but NOT committed; the files named above are not staged at all")
