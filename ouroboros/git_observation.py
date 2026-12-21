"""Host Git observations: no index writes, content-confirmed changed paths, a private index that reads the disk."""

from __future__ import annotations

import codecs
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import new as new_hash, sha256
import os
from pathlib import Path
import re
import stat
import subprocess
from typing import Callable, Dict, Iterable, Iterator, Mapping, Optional, Sequence, Union

from ouroboros import argv_budget
from ouroboros.git_selection import read_git_marker
from ouroboros.platform_layer import IS_WINDOWS


_local_objects_only = ContextVar("git_local_objects_only", default=False)


@contextmanager
def local_git_objects(*, enabled: bool = True) -> Iterator[None]:
    """Read the objects already on disk; do not change the process environment or another thread's fetch."""
    token = _local_objects_only.set(_local_objects_only.get() or enabled)
    try:
        yield
    finally:
        _local_objects_only.reset(token)


def dispatch_basis(root, head, tree, inventory, git):
    """Snapshot and index agreement with HEAD, or with a positively empty unborn source."""
    if head:
        return (tree == git(root, "rev-parse", f"{head}^{{tree}}").stdout.strip(),
                git(root, "diff-index", "--cached", "--quiet", head, "--", check=False).returncode == 0)
    from ouroboros.workspace_preflight import git_head_basis

    empty = not inventory and git_head_basis(root)[1] == "unborn"
    return empty, empty and not git(root, "ls-files", "--stage", "-z").stdout


def git_output_line(raw: bytes) -> str:
    """Remove only Git's final line terminator, never bytes in the reported path."""
    ending = b"\r\n" if IS_WINDOWS and raw.endswith(b"\r\n") else b"\n"
    return raw.removesuffix(ending).decode("utf-8", "surrogateescape")


def nul_git_rows(raw: bytes) -> list[bytes]:
    """Read complete NUL-delimited Git path records, including an empty inventory."""
    if not isinstance(raw, bytes):
        raise ValueError("Git path inventory was not returned as bytes")
    if not raw:
        return []
    rows = raw[:-1].split(b"\0")
    if not raw.endswith(b"\0") or b"" in rows:
        raise ValueError("incomplete Git path inventory")
    return rows


def git_directory_scan_warning(stderr: str) -> str:
    """Git can skip directories or rule sources even when a C-locale inventory exits zero."""
    return next((line for line in stderr.splitlines() if line.startswith((
        "warning: could not open directory ", "warning: unable to access ", "warning: unable to read ",
    ))), "")


def git_status_args(*, expand_untracked: bool = False) -> tuple[str, ...]:
    """Override display settings that can hide untracked files; normal keeps collapsed directory rows."""
    return "status", "--porcelain", "--untracked-files=all" if expand_untracked else "--untracked-files=normal"


def git_scan_env() -> dict[str, str]:
    """Pin the locale of scan diagnostics, including Git's gettext language override."""
    return host_git_env({**os.environ, "LANGUAGE": "C"})


def git_scan_output(stdout: bytes, stderr: bytes) -> tuple[str, str, str]:
    """Display stdout, stderr and the incomplete-scan warning, independently of the runner's exit code.

    With core.quotePath=false output can contain non-UTF-8 path bytes. Decoded display text does
    not select files; consumers needing exact paths must request a NUL-delimited inventory.
    """
    out, err = (part.decode("utf-8", "backslashreplace") for part in (stdout, stderr))
    return out, err, git_directory_scan_warning(err)


def git_reflog_empty(repo: Path, address: str) -> bool:
    """Whether Git's absolute reflog address is absent or empty in its own domain."""
    from ouroboros import work_domain

    in_work = work_domain.is_work(repo)
    try:
        if in_work:
            return not work_domain.read_at_work_address(address, limit=1, timeout_sec=5)
        path = Path(address)
        return path.is_absolute() and path.stat().st_size == 0
    except FileNotFoundError as exc:
        # A missing executor is not a missing file. The reader names the file only on a settled ENOENT.
        return not in_work or (exc.filename == address and not getattr(exc, "process_not_started", False))
    except RuntimeError as exc:
        if in_work and getattr(exc, "process_not_started", None) is True:
            return False  # The executor refused admission before a read; no evidence about the reflog.
        raise


def numstat_paths(output: Union[str, bytes], command: Sequence[str],
                  read: Callable[[Sequence[str]], Union[str, bytes]], *,
                  first_only: bool = False) -> list[str]:
    """Read ``--numstat -z`` paths, confirming binary rows through the same reader.

    Without index refresh, Git can emit ``-\t-`` for identical binary bytes.
    A plain patch compares content and emits only a binary summary (no --binary
    payload). Confirm candidates together, split only for the argv transport
    budget. Disable rename detection in that probe so each patch header names
    one path twice; map either changed side back to the original rename/copy.
    An emptiness-only caller stops at its first confirmed row or batch.
    """
    if isinstance(output, bytes):
        output = output.decode("utf-8", "surrogateescape")
    fields, rows, binaries = iter(output.split("\0")), [], {}
    for row in fields:
        if not row:
            continue
        added, deleted, path = row.split("\t", 2)
        sources = [path] if path else [next(fields), next(fields)]
        binary = added == deleted == "-"
        if first_only and not binary:
            return [sources[-1]]
        rows.append((sources, binary))
        if binary:
            binaries.update((p, sources[-1]) for p in sources)
    if not binaries:
        return [sources[-1] for sources, _ in rows]
    scope = list(command[:command.index("--")] if "--" in command else command)
    probe = [arg for arg in scope if arg not in {"--numstat", "-z"}]
    probe.extend(["--patch", "--no-ext-diff", "--no-textconv", "--no-renames",
                  "--no-color", "--no-prefix", "--line-prefix=", "--"])
    confirmed = set()
    for batch in _pathspec_batches(probe, binaries):
        patch = read([*probe, *batch])
        if isinstance(patch, str):
            patch = patch.encode("utf-8", "surrogateescape")
        for line in patch.split(b"\n"):
            if not line.startswith(b"diff --git "):
                continue
            pair = line[len(b"diff --git "):]
            name = pair[:len(pair) // 2]  # equal halves, even with spaces or C quoting
            if name.startswith(b'"'):
                name = codecs.escape_decode(name[1:-1])[0]
            path = name.decode("utf-8", "surrogateescape")
            if first_only and path in binaries:
                return [binaries[path]]
            confirmed.add(path)
    return [sources[-1] for sources, binary in rows
            if not binary or any(p in confirmed for p in sources)]


def _pathspec_batches(probe: Sequence[str], paths: Iterable[str]) -> Iterator[list[str]]:
    """Keep literal argv batches within the host's encoded transport budget."""
    budget = (argv_budget.system_argv_limit_bytes() - argv_budget.DEFAULT_HEADROOM_BYTES
              - argv_budget.argv_env_bytes(probe, host_git_env()))
    batch, size = [], 0
    for path in paths:
        spec = f":(literal){path}"
        # Reserve quoting expansion on Windows and pointer overhead on POSIX.
        cost = 2 * argv_budget.encoded_arg_bytes(spec) + 8
        if batch and size + cost > budget:
            yield batch
            batch, size = [], 0
        batch.append(spec)
        size += cost
    if batch:
        yield batch


def host_git_env(env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Disable optional locks and diff refresh without disabling writer locks.

    Append invocation config instead of replacing the caller's Git settings.
    Git ignores an empty count; invalid counts must reach Git unchanged so its
    ordinary return code and stderr, rather than a Python exception, describe it.
    """
    result = dict(os.environ if env is None else env)
    result.update(LC_ALL="C", LANG="C", GIT_OPTIONAL_LOCKS="0")
    if _local_objects_only.get():  # older Git may try lazy fetch, but no transport is permitted
        result.update(GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="")
    count = result.get("GIT_CONFIG_COUNT") or "0"
    # Git parses an ASCII decimal with strtoul, not Python's Unicode/underscore
    # integer syntax. Preserve invalid input for Git's own diagnostic.
    if re.fullmatch(r"[ \t\r\n\v\f]*[+-]?[0-9]+", count) is None:
        return result
    try:
        slot = int(count)
    except ValueError:
        return result
    if slot < 0:
        return result
    result["GIT_CONFIG_COUNT"] = str(slot + 1)
    result[f"GIT_CONFIG_KEY_{slot}"] = "diff.autoRefreshIndex"
    result[f"GIT_CONFIG_VALUE_{slot}"] = "false"
    return result



def merge_head_record(repo: Path, raw_path: bytes) -> str:
    """One full object ID, or '' only for a missing MERGE_HEAD at Git's reported path."""
    if not raw_path.endswith(b"\n"):
        raise ValueError("Git did not return the MERGE_HEAD path")
    path = repo / os.fsdecode(raw_path.removesuffix(b"\n").removesuffix(b"\r"))
    if path.name != "MERGE_HEAD":
        raise ValueError("Git returned an invalid MERGE_HEAD path")
    try:
        value = read_git_marker(path, 128)
    except FileNotFoundError:
        if not path.parent.is_dir():
            raise ValueError("the worktree's Git directory is unavailable")
        return ""
    if re.fullmatch(rb"[a-f0-9]{40}(?:[a-f0-9]{24})?", value):
        return value.decode("ascii")
    raise ValueError("MERGE_HEAD is not a single valid object ID")


def unhide_live_entries(git: Callable[..., bytes], present: Callable[[str], bool]) -> set[str]:
    """Let a PRIVATE index copy read its entries from the disk, as the files' own readers do.

    ``assume-unchanged`` and ``skip-worktree`` make Git answer from the index instead of the file. The first is
    cleared on every entry, the second where ``present(path)`` finds the path (a link counts as itself), so a
    later diff or ``update-index`` sees the live bytes; staged blobs and modes stay. An absent skip-worktree
    entry (a sparse checkout's) keeps its flag and indexed blob; those paths are returned. The copy must keep
    the real index's time: Git re-reads an entry not older than its index (racily clean), and a fresh time
    would let a same-size edit pass as unchanged. ``git(*args, stdin=...)`` runs Git with the copy as
    ``GIT_INDEX_FILE``, returning stdout bytes or raising."""
    assumed, skipped, absent = [], [], set()
    for item in git("ls-files", "-v", "-z").split(b"\0"):
        tag, _, raw = item.partition(b" ")
        if not raw:
            continue
        path = raw.decode("utf-8", errors="surrogateescape")
        if tag[:1].islower():  # `ls-files -v` lowercases an assume-unchanged entry's tag
            assumed.append(path)
        if tag[:1] in (b"S", b"s"):
            if present(path):
                skipped.append(path)
            else:
                absent.add(path)
    for option, paths in (("--no-assume-unchanged", assumed), ("--no-skip-worktree", skipped)):
        if paths:
            git("update-index", "-z", option, "--stdin",
                stdin=b"".join(path.encode("utf-8", errors="surrogateescape") + b"\0" for path in paths))
    return absent


class RawProofError(OSError):
    """The selected raw comparison could not be read; never a verdict of equality or change."""

    def __init__(self, detail: str, paths: Iterable[str]) -> None:
        super().__init__(detail)
        self.paths = sorted(paths)


def _raw_regular_candidates(output: bytes, wanted: set[str]) -> Dict[str, tuple[bytes, bytes]]:
    fields = output.split(b"\0")
    entries, unmerged = {}, set()
    for meta, raw in zip(fields[0::2], fields[1::2]):
        path = raw.decode("utf-8", "surrogateescape")
        if path not in wanted:
            continue
        old, new, oid, _, status = meta[1:].split()
        if status == b"U":  # diff-files may ALSO report a stage-2 file as M
            unmerged.add(path)
        elif status == b"M" and old == new and old in (b"100644", b"100755"):
            entries[path] = (old, oid)
    return {path: entry for path, entry in entries.items() if path not in unmerged}


def _hash_path_line(path: str) -> bytes:
    # hash-object --stdin-paths takes line records with Git's C quoting, not NUL or shell quoting.
    return b'"' + b"".join(b"\\%03o" % c if c < 32 or c in b'"\\\x7f' else bytes((c,))
                           for c in path.encode("utf-8", "surrogateescape")) + b'"\n'


def _regular_stamp(lstat: Callable[[str], os.stat_result], path: str, *, symlinks=False) -> tuple:
    try:
        info = lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return ()
    if not (stat.S_ISREG(info.st_mode) or symlinks and stat.S_ISLNK(info.st_mode)):
        return ()
    return _stat_stamp(info)


def _stat_stamp(info: os.stat_result) -> tuple:
    return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def native_preimage_dirs(root: Path, paths: Iterable[str]):
    """Hold each native source directory once per pass, anchored at the work mapping when present."""
    from ouroboros import work_domain
    from ouroboros.confined_files import confined_directory, native_name

    groups = {}
    managed = work_domain.managed()
    if managed and (spelling := work_domain.work_spelling(root)):
        root = Path(spelling)
    for relative in paths:
        *parent, leaf = relative.split("/")
        if not all(map(native_name, (*parent, leaf))):
            continue
        anchor = root
        if managed:
            path = root / relative
            spelling = work_domain.work_spelling(path)
            # Inside an already bound root, no descendant link chooses a new anchor.
            if spelling and spelling == os.path.abspath(path):
                try:
                    mapped_root, parts = work_domain._anchor(spelling)
                except work_domain.WorkDomainRefused:
                    continue
                if not parts:  # The configured mapping root itself is not a leaf file.
                    continue
                anchor, parent = Path(mapped_root), parts[:-1]
        groups.setdefault((anchor, tuple(parent)), []).append((relative, leaf))
    for (anchor, parent), names in groups.items():
        try:
            with confined_directory(anchor, parent) as directory:
                def lstat(leaf):
                    if IS_WINDOWS:
                        return os.lstat(anchor.joinpath(*parent, leaf))
                    return work_domain._final_lstat(directory, leaf)
                yield directory, lstat, names
        except (OSError, ValueError):
            continue  # The consumer records a gap for each affected path, not a false equality.


def raw_blob_digest(object_format: str, size: int):
    return new_hash(object_format, f"blob {size}\0".encode("ascii"))


def raw_blob_side(directory, name: str, stamp: tuple, object_format: str):
    """Observe raw Git and file-result identities from one confined regular-file stream, before staging."""
    source, opened = directory.open_for_read(name)
    with source:
        opened_stamp = _stat_stamp(opened)
        # Windows pathname and CRT descriptor stats can encode volume IDs differently.
        same = (opened_stamp[3:5] == stamp[3:5] and directory.identity(name) == directory.identity(held=source)
                if IS_WINDOWS else opened_stamp == stamp)
        if not same:
            raise OSError(f"native source changed before reading: {name}")
        size = remaining = opened.st_size
        git_digest, file_digest = raw_blob_digest(object_format, size), sha256()
        while chunk := source.read(min(1024 * 1024, remaining + 1)):
            remaining -= len(chunk)
            if remaining < 0:
                raise OSError(f"native source grew while reading: {name}")
            git_digest.update(chunk)
            file_digest.update(chunk)
        if remaining or _stat_stamp(os.fstat(source.fileno())) != opened_stamp:
            raise OSError(f"native source changed while reading: {name}")
    return git_digest.hexdigest().encode("ascii"), {
        "kind": "file", "size": size, "sha256": file_digest.hexdigest(), "mode": stat.S_IMODE(stamp[2])}


def raw_blob_ids(git: Callable[..., bytes], paths: Iterable[str]) -> Dict[str, bytes]:
    """Hash the named regular files without filters or object writes, in one literal batch."""
    names = list(paths)
    if not names:
        return {}
    blobs = git("hash-object", "--no-filters", "--stdin-paths", stdin=b"".join(map(_hash_path_line, names))).splitlines()
    if len(blobs) != len(names) or any(len(oid) not in (40, 64) or oid.strip(b"0123456789abcdef") for oid in blobs):
        raise ValueError("Git did not return one raw blob ID per selected file")
    return dict(zip(names, blobs))


def raw_unchanged_paths(git: Callable[..., bytes], lstat: Callable[[str], os.stat_result],
                        base: Union[str, Mapping[str, tuple[bytes, bytes]]], candidates: Iterable[str], *,
                        whole_tree: bool = False, base_sizes: Mapping[str, int] | None = None) -> set[str]:
    """Which apparent regular-file edits actually hold the base's raw blob and Git mode (#4501).

    Only paths compared by Git with a matching stage-0 index entry qualify. A staged change, conflict,
    mode change or path not compared by Git is not evidence of equality. ``base`` is a revision or its
    recorded ``path: (mode, oid)`` bytes. ``git(*args, stdin=b'')`` reads the same index and raises on failure;
    run it and ``lstat(rel)`` from the same worktree top. This is a point-in-time comparison of candidates,
    not a clean-worktree, index-ownership or retirement verdict. Whole-tree snapshots read the diff once and
    intersect with their stage inventory; small selections keep bounded literal pathspecs. No Git writes here.
    """
    wanted = set(candidates)
    if not wanted or not base:
        return set()
    try:
        command = ["diff-files", "--raw", "--no-abbrev", "--no-renames", "--ignore-submodules=all", "-z", "--"]
        raw = (git(*command) if whole_tree else
               b"".join(git(*command, *batch) for batch in _pathspec_batches(["git", *command], sorted(wanted))))
        entries = _raw_regular_candidates(raw, wanted)
        if not entries or git("rev-parse", "--show-prefix").strip():
            return set()
        if isinstance(base, str):
            command = ["diff-index", "--cached", "--name-only", "--no-renames", "-z", base, "--"]
            batches = [()] if whole_tree else _pathspec_batches(["git", *command], sorted(entries))
            staged = {name.decode("utf-8", "surrogateescape") for batch in batches
                      for name in git(*command, *batch).split(b"\0") if name}
            names = sorted(entries.keys() - staged)
        else:
            names = sorted(path for path, entry in entries.items() if base.get(path) == entry)
        wanted = set(names)
        before = {path: stamp for path in names if (stamp := _regular_stamp(lstat, path))
                  and (base_sizes is None or base_sizes.get(path, stamp[3]) == stamp[3])}
        return {path for path, oid in raw_blob_ids(git, before).items()
                if oid == entries[path][1] and before[path] == _regular_stamp(lstat, path)}
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        stderr = getattr(exc, "stderr", None)
        detail = stderr.decode("utf-8", "replace").strip() if isinstance(stderr, bytes) else stderr
        raise RawProofError(f"Raw comparison failed: {detail or exc}", wanted) from exc
