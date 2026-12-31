"""What crosses to a remote engine's host for one native run, and what comes back.

A remote engine (``remote_engines``) sees only its own host's files, so a run's local roots travel. When a start is
sent (``RemoteEngineGateway.start_run``), every root its request names is staged on the host under
``<remote_root>/<invocation>/`` and the request's typed path fields (``scope.root``, ``execution.workspaceRoot``,
``execution.auxiliaryWritableRoots``) name those copies instead; the invocation key makes the place deterministic, so
a retry or an unknown-outcome replay finds the same copy and the engine's own idempotency decides whether a run already
exists. Nothing local is registered or granted on the remote engine: its scope is ephemeral.

The work copy is the selected read-only directory, the bound private copy, or just the starting folder an
investigation was given below that copy's root. A folder's result comes back under that folder; new files ignored
by the parent project are classified here before asking the host for their bytes. A writable nested start without
a binding is refused. Tracked and non-ignored untracked files travel (regular files and links outside Git), with a
nested repository named to the session; it streams as one tar over SSH (the engine's import API attaches documents
to a run; it has no operation that makes a project tree, so SSH is the only channel for a workspace, as for the
engine's own runtime). Typed host sources (``_host_inputs``) travel beside it under ``inputs/`` and ``refs/``:
a file whole or a folder with every entry (internal links as links); missing, unreadable, special or escaping
entries refuse. Paths merely mentioned do not travel. For result and package reviews (``_result_source``), only named
retained sources come from the task store; the workspace omits nested stores and reserved review views, and a No Folder
seat's neutral root sends nothing. Digest-bound inputs are read confined once into one seekable spool; their offsets
bind the Git blobs and tar members to the same bytes. Documents use the engine import API (``delegate_documents``).
Its size on a small install: every remote run and every writable remote reviewer seat keeps one full copy of its
private copy's files and inputs, plus one Git commit of them and a bare clone of it beside the copy (``base.git``, its
own copy of the commit's objects, none shared with the session's ``.git``), on the host until that run's retention
ends (the remover: ``remote_retirement``).

Identity is proven on the host before anything starts: the copy becomes a fresh repository whose one commit is the
staged baseline, committed by Git with nothing of the host's choosing (``remote_collector.neutral_git``) only when the
host's index lists exactly the index computed here (path, mode and blob of every file), and the inputs and references
are re-hashed there against the blobs, links and entry list sent (``remote_stage_mismatch`` otherwise). Files whose
Git content here comes from a filter this computer runs (LFS, for one) refuse before anything is sent
(``remote_git_filter_unsupported``): the host never runs it, so their result could not be read faithfully.
``base.git`` is the collector's baseline at capture, never the session's own ``.git``. The marker
``<folder>/.ouroboros-staged`` records the baseline and the stage's
identity (a digest of everything sent); a later start of the same invocation reuses the copy only when its own
identity is the marker's, and refuses (``remote_stage_changed``) otherwise. A refusal before the POST is certain to
have sent nothing (``unsent``); a folder this call created for it is removed again.

The prompt and instructions are never rewritten: a HOST PATH MAP appended to the instructions (and to a continuation's
prompt, which a resumed session reads when it keeps its first instructions) names where each path of this computer that
travelled is on that host, so the owner's words stay byte for byte. The data root, settings, vendor credentials and the
engine token never travel. SSH runs as the engine's own user or not at all (``remote_user_mismatch``).

A route may instead name a declared remote workspace (a folder the connection lists in ``workspaces``): the run then
works in that folder on the host, nothing of the project is staged (its inputs travel with their own identity marker),
and its changes stay there for the host's owner; the local private copy, if one was made, stays unchanged, captures no
change and is released once the run's work product and evidence have come back.

At terminal capture (``mirror_result``) the collector's own Git (``remote_collector.collector_git``: its index the marker's
own baseline from ``base.git``, the staging's neutral settings, nothing of the session's ``.git``) lists the copy; the
run's ``.review-evidence/`` (Git ignores it, so no patch carries it) comes back into the local copy for the named
evidence retention, its folders and regular files only and never over a local link (``_return_evidence``); its ignored
outputs, and in a starting folder's copy the names its project ignores (``_start_folder_names``), come back in one
return into the capture's ``returned/``, named with their digests in ``returned.json`` before any debt of theirs ends,
where every capture block's ``returned_outputs`` points its readers (``remote_returns``); then that Git's patch streams
into the capture folder. Its staged post-images and the patch share the session's allowance; free space in the
receiving copy is checked before writing it. A file short only of room here waits on the host by name while the rest
comes home and the patch applies; the reconcile sweep brings it into the same capture once there is room left in the
session's allowance (``remote_retirement.room_owed``, ``remote_returns.bring_waiting_home``), with no new model run,
unless the owner let the files go; the run's evidence short of room instead keeps the capture owed until a later try
places it. Until then the host copy (retired only after the capture's disposition) still holds them. The existing
capture and the owner's conflict-checked integration then read that local copy as for a local run. A patch that does
not apply is kept as evidence and refuses typed; one already applied is recognised by its reverse check, so a repeated
capture is idempotent. A continuation in the same private copy has its hand-over make that capture first
(``delegate_continuation._remote_result_home``) or refuses before anything is sent. Every SSH step re-proves the
recorded binding (connection, address, engine home, store: ``remote_engines.bound_gateway``; the engine's own SSH user)
first and works in the folder that binding recorded. The host copy is
retired by the reconcile sweep under the run's disposition lock and the owner's Keep gate, only when the run's own
retention has ended (``remote_retirement.copy_hold``). A reviewer seat's checking copy comes home the same way through
that seat's own capture (``mirror_seat_result``, ``review_checking``), whose receipt the retirement waits for
(``review_capture_owed``); nothing of a reviewer's work is applied to the reviewed product.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import logging
import os
import pathlib
import posixpath
import re
import shlex
import stat
import subprocess
import tarfile
import tempfile
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

from ouroboros import remote_collector as collector
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.launch_roots import packaged_body
from ouroboros.workspace_admission import has_git_metadata, package_git_env

log = logging.getLogger(__name__)

STAGED_MARKER = ".ouroboros-staged"
INPUTS_MARKER = ".ouroboros-inputs"  # a declared remote workspace run's inputs: their identity only
RESULT_PATCH_NAME = "remote_result.patch"
STAGE_MISMATCH_EXIT = 70  # the host's index, or its re-hash of the inputs, did not equal what was sent
_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_GIT = ("git", "-c", "core.quotepath=false")
# One configuration for the local hashing and the host's ``git add``, so the same bytes give the same blobs whatever
# either side's global configuration says (the tree's own ``.gitattributes`` apply on both).
_NEUTRAL = ("-c", "core.autocrlf=false", "-c", "core.safecrlf=false", "-c", "core.fileMode=true",
            "-c", "core.symlinks=true")
_unavailable = ClaudexorUnavailable  # (code, message)


def run_folder(remote_root: str, key: str) -> str:
    """The host folder of one invocation's staged copies (``<remote_root>/<installation_id>/<key>``): one engine's
    host may one day hold several installations' copies, and each keeps to its own (``remote_identity``)."""
    if not remote_root:
        raise _unavailable("remote_root_unconfigured", "This computer names no folder for session copies and its SSH "
                           "user's home was not read, so no copy can be staged there; set Folder for session copies in "
                           "Settings › Claudexor engines.")
    if not key:
        raise _unavailable("remote_staging_unkeyed", "A remote start without an invocation key cannot be staged "
                           "where a retry would find it; nothing was sent.")
    from ouroboros.remote_identity import installation_id

    safe = key if _KEY.fullmatch(key) else hashlib.sha256(str(key).encode("utf-8")).hexdigest()[:32]
    return posixpath.join(remote_root, installation_id(), safe)


def _git(root: pathlib.Path, *args: str, env: Any = None, **options: Any) -> subprocess.CompletedProcess:
    return subprocess.run([*_GIT, "-C", str(root), *args], capture_output=True, env=package_git_env(root, env), **options)


def _toplevel(path: pathlib.Path) -> Optional[pathlib.Path]:
    if packaged_body(path):  # a project may hold the library it lies in; that repository lists none of its files
        return None
    try:
        top = os.fsdecode(_git(path, "rev-parse", "--show-toplevel", check=True, timeout=300).stdout).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        if has_git_metadata(path):
            raise _unavailable("remote_git_unreadable", "Git could not resolve the selected repository; it will not "
                               "be carried as an ordinary folder without its ignore rules.") from exc
        return None
    if not top:
        raise _unavailable("remote_git_unreadable", "Git succeeded without naming a worktree root.")
    return pathlib.Path(top).resolve()


def _unreadable(error: OSError) -> None:
    """``os.walk``'s error hook: a folder that cannot be listed refuses the start; it is never skipped."""
    raise _unavailable("remote_source_unreadable", f"{getattr(error, 'filename', '') or 'A folder'} could not be "
                       f"read ({type(error).__name__}), so the copy sent would miss it; nothing was sent.")


def _readable(path: pathlib.Path, rel: str) -> None:
    if not os.access(path, os.R_OK):
        raise _unavailable("remote_source_unreadable", f"{rel} cannot be read here, so the copy sent would miss it; "
                           "nothing was sent.")


def _git_list(root: pathlib.Path, *args: str) -> List[str]:
    try:
        res = _git(root, "ls-files", "-z", *args, check=True, timeout=300, env={**os.environ, "LC_ALL": "C", "LANGUAGE": "C"})
    except (OSError, subprocess.SubprocessError) as exc:
        raise _unavailable("remote_source_unreadable", "Git could not list the selected files; nothing was sent.") from exc
    if any(line.startswith(b"warning: could not open directory ") for line in res.stderr.splitlines()):
        raise _unavailable("remote_source_unreadable", "Git could not list a directory in the selection; nothing was sent.")
    return [s for s in os.fsdecode(res.stdout).split("\0") if s]


def _leaf(root: pathlib.Path, rel: str) -> Tuple[os.stat_result, Optional[bytes]]:
    """Observe a selected entry through its real parent; a link contributes only its target text."""
    from ouroboros.confined_files import confined_directory, native_name

    parts = rel.split("/")
    if not all(native_name(p) and p.lower() != ".git" for p in parts):
        raise _unavailable("remote_path_unsupported", f"{rel!r} is not a plain work-file name.")
    with confined_directory(root, parts[:-1]) as parent:
        if parent.api is None:
            info = os.stat(parts[-1], dir_fd=parent.handle, follow_symlinks=False)
        else:
            info = os.lstat(root.joinpath(*parts))
        if stat.S_ISLNK(info.st_mode):
            target = (os.readlink(parts[-1], dir_fd=parent.handle)
                      if parent.api is None and os.readlink in os.supports_dir_fd else os.readlink(root.joinpath(*parts)))
            return info, os.fsencode(target)
        if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise _unavailable("remote_source_unsupported", f"{rel!r} is a reparse point; nothing was sent.")
        return info, None


def _selected_files(root: pathlib.Path, *, git: bool, skip: Any = None,
                    file_ids: Optional[Dict[str, Tuple[int, int]]] = None) -> Tuple[List[str], List[Dict[str, str]]]:
    """``(relative paths to send, excluded rows)``: exactly what the run's own copy holds (a Git tree's tracked and
    non-ignored untracked files, plus the ignored views a reviewer session reads there, else every file and link below
    ``root`` outside ``.git``): no selection of its own beyond the copy's, whose snapshot already left nested
    repositories out; a folder Git lists (a submodule, a nested repository) is named. A result seat's ``skip``
    excludes reserved paths even without Git ignore rules; ``file_ids`` records regular files for alias exclusion."""
    excluded: List[Dict[str, str]] = []
    chosen: List[str] = []
    if git:
        tracked, gitlinks = set(), set()
        for record in _git_list(root, "--stage"):
            meta, sep, rel = record.partition("\t")
            if not sep or not rel:
                raise _unavailable("remote_source_unreadable", "Git returned an incomplete index record.")
            tracked.add(rel)
            if meta.startswith("160000 "):
                gitlinks.add(rel)
        candidates = sorted(tracked) + _git_list(root, "--others", "--exclude-standard")
        if skip is None:
            candidates += _ignored_views(root)
    else:
        candidates = []
        for folder, dirs, files in os.walk(root, onerror=_unreadable):
            if skip is not None:
                dirs[:] = [name for name in dirs if not skip(pathlib.Path(folder, name).relative_to(root))]
            linked = [name for name in dirs if os.path.islink(os.path.join(folder, name))]
            keep = []
            for name in sorted(set(dirs) - set(linked) - {".git"}):
                sub = pathlib.Path(folder, name)
                if getattr(os.lstat(sub), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                    raise _unavailable("remote_source_unsupported", f"{sub.name!r} is a reparse point.")
                if os.path.lexists(sub / ".git"):
                    excluded.append({"path": sub.relative_to(root).as_posix(), "reason": "nested_repository"})
                else:
                    keep.append(name)
            dirs[:] = keep
            candidates += [pathlib.Path(folder, name).relative_to(root).as_posix() for name in sorted([*files, *linked])]
    for rel in candidates:
        rel = rel.rstrip("/")
        if skip is not None and skip(pathlib.Path(rel)):
            continue
        try:
            info, link = _leaf(root, rel)
        except FileNotFoundError:
            continue  # a tracked deletion has no outgoing bytes
        except (NotADirectoryError, OSError) as exc:
            import errno
            if git and rel in tracked and exc.errno in (errno.ENOTDIR, errno.ELOOP):
                continue  # a replaced tracked parent; its replacement is enumerated separately
            raise _unavailable("remote_source_unreadable", f"Cannot inspect {rel!r} inside the selected folder.") from exc
        if link is None and stat.S_ISDIR(info.st_mode):
            if (git and rel in gitlinks) or os.path.lexists(root / rel / ".git"):
                excluded.append({"path": rel, "reason": "nested_repository"})
            continue
        if link is None and not stat.S_ISREG(info.st_mode):
            raise _unavailable("remote_source_unsupported", f"{rel!r} is not a regular file or a link.")
        chosen.append(rel)
        if file_ids is not None and link is None and info.st_ino:
            file_ids[rel] = (info.st_dev, info.st_ino)
    return sorted(set(chosen)), excluded


def _review_exclusions(root: pathlib.Path, original: pathlib.Path, source: dict):
    from ouroboros.review_checking import EVIDENCE_DIRNAME, _IGNORED_EVIDENCE_DIRS
    from ouroboros.remote_returns import _name_here

    prefixes = {path.relative_to(base).parts
                for value in (source["drive"], source["store"]) if value
                for path in (pathlib.Path(value).resolve(),) for base in (root, original)
                if path != base and path.is_relative_to(base)}
    prefixes.update((name,) for name in (EVIDENCE_DIRNAME, *_IGNORED_EVIDENCE_DIRS))

    @lru_cache(maxsize=None)
    def aliases(parts, prefix):
        try:  # A case-sensitive volume can keep both spellings even on a normally folding platform.
            return os.path.samestat(os.lstat(root.joinpath(*parts)), os.lstat(root.joinpath(*prefix)))
        except FileNotFoundError:
            return False

    folded = {prefix: tuple(map(_name_here, prefix)) for prefix in prefixes}
    return lambda path: any((parts := path.parts[:len(prefix)]) == prefix or
                            (tuple(map(_name_here, parts)) == key and aliases(parts, prefix)) for prefix, key in folded.items())


def _expected_index(root: pathlib.Path, files: List[str], *, git: bool) -> bytes:
    """The index the host's ``git add`` must record for ``files`` of ``root``, as ``git ls-files -s -z`` prints it:
    mode (link, executable or plain), blob id and path, byte-sorted. Blobs of regular files are hashed by Git itself
    under the tree's own attributes (without ``git`` by their bytes alone, ``_raw_blob``), a link's blob is its target."""
    regular, entries = [], []
    for rel in files:
        info, target = _leaf(root, rel)
        if target is not None:
            blob = hashlib.sha1(b"blob %d\0" % len(target) + target).hexdigest()
            entries.append((rel, "120000", blob))
        else:
            if not stat.S_ISREG(info.st_mode):
                raise _unavailable("remote_source_unsupported", f"{rel!r} is no longer a regular file.")
            if "\n" in rel:
                raise _unavailable("remote_path_unsupported", f"The file {rel!r} has a line break in its name, which "
                                   "the staged copy's content check cannot name; nothing was sent.")
            regular.append(rel)
    if regular:
        blobs = _hash_blobs(root, regular) if git else [_raw_blob(root, rel.split("/")) for rel in regular]
        for rel, blob in zip(regular, blobs):
            mode = "100755" if os.stat(root / rel).st_mode & 0o100 else "100644"
            entries.append((rel, mode, blob))
    entries.sort(key=lambda row: row[0].encode("utf-8", "surrogateescape"))
    return b"".join(f"{mode} {blob} 0\t".encode() + rel.encode("utf-8", "surrogateescape") + b"\0"
                    for rel, mode, blob in entries)


def _hash_blobs(root: pathlib.Path, paths: List[str]) -> List[str]:
    """Git blob ids of ``paths`` below ``root``, in order; a failure refuses before sending."""
    hashed = _git(root, *_NEUTRAL, "hash-object", "--stdin-paths", timeout=600,
                  input="\n".join(paths).encode("utf-8", "surrogateescape"))
    blobs = hashed.stdout.decode("ascii", "replace").split()
    if hashed.returncode != 0 or len(blobs) != len(paths):
        raise _unavailable("remote_stage_unhashed", "The staged copy's files could not be hashed here "
                           f"({hashed.stderr.decode('utf-8', 'replace')[-300:]}); nothing was sent.")
    return blobs


def _raw_blob(root: pathlib.Path, parts: Iterable[str]) -> str:
    """The Git blob id of one file's own bytes, read confined below ``root``: no Git runs for it."""
    from ouroboros.confined_files import open_confined_file

    try:
        handle, info = open_confined_file(root, parts)
        with handle:
            digest = hashlib.sha1(b"blob %d\0" % info.st_size)
            while chunk := handle.read(1 << 20):
                digest.update(chunk)
            return digest.hexdigest()
    except OSError as exc:
        _unreadable(exc)


def _filter_refusal(root: pathlib.Path, files: List[str]) -> Optional[ClaudexorUnavailable]:
    """Files whose Git content here is a filter's output (``filter=<driver>`` with a ``clean`` or ``process`` command
    this computer runs: LFS, for one) cannot travel: the host's Git runs no filter, so their baseline and result there
    would be other bytes than Git's here. ``None`` when no file names a filter configured here."""
    regular = [rel for rel in files if not os.path.islink(root / rel)]
    if not regular:
        return None
    unread = _unavailable("remote_stage_unhashed", "The staged copy's Git attributes could not be read here; nothing "
                          "was sent.")
    try:
        read = _git(root, "check-attr", "-z", "--stdin", "filter", timeout=600,
                    input=b"".join(rel.encode("utf-8", "surrogateescape") + b"\0" for rel in regular))
        fields = read.stdout.split(b"\0")
        if read.returncode != 0 or len(fields) < 3 * len(regular):
            return unread
        drivers: Dict[str, List[str]] = {}
        for path, value in zip(fields[0::3], fields[2::3]):
            if value not in (b"unspecified", b"unset", b"set"):
                drivers.setdefault(value.decode("utf-8", "replace"), []).append(path.decode("utf-8", "replace"))
        for driver, paths in drivers.items():
            if any(_git_config(root, f"filter.{driver}.{key}") for key in ("clean", "process")):
                return _unavailable("remote_git_filter_unsupported", f"{len(paths)} file(s) of this copy (such as "
                                    f"{paths[0]!r}) go through the Git filter {driver!r} here; the remote engine's "
                                    "host never runs it, so their content there would not be Git's content here. "
                                    "Nothing was sent.")
    except (OSError, subprocess.SubprocessError):
        return unread
    return None


def _git_config(root: pathlib.Path, key: str) -> str:
    """The value Git here reads for ``key``, "" when it has none (Git's exit 1); any other end raises, so a setting
    that could not be read is never taken for an absent one."""
    found = _git(root, "config", "--get", key, timeout=60)
    if found.returncode not in (0, 1):
        raise subprocess.SubprocessError(f"git config --get ended {found.returncode}")
    return found.stdout.decode("utf-8", "replace").strip() if found.returncode == 0 else ""


def _ignored_views(root: pathlib.Path) -> List[str]:
    """The Git-ignored views a reviewer session reads from its own root (``review_checking._IGNORED_EVIDENCE_DIRS``:
    the paged turn sources and subject views the host materializes there): part of the copy that session reads, so
    they travel with it. Links are listed as links, never followed; an unreadable folder refuses."""
    from ouroboros.review_checking import _IGNORED_EVIDENCE_DIRS

    out: List[str] = []
    for name in _IGNORED_EVIDENCE_DIRS:
        base = root / name
        if not base.is_dir() or base.is_symlink():
            continue
        for folder, dirs, files in os.walk(base, followlinks=False, onerror=_unreadable):
            dirs.sort()
            out += [pathlib.Path(folder, item).relative_to(root).as_posix() for item in sorted(files)]
            out += [pathlib.Path(folder, item).relative_to(root).as_posix() for item in dirs
                    if os.path.islink(pathlib.Path(folder, item))]
    return out


# --- the start's typed host sources (inputs and references) -------------------------------------------------------

class _Held:
    """A verified member's offset and metadata in the start's shared spool."""

    def __init__(self, spool: Any, anchor: pathlib.Path, parts: Tuple[str, ...], sha256: str, size: int) -> None:
        from ouroboros.confined_files import open_confined_file

        path = pathlib.Path(anchor, *parts)
        exact, blob = hashlib.sha256(), hashlib.sha1(b"blob %d\0" % size)
        self.data, self.offset = spool, spool.tell()
        try:
            handle, opened = open_confined_file(anchor, parts)
            with handle:
                left = size
                while opened.st_size == size and left and (chunk := handle.read(min(left, 1 << 20))):
                    exact.update(chunk)
                    blob.update(chunk)
                    spool.write(chunk)
                    left -= len(chunk)
                matches = opened.st_size == size and not left and not handle.read(1) and exact.hexdigest() == sha256
        except FileNotFoundError as exc:
            raise _unavailable("remote_input_missing", f"The retained input {path} is gone; nothing was sent.") from exc
        except (OSError, ValueError) as exc:
            raise _unavailable("remote_source_unreadable", f"Cannot open and hold {path}; nothing was sent.") from exc
        if not matches:
            raise _unavailable("remote_input_changed", f"The retained input {path} no longer matches its declared "
                               "digest and size; nothing was sent.")
        self.size, self.sha256, self.blob = size, sha256, blob.hexdigest()
        self.file_id = (opened.st_dev, opened.st_ino)
        self.mode, self.mtime = stat.S_IMODE(opened.st_mode), int(opened.st_mtime)


def release_inputs(entries: Iterable[Tuple[str, str, Any]]) -> None:
    """Close the one spool shared by the verified members of this input set."""
    if spool := next((source[2].data for _, kind, source in entries if kind == "file" and len(source) > 2), None):
        spool.close()


def _input_layout(request: Mapping[str, Any], folder: str,
                   staged_roots: Iterable[str], *, staged_files: Optional[set] = None) -> Tuple[List[Tuple[str, str, Any]], List[Tuple[str, str]]]:
    """``(entries, path map)`` of the start's typed host sources (``_host_inputs``) outside the staged roots: each
    entry ``(arcname, kind, source)`` is a ``file`` (``(anchor, parts)``, read confined from its declared root, and
    ``(sha256, size)`` third when its row declares them), a ``dir`` or a ``link`` (its target, relative, inside the
    source it belongs to); an ``input`` travels under ``inputs/<n>/``, a ``reference`` under ``refs/<n>/``, and the
    path map names where each one is on the host. A declared source that is gone, a link that leaves it, an unreadable
    entry or a special file refuses the start before anything is sent: nothing owed is silently dropped and nothing
    beyond it travels. A file declaring its digest travels as its own input even inside a staged root.
    The layout names it without reading its body; ``_hold_inputs`` binds the bytes of the chosen layout."""
    roots = [pathlib.Path(root) for root in staged_roots if root]  # this host's own path rules (Windows included)
    rows = [row if isinstance(row, dict) else {"path": row, "kind": "input"} for row in request.get("_host_inputs") or []]
    def covered(row: Mapping[str, Any]) -> bool:
        p = pathlib.Path(str(row["path"]))
        if "sha256" in row:
            return False  # bound to its digest by its own held read (``_Held``), never by the root's listing
        if staged_files is None:
            return any(p.is_relative_to(r) for r in roots)
        if not roots or not p.is_relative_to(roots[0]):
            return False
        rel = p.relative_to(roots[0]).as_posix()
        if row.get("type") == "dir":
            # The invocation's ordinary folderless input scope is the work copy itself. Other
            # explicitly declared directories also owe ignored files and empty directories.
            return rel == "." and row.get("kind") == "input" and _toplevel(roots[0]) is None
        return rel in staged_files and stat.S_ISREG(_leaf(roots[0], rel)[0].st_mode)

    owed = {}
    for row in rows:
        if (path := str(row.get("path") or "")) and not covered(row):
            prior = owed.get(path)
            if prior is not None and prior != row and ("sha256" in prior or "sha256" in row):
                raise _unavailable("remote_input_unsupported", f"Conflicting sources for {path!r}; nothing was sent.")
            owed[path] = row
    entries: List[Tuple[str, str, Any]] = []
    path_map: List[Tuple[str, str]] = []
    from ouroboros.confined_files import open_confined_file
    for index, (path, row) in enumerate(owed.items()):
        kind, typ = str(row.get("kind") or "input"), str(row.get("type") or "file")
        base = posixpath.join("inputs" if kind == "input" else "refs", str(index), pathlib.Path(path).name)
        path_map.append((path, posixpath.join(folder, base)))
        real = pathlib.Path(path)
        if "sha256" in row:
            size, digest, anchor = row.get("size"), row["sha256"], pathlib.Path(row.get("root") or ".")
            if (not anchor.is_absolute() or not real.is_relative_to(anchor) or typ != "file" or
                    type(size) is not int or size < 0 or not isinstance(digest, str) or
                    len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest)):
                raise _unavailable("remote_input_unsupported", f"Invalid retained input {path!r}; nothing was sent.")
            entries.append((base, "file", (anchor, real.relative_to(anchor).parts, (digest, size))))
            continue
        if typ not in ("file", "dir"):
            raise _unavailable("remote_input_unsupported", f"Unknown source type for {path!r}.")
        if not os.path.lexists(path):
            raise _unavailable("remote_input_missing", f"The {kind} {path} this start names is gone, so it cannot "
                               "travel to the remote engine; nothing was sent.")
        info = os.lstat(real)
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise _unavailable("remote_input_unsupported", f"The declared {kind} {path!r} is not a plain {typ}.")
        if typ == "file" and stat.S_ISREG(info.st_mode):
            anchor = pathlib.Path(row["root"]) if row.get("root") else real.parent
            try:
                parts = real.relative_to(anchor).parts
                handle, _ = open_confined_file(anchor, parts)
                handle.close()
            except (ValueError, OSError) as exc:
                raise _unavailable("remote_input_unsupported", f"Cannot open {path!r} from its declared root.") from exc
            entries.append((base, "file", (anchor, parts)))
        elif typ == "dir" and stat.S_ISDIR(info.st_mode):
            real = real.resolve()
            entries.append((base, "dir", ""))
            entries += _folder_entries(real, base, path)
        else:
            raise _unavailable("remote_input_unsupported", f"The {kind} {path} does not have its declared type {typ}; "
                               "nothing was sent.")
    for arcname, _kind, target in entries:
        if any(ch in arcname or (_kind == "link" and ch in target) for ch in ("\n", "\t")):
            raise _unavailable("remote_path_unsupported", f"{arcname!r} has a line break or tab in its name or link, "
                               "which the host's content check cannot name; nothing was sent.")
    return entries, path_map


def _hold_inputs(entries: List[Tuple[str, str, Any]]) -> List[Tuple[str, str, Any]]:
    if not any(kind == "file" and len(source) > 2 for _, kind, source in entries):
        return entries
    with ExitStack() as failed:
        try:
            spool = failed.enter_context(tempfile.TemporaryFile())
            held = [(arcname, kind, (*source[:2], _Held(spool, *source[:2], *source[2])) if kind == "file"
                     and len(source) > 2 else source) for arcname, kind, source in entries]
            spool.flush()
        except OSError as exc:
            raise _unavailable("remote_source_unreadable", "Cannot keep the retained inputs; nothing was sent.") from exc
        failed.pop_all()  # the returned entries now own the spool
        return held


def _input_entries(request: Mapping[str, Any], folder: str, staged_roots: Iterable[str]):
    entries, path_map = _input_layout(request, folder, staged_roots)
    return _hold_inputs(entries), path_map


def _folder_entries(real: pathlib.Path, base: str, named: str) -> List[Tuple[str, str, str]]:
    """Every entry below one source folder: files, folders, and links that stay inside it (as links)."""
    out: List[Tuple[str, str, str]] = []
    for current, dirs, files in os.walk(real, followlinks=False, onerror=_unreadable):
        dirs.sort()
        for name in sorted([*dirs, *files]):
            local = pathlib.Path(current, name)
            arcname = posixpath.join(base, local.relative_to(real).as_posix())
            if local.is_symlink():
                resolved = pathlib.Path(os.path.realpath(local))
                if resolved != real and real not in resolved.parents:
                    raise _unavailable("remote_input_link_outside", f"{local} inside {named} is a link to "
                                       f"{resolved}, outside what this start declared; it was not sent, and nothing "
                                       "was sent.")
                out.append((arcname, "link", os.path.relpath(resolved, local.parent).replace(os.sep, "/")))
            elif getattr(os.lstat(local), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise _unavailable("remote_input_unsupported", f"{local} inside {named} is a reparse point.")
            elif local.is_dir():
                out.append((arcname, "dir", ""))
            elif local.is_file():
                _readable(local, str(local))
                out.append((arcname, "file", (real, local.relative_to(real).parts)))
            else:
                raise _unavailable("remote_input_unsupported", f"{local} inside {named} is not a file, folder or "
                                   "link; nothing was sent.")
    return out


def _inputs_meta(entries: List[Tuple[str, str, Any]]) -> Dict[str, bytes]:
    """The host's proof material for the inputs: the file list and their blobs, the links and their targets, and
    the exact set of files and links (byte-sorted), each newline-separated. A file bound to a digest is named by the
    blob of the bytes held when they were proven (``_Held``), the bytes its tar member carries."""
    def lines(values: List[str]) -> bytes:
        return b"".join(value.encode("utf-8", "surrogateescape") + b"\n" for value in values)

    order = lambda value: value.encode("utf-8", "surrogateescape")  # noqa: E731 - one byte order on both sides
    files = sorted((row for row in entries if row[1] == "file"), key=lambda row: order(row[0]))
    links = sorted((row for row in entries if row[1] == "link"), key=lambda row: order(row[0]))
    blobs = [source[2].blob if len(source) > 2 else _raw_blob(*source) for _, _, source in files]
    return {"inputs_files": lines([row[0] for row in files]), "inputs_blobs": lines(blobs),
            "inputs_links": lines([f"{row[0]}\t{row[2]}" for row in links]),
            "inputs_entries": lines(sorted([row[0] for row in (*files, *links)], key=order))}


def _held_identity(entries: Iterable[Tuple[str, str, Any]]) -> Iterable[bytes]:
    return (source[2].sha256.encode("ascii") for _, kind, source in entries if kind == "file" and len(source) > 2)


def _identity(*parts: bytes) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(len(part).to_bytes(8, "big") + part)
    return digest.hexdigest()


def _tar_feed(root: Optional[pathlib.Path], files: List[str], extra: Iterable[Tuple[str, bytes]] = (),
              members: Iterable[Tuple[str, str, Any]] = ()):
    """A ``feed(stdin)`` writing ``work/<file>`` for each selected file of ``root`` (no link followed), ``meta/*``
    from bytes and each input entry ``(arcname, kind, source)``; a held one (``_Held``) from its spool, not its path."""
    from ouroboros.confined_files import open_confined_file

    def add_file(archive, name, anchor, parts, held=None):
        if held is not None:
            entry = tarfile.TarInfo(name)
            entry.size, entry.mode, entry.mtime = held.size, held.mode, held.mtime
            held.data.seek(held.offset)
            archive.addfile(entry, held.data)
            return
        handle, observed = open_confined_file(anchor, parts)
        with handle:
            entry = tarfile.TarInfo(name)
            entry.size, entry.mode, entry.mtime = observed.st_size, stat.S_IMODE(observed.st_mode), int(observed.st_mtime)
            archive.addfile(entry, handle)

    def feed(stream: Any) -> None:
        with tarfile.open(fileobj=stream, mode="w|", format=tarfile.PAX_FORMAT) as archive:
            for rel in files:
                info, target = _leaf(root, rel)
                if target is not None:
                    entry = tarfile.TarInfo(f"work/{rel}")
                    entry.type, entry.mode, entry.linkname = tarfile.SYMTYPE, 0o777, os.fsdecode(target)
                    archive.addfile(entry)
                elif stat.S_ISREG(info.st_mode):
                    add_file(archive, f"work/{rel}", root, rel.split("/"))
                else:
                    raise _unavailable("remote_source_unsupported", f"{rel!r} is no longer a regular file or link.")
            for name, data in extra:
                info = tarfile.TarInfo(f"meta/{name}")
                info.size, info.mode = len(data), 0o600
                archive.addfile(info, io.BytesIO(data))
            for arcname, kind, source in members:
                if kind == "file":
                    add_file(archive, arcname, *source)
                else:
                    info = tarfile.TarInfo(arcname)
                    info.type, info.mode = (tarfile.DIRTYPE, 0o700) if kind == "dir" else (tarfile.SYMTYPE, 0o777)
                    info.linkname = source if kind == "link" else ""
                    archive.addfile(info)
    return feed


# The host's re-check of the inputs it unpacked into "$tmp": the same blobs, the same links, the same entries.
def inputs_check(parts: Tuple[str, ...] = ("inputs", "refs")) -> str:
    """Host side, shared: the files, links and entry list unpacked under ``parts`` re-hashed against what was
    sent (a plain folder copy adds its ``work``, ``remote_directory``)."""
    return (
    'cd "$tmp"; '
    'if [ -s meta/inputs_files ]; then git hash-object --no-filters --stdin-paths < meta/inputs_files > meta/seen_blobs; '
    'else : > meta/seen_blobs; fi; '
    f'cmp -s meta/seen_blobs meta/inputs_blobs || {{ echo "the inputs unpacked differ from those sent" >&2; exit {STAGE_MISMATCH_EXIT}; }}; '
    ': > meta/seen_links; '
    'while IFS="$(printf \'\\t\')" read -r p t; do printf \'%s\\t%s\\n\' "$p" "$(readlink "$p")" >> meta/seen_links; '
    'done < meta/inputs_links; '
    f'cmp -s meta/seen_links meta/inputs_links || {{ echo "the input links unpacked differ" >&2; exit {STAGE_MISMATCH_EXIT}; }}; '
    f'{{ for part in {" ".join(parts)}; do if [ -d "$part" ]; then find "$part" \\( -type f -o -type l \\) -print; fi; done; }} '
    '| LC_ALL=C sort > meta/seen_entries; '
    f'cmp -s meta/seen_entries meta/inputs_entries || {{ echo "the input entries unpacked differ" >&2; exit {STAGE_MISMATCH_EXIT}; }}; '
    )


def _unpack(folder: str) -> str:
    """Host side, shared: a private incoming folder (removed on every exit) and the tar unpacked into it."""
    q = shlex.quote(folder)
    # The trap also takes the folder away again when nothing else is in it (a refused first staging).
    return (f"dir={q}; mkdir -p \"$dir\"; tmp=\"$dir/.incoming-$$\"; rm -rf \"$tmp\"; mkdir \"$tmp\"; "
            "trap 'rm -rf \"$tmp\"; rmdir \"$dir\" 2>/dev/null || true' EXIT; tar -xf - -C \"$tmp\"; ")


def _move_inputs(folder: str) -> str:
    q = shlex.quote(folder)
    return (f"for part in inputs refs; do if [ -d \"$tmp/$part\" ]; then rm -rf {q}/$part; mv \"$tmp/$part\" {q}/$part; "
            "fi; done; ")


def _inputs_script(folder: str) -> str:
    """Host side of a declared remote workspace's inputs: unpacked, re-checked, put beside the run folder's other
    copies, and their identity written last. A present marker is reported, never redone."""
    marker = shlex.quote(posixpath.join(folder, INPUTS_MARKER))
    return ("set -e; umask 077; "
            f"if [ -f {marker} ]; then cat >/dev/null; cat {marker}; exit 0; fi; "
            "command -v git >/dev/null 2>&1 || { echo 'git is not installed on this host' >&2; exit 69; }; "
            f"{_unpack(folder)}{inputs_check()}cd /; {_move_inputs(folder)}"
            f"cat \"$tmp/meta/identity\" > {marker}.tmp; mv {marker}.tmp {marker}; cat {marker}")


def _stage_script(folder: str, aux: List[str], *, raw_index: bool = False) -> str:
    """Host side of one staged copy: unpack into a private folder, re-check the inputs, commit the uploaded paths as
    the baseline (Git with nothing of the host's choosing) only when the index equals the one sent, clone that commit
    as ``base.git`` (its objects copied, never linked), move both into place and write the marker (baseline and identity) last. A present marker means
    the copy exists: it is reported, never redone."""
    q = shlex.quote(folder)
    marker = shlex.quote(posixpath.join(folder, STAGED_MARKER))
    scratch = "".join(f"mkdir -p {shlex.quote(path)}; " for path in aux)
    # A selected folder loses its Git ancestry. Staging and collection both hash its raw bytes.
    attributes = (f"mkdir -p .git/info; printf '%s\\n' {shlex.quote(collector.RAW_ATTRIBUTES)} "
                  "> .git/info/attributes; " if raw_index else "")
    return (
        "set -e; umask 077; "
        f"if [ -f {marker} ]; then cat >/dev/null; cat {marker}; exit 0; fi; "
        "command -v git >/dev/null 2>&1 || { echo 'git is not installed on this host' >&2; exit 69; }; "
        f"{_unpack(folder)}{inputs_check()}H=\"$tmp/home\"; mkdir \"$H\"; {collector.neutral_git(_NEUTRAL)}"
        "mkdir -p \"$tmp/work\"; cd \"$tmp/work\"; ng -c init.defaultObjectFormat=sha1 init -q; "
        f"{attributes}if [ -s \"$tmp/meta/manifest\" ]; then ng --literal-pathspecs add -f "
        "--pathspec-from-file=\"$tmp/meta/manifest\" --pathspec-file-nul; fi; "
        # The baseline is exactly the index sent (path, mode and blob of every file, byte-sorted), or nothing is
        # committed: a byte that changed on the way, a mode, a link target or a missing or extra path refuses.
        "ng ls-files -s -z > \"$tmp/meta/listed\"; "
        "ng diff --no-index --quiet -- \"$tmp/meta/index\" \"$tmp/meta/listed\" || "
        f"{{ echo 'the staged index does not equal the files sent' >&2; exit {STAGE_MISMATCH_EXIT}; }}; "
        "ng -c user.name=Ouroboros -c user.email=ouroboros@localhost -c commit.gpgsign=false "
        "commit -q --no-verify --allow-empty -m 'Ouroboros staged baseline'; "
        "base=$(ng rev-parse HEAD); "
        "ng clone -q --bare --local --no-hardlinks --template= \"$tmp/work\" \"$tmp/base.git\"; cd /; "
        f"rm -rf {q}/work {q}/base.git; mv \"$tmp/work\" {q}/work; mv \"$tmp/base.git\" {q}/base.git; "
        f"{scratch}{_move_inputs(folder)}"
        f"printf '%s\\n' \"$base\" \"$(cat \"$tmp/meta/identity\")\" > {marker}.tmp; mv {marker}.tmp {marker}; "
        f"cat {marker}"
    )


def _marker_facts(text: bytes) -> Tuple[str, str]:
    """``(baseline, identity)`` of a staged marker's text ("" when absent or not a marker)."""
    lines = text.decode("utf-8", "replace").strip().splitlines()
    baseline = lines[0].strip() if lines and re.fullmatch(r"[0-9a-f]{40,64}", lines[0].strip()) else ""
    identity = lines[1].strip() if len(lines) > 1 and re.fullmatch(r"[0-9a-f]{64}", lines[1].strip()) else ""
    return baseline, identity


def _changed(name: str, folder: str) -> ClaudexorUnavailable:
    return _unavailable("remote_stage_changed", f"The copy already staged on {name} for this start ({folder}) was "
                        "made from other files than the ones selected now, so it is not reused and nothing was "
                        "started; a new start stages its own copy.")


def _path_map_note(path_map: List[Tuple[str, str]]) -> str:
    """The provenance map of every path of this computer that travelled, and where it is on the engine's host."""
    unique = list(dict.fromkeys(path_map))
    if not unique:
        return ""
    return ("\n\nHOST PATH MAP (host fact): the text above may name paths of the Ouroboros host; on this engine's "
            "host each path below is at the place after the arrow (a path below one of them is at the same place "
            "below its counterpart): " + "; ".join(f"{local} -> {remote}" for local, remote in unique) + ".")


def remote_note(name: str, work: str, excluded: List[Dict[str, str]], result_review: bool = False) -> str:
    """The one host fact a staged session reads about where it runs and what did not travel."""
    location = (f"Its working folder on that host is {work}." if result_review else
                f"Its copy of the work is {work}; what you change there returns to the Ouroboros host when the run ends.")
    lines = [f"\n\nREMOTE ENGINE (host fact): this run executes on the remote engine {name!r}; its tools run on that "
             f"host. {location}"]
    if excluded:
        lines.append("These files of the work stayed on the Ouroboros host ("
                     + ", ".join(sorted({row['reason'] for row in excluded})) + "): "
                     + ", ".join(row["path"] for row in excluded) + ".")
    return " ".join(lines)


def _user_refusal(facts: Mapping[str, Any], name: str) -> Optional[ClaudexorUnavailable]:
    """SSH must run as the engine's own user: what it stages becomes the engine's, and nothing else does."""
    login, owner = facts.get("transport_uid"), facts.get("engine_owner_uid")
    if not isinstance(login, int) or not isinstance(owner, int):
        return _unavailable("remote_user_unverified", f"Which user {name}'s SSH login and its engine run as was not "
                            "measured, so a staged copy could not be proven the engine's own; nothing was sent.")
    if login != owner:
        return _unavailable("remote_user_mismatch", f"{name} logs in as uid {login}, but its engine belongs to uid "
                            f"{owner}: a staged copy would not be the engine's own. Point ssh_host at the engine's "
                            "user; nothing was sent.")
    return None


def declared_workspace(row_workspaces: Iterable[str], folder: str) -> bool:
    """Whether ``folder`` is one of a connection's declared remote workspaces or inside one."""
    path = posixpath.normpath(folder) if folder.startswith("/") else ""
    return bool(path) and any(path == root or path.startswith(root.rstrip("/") + "/")
                              for root in row_workspaces if isinstance(root, str) and root.startswith("/"))


def _send(facts: Mapping[str, Any], script: str, feed: Any, what: str) -> bytes:
    """One staging upload; the host's refusal of its content check is ``remote_stage_mismatch``."""
    from ouroboros.remote_engines import run_ssh, ssh_failure
    from ouroboros.runtime_limits import REMOTE_ENGINE_TRANSFER_SEC

    answer = run_ssh(facts, script, timeout_sec=REMOTE_ENGINE_TRANSFER_SEC, feed=feed, what=what,
                     check=False)
    if answer.code == STAGE_MISMATCH_EXIT:
        raise _unavailable("remote_stage_mismatch", f"{what}: the host did not record exactly the files, inputs and "
                           "links sent (their paths, modes and contents), so it committed and moved nothing; nothing "
                           "was started.")
    if answer.code:
        raise ssh_failure(answer.code, answer.stderr, what)
    return answer.stdout


def _read_marker(facts: Mapping[str, Any], path: str, what: str) -> bytes:
    from ouroboros.remote_engines import run_ssh
    from ouroboros.runtime_limits import REMOTE_ENGINE_SSH_COMMAND_SEC

    return run_ssh(facts, f"cat {shlex.quote(path)} 2>/dev/null || true",
                   timeout_sec=REMOTE_ENGINE_SSH_COMMAND_SEC, what=what).stdout


def _workspace_request(gateway: Any, request: Dict[str, Any], folder: str, key: str) -> Dict[str, Any]:
    """A start in a declared remote workspace: every root the request names is that folder and the project stays
    there; the declared inputs still travel, beside it under ``<remote_root>/<key>/``, with their own identity."""
    from ouroboros.remote_engines import engine_connection
    from ouroboros.subagent_work_order import append_remote_workspace_note

    facts = gateway.tunnel
    name = facts["connection"]
    row = engine_connection(name, new_work=False)
    if not declared_workspace(row.get("workspaces") or [], folder):
        raise _unavailable("remote_workspace_undeclared", f"{folder} is not among the remote workspaces "
                           f"{name!r} declares, so no run was started there.")
    staged = copy.deepcopy(request)
    scope = staged.get("scope") if isinstance(staged.get("scope"), dict) else {}
    execution = staged.get("execution") if isinstance(staged.get("execution"), dict) else {}
    local = [str(path) for path in (execution.get("workspaceRoot"), scope.get("root")) if path]
    note = (f"\n\nREMOTE ENGINE (host fact): this run works directly in the remote workspace {folder} on the engine "
            f"{name!r}; its tools run on that host and what you change there stays there.")
    path_map = [(path, folder) for path in local]
    if staged.get("_host_inputs"):
        inputs_folder = run_folder(str(facts.get("remote_root") or ""), key)
        if refusal := _user_refusal(facts, name):
            raise refusal
        entries, input_map = _input_entries(staged, inputs_folder, [])
        try:
            path_map += input_map
            append_remote_workspace_note(staged, note + _path_map_note(path_map))
            meta = _inputs_meta(entries)
            identity = _identity(b"inputs", *(meta[key_] for key_ in sorted(meta)), *_held_identity(entries))
            marker = posixpath.join(inputs_folder, INPUTS_MARKER)
            seen = _read_marker(facts, marker, f"Reading the run's inputs on {name}").decode("utf-8", "replace").strip()
            created = not seen
            if created:
                seen = _send(facts, _inputs_script(inputs_folder),
                             _tar_feed(None, [], [*meta.items(), ("identity", identity.encode())], members=entries),
                             f"Sending the run's inputs to {name}").decode("utf-8", "replace").strip()
            if seen.splitlines()[-1:] != [identity]:
                raise _changed(name, inputs_folder)
        finally:
            release_inputs(entries)
        staged["_staged_folder"] = {"folder": inputs_folder, "created": created}
    else:
        append_remote_workspace_note(staged, note + _path_map_note(path_map))
    for key_ in ("_host_inputs", "_prepared_copy", "_host_scratch"):
        staged.pop(key_, None)
    staged["scope"] = {**scope, "root": folder}
    staged["scope"].pop("ephemeral", None)
    if execution:
        staged["execution"] = {**execution, **({"workspaceRoot": folder} if "workspaceRoot" in execution else {})}
        staged["execution"].pop("auxiliaryWritableRoots", None)
    return staged


def staged_request(gateway: Any, request: Dict[str, Any], *, idempotency_key: str) -> Dict[str, Any]:
    """Prepare and stage a native start, or send only the inputs for a declared workspace."""
    if workspace := str((gateway.engine_ref or {}).get("workspace") or ""):
        return _workspace_request(gateway, request, workspace, idempotency_key)
    with prepare_staged_copy(gateway, request, idempotency_key) as transfer:
        return transfer()


@contextmanager
def prepare_staged_copy(gateway, request, idempotency_key, *, fit=None):
    """Prepare locally; yield the one transfer of this plan after its caller records the start.

    A fresh review seat can select a fit using the actual map, before anything travels. Only its final file layout
    is spooled. The stored request carries local paths for replay; the transfer consumes this exact prepared copy.
    """
    from ouroboros.config import CLAUDEXOR_EPHEMERAL_SCOPE_MIN_VERSION
    from ouroboros.gateways.claudexor import engine_at_least
    from ouroboros.subagent_work_order import append_remote_workspace_note

    facts, name = gateway.tunnel, gateway.tunnel["connection"]
    if not engine_at_least(str(gateway.engine_version or ""), CLAUDEXOR_EPHEMERAL_SCOPE_MIN_VERSION):
        raise _unavailable("remote_engine_too_old", f"The engine on {name} predates ephemeral scopes "
                           f"({CLAUDEXOR_EPHEMERAL_SCOPE_MIN_VERSION}), so a staged copy could not be run there "
                           "without registering it; nothing was sent.")
    if refusal := _user_refusal(facts, name):
        raise refusal
    folder = run_folder(str(facts.get("remote_root") or ""), idempotency_key)
    staged = copy.deepcopy(request)
    scope = staged.get("scope") if isinstance(staged.get("scope"), dict) else {}
    execution = staged.get("execution") if isinstance(staged.get("execution"), dict) else {}
    source = str(execution.get("workspaceRoot") or scope.get("root") or "")
    if not source or not os.path.isdir(source) or os.path.islink(source):
        raise _unavailable("remote_workspace_missing", "The run names no local folder to stage on the remote "
                           f"engine's host ({source or 'none'}); nothing was sent.")
    result = staged.pop("_result_source", None)
    neutral = bool(result and result["neutral"])
    copy_root = local = pathlib.Path(source).resolve()
    top = None if neutral else _toplevel(local)
    if (binding := staged.pop("_prepared_copy", None)) is not None:
        from ouroboros.remote_returns import bound_copy

        copy_root = bound_copy(binding, local, top)
    elif top is not None and local != top and str(staged.get("access") or "readonly") != "readonly":
        raise _unavailable("remote_snapshot_mismatch", "This writable start names no prepared copy for its Git "
                           "subfolder, so its result would have no known destination; nothing was sent.")
    selected_only = top is None or copy_root != top
    work = posixpath.join(folder, "work")
    inside = local.relative_to(copy_root).as_posix()
    remote_source = work if inside in ("", ".") else posixpath.join(work, inside)
    aux = [str(path) for path in execution.get("auxiliaryWritableRoots") or [] if path]
    remote_aux = [posixpath.join(folder, "aux", str(index)) for index in range(len(aux))]
    scratch = str(staged.pop("_host_scratch", "") or "")
    scratch_map = [(scratch, posixpath.join(folder, "scratch"))] if scratch and scratch not in aux else []
    mkdirs = [*remote_aux, *(remote for _, remote in scratch_map)]
    file_ids = {} if result is not None else None
    skip = _review_exclusions(copy_root, pathlib.Path(scope["root"]).resolve(), result) if result and not neutral else None
    files, excluded = ([], []) if neutral else _selected_files(copy_root, git=top is not None, skip=skip, file_ids=file_ids)
    roots = [] if neutral else [(str(copy_root), work), (str(local), remote_source), (source, remote_source)]
    mapped_roots = [*roots, *zip(aux, remote_aux), *scratch_map]
    base_note = remote_note(name, work, excluded, result is not None)

    def render(candidate):
        entries, input_map = _input_layout(candidate, folder, [] if result else [str(copy_root)],
                                           staged_files=set(files) if result is None else None)
        mapped = dict(candidate)
        path_map = [*input_map, *mapped_roots] if result else [*mapped_roots, *input_map]
        append_remote_workspace_note(mapped, base_note + _path_map_note(path_map))
        mapped.pop("_host_inputs", None)
        mapped["scope"] = {**scope, "root": work, "ephemeral": True}
        if execution:
            mapped["execution"] = {**execution, **({"workspaceRoot": remote_source} if "workspaceRoot" in execution else {}),
                                   **({"auxiliaryWritableRoots": remote_aux} if aux else {})}
        return mapped, entries

    staged, entries, paged = fit(staged, render) if fit is not None else (*render(staged), False)
    if paged:  # Include the new project views and their ignore file, exactly as a staging retry will.
        files = sorted(set(files).union(_ignored_views(copy_root)))
    entries = _hold_inputs(entries)
    with ExitStack() as held:
        held.callback(release_inputs, entries)
        if file_ids:
            held_ids = {part[2].file_id for _, kind, part in entries if kind == "file" and len(part) > 2}
            files = [rel for rel in files if file_ids.get(rel) not in held_ids]
        if top is not None and (refusal := _filter_refusal(copy_root, files)):
            raise refusal
        manifest = b"".join(path + b"\0" for path in sorted(rel.encode("utf-8", "surrogateescape") for rel in files))
        index = _expected_index(copy_root, files, git=top is not None and not selected_only)
        meta = _inputs_meta(entries)
        identity = _identity(b"work", manifest, index, inside.encode("utf-8", "surrogateescape"),
                             json.dumps(mkdirs).encode("utf-8"), *(meta[key] for key in sorted(meta)),
                             *_held_identity(entries))

        def transfer():
            with held:  # release on completion of staging, or above if the launch never reached this callable
                baseline, seen = _marker_facts(_read_marker(facts, posixpath.join(folder, STAGED_MARKER),
                                                            f"Reading the staged copy on {name}"))
                created = not baseline
                if created:
                    feed = _tar_feed(copy_root, files, [("manifest", manifest), ("index", index), *meta.items(),
                                                        ("identity", identity.encode())], members=entries)
                    baseline, seen = _marker_facts(_send(facts, _stage_script(folder, mkdirs, raw_index=selected_only), feed,
                                                         f"Staging the run copy on {name}"))
                    if not baseline:
                        raise _unavailable("remote_staging_unconfirmed", f"The host {name} did not confirm the staged copy's "
                                           "baseline; nothing was started.")
                if seen != identity:
                    raise _changed(name, folder)
            return {**staged, "_staged_folder": {"folder": folder, "created": created, "baseline": baseline, "identity": identity},
                    "_sent": {"files": len(files), "bytes": _bytes_of(copy_root, files), "inputs": len(entries),
                              "instructions_bytes": len(str(staged.get("instructions") or "").encode("utf-8"))}}

        transfer.group_fitted = fit is not None
        yield transfer


def _bytes_of(root: pathlib.Path, files: List[str]) -> int:
    """The bytes of the files a staged copy sends (links counted as links): what the card says was sent."""
    total = 0
    for rel in files:
        try:
            total += os.lstat(root / rel).st_size
        except OSError:
            continue
    return total


# --- the way back -------------------------------------------------------------------------------------------

def _apply(root: pathlib.Path, patch: pathlib.Path, *extra: str) -> subprocess.CompletedProcess:
    return _git(root, "apply", "--binary", *extra, str(patch), timeout=600)


def _patch_path_error(root: pathlib.Path, patch: pathlib.Path,
                      verify_after: Optional[List[str]] = None, flags: Iterable[str] = ()) -> str:
    """Why a host's result patch may not touch this copy ("" when it may): every path it names is the host's word,
    so each must stay a plain relative path inside the copy, outside any ``.git`` and outside the evidence folder the
    patch never carries, and ``root``'s volume must keep its distinct paths and components apart
    (``remote_returns.patch_name_error``). ``git apply`` already refuses to write through a link; this refuses before
    it is asked, with the names rooted where the apply's own ``flags`` place them. ``verify_after`` receives what to
    find on disk once the patch is in: of the names probed, those the patch leaves and the folders above them, never
    a name it only deletes (``remote_returns.patch_deletions``)."""
    from ouroboros import remote_returns as returns
    from ouroboros.delegate_start_instructions import EVIDENCE_DIRNAME

    listed = _git(root, "apply", "--numstat", "-z", *flags, str(patch), timeout=600)
    if listed.returncode != 0:
        return "unreadable: " + listed.stderr.decode("utf-8", "replace")[-300:]
    names: List[str] = []
    for field in listed.stdout.split(b"\0"):
        name = field.split(b"\t", 2)[-1].decode("utf-8", "surrogateescape") if field else ""
        if not name:
            continue
        parts = pathlib.PurePosixPath(name).parts
        if name.startswith("/") or ".." in parts or any(part.lower() == ".git" for part in parts) \
                or EVIDENCE_DIRNAME in parts:
            return f"names {name[:200]!r}"
        names.append(name)
    deleted = returns.patch_deletions(patch)
    if deleted is None or len(deleted) != len(names):  # one fact per file, in the patch's order, or none is believed
        return "unreadable: its files are not told apart as kept and deleted"
    probed: List[str] = []
    if refused := returns.patch_name_error(root, names, verify_after=probed):
        return refused
    stay = {name for name, gone in zip(names, deleted) if not gone}  # what Git leaves, and the folders above it
    stay |= {"/".join(name.split("/")[:end]) for name in stay for end in range(1, name.count("/") + 1)}
    if verify_after is not None:
        verify_after.extend(name for name in probed if name in stay)
    return ""


def _start_folder_names(host: Mapping[str, Any], way: Any, baseline: str, held: List[str], top: pathlib.Path,
                        prefix: str) -> Dict[str, Any]:
    """Select the result's regular patch inputs by name before reading contents from a subfolder-only copy.
    The host does not receive ignore patterns from outside that folder. The private checkout judges its names: what
    its project ignores (``ignored``) stays out of the patch and comes home as the copy's other ignored outputs do."""
    from ouroboros import remote_returns as returns

    listed = returns.list_added(host, way, baseline, held[0], _NEUTRAL)
    if listed["state"] != "listed":
        return listed
    names = listed["names"]
    asked = [f"./{prefix}/{name}".encode("utf-8", "surrogateescape") for name in names]
    probe: Optional[subprocess.CompletedProcess] = None
    if all(returns.plain_relative(name) for name in names):
        try:
            probe = _git(top, "check-ignore", "-z", "--stdin", input=b"".join(path + b"\0" for path in asked), timeout=600)
        except (OSError, subprocess.SubprocessError):
            probe = None
    if probe is None or probe.returncode not in (0, 1):
        return {"state": "patch_refused", "code": "remote_patch_path_refused", "note": "This copy could not classify the "
                "result names; the patch was not read and the host copy keeps it."}
    found = set(probe.stdout.split(b"\0"))
    return {"state": "listed", "add_oid": listed["add_oid"],
            "ignored": [name for name, path in zip(names, asked) if path in found],
            "kept": b"".join(name.encode("utf-8", "surrogateescape") + b"\0" for name, path in zip(names, asked)
                             if path not in found and not returns._under(name, held))}


def _bound_host(ref: Mapping[str, Any], *, engine_user: bool = True, attach: bool | Callable[[], bool] = True) -> Dict[str, Any]:
    """The recorded binding re-proven through its own tunnel (same connection, address, home, store and principal),
    with SSH as the engine's own user as its staging required (``engine_user``), as ``{connection, ssh_host,
    control_path, remote_root}``: the session that proof rode and the root the record keeps, so an SSH step never
    follows a re-pointed row, another computer or user, a later session or a root chosen since."""
    from ouroboros.remote_engines import bound_gateway

    client = bound_gateway(ref) if attach is True else bound_gateway(ref, attach=attach)
    try:
        if engine_user and (refusal := _user_refusal(client.tunnel, str(client.tunnel["connection"]))):
            raise refusal
        return {"connection": client.tunnel["connection"], "ssh_host": client.tunnel["ssh_host"],
                "control_path": str(client.tunnel.get("control_path") or ""),
                "remote_root": str(ref.get("remote_root") or "")}
    finally:
        client.close()


def mirror_result(entry: Any, ref: Mapping[str, Any], capture_dir: pathlib.Path, *,
                  retain_outputs: bool = True) -> dict:
    """Bring a terminal staged run's evidence and changes into its local private copy and its Git-ignored outputs into
    ``capture_dir``'s ``returned/`` (``retain_outputs``; a reviewer seat's land in its own copy and are only named);
    ``{"state": ...}`` facts, never a raise for a refusal: ``applied``, ``already_applied`` and ``no_changes`` proceed
    to capture; every other state keeps the capture owed (and so the host copy) with its ``retry`` class
    (``remote_returns.retry_for``). Every name that arrived whole and was not brought back verified waits as a debt,
    whichever step stopped, and so does what a stopped step never read whole (``remote_returns.stopped``); one that
    waits only for room here holds the host copy, never the patch, and comes later (``remote_retirement.room_owed``),
    except the run's evidence, which keeps the capture owed (``no_room_here``) until it is in. ``patch_state``
    says what became of the result patch and ``returned_here`` how many of the run's files came back here, so a patch
    not applied never reads as nothing returned."""
    from ouroboros import remote_returns as returns

    def stop(result: Dict[str, Any], cause: str = "") -> Dict[str, Any]:
        return {**result, "retry": returns.retry_for(cause or result["state"], str(result.get("code") or ""))}

    if ref.get("workspace"):
        return stop({"state": "remote_workspace", "note": f"The run worked in the remote workspace {ref['workspace']} "
                     f"on {ref.get('connection')!r}; its changes stay there and nothing returns to the local copy."})
    raw_local = str(getattr(entry, "execution_root", "") or "")
    local = pathlib.Path(raw_local)
    if not raw_local or local.is_symlink() or not local.is_dir():
        return stop({"state": "local_copy_missing", "note": f"The local private copy {local} is gone, so the host's "
                     "result has nowhere to land; it stays on the host."})
    try:
        top = _toplevel(local)
    except ClaudexorUnavailable as exc:
        return stop({"state": "refused", "code": exc.code, "note": str(exc)})
    if top is None:
        return stop({"state": "local_copy_not_git", "note": f"The local copy {local} is not a Git folder, so the "
                     "host's result cannot be applied to it; it stays on the host. (A folder run that could apply its "
                     "edits is refused before it starts on a remote engine.)"})
    event = getattr(entry, "request_event", None) or {}
    binding = ((event.get("request_shape") or {}).get("prepared_copy")
               or (event.get("request") or {}).get("_prepared_copy"))
    sid = str(getattr(entry, "snapshot_id", "") or "")
    try:
        if binding is not None and not (sid and isinstance(binding, dict) and binding.get("snapshot_id") == sid):
            raise _unavailable("remote_snapshot_mismatch", "The recorded binding names another run's copy.")
        if binding is None and local.resolve() != top:
            raise _unavailable("remote_snapshot_mismatch", "This run's start recorded no binding of its copy.")
        home = returns.bound_copy(binding, local.resolve(), top) if binding is not None else top
    except ClaudexorUnavailable as exc:
        return stop({"state": "refused", "code": "local_copy_geometry_unknown",
                     "note": f"{exc} The result stays on the host."})
    invocation = str(getattr(entry, "invocation_id", "") or "")
    try:
        host = _bound_host(ref)
        folder = run_folder(host["remote_root"], invocation)
        baseline, identity = _marker_facts(_read_marker(host, posixpath.join(folder, STAGED_MARKER),
                                                        f"Reading the staged copy on {host['connection']}"))
    except ClaudexorUnavailable as exc:
        return stop({"state": "unreachable", "code": exc.code, "note": str(exc)})
    if not baseline:
        return stop({"state": "staged_copy_unproven", "remote_folder": folder, "note": f"The host copy {folder} has "
                     "no staged baseline to compare the run's work against, so no result was read from it; nothing "
                     "was applied."})
    from ouroboros.delegate_start_instructions import EVIDENCE_DIRNAME
    from ouroboros.review_checking import _IGNORED_EVIDENCE_DIRS

    # List the host copy first: Git can omit an unreadable folder with exit zero. Evidence and reviewer views use
    # their own return rules. Inside is the cwd within the sent copy; prefix places that copy in its local checkout.
    inside = local.resolve().relative_to(home).as_posix() if local.resolve() != home else ""
    prefix = home.relative_to(top).as_posix() if home != top else ""
    if (inside or prefix) and not returns.plain_relative(inside or prefix):
        return stop({"state": "refused", "code": "local_run_folder_unplain",
                     "note": "The run's folder in its copy is not a plain path; the result stays on the host."})
    flags = (f"--directory={prefix}",) if prefix else ()
    rooted = lambda path: posixpath.join(inside, path) if inside else path  # noqa: E731 - one name base: the Git root
    held = [rooted(name) for name in (EVIDENCE_DIRNAME, *_IGNORED_EVIDENCE_DIRS)]
    way = (host["remote_root"], [*posixpath.relpath(folder, host["remote_root"]).split("/"), "work"])
    listed = returns.list_ignored(host, way, baseline, held)
    whole = listed["state"] == "listed"
    try:
        if whole:
            capture_dir.mkdir(parents=True, exist_ok=True)
            halted: Dict[str, Any] = {}
        else:
            halted = {**listed, "remote_folder": folder}
    except OSError as exc:
        halted = {"state": "local_write_failed", "code": returns.errno_name(exc), "remote_folder": folder,
                  "note": f"The capture folder {capture_dir} could not be made; nothing was read."}
    if halted:  # every name that arrived whole waits, and so does the rest of a copy not listed whole
        why = f"not brought back yet: {halted.get('code') or halted['state']}"
        early = returns.stopped(returns.not_returned(listed["entries"], held, why), {}, halted, why,
                                [] if whole else [returns.UNLISTED])["unreturned"]
        try:
            returns.record_unreturned(invocation, early)
        except OSError as exc:
            return stop({"state": "holds_unrecorded", "code": returns.errno_name(exc), "remote_folder": folder,
                         "unreturned": returns.unreturned(invocation), "unrecorded": early,
                         "note": f"What waits on the host could not be recorded here ({exc})."})
        return stop({**halted, "unreturned": returns.unreturned(invocation)})
    budget = returns.ReturnBudget(capture_dir)  # one for evidence, ignored outputs and the patch, in bytes that stay
    run_root = posixpath.join(folder, "work", inside) if inside else posixpath.join(folder, "work")
    evidence = _return_evidence(host, run_root, local, capture_dir, budget,
                                (way[0], [*way[1], *(inside.split("/") if inside else [])]))
    read = evidence["state"] in ("returned", "none")
    outputs = capture_dir / returns.RETURNED_DIRNAME if retain_outputs else home  # where its readers find them
    chosen: Dict[str, Any] = {'state': 'listed', 'ignored': []}
    if prefix and read:  # what its project ignores comes home with the copy's own ignored outputs, in one return
        chosen = _start_folder_names(host, way, baseline, held, top, prefix)
    earlier = [row["path"] for row in (returns.unreturned(invocation) if retain_outputs else ())
               if returns.plain_relative(row["path"]) and (outputs / row["path"]).is_file()]  # owed, yet already here
    names = list(dict.fromkeys([*listed["entries"], *chosen.get('ignored', ()), *earlier]))  # walked: kept as found
    try:  # what the capture keeps is asked again only where its bytes are gone, and never written over unread
        declared: Optional[Dict[str, Any]] = (returns.kept_outputs(capture_dir) if retain_outputs
                                              else {"folder": None, "files": None})  # a seat's copy: no manifest
    except (OSError, ValueError):
        declared, unread = None, "the record of what came back here could not be read"
    if declared and declared["files"]:  # what an earlier try kept stays counted in the one allowance
        budget.spend(sum(int(item["bytes"]) for item in declared["files"].values()))
    back = (returns.return_ignored(host, way, outputs, capture_dir, names, budget, held, kept=declared["files"])
            if read and declared is not None else returns.not_returned(names, held, "not brought back yet: " + (
                f"the run's evidence came first ({evidence['state']})" if not read else unread)))
    if read and declared is None:  # never an empty return: only that record proves what an earlier one placed here
        back.update(state="local_write_failed", code="returned_manifest_unreadable", note=unread)
    if retain_outputs:
        back = returns.keep_manifest(capture_dir, back, prefix, invocation)
    came = [rooted(path) for path in evidence.get("returned", [])]
    ordinary = returns.ignored_output_debts(back) if retain_outputs else back["unreturned"]
    pending = [*ordinary, *({**row, "path": rooted(row["path"])} for row in evidence.get("unreturned", []))]
    unrep = (returns.list_unrepresentable(host, way, baseline, held[0], _NEUTRAL)
             if read and back['state'] == 'returned' else {'state': 'skipped', 'unreturned': []})
    pending.extend(unrep['unreturned'])
    if unrep['state'] not in ('listed', 'skipped') or chosen['state'] != 'listed':
        pending.append(returns.owed(returns.UNLISTED, None, 'non-ignored outputs were not listed whole'
                                    if unrep['state'] not in ('listed', 'skipped') else
                                    'the starting folder result was not classified whole'))
    failure = None
    try:  # Only the record can say what still waits, after applying prior settlements and Releases.
        returns.record_unreturned(invocation, pending, settled=[
            *([] if retain_outputs else back["settled"]), *came,
            *([returns.UNLISTED] if unrep['state'] == chosen['state'] == 'listed' else []),
            *([rooted(EVIDENCE_DIRNAME + "/")] if evidence["state"] == "none" or evidence.get("whole") else [])])
    except OSError as exc:
        failure = exc
    waiting = returns.unreturned(invocation)
    held_paths = {item["path"] for item in waiting}
    ignored = (returns.retained_output_count(capture_dir, back["settled"]) if retain_outputs else len(back["returned"]))
    here = None if ignored is None else ignored + len(came)
    facts = {"remote_folder": folder, "baseline": baseline, "stage_identity": identity,
             "evidence": {**evidence, **({"unreturned": [row for row in evidence["unreturned"]
                           if rooted(row["path"]) in held_paths]} if "unreturned" in evidence else {})},
             "ignored_returned": back["returned"], "ignored_retained": ignored, "unreturned": waiting,
             "ignored_not_retained": [item["path"] for item in (*back["kept_by_rule"], *waiting) if item["path"]],
             "patch_state": "not_applied", "returned_here": here}
    known = f"{here} output and evidence files are here" if here is not None else "the retained file count is unknown"
    holds = "the hold record is unreadable" if "" in held_paths else f"{len(waiting)} entries still wait on the host"
    held_note = f"; the result patch was not applied. {known}; {holds}."
    if failure is not None:
        return stop({"state": "holds_unrecorded", "code": returns.errno_name(failure), **facts, "unrecorded": pending,
                     "note": f"What waits on the host could not be recorded here ({failure})" + held_note})

    def home(result: Dict[str, Any]) -> Dict[str, Any]:  # a capture's result is whole only with its evidence in
        short = {rooted(item["path"]) for item in evidence.get("unreturned", [])
                 if item.get("reason") == returns.NO_ROOM}
        owed_now = {str(item.get("path") or "") for item in returns.unreturned(invocation)} if short else set()
        if retain_outputs and (short & owed_now or "" in owed_now):  # still owed, or unread: no release assumed
            return stop({**result, "state": "no_room_here", "code": "mac_free_space_floor", "note": "The run's "
                         "evidence has no room on this computer yet: its result is in the local copy, and its capture "
                         "waits for that evidence, which the host copy keeps"})
        if retain_outputs:  # what this whole return spent here starts the allowance of what may come later
            extra = int(result.get("postimage_bytes") or 0) if result["state"] == "already_applied" else 0
            try:
                returns.note_spent(invocation, budget.spent + extra, capture_dir)
                returns.record_full_return(capture_dir, prefix, invocation, {**result, "new_ignored_outputs": bool(
                    declared is not None and set(back["returned"]) - declared["files"].keys())})
                returns.record_unreturned(invocation, [], settled=back["settled"])
            except (OSError, ValueError) as exc:
                code = returns.errno_name(exc) if isinstance(exc, OSError) else "returned_manifest_unreadable"
                return stop({**result, "state": "holds_unrecorded", "code": code, "note": "The result is here, but "
                             "its return or what still waits could not yet be recorded; its capture is asked again"})
            waiting = returns.unreturned(invocation)
            return {**result, "unreturned": waiting, "ignored_not_retained": [item["path"] for item in
                     (*back["kept_by_rule"], *waiting) if item["path"]]}
        return _came_home(invocation, result)
    if not read:
        return stop({"state": "evidence_unread", "code": evidence.get("code", ""), **facts, "note": "The run's "
                     f".review-evidence/ on the host could not all be brought back ({evidence['state']})" + held_note},
                    cause=evidence["state"])
    if back["state"] != "returned":
        return stop({"state": "ignored_unread", "code": back.get("code", ""), **facts, "note": "The run's ignored "
                     f"outputs on the host could not all be brought back ({back.get('note') or back['state']})"
                     + held_note}, cause=back["state"])
    # The patch: the collector's own Git, never carrying the evidence; cut on the host past this session's room.
    room, what = budget.room(), "Reading the run's result"
    for listing in (unrep, chosen):
        if listing['state'] != 'listed':
            return stop({**facts, **{k: listing[k] for k in ('state', 'code', 'note') if k in listing}})
    script = collector.host_way(*way) + collector.result_patch_script(
        baseline, held[0], _NEUTRAL, room, expected_unrep=unrep['unrep_oid'], raw=bool(prefix), kept=chosen.get('add_oid', ''))
    patch = capture_dir / RESULT_PATCH_NAME
    partial = capture_dir / f".{RESULT_PATCH_NAME}.{os.getpid()}.partial"
    try:
        with open(partial, "wb") as out:
            sink = returns.PatchSink(out, room)
            answer = returns.host_step(host, script, sink, what, (lambda out: out.write(chosen['kept'])) if prefix else None)
        postimage_bytes = sink.postimage_bytes
        if postimage_bytes is not None:
            facts['postimage_bytes'] = postimage_bytes
        short = budget.short()
        failed = ({"state": short[0], "code": short[1], "note": f"The run's result is larger than the {room} bytes "
                   f"this Mac may still take for this session ({short[2]})" + held_note} if sink.over else
                  {"state": "local_write_failed", "code": sink.error, "note": "The run's result could not be "
                   "written here" + held_note} if sink.error else
                  returns.host_failure(answer, what) if answer.code else None)
        if failed:
            partial.unlink(missing_ok=True)
            return stop({**facts, **failed})
        sha256, size, changed = returns.patch_facts(partial)
        if postimage_bytes is None or (size == 0 and postimage_bytes):
            partial.unlink(missing_ok=True)
            return stop({**facts, 'state': 'patch_refused', 'code': 'remote_patch_size_unreadable',
                         'note': 'The collector did not give a usable result size' + held_note})
        os.replace(partial, patch)
    except ClaudexorUnavailable as exc:
        partial.unlink(missing_ok=True)
        return stop({**facts, "state": "unreachable", "code": exc.code, "note": str(exc)})
    except OSError as exc:
        partial.unlink(missing_ok=True)
        return stop({**facts, "state": "local_write_failed", "code": returns.errno_name(exc), "note": str(exc)[:300]})
    budget.spend(size)
    facts.update(patch=str(patch), sha256=sha256, bytes=size, changed_files=changed)
    if size == 0:
        return home({"state": "no_changes", **facts, "patch_state": "empty"})
    try:
        fold_names: List[str] = []
        if refused := _patch_path_error(top, patch, fold_names, flags):  # the host's paths are checked before anything applies
            return stop({"state": "patch_refused", "code": "remote_patch_path_refused", **facts,
                         "note": f"The host's result {refused}; nothing was applied, and the host copy keeps it."})
        def too_large() -> dict:
            state, code, reason = budget.short(size=postimage_bytes)
            return stop({**facts, 'state': state, 'code': code,
                         'note': f'The changed files need {postimage_bytes} bytes ({reason})' + held_note})

        # Git's read-only checks can construct the post-image; refuse above the logical cap before either.
        if not budget.fits_session(postimage_bytes):
            return too_large()
        check = _apply(top, patch, *flags, "--check")
        if check.returncode == 0:
            # The patch and pre-images already occupy space; never credit a future unlink.
            if not budget.fits(postimage_bytes, where=top):
                return too_large()
            done = _apply(top, patch, *flags)
            if done.returncode == 0:
                budget.spend(postimage_bytes)
                if fold_names and (post_refused := returns.patch_name_error(top, fold_names, must_exist=True)):
                    return stop({"state": "patch_refused", "code": "remote_patch_path_refused", **facts,
                                 "patch_state": "applied_unverified",
                                 "note": f"The host's result {post_refused} after apply; delivery is not complete, "
                                         "and the host copy keeps it."})
                return home({"state": "applied", **facts, "patch_state": "applied"})
            return stop({"state": "apply_failed", "detail": done.stderr.decode("utf-8", "replace")[-600:], **facts})
        if _apply(top, patch, *flags, "--reverse", "--check").returncode == 0:
            if fold_names and (post_refused := returns.patch_name_error(top, fold_names, must_exist=True)):
                return stop({"state": "patch_refused", "code": "remote_patch_path_refused", **facts,
                             "note": f"The host's result {post_refused}; nothing was marked applied, "
                                     "and the host copy keeps it."})
            return home({"state": "already_applied", **facts, "patch_state": "already_applied"})
        return stop({"state": "conflict", "detail": check.stderr.decode("utf-8", "replace")[-600:], **facts})
    except OSError as exc:
        return stop({"state": "local_write_failed", "code": returns.errno_name(exc), **facts})
    except subprocess.SubprocessError as exc:
        return stop({"state": "apply_failed", "code": type(exc).__name__, **facts})


def _came_home(invocation_id: str, facts: Dict[str, Any]) -> Dict[str, Any]:
    """``facts`` of a result that came home, recorded for the session's card (``remote_deadline.note_returned``)."""
    try:
        from ouroboros import remote_returns as returns
        from ouroboros.remote_deadline import note_returned

        note_returned(invocation_id, returns.file_return_receipt(facts))
    except Exception:
        log.warning("The returned result of %s could not be recorded for its card", invocation_id, exc_info=True)
    return facts


def _return_evidence(host: Mapping[str, Any], remote: str, local: pathlib.Path, capture_dir: pathlib.Path,
                     budget: Any = None, way: Any = None) -> dict:
    """Bring the run's ``.review-evidence/`` (Git ignores it, so the result patch never carries it) from ``remote``
    (entered by ``way``, the folders a staged copy's binding recorded, when given) into ``local``, for the ordinary
    named-evidence retention: one stream over SSH into ``capture_dir`` (a tar, or below the tar floor the same entries
    framed: ``remote_returns.stream_producer``), its members read one at a time and its files placed by
    ``remote_returns.place_evidence`` (never a link made, a local entry in the way refusing the whole return before
    anything moves, nothing local removed). The stream takes at most the session's room (``budget``; its own when
    none is given), cut on the host past it: too large, no room and a local write failure are their own facts, never
    an unreachable host. ``{"state": "returned"|"none"|"unreachable"|"refused"|"over_budget"|"no_room_here"|
    "local_write_failed", ...}``: ``returned`` names the files that came back, ``unreturned`` the ones that did not.
    ``none`` is only a host that found nothing at the folder's name; a link or other entry there is the folder's own
    debt, and so is a step that stopped before its stream was read (``remote_returns.stopped``). A host step that
    failed, or a connection lost, after its stream began also names each file whose header came whole, placing none."""
    from ouroboros import remote_returns as returns
    from ouroboros.delegate_start_instructions import EVIDENCE_DIRNAME
    from ouroboros.remote_engines import run_ssh
    from ouroboros.runtime_limits import REMOTE_ENGINE_TRANSFER_SEC

    def unread(facts: Dict[str, Any]) -> Dict[str, Any]:  # nothing inventoried: the folder waits, unsized
        return returns.stopped({"returned": [], "unreturned": []}, {}, facts, "not read from the host "
                               f"({facts.get('code') or facts['state']})", [EVIDENCE_DIRNAME + "/"])

    def interrupted(facts: Dict[str, Any]) -> Dict[str, Any]:  # what came whole waits by name, under the step's fact
        try:  # never placed (``stopped_by``), and checked as any stream's names are; none whole: the folder alone
            seen = returns.place_evidence(archive, local, EVIDENCE_DIRNAME, budget, stopped_by=facts)
        except OSError:
            return unread(facts)
        return seen if len(seen["unreturned"]) > 1 else unread(facts)

    budget = budget if budget is not None else returns.ReturnBudget(capture_dir)
    room, what = budget.room(), f"Reading the run's evidence on {host['connection']}"
    enter = collector.host_way(*way) if way else f"cd -- {shlex.quote(remote)} || exit 66; "
    named = f"[ -e {EVIDENCE_DIRNAME} ] || [ -L {EVIDENCE_DIRNAME} ]"  # anything at its name, a dangling link too
    setup, producer = returns.stream_producer(EVIDENCE_DIRNAME)
    script = (enter + setup + f"if [ -d {EVIDENCE_DIRNAME} ] && [ ! -L {EVIDENCE_DIRNAME} ]; then "
              + collector.bounded(producer, room) + f"; elif {named}; then exit {collector.NOT_FOLDER_EXIT}; fi")
    archive, sink = capture_dir / f".remote_evidence.{os.getpid()}.tar", None

    def cut() -> Optional[dict]:  # the sink's own facts come before whatever the transport says
        if sink is None or not (sink.over or sink.error):
            return None
        return ({"state": "local_write_failed", "code": sink.error} if sink.error else
                {"state": budget.short()[0], "code": budget.short()[1], "room": room})

    try:
        with open(archive, "wb") as out:
            sink = returns.CappedSink(out, room)
            answer = run_ssh(host, script, timeout_sec=REMOTE_ENGINE_TRANSFER_SEC, sink=sink,
                             what=what, check=False)
        if cut():
            return unread(cut())
        code = int(getattr(answer, "code", 0) or 0)
        if code == collector.NOT_FOLDER_EXIT:  # not absent: what is there is named, never followed or read
            gap = returns.owed(EVIDENCE_DIRNAME + "/", None, "not a folder on the host: a link or other entry has its "
                               "name")
            return {"state": "returned", "files": 0, "returned": [], "unreturned": [gap], "gaps": [gap], "bytes": 0,
                    "whole": False}
        if code:
            return interrupted(returns.host_failure(answer, what))
        if archive.stat().st_size == 0:
            return {"state": "none"}
        digest = returns.file_digest(archive)  # before anything is placed: a read failure here moves nothing
        return {**returns.place_evidence(archive, local, EVIDENCE_DIRNAME, budget), "sha256": digest}
    except OSError as exc:  # this Mac's own read or write: a typed local fact, never the host's
        return unread(cut() or {"state": "local_write_failed", "code": returns.errno_name(exc)})
    except ClaudexorUnavailable as exc:
        return unread(cut()) if cut() else interrupted({"state": "unreachable", "code": exc.code})
    finally:
        archive.unlink(missing_ok=True)


def staged_result_unreturned(entry: Any, capture_dir: pathlib.Path) -> Optional[dict]:
    """A delegated run's way back, for its own capture (``tools.delegate_integration``): a run staged on a remote
    engine and not yet captured brings its result into its local copy first (``mirror_result``). ``None`` when the run
    is not staged remotely, is already captured or its result came home; else the failed capture block that keeps the
    capture owed and the host copy with it. Its ``retry`` is the way home's own class (``remote_returns.retry_for``):
    a host that did not answer, a short disk or a failed write here may heal on its own (transient); a refusal, a
    conflict, a budget or a permission needs new input."""
    from ouroboros import remote_returns as returns
    from ouroboros.execution_domain import is_remote_ref

    if not is_remote_ref(entry.engine_ref) or entry.patch_captured:
        return None
    mirrored = mirror_result(entry, entry.engine_ref, capture_dir)
    if mirrored["state"] in {"applied", "already_applied", "no_changes"}:
        return None
    return {"status": "failed", "capture_kind": "remote_staged", "authority_target_root": entry.target_root,
            "retry": mirrored.get("retry") or returns.retry_for(mirrored["state"], str(mirrored.get("code") or "")),
            "remote_result": mirrored, "note": "The run's result could not be brought back from its remote "
            f"engine ({mirrored['state']}): {mirrored.get('note') or mirrored.get('detail') or ''}"[:900]}


def mirror_seat_result(data_root: Any, task_id: str, area: Any, capture_dir: pathlib.Path) -> dict:
    """A remote reviewer seat's way back, for its own capture (``review_checking``): the newest run custody records in
    the local checking copy ``area`` on a remote engine (the tail of an explicit continuation chain) brings its staged
    copy's result and ``.review-evidence/`` into ``area`` (``mirror_result``): ``remote_result`` names that run and
    what came back with its digests, ``ignored_not_retained`` the host copy's Git-ignored outputs by name only (their
    bytes stay there, as a local capture lists and omits them). Anything else raises
    ``remote_seat_result_unread``, so the capture stays owed and both copies stay: a state that does not proceed, a
    start there not yet recorded as started, no remote run recorded there at all (unknown, never "no changes"), or a
    host copy that could not be fully listed."""
    from ouroboros import delegate_custody_current as current
    from ouroboros.execution_domain import is_remote_ref

    target = str(pathlib.Path(area).resolve(strict=False))

    def here(root: Any) -> bool:
        return bool(root) and str(pathlib.Path(str(root)).resolve(strict=False)) == target

    snapshot = current.task_snapshot(data_root, task_id)
    runs = [run for run in snapshot["runs"].values() if here(run.execution_root) and is_remote_ref(run.engine_ref)]
    continued = {run.continuation_of for run in runs}
    if any(here(row.get("execution_root")) and is_remote_ref(row.get("engine_ref")) for row in snapshot["pending"]):
        facts = {"state": "start_unbound", "note": "a remote start in this copy is not recorded as started yet"}
    elif not runs:
        facts = {"state": "run_unrecorded", "note": "no remote run is recorded in this copy"}
    else:  # the run no other run here continues holds the newest work; its start orders the rest
        run = max(runs, key=lambda row: (row.run_id not in continued, str(row.started_ts or "")))
        facts = {"run_id": run.run_id, **mirror_result(run, run.engine_ref, capture_dir, retain_outputs=False)}
    if facts["state"] not in ("applied", "already_applied", "no_changes"):
        raise _unavailable("remote_seat_result_unread", f"The remote reviewer's work did not come back "
                           f"({facts['state']}): {facts.get('note') or facts.get('detail') or ''}"[:600])
    return {"remote_result": facts, "ignored_not_retained": facts["ignored_not_retained"]}


def remote_workspace_block(entry: Any, gateway: Any = None, *, drive: Any = None) -> dict:
    """The terminal projection of a run that worked in a declared remote workspace: its effects are on that host,
    named with what the run's own engine reports about its work product (read through the recorded binding), never
    proven absent from the unchanged local copy. What returns is retained in the run's capture folder (``drive``):
    the engine's work product file, streamed from its artifact route, and the run's ``.review-evidence/`` from the
    workspace. Only once both are here (or the engine reports none) is the unused local copy released (disposition
    ``remote_workspace``); an unread item keeps everything owed (``failed``, transient), never read as absent."""
    ref = dict(entry.engine_ref or {})
    folder, connection = str(ref.get("workspace") or ""), str(ref.get("connection") or "")
    facts: Dict[str, Any] = {}
    retained: Dict[str, Any] = {}
    client, owned = gateway, False
    try:
        if client is None or not getattr(client, "engine_ref", None):
            from ouroboros.remote_engines import bound_gateway

            client, owned = bound_gateway(ref), True
        detail = client.get_run(entry.run_id) or {}
        summary = detail.get("summary")
        if not isinstance(summary, dict) or not summary.get("state"):
            raise _unavailable("remote_workspace_result_unread", "The run detail did not contain a state.")
        product = detail.get("workProduct", summary.get("workProduct"))
        if product is None and any(isinstance(row, dict) and row.get("path") in (
                "final/work_product.yaml", "final/files/manifest.json") for row in detail.get("artifacts") or ()):
            raise _unavailable("remote_workspace_result_unread", "A work product was listed but not read.")
        if product is not None and (not isinstance(product, dict) or not product):
            raise _unavailable("remote_workspace_result_unread", "The engine did not decode the work product.")
        summary = {**summary, "workProduct": product}
        facts = {key: summary[key] for key in ("state", "outputReadyState", "workProduct", "runFacts", "failure",
                                               "remoteArtifacts") if summary.get(key) is not None}
        if drive is not None:
            retained = _retain_workspace_returns(drive, entry, client, ref, summary)
    except Exception as exc:  # unread is unknown, never "no changes"
        facts = {**facts, "unread": f"{getattr(exc, 'code', '') or type(exc).__name__}"}
    finally:
        if owned and client is not None:
            client.close()
    evidence = retained.get("evidence") or {}
    # "returned" with unreturned entries still owes files on the host: the local copy is not released then
    product = retained.get("work_product") or {}
    complete = (drive is not None and "unread" not in facts and "unread" not in product
                and product.get("complete") is not False
                and evidence.get("state") in ("returned", "none") and not evidence.get("unreturned"))
    if not complete:
        return {"status": "failed", "capture_kind": "remote_workspace", "retry": "transient",
                "execution_root": folder, "authority_target_root": folder, "connection": connection,
                "patch_artifact": None, "manifest_artifact": None, "remote_run": facts, "retained": retained,
                "note": (f"This run worked directly in the remote workspace {folder} on the engine {connection!r}. "
                         "What it left there could not all be brought back yet (remote_run and retained name what "
                         "was not read); nothing is released, and a later collection asks again.")}
    if entry.snapshot_id and not entry.patch_disposed:
        from ouroboros import delegate_custody as custody

        custody.record_patch_disposed(drive, entry, disposition="remote_workspace",
                                      reason="its work is in the remote workspace on its engine's host")
    return {"status": "remote_workspace", "capture_kind": "remote_workspace", "disposition": "remote_workspace",
            "execution_root": folder, "authority_target_root": folder, "connection": connection,
            "patch_artifact": None, "manifest_artifact": None, "remote_run": facts, "retained": retained,
            "note": (f"This run worked directly in the remote workspace {folder} on the engine {connection!r}: its edits "
                     "are there, on that host, as it made them. Nothing was captured for apply or reject locally; "
                     "remote_run names what the engine itself records about the work, and retained names what "
                     "returned here (its work product and evidence), each with its digest.")}


def _retain_workspace_returns(drive: Any, entry: Any, client: Any, ref: Mapping[str, Any],
                              summary: Mapping[str, Any]) -> Dict[str, Any]:
    """Stream a remote-workspace run's work product file into its capture folder and bring its evidence back."""
    from ouroboros import delegate_custody as custody, remote_returns as returns

    capture = custody.delegated_capture_dir(drive, entry.task_id, custody.capture_key(entry)) / "remote_workspace"
    capture.mkdir(parents=True, exist_ok=True)
    budget = returns.ReturnBudget(capture)
    out: Dict[str, Any] = {"folder": str(capture)}
    product = summary.get("workProduct") if isinstance(summary.get("workProduct"), dict) else {}
    kind, path, expected = product.get("kind"), str(product.get("path") or ""), None
    meta, files = product.get("meta") or {}, product.get("files") or {}
    if not path and kind in ("patch", "new_repo") and isinstance(meta, dict) and meta.get("patch_sha256"):
        path, expected = "final/patch.diff", {"sha256": meta["patch_sha256"]}
    if not path and kind == "report" and isinstance(files, dict) and len(files) == 1:
        value = str(next(iter(files.values())) or "")
        run_dir = str(summary.get("remoteRunDir") or "").rstrip("/")
        path = (value[len(run_dir) + 1:] if run_dir and value.startswith(run_dir + "/")
                else value if not value.startswith("/") else "")
    if kind == "files":
        from ouroboros.delegate_directory import retain_remote_files_product

        out["work_product"] = retain_remote_files_product(client, entry, product, capture, budget, drive)
    elif path and returns.plain_relative(path):
        target = capture / "work_product" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f".{target.name}.{os.getpid()}.partial")
        try:
            with open(partial, "wb") as sink:
                measured = client.stream_run_artifact(entry.run_id, path, returns.ArtifactSink(sink, budget),
                                                      **({"expected": expected} if expected else {}))
            size = partial.stat().st_size
            if size != measured['size']:
                raise ClaudexorUnavailable('artifact_integrity_error', 'The kept artifact differs from the read.')
            partial.replace(target)
            budget.spend(size)
            out["work_product"] = {"path": path, "local": str(target), **measured}
        except (ClaudexorUnavailable, OSError) as exc:
            partial.unlink(missing_ok=True)
            out["work_product"] = {"path": path, "unread": str(getattr(exc, "code", "") or type(exc).__name__)}
    elif kind == "patch" and not path and isinstance(meta, dict) and meta.get("capturedNoGitChange") is True:
        out["work_product"] = {"kind": "patch", "state": "no_git_changes"}
    elif product:
        out["work_product"] = {"kind": str(kind or ""), "unread": "no_artifact_path"}
    try:
        host = _bound_host(ref, engine_user=False)  # the host owner's workspace: its start need not prove the user
        out["evidence"] = _return_evidence(host, str(ref.get("workspace") or ""), capture, capture, budget)
    except ClaudexorUnavailable as exc:
        out["evidence"] = {"state": "unreachable", "code": exc.code}
    return out


def remove_unstarted_folder(facts: Mapping[str, Any], staged: Mapping[str, Any]) -> str:
    """After a refusal before the POST, or the engine's definite refusal of it (``start_run``), the host folder THIS
    call created for the start goes again (nothing can be running in it); a folder an earlier call made is left as it
    is. Returns a sentence for the refusal ("" when there was nothing to remove)."""
    from ouroboros.remote_engines import run_ssh
    from ouroboros.runtime_limits import REMOTE_ENGINE_SSH_COMMAND_SEC

    record = staged.get("_staged_folder") if isinstance(staged.get("_staged_folder"), dict) else {}
    if not record.get("created") or not record.get("folder"):
        return ""
    try:
        run_ssh(facts, f"rm -rf {shlex.quote(str(record['folder']))}",
                timeout_sec=REMOTE_ENGINE_SSH_COMMAND_SEC, what=f"Removing the unstarted copy on {facts['connection']}")
    except ClaudexorUnavailable:
        return f" Removal of the staged copy at {record['folder']} could not be confirmed."
    return f" The copy staged for it at {record['folder']} was removed again."


__all__ = ["INPUTS_MARKER", "RESULT_PATCH_NAME", "STAGED_MARKER", "declared_workspace", "mirror_result",
           "mirror_seat_result", "remote_note", "remote_workspace_block", "remove_unstarted_folder", "run_folder",
           "staged_request", "staged_result_unreturned"]
