"""Workspace residual inspection, auto-capture, and release of Git-ignored content (Fork 2A).

A finished copy (plain copy, body candidate or review seat) is read with plain, isolated Git (one inventory of what is
unsaved in it); past retention its diffs, commits, modes and non-ignored untracked files are captured into its task's
``sources.sqlite`` (SHA-256 verified), and it goes with its Git-ignored content, listed with sizes in the residual
receipt (a review seat no receipt describes also has its ``.review-evidence/`` kept in its home); an interrupted removal
of a plain copy or of such a seat finishes from that save. What cannot be captured is held; a plain copy is then offered
to the owner. Preview inspections write zero persistent task bytes (safe for ``storage_free`` previews). Also: the
bounded adopt-first recovery of a finished child's drive.
"""

from __future__ import annotations

import contextlib, errno, hashlib, json, logging, os, pathlib, re, sqlite3, stat, subprocess, tempfile, time, unicodedata, uuid
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Tuple

from ouroboros import utils

log = logging.getLogger(__name__)

CAPTURE_UNPROVEN = "capture_unproven"
RESIDUAL_CATEGORY = "workspace_residual"


class ResidualCaptureRefused(ValueError):
    """Typed refusal when workspace residuals cannot be safely represented in a container."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


_MAX_COMMIT_CAPTURE_BYTES = 64 * 1024 * 1024
_SAFE_GIT_FLAGS = (
    "-c", "core.fsmonitor=false",
    "-c", "core.hooksPath=",
    "-c", "core.pager=cat",
    "-c", "diff.external=",
    "-c", "log.showSignature=false",
    "-c", "gpg.program=false",
    "-c", "gpg.ssh.program=false",
    "-c", f"core.attributesFile={os.devnull}",
    "-c", "core.autocrlf=false",
    "-c", "core.eol=lf",
    "-c", "core.safecrlf=false",
    "-c", "safe.directory=*",
    # A repository-local core.filemode=false must not hide a mode-only change (Win32 holds no execute bit).
    *(("-c", "core.filemode=true") if os.name != "nt" else ()),
)


def _capture_env(area: pathlib.Path, git: Optional[Mapping[str, Any]] = None, *, read: Any = None) -> Dict[str, str]:
    """Plain Git over a finished copy: no system or global config, no prompt, no optional lock, nothing fetched over
    the network (a partial clone's missing object holds the copy), no replace object. The repository is named
    explicitly (``GIT_DIR`` = the copy's ``.git``, a folder or a linked worktree's gitfile), so Git discovers nothing:
    another owner's copy is not refused and a copy whose ``.git`` is gone never reads an enclosing repository. A
    review seat whose marker records its Git directory reads that one (its reviewer may have replaced ``.git``). No
    filter program runs: every filter driver the copy's configuration defines is emptied, so a clean filter (an
    output stripper) cannot make a tracked file with real differing bytes look unchanged."""
    from ouroboros import subagent_worktrees as sw, work_domain

    env = {**sw.isolated_git_env(), "GIT_OPTIONAL_LOCKS": "0", "GIT_NO_LAZY_FETCH": "1", "GIT_NO_REPLACE_OBJECTS": "1",
           "LC_ALL": "C"}
    if not work_domain.is_work(area) or work_domain.is_work(area.parent):
        env["GIT_CEILING_DIRECTORIES"] = str(area.parent)
    git_dir = str(git["git_dir"]) if git and git.get("git_dir") else str(area / ".git")
    env.update(GIT_DIR=git_dir, GIT_WORK_TREE=str(area))
    listed = (read or _git)(area, "config", "-z", "--name-only", "--get-regexp", r"^filter\.", env=env, check=False).stdout
    count = int(env.get("GIT_CONFIG_COUNT") or "0")
    for name in sorted({key.rsplit(".", 1)[0] for key in os.fsdecode(listed).split("\0") if key}):
        for setting, value in (("clean", ""), ("smudge", ""), ("process", ""), ("required", "false")):
            env.update({f"GIT_CONFIG_KEY_{count}": f"{name}.{setting}", f"GIT_CONFIG_VALUE_{count}": value})
            count += 1
    env["GIT_CONFIG_COUNT"] = str(count)
    return env


def _git(area: pathlib.Path, *args: str, env: Dict[str, str], check: bool = True,
         input_bytes: bytes = b"", run: Any = None) -> subprocess.CompletedProcess:
    """``git -C <copy>`` with the command-line overrides of ``_SAFE_GIT_FLAGS`` (no hook, fsmonitor, textconv, external
    diff or signature runs; another owner's copy is not refused), in the copy's domain, bounded at 300 s."""
    from ouroboros import subagent_worktrees as sw, work_domain

    return sw._git_env(area, *_SAFE_GIT_FLAGS, *args, env=env, check=check, input_bytes=input_bytes,
                       run=lambda cmd, **kw: (run or work_domain.run)(cmd, timeout=300, **kw))


def _index_path(area: pathlib.Path, env: Dict[str, str], *, read: Any = None) -> pathlib.Path:
    located = pathlib.Path(os.fsdecode((read or _git)(area, "rev-parse", "--git-path", "index", env=env).stdout.strip()))
    return located if located.is_absolute() else area / located


class IndexControl(NamedTuple):
    """Free's checkpoints between filesystem stages and its observer of work-domain file commands."""

    checkpoint: Callable[[], None]
    run_work: Callable[..., subprocess.CompletedProcess]


@contextlib.contextmanager
def _private_scratch(area, prefix, *, control=None):
    """Clean the current private directory; log holds, never schedule removal by path alone."""
    from ouroboros import work_domain
    from ouroboros.work_domain_commands import command_owner

    owner = control or command_owner()
    domain = {"run_work": control.run_work} if control else {}
    private = work_domain.private_dir(area, prefix, **domain)
    unresolved = None
    try:
        yield private
    except BaseException as exc:
        if work_domain.exit_unconfirmed(exc) or getattr(exc, "unconfirmed", False):
            unresolved = exc
        raise
    finally:
        if unresolved is not None:
            result = getattr(unresolved, "result", None)
            cli = getattr(result, "cli_settled", getattr(unresolved, "local_exit_observed", None))
            backend = getattr(result, "backend_settled", None)
            log.warning("Retained temporary workspace %s: exit unconfirmed (CLI=%s, backend=%s)", private, cli, backend)
        else:
            cleanup = "not attempted"
            try:
                if owner and work_domain.is_work(private):
                    owner.checkpoint()  # mapped cleanup is itself a command, not a Stop finalizer
                cleanup = "failed"
                work_domain.remove_tree(private, **domain)
            except BaseException as exc:
                cleanup = ("unconfirmed" if work_domain.exit_unconfirmed(exc) or getattr(exc, "unconfirmed", False)
                           else "interrupted" if cleanup == "failed" and not isinstance(exc, Exception) else cleanup)
                log.warning("Temporary workspace cleanup %s: %s (%s)", cleanup, private, type(exc).__name__)
                if not isinstance(exc, Exception):
                    raise


@contextlib.contextmanager
def _private_index(area: pathlib.Path, env: Dict[str, str], *, read: Any = None, control: Optional[IndexControl] = None):
    """``env`` reading a private copy of the copy's index, its ``assume-unchanged`` and present ``skip-worktree``
    entries unhidden (``git_observation.unhide_live_entries``): an edit they hide is seen, and the copy's own index
    is never written. A copy without an index reads its HEAD tree."""
    from ouroboros import git_observation, work_domain
    from ouroboros.work_domain_commands import command_owner

    read = read or _git
    owner = control or command_owner()
    checkpoint = owner.checkpoint if owner else lambda: None
    domain = {"run_work": control.run_work} if control else {}
    real_index = _index_path(area, env, read=read)
    checkpoint()

    def present(rel: str) -> bool:
        checkpoint()
        return work_domain.lexists(area / rel, **domain)

    with _private_scratch(area, "obo-residual-index-", control=control) as private:
        index_env = {**env, "GIT_INDEX_FILE": str(private / "index")}
        checkpoint()
        has_index = work_domain.is_file(real_index, **domain)
        checkpoint()
        if has_index:
            work_domain.copy_file(real_index, private / "index", **domain)  # with its time: see unhide_live_entries
        else:
            read(area, "read-tree", "HEAD", env=index_env, check=False)  # an unborn HEAD leaves it empty
        git_observation.unhide_live_entries(
            lambda *args, stdin=b"": read(area, *args, env=index_env, input_bytes=stdin).stdout,
            present,
        )
        yield index_env
    checkpoint()


def find_changed_gitlinks(path: pathlib.Path, op_env: Dict[str, str], *, read: Any = None) -> List[str]:
    """Return tracked ``160000`` gitlink paths holding files, symlinks, special entries, or non-empty dirs.
    A link by its own lstat (a Windows junction too) is held without being listed."""
    from ouroboros.delegate_named_evidence import _linked_stat

    ls_s = (read or _git)(path, "ls-files", "-s", "-z", env=op_env).stdout
    found: List[str] = []
    for chunk in ls_s.split(b"\0"):
        if not chunk.startswith(b"160000 ") or b"\t" not in chunk:
            continue
        rel = chunk.split(b"\t", 1)[1].decode("utf-8", "surrogateescape")
        sub = path / rel
        try:
            st = sub.lstat()
        except FileNotFoundError:
            continue
        except OSError:
            found.append(rel)
            continue
        if _linked_stat(st) or not stat.S_ISDIR(st.st_mode):
            found.append(rel)
            continue
        try:
            with os.scandir(sub) as entries:
                if next(entries, None) is not None:
                    found.append(rel)
        except OSError:
            found.append(rel)
    return found


def safe_checkout_work(path: pathlib.Path, git: Optional[Mapping[str, Any]] = None, *, run: Any = None,
                       index_control: Optional[IndexControl] = None) -> Dict[str, Any]:
    """The one inventory of a finished copy (plain copy, body candidate, review seat): changed tracked paths,
    untracked and ignored files, its tip and the gitlinks holding content, read without host or copy hooks,
    fsmonitor or prompt. A directory Git could not list raises. ``run`` and ``index_control`` let Free own
    Git waits and scratch-index stages respectively."""
    read = _git_reader(run)
    env = _capture_env(path, git, read=read)
    head = read(path, "rev-parse", "--verify", "-q", "HEAD^{commit}", env=env, check=False)
    with _private_index(path, env, read=read, control=index_control) as op_env:
        listing_env = {**op_env, "LC_ALL": "C", "LANGUAGE": "C",
                       **{key: "0" for key in os.environ if key.startswith("GIT_TRACE")}}
        status_run = read(path, "status", "--porcelain", "-z", "--untracked-files=all", "--no-renames",
                          "--ignore-submodules=all", env=listing_env)
        inv_run = read(path, "ls-files", "--others", "--ignored", "--exclude-standard", "-z", env=listing_env)
        status, inv = status_run.stdout, inv_run.stdout
        held_gitlinks = find_changed_gitlinks(path, op_env, read=read)
    # Git exits zero for a directory it cannot open. Its diagnostic locale is pinned, so a partial inventory keeps
    # the copy, named by that folder ("warning: could not open directory '<folder>/': <reason>"), while unrelated
    # warnings do not.
    prefix = "warning: could not open directory "
    for listing in (status_run, inv_run):
        for line in (listing.stderr or b"").decode("utf-8", "replace").splitlines():
            if line.startswith(prefix):
                raise ResidualCaptureRefused("unlistable_directory", line[len(prefix):].rsplit(": ", 1)[0].strip("'"))
    tracked = [chunk[3:].decode("utf-8", "surrogateescape") for chunk in status.split(b"\0") if chunk and not chunk.startswith(b"??")]
    for rel in held_gitlinks:
        if rel not in tracked:
            tracked.append(rel)
    untracked = [chunk[3:].decode("utf-8", "surrogateescape") for chunk in status.split(b"\0") if chunk.startswith(b"??")]
    ignored = sorted({r for raw in inv.split(b"\0") if raw and (r := os.fsdecode(raw).rstrip("/"))})
    tip = head.stdout.decode("ascii", "replace").strip() if head.returncode == 0 else ""
    return {"tracked": tracked, "untracked": untracked, "ignored": ignored, "tip": tip, "held_gitlinks": held_gitlinks}


def _parse_staged_diverging(path: pathlib.Path, raw: bytes) -> List[str]:
    out: List[str] = []
    for chunk in raw.split(b"\0"):
        if len(chunk) <= 3 or chunk[0:1] in (b" ", b"?"):
            continue
        rel = chunk[3:].decode("utf-8", "surrogateescape")
        if chunk[1:2] != b" " or (chunk[0:1] == b"D" and os.path.lexists(path / rel)):
            out.append(rel)
    return out


def _git_reader(run: Any):
    return _git if run is None else lambda area, *args, **kwargs: _git(area, *args, run=run, **kwargs)


def safe_staged_diverging_paths(path: pathlib.Path, git: Optional[Mapping[str, Any]] = None, *, run: Any = None,
                               index_control: Optional[IndexControl] = None) -> List[str]:
    read = _git_reader(run)
    with _private_index(path, _capture_env(path, git, read=read), read=read, control=index_control) as op_env:
        raw = read(path, "status", "--porcelain", "-z", "--untracked-files=no", "--no-renames", "--ignore-submodules=all",
                   env=op_env).stdout
    return _parse_staged_diverging(path, raw)


def safe_index_path(path: pathlib.Path, git: Optional[Mapping[str, Any]] = None, *, run: Any = None) -> pathlib.Path:
    read = _git_reader(run)
    return _index_path(path, _capture_env(path, git, read=read), read=read)


def safe_git_diffs(path: pathlib.Path, *, git: Optional[Mapping[str, Any]] = None) -> Tuple[bytes, bytes, bytes]:
    diff_flags = ("diff", "--binary", "--no-ext-diff", "--no-textconv", "--no-color", "--ignore-submodules=all")
    with _private_index(path, _capture_env(path, git)) as op_env:
        return (
            _git(path, *diff_flags, "HEAD", env=op_env).stdout,
            _git(path, *diff_flags, "--cached", "HEAD", env=op_env).stdout,
            _git(path, *diff_flags, env=op_env).stdout,
        )


def capture_git_commits(
    path: pathlib.Path, commit_base: str, tip: str, *, git: Optional[Mapping[str, Any]] = None,
    bundle_base: Optional[str] = None,
) -> Tuple[bytes, bytes]:
    """Capture unpushed commit patches and a verified bundle holding the tip (no ref may protect it). ``bundle_base``:
    the commit the bundle leaves out instead of ``commit_base``, when removing the copy lets Git collect that one."""
    from ouroboros import work_domain

    if not commit_base:
        return b"", b""
    rev_spec = "HEAD" if commit_base == "__root__" else f"{commit_base}..HEAD"
    op_env = _capture_env(path, git)
    count = int(_git(path, "rev-list", "--count", rev_spec, env=op_env).stdout.strip() or "0")
    if count == 0:
        return b"", b""
    fp_flags = ("format-patch", "--stdout", "--binary", "--no-ext-diff", "--no-textconv", "--no-show-signature")
    fp_args = ("--root", "HEAD") if commit_base == "__root__" else (rev_spec,)
    res = _git(path, *fp_flags, *fp_args, env=op_env, check=False)
    if res.returncode != 0:
        raise ResidualCaptureRefused("commits_unprotected", f"format-patch failed for {rev_spec}")
    commits_bytes = res.stdout
    if len(commits_bytes) > _MAX_COMMIT_CAPTURE_BYTES:
        raise ResidualCaptureRefused("commits_unprotected", f"commit patches exceed size bound ({rev_spec})")
    if not tip:
        raise ResidualCaptureRefused("commits_unprotected", f"missing HEAD tip for bundle capture ({rev_spec})")
    floor = commit_base if bundle_base is None else bundle_base
    is_anc = (
        floor not in ("", "__root__")
        and _git(path, "merge-base", "--is-ancestor", floor, "HEAD", env=op_env, check=False).returncode == 0
    )
    bundle_args = [f"^{floor}", "HEAD"] if is_anc else ["HEAD"]
    try:
        with _private_scratch(path, "obo-residual-bundle-") as private:
            tmp_bundle = private / "commits.bundle"
            b_res = _git(path, "bundle", "create", str(tmp_bundle), *bundle_args, env=op_env, check=False)
            if b_res.returncode != 0:
                raise ResidualCaptureRefused("commits_unprotected", f"bundle create failed for {rev_spec}")
            _git(path, "bundle", "verify", str(tmp_bundle), env=op_env)
            heads = _git(path, "bundle", "list-heads", str(tmp_bundle), env=op_env).stdout.decode("utf-8", "replace")
            if not any(line.split() == [tip, "HEAD"] for line in heads.splitlines()):
                raise ResidualCaptureRefused("commits_unprotected", f"bundle missing expected HEAD tip {tip}")
            if work_domain.lstat(tmp_bundle).st_size > _MAX_COMMIT_CAPTURE_BYTES:
                raise ResidualCaptureRefused("commits_unprotected", f"bundle exceeds size bound ({rev_spec})")
            bundle_bytes = work_domain.read_bytes(tmp_bundle, limit=_MAX_COMMIT_CAPTURE_BYTES + 1)
            if len(bundle_bytes) > _MAX_COMMIT_CAPTURE_BYTES:
                raise ResidualCaptureRefused("commits_unprotected", f"bundle exceeds size bound ({rev_spec})")
    except ResidualCaptureRefused:
        raise
    except Exception as exc:
        raise ResidualCaptureRefused("commits_unprotected", f"could not create verified bundle for {rev_spec}: {exc}") from exc
    if not bundle_bytes:
        raise ResidualCaptureRefused("commits_unprotected", f"empty bundle for {rev_spec}")
    return commits_bytes, bundle_bytes


def _workspace_rel_parts(rel: str) -> List[str]:
    from ouroboros import confined_files as cf

    text = str(rel or "")
    parts = text.split("/")
    if not text or not all(cf.native_name(part) for part in parts):
        raise ResidualCaptureRefused("capture_unproven", f"unconfined workspace relative path: {rel!r}")
    return parts


def _lstat_confined_leaf(directory: Any, root: pathlib.Path, parts: List[str]) -> os.stat_result:
    from ouroboros import confined_files as cf

    if cf.POSIX_CONFINED and directory.api is None:
        return os.stat(parts[-1], dir_fd=directory.handle, follow_symlinks=False)
    return root.joinpath(*parts).lstat()


def _readlink_confined_leaf(directory: Any, root: pathlib.Path, parts: List[str]) -> str:
    from ouroboros import confined_files as cf

    if cf.POSIX_CONFINED and directory.api is None:
        return os.readlink(parts[-1], dir_fd=directory.handle)
    return os.readlink(root.joinpath(*parts))


def inspect_and_stage_workspace_path(
    root: pathlib.Path, rel: str, stage_path: pathlib.Path,
) -> Dict[str, Any]:
    """Inspect ``rel`` via held parent descriptor and stage regular files once."""
    from ouroboros import confined_files as cf
    from ouroboros.artifact_storage import sparse_file_sink

    parts = _workspace_rel_parts(rel)
    try:
        with cf.confined_directory(root, parts[:-1]) as directory:
            st = _lstat_confined_leaf(directory, root, parts)
            if stat.S_ISDIR(st.st_mode):
                raise ResidualCaptureRefused("nested_repository", f"nested repository or directory cannot be captured: {rel}")
            if stat.S_ISLNK(st.st_mode):
                return {"type": "symlink", "target": _readlink_confined_leaf(directory, root, parts)}
            if not stat.S_ISREG(st.st_mode):
                raise ResidualCaptureRefused("capture_unproven", f"special file cannot be captured: {rel}")
            fh, opened_st = directory.open(parts[-1])
            with fh:
                mode_bits = stat.S_IMODE(opened_st.st_mode)
                hasher, size = hashlib.sha256(), 0
                try:  # the input is open: a stage that cannot be made or written refuses the entry, never "missing"
                    fd = os.open(stage_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                except OSError as exc:  # nothing was created, so nothing is removed
                    raise ResidualCaptureRefused(CAPTURE_UNPROVEN, f"workspace path {rel} not staged: {exc}") from exc
                try:
                    with os.fdopen(fd, "wb") as dst_open, sparse_file_sink(dst_open) as output:
                        while block := fh.read(1 << 20):
                            hasher.update(block)
                            size += len(block)
                            output.write(block)
                except Exception as exc:
                    with contextlib.suppress(OSError):
                        stage_path.unlink()  # the partial copy this call created
                    if isinstance(exc, OSError):
                        raise ResidualCaptureRefused(CAPTURE_UNPROVEN, f"workspace path {rel} not copied: {exc}") from exc
                    raise
                return {
                    "type": "file",
                    "mode": mode_bits,
                    "stage_file": stage_path,
                    "sha256": hasher.hexdigest(),
                    "size": size,
                }
    except FileNotFoundError:
        return {"type": "missing"}
    except ResidualCaptureRefused:
        raise
    except OSError as exc:
        raise ResidualCaptureRefused("capture_unproven", f"unsafe workspace path {rel}: {exc}") from exc


def _stat_of(path: pathlib.Path) -> Optional[List[int]]:
    try:
        seen = path.lstat()
    except OSError:
        return None
    return [seen.st_mode, seen.st_size, seen.st_dev, seen.st_ino, seen.st_mtime_ns, seen.st_ctime_ns]


def is_nested_repository_entry(workspace_root: pathlib.Path, rel_path: str) -> bool:
    """An ignored directory entry holding a ``.git`` (Git lists a nested repository as one entry), or an ignored ``HEAD``
    beside ``objects/`` and ``refs/`` (Git lists a bare repository file by file): held, never released, except in a
    receipted review seat, which goes without it (``prepare_review_seat_release``)."""
    entry = pathlib.Path(workspace_root) / str(rel_path).rstrip("/")
    if os.path.lexists(entry / ".git"):
        return True
    return entry.name == "HEAD" and (entry.parent / "objects").is_dir() and (entry.parent / "refs").is_dir()


def _branch_may_hold_commits(row: Dict[str, Any], base: str, *, run: Any = None) -> bool:
    from ouroboros import subagent_worktrees as sw

    branch = str(row.get("branch") or "")
    if not branch:
        return False
    repo = pathlib.Path(str(row.get("git_dir") or row.get("repo_dir") or "."))
    options = {"run": lambda argv, **kw: run(argv, timeout=300, **kw)} if run is not None else {}
    try:
        code = sw._git(repo, "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}", check=False, **options).returncode
        if code:
            return code != 1
        return not base or sw._git(repo, "rev-list", "--count", f"refs/heads/{branch}", "--not", base, **options).stdout.strip() != "0"
    except Exception:
        return True


def _container_target(root: pathlib.Path, task_id: str, fallback_key: str) -> Tuple[str, Optional[pathlib.Path]]:
    tid = str(task_id or "").strip()
    if tid:
        return tid, None
    key = hashlib.sha256(os.fsencode(fallback_key)).hexdigest()[:16]
    return f"residual-{key}", pathlib.Path(root) / "task_results" / "artifacts" / f"residual-{key}" / "source_handles" / "sources.sqlite"


def _put_verified_bytes(data_root: pathlib.Path, tid: str, rel_path: str, payload: bytes, *,
                        source_id: str, c_path: Optional[pathlib.Path]) -> List[Any]:
    from ouroboros import task_source_export, task_source_store as tss

    task_source_export.validate_container_namespace(rel_path, RESIDUAL_CATEGORY)
    res = tss.put_source(data_root, tid, rel_path, payload, category=RESIDUAL_CATEGORY,
                         source_id=source_id, container_path=c_path)
    if not tss.verify_source_sha256(data_root, tid, rel_path, res["sha256"], res["size"], container_path=c_path):
        raise ValueError(f"residual readback verification failed: {rel_path}")
    return [str(res["sha256"]), int(res["size"])]


def _put_verified_file(data_root: pathlib.Path, tid: str, rel_path: str, file_path: pathlib.Path, *,
                       source_id: str, c_path: Optional[pathlib.Path]) -> Tuple[str, int]:
    from ouroboros import task_source_export, task_source_store as tss

    task_source_export.validate_container_namespace(rel_path, RESIDUAL_CATEGORY)
    res = tss.put_source_file(data_root, tid, rel_path, file_path, category=RESIDUAL_CATEGORY,
                              source_id=source_id, container_path=c_path)
    if not tss.verify_source_sha256(data_root, tid, rel_path, res["sha256"], res["size"], container_path=c_path):
        raise ValueError(f"residual blob readback verification failed: {rel_path}")
    return str(res["sha256"]), int(res["size"])


def _ignored_size(entry: pathlib.Path) -> int:
    """One ``lstat``: a regular file's size or a link's own, 0 for anything else or an entry that cannot be read."""
    try:
        seen = entry.lstat()
    except OSError:
        return 0
    return seen.st_size if stat.S_ISREG(seen.st_mode) or stat.S_ISLNK(seen.st_mode) else 0


def _ignored_receipt_bytes(path: pathlib.Path, ignored: List[str]) -> bytes:
    receipt = {"schema": 1, "policy": "git_ignored_released", "path": str(path),
               "released_ignored": [{"path": rel, "size": _ignored_size(path / rel)} for rel in ignored]}
    return (utils.json_dumps_utf8(receipt, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def capture_workspace_to_container(
    data_root: pathlib.Path, task_id: str, path: pathlib.Path, work: Dict[str, Any], ignored: List[str],
    *, source_tag: str, record_receipt: bool = True, commit_base: str = "", git: Optional[Mapping[str, Any]] = None,
    skip_untakeable: bool = False, bundle_base: Optional[str] = None, saved: Optional[Dict[str, List[Any]]] = None,
) -> Dict[str, Any]:
    """Persist diffs, staged/working deltas, files, commits, and the receipt of released ignored entries into ``sources.sqlite``.
    ``skip_untakeable``: an entry it cannot take (a populated gitlink, a folder, a special entry, one it cannot read)
    is left out and the others are saved; a write the store refuses still raises. ``saved`` receives the digest and
    size of each row the manifest does not name, for the removal that answers to this save (``saved_capture``)."""
    if path.is_symlink() or not path.is_dir() or ((path / ".git").is_symlink() and not (git and git.get("objects"))):
        raise ResidualCaptureRefused(CAPTURE_UNPROVEN, f"workspace missing or symlink: {path}")
    tid, c_path = _container_target(data_root, task_id, f"{path}:{source_tag}")
    all_paths = sorted(set(work.get("tracked") or []) | set(work.get("untracked") or []))
    if (held_gitlinks := work.get("held_gitlinks")) and not skip_untakeable:
        raise ResidualCaptureRefused("nested_repository", f"changed or populated gitlink cannot be captured: {held_gitlinks[0]}")
    staged_files: List[Tuple[str, pathlib.Path, str]] = []
    entries: Dict[str, Dict[str, Any]] = {}

    with tempfile.TemporaryDirectory(prefix="obo-residual-stage-") as stage_dir:
        stage_root = pathlib.Path(stage_dir)
        for idx, rel in enumerate(all_paths):
            stage_file = stage_root / f"blob-{idx}"
            try:
                info = inspect_and_stage_workspace_path(path, rel, stage_file)
            except ResidualCaptureRefused:
                if not skip_untakeable:
                    raise
                continue
            kind = info["type"]
            if kind == "file":
                raw_leaf = pathlib.PurePosixPath(rel.replace("\\", "/")).name
                safe_leaf = re.sub(r"[^A-Za-z0-9._-]", "_", raw_leaf)[:64].rstrip(". ") or "blob"
                blob_rel = f"{RESIDUAL_CATEGORY}/{source_tag}/blobs/{hashlib.sha256(os.fsencode(rel)).hexdigest()[:12]}-{safe_leaf}"
                staged_files.append((rel, info["stage_file"], blob_rel))
                entries[rel] = {"type": "file", "mode": info["mode"], "blob": blob_rel, "sha256": info["sha256"], "size": info["size"]}
            else:
                entries[rel] = info

        patch_bytes, staged_bytes, working_bytes = safe_git_diffs(path, git=git)
        commits_bytes, bundle_bytes = capture_git_commits(path, commit_base, str(work.get("tip") or ""), git=git, bundle_base=bundle_base)
        bundle_rel = f"{RESIDUAL_CATEGORY}/{source_tag}/commits.bundle" if bundle_bytes else ""
        m_doc = {"schema": 1, "source_tag": source_tag, "path": str(path), "tip": work.get("tip"),
                 "commit_base": commit_base, **({"bundle": bundle_rel} if bundle_rel else {}), "files": entries}
        m_rel = f"{RESIDUAL_CATEGORY}/{source_tag}/manifest.json"
        m_bytes = (utils.json_dumps_utf8(m_doc, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        r_bytes: Optional[bytes] = None
        receipt_rel = ""
        if record_receipt and ignored:
            r_bytes = _ignored_receipt_bytes(path, ignored)
            receipt_rel = f"{RESIDUAL_CATEGORY}/{source_tag}/residual_receipt.json"

        rows = {} if saved is None else saved
        for patch_name, raw_patch in (("tracked.patch", patch_bytes), ("staged.patch", staged_bytes),
                                      ("working.patch", working_bytes), ("commits.patch", commits_bytes), ("commits.bundle", bundle_bytes)):
            if raw_patch:
                rel = f"{RESIDUAL_CATEGORY}/{source_tag}/{patch_name}"
                rows[rel] = _put_verified_bytes(data_root, tid, rel, raw_patch, source_id=f"{source_tag}-{patch_name}", c_path=c_path)
        for rel, stage_file, blob_rel in staged_files:
            sha, fsize = _put_verified_file(data_root, tid, blob_rel, stage_file, source_id=utils.path_for_prose(rel)[:160], c_path=c_path)
            if (sha, fsize) != (entries[rel]["sha256"], entries[rel]["size"]):
                raise ValueError(f"staged blob mismatch after verification: {rel}")
        rows[m_rel] = _put_verified_bytes(data_root, tid, m_rel, m_bytes, source_id=f"{source_tag}-manifest", c_path=c_path)
        if r_bytes is not None:
            rows[receipt_rel] = _put_verified_bytes(data_root, tid, receipt_rel, r_bytes, source_id=f"{source_tag}-receipt", c_path=c_path)

    return {"manifest": m_rel, "receipt": receipt_rel, "captured_count": len(entries), "released_ignored": len(ignored), **({"bundle": bundle_rel} if bundle_rel else {})}


def saved_capture(data_root: pathlib.Path, row: Dict[str, Any], retirement: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """The first save of a retiring plain copy, or a review seat's only one, read back whole against the digests its
    writer recorded: the manifest's row of each path, and the size of each Git-ignored entry the receipt released. A
    row that does not verify raises."""
    from ouroboros import task_source_store as tss

    rows, tag = retirement["saved"], retirement["source_tag"]
    tid, c_path = _container_target(data_root, str(row.get("task_id") or ""), f"{row['path']}:{tag}")

    def verified(rel: str, digest: str, size: int) -> None:
        if not tss.verify_source_sha256(data_root, tid, rel, digest, size, container_path=c_path):
            raise ValueError(f"the first save no longer holds {rel}")

    def document(name: str) -> Dict[str, Any]:
        rel = f"{RESIDUAL_CATEGORY}/{tag}/{name}"
        return json.loads(tss.get_verified_bytes(data_root, tid, rel, *rows[rel], container_path=c_path)) if rel in rows else {}

    for rel, (digest, size) in rows.items():
        verified(rel, digest, size)
    files = document("manifest.json").get("files") or {}
    for entry in files.values():
        if entry["type"] == "file":
            verified(entry["blob"], entry["sha256"], entry["size"])
    return files, {entry["path"]: entry["size"] for entry in document("residual_receipt.json").get("released_ignored") or ()}


def plain_copy_verdict(row: Dict[str, Any], data_dir: Optional[Any] = None, *, prepare: bool = False, run: Any = None,
                       index_control: Optional[IndexControl] = None, owed: Any = None) -> Dict[str, Any]:
    """Judge plain copy cleanup/auto-capture; ``prepare=False`` writes zero persistent task bytes (safe for previews).
    A refusal names its ``reason`` and, when known, the exact ``cause``. ``prepare`` saves the copy's work and returns the
    ``retirement`` its record takes before the first unlink: an unmarked copy is whole, so each pass saves it afresh; one
    already ``retiring`` is judged by its save and never captured again."""
    from ouroboros import worktree_removal
    from ouroboros.delegate_custody_reconcile import open_runs
    from ouroboros.headless import current_workspace_manifest
    from ouroboros.subagent_worktrees import _data_dir
    from ouroboros.task_results import load_task_result
    from ouroboros.test_environment import retention_markers

    path, base = pathlib.Path(str(row.get("path") or "")), str(row.get("base_sha") or "")
    keep: Dict[str, Any] = {"remove": False, "keep_branch": True, "reason": CAPTURE_UNPROVEN}
    resolved_data, result = _data_dir(data_dir), {}
    if row.get("task_id"):
        try:
            result = load_task_result(resolved_data, row["task_id"], strict=True) or {}
            hold = worktree_removal.custody_hold(row, resolved_data, result, open_runs, owed)
        except Exception:
            log.debug("What holds copy %s could not be read", path, exc_info=True)
            hold = "record_unreadable"
        if hold:
            return {**keep, "reason": hold}
    if not path.is_dir():
        return {"remove": True, "keep_branch": _branch_may_hold_commits(row, base, run=run), "reason": "checkout_missing"}
    if result.get("native_capture_pending"):
        return keep  # the task still owes a capture of this tree
    if row.get("retiring"):
        if cause := worktree_removal.plain_retry_refusal(row, path, resolved_data, run=run, index_control=index_control):
            return {**keep, "cause": cause}
        return {"remove": True, "keep_branch": row["retirement"]["keep_branch"], "reason": "retry_retirement", "retirement": row["retirement"]}
    try:
        work = keep["work"] = safe_checkout_work(path, run=run, index_control=index_control)  # also read by the discard offer
        if not work.get("tip"):
            return keep
        if retention_markers(path):
            return {**keep, "reason": "retained_process_environment"}
        kb = _branch_may_hold_commits(row, base, run=run)
        capture_failed = False
        if row.get("task_id"):
            try:
                source = current_workspace_manifest(resolved_data, row["task_id"], result)
                manifest = json.loads(source.read_text(encoding="utf-8"))
            except FileNotFoundError:
                manifest = {}
            capture_failed = "failed" in (str(result.get("artifact_status") or "").lower(), str(manifest.get("status") or "").lower())
        if any(is_nested_repository_entry(path, rel) for rel in work["ignored"]):
            return keep
        ignored = list(work["ignored"])
        has_commits = bool(not base or work["tip"] != base)
        unique_paths = [*work["tracked"], *work["untracked"]]
        if capture_failed and (unique_paths or has_commits):
            return keep  # the task's own capture failed: its non-ignored work or commits wait for the owner's discard
        if work.get("held_gitlinks"):
            return keep
        # One slot per copy made. A body that ignores a plain copy's ``retiring`` mark saves by path and branch alone, so
        # after a rollback to it a remnant it captures again never lands on this save.
        tag = "copy-" + hashlib.sha256(f"{path}:{row.get('branch') or ''}:{row.get('created_at')}".encode("utf-8", "replace")).hexdigest()[:12]
        retirement: Dict[str, Any] = {"source_tag": tag, "keep_branch": kb, "saved": {}}
        if prepare:  # before the capture: an index changed meanwhile fails a retry, never passes it
            with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):  # unmeasured holds only an interrupted removal
                retirement["subject"] = worktree_removal.candidate_subject(row, path, run=run)
        if not unique_paths and not ignored and not has_commits and not kb:
            return {"remove": True, "keep_branch": False, "reason": "no_unique_work", **({"retirement": retirement} if prepare else {})}
        for rel in unique_paths:
            try:
                st = (path / rel).lstat()  # the leaf itself: a link is captured as a link, wherever it points
            except FileNotFoundError:
                continue
            if not (stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode)):
                return keep
            if stat.S_ISREG(st.st_mode) and not os.access(path / rel, os.R_OK):
                return keep  # the capture cannot read it: the owner's discard names it
        if not prepare:
            return {"remove": True, "keep_branch": kb, "reason": "auto_capture_ready", "residual_ignored": ignored}
        c_base = "__root__" if (has_commits and not base) else (base if has_commits else "")
        capture = capture_workspace_to_container(
            resolved_data, str(row.get("task_id") or ""), path, work, ignored, source_tag=tag, commit_base=c_base,
            bundle_base=None if kb else row.get("target_head"),  # the branch goes: Git may collect the copy's own base
            saved=retirement["saved"])
        return {"remove": True, "keep_branch": kb, "reason": "auto_captured_residual", "capture": capture, "retirement": retirement}
    except Exception as exc:
        log.debug("Work of copy %s could not be auto-captured or verified", path, exc_info=True)
        if getattr(exc, "reason", "") == "unlistable_directory":  # the folder Git could not list is what holds it
            return {**keep, "cause": "unlistable_directory", "unlistable_directory": str(exc)}
        return keep


def _body_tag(row: Dict[str, Any]) -> str:
    return f"body-{str(row.get('candidate_id') or 'cand')[:12]}"


def capture_body_candidate_residual(data_dir: Any, row: Dict[str, Any]) -> bool:
    """Publish tracked changes, non-ignored untracked files and the ignored receipt to the task's container.
    The first removal owns this slot under its copy lock; a retiring copy must not replace it with remnants."""
    path = pathlib.Path(str(row.get("path") or ""))
    try:
        work = safe_checkout_work(path)
        if not work.get("tip"):
            return False
        capture_workspace_to_container(pathlib.Path(data_dir), str(row.get("task_id") or ""), path, work, list(work["ignored"]),
                                       source_tag=_body_tag(row))
        return True
    except Exception:
        log.warning("Body candidate %s residual not captured", row.get("path"), exc_info=True)
        return False


def record_body_candidate_ignored(data_dir: Any, row: Dict[str, Any], verdict: Dict[str, Any]) -> None:
    """Best effort: list the Git-ignored entries a removed body candidate takes with it (its pin holds its work)."""
    ignored = list(verdict.get("ignored") or ())
    if not ignored:
        return
    try:
        path = pathlib.Path(str(row["path"]))
        tag = _body_tag(row)
        tid, c_path = _container_target(pathlib.Path(data_dir), str(row.get("task_id") or ""), f"{path}:{tag}")
        _put_verified_bytes(pathlib.Path(data_dir), tid, f"{RESIDUAL_CATEGORY}/{tag}/residual_receipt.json", _ignored_receipt_bytes(path, ignored),
                            source_id=f"{tag}-receipt", c_path=c_path)
    except Exception:
        log.warning("Body candidate receipt of ignored entries not recorded for %s", row.get("path"), exc_info=True)


def plain_copy_branch(verdict: Dict[str, Any], row: Dict[str, Any], branch: str, *, root: pathlib.Path,
                      data_dir: Optional[Any], live: Any, reasons: Dict[str, str]) -> Optional[str]:
    """Branch policy for plain-copy retirement: runs under the copy's record lock. VERDICT receives what was judged
    (its ``retirement``); a refusal names itself in REASONS. A copy ``released`` before its term ends only on the same
    basis read again here (``_retire_worktree`` names any other answer ``changed``)."""
    from ouroboros import subagent_worktrees as sw, worktree_removal

    path = str(row.get("path") or "")
    if not sw._deletable(pathlib.Path(path), root):
        return branch
    if not sw._task_proven_over(str(row.get("task_id") or ""), data_dir, live):
        reasons[path] = "not_proven_over"
        return None
    if verdict.get("released") and worktree_removal.early_release(row, data_dir, live, recorded=True) != verdict["released"]:
        return None
    verdict.update(plain_copy_verdict(row, data_dir, prepare=True))
    if not verdict["remove"]:
        reasons[path] = verdict.get("cause") or verdict["reason"]
        return None
    return "" if verdict["keep_branch"] else branch


def _discard_refusal(row: Dict[str, Any], path: pathlib.Path, data_dir: Optional[Any], live: Any, root: pathlib.Path) -> str:
    from ouroboros import body_candidate, owner_keep, subagent_worktrees as sw, worktree_removal
    from ouroboros.delegate_custody_current import held_runs
    from ouroboros.task_results import load_task_result
    from ouroboros.test_environment import retention_markers

    task_id, data = str(row.get("task_id") or ""), sw._data_dir(data_dir)
    if row.get("kind") == sw._KIND_DELEGATED_EXEC:
        return "custody_held"
    if not path.is_dir() or not sw._deletable(path, root) or worktree_removal.unchanged(row):
        return "not_removable"
    if not sw._task_proven_over(task_id, data, live):
        return "not_proven_over"
    if owner_keep.is_kept(data, task_id):
        return owner_keep.OWNER_KEEP
    try:
        if hold := worktree_removal.custody_hold(row, data, load_task_result(data, task_id, strict=True) or {},
                                                 lambda root, _open: held_runs(root).values()):
            return hold
    except Exception:
        return "record_unreadable"
    if body_candidate._retained_scratch(row, classify=True, record_witness=False) or retention_markers(path):
        return "retained_process_environment"
    return ""


def discard_offer(row: Dict[str, Any], data_dir: Optional[Any], live: Any, root: pathlib.Path,
                  work: Optional[Dict[str, Any]] = None, walk: bool = True, *, run: Any = None,
                  index_control: Optional[IndexControl] = None) -> Dict[str, Any]:
    """Free-page discard offer for held copies (zero persistent task writes; matching ``storage_free_view`` keys). A
    folder in the inventory (a repository Git does not enter, a folder now standing where a tracked file was) is
    counted once, with all it holds: ``nested`` names it with those bytes once walked whole, None while not walked
    (WALK false: the listing names it, Count sizes it) or partly unreadable, and no path inside it is listed or counted
    again. A bare repository's own layout is refused. WORK is the copy's inventory its verdict just read
    (``plain_copy_verdict``); the discard itself reads it afresh, so a copy that changed since answers a different
    signature, and walks the folders again (``discard_unsaved_copy``)."""
    from ouroboros import worktree_removal
    from ouroboros.storage import size_paths
    from ouroboros.work_domain_commands import checkpoint

    path = pathlib.Path(str(row.get("path") or ""))
    if refusal := _discard_refusal(row, path, data_dir, live, root):
        return {"refusal": refusal}
    try:
        git = None
        if admin := worktree_removal.lost_link_admin(row, path):  # the entry must still name this folder, or it raises
            worktree_removal.checkout_identity(path, path, admin)
            git = {"git_dir": admin}
        work = work or safe_checkout_work(path, git, run=run, index_control=index_control)
        nested = [rel for rel in work["ignored"] if is_nested_repository_entry(path, rel)]
        if any(not (path / rel).is_dir() for rel in nested):
            return {"refusal": "nested_repository"}
        base = str(row.get("base_sha") or "")
        # One spelling per path, for what is shown and counted only (the signature reads the inventory as listed): a
        # repository standing where a tracked file was deleted is listed as both ``name`` and ``name/``.
        unsaved = {rel.rstrip("/") for rel in (
            *work["tracked"], *work["untracked"], *nested,
            *safe_staged_diverging_paths(path, git, run=run, index_control=index_control))}
        keep_branch = _branch_may_hold_commits(row, base, run=run)
        if not unsaved and base and work["tip"] == base and not row.get("retiring"):  # a held remnant has no other way out
            return {"refusal": "nothing_unsaved"}
        sizes: Dict[str, Optional[int]] = {}
        folders: Dict[str, Optional[int]] = {}
        # Sort with the separator: a folder immediately precedes its contents, even beside e.g. a.txt-beside. Two spellings
        # of one folder (a case-insensitive volume) are one loss: the same device and inode as a folder already counted
        # (never an inode of 0, which names nothing). The cursor moves to each spelling before that check, so the contents
        # under either spelling are neither listed nor counted.
        folder = None
        counted: set = set()
        for rel in sorted(unsaved, key=lambda name: name + '/'):
            if folder and rel.startswith(folder):
                continue
            try:
                seen_lstat = (path / rel).lstat()
            except OSError:
                seen_lstat = None
            if seen_lstat is not None and stat.S_ISDIR(seen_lstat.st_mode):  # whole: what it holds
                folder = rel + '/'
                identity = (seen_lstat.st_dev, seen_lstat.st_ino) if seen_lstat.st_ino else None
                if identity is not None:
                    if identity in counted:
                        continue
                    counted.add(identity)
                whole = size_paths([str(path / rel)], checkpoint=(
                    index_control.checkpoint if index_control else checkpoint))[0] if walk else {}
                folders[rel] = sizes[rel] = None if whole.get("unreadable") else whole.get("bytes")
            else:
                sizes[rel] = int(seen_lstat.st_size) if seen_lstat is not None else 0
        index = safe_index_path(path, git, run=run)
        sig = hashlib.sha256(json.dumps([work["tip"], _stat_of(path), _stat_of(index), [
            (rel, _stat_of(path / rel)) for rel in sorted({*work["tracked"], *work["untracked"], *work["ignored"]}, key=os.fsencode)
        ]], ensure_ascii=True).encode()).hexdigest()
    except Exception:
        log.debug("Discard of %s refused: work unreadable", path, exc_info=True)
        return {"refusal": "record_unreadable"}
    ranked = sorted(sizes.items(), key=lambda pair: (pair[1] is not None, -(pair[1] or 0), pair[0]))  # unknown first
    return {"refusal": "", "unsaved": ranked, "nested": folders,
            "unsaved_bytes": None if None in sizes.values() else sum(sizes.values()),  # type: ignore[arg-type]
            "keep_branch": keep_branch, "signature": sig}


def discard_unsaved_copy(
    preview: Dict[str, Any], signature: str, *, worktree_root: Optional[Any] = None,
    data_dir: Optional[Any] = None, live: Any, reasons: Optional[Dict[str, str]] = None,
    nested: Optional[Dict[str, Optional[int]]] = None,
) -> bool:
    """Explicit owner discard under the copy's record lock, of the copy the owner read: its SIGNATURE, and the bytes
    of each folder inside it walked again equal to NESTED (``discard_offer``), else ``changed``."""
    from ouroboros import subagent_worktrees as sw

    reasons = {} if reasons is None else reasons
    path, row = str(preview.get("path") or ""), dict(preview)
    root = sw._resolve_root(worktree_root, path)
    if sw._record_at(path, data_dir, op="discard_unsaved") != preview:
        reasons[path] = "changed"
        return False
    try:
        idle = live is not None and live(str(row.get("task_id") or "")) is False
    except Exception:
        idle = False
    if not idle:
        reasons[path] = "not_proven_over"
        return False

    def holds(match: Dict[str, Any], branch: str) -> Optional[str]:
        offer = discard_offer(match, data_dir, lambda _: False, root)
        refusal = offer["refusal"] or (  # a refused offer carries neither
            "" if offer["signature"] == signature and offer["nested"] == (nested or {}) else "changed")
        if refusal:
            reasons[path] = refusal
            return None
        return "" if offer["keep_branch"] else branch

    return bool(sw._retire_worktree(row, root, data_dir, str(row.get("branch") or ""), holds=holds, reasons=reasons))


_EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


def safe_seat_unanchored_count(area: pathlib.Path, tip: str, *, git: Optional[Mapping[str, Any]] = None) -> int:
    env = _capture_env(area, git)
    return int(_git(area, "rev-list", "--count", tip, "--not", "--branches", env=env).stdout.strip() or "0")


def safe_commit_header(area: pathlib.Path, tip: str, *, git: Optional[Mapping[str, Any]] = None) -> List[str]:
    return _git(
        area, "show", "-s", "--no-show-signature", "--format=%T%n%P%n%s", tip, env=_capture_env(area, git),
    ).stdout.decode("utf-8", "replace").splitlines()


def _seat_commit_base(
    area: pathlib.Path, work: Dict[str, Any], marker: Dict[str, Any],
) -> Optional[str]:
    source = marker.get("source") if isinstance(marker.get("source"), dict) else {}
    git_meta = marker.get("git") if isinstance(marker.get("git"), dict) else None
    if (area / ".git").is_symlink() and not (git_meta and git_meta.get("objects")):
        return None
    has_git = (area / ".git").exists() or (area / ".git").is_symlink() or bool(git_meta and git_meta.get("objects"))
    if not has_git:
        return ""
    parent, tip = str(source.get("parent") or ""), str(work.get("tip") or "")
    if not tip:
        return None
    if parent:
        return parent if tip != parent else ""
    try:
        unanchored = safe_seat_unanchored_count(area, tip, git=git_meta)
        if unanchored == 0:
            return ""
        if unanchored == 1 and source.get("kind") == "git_tree":
            hdr = safe_commit_header(area, tip, git=git_meta)
            if hdr == [_EMPTY_TREE, "", "ouroboros: empty base of a review seat"]:
                return ""
    except Exception:
        return None
    return "__root__" if source.get("kind") == "git_tree" else None


_COMPARED: set = set()  # the copies this process compared with their frozen tree (``_frozen_work``)


def _frozen_work(area: pathlib.Path, marker: Mapping[str, Any]) -> Dict[str, Any]:
    """``safe_checkout_work`` of a seat's copy that Git lost (``still_registered``: its project was deleted, or cloned
    again): no change, when the copy still is the tree its review froze, every file of it and none beside it but the two
    evidence folders, which are saved whole; else ``{}``. Git names a tree by its content, so the copy's own files answer
    without one object of that repository, if its marker says that Git wrote them ``unconverted``: an edit of a file in
    other words than the tree's can have the tree's very bytes, and the rule behind those words may be gone with the
    repository. A marker that does not say so, as none did before that fact, leaves the copy unread. The files are read by
    the tree's own attributes, for a checkout may write other line endings than the tree holds, but none converts more:
    where the tree asks for it, a rule beside it had lifted that. A lost rule can also have protected the line endings of
    a file that the rules left call text, and to these an edit of them is no change. So Git is asked again for the line
    ending rule of every path (``LINE_RULES``), and unless its answer is the checkout's, whose digest the marker keeps,
    the copy stays, changed or not. What Git does not record is no change, as in ``git
    diff``: an execute bit for the group alone, or the line endings of a ``text`` file, for ``core.eol`` went with the
    repository and nothing else tells which its checkout wrote. Git only warns about what it leaves out (a folder it
    cannot open, a repository inside, a name it refuses), so any word of its listing or its reading leaves the copy
    unproven, and it leaves out a ``.git`` that is no repository without a word, so a walk must find the same names. That
    reads the whole copy, so a process does it once, however it ends: neither the copy nor the tree moves any more, and a
    save that fails after it waits for the next start."""
    from ouroboros.delegate_named_evidence import EVIDENCE_DIRNAME, _evidence_entries
    from ouroboros.review_checking import _IGNORED_EVIDENCE_DIRS
    from ouroboros.review_copy_write import LINE_RULES
    from ouroboros.subagent_worktrees import payload_capture_git_env

    written = (marker.get("git") or {}).get("unconverted")
    if not written or str(area) in _COMPARED:
        return {}
    _COMPARED.add(str(area))
    folders = (EVIDENCE_DIRNAME, *_IGNORED_EVIDENCE_DIRS)

    def respelled(name):  # a disk that ignores case opens one folder by either name; inode 0 tells no two entries apart
        seen, exact = os.lstat(area / name), area / name.lower()
        return bool(seen.st_ino) and os.path.lexists(exact) and os.path.samestat(seen, os.lstat(exact))

    apart = tuple(f"{name}/" for name in os.listdir(area) if name in folders or name.lower() in folders and respelled(name))
    with payload_capture_git_env(area, borrow=False) as env:
        env.update({key: "0" for key in os.environ if key.startswith("GIT_TRACE")})  # its words are no warning
        rules = pathlib.Path(env["GIT_DIR"], "info", "attributes")  # it outranks the tree's own
        rules.parent.mkdir(exist_ok=True)
        rules.write_bytes(b"* !filter !ident !working-tree-encoding\n")
        _git(area, "read-tree", "--empty", env=env)
        read = listed = _git(area, "ls-files", "--others", "-z", *(f"--exclude=/{folder}" for folder in apart), env=env)
        if listed.stdout:  # with no name to send it would wait on the server's own input
            read = _git(area, "update-index", "--add", "--info-only", "-z", "--stdin", env=env, input_bytes=listed.stdout)
        ruled = _git(area, *LINE_RULES, env=env)
        tree = _git(area, "write-tree", "--missing-ok", env=env).stdout.decode("ascii", "replace").strip()
    if (listed.stderr or read.stderr or ruled.stderr or tree != (marker.get("source") or {}).get("tree")
            or hashlib.sha256(ruled.stdout).hexdigest() != written
            or not stat.S_ISREG(os.lstat(area / ".git").st_mode)):  # a reviewer made the copy a repository of its own
        return {}

    def spelled(names):  # one way: on macOS Git lists composed what the disk may keep decomposed
        return sorted(unicodedata.normalize("NFC", name) for name in names)

    there = (name for name, kind in _evidence_entries(area, area, work=False)  # it opens no file and enters no link
             if kind in ("file", "link") and name != ".git" and not name.startswith(apart))
    if spelled(there) != spelled(set(os.fsdecode(listed.stdout).split("\0")[:-1])):  # a name Git lists twice is two files
        return {}
    return {"tracked": [], "untracked": [], "ignored": [], "tip": tree}


def prepare_review_seat_release(
    data_root: pathlib.Path, task_id: str, area: pathlib.Path, home: pathlib.Path, *, marker: Optional[Dict[str, Any]] = None,
    receipt: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Auto-capture uncaptured diffs/commits/files, list the released Git-ignored entries and write a durable receipt.
    ``receipt``: the seat's own durable capture receipt; the residual capture saves every ordinary file it can read
    that the receipt's patch left out, skipping what it cannot take (a populated gitlink, a link's target, a special
    entry, either side of a file replaced by a folder, one whose private stage copy fails) and the installation settings
    the receipt names. For such a seat it is best effort: its callers release the copy whatever this returns, as
    before this capture existed, and a refusal of the whole capture (an ignored repository, commits over the size
    limit, a write the store refuses) can leave even ordinary sibling files unsaved.
    A seat without a receipt has this capture as its only one and keeps its copy when it refuses. It therefore also keeps
    the reviewer's evidence folder, as the seat's own capture does (``retain_named_evidence``: what it cannot take and
    installation settings are gaps the receipt names). The whole container save is read back (``saved_capture``) before
    its receipt is written in HOME: a generation of its own beside whatever an earlier attempt left there, which the
    marker names last. Where Git lost the copy (``still_registered``), only one nobody changed passes (``_frozen_work``):
    its folder of frozen inputs is kept beside the evidence, its commits are a named gap. An attempt that ends without a
    receipt leaves none, only rows its next try reuses: this save has one address per copy made, never that of a second
    capture (an older body, after a Restore, would capture a remnant there). A copy its removal left half way goes on that
    receipt. Run by terminal release and pruning, never by a live thread's next turn, which replaces its predecessor's
    copy directly."""
    from ouroboros.delegate_named_evidence import EVIDENCE_DIRNAME, INSTALLATION_SETTINGS_GAP, retain_named_evidence
    from ouroboros.review_checking import (
        _IGNORED_EVIDENCE_DIRS, CheckingAreaUnavailable, _capture_directory, still_registered,
    )
    from ouroboros.subagent_worktrees import _force_rmtree
    from ouroboros.utils import atomic_write_json

    if receipt is not None and receipt.get("auto_captured"):
        return {"ok": True, "receipt": receipt}
    generation: Optional[pathlib.Path] = None  # this attempt's own, until its receipt stands
    try:  # an I/O error, its first look at the copy included, refuses (a receipted seat's callers release anyway)
        if area.is_symlink():
            return {"ok": False, "reason": CAPTURE_UNPROVEN}
        if not area.is_dir():
            return {"ok": True, "receipt": receipt or {"status": "retained", "auto_captured": True, "cleanup_error": ""}}
        if marker is None:
            try:
                marker = json.loads((home / "checking.json").read_text(encoding="utf-8"))
            except FileNotFoundError:
                marker = {}
        git_meta = marker.get("git") if isinstance(marker.get("git"), dict) else None
        if (area / ".git").is_symlink() and not (git_meta and git_meta.get("objects")):
            return {"ok": False, "reason": CAPTURE_UNPROVEN}
        gone = bool(git_meta) and not still_registered(area, marker)
        work = safe_checkout_work(area, git_meta) if not gone else _frozen_work(area, marker) if receipt is None else {}
        if not work.get("tip"):
            return {"ok": False, "reason": CAPTURE_UNPROVEN}
        commit_base = "" if gone else _seat_commit_base(area, work, marker)
        if commit_base is None:
            return {"ok": False, "reason": "commits_unprotected"}
        if any(is_nested_repository_entry(area, rel) for rel in work["ignored"]):
            return {"ok": False, "reason": "nested_repository"}
        ignored = list(work["ignored"])
        gaps = [] if receipt is None else receipt.get("gaps") or ()
        if gone:  # what a reviewer committed was there, not in the copy
            gaps.append({"path": ".git", "reason": "repository_gone"})
        if receipt is None:
            evidence = _capture_directory(home, marker)
            if evidence.exists():  # an earlier attempt's files and summary stay as they are
                marker = {**marker, "capture_id": uuid.uuid4().hex}
                evidence = _capture_directory(home, marker)
            evidence.mkdir(parents=True)
            generation = evidence
            named = [row for folder in (EVIDENCE_DIRNAME, *(_IGNORED_EVIDENCE_DIRS if gone else ()))
                     for row in retain_named_evidence(area, evidence / "files", gaps, folder=folder)]
            if gone and any(row["path"].split("/", 1)[0] in _IGNORED_EVIDENCE_DIRS for row in gaps):
                return {"ok": False, "reason": CAPTURE_UNPROVEN}  # beside the frozen inputs lies what this cannot save
            ignored = [rel for rel in ignored if rel.split("/", 1)[0] != EVIDENCE_DIRNAME]
            prefix, slot = "sole-", f"{home.name}:{area}:{marker.get('created_at')}"
        else:
            cap_id = str(marker.get("capture_id") or "")
            prefix, slot = "seat-", f"seat:{home.name}:{area}:{cap_id}" if cap_id else f"seat:{home.name}:{area}"
        private = {str(row.get("path") or "") for row in gaps  # installation settings its receipt names are never copied
                   if isinstance(row, dict) and row.get("reason") == INSTALLATION_SETTINGS_GAP}
        work = {**work, **{key: [rel for rel in work[key] if rel not in private] for key in ("tracked", "untracked")}}
        capture: Optional[Dict[str, Any]] = None
        saved: Dict[str, List[Any]] = {}
        if work["tracked"] or work["untracked"] or ignored or commit_base:
            tag = prefix + hashlib.sha256(os.fsencode(slot)).hexdigest()[:12]
            capture = capture_workspace_to_container(
                pathlib.Path(data_root), task_id, area, work, ignored, source_tag=tag, commit_base=commit_base, git=git_meta,
                skip_untakeable=receipt is not None, saved=saved,
            )
        if receipt is not None:  # the seat's own receipt stands; the container's manifest names what joined it
            return {"ok": True, "receipt": receipt}
        if capture:
            saved_capture(pathlib.Path(data_root), {"task_id": task_id, "path": str(area)}, {"source_tag": tag, "saved": saved})
        receipt = {
            "status": "partial" if gaps else "retained", "auto_captured": True, "evidence_dir": str(evidence),
            "source": dict(marker.get("source") or {}), "gaps": gaps, "named_evidence": named,
            **({"residual_capture": capture} if capture else {}), "cleanup_error": "",
        }
        atomic_write_json(evidence / "summary.json", receipt)
        atomic_write_json(home / "checking.json", marker)
        generation = None
        return {"ok": True, "receipt": receipt}
    except ResidualCaptureRefused as exc:
        log.debug("Seat %s release preparation refused (%s)", home, exc.reason, exc_info=True)
        return {"ok": False, "reason": exc.reason}
    except (OSError, sqlite3.Error, subprocess.SubprocessError, ValueError, CheckingAreaUnavailable):
        log.debug("Seat %s release preparation refused", home, exc_info=True)
        return {"ok": False, "reason": CAPTURE_UNPROVEN}
    finally:
        if generation is not None:
            _force_rmtree(generation)
            with contextlib.suppress(OSError):
                home.rmdir()  # one a cleanup had removed, made here for this generation alone


def _is_transient_adopt_error(exc: BaseException) -> bool:
    from ouroboros import store
    from ouroboros.store import StoreBusy, StoreError
    from ouroboros.task_custody import CustodyBusy, PublicationClosed
    from ouroboros.task_source_store import ContainerLockBusy, SourceContainerBusy

    retry_errnos = {
        errno.ENOSPC,
        getattr(errno, "EDQUOT", errno.ENOSPC),
        errno.EAGAIN,
        errno.EBUSY,
        errno.EMFILE,
        errno.ENFILE,
        errno.ENOMEM,
        errno.EINTR,
    }
    sqlite_transient = ("database or disk is full", "disk is full", "database is locked", "database table is locked", "database schema is locked", "out of memory")
    cur: Optional[BaseException] = exc
    seen: set = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, (CustodyBusy, StoreBusy, PublicationClosed, ContainerLockBusy, SourceContainerBusy, BlockingIOError)):
            return True
        if isinstance(cur, OSError) and cur.errno in retry_errnos:
            return True
        if store.busy(cur):
            return True
        if isinstance(cur, (sqlite3.Error, StoreError)):
            code = getattr(cur, "sqlite_errorcode", None)  # Python 3.11+; 3.10 has only the message
            if code is not None and (int(code) & 0xFF) in {5, 6, 7, 13}:
                return True
            if any(pat in str(cur).lower() for pat in sqlite_transient):
                return True
        cur = cur.__cause__ or cur.__context__
    return False


def try_adopt_unadopted_drive(
    canonical: pathlib.Path, drive: pathlib.Path, task_id: str,
    *, stop: Any = None, budget: Optional[Dict[str, Any]] = None,
) -> str:
    """Bounded adopt-first recovery returning ``'adopted' | 'deferred' | 'failed'``. ``budget`` is the caller's
    allowance for one pass: at most ``limit`` adoptions begun (``attempts`` counts them), none later than its
    ``deadline``, which the first adoption begun sets, so what the pass did before it is not adoption time."""
    from ouroboros import headless
    from ouroboros.store import StoreBusy, StoreError
    from ouroboros.task_custody import CustodyBusy, PublicationClosed, _copied_back
    from ouroboros.task_results import cancellation_blocks_child_result, load_task_result
    from ouroboros.task_status import SETTLED_STATUSES

    if stop is not None and stop():
        return "deferred"
    state = budget if budget is not None else {"attempts": 0, "limit": 10}
    if state["attempts"] >= state["limit"]:
        return "deferred"
    deadline = float(state.setdefault("deadline", time.monotonic() + 30.0))
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return "deferred"
    state["attempts"] += 1
    bounded_stop = lambda: bool((stop is not None and stop()) or time.monotonic() >= deadline)  # noqa: E731
    try:
        headless.adopt_child_drive(canonical, drive, task_id, stop=bounded_stop, timeout_sec=remaining)
        if bounded_stop():
            return "deferred"
        now = load_task_result(canonical, task_id, strict=True) or {}
        if (
            not cancellation_blocks_child_result(now)
            and isinstance(now.get("child_ref_promotion"), dict)
            and str(now["child_ref_promotion"].get("status") or "") != "complete"
        ):
            rem2 = deadline - time.monotonic()
            if rem2 <= 0 or bounded_stop():
                return "deferred"
            headless.retry_child_task_refs(canonical, drive, task_id, stop=bounded_stop, timeout_sec=rem2)
            now = load_task_result(canonical, task_id, strict=True) or {}
        child_now = load_task_result(drive, task_id, strict=True) or {}
    except (CustodyBusy, StoreBusy, PublicationClosed, headless.LateResultRetentionFailed, OSError, StoreError, sqlite3.Error, ValueError) as exc:
        return "deferred" if _is_transient_adopt_error(exc) else "failed"
    if bounded_stop():
        return "deferred"
    if str(now.get("status") or "").lower() not in SETTLED_STATUSES:
        return "failed"
    if cancellation_blocks_child_result(now):
        return "adopted"
    if not _copied_back(drive, now):
        return "failed"
    if not str(child_now.get("result") or "").strip() or headless._child_result_adopted(drive, now):
        return "adopted"
    return "failed"
