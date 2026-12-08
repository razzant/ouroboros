"""Plain, isolated Git inspection of finished copies and commit/bundle capture for workspace residuals."""

from __future__ import annotations

import contextlib, hashlib, json, logging, os, pathlib, stat, subprocess, time
from typing import Any, Dict, List, Mapping, Optional, Tuple


log = logging.getLogger(__name__)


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


def _capture_env(area: pathlib.Path, git: Optional[Mapping[str, Any]] = None) -> Dict[str, str]:
    """Plain Git over a finished copy: no system or global config, no prompt, no optional lock, nothing fetched over
    the network (a partial clone's missing object holds the copy), no replace object. The repository is named
    explicitly (``GIT_DIR`` = the copy's ``.git``, a folder or a linked worktree's gitfile), so Git discovers nothing:
    another owner's copy is not refused and a copy whose ``.git`` is gone never reads an enclosing repository. A
    review seat whose marker records its Git directory reads that one (its reviewer may have replaced ``.git``)."""
    from ouroboros import subagent_worktrees as sw, work_domain

    env = {**sw.isolated_git_env(), "GIT_OPTIONAL_LOCKS": "0", "GIT_NO_LAZY_FETCH": "1", "GIT_NO_REPLACE_OBJECTS": "1",
           "LC_ALL": "C"}
    if not work_domain.is_work(area) or work_domain.is_work(area.parent):
        env["GIT_CEILING_DIRECTORIES"] = str(area.parent)
    git_dir = str(git["git_dir"]) if git and git.get("git_dir") else str(area / ".git")
    env.update(GIT_DIR=git_dir, GIT_WORK_TREE=str(area))
    return env


def _git(area: pathlib.Path, *args: str, env: Dict[str, str], check: bool = True,
         input_bytes: bytes = b"") -> subprocess.CompletedProcess:
    """``git -C <copy>`` with the command-line overrides of ``_SAFE_GIT_FLAGS`` (no hook, fsmonitor, textconv, external
    diff or signature runs; another owner's copy is not refused), in the copy's domain, bounded at 300 s."""
    from ouroboros import subagent_worktrees as sw, work_domain

    return sw._git_env(area, *_SAFE_GIT_FLAGS, *args, env=env, check=check, input_bytes=input_bytes,
                       run=lambda cmd, **kw: work_domain.run(cmd, timeout=300, **kw))


def _index_path(area: pathlib.Path, env: Dict[str, str]) -> pathlib.Path:
    located = pathlib.Path(os.fsdecode(_git(area, "rev-parse", "--git-path", "index", env=env).stdout.strip()))
    return located if located.is_absolute() else area / located


@contextlib.contextmanager
def _private_index(area: pathlib.Path, env: Dict[str, str]):
    """``env`` reading a private copy of the copy's index, its ``assume-unchanged`` and present ``skip-worktree``
    entries unhidden (``git_observation.unhide_live_entries``): an edit they hide is seen, and the copy's own index
    is never written. A copy without an index reads its HEAD tree."""
    from ouroboros import git_observation, work_domain

    real_index = _index_path(area, env)
    private = work_domain.private_dir(area, "obo-residual-index-")
    index_env = {**env, "GIT_INDEX_FILE": str(private / "index")}
    try:
        if work_domain.is_file(real_index):
            work_domain.copy_file(real_index, private / "index")  # with its time: see unhide_live_entries
        else:
            _git(area, "read-tree", "HEAD", env=index_env, check=False)  # an unborn HEAD leaves it empty
        git_observation.unhide_live_entries(
            lambda *args, stdin=b"": _git(area, *args, env=index_env, input_bytes=stdin).stdout,
            lambda rel: work_domain.lexists(area / rel),
        )
        yield index_env
    finally:
        work_domain.discard(private)


def find_changed_gitlinks(path: pathlib.Path, op_env: Dict[str, str]) -> List[str]:
    """Return tracked ``160000`` gitlink paths holding files, symlinks, special entries, or non-empty dirs."""
    ls_s = _git(path, "ls-files", "-s", "-z", env=op_env).stdout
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
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            found.append(rel)
            continue
        try:
            with os.scandir(sub) as entries:
                if next(entries, None) is not None:
                    found.append(rel)
        except OSError:
            found.append(rel)
    return found


def safe_checkout_work(path: pathlib.Path, git: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The one inventory of a finished copy (plain copy, body candidate, review seat): changed tracked paths,
    untracked and ignored files, its tip and the gitlinks holding content, read without host or copy hooks,
    fsmonitor or prompt. A directory Git could not list raises."""
    env = _capture_env(path, git)
    head = _git(path, "rev-parse", "--verify", "-q", "HEAD^{commit}", env=env, check=False)
    with _private_index(path, env) as op_env:
        listing_env = {**op_env, "LC_ALL": "C", "LANGUAGE": "C",
                       **{key: "0" for key in os.environ if key.startswith("GIT_TRACE")}}
        status_run = _git(path, "status", "--porcelain", "-z", "--untracked-files=all", "--no-renames",
                          "--ignore-submodules=all", env=listing_env)
        inv_run = _git(path, "ls-files", "--others", "--ignored", "--exclude-standard", "-z", env=listing_env)
        status, inv = status_run.stdout, inv_run.stdout
        held_gitlinks = find_changed_gitlinks(path, op_env)
    # Git exits zero for a directory it cannot open. Its diagnostic locale is pinned, so a partial inventory keeps
    # the copy while unrelated warnings do not.
    for listing in (status_run, inv_run):
        for line in (listing.stderr or b"").decode("utf-8", "replace").splitlines():
            if line.startswith("warning: could not open directory "):
                raise ResidualCaptureRefused("capture_unproven", f"the copy could not be fully listed: {line}")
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


def safe_staged_diverging_paths(path: pathlib.Path, git: Optional[Mapping[str, Any]] = None) -> List[str]:
    with _private_index(path, _capture_env(path, git)) as op_env:
        raw = _git(path, "status", "--porcelain", "-z", "--untracked-files=no", "--no-renames", "--ignore-submodules=all",
                   env=op_env).stdout
    return _parse_staged_diverging(path, raw)


def safe_index_path(path: pathlib.Path, git: Optional[Mapping[str, Any]] = None) -> pathlib.Path:
    return _index_path(path, _capture_env(path, git))


def safe_git_diffs(path: pathlib.Path, *, git: Optional[Mapping[str, Any]] = None) -> Tuple[bytes, bytes, bytes]:
    diff_flags = ("diff", "--binary", "--no-ext-diff", "--no-textconv", "--no-color", "--ignore-submodules=all")
    with _private_index(path, _capture_env(path, git)) as op_env:
        return (
            _git(path, *diff_flags, "HEAD", env=op_env).stdout,
            _git(path, *diff_flags, "--cached", "HEAD", env=op_env).stdout,
            _git(path, *diff_flags, env=op_env).stdout,
        )


def safe_has_diff(path: pathlib.Path, *, git: Optional[Mapping[str, Any]] = None) -> bool:
    flags = ("diff", "--quiet", "--no-ext-diff", "--no-textconv", "--ignore-submodules=all")
    with _private_index(path, _capture_env(path, git)) as op_env:
        return (
            _git(path, *flags, "HEAD", env=op_env, check=False).returncode != 0
            or _git(path, *flags, "--cached", "HEAD", env=op_env, check=False).returncode != 0
        )


def capture_git_commits(
    path: pathlib.Path, commit_base: str, tip: str, *, git: Optional[Mapping[str, Any]] = None,
) -> Tuple[bytes, bytes]:
    """Capture unpushed commit patches and (for merge/patchless ranges) a verified bundle."""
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
    merges = _git(path, "rev-list", "--merges", rev_spec, env=op_env).stdout.strip()
    bundle_bytes = b""
    if merges or not commits_bytes:
        if not tip:
            raise ResidualCaptureRefused("commits_unprotected", f"missing HEAD tip for bundle capture ({rev_spec})")
        is_anc = (
            commit_base != "__root__"
            and _git(path, "merge-base", "--is-ancestor", commit_base, "HEAD", env=op_env, check=False).returncode == 0
        )
        bundle_args = [f"^{commit_base}", "HEAD"] if is_anc else ["HEAD"]
        private = work_domain.private_dir(path, "obo-residual-bundle-")
        try:
            tmp_bundle = private / "commits.bundle"
            b_res = _git(path, "bundle", "create", str(tmp_bundle), *bundle_args, env=op_env, check=False)
            if b_res.returncode != 0:
                raise ResidualCaptureRefused("commits_unprotected", f"bundle create failed for {rev_spec}")
            _git(path, "bundle", "verify", str(tmp_bundle), env=op_env)
            heads = _git(path, "bundle", "list-heads", str(tmp_bundle), env=op_env).stdout.decode("utf-8", "replace")
            if not any(line.split() == [tip, "HEAD"] for line in heads.splitlines()):
                raise ResidualCaptureRefused("commits_unprotected", f"bundle missing expected HEAD tip {tip}")
            if work_domain.is_work(path):
                if work_domain.lstat(tmp_bundle).st_size > _MAX_COMMIT_CAPTURE_BYTES:
                    raise ResidualCaptureRefused("commits_unprotected", f"bundle exceeds size bound ({rev_spec})")
                bundle_bytes = work_domain.read_bytes(tmp_bundle, limit=_MAX_COMMIT_CAPTURE_BYTES + 1)
                if len(bundle_bytes) > _MAX_COMMIT_CAPTURE_BYTES:
                    raise ResidualCaptureRefused("commits_unprotected", f"bundle exceeds size bound ({rev_spec})")
            else:
                if tmp_bundle.stat().st_size > _MAX_COMMIT_CAPTURE_BYTES:
                    raise ResidualCaptureRefused("commits_unprotected", f"bundle exceeds size bound ({rev_spec})")
                bundle_bytes = tmp_bundle.read_bytes()
        except ResidualCaptureRefused:
            raise
        except Exception as exc:
            raise ResidualCaptureRefused("commits_unprotected", f"could not create verified bundle for {rev_spec}: {exc}") from exc
        finally:
            work_domain.discard(private)
        if not bundle_bytes:
            raise ResidualCaptureRefused("commits_unprotected", f"empty bundle for {rev_spec}")
    return commits_bytes, bundle_bytes


def is_initializing_worktree_lock(worktree: pathlib.Path, stderr: str = "") -> bool:
    """True only when a worktree's Git lock reason is strictly ``initializing``."""
    git_entry = pathlib.Path(worktree) / ".git"
    try:
        if git_entry.is_file() and not git_entry.is_symlink():
            first = git_entry.read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()
            if first.lower().startswith("gitdir:"):
                raw = first.split(":", 1)[1].strip()
                gd = pathlib.Path(raw)
                gd = gd if gd.is_absolute() else (pathlib.Path(worktree) / gd)
                locked = gd / "locked"
                if locked.is_file() and not locked.is_symlink():
                    return locked.read_text(encoding="utf-8", errors="replace").strip().lower() == "initializing"
    except (OSError, IndexError):
        pass
    return any(line.strip().lower() == "lock reason: initializing" for line in (stderr or "").splitlines())


def stamp_preflight_owner(container: pathlib.Path) -> None:
    """Record current PID and kernel birth on a top-level preflight container (if owned)."""
    from ouroboros.process_identity import process_kernel_birth
    from ouroboros.test_environment import PREFLIGHT_OWNER_MARKER
    from ouroboros.utils import atomic_write_json

    if container.name.startswith("obs-preflight-") and container.is_dir():
        atomic_write_json(container / PREFLIGHT_OWNER_MARKER, {"pid": os.getpid(), "birth": process_kernel_birth(os.getpid())})


def _repo_worktrees_registry(repo: pathlib.Path) -> Optional[pathlib.Path]:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            capture_output=True, text=True, timeout=15,
        )
        if res.returncode == 0 and res.stdout.strip():
            common = pathlib.Path(res.stdout.strip()).resolve(strict=False)
            return (common / "worktrees").resolve(strict=False)
    except (OSError, subprocess.SubprocessError):
        pass
    dot_git = pathlib.Path(repo) / ".git"
    if dot_git.is_dir() and not dot_git.is_symlink():
        return (dot_git.resolve(strict=False) / "worktrees").resolve(strict=False)
    return None


# Test scratch retained for a reaped runner failure stays this long after its owner died, for diagnosis.
_RETAINED_PREFLIGHT_MIN_AGE_SEC = 24 * 3600.0
_REAPED_RUNNER_FAILURES = ("git worktree removal failed:", "scratch release failed:")


def _reaped_runner_failure_text(markers: List[pathlib.Path]) -> str:
    """The retention text when every line of every marker is a reaped runner failure, else ``""`` (held)."""
    from ouroboros.test_environment import RETENTION_MARKER

    texts: List[str] = []
    for marker in markers:
        if marker.name != RETENTION_MARKER or marker.is_symlink():
            return ""  # a subtree that could not be walked
        try:
            text = marker.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return ""
        lines = [line for line in text.splitlines() if line.strip()]
        if not lines or not all(line.startswith(_REAPED_RUNNER_FAILURES) for line in lines):
            return ""
        texts.append(text.strip())
    return "\n".join(texts)


def sweep_abandoned_preflight_trees(repo: pathlib.Path, *, min_age_sec: float = 3600.0) -> int:
    """Remove abandoned ``obs-preflight-*`` temp dirs whose recorded owner process is proven gone. A tree the runner
    retained only for a reaped failure (worktree removal, scratch release) goes once it is a day old; any other
    retention (an unproven teardown, an explicit keep or diagnostic destination, incomplete evidence) holds it."""
    from ouroboros import maintenance_jobs
    from ouroboros.test_environment import (
        PREFLIGHT_OWNER_MARKER, SCRATCH_CONTAINER_MARKER, SCRATCH_WORKSPACE,
        default_temp_parent, retention_markers, session_scratch_parent,
    )
    from ouroboros.test_evidence import remove_scratch_tree

    now, uid, removed = time.time(), getattr(os, "getuid", lambda: None)(), 0
    repo_worktrees = _repo_worktrees_registry(pathlib.Path(repo))
    for parent in dict.fromkeys((default_temp_parent(), session_scratch_parent())):
        if not parent.is_dir():
            continue
        for entry in list(parent.iterdir()):
            if not entry.name.startswith("obs-preflight-") or not entry.is_dir() or entry.is_symlink():
                continue
            try:
                st = entry.lstat()
                if (uid is not None and st.st_uid != uid) or (now - st.st_mtime < min_age_sec):
                    continue
                if not (entry / SCRATCH_CONTAINER_MARKER).is_file():
                    continue
                owner_file = entry / PREFLIGHT_OWNER_MARKER
                if not owner_file.is_file() or owner_file.is_symlink():
                    continue
                owner = json.loads(owner_file.read_text(encoding="utf-8"))
                if maintenance_jobs.runner_alive({"runner": owner}) is not False:
                    continue
                retained = ""  # walked only once the owner is proven gone: a live or unrecorded tree costs no walk
                if markers := retention_markers(entry):
                    retained = _reaped_runner_failure_text(markers)
                    if not retained or now - st.st_mtime < _RETAINED_PREFLIGHT_MIN_AGE_SEC:
                        continue
                wt = entry / SCRATCH_WORKSPACE / "repo"
                if not (wt.exists() or wt.is_symlink()):
                    wt = entry / "repo"
                if wt.is_symlink():
                    continue
                if wt.exists():
                    git_entry = wt / ".git"
                    if os.path.lexists(git_entry):
                        if git_entry.is_symlink() or git_entry.is_dir() or repo_worktrees is None or not git_entry.is_file():
                            continue
                        first = git_entry.read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()
                        if not first.lower().startswith("gitdir:"):
                            continue
                        raw_gd = first.split(":", 1)[1].strip()
                        if not raw_gd:
                            continue
                        gd = pathlib.Path(raw_gd)
                        gd = (gd if gd.is_absolute() else (wt / gd)).resolve(strict=False)
                        if gd == repo_worktrees or not gd.is_relative_to(repo_worktrees):
                            continue
                        res = subprocess.run(["git", "worktree", "remove", "--force", str(wt)],
                                             cwd=str(repo), capture_output=True, text=True, timeout=15)
                        if res.returncode and is_initializing_worktree_lock(wt, res.stderr):
                            res = subprocess.run(["git", "worktree", "remove", "--force", "--force", str(wt)],
                                                 cwd=str(repo), capture_output=True, text=True, timeout=15)
                            if res.returncode:
                                subprocess.run(["git", "worktree", "unlock", str(wt)], cwd=str(repo), capture_output=True, text=True, timeout=15)
                                res = subprocess.run(["git", "worktree", "remove", "--force", "--force", str(wt)],
                                                     cwd=str(repo), capture_output=True, text=True, timeout=15)
                        if res.returncode and not ("is not a working tree" in (res.stderr or "").lower() and not gd.exists()):
                            continue
                if retained:
                    log.info("Sweeping dead-owner preflight tree %s retained for: %s", entry, retained)
                remove_scratch_tree(entry)
                if not entry.exists():
                    removed += 1
            except (OSError, IndexError, ValueError, subprocess.SubprocessError):
                continue
    return removed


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

    parts = _workspace_rel_parts(rel)
    try:
        with cf.confined_directory(root, parts[:-1]) as directory:
            st = _lstat_confined_leaf(directory, root, parts)
            if stat.S_ISDIR(st.st_mode):
                raise ResidualCaptureRefused("nested_repository", f"nested repository or directory cannot be captured: {rel}")
            if stat.S_ISLNK(st.st_mode):
                target_link = _readlink_confined_leaf(directory, root, parts)
                return {"type": "symlink", "target": target_link}
            if not stat.S_ISREG(st.st_mode):
                raise ResidualCaptureRefused("capture_unproven", f"special file cannot be captured: {rel}")
            fh, opened_st = directory.open(parts[-1])
            with fh:
                mode_bits = stat.S_IMODE(opened_st.st_mode)
                hasher, size = hashlib.sha256(), 0
                fd = os.open(stage_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                dst_open = os.fdopen(fd, "wb")
                try:
                    while block := fh.read(1 << 20):
                        hasher.update(block)
                        size += len(block)
                        dst_open.write(block)
                except Exception:
                    with contextlib.suppress(Exception):
                        dst_open.close()
                    with contextlib.suppress(OSError):
                        stage_path.unlink()
                    raise
                dst_open.close()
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
