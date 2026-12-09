"""Plain, isolated Git inspection of finished copies and commit/bundle capture for workspace residuals."""

from __future__ import annotations

import contextlib, hashlib, logging, os, pathlib, stat, subprocess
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


def capture_git_commits(
    path: pathlib.Path, commit_base: str, tip: str, *, git: Optional[Mapping[str, Any]] = None,
) -> Tuple[bytes, bytes]:
    """Capture unpushed commit patches and a verified bundle holding the tip (no ref may protect it)."""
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
