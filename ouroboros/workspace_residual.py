"""Workspace residual inspection, auto-capture, and rebuildable-cache release (Fork 2A).

Replaces the legacy copy-capture proof module. Read-only inspection writes zero
bytes (safe for ``storage_free`` previews). Proven-finished checkouts, body
candidates and review seats past retention auto-capture unique diffs, file
modes/types, and untracked non-ignored files into ``sources.sqlite`` (verified
by SHA-256 readback) and release structurally verified rebuildable caches with
disclosed residual receipts, while non-cache ignored residuals remain held.
"""

from __future__ import annotations

import contextlib, hashlib, json, logging, os, pathlib, stat, subprocess, tempfile, time, zipfile
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

CAPTURE_UNPROVEN = "capture_unproven"
NON_CACHE_IGNORED_REASON = "non_cache_ignored_residual"
RESIDUAL_CATEGORY = "workspace_residual"
_REGULAR, _EXECUTABLE, _SYMLINK = "100644", "100755", "120000"

STANDARD_CACHE_DIRS = frozenset({
    ".cache", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    ".tox", ".nox", ".uv-cache", ".parcel-cache", ".turbo",
})
_NODE_LOCKFILES = ("package.json", "package-lock.json", "pnpm-lock.yaml", "yarn.lock", "bun.lockb", "bun.lock")
_KEPT_UNHELD: Dict[str, tuple] = {}


class ResidualCaptureRefused(ValueError):
    """Typed refusal when workspace residuals cannot be safely represented in a container."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


def _stat_of(path: pathlib.Path) -> Optional[List[int]]:
    try:
        seen = path.lstat()
    except OSError:
        return None
    return [seen.st_mode, seen.st_size, seen.st_dev, seen.st_ino, seen.st_mtime_ns, seen.st_ctime_ns]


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


def _find_special_file(workspace_root: pathlib.Path, current: Optional[pathlib.Path] = None) -> Optional[str]:
    """Return relative path of any FIFO/socket/device or unreadable dir outside verified caches."""
    root = pathlib.Path(workspace_root)
    cur = root if current is None else current
    try:
        with os.scandir(cur) as listing:
            for entry in listing:
                name = entry.name
                if name == ".git":
                    continue
                ep = pathlib.Path(entry.path)
                rel = ep.relative_to(root).as_posix()
                try:
                    st = ep.lstat()
                except OSError:
                    return rel
                if stat.S_ISLNK(st.st_mode) or stat.S_ISREG(st.st_mode):
                    continue
                if stat.S_ISDIR(st.st_mode):
                    if is_rebuildable_cache_path(root, rel):
                        continue
                    if nested := _find_special_file(root, ep):
                        return nested
                    continue
                return rel
    except OSError:
        return "." if cur == root else cur.relative_to(root).as_posix()
    return None


def is_rebuildable_cache_path(workspace_root: pathlib.Path, rel_path: str) -> bool:
    """True only when ``rel_path`` sits inside a structurally verified rebuildable cache."""
    parts = pathlib.PurePosixPath(str(rel_path).lstrip("/")).parts
    if not parts:
        return False
    root = pathlib.Path(workspace_root)
    max_dir_idx = len(parts) if root.joinpath(*parts).is_dir() else len(parts) - 1
    for idx in range(max_dir_idx):
        name = parts[idx]
        candidate = root.joinpath(*parts[: idx + 1])
        if not candidate.is_dir():
            continue
        if name in STANDARD_CACHE_DIRS:
            return True
        if name in (".venv", "venv") and (candidate / "pyvenv.cfg").is_file():
            return True
        if name == "node_modules" and any((candidate.parent / lf).is_file() for lf in _NODE_LOCKFILES):
            return True
    return False


def classify_ignored_paths(workspace_root: pathlib.Path, rel_paths: List[str]) -> Tuple[List[str], List[str]]:
    """Split paths into ``(rebuildable_caches, non_cache_ignored)`` via structural markers."""
    caches, non_cache, root = [], [], pathlib.Path(workspace_root)
    for rel in sorted(set(rel_paths)):
        (caches if is_rebuildable_cache_path(root, rel) else non_cache).append(rel)
    return caches, non_cache


def _branch_may_hold_commits(row: Dict[str, Any], base: str) -> bool:
    from ouroboros import subagent_worktrees as sw

    branch = str(row.get("branch") or "")
    if not branch:
        return False
    repo = pathlib.Path(str(row.get("git_dir") or row.get("repo_dir") or "."))
    try:
        code = sw._git(repo, "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}", check=False).returncode
        if code:
            return code != 1
        return not base or sw._git(repo, "rev-list", "--count", f"refs/heads/{branch}", "--not", base).stdout.strip() != "0"
    except Exception:
        return True


def _keeps_commits(row: Dict[str, Any], tip: str, base: str) -> Optional[bool]:
    from ouroboros import subagent_worktrees as sw

    if base and tip == base:
        return _branch_may_hold_commits(row, base)
    branch = str(row.get("branch") or "")
    repo = pathlib.Path(str(row.get("git_dir") or row.get("repo_dir") or "."))
    try:
        held = bool(branch) and sw._git(repo, "merge-base", "--is-ancestor", tip, f"refs/heads/{branch}", check=False).returncode == 0
    except Exception:
        return None
    return True if held else None


def _task_stamp(row: Dict[str, Any], data_dir: Optional[Any]) -> Optional[Tuple[int, str]]:
    if not row.get("task_id"):
        return None
    try:
        from ouroboros.subagent_worktrees import _data_dir
        from ouroboros.task_store import signature

        return signature(_data_dir(data_dir), str(row["task_id"]))
    except Exception:
        return None


def _manifest(path: pathlib.Path, row: Dict[str, Any], base: str, data_dir: Optional[Any]) -> Tuple[Optional[Dict[str, Any]], pathlib.Path]:
    from ouroboros.headless import current_workspace_manifest
    from ouroboros.headless_status import ARTIFACT_STATUS_READY_WITH_CHANGES
    from ouroboros.subagent_worktrees import _data_dir
    from ouroboros.task_results import load_task_result

    root, tid = _data_dir(data_dir), str(row.get("task_id") or "")
    result = load_task_result(root, tid, strict=True) or {}
    try:
        source = current_workspace_manifest(root, tid, result)
        artifacts = source.parent
        if result.get("native_capture_pending") or str(result.get("artifact_status") or "").lower() == "failed":
            return None, artifacts
        doc = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, pathlib.Path(root)
    if (
        doc.get("status") != ARTIFACT_STATUS_READY_WITH_CHANGES
        or doc.get("errors")
        or pathlib.Path(str(doc.get("workspace_root") or "")).resolve(strict=False) != path.resolve(strict=False)
        or doc.get("base_head") != base
        or doc.get("current_head") != base
    ):
        return None, artifacts
    return doc, artifacts


def _file_result_holds(path: pathlib.Path, change: Dict[str, Any]) -> bool:
    from ouroboros.workspace_file_outputs import _matches, _path, _side

    after = change["after"]
    if not _matches(_side(_path(path, change["path"])), after, exact_mode=True):
        return False
    if not after or after["kind"] != "file":
        return True
    digest = hashlib.sha256()
    with zipfile.ZipFile(change["archive_path"]) as archive, archive.open(change["member"]) as member:
        for chunk in iter(lambda: member.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == after["sha256"]


def _index_entries(raw: bytes) -> Dict[str, Tuple[str, str]]:
    entries: Dict[str, Tuple[str, str]] = {}
    for chunk in raw.split(b"\0"):
        if chunk:
            head, _, rel = chunk.partition(b"\t")
            mode, oid, _ = head.decode().split()
            entries[rel.decode("utf-8", "surrogateescape")] = (mode, oid)
    return entries


def _quoted(rel: str) -> bytes:
    raw = os.fsencode(rel).replace(b"\\", b"\\\\").replace(b'"', b'\\"').replace(b"\n", b"\\n")
    return b'"' + raw + b'"'


def _paths_differing(path: pathlib.Path, unique: List[str], saved: Dict[str, Tuple[str, str]], env: Dict[str, str]) -> List[str]:
    from ouroboros import subagent_worktrees as sw

    differing, regular = [], []
    for rel in unique:
        target, entry = path / rel, saved.get(rel)
        try:
            info = target.lstat()
        except FileNotFoundError:
            if entry is not None:
                differing.append(rel)
            continue
        if entry is None:
            differing.append(rel)
        elif stat.S_ISLNK(info.st_mode):
            link_oid = sw._git_env(path, "hash-object", "--no-filters", "--stdin", env=env,
                                    input_bytes=os.fsencode(os.readlink(target))).stdout.decode().strip()
            if entry != (_SYMLINK, link_oid):
                differing.append(rel)
        elif not stat.S_ISREG(info.st_mode) or entry[0] != (_EXECUTABLE if info.st_mode & stat.S_IXUSR else _REGULAR):
            differing.append(rel)
        else:
            regular.append(rel)
    if not regular:
        return differing
    hashed = sw._git_env(path, "hash-object", "--no-filters", "--stdin-paths", env=env,
                         input_bytes=b"".join(_quoted(rel) + b"\n" for rel in regular)).stdout.decode().split()
    if len(hashed) != len(regular):
        raise ValueError("git hashed another number of files than it was given")
    return [*differing, *(rel for rel, oid in zip(regular, hashed) if oid != saved[rel][1])]


def _unsaved_paths(path: pathlib.Path, row: Dict[str, Any], unique: List[str], base: str, data_dir: Optional[Any]) -> List[str]:
    try:
        return _unsaved_paths_inner(path, row, unique, base, data_dir)
    except Exception:
        log.debug("Capture of copy %s could not be read", path, exc_info=True)
        return list(unique)


def _unsaved_paths_inner(path: pathlib.Path, row: Dict[str, Any], unique: List[str], base: str, data_dir: Optional[Any]) -> List[str]:
    from ouroboros import subagent_worktrees as sw
    from ouroboros.artifacts import stream_artifact_file
    from ouroboros.workspace_file_outputs import file_output_changes

    manifest, artifacts = _manifest(path, row, base, data_dir)
    if manifest is None:
        return list(unique)
    changes = {change["path"]: change for change in file_output_changes(manifest, artifacts)}
    differing = [rel for rel in unique if rel in changes and not _file_result_holds(path, changes[rel])]
    remaining = [rel for rel in unique if rel not in changes]
    if not remaining:
        return differing
    patch: Optional[pathlib.Path] = None
    if manifest.get("patch_size"):
        patch = artifacts / str(manifest.get("patch_name") or "workspace.patch")
        measured = stream_artifact_file(patch)
        if (measured["sha256"], measured["size"]) != (manifest.get("sha256"), manifest.get("patch_size")):
            return [*differing, *remaining]
    common = sw._git(path, "rev-parse", "--path-format=absolute", "--git-common-dir").stdout.strip()
    with tempfile.TemporaryDirectory(prefix="ob-copy-proof-") as scratch:
        env = {**sw._git_env_index(pathlib.Path(scratch) / "index"), "GIT_OPTIONAL_LOCKS": "0",
               "GIT_OBJECT_DIRECTORY": str(pathlib.Path(scratch) / "objects"),
               "GIT_ALTERNATE_OBJECT_DIRECTORIES": str(pathlib.Path(common) / "objects")}
        (pathlib.Path(scratch) / "objects").mkdir()
        sw._git_env(path, "read-tree", base, env=env)
        if patch is not None:
            sw._git_env(path, "apply", "--cached", "--whitespace=nowarn", str(patch), env=env)
        saved = _index_entries(sw._git_env(path, "ls-files", "-s", "-z", env=env).stdout)
        return [*differing, *_paths_differing(path, remaining, saved, env)]


def _captured_readonly_holds(path: pathlib.Path, row: Dict[str, Any], unique: List[str], base: str, data_dir: Optional[Any]) -> bool:
    """Zero-write check for ``prepare=False`` previews without creating temp dirs or git indexes."""
    try:
        from ouroboros.workspace_file_outputs import file_output_changes

        manifest, artifacts = _manifest(path, row, base, data_dir)
        if manifest is None or manifest.get("patch_size"):
            return False
        changes = {change["path"]: change for change in file_output_changes(manifest, artifacts)}
        return all(rel in changes and _file_result_holds(path, changes[rel]) for rel in unique)
    except Exception:
        return False


def _confined_workspace_path(root: pathlib.Path, rel: str) -> pathlib.Path:
    pure = pathlib.PurePosixPath(str(rel))
    if not str(rel) or pure.is_absolute() or ".." in pure.parts:
        raise ResidualCaptureRefused(CAPTURE_UNPROVEN, f"unconfined workspace relative path: {rel!r}")
    root_res = root.resolve(strict=False)
    candidate = root.joinpath(*pure.parts)
    target = candidate.resolve(strict=False)
    try:
        target.relative_to(root_res)
    except ValueError as exc:
        raise ResidualCaptureRefused(CAPTURE_UNPROVEN, f"path escapes workspace: {rel!r}") from exc
    return candidate


def _work_fingerprint(path: pathlib.Path, work: Dict[str, Any]) -> str:
    from ouroboros import subagent_worktrees as sw

    digest = hashlib.sha256()
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    digest.update(sw._git_env(path, "ls-files", "-s", "-z", env=env).stdout)
    digest.update(str(work.get("tip") or "").encode("utf-8"))
    for rel in sorted(set(work.get("tracked") or []) | set(work.get("untracked") or [])):
        target = _confined_workspace_path(path, rel)
        digest.update(rel.encode("utf-8", "surrogateescape") + b"\0")
        try:
            st = target.lstat()
            if stat.S_ISLNK(st.st_mode):
                digest.update(b"L" + os.fsencode(os.readlink(target)))
            elif stat.S_ISREG(st.st_mode):
                digest.update(f"F:{st.st_mode}:{st.st_size}:{st.st_mtime_ns}".encode("ascii"))
                with open(target, "rb") as stream:
                    while block := stream.read(1 << 20):
                        digest.update(block)
            elif stat.S_ISDIR(st.st_mode):
                digest.update(b"D")
            else:
                digest.update(b"X")
        except OSError:
            digest.update(b"M")
    return digest.hexdigest()


def _container_target(root: pathlib.Path, task_id: str, fallback_key: str) -> Tuple[str, Optional[pathlib.Path]]:
    tid = str(task_id or "").strip()
    if tid:
        return tid, None
    key = hashlib.sha256(fallback_key.encode("utf-8", "replace")).hexdigest()[:16]
    return f"residual-{key}", pathlib.Path(root) / "task_results" / "artifacts" / f"residual-{key}" / "source_handles" / "sources.sqlite"


def _put_verified_bytes(
    data_root: pathlib.Path, tid: str, rel_path: str, payload: bytes, *, source_id: str,
    c_path: Optional[pathlib.Path], totals: List[int],
) -> None:
    from ouroboros import task_source_store as tss

    res = tss.put_source(
        data_root, tid, rel_path, payload, category=RESIDUAL_CATEGORY,
        source_id=source_id, container_path=c_path, record_amp=False,
    )
    if not tss.verify_source_sha256(data_root, tid, rel_path, res["sha256"], res["size"], container_path=c_path):
        raise ValueError(f"residual readback verification failed: {rel_path}")
    totals[0] += int(res["size"])
    totals[1] += int(res["stored_delta"])
    totals[2] += 1


def _put_verified_file(
    data_root: pathlib.Path, tid: str, rel_path: str, file_path: pathlib.Path, *, source_id: str,
    c_path: Optional[pathlib.Path], totals: List[int],
) -> Tuple[str, int]:
    from ouroboros import task_source_store as tss

    res = tss.put_source_file(
        data_root, tid, rel_path, file_path, category=RESIDUAL_CATEGORY,
        source_id=source_id, container_path=c_path, record_amp=False,
    )
    if not tss.verify_source_sha256(data_root, tid, rel_path, res["sha256"], res["size"], container_path=c_path):
        raise ValueError(f"residual blob readback verification failed: {rel_path}")
    totals[0] += int(res["size"])
    totals[1] += int(res["stored_delta"])
    totals[2] += 1
    return str(res["sha256"]), int(res["size"])


def capture_workspace_to_container(
    data_root: pathlib.Path, task_id: str, path: pathlib.Path, work: Dict[str, Any], caches: List[str],
    *, source_tag: str, record_receipt: bool = True, commit_base: str = "",
) -> Dict[str, Any]:
    """Persist diffs, staged/working deltas, files, commits, and cache receipt into ``sources.sqlite``."""
    from ouroboros import body_candidate, subagent_worktrees as sw, task_source_store as tss

    if path.is_symlink() or not path.is_dir():
        raise ResidualCaptureRefused(CAPTURE_UNPROVEN, f"workspace missing or symlink: {path}")
    tid, c_path = _container_target(data_root, task_id, f"{path}:{source_tag}")
    exp_untracked = work.get("_expected_untracked") if "_expected_untracked" in work else work.get("untracked")
    fp_work = {**work, "untracked": exp_untracked or ()}
    before_fp = _work_fingerprint(path, fp_work)
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    patch_bytes = sw._git_env(path, "diff", "--binary", "--no-ext-diff", "--no-textconv", "--no-color", "HEAD", env=env).stdout
    staged_bytes = sw._git_env(path, "diff", "--cached", "--binary", "--no-ext-diff", "--no-textconv", "--no-color", "HEAD", env=env).stdout
    working_bytes = sw._git_env(path, "diff", "--binary", "--no-ext-diff", "--no-textconv", "--no-color", env=env).stdout
    commits_bytes = b""
    if commit_base == "__root__":
        commits_bytes = sw._git_env(path, "format-patch", "--stdout", "--binary", "--root", "HEAD", env=env).stdout
    elif commit_base:
        commits_bytes = sw._git_env(path, "format-patch", "--stdout", "--binary", f"{commit_base}..HEAD", env=env).stdout

    all_paths = sorted(set(work.get("tracked") or []) | set(work.get("untracked") or []))
    if special := _find_special_file(path):
        raise ResidualCaptureRefused(CAPTURE_UNPROVEN, f"special file cannot be captured: {special}")
    for rel in all_paths:
        target = _confined_workspace_path(path, rel)
        try:
            st = target.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISDIR(st.st_mode):
            raise ResidualCaptureRefused("nested_repository", f"nested repository or directory cannot be captured: {rel}")
        if not (stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode)):
            raise ResidualCaptureRefused(CAPTURE_UNPROVEN, f"special file cannot be captured: {rel}")

    totals = [0, 0, 0]
    for patch_name, raw_patch in (("tracked.patch", patch_bytes), ("staged.patch", staged_bytes), ("working.patch", working_bytes), ("commits.patch", commits_bytes)):
        if raw_patch:
            _put_verified_bytes(data_root, tid, f"{RESIDUAL_CATEGORY}/{source_tag}/{patch_name}", raw_patch, source_id=f"{source_tag}-{patch_name}", c_path=c_path, totals=totals)
    entries: Dict[str, Dict[str, Any]] = {}
    for rel in all_paths:
        target = _confined_workspace_path(path, rel)
        try:
            st = target.lstat()
        except FileNotFoundError:
            entries[rel] = {"type": "missing"}
            continue
        if stat.S_ISLNK(st.st_mode):
            entries[rel] = {"type": "symlink", "target": os.readlink(target)}
        elif stat.S_ISREG(st.st_mode):
            blob_rel = f"{RESIDUAL_CATEGORY}/{source_tag}/blobs/{hashlib.sha256(rel.encode('utf-8', 'replace')).hexdigest()[:12]}-{pathlib.PurePosixPath(rel).name}"
            sha, fsize = _put_verified_file(data_root, tid, blob_rel, target, source_id=rel[:160], c_path=c_path, totals=totals)
            entries[rel] = {"type": "file", "mode": stat.S_IMODE(st.st_mode), "size": fsize, "sha256": sha, "blob": blob_rel}
        else:
            raise ResidualCaptureRefused(CAPTURE_UNPROVEN, f"unsupported file type during capture: {rel}")

    m_bytes = (json.dumps({"schema": 1, "source_tag": source_tag, "path": str(path), "tip": work.get("tip"),
                           "commit_base": commit_base, "files": entries}, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    m_rel = f"{RESIDUAL_CATEGORY}/{source_tag}/manifest.json"
    _put_verified_bytes(data_root, tid, m_rel, m_bytes, source_id=f"{source_tag}-manifest", c_path=c_path, totals=totals)

    receipt_rel = ""
    if record_receipt and caches:
        receipt = {"schema": 1, "policy": "fork_2a_rebuildable_caches", "path": str(path),
                   "released_caches": [{"path": rel, "size": (path / rel).lstat().st_size if (path / rel).is_file() else 0} for rel in caches]}
        r_bytes = (json.dumps(receipt, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        receipt_rel = f"{RESIDUAL_CATEGORY}/{source_tag}/residual_receipt.json"
        _put_verified_bytes(data_root, tid, receipt_rel, r_bytes, source_id=f"{source_tag}-receipt", c_path=c_path, totals=totals)

    if totals[2]:
        with contextlib.suppress(OSError, ValueError):
            tss.record_write_amp(data_root, logical_bytes=totals[0], stored_bytes=totals[1],
                                 category=RESIDUAL_CATEGORY, writes=totals[2])

    after_work = body_candidate.checkout_work(path)
    if (
        (set(after_work["tracked"]), set(after_work["untracked"]), set(after_work["ignored"]), after_work["tip"])
        != (set(work.get("tracked") or []), set(exp_untracked or []), set(work.get("ignored") or []), work.get("tip"))
        or _work_fingerprint(path, after_work) != before_fp
    ):
        raise ValueError("workspace modified during auto-capture")
    return {"manifest": m_rel, "receipt": receipt_rel, "captured_count": len(entries), "released_caches": len(caches)}


def _staged_diverging_paths(path: pathlib.Path) -> List[str]:
    from ouroboros import subagent_worktrees as sw

    raw = sw._git_env(path, "status", "--porcelain", "-z", "--untracked-files=no", "--no-renames", env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"}).stdout
    return [c[3:].decode("utf-8", "surrogateescape") for c in raw.split(b"\0") if len(c) > 3 and c[0:1] not in (b" ", b"?") and c[1:2] != b" "]


def plain_copy_verdict(row: Dict[str, Any], data_dir: Optional[Any] = None, *, prepare: bool = False) -> Dict[str, Any]:
    """Judge plain copy cleanup/auto-capture; ``prepare=False`` writes 0 bytes (safe for previews)."""
    from ouroboros.body_candidate import checkout_work
    from ouroboros.owner_keep import OWNER_KEEP
    from ouroboros.subagent_worktrees import _data_dir
    from ouroboros.task_results import load_task_result

    path, base = pathlib.Path(str(row.get("path") or "")), str(row.get("base_sha") or "")
    _KEPT_UNHELD.pop(str(path), None)
    if not path.is_dir():
        return {"remove": True, "keep_branch": _branch_may_hold_commits(row, base), "reason": "checkout_missing"}
    keep = {"remove": False, "keep_branch": True, "reason": CAPTURE_UNPROVEN}
    try:
        stamp = _task_stamp(row, data_dir)
        work = checkout_work(path)
        if not work.get("tip"):
            return keep
        kb = _keeps_commits(row, work["tip"], base)
        if kb is None:
            return {"remove": False, "keep_branch": True, "reason": "commits_unprotected"}
        resolved_data = _data_dir(data_dir)
        result: Dict[str, Any] = {}
        if row.get("task_id"):
            result = load_task_result(resolved_data, row["task_id"], strict=True) or {}
            if result.get("native_capture_pending") or str(result.get("artifact_status") or "").lower() == "failed":
                return keep
            manifest_doc, artifacts = _manifest(path, row, base, data_dir)
            if manifest_doc is None:
                mp = artifacts / "workspace_patch.json"
                if mp.is_file() and str(json.loads(mp.read_text(encoding="utf-8")).get("status") or "").lower() == "failed":
                    return keep
        caches, non_cache = classify_ignored_paths(path, work["ignored"])
        if non_cache:
            if stamp is not None and (fact := _stat_of(path / non_cache[0])) is not None and not isinstance(result.get(OWNER_KEEP), dict):
                _KEPT_UNHELD[str(path)] = (os.getpid(), str(row.get("task_id") or ""), non_cache[0], stamp, fact)
            return {**keep, "residual_class": NON_CACHE_IGNORED_REASON, "non_cache_ignored": non_cache}

        has_commits = bool(not base or work["tip"] != base)
        unique_paths = [*work["tracked"], *work["untracked"]]
        if _find_special_file(path):
            return {**keep, "residual_class": CAPTURE_UNPROVEN}
        if not unique_paths and not caches and not has_commits and not kb:
            return {"remove": True, "keep_branch": False, "reason": "no_unique_work"}
        for rel in unique_paths:
            try:
                st = _confined_workspace_path(path, rel).lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISDIR(st.st_mode):
                return {**keep, "residual_class": "nested_repository"}
            if not (stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode)):
                return {**keep, "residual_class": CAPTURE_UNPROVEN}
        staged_div = _staged_diverging_paths(path)
        if not prepare:
            if not has_commits and unique_paths and not caches and base and not staged_div and _captured_readonly_holds(path, row, unique_paths, base, data_dir):
                return {"remove": True, "keep_branch": kb, "reason": "capture_holds"}
            return {"remove": True, "keep_branch": kb, "reason": "auto_capture_ready" if unique_paths or caches else "commits_only", "residual_caches": caches}
        if not has_commits and unique_paths and not caches and base and not staged_div and not _unsaved_paths(path, row, unique_paths, base, data_dir):
            return {"remove": True, "keep_branch": kb, "reason": "capture_holds"}
        tag = hashlib.sha256(f"{path}:{row.get('branch') or ''}".encode("utf-8", "replace")).hexdigest()[:12]
        c_base = "__root__" if (has_commits and not base) else (base if has_commits else "")
        capture = capture_workspace_to_container(resolved_data, str(row.get("task_id") or ""), path, work, caches, source_tag=f"copy-{tag}", commit_base=c_base)
        return {"remove": True, "keep_branch": kb, "reason": "auto_captured_residual", "capture": capture}
    except ResidualCaptureRefused as exc:
        return {**keep, "residual_class": exc.reason}
    except Exception:
        log.debug("Work of copy %s could not be auto-captured or verified", path, exc_info=True)
        return keep


def finalize_body_candidate_capture(data_dir: Any, row: Dict[str, Any], verdict: Dict[str, Any], now: Dict[str, Any]) -> bool:
    """Persist unique work & disclosed cache receipts for a removing body-candidate verdict; fail closed."""
    from ouroboros import body_candidate

    tracked = list(now.get("tracked") or ())
    loose = list(now.get("loose") or ())
    caches = list(verdict.get("caches") or ())
    try:
        path = pathlib.Path(str(row["path"]))
        if not path.is_dir():
            return not (tracked or loose or caches)
        raw = body_candidate.checkout_work(path)
        excluded = list(now.get("excluded") or ())
        if (
            raw.get("tip") != now.get("tip")
            or set(raw.get("tracked") or ()) != set(tracked)
            or (set(raw.get("untracked") or ()) | set(raw.get("ignored") or ())) != (set(loose) | set(excluded))
            or not (set(caches) <= (set(raw.get("untracked") or ()) | set(raw.get("ignored") or ())))
        ):
            return False
        if not (tracked or loose or caches):
            return True
        capture_workspace_to_container(
            pathlib.Path(data_dir), str(row.get("task_id") or ""), path,
            {"tip": raw.get("tip"), "tracked": tracked, "untracked": loose, "ignored": list(raw.get("ignored") or ()),
             "_expected_untracked": list(raw.get("untracked") or ())},
            caches, source_tag=f"body-{str(row.get('candidate_id') or 'cand')[:12]}",
        )
        return True
    except Exception:
        log.debug("Body candidate container capture failed for %s", row.get("path"), exc_info=True)
        return False


def kept_as_before(row: Dict[str, Any], data_dir: Optional[Any] = None) -> bool:
    """In-process cached hold verification for non-cache ignored paths."""
    path = str(pathlib.Path(str(row.get("path") or "")))
    seen = _KEPT_UNHELD.get(path)
    stamp = _task_stamp(row, data_dir) if seen is not None else None
    if stamp is None:
        return False
    try:
        same = seen[:2] == (os.getpid(), str(row.get("task_id") or "")) and stamp == seen[3] and _stat_of(pathlib.Path(path) / seen[2]) == seen[4]
    except OSError:
        same = False
    if not same:
        _KEPT_UNHELD.pop(path, None)
    return same


def forget_kept(path: Any) -> None:
    _KEPT_UNHELD.pop(str(pathlib.Path(str(path or ""))), None)


def plain_copy_branch(row: Dict[str, Any], branch: str, *, root: pathlib.Path, data_dir: Optional[Any], live: Any) -> Optional[str]:
    """Branch policy for plain-copy retirement: runs under the copy's record lock."""
    from ouroboros import subagent_worktrees as sw

    if not sw._deletable(pathlib.Path(str(row.get("path") or "")), root):
        return branch
    if not sw._task_proven_over(str(row.get("task_id") or ""), data_dir, live):
        return None
    verdict = plain_copy_verdict(row, data_dir, prepare=True)
    if not verdict.get("remove"):
        return None
    return "" if verdict.get("keep_branch") else branch


def _discard_refusal(row: Dict[str, Any], path: pathlib.Path, data_dir: Optional[Any], live: Any, root: pathlib.Path) -> str:
    from ouroboros import body_candidate, owner_keep, owner_pause, subagent_worktrees as sw, worktree_removal
    from ouroboros.delegate_custody import custody_log_unreadable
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
        doc = load_task_result(data, task_id, strict=True) or {}
        tree = {task_id, str(doc.get("root_task_id") or (doc.get("metadata") or {}).get("root_task_id") or task_id)}
        if any(owner_pause.fence_closed(owner_pause.read_fence(data, m)) for m in tree):
            return "owner_paused"
        if custody_log_unreadable(data):
            return "record_unreadable"
        for run in held_runs(data).values():
            places = [str(getattr(run, name, "") or "") for name in ("execution_root", "target_root")]
            if task_id in (run.task_id, getattr(run, "snapshot_task_id", "")) or any(
                    place and sw._is_within(pathlib.Path(place), path) for place in places):
                return "custody_held"
    except Exception:
        return "record_unreadable"
    if body_candidate._retained_scratch(row, classify=True, record_witness=False) or retention_markers(path):
        return "retained_process_environment"
    return ""


def _unsaved_paths_readonly(path: pathlib.Path, row: Dict[str, Any], unique: List[str], base: str, data_dir: Optional[Any]) -> List[str]:
    """Zero-write preview helper for ``discard_offer`` (never creates temp dirs or Git indexes)."""
    from ouroboros import task_source_views as tsv
    from ouroboros.artifacts import stream_artifact_file
    from ouroboros.workspace_file_outputs import file_output_changes

    manifest, artifacts = _manifest(path, row, base, data_dir)
    if manifest is None:
        return list(unique)
    changes = {change["path"]: change for change in file_output_changes(manifest, artifacts)}
    differing = [rel for rel in unique if rel in changes and not _file_result_holds(path, changes[rel])]
    remaining = [rel for rel in unique if rel not in changes]
    if not remaining:
        return differing
    if manifest.get("patch_size"):
        try:
            patch = artifacts / str(manifest.get("patch_name") or "workspace.patch")
            measured = stream_artifact_file(patch)
            if (measured["sha256"], measured["size"]) == (manifest.get("sha256"), manifest.get("patch_size")):
                return [*differing, *tsv.readonly_patch_unsaved(path, remaining, base, patch)]
        except Exception:
            pass
    return [*differing, *remaining]


def discard_offer(row: Dict[str, Any], data_dir: Optional[Any], live: Any, root: pathlib.Path) -> Dict[str, Any]:
    """Read-only Free-page discard offer for held copies (matching ``storage_free_view`` keys)."""
    from ouroboros import body_candidate, subagent_worktrees as sw

    path = pathlib.Path(str(row.get("path") or ""))
    if refusal := _discard_refusal(row, path, data_dir, live, root):
        return {"refusal": refusal}
    keep_branch, commits_alone = False, False
    try:
        work = body_candidate.checkout_work(path)
        if row.get("kind") == sw._KIND_BODY_CANDIDATE:
            unique = body_candidate.unique_work(row)
            _, unsaved = classify_ignored_paths(path, list(unique.get("excluded") or []))
            keep_branch = body_candidate.has_unique_work(unique)
        else:
            base = str(row.get("base_sha") or "")
            caches, _ = classify_ignored_paths(path, work["ignored"])
            all_unsaved = _unsaved_paths_readonly(path, row, [*work["tracked"], *work["untracked"], *work["ignored"]], base, data_dir)
            unsaved = sorted((set(all_unsaved) | set(_staged_diverging_paths(path))) - set(caches))
            keep_branch = _keeps_commits(row, work["tip"], base)
            if keep_branch is None:
                return {"refusal": "commits_unprotected"}
            commits_alone = bool(not base or work["tip"] != base)
        if not unsaved and not commits_alone:
            return {"refusal": "nothing_unsaved"}
        sizes: Dict[str, int] = {}
        for rel in unsaved:
            try:
                seen_lstat = (path / rel).lstat()
            except OSError:
                seen_lstat = None
            if seen_lstat is not None and stat.S_ISDIR(seen_lstat.st_mode):
                return {"refusal": "nested_repository"}
            sizes[rel] = int(seen_lstat.st_size) if seen_lstat is not None else 0
        index = sw._git(path, "rev-parse", "--path-format=absolute", "--git-path", "index").stdout.strip()
        sig = hashlib.sha256(json.dumps([work["tip"], _stat_of(path), _stat_of(pathlib.Path(index)), [
            (rel, _stat_of(path / rel)) for rel in sorted({*work["tracked"], *work["untracked"], *work["ignored"]}, key=os.fsencode)
        ]], ensure_ascii=True).encode()).hexdigest()
    except Exception:
        log.debug("Discard of %s refused: work unreadable", path, exc_info=True)
        return {"refusal": "record_unreadable"}
    ranked = sorted(sizes.items(), key=lambda pair: (-pair[1], pair[0]))
    return {"refusal": "", "unsaved": ranked,
            "unsaved_bytes": sum(sizes.values()), "keep_branch": keep_branch, "signature": sig}


def discard_unsaved_copy(
    preview: Dict[str, Any], signature: str, *, worktree_root: Optional[Any] = None,
    data_dir: Optional[Any] = None, live: Any, reasons: Optional[Dict[str, str]] = None,
) -> bool:
    """Explicit owner discard under the copy's record lock."""
    from ouroboros import body_candidate, subagent_worktrees as sw

    reasons = {} if reasons is None else reasons
    path, row, root = str(preview.get("path") or ""), dict(preview), sw._resolve_root(worktree_root)
    is_body = preview.get("kind") == sw._KIND_BODY_CANDIDATE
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
    verdict: Dict[str, Any] = {}
    if is_body:
        verdict = body_candidate.retention_verdict(row, expired=True, data_dir=data_dir, discard_excluded=True)
        if not verdict["remove"]:
            reasons[path] = verdict["reason"]
            return False

    def holds(match: Dict[str, Any], branch: str) -> Optional[str]:
        offer = discard_offer(match, data_dir, lambda _: False, root)
        refusal = offer["refusal"] or ("" if offer["signature"] == signature else "changed")
        if not refusal and is_body and not body_candidate.verdict_holds(match, verdict, data_dir=data_dir):
            refusal = "changed"
        if refusal:
            reasons[path] = refusal
            return None
        return "" if (verdict.get("keep_branch") if is_body else offer["keep_branch"]) else branch

    return bool(sw._retire_worktree(row, root, data_dir, str(row.get("branch") or ""), holds=holds, reasons=reasons))


def verify_seat_ignored_before_release(
    data_root: pathlib.Path, task_id: str, area: pathlib.Path, home: pathlib.Path, ignored: List[str],
) -> bool:
    """Before removing a receipted seat, hold live non-cache ignored files and disclose rebuildable caches."""
    from ouroboros import task_source_store as tss
    from ouroboros.body_candidate import checkout_work
    from ouroboros.review_checking import EVIDENCE_DIRNAME, _IGNORED_EVIDENCE_DIRS

    if not (area.exists() or area.is_symlink()):
        return True
    excl = {EVIDENCE_DIRNAME, *_IGNORED_EVIDENCE_DIRS}
    cands = {r for rel in (ignored or ()) if (r := rel.rstrip("/")) and r.split("/", 1)[0] not in excl and os.path.lexists(area / r)}
    if not (area / ".git").is_symlink() and (area / ".git").exists():
        try:
            cands.update(r for rel in (checkout_work(area).get("ignored") or ()) if (r := rel.rstrip("/")) and r.split("/", 1)[0] not in excl and os.path.lexists(area / r))
        except Exception:
            return False
    if not cands:
        return True
    caches, non_cache = classify_ignored_paths(area, sorted(cands))
    if non_cache:
        return False
    if caches:
        tag = hashlib.sha256(f"seat:{home.name}:{area}".encode("utf-8", "replace")).hexdigest()[:12]
        tid, c_path = _container_target(data_root, task_id, f"{area}:seat-{tag}")
        receipt = {"schema": 1, "policy": "fork_2a_rebuildable_caches", "path": str(area),
                   "released_caches": [{"path": rel, "size": (area / rel).lstat().st_size if (area / rel).is_file() else 0} for rel in caches]}
        r_bytes = (json.dumps(receipt, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        totals = [0, 0, 0]
        _put_verified_bytes(data_root, tid, f"{RESIDUAL_CATEGORY}/seat-{tag}/residual_receipt.json", r_bytes, source_id=f"seat-{tag}-receipt", c_path=c_path, totals=totals)
        if totals[2]:
            with contextlib.suppress(OSError, ValueError):
                tss.record_write_amp(data_root, logical_bytes=totals[0], stored_bytes=totals[1], category=RESIDUAL_CATEGORY, writes=totals[2])
    return True


def _seat_commit_base(area: pathlib.Path, work: Dict[str, Any], marker: Dict[str, Any]) -> Optional[str]:
    from ouroboros import subagent_worktrees as sw

    source = marker.get("source") if isinstance(marker.get("source"), dict) else {}
    if (area / ".git").is_symlink() or not (area / ".git").exists():
        return ""
    parent = str(source.get("parent") or "")
    tip = str(work.get("tip") or "")
    if parent:
        return parent if tip != parent else ""
    try:
        unanchored = int(sw._git(area, "rev-list", "--count", tip, "--not", "--branches").stdout.strip() or "0")
    except Exception:
        return None
    if unanchored == 0:
        return ""
    return "__root__" if source.get("kind") == "git_tree" else None


def prepare_review_seat_release(
    data_root: pathlib.Path, task_id: str, area: pathlib.Path, home: pathlib.Path, *, marker: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Auto-capture uncaptured diffs/commits/files + disclose caches and write durable receipt."""
    from ouroboros import subagent_worktrees as sw
    from ouroboros.body_candidate import checkout_work
    from ouroboros.review_checking import _capture_directory
    from ouroboros.utils import atomic_write_json

    if area.is_symlink():
        return {"ok": False, "reason": CAPTURE_UNPROVEN}
    if not area.is_dir():
        return {"ok": True, "receipt": {"status": "retained", "auto_captured": True, "cleanup_error": ""}}
    try:
        if marker is None:
            try:
                marker = json.loads((home / "checking.json").read_text(encoding="utf-8"))
            except FileNotFoundError:
                marker = {}
        work = checkout_work(area)
        if not work.get("tip"):
            return {"ok": False, "reason": CAPTURE_UNPROVEN}
        commit_base = _seat_commit_base(area, work, marker)
        if commit_base is None:
            return {"ok": False, "reason": "commits_unprotected"}
        caches, non_cache = classify_ignored_paths(area, work["ignored"])
        if non_cache:
            return {"ok": False, "reason": CAPTURE_UNPROVEN, "non_cache_ignored": non_cache}
        env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
        has_diff = bool(
            sw._git_env(area, "diff", "--no-ext-diff", "--no-textconv", "--no-color", "HEAD", env=env).stdout
            or sw._git_env(area, "diff", "--cached", "--no-ext-diff", "--no-textconv", "--no-color", "HEAD", env=env).stdout
        )
        capture: Optional[Dict[str, Any]] = None
        if has_diff or work["tracked"] or work["untracked"] or caches or commit_base:
            tag = hashlib.sha256(f"seat:{home.name}:{area}".encode("utf-8", "replace")).hexdigest()[:12]
            capture = capture_workspace_to_container(
                pathlib.Path(data_root), task_id, area, work, caches, source_tag=f"seat-{tag}", commit_base=commit_base,
            )
        evidence_dir = _capture_directory(home, marker)
        receipt = {
            "status": "retained", "auto_captured": True, "evidence_dir": str(evidence_dir),
            "source": dict(marker.get("source") or {}), **({"residual_capture": capture} if capture else {}),
            "cleanup_error": "",
        }
        atomic_write_json(evidence_dir / "summary.json", receipt)
        return {"ok": True, "receipt": receipt}
    except (OSError, subprocess.SubprocessError, ValueError):
        log.debug("Seat %s release preparation refused", home, exc_info=True)
        return {"ok": False, "reason": CAPTURE_UNPROVEN}


def stamp_preflight_owner(container: pathlib.Path) -> None:
    """Record current PID and kernel birth on a top-level preflight container (if owned)."""
    from ouroboros.process_identity import process_kernel_birth
    from ouroboros.test_environment import PREFLIGHT_OWNER_MARKER
    from ouroboros.utils import atomic_write_json

    if container.name.startswith("obs-preflight-") and container.is_dir():
        atomic_write_json(container / PREFLIGHT_OWNER_MARKER, {"pid": os.getpid(), "birth": process_kernel_birth(os.getpid())})


def sweep_abandoned_preflight_trees(repo: pathlib.Path, *, min_age_sec: float = 3600.0) -> int:
    """Remove abandoned ``obs-preflight-*`` temp dirs whose recorded owner process is proven gone."""
    from ouroboros import maintenance_jobs
    from ouroboros.test_environment import (
        PREFLIGHT_OWNER_MARKER, SCRATCH_CONTAINER_MARKER, SCRATCH_WORKSPACE,
        default_temp_parent, retention_markers, session_scratch_parent,
    )
    from ouroboros.test_evidence import remove_scratch_tree

    now, uid, removed = time.time(), getattr(os, "getuid", lambda: None)(), 0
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
                if retention_markers(entry):
                    continue
                owner_file = entry / PREFLIGHT_OWNER_MARKER
                if not owner_file.is_file() or owner_file.is_symlink():
                    continue
                owner = json.loads(owner_file.read_text(encoding="utf-8"))
                if maintenance_jobs.runner_alive({"runner": owner}) is not False:
                    continue
                wt = entry / SCRATCH_WORKSPACE / "repo"
                if not (wt.exists() or wt.is_symlink()):
                    wt = entry / "repo"
                if wt.exists() or wt.is_symlink():
                    res = subprocess.run(["git", "worktree", "remove", "--force", str(wt)],
                                         cwd=str(repo), capture_output=True, text=True, timeout=15)
                    if res.returncode and is_initializing_worktree_lock(wt, res.stderr):
                        res = subprocess.run(["git", "worktree", "remove", "--force", "--force", str(wt)],
                                             cwd=str(repo), capture_output=True, text=True, timeout=15)
                        if res.returncode:
                            subprocess.run(["git", "worktree", "unlock", str(wt)], cwd=str(repo), capture_output=True, text=True, timeout=15)
                            res = subprocess.run(["git", "worktree", "remove", "--force", "--force", str(wt)],
                                                 cwd=str(repo), capture_output=True, text=True, timeout=15)
                    if res.returncode and "is not a working tree" not in (res.stderr or "").lower():
                        continue
                remove_scratch_tree(entry)
                if not entry.exists():
                    removed += 1
            except (OSError, ValueError, subprocess.SubprocessError):
                continue
    return removed


def try_adopt_unadopted_drive(
    canonical: pathlib.Path, drive: pathlib.Path, task_id: str,
    *, stop: Any = None, budget: Optional[Dict[str, Any]] = None,
) -> str:
    """Bounded adopt-first recovery returning ``'adopted' | 'deferred' | 'failed'``."""
    from ouroboros import headless
    from ouroboros.store import StoreBusy, StoreError
    from ouroboros.task_custody import CustodyBusy, _copied_back
    from ouroboros.task_results import cancellation_blocks_child_result, load_task_result
    from ouroboros.task_status import SETTLED_STATUSES

    if stop is not None and stop():
        return "deferred"
    state = budget if budget is not None else {"attempts": 0, "limit": 10, "deadline": time.monotonic() + 30.0}
    remaining = state["deadline"] - time.monotonic()
    if state["attempts"] >= state["limit"] or remaining <= 0:
        return "deferred"
    state["attempts"] += 1
    try:
        headless.adopt_child_drive(canonical, drive, task_id, stop=stop, timeout_sec=remaining)
        if stop is not None and stop():
            return "deferred"
        now = load_task_result(canonical, task_id, strict=True) or {}
        if (
            not cancellation_blocks_child_result(now)
            and isinstance(now.get("child_ref_promotion"), dict)
            and str(now["child_ref_promotion"].get("status") or "") != "complete"
        ):
            rem2 = state["deadline"] - time.monotonic()
            if rem2 <= 0 or (stop is not None and stop()):
                return "deferred"
            headless.retry_child_task_refs(canonical, drive, task_id, stop=stop, timeout_sec=rem2)
            now = load_task_result(canonical, task_id, strict=True) or {}
        child_now = load_task_result(drive, task_id, strict=True) or {}
    except (CustodyBusy, StoreBusy):
        return "deferred"
    except (headless.LateResultRetentionFailed, OSError, StoreError, ValueError):
        return "failed"
    if stop is not None and stop():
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
