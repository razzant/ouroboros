"""Git worktree ownership verification, patch parsing, and verified bundle capture for workspace residuals."""

from __future__ import annotations

import json, os, pathlib, re, subprocess, tempfile, time
from typing import Any, Dict, List, Mapping, Optional, Tuple


class ResidualCaptureRefused(ValueError):
    """Typed refusal when workspace residuals cannot be safely represented in a container."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


def _unquote_patch_path(token: str, prefix: str) -> str:
    if len(token) >= 2 and token[0] == '"' and token[-1] == '"':
        inner = token[1:-1]
        out = bytearray()
        i = 0
        esc = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13, '"': 34, "\\": 92}
        while i < len(inner):
            ch = inner[i]
            if ch == "\\" and i + 1 < len(inner):
                nxt = inner[i + 1]
                if nxt in esc:
                    out.append(esc[nxt]); i += 2; continue
                if nxt in "01234567" and i + 3 < len(inner) and all(c in "01234567" for c in inner[i + 1 : i + 4]):
                    out.append(int(inner[i + 1 : i + 4], 8)); i += 4; continue
            out.extend(ch.encode("utf-8", "surrogateescape")); i += 1
        token = os.fsdecode(bytes(out))
    return token[len(prefix):] if token.startswith(prefix) else token


def _git_quote(rel: str) -> bytes:
    raw = os.fsencode(rel)
    if not any(b in (9, 10, 13, 34, 92) or b < 32 or b >= 127 for b in raw):
        return raw
    tbl = {7: b"\\a", 8: b"\\b", 9: b"\\t", 10: b"\\n", 11: b"\\v", 12: b"\\f", 13: b"\\r", 34: b'\\"', 92: b"\\\\"}
    return b'"' + b"".join(tbl.get(b, bytes((b,)) if 32 <= b < 127 else f"\\{b:03o}".encode("ascii")) for b in raw) + b'"'


def parse_patch_index_entries(patch_bytes: bytes) -> Dict[str, Tuple[str, str]]:
    """Read-only parser mapping path -> ``(mode, new_oid_prefix)`` from a unified Git patch."""
    out: Dict[str, Tuple[str, str]] = {}
    chunks = re.split(rb"(?:^|\n)diff --git ", patch_bytes)
    for chunk in chunks[1:]:
        head = chunk.split(b"\n@@", 1)[0].split(b"\nGIT binary patch", 1)[0]
        rel, mode, new_oid = "", "", ""
        for raw_line in head.splitlines():
            line = raw_line.decode("utf-8", "surrogateescape")
            if line.startswith(("new file mode ", "new mode ")):
                mode = line.split()[-1]
            elif line.startswith("deleted file mode "):
                mode, new_oid = line.split()[-1], "deleted"
            elif line.startswith("index ") and ".." in line:
                parts = line[6:].split()
                rhs = parts[0].split("..", 1)[1]
                if new_oid != "deleted":
                    new_oid = "deleted" if rhs and set(rhs) == {"0"} else rhs
                if len(parts) > 1 and not mode:
                    mode = parts[1]
            elif line.startswith(("+++ b/", '+++ "b/')) and not rel:
                rel = _unquote_patch_path(line[4:].rstrip("\t"), "b/")
            elif line.startswith(("--- a/", '--- "a/')) and new_oid == "deleted":
                rel = _unquote_patch_path(line[4:].rstrip("\t"), "a/")
        if not rel:
            first = head.splitlines()[0].decode("utf-8", "surrogateescape") if head.splitlines() else ""
            if " b/" in first:
                rel = first.rsplit(" b/", 1)[1]
        if rel:
            out[rel] = (mode, new_oid)
    return out


def readonly_patch_unsaved(path: pathlib.Path, remaining: List[str], base: str, patch: pathlib.Path) -> List[str]:
    """Verify ``remaining`` against ``patch`` and ``base`` with ZERO temp dirs and ZERO Git indexes."""
    from ouroboros import subagent_worktrees as sw

    entries = parse_patch_index_entries(patch.read_bytes())
    env = safe_git_env()
    sf = ("-c", "core.fsmonitor=false", "-c", "core.hooksPath=")
    base_oids: Dict[str, Tuple[str, str]] = {}
    if base:
        tree_raw = sw._git_env(path, *sf, "ls-tree", "-z", base, "--", *remaining, env=env, check=False).stdout
        for item in tree_raw.split(b"\0"):
            if b"\t" in item:
                meta, r = item.split(b"\t", 1)
                parts = meta.decode("ascii", "replace").split()
                if len(parts) >= 3:
                    base_oids[os.fsdecode(r)] = (parts[0], parts[2])
    regular, live_oids, unsaved = [], {}, []
    for rel in remaining:
        try:
            st = (path / rel).lstat()
        except FileNotFoundError:
            exp = entries.get(rel)
            if not (exp and exp[1] == "deleted"):
                unsaved.append(rel)
            continue
        if stat_is_lnk := ((st.st_mode & 0o170000) == 0o120000):
            oid = sw._git_env(path, *sf, "hash-object", "--no-filters", "--stdin", env=env,
                             input_bytes=os.fsencode(os.readlink(path / rel))).stdout.decode().strip()
            live_oids[rel] = ("120000", oid)
        elif (st.st_mode & 0o170000) == 0o100000:
            regular.append(rel)
            live_oids[rel] = ("100755" if st.st_mode & 0o100 else "100644", "")
        else:
            unsaved.append(rel)
        del stat_is_lnk
    if regular:
        hashed = sw._git_env(path, *sf, "hash-object", "--no-filters", "--stdin-paths", env=env,
                             input_bytes=b"".join(_git_quote(rel) + b"\n" for rel in regular)).stdout.decode().split()
        if len(hashed) != len(regular):
            return list(remaining)
        for rel, oid in zip(regular, hashed):
            live_oids[rel] = (live_oids[rel][0], oid)
    for rel, (l_mode, l_oid) in live_oids.items():
        if rel in entries:
            e_mode, e_oid = entries[rel]
            if not e_oid or e_oid == "deleted" or not l_oid.startswith(e_oid) or (e_mode and e_mode != l_mode):
                unsaved.append(rel)
        elif base_oids.get(rel) != (l_mode, l_oid):
            unsaved.append(rel)
    return unsaved


def safe_git_env(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Host-isolated Git environment with locks disabled and external protocols barred."""
    from ouroboros import subagent_worktrees as sw

    env = {**sw.isolated_git_env(), "GIT_OPTIONAL_LOCKS": "0", "GIT_ALLOW_PROTOCOL": "file"}
    if extra:
        env.update(extra)
    return env


def safe_seat_ignored_and_tip(area: pathlib.Path, git: Optional[Mapping[str, Any]] = None) -> Tuple[List[str], str]:
    """Inspect a checking area's ignored paths and HEAD tip without consulting child ``.git/config``/index."""
    from ouroboros import subagent_worktrees as sw

    if area.is_symlink():
        raise ResidualCaptureRefused("capture_unproven", f"checking area is a symlink: {area}")
    git_entry = area / ".git"
    objects: Optional[pathlib.Path] = pathlib.Path(str(git["objects"])) if git and git.get("objects") else None
    if objects is not None:
        if objects.is_symlink():
            raise ResidualCaptureRefused("capture_unproven", f"git objects path is a symlink: {objects}")
    elif git_entry.is_symlink():
        raise ResidualCaptureRefused("capture_unproven", f".git is a symlink: {git_entry}")
    elif git_entry.is_dir():
        if refusal := sw.payload_git_metadata_refusal(area):
            raise ResidualCaptureRefused("capture_unproven", refusal)
        objects = git_entry / "objects"
    elif git_entry.is_file():
        first = git_entry.read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()
        if not first.lower().startswith("gitdir:"):
            raise ResidualCaptureRefused("capture_unproven", f"invalid .git file: {git_entry}")
        raw_gd = first.split(":", 1)[1].strip()
        raw_gd_path = pathlib.Path(raw_gd)
        raw_gd_path = raw_gd_path if raw_gd_path.is_absolute() else (area / raw_gd_path)
        if raw_gd_path.is_symlink():
            raise ResidualCaptureRefused("capture_unproven", f"unsafe linked gitdir symlink: {raw_gd_path}")
        gd = raw_gd_path.resolve(strict=False)
        if (gd / "config").is_symlink():
            raise ResidualCaptureRefused("capture_unproven", f"unsafe linked config symlink: {gd / 'config'}")
        if (gd / "objects").is_dir() and not (gd / "objects").is_symlink():
            objects = gd / "objects"
        else:
            cm = gd / "commondir"
            if not cm.is_file() or cm.is_symlink():
                raise ResidualCaptureRefused("capture_unproven", f"unsafe linked gitdir: {gd}")
            raw_c = pathlib.Path(cm.read_text(encoding="utf-8", errors="replace").strip())
            raw_c = raw_c if raw_c.is_absolute() else (gd / raw_c)
            if raw_c.is_symlink():
                raise ResidualCaptureRefused("capture_unproven", f"unsafe commondir symlink: {raw_c}")
            common = raw_c.resolve(strict=False)
            if (common / "objects").is_symlink() or not (common / "objects").is_dir():
                raise ResidualCaptureRefused("capture_unproven", f"unsafe common objects dir: {common}")
            objects = common / "objects"
    else:
        return [], ""

    base_env = safe_git_env()
    sf = ("-c", "core.fsmonitor=false", "-c", "core.hooksPath=", "-c", "core.pager=cat", "-c", "diff.external=")
    tip = ""
    if not git_entry.is_symlink():
        tip_res = sw._git_env(area, *sf, "rev-parse", "--verify", "HEAD", env=base_env, check=False)
        tip = tip_res.stdout.decode("utf-8", "replace").strip() if tip_res.returncode == 0 else ""
    with sw.payload_capture_git_env(area, objects=objects) as cap_env:
        op_env = {**cap_env, "GIT_OPTIONAL_LOCKS": "0", "LC_ALL": "C"}
        sw._git_env(area, *sf, "read-tree", "--empty", env=op_env)
        inv = sw._git_env(
            area, *sf, "ls-files", "--others", "--ignored", "--exclude-standard", "-z", env=op_env,
        )
    ignored = sorted({r for raw in inv.stdout.split(b"\0") if raw and (r := os.fsdecode(raw).rstrip("/"))})
    return ignored, tip


def safe_checkout_work(path: pathlib.Path, git: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Host-safe checkout inspection matching ``body_candidate.checkout_work`` without host/child hooks."""
    from ouroboros import subagent_worktrees as sw

    ignored, tip = safe_seat_ignored_and_tip(path, git)
    status = sw._git_env(
        path, "-c", "core.fsmonitor=false", "-c", "core.hooksPath=", "-c", "core.pager=cat",
        "status", "--porcelain", "-z", "--untracked-files=all", "--no-renames", env=safe_git_env(),
    ).stdout
    tracked = [chunk[3:].decode("utf-8", "surrogateescape") for chunk in status.split(b"\0") if chunk and not chunk.startswith(b"??")]
    untracked = [chunk[3:].decode("utf-8", "surrogateescape") for chunk in status.split(b"\0") if chunk.startswith(b"??")]
    return {"tracked": tracked, "untracked": untracked, "ignored": ignored, "tip": tip}


def capture_git_commits(path: pathlib.Path, commit_base: str, tip: str, env: Optional[Dict[str, str]] = None) -> Tuple[bytes, bytes]:
    """Capture unpushed commit patches and (for merge/patchless ranges) a verified Git bundle."""
    from ouroboros import subagent_worktrees as sw

    if not commit_base:
        return b"", b""
    g_env = safe_git_env(env)
    sf = ("-c", "core.fsmonitor=false", "-c", "core.hooksPath=", "-c", "core.pager=cat", "-c", "diff.external=")
    rev_spec = "HEAD" if commit_base == "__root__" else f"{commit_base}..HEAD"
    count = int(sw._git_env(path, *sf, "rev-list", "--count", rev_spec, env=g_env).stdout.strip() or "0")
    if count == 0:
        return b"", b""
    fp_flags = ("format-patch", "--stdout", "--binary", "--no-ext-diff", "--no-textconv")
    if commit_base == "__root__":
        commits_bytes = sw._git_env(path, *sf, *fp_flags, "--root", "HEAD", env=g_env).stdout
    else:
        commits_bytes = sw._git_env(path, *sf, *fp_flags, rev_spec, env=g_env).stdout
    merges = sw._git_env(path, *sf, "rev-list", "--merges", rev_spec, env=g_env).stdout.strip()
    bundle_bytes = b""
    if merges or not commits_bytes:
        if not tip:
            raise ResidualCaptureRefused("commits_unprotected", f"missing HEAD tip for bundle capture ({rev_spec})")
        is_anc = (
            commit_base != "__root__"
            and sw._git_env(path, *sf, "merge-base", "--is-ancestor", commit_base, "HEAD", env=g_env, check=False).returncode == 0
        )
        bundle_args = [f"^{commit_base}", "HEAD"] if is_anc else ["HEAD"]
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_bundle = pathlib.Path(tmp_dir) / "commits.bundle"
                sw._git_env(path, *sf, "bundle", "create", str(tmp_bundle), *bundle_args, env=g_env)
                sw._git_env(path, *sf, "bundle", "verify", str(tmp_bundle), env=g_env)
                heads = sw._git_env(path, *sf, "bundle", "list-heads", str(tmp_bundle), env=g_env).stdout.decode("utf-8", "replace")
                if not any(line.split() == [tip, "HEAD"] for line in heads.splitlines()):
                    raise ResidualCaptureRefused("commits_unprotected", f"bundle missing expected HEAD tip {tip}")
                bundle_bytes = tmp_bundle.read_bytes()
        except ResidualCaptureRefused:
            raise
        except Exception as exc:
            raise ResidualCaptureRefused("commits_unprotected", f"could not create verified bundle for {rev_spec}: {exc}") from exc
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


def sweep_abandoned_preflight_trees(repo: pathlib.Path, *, min_age_sec: float = 3600.0) -> int:
    """Remove abandoned ``obs-preflight-*`` temp dirs whose recorded owner process is proven gone."""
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
                if not (entry / SCRATCH_CONTAINER_MARKER).is_file() or retention_markers(entry):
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
                remove_scratch_tree(entry)
                if not entry.exists():
                    removed += 1
            except (OSError, IndexError, ValueError, subprocess.SubprocessError):
                continue
    return removed
