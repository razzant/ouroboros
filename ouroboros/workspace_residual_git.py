"""Host-isolated Git worktree inspection, patch verification, bundle capture, and batch secret scanning for workspace residuals."""

from __future__ import annotations

import contextlib, hashlib, json, os, pathlib, re, shutil, stat, subprocess, time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple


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
                    out.append(esc[nxt])
                    i += 2
                    continue
                if nxt in "01234567" and i + 3 < len(inner) and all(c in "01234567" for c in inner[i + 1 : i + 4]):
                    out.append(int(inner[i + 1 : i + 4], 8))
                    i += 4
                    continue
            out.extend(ch.encode("utf-8", "surrogateescape"))
            i += 1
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
    """Verify ``remaining`` against ``patch`` and ``base`` using ephemeral host-control Git with zero persistent writes."""
    from ouroboros import work_domain

    entries = parse_patch_index_entries(patch.read_bytes())
    base_oids: Dict[str, Tuple[str, str]] = {}
    regular, live_oids, unsaved = [], {}, []
    with contextlib.ExitStack() as stack:
        if _resolve_host_git_layout(path) is not None:
            env, _layout = stack.enter_context(host_git_capture_env(path))
            if base:
                tree_raw = _git_run(path, *_SAFE_GIT_FLAGS, "ls-tree", "-z", base, "--", *remaining, env=env, check=False).stdout
                for item in tree_raw.split(b"\0"):
                    if b"\t" in item:
                        meta, r = item.split(b"\t", 1)
                        parts = meta.decode("ascii", "replace").split()
                        if len(parts) >= 3:
                            base_oids[os.fsdecode(r)] = (parts[0], parts[2])
        else:
            ceiling = None if (work_domain.is_work(path) and not work_domain.is_work(path.parent)) else path.parent
            env = safe_git_env(ceiling=ceiling)
        for rel in remaining:
            try:
                st = (path / rel).lstat()
            except FileNotFoundError:
                exp = entries.get(rel)
                if not (exp and exp[1] == "deleted"):
                    unsaved.append(rel)
                continue
            if (st.st_mode & 0o170000) == 0o120000:
                oid = _git_run(path, *_SAFE_GIT_FLAGS, "hash-object", "--no-filters", "--stdin", env=env,
                               input_bytes=os.fsencode(os.readlink(path / rel))).stdout.decode().strip()
                live_oids[rel] = ("120000", oid)
            elif (st.st_mode & 0o170000) == 0o100000:
                regular.append(rel)
                live_oids[rel] = ("100755" if st.st_mode & 0o100 else "100644", "")
            else:
                unsaved.append(rel)
        if regular:
            hashed = _git_run(path, *_SAFE_GIT_FLAGS, "hash-object", "--no-filters", "--stdin-paths", env=env,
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


_HEX_SHA_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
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
)


def safe_git_env(extra: Optional[Dict[str, str]] = None, *, ceiling: Optional[pathlib.Path] = None) -> Dict[str, str]:
    """Host-isolated Git environment with locks disabled, env configs stripped, and external protocols barred."""
    from ouroboros import subagent_worktrees as sw

    env = sw.isolated_git_env()
    for key in list(env):
        if key in ("GIT_CONFIG_PARAMETERS", "GIT_CONFIG_COUNT", "GIT_EXTERNAL_DIFF", "GIT_DIFF_OPTS") or key.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")):
            env.pop(key, None)
    env.update({
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_ALLOW_PROTOCOL": "",
        "GIT_NO_LAZY_FETCH": "1",
        "GIT_NO_REPLACE_OBJECTS": "1",
        "GIT_ATTR_NOSYSTEM": "1",
        "LC_ALL": "C",
    })
    if ceiling is not None:
        env["GIT_CEILING_DIRECTORIES"] = str(ceiling)
    if extra:
        env.update(extra)
    return env


def _read_regular_text(path: pathlib.Path, *, limit: int = 1024 * 1024) -> Optional[str]:
    if not os.path.lexists(path) or path.is_symlink() or not path.is_file():
        return None
    if path.lstat().st_size > limit:
        return None
    return path.read_text(encoding="utf-8", errors="replace")


def _read_head_sha(admin_dir: Optional[pathlib.Path], common_dir: pathlib.Path) -> str:
    """Resolve ``<admin_dir>/HEAD`` by plain file reads without invoking Git on child config."""
    if admin_dir is None or admin_dir.is_symlink() or not admin_dir.is_dir():
        return ""
    cur: Optional[str] = _read_regular_text(admin_dir / "HEAD", limit=4096)
    if cur is None:
        return ""
    for _ in range(6):
        val = cur.strip()
        if _HEX_SHA_RE.match(val):
            return val
        if not val.lower().startswith("ref:"):
            return ""
        ref = val.split(":", 1)[1].strip()
        if not ref.startswith("refs/") or "\\" in ref or "\x00" in ref or ".." in pathlib.PurePosixPath(ref).parts:
            return ""
        nxt: Optional[str] = None
        for root_dir in (admin_dir, common_dir):
            cand = root_dir.joinpath(*ref.split("/"))
            # Check intermediate components below root_dir for symlinks.
            rel_cursor = root_dir
            safe_ref = True
            for part in ref.split("/"):
                rel_cursor = rel_cursor / part
                if rel_cursor.is_symlink():
                    safe_ref = False
                    break
            if safe_ref and (txt := _read_regular_text(cand, limit=4096)) is not None:
                nxt = txt
                break
        if nxt is not None:
            cur = nxt
            continue
        packed = _read_regular_text(common_dir / "packed-refs", limit=16 * 1024 * 1024)
        if packed is not None:
            for line in packed.splitlines():
                if not line or line.startswith(("#", "^")):
                    continue
                parts = line.split()
                if len(parts) >= 2 and parts[1] == ref and _HEX_SHA_RE.match(parts[0]):
                    return parts[0]
        return ""
    return ""


def _find_worktree_admin_dir(area: pathlib.Path, common_dir: pathlib.Path, git_dir_hint: Optional[str] = None) -> Optional[pathlib.Path]:
    common_res = common_dir.resolve(strict=False)
    area_res = area.resolve(strict=False)
    if git_dir_hint:
        cand = pathlib.Path(git_dir_hint)
        cand_res = cand.resolve(strict=False)
        if not cand.is_symlink() and cand.is_dir() and cand_res.is_relative_to(common_res):
            head_p = cand / "HEAD"
            if head_p.is_file() and not head_p.is_symlink():
                gd_text = _read_regular_text(cand / "gitdir", limit=4096)
                gd_path = pathlib.Path(gd_text.splitlines()[0].strip()) if gd_text and gd_text.splitlines() else None
                if (gd_path is not None and gd_path.parent.resolve(strict=False) == area_res) or (
                    cand_res == common_res and (area_res / ".git").resolve(strict=False) == common_res
                ):
                    return cand
    wt_root = common_dir / "worktrees"
    if wt_root.is_symlink() or not wt_root.is_dir():
        return None
    with contextlib.suppress(OSError), os.scandir(wt_root) as listing:
        for entry in listing:
            if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                continue
            cand = pathlib.Path(entry.path)
            gd_text = _read_regular_text(cand / "gitdir", limit=4096)
            if gd_text is None:
                continue
            gd_path = pathlib.Path(gd_text.splitlines()[0].strip()) if gd_text.splitlines() else None
            if gd_path is not None and gd_path.parent.resolve(strict=False) == area_res:
                return cand
    return None


def _resolve_host_git_layout(area: pathlib.Path, git: Optional[Mapping[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Resolve ``(admin_dir, common_dir, objects, head_sha)`` without reading child ``.git/config``."""
    from ouroboros import subagent_worktrees as sw

    if area.is_symlink():
        raise ResidualCaptureRefused("capture_unproven", f"checking area is a symlink: {area}")
    if git and git.get("objects"):
        objects = pathlib.Path(str(git["objects"]))
        if objects.is_symlink() or not objects.is_dir():
            raise ResidualCaptureRefused("capture_unproven", f"git objects path is unsafe: {objects}")
        common = pathlib.Path(str(git["common_dir"])) if git.get("common_dir") else objects.parent
        if common.is_symlink() or not common.is_dir():
            raise ResidualCaptureRefused("capture_unproven", f"git common_dir is unsafe: {common}")
        admin = _find_worktree_admin_dir(area, common, str(git.get("git_dir") or "") or None)
        return {"admin_dir": admin, "common_dir": common, "objects": objects,
                "head_sha": _read_head_sha(admin, common) if admin is not None else ""}
    git_entry = area / ".git"
    if git_entry.is_symlink():
        raise ResidualCaptureRefused("capture_unproven", f".git is a symlink: {git_entry}")
    if not git_entry.exists():
        return None
    if git_entry.is_dir():
        if os.path.lexists(git_entry / "commondir"):
            raise ResidualCaptureRefused("capture_unproven", f"unexpected commondir inside .git dir: {git_entry}")
        if refusal := sw.payload_git_metadata_refusal(area):
            raise ResidualCaptureRefused("capture_unproven", refusal)
        admin = common = git_entry
        objects = git_entry / "objects"
    elif git_entry.is_file():
        lines = (_read_regular_text(git_entry, limit=4096) or "").splitlines()
        first = lines[0].strip() if lines else ""
        if not first.lower().startswith("gitdir:"):
            raise ResidualCaptureRefused("capture_unproven", f"invalid .git file: {git_entry}")
        raw_gd_path = pathlib.Path(first.split(":", 1)[1].strip())
        raw_gd_path = raw_gd_path if raw_gd_path.is_absolute() else (area / raw_gd_path)
        if raw_gd_path.is_symlink() or not raw_gd_path.is_dir():
            raise ResidualCaptureRefused("capture_unproven", f"unsafe linked gitdir: {raw_gd_path}")
        gd = raw_gd_path.resolve(strict=False)
        if gd.is_relative_to(area.resolve(strict=False)):
            raise ResidualCaptureRefused("capture_unproven", f"gitdir inside checkout is refused: {gd}")
        if (gd / "config").is_symlink():
            raise ResidualCaptureRefused("capture_unproven", f"unsafe linked config symlink: {gd / 'config'}")
        if (gd / "objects").is_dir() and not (gd / "objects").is_symlink():
            common, objects = gd, gd / "objects"
        else:
            cm = gd / "commondir"
            cm_text = _read_regular_text(cm, limit=4096)
            if cm_text is None:
                raise ResidualCaptureRefused("capture_unproven", f"unsafe linked gitdir: {gd}")
            raw_c = pathlib.Path(cm_text.strip())
            raw_c = raw_c if raw_c.is_absolute() else (gd / raw_c)
            if raw_c.is_symlink() or not raw_c.is_dir():
                raise ResidualCaptureRefused("capture_unproven", f"unsafe commondir: {raw_c}")
            common = raw_c.resolve(strict=False)
            if (common / "objects").is_symlink() or not (common / "objects").is_dir():
                raise ResidualCaptureRefused("capture_unproven", f"unsafe common objects dir: {common}")
            objects = common / "objects"
        admin = gd
    else:
        raise ResidualCaptureRefused("capture_unproven", f"unsupported .git entry: {git_entry}")
    return {"admin_dir": admin, "common_dir": common, "objects": objects, "head_sha": _read_head_sha(admin, common)}


def _copy_branch_refs_to_control(common_dir: pathlib.Path, control_git: pathlib.Path, *, is_work: bool = False) -> None:
    lines: List[str] = []
    if packed := _read_regular_text(common_dir / "packed-refs", limit=16 * 1024 * 1024):
        for line in packed.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1].startswith("refs/heads/") and _HEX_SHA_RE.match(parts[0]):
                lines.append(f"{parts[0]} {parts[1]}")
    heads_root = common_dir / "refs" / "heads"
    if heads_root.is_dir() and not heads_root.is_symlink():
        for cur, dirs, files in os.walk(heads_root, followlinks=False):
            dirs[:] = [d for d in dirs if not (pathlib.Path(cur) / d).is_symlink()]
            for name in files:
                fp = pathlib.Path(cur) / name
                if (txt := _read_regular_text(fp, limit=256)) and _HEX_SHA_RE.match(txt.strip()):
                    rel = fp.relative_to(common_dir).as_posix()
                    lines.append(f"{txt.strip()} {rel}")
    if lines:
        _write_ctrl_bytes(control_git / "packed-refs", ("\n".join(lines) + "\n").encode("utf-8"), is_work)


def _rmtree_control(root: pathlib.Path) -> None:
    """Remove host-owned temporary Git control dir without triggering checkout deletion hooks."""
    def _onerror(_fn, path, _exc_info):
        try:
            os.chmod(path, 0o700)
            os.unlink(path) if os.path.islink(path) or os.path.isfile(path) else os.rmdir(path)
        except OSError:
            pass

    if root.exists() or root.is_symlink():
        shutil.rmtree(root, onerror=_onerror)


def _git_run(
    area: pathlib.Path, *args: str, env: Dict[str, str], check: bool = True,
    input_bytes: bytes = b"", timeout: int = 300,
) -> subprocess.CompletedProcess:
    from ouroboros import subagent_worktrees as sw, work_domain

    def _runner(cmd: Any, **kw: Any) -> subprocess.CompletedProcess:
        kw.setdefault("timeout", timeout)
        return work_domain.run(cmd, **kw)

    return sw._git_env(area, *args, env=env, check=check, input_bytes=input_bytes, run=_runner)


def _write_ctrl_bytes(dst: pathlib.Path, data: bytes, is_work: bool, *, mode: Optional[int] = None) -> None:
    from ouroboros import work_domain

    if is_work:
        work_domain.write_file(dst, data, mode=mode)
        return
    if mode is not None:
        fd = os.open(dst, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, mode)
        with os.fdopen(fd, "wb") as out:
            out.write(data)
        return
    dst.write_bytes(data)


def _populate_seed_index(area: pathlib.Path, op_env: Dict[str, str], seed_tree: str, head_sha: str) -> None:
    primary = seed_tree or head_sha
    if not primary:
        _git_run(area, *_SAFE_GIT_FLAGS, "read-tree", "--empty", env=op_env)
        return
    _git_run(area, *_SAFE_GIT_FLAGS, "read-tree", primary, env=op_env)
    if seed_tree and head_sha:
        head_tree = _git_run(area, *_SAFE_GIT_FLAGS, "rev-parse", f"{head_sha}^{{tree}}", env=op_env, check=False).stdout.decode("ascii", "replace").strip()
        if head_tree and head_tree != seed_tree:
            extra_rows = _git_run(area, *_SAFE_GIT_FLAGS, "ls-tree", "-r", "-z", head_sha, env=op_env).stdout.split(b"\0")
            feed = []
            for row in extra_rows:
                if b"\t" not in row:
                    continue
                meta, rpath = row.split(b"\t", 1)
                parts = meta.split()
                if len(parts) >= 3:
                    feed.append(parts[0] + b" " + parts[2] + b" 0\t" + rpath)
            if feed:
                _git_run(area, *_SAFE_GIT_FLAGS, "update-index", "-z", "--index-info", env=op_env, input_bytes=b"\0".join(feed) + b"\0")


@contextlib.contextmanager
def host_git_capture_env(
    area: pathlib.Path, *, git: Optional[Mapping[str, Any]] = None, seed_tree: str = "",
    preserve_index: bool = False, include_refs: bool = False, readonly: bool = False,
):
    """Run read/capture Git commands exclusively inside a host-owned ephemeral control ``GIT_DIR``."""
    from ouroboros import git_observation, work_domain

    del readonly
    layout = _resolve_host_git_layout(area, git)
    if layout is None:
        raise ResidualCaptureRefused("capture_unproven", f"no git repository at {area}")
    is_work = work_domain.is_work(area)
    resolved = work_domain.settle(area) if is_work else pathlib.Path(area).resolve()
    admin_dir = layout["admin_dir"]
    control = work_domain.private_dir(area, "obo-payload-capture-")
    try:
        ceiling = area.parent if (not is_work or work_domain.is_work(area.parent)) else None
        cap_env = safe_git_env(ceiling=ceiling)
        res = _git_run(control, "init", "--template=", env=cap_env, check=False)
        if res.returncode != 0:
            raise ResidualCaptureRefused("capture_unproven", f"could not initialize control git dir: {control}")
        alternates = control / ".git" / "objects" / "info" / "alternates"
        work_domain.make_dirs(alternates.parent) if is_work else alternates.parent.mkdir(parents=True, exist_ok=True)
        obj_path = (
            work_domain.container_path(layout["objects"])
            if (is_work and work_domain.is_work(layout["objects"]))
            else str(pathlib.Path(layout["objects"]).resolve())
        )
        _write_ctrl_bytes(alternates, (obj_path + "\n").encode("utf-8"), is_work)
        index = control / "index"
        _write_ctrl_bytes(index, b"", is_work, mode=0o600)
        cap_env["GIT_DIR"] = str(control / ".git")
        cap_env["GIT_WORK_TREE"] = str(resolved)
        cap_env["GIT_INDEX_FILE"] = str(index)
        op_env = cap_env
        control_git = control / ".git"
        if exc_text := _read_regular_text(layout["common_dir"] / "info" / "exclude", limit=1024 * 1024):
            info_dir = control_git / "info"
            work_domain.make_dirs(info_dir) if is_work else info_dir.mkdir(parents=True, exist_ok=True)
            _write_ctrl_bytes(info_dir / "exclude", exc_text.encode("utf-8"), is_work)
        head_sha = str(layout["head_sha"] or "")
        if head_sha:
            kind = _git_run(area, *_SAFE_GIT_FLAGS, "cat-file", "-t", head_sha, env=op_env, check=False)
            if kind.returncode != 0 or kind.stdout.strip() != b"commit":
                raise ResidualCaptureRefused("capture_unproven", f"unverifiable HEAD commit: {head_sha}")
            _write_ctrl_bytes(control_git / "HEAD", (head_sha + "\n").encode("ascii"), is_work)
        if include_refs:
            _copy_branch_refs_to_control(layout["common_dir"], control_git, is_work=is_work)
        if preserve_index:
            idx_src = (admin_dir / "index") if admin_dir is not None else None
            if idx_src is not None and os.path.lexists(idx_src):
                if idx_src.is_symlink() or not idx_src.is_file():
                    raise ResidualCaptureRefused("capture_unproven", f"unsafe index file: {idx_src}")
                if is_work and work_domain.is_work(idx_src):
                    work_domain.copy_file(idx_src, index)
                elif is_work:
                    _write_ctrl_bytes(index, idx_src.read_bytes(), True, mode=0o600)
                else:
                    shutil.copyfile(idx_src, cap_env["GIT_INDEX_FILE"])
                    with contextlib.suppress(OSError):
                        st_idx = idx_src.lstat()
                        os.utime(cap_env["GIT_INDEX_FILE"], ns=(st_idx.st_atime_ns, st_idx.st_mtime_ns))
                git_observation.unhide_live_entries(
                    lambda *args, stdin=b"": _git_run(area, *_SAFE_GIT_FLAGS, *args, env=op_env, input_bytes=stdin).stdout,
                    lambda rel: os.path.lexists(area / rel),
                )
            elif head_sha:
                _git_run(area, *_SAFE_GIT_FLAGS, "read-tree", head_sha, env=op_env)
            else:
                _git_run(area, *_SAFE_GIT_FLAGS, "read-tree", "--empty", env=op_env)
        else:
            _populate_seed_index(area, op_env, seed_tree, head_sha)
        yield op_env, layout
    finally:
        work_domain.discard(control) if is_work else _rmtree_control(control)


def safe_seat_ignored_and_tip(area: pathlib.Path, git: Optional[Mapping[str, Any]] = None, *, seed_tree: str = "") -> Tuple[List[str], str]:
    """Inspect a checking area's ignored paths and HEAD tip without consulting child ``.git/config``/index."""
    if _resolve_host_git_layout(area, git) is None:
        return [], ""
    with host_git_capture_env(area, git=git, seed_tree=seed_tree, preserve_index=False) as (op_env, layout):
        inv = _git_run(area, *_SAFE_GIT_FLAGS, "ls-files", "--others", "--ignored", "--exclude-standard", "-z", env=op_env)
    ignored = sorted({r for raw in inv.stdout.split(b"\0") if raw and (r := os.fsdecode(raw).rstrip("/"))})
    return ignored, str(layout["head_sha"] or "")


def find_changed_gitlinks(path: pathlib.Path, op_env: Dict[str, str]) -> List[str]:
    """Return tracked ``160000`` gitlink paths holding files, symlinks, special entries, or non-empty dirs."""
    ls_s = _git_run(path, *_SAFE_GIT_FLAGS, "ls-files", "-s", "-z", env=op_env).stdout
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


def safe_checkout_work(path: pathlib.Path, git: Optional[Mapping[str, Any]] = None, *, readonly: bool = False) -> Dict[str, Any]:
    """Host-safe checkout inspection matching ``body_candidate.checkout_work`` without host/child hooks or filters."""
    del readonly
    if _resolve_host_git_layout(path, git) is None:
        return {"tracked": [], "untracked": [], "ignored": [], "tip": "", "held_gitlinks": []}
    with host_git_capture_env(path, git=git, preserve_index=True) as (op_env, layout):
        status = _git_run(path, *_SAFE_GIT_FLAGS, "status", "--porcelain", "-z", "--untracked-files=all", "--no-renames", "--ignore-submodules=all", env=op_env).stdout
        inv = _git_run(path, *_SAFE_GIT_FLAGS, "ls-files", "--others", "--ignored", "--exclude-standard", "-z", env=op_env).stdout
        held_gitlinks = find_changed_gitlinks(path, op_env)
    tracked = [chunk[3:].decode("utf-8", "surrogateescape") for chunk in status.split(b"\0") if chunk and not chunk.startswith(b"??")]
    for rel in held_gitlinks:
        if rel not in tracked:
            tracked.append(rel)
    untracked = [chunk[3:].decode("utf-8", "surrogateescape") for chunk in status.split(b"\0") if chunk.startswith(b"??")]
    ignored = sorted({r for raw in inv.split(b"\0") if raw and (r := os.fsdecode(raw).rstrip("/"))})
    return {"tracked": tracked, "untracked": untracked, "ignored": ignored, "tip": str(layout["head_sha"] or ""), "held_gitlinks": held_gitlinks}


def _parse_staged_diverging(path: pathlib.Path, raw: bytes) -> List[str]:
    out: List[str] = []
    for chunk in raw.split(b"\0"):
        if len(chunk) <= 3 or chunk[0:1] in (b" ", b"?"):
            continue
        rel = chunk[3:].decode("utf-8", "surrogateescape")
        if chunk[1:2] != b" " or (chunk[0:1] == b"D" and os.path.lexists(path / rel)):
            out.append(rel)
    return out


def safe_staged_diverging_paths(path: pathlib.Path, git: Optional[Mapping[str, Any]] = None, *, readonly: bool = False) -> List[str]:
    del readonly
    if _resolve_host_git_layout(path, git) is None:
        return []
    with host_git_capture_env(path, git=git, preserve_index=True) as (op_env, _layout):
        raw = _git_run(path, *_SAFE_GIT_FLAGS, "status", "--porcelain", "-z", "--untracked-files=no", "--no-renames", "--ignore-submodules=all", env=op_env).stdout
    return _parse_staged_diverging(path, raw)


def safe_seat_release_probe(
    area: pathlib.Path, git: Optional[Mapping[str, Any]] = None, *, seed_tree: str = "", parent: str = "", is_git_tree: bool = False,
) -> Dict[str, Any]:
    """Run all read-only Git checks for seat release in a single ephemeral control ``GIT_DIR``."""
    from ouroboros import work_domain

    if _resolve_host_git_layout(area, git) is None:
        return {"ignored": [], "tip": "", "unanchored": None, "commit_header": [], "staged_paths": [], "staged_bytes": b""}
    with host_git_capture_env(area, git=git, preserve_index=True, include_refs=not bool(parent)) as (op_env, layout):
        tip = str(layout["head_sha"] or "")
        st_raw = _git_run(area, *_SAFE_GIT_FLAGS, "status", "--porcelain", "-z", "--untracked-files=no", "--no-renames", "--ignore-submodules=all", env=op_env).stdout
        staged_paths = _parse_staged_diverging(area, st_raw)
        staged_bytes = (
            _git_run(area, *_SAFE_GIT_FLAGS, "diff", "--binary", "--no-ext-diff", "--no-textconv", "--no-color", "--ignore-submodules=all", "--cached", "HEAD", env=op_env).stdout
            if (staged_paths and tip) else b""
        )
        unanchored: Optional[int] = None
        commit_header: List[str] = []
        if not parent and tip:
            unanchored = int(_git_run(area, *_SAFE_GIT_FLAGS, "rev-list", "--count", tip, "--not", "--branches", env=op_env).stdout.strip() or "0")
            if unanchored == 1 and is_git_tree:
                commit_header = _git_run(area, *_SAFE_GIT_FLAGS, "show", "-s", "--no-show-signature", "--format=%T%n%P%n%s", tip, env=op_env).stdout.decode("utf-8", "replace").splitlines()
        seed_idx = pathlib.Path(op_env["GIT_INDEX_FILE"]).with_name("index.seed")
        _write_ctrl_bytes(seed_idx, b"", work_domain.is_work(area), mode=0o600)
        ign_env = {**op_env, "GIT_INDEX_FILE": str(seed_idx)}
        _populate_seed_index(area, ign_env, seed_tree, tip)
        inv = _git_run(area, *_SAFE_GIT_FLAGS, "ls-files", "--others", "--ignored", "--exclude-standard", "-z", env=ign_env)
        ignored = sorted({r for raw in inv.stdout.split(b"\0") if raw and (r := os.fsdecode(raw).rstrip("/"))})
    return {"ignored": ignored, "tip": tip, "unanchored": unanchored, "commit_header": commit_header, "staged_paths": staged_paths, "staged_bytes": staged_bytes}


def safe_work_fingerprint_index(path: pathlib.Path, git: Optional[Mapping[str, Any]] = None) -> bytes:
    if _resolve_host_git_layout(path, git) is None:
        return b""
    with host_git_capture_env(path, git=git, preserve_index=True) as (op_env, _layout):
        return _git_run(path, *_SAFE_GIT_FLAGS, "ls-files", "-s", "-z", env=op_env).stdout


def safe_index_path(path: pathlib.Path, git: Optional[Mapping[str, Any]] = None) -> Optional[pathlib.Path]:
    layout = _resolve_host_git_layout(path, git)
    return (layout["admin_dir"] / "index") if layout and layout.get("admin_dir") else None


def safe_git_diffs(path: pathlib.Path, exclude_paths: Iterable[str] = (), *, git: Optional[Mapping[str, Any]] = None) -> Tuple[bytes, bytes, bytes]:
    if _resolve_host_git_layout(path, git) is None:
        return b"", b"", b""
    ps = ["--", ".", *(f":(exclude,literal){rel}" for rel in sorted(exclude_paths))] if exclude_paths else []
    diff_flags = (*_SAFE_GIT_FLAGS, "diff", "--binary", "--no-ext-diff", "--no-textconv", "--no-color", "--ignore-submodules=all")
    with host_git_capture_env(path, git=git, preserve_index=True) as (op_env, _layout):
        return (
            _git_run(path, *diff_flags, "HEAD", *ps, env=op_env).stdout,
            _git_run(path, *diff_flags, "--cached", "HEAD", *ps, env=op_env).stdout,
            _git_run(path, *diff_flags, *ps, env=op_env).stdout,
        )


def safe_has_diff(path: pathlib.Path, *, git: Optional[Mapping[str, Any]] = None) -> bool:
    if _resolve_host_git_layout(path, git) is None:
        return False
    flags = (*_SAFE_GIT_FLAGS, "diff", "--quiet", "--no-ext-diff", "--no-textconv", "--ignore-submodules=all")
    with host_git_capture_env(path, git=git, preserve_index=True) as (op_env, _layout):
        return (
            _git_run(path, *flags, "HEAD", env=op_env, check=False).returncode != 0
            or _git_run(path, *flags, "--cached", "HEAD", env=op_env, check=False).returncode != 0
        )


def safe_seat_unanchored_count(area: pathlib.Path, tip: str, *, git: Optional[Mapping[str, Any]] = None) -> int:
    with host_git_capture_env(area, git=git, include_refs=True) as (op_env, _layout):
        return int(_git_run(area, *_SAFE_GIT_FLAGS, "rev-list", "--count", tip, "--not", "--branches", env=op_env).stdout.strip() or "0")


def safe_commit_header(area: pathlib.Path, tip: str, *, git: Optional[Mapping[str, Any]] = None) -> List[str]:
    with host_git_capture_env(area, git=git) as (op_env, _layout):
        return _git_run(area, *_SAFE_GIT_FLAGS, "show", "-s", "--no-show-signature", "--format=%T%n%P%n%s", tip, env=op_env).stdout.decode("utf-8", "replace").splitlines()


def capture_git_commits(
    path: pathlib.Path, commit_base: str, tip: str, env: Optional[Dict[str, str]] = None, *, git: Optional[Mapping[str, Any]] = None,
) -> Tuple[bytes, bytes, List[str]]:
    """Capture unpushed commit patches and (for merge/patchless ranges) a verified bundle under host-owned Git."""
    del env  # Always execute strictly inside host_git_capture_env, never child config.
    from ouroboros import work_domain

    if not commit_base:
        return b"", b"", []
    rev_spec = "HEAD" if commit_base == "__root__" else f"{commit_base}..HEAD"
    with host_git_capture_env(path, git=git) as (op_env, _layout):
        count = int(_git_run(path, *_SAFE_GIT_FLAGS, "rev-list", "--count", rev_spec, env=op_env).stdout.strip() or "0")
        if count == 0:
            return b"", b"", []
        fp_flags = (*_SAFE_GIT_FLAGS, "format-patch", "--stdout", "--binary", "--no-ext-diff", "--no-textconv", "--no-show-signature")
        fp_args = ("--root", "HEAD") if commit_base == "__root__" else (rev_spec,)
        res = _git_run(path, *fp_flags, *fp_args, env=op_env, check=False)
        if res.returncode != 0:
            raise ResidualCaptureRefused("commits_unprotected", f"format-patch failed for {rev_spec}")
        commits_bytes = res.stdout
        if len(commits_bytes) > _MAX_COMMIT_CAPTURE_BYTES:
            raise ResidualCaptureRefused("commits_unprotected", f"commit patches exceed size bound ({rev_spec})")
        merges = _git_run(path, *_SAFE_GIT_FLAGS, "rev-list", "--merges", rev_spec, env=op_env).stdout.strip()
        bundle_bytes = b""
        covered_args: List[str] = ["HEAD"] if commit_base == "__root__" else [rev_spec]
        if merges or not commits_bytes:
            if not tip:
                raise ResidualCaptureRefused("commits_unprotected", f"missing HEAD tip for bundle capture ({rev_spec})")
            is_anc = (
                commit_base != "__root__"
                and _git_run(path, *_SAFE_GIT_FLAGS, "merge-base", "--is-ancestor", commit_base, "HEAD", env=op_env, check=False).returncode == 0
            )
            bundle_args = [f"^{commit_base}", "HEAD"] if is_anc else ["HEAD"]
            try:
                tmp_bundle = pathlib.Path(op_env["GIT_DIR"]).parent / "commits.bundle"
                b_res = _git_run(path, *_SAFE_GIT_FLAGS, "bundle", "create", str(tmp_bundle), *bundle_args, env=op_env, check=False)
                if b_res.returncode != 0:
                    raise ResidualCaptureRefused("commits_unprotected", f"bundle create failed for {rev_spec}")
                _git_run(path, *_SAFE_GIT_FLAGS, "bundle", "verify", str(tmp_bundle), env=op_env)
                heads = _git_run(path, *_SAFE_GIT_FLAGS, "bundle", "list-heads", str(tmp_bundle), env=op_env).stdout.decode("utf-8", "replace")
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
            if not bundle_bytes:
                raise ResidualCaptureRefused("commits_unprotected", f"empty bundle for {rev_spec}")
            covered_args = bundle_args
        return commits_bytes, bundle_bytes, covered_args


def _collect_raw_diff_oids(raw: bytes, oids: set[str], excl: set[str] = frozenset()) -> None:
    """Collect non-gitlink, non-zero object OIDs from ``--raw -z`` diff/log streams."""
    tokens = raw.split(b"\0")
    i = 0
    while i + 1 < len(tokens):
        hdr = tokens[i].lstrip(b"\n")
        if not hdr.startswith(b":"):
            i += 1
            continue
        rpath = os.fsdecode(tokens[i + 1])
        i += 2
        parts = hdr[1:].decode("ascii", "replace").split()
        if len(parts) < 4 or rpath in excl:
            continue
        for mode, oid in ((parts[0], parts[2]), (parts[1], parts[3])):
            if mode not in ("000000", "160000") and _HEX_SHA_RE.match(oid) and set(oid) != {"0"}:
                oids.add(oid)


def _run_git_bytes(area: pathlib.Path, args: Iterable[str], env: Dict[str, str], *, timeout: int = 300) -> bytes:
    return _git_run(area, *_SAFE_GIT_FLAGS, *args, env=env, check=True, timeout=timeout).stdout


def scan_git_objects_for_secrets(
    area: pathlib.Path, rev_args: Iterable[str], secret_values: Any,
    *, git: Optional[Mapping[str, Any]] = None, include_staged_exclude: Optional[Iterable[str]] = None,
) -> bool:
    """Stream commits, trees, preimages, and blobs across ``rev_args`` + staged deltas via ``scan_git_objects_batch``."""
    if not secret_values:
        return False
    rev_list = list(rev_args or ())
    if not rev_list and include_staged_exclude is None:
        return False
    from ouroboros import delegate_named_evidence

    excl = set(include_staged_exclude or ())
    try:
        with host_git_capture_env(area, git=git, preserve_index=(include_staged_exclude is not None)) as (op_env, layout):
            oids: set[str] = set()
            if rev_list:
                obj_raw = _run_git_bytes(area, ("rev-list", "--objects", *rev_list), op_env).decode("utf-8", "replace")
                for line in obj_raw.splitlines():
                    tok = line.split(None, 1)[0] if line else ""
                    if _HEX_SHA_RE.match(tok):
                        oids.add(tok)
                # Include deleted/modified preimage blobs from ^base so reverse binary/text patch hunks are screened too.
                log_raw = _run_git_bytes(
                    area, ("log", "--format=", "--raw", "--no-abbrev", "-z", "--no-renames", "--no-show-signature", "-m", *rev_list), op_env,
                )
                _collect_raw_diff_oids(log_raw, oids)
            if include_staged_exclude is not None:
                diff_cmds = [("diff", "--cached", "--raw", "--no-abbrev", "-z", "--no-renames", "--ignore-submodules=all", "HEAD")] if layout.get("head_sha") else []
                diff_cmds.append(("diff", "--raw", "--no-abbrev", "-z", "--no-renames", "--ignore-submodules=all"))
                for d_cmd in diff_cmds:
                    _collect_raw_diff_oids(_run_git_bytes(area, d_cmd, op_env), oids, excl)
            if not oids:
                return False
            return bool(delegate_named_evidence.scan_git_objects_batch(
                area, sorted(oids), op_env, secret_values, flags=_SAFE_GIT_FLAGS, expect_blob=False, short_circuit=True,
            ))
    except ResidualCaptureRefused:
        raise
    except Exception as exc:
        raise ResidualCaptureRefused("installation_secret", f"could not prove git object secret safety: {exc}") from exc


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
    root: pathlib.Path, rel: str, stage_path: pathlib.Path, secret_values: Any,
) -> Dict[str, Any]:
    """Inspect ``rel`` via held parent descriptor and stage regular files once with ``SecretScan``."""
    from ouroboros import confined_files as cf
    from ouroboros.secret_masking import SecretScan

    parts = _workspace_rel_parts(rel)
    try:
        with cf.confined_directory(root, parts[:-1]) as directory:
            st = _lstat_confined_leaf(directory, root, parts)
            if stat.S_ISDIR(st.st_mode):
                raise ResidualCaptureRefused("nested_repository", f"nested repository or directory cannot be captured: {rel}")
            if stat.S_ISLNK(st.st_mode):
                target_link = _readlink_confined_leaf(directory, root, parts)
                return {"type": "symlink", "target": target_link, "fp_token": b"L" + os.fsencode(target_link)}
            if not stat.S_ISREG(st.st_mode):
                raise ResidualCaptureRefused("capture_unproven", f"special file cannot be captured: {rel}")
            fh, opened_st = directory.open(parts[-1])
            with fh:
                mode_bits = stat.S_IMODE(opened_st.st_mode)
                scan = SecretScan(secret_values) if secret_values else None
                hasher, size, secret_hit = hashlib.sha256(), 0, False
                fd = os.open(stage_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                dst_open = os.fdopen(fd, "wb")
                try:
                    while block := fh.read(1 << 20):
                        hasher.update(block)
                        size += len(block)
                        if not secret_hit and scan is not None:
                            scan.write(block)
                            if scan.found:
                                secret_hit = True
                                dst_open.close()
                                with contextlib.suppress(OSError):
                                    stage_path.unlink()
                                continue
                        if not secret_hit:
                            dst_open.write(block)
                except Exception:
                    with contextlib.suppress(Exception):
                        dst_open.close()
                    with contextlib.suppress(OSError):
                        stage_path.unlink()
                    raise
                if not secret_hit:
                    dst_open.close()
                fp_token = f"F:{mode_bits}:{size}:{hasher.hexdigest()}".encode("ascii")
                if secret_hit:
                    return {"type": "omitted_installation_secret", "fp_token": fp_token}
                return {
                    "type": "file",
                    "mode": mode_bits,
                    "stage_file": stage_path,
                    "sha256": hasher.hexdigest(),
                    "size": size,
                    "fp_token": fp_token,
                }
    except FileNotFoundError:
        return {"type": "missing", "fp_token": b"M"}
    except ResidualCaptureRefused:
        raise
    except OSError as exc:
        raise ResidualCaptureRefused("capture_unproven", f"unsafe workspace path {rel}: {exc}") from exc


def update_digest_for_workspace_path(root: pathlib.Path, rel: str, digest: Any) -> None:
    """Fold confined descriptor-verified type/mode/size/hash of ``rel`` into ``digest``."""
    from ouroboros import confined_files as cf

    parts = _workspace_rel_parts(rel)
    digest.update(rel.encode("utf-8", "surrogateescape") + b"\0")
    try:
        with cf.confined_directory(root, parts[:-1]) as directory:
            st = _lstat_confined_leaf(directory, root, parts)
            if stat.S_ISLNK(st.st_mode):
                digest.update(b"L" + os.fsencode(_readlink_confined_leaf(directory, root, parts)))
            elif stat.S_ISDIR(st.st_mode):
                digest.update(b"D")
            elif not stat.S_ISREG(st.st_mode):
                digest.update(b"X")
            else:
                fh, opened_st = directory.open(parts[-1])
                with fh:
                    hasher, size = hashlib.sha256(), 0
                    while block := fh.read(1 << 20):
                        hasher.update(block)
                        size += len(block)
                    digest.update(f"F:{stat.S_IMODE(opened_st.st_mode)}:{size}:{hasher.hexdigest()}".encode("ascii"))
    except FileNotFoundError:
        digest.update(b"M")
    except OSError as exc:
        digest.update(f"E:{exc.errno}".encode("ascii", "replace"))
