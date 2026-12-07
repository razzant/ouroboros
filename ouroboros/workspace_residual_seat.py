"""Review-seat release verification, remote/ordinary-file checks, and seat residual capture."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import pathlib
import sqlite3
import stat
import subprocess
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ouroboros import utils
from ouroboros.delegate_start_instructions import EVIDENCE_DIRNAME
from ouroboros.workspace_residual import (
    CAPTURE_UNPROVEN,
    RESIDUAL_CATEGORY,
    STANDARD_CACHE_DIRS,
    _container_target,
    _has_installation_secrets,
    _put_verified_bytes,
    capture_workspace_to_container,
    classify_ignored_paths,
)
from ouroboros.workspace_residual_git import (
    _SAFE_GIT_FLAGS,
    ResidualCaptureRefused,
    _git_run,
    _parse_staged_diverging,
    _populate_seed_index,
    _resolve_host_git_layout,
    _write_ctrl_bytes,
    capture_git_commits,
    find_changed_gitlinks,
    host_git_capture_env,
    safe_checkout_work,
    safe_has_diff,
    scan_git_objects_for_secrets,
)

log = logging.getLogger(__name__)
_IGNORED_EVIDENCE_DIRS = (".review-drive",)
_EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


def _same_bytes(left: pathlib.Path, right: pathlib.Path) -> bool:
    def _open_reg(path: pathlib.Path) -> Any:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0))
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode) or path.is_symlink():
                raise OSError(f"{path} is not a regular file")
            return os.fdopen(fd, "rb")
        except BaseException:
            os.close(fd)
            raise

    with _open_reg(left) as one, _open_reg(right) as two:
        for chunk in iter(lambda: one.read(1 << 20), b""):
            if chunk != two.read(1 << 20):
                return False
        return not two.read(1)


def _capture_dir(home: pathlib.Path, marker: Mapping[str, Any]) -> pathlib.Path:
    capture_id = str(marker.get("capture_id") or "")
    if capture_id and (len(capture_id) != 32 or any(c not in "0123456789abcdef" for c in capture_id)):
        raise ValueError("invalid checking evidence capture identity")
    return home / (f"evidence-{capture_id}" if capture_id else "evidence")


def safe_seat_ignored_and_tip(
    area: pathlib.Path, git: Optional[Mapping[str, Any]] = None, *, seed_tree: str = "",
) -> Tuple[List[str], str]:
    """Inspect a checking area's ignored paths and HEAD tip without consulting child ``.git/config``/index."""
    if _resolve_host_git_layout(area, git) is None:
        return [], ""
    with host_git_capture_env(area, git=git, seed_tree=seed_tree, preserve_index=False) as (op_env, layout):
        inv = _git_run(area, *_SAFE_GIT_FLAGS, "ls-files", "--others", "--ignored", "--exclude-standard", "-z", env=op_env)
    ignored = sorted({r for raw in inv.stdout.split(b"\0") if raw and (r := os.fsdecode(raw).rstrip("/"))})
    return ignored, str(layout["head_sha"] or "")


def safe_seat_unanchored_count(area: pathlib.Path, tip: str, *, git: Optional[Mapping[str, Any]] = None) -> int:
    with host_git_capture_env(area, git=git, include_refs=True) as (op_env, _layout):
        return int(_git_run(area, *_SAFE_GIT_FLAGS, "rev-list", "--count", tip, "--not", "--branches", env=op_env).stdout.strip() or "0")


def safe_commit_header(area: pathlib.Path, tip: str, *, git: Optional[Mapping[str, Any]] = None) -> List[str]:
    with host_git_capture_env(area, git=git) as (op_env, _layout):
        return _git_run(
            area, *_SAFE_GIT_FLAGS, "show", "-s", "--no-show-signature", "--format=%T%n%P%n%s", tip, env=op_env,
        ).stdout.decode("utf-8", "replace").splitlines()


def safe_seat_release_probe(
    area: pathlib.Path, git: Optional[Mapping[str, Any]] = None, *, seed_tree: str = "", parent: str = "",
    is_git_tree: bool = False, check_tree: str = "", delta_patch: bytes = b"",
    diff_gaps: Sequence[str] = (), top_exclude_dirs: Sequence[str] = (),
) -> Dict[str, Any]:
    """Run all read-only Git checks for seat release in a single ephemeral control ``GIT_DIR``."""
    from ouroboros import work_domain

    if _resolve_host_git_layout(area, git) is None:
        return {"ignored": [], "tip": "", "unanchored": None, "commit_header": [], "staged_paths": [],
                "staged_bytes": b"", "staged_base": "", "after_modified": False, "after_untracked": [], "after_gitlinks": []}
    with host_git_capture_env(area, git=git, preserve_index=True, include_refs=not bool(parent)) as (op_env, layout):
        is_work = work_domain.is_work(area)
        tip = str(layout["head_sha"] or "")
        unanchored: Optional[int] = None
        commit_header: List[str] = []
        if not parent and tip:
            unanchored = int(_git_run(area, *_SAFE_GIT_FLAGS, "rev-list", "--count", tip, "--not", "--branches", env=op_env).stdout.strip() or "0")
            if unanchored == 1 and is_git_tree:
                commit_header = _git_run(area, *_SAFE_GIT_FLAGS, "show", "-s", "--no-show-signature", "--format=%T%n%P%n%s", tip, env=op_env).stdout.decode("utf-8", "replace").splitlines()
        no_seat_commits = bool(tip) and (
            (bool(parent) and tip == parent)
            or (not parent and (unanchored == 0 or (unanchored == 1 and is_git_tree and commit_header == [_EMPTY_TREE, "", "ouroboros: empty base of a review seat"])))
        )
        if no_seat_commits and seed_tree:
            staged_base = str(seed_tree)
            c_raw = _git_run(area, *_SAFE_GIT_FLAGS, "diff", "--cached", "--name-only", "-z", "--no-renames", "--ignore-submodules=all", staged_base, env=op_env).stdout
            cached_changed = {os.fsdecode(r) for r in c_raw.split(b"\0") if r}
            staged_paths_set: set[str] = set()
            if cached_changed:
                _git_run(area, *_SAFE_GIT_FLAGS, "update-index", "-q", "--ignore-submodules", "--refresh", env=op_env, check=False)
                w_raw = _git_run(area, *_SAFE_GIT_FLAGS, "diff-files", "--name-only", "-z", "--ignore-submodules=all", env=op_env).stdout
                wt_div = {os.fsdecode(r) for r in w_raw.split(b"\0") if r}
                staged_paths_set |= (cached_changed & wt_div)
                d_raw = _git_run(area, *_SAFE_GIT_FLAGS, "diff", "--cached", "--diff-filter=D", "--name-only", "-z", "--no-renames", "--ignore-submodules=all", staged_base, env=op_env).stdout
                staged_paths_set |= {p for r in d_raw.split(b"\0") if r and os.path.lexists(area / (p := os.fsdecode(r)))}
            staged_paths = sorted(staged_paths_set)
            staged_bytes = (
                _git_run(area, *_SAFE_GIT_FLAGS, "diff", "--binary", "--no-ext-diff", "--no-textconv", "--no-color", "--ignore-submodules=all", "--cached", staged_base, env=op_env).stdout
                if staged_paths else b""
            )
        else:
            staged_base = "HEAD" if tip else ""
            st_raw = _git_run(area, *_SAFE_GIT_FLAGS, "status", "--porcelain", "-z", "--untracked-files=no", "--no-renames", "--ignore-submodules=all", env=op_env).stdout
            staged_paths = _parse_staged_diverging(area, st_raw)
            staged_bytes = (
                _git_run(area, *_SAFE_GIT_FLAGS, "diff", "--binary", "--no-ext-diff", "--no-textconv", "--no-color", "--ignore-submodules=all", "--cached", "HEAD", env=op_env).stdout
                if (staged_paths and tip) else b""
            )
        seed_idx = pathlib.Path(op_env["GIT_INDEX_FILE"]).with_name("index.seed")
        _write_ctrl_bytes(seed_idx, b"", is_work, mode=0o600)
        ign_env = {**op_env, "GIT_INDEX_FILE": str(seed_idx)}
        _populate_seed_index(area, ign_env, seed_tree, tip)
        inv = _git_run(area, *_SAFE_GIT_FLAGS, "ls-files", "--others", "--ignored", "--exclude-standard", "-z", env=ign_env)
        ignored = sorted({r for raw in inv.stdout.split(b"\0") if raw and (r := os.fsdecode(raw).rstrip("/"))})
        after_modified = False
        after_untracked: List[str] = []
        after_gitlinks: List[str] = []
        if check_tree:
            after_idx = seed_idx.with_name("index.after")
            _write_ctrl_bytes(after_idx, b"", is_work, mode=0o600)
            after_env = {**op_env, "GIT_INDEX_FILE": str(after_idx)}
            _git_run(area, *_SAFE_GIT_FLAGS, "read-tree", str(check_tree), env=after_env)
            if delta_patch:
                ctrl_patch = seed_idx.with_name("delta.patch")
                _write_ctrl_bytes(ctrl_patch, delta_patch, is_work, mode=0o600)
                patch_arg = work_domain.container_path(ctrl_patch) if is_work else str(ctrl_patch)
                _git_run(area, *_SAFE_GIT_FLAGS, "apply", "--cached", "--binary", "--whitespace=nowarn", patch_arg, env=after_env)
            _git_run(area, *_SAFE_GIT_FLAGS, "update-index", "-q", "--ignore-submodules", "--refresh", env=after_env, check=False)
            ps = ["--", ".", *(f":(exclude,literal){rel}" for rel in sorted(set(diff_gaps)))] if diff_gaps else []
            diff_res = _git_run(
                area, *_SAFE_GIT_FLAGS, "diff-files", "--quiet", "--no-ext-diff", "--no-textconv", "--ignore-submodules=all", *ps,
                env=after_env, check=False,
            )
            after_modified = diff_res.returncode != 0
            oth_args = ["ls-files", "--others", "--exclude-standard", "-z"]
            oth_args.extend(arg for name in sorted(set(top_exclude_dirs)) for arg in (f"--exclude=/{name}/", f"--exclude=/{name}"))
            oth_raw = _git_run(area, *_SAFE_GIT_FLAGS, *oth_args, env=after_env).stdout
            after_untracked = sorted({os.fsdecode(raw) for raw in oth_raw.split(b"\0") if raw})
            after_gitlinks = find_changed_gitlinks(area, after_env)
    return {"ignored": ignored, "tip": tip, "unanchored": unanchored, "commit_header": commit_header,
            "staged_paths": staged_paths, "staged_bytes": staged_bytes, "staged_base": staged_base,
            "after_modified": after_modified, "after_untracked": after_untracked, "after_gitlinks": after_gitlinks}


def is_remote_standard_cache_entry(rel: str) -> bool:
    """True only when a remote-only ignored entry sits under a structurally standard cache folder."""
    s = str(rel or "").lstrip("/")
    parts = pathlib.PurePosixPath(s.rstrip("/")).parts
    if not parts or any(p in ("", ".", "..") for p in parts):
        return False
    dirs = parts if s.endswith("/") else parts[:-1]
    return any(seg in STANDARD_CACHE_DIRS for seg in dirs)


def unverified_remote_ignored(ignored: Iterable[str], area: pathlib.Path, excluded: Iterable[str]) -> List[str]:
    """Return remote-only ignored paths that were not structurally verified as rebuildable caches."""
    excl = set(excluded)
    unverified: List[str] = []
    for rel in sorted(set(ignored or ())):
        r = str(rel).rstrip("/")
        if not r or r.split("/", 1)[0] in excl or os.path.lexists(area / r):
            continue
        if not is_remote_standard_cache_entry(rel):
            unverified.append(str(rel))
    return unverified


def _raise_walk(exc: OSError) -> None:
    raise exc


def _file_matches_secret_gap(path: pathlib.Path, st: os.stat_result, gap: Mapping[str, Any], secrets: Sequence[bytes]) -> bool:
    """Confirm regular ``INSTALLATION_SETTINGS_GAP`` file still matches recorded size and carries an installation secret."""
    from ouroboros.secret_masking import SecretScan

    exp_size = gap.get("size")
    if exp_size is not None and int(st.st_size) != int(exp_size):
        return False
    if not secrets:
        return False
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode) or (fst.st_dev, fst.st_ino) != (st.st_dev, st.st_ino):
            return False
        scan = SecretScan(secrets)
        with os.fdopen(fd, "rb", closefd=False) as fh:
            scan.read_from(fh)
        return bool(scan.found) and (exp_size is None or int(scan.size) == int(exp_size))
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)


def _verify_named_evidence_matches_receipt(area: pathlib.Path, receipt: Mapping[str, Any]) -> bool:
    from ouroboros import delegate_named_evidence
    from ouroboros.secret_masking import installation_secret_bytes

    ev_dir = str(receipt.get("evidence_dir") or "")
    ev_files = (pathlib.Path(ev_dir) / "files") if ev_dir else None
    expected = {str(e["path"]): int(e["size"]) for e in (receipt.get("named_evidence") or ()) if isinstance(e, dict) and e.get("path")}
    gap_entries = {
        str(g.get("path") or ""): g
        for g in (receipt.get("gaps") or ()) if isinstance(g, dict) and g.get("path")
    }
    gap_reasons = {rel: str(g.get("reason") or "") for rel, g in gap_entries.items()}
    secrets: Optional[Sequence[bytes]] = None
    ev_root = area / EVIDENCE_DIRNAME
    try:
        root_st = ev_root.lstat()
    except FileNotFoundError:
        return not expected
    except OSError:
        return False
    if delegate_named_evidence._linked_stat(root_st) or not stat.S_ISDIR(root_st.st_mode):
        reason = gap_reasons.get(EVIDENCE_DIRNAME, "")
        return not expected and bool(reason) and reason != delegate_named_evidence.INSTALLATION_SETTINGS_GAP
    seen_files: set[str] = set()
    try:
        for current, dirs, files in os.walk(ev_root, onerror=_raise_walk, followlinks=False):
            for name in list(dirs) + files:
                p = pathlib.Path(current) / name
                st = p.lstat()
                rel = p.relative_to(area).as_posix()
                if delegate_named_evidence._linked_stat(st) or (not stat.S_ISDIR(st.st_mode) and not stat.S_ISREG(st.st_mode)):
                    if name in dirs:
                        dirs.remove(name)
                    reason = gap_reasons.get(rel, "")
                    if not reason or reason == delegate_named_evidence.INSTALLATION_SETTINGS_GAP:
                        return False
                elif stat.S_ISREG(st.st_mode):
                    if gap_reasons.get(rel) == delegate_named_evidence.INSTALLATION_SETTINGS_GAP:
                        if secrets is None:
                            secrets = installation_secret_bytes()
                        if not _file_matches_secret_gap(p, st, gap_entries[rel], secrets):
                            return False
                        continue
                    if (rel not in expected or st.st_size != expected[rel]
                            or ev_files is None or not (ev_files / rel).is_file() or not _same_bytes(ev_files / rel, p)):
                        return False
                    seen_files.add(rel)
    except OSError:
        return False
    return seen_files == set(expected)


def _is_evidence_path(rel: str) -> bool:
    return rel == EVIDENCE_DIRNAME or rel.startswith(f"{EVIDENCE_DIRNAME}/")


def _verify_directory_seat_matches_receipt(area: pathlib.Path, source: Mapping[str, Any], receipt: Mapping[str, Any]) -> bool:
    from ouroboros import delegate_named_evidence
    from ouroboros.secret_masking import installation_secret_bytes

    view = pathlib.Path(str(source.get("view") or ""))
    entries = receipt.get("entries")
    if not view.is_dir() or not isinstance(entries, dict):
        return False
    gap_entries = {
        rel: g
        for g in (receipt.get("gaps") or ())
        if isinstance(g, dict) and (rel := str(g.get("path") or "")) and not _is_evidence_path(rel)
    }
    gap_reasons = {rel: str(g.get("reason") or "") for rel, g in gap_entries.items()}
    secrets: Optional[Sequence[bytes]] = None
    ev_dir = str(receipt.get("evidence_dir") or "")
    ev_files = (pathlib.Path(ev_dir) / "files") if ev_dir else None
    seen: set[str] = set()
    try:
        for current, dirs, files in os.walk(area, onerror=_raise_walk, followlinks=False):
            in_area_root = pathlib.Path(current) == area
            if in_area_root and EVIDENCE_DIRNAME in dirs:
                dirs.remove(EVIDENCE_DIRNAME)
            for name in list(dirs) + files:
                if in_area_root and name == EVIDENCE_DIRNAME:
                    continue
                p = pathlib.Path(current) / name
                rel = p.relative_to(area).as_posix()
                if _is_evidence_path(rel):
                    continue
                st = p.lstat()
                if rel in gap_reasons:
                    reason = gap_reasons[rel]
                    if delegate_named_evidence._linked_stat(st) or (not stat.S_ISDIR(st.st_mode) and not stat.S_ISREG(st.st_mode)):
                        if name in dirs:
                            dirs.remove(name)
                        if reason == delegate_named_evidence.INSTALLATION_SETTINGS_GAP:
                            return False
                    elif stat.S_ISREG(st.st_mode):
                        if reason != delegate_named_evidence.INSTALLATION_SETTINGS_GAP:
                            return False
                        if secrets is None:
                            secrets = installation_secret_bytes()
                        if not _file_matches_secret_gap(p, st, gap_entries[rel], secrets):
                            return False
                    else:
                        return False
                    seen.add(rel)
                    continue
                seen.add(rel)
                exp = entries[rel].get("after") if rel in entries else None
                if rel in entries and exp is None:
                    return False
                if delegate_named_evidence._linked_stat(st):
                    if name in dirs:
                        dirs.remove(name)
                    if not os.path.islink(p):
                        return False
                    if rel in entries:
                        if exp.get("kind") != "symlink" or exp.get("target") != os.readlink(p):
                            return False
                    else:
                        vp = view / rel
                        try:
                            vst = vp.lstat()
                        except OSError:
                            return False
                        if not stat.S_ISLNK(vst.st_mode) or os.readlink(vp) != os.readlink(p):
                            return False
                elif stat.S_ISDIR(st.st_mode):
                    if rel in entries:
                        if exp.get("kind") != "directory" or exp.get("mode") != stat.S_IMODE(st.st_mode):
                            return False
                    else:
                        vp = view / rel
                        try:
                            vst = vp.lstat()
                        except OSError:
                            return False
                        if not stat.S_ISDIR(vst.st_mode) or stat.S_IMODE(vst.st_mode) != stat.S_IMODE(st.st_mode):
                            return False
                elif stat.S_ISREG(st.st_mode):
                    if rel in entries:
                        if exp.get("kind") != "file" or exp.get("size") != st.st_size or exp.get("mode") != stat.S_IMODE(st.st_mode):
                            return False
                        if ev_files is None or not (ev_files / rel).is_file() or not _same_bytes(ev_files / rel, p):
                            return False
                    else:
                        vp = view / rel
                        try:
                            vst = vp.lstat()
                        except OSError:
                            return False
                        if not stat.S_ISREG(vst.st_mode) or vst.st_size != st.st_size or stat.S_IMODE(vst.st_mode) != stat.S_IMODE(st.st_mode):
                            return False
                        if not _same_bytes(vp, p):
                            return False
                else:
                    return False
        view_paths: set[str] = set()
        for current, dirs, files in os.walk(view, onerror=_raise_walk, followlinks=False):
            in_view_root = pathlib.Path(current) == view
            if in_view_root and EVIDENCE_DIRNAME in dirs:
                dirs.remove(EVIDENCE_DIRNAME)
            for name in list(dirs) + files:
                if in_view_root and name == EVIDENCE_DIRNAME:
                    continue
                p = pathlib.Path(current) / name
                if delegate_named_evidence._linked_stat(p.lstat()) and name in dirs:
                    dirs.remove(name)
                rel_v = p.relative_to(view).as_posix()
                if not _is_evidence_path(rel_v):
                    view_paths.add(rel_v)
    except OSError:
        return False
    deleted = {rel for rel, d in entries.items() if not _is_evidence_path(rel) and isinstance(d, dict) and d.get("after") is None}
    created_or_kept = {rel for rel, d in entries.items() if not _is_evidence_path(rel) and isinstance(d, dict) and d.get("after") is not None}
    expected_present = ((view_paths - deleted) | created_or_kept) - set(gap_reasons)
    return expected_present <= seen


def _verify_seat_matches_receipt(
    area: pathlib.Path, source: Mapping[str, Any], git_meta: Optional[Mapping[str, Any]],
    receipt: Mapping[str, Any], excl: Iterable[str], probe: Optional[Mapping[str, Any]],
) -> bool:
    from ouroboros import delegate_named_evidence

    if receipt.get("auto_captured"):
        return True
    if "named_evidence" not in receipt and not any(k in receipt for k in ("entries", "patch_sha256", "after_tree", "retained_bytes")):
        return True
    if not _verify_named_evidence_matches_receipt(area, receipt):
        return False
    kind = str(source.get("kind") or "")
    if kind == "git_tree":
        disclosed_gaps = {
            str(g.get("path") or "") for g in (receipt.get("gaps") or ())
            if isinstance(g, dict) and g.get("reason") in ("unsupported_entry_type", delegate_named_evidence.INSTALLATION_SETTINGS_GAP) and g.get("path")
        }
        gitlink_gaps = {
            str(g.get("path") or "") for g in (receipt.get("gaps") or ())
            if isinstance(g, dict) and g.get("reason") in ("nested_git_worktree_not_captured", "unsupported_entry_type", delegate_named_evidence.INSTALLATION_SETTINGS_GAP) and g.get("path")
        }
        if probe is not None and source.get("tree"):
            remaining = [u for u in (probe.get("after_untracked") or ()) if u not in disclosed_gaps]
            remaining_gitlinks = [gl for gl in (probe.get("after_gitlinks") or ()) if gl not in gitlink_gaps]
            return not probe.get("after_modified") and not remaining and not remaining_gitlinks
        work = safe_checkout_work(area, git_meta)
        excl_set = set(excl)
        return not work.get("tracked") and not [u for u in (work.get("untracked") or ()) if u.split("/", 1)[0] not in excl_set and u not in disclosed_gaps]
    if kind == "directory":
        return _verify_directory_seat_matches_receipt(area, source, receipt)
    if kind == "workspace":
        return True
    return False


def verify_seat_ignored_before_release(
    data_root: pathlib.Path, task_id: str, area: pathlib.Path, home: pathlib.Path, ignored: List[str],
    *, receipt: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Before removing a receipted seat, verify live ignored/cache/commit/working custody in ``sources.sqlite``."""
    from ouroboros import delegate_named_evidence, secret_masking, task_source_store as tss
    from ouroboros.workspace_patch_rules import _ANY_SEGMENT_EXCLUDE_DIRS, _TOP_LEVEL_EXCLUDE_DIRS

    if not (area.exists() or area.is_symlink()):
        return True
    if area.is_symlink():
        return False
    try:
        marker = json.loads((home / "checking.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        marker = {}
    except (OSError, ValueError):
        return False
    git_meta = marker.get("git") if isinstance(marker.get("git"), dict) else None
    source = marker.get("source") if isinstance(marker.get("source"), dict) else {}
    cap_id = str(marker.get("capture_id") or "")
    if (area / ".git").is_symlink() and not (git_meta and git_meta.get("objects")):
        return False
    is_git_seat = bool(git_meta and git_meta.get("objects")) or source.get("kind") == "git_tree"
    excl = {EVIDENCE_DIRNAME, *_IGNORED_EVIDENCE_DIRS}
    is_remote = bool(marker.get("remote"))
    if is_remote and unverified_remote_ignored(ignored, area, excl):
        return False
    remote_caches = sorted({
        r for rel in (ignored or ())
        if (r := str(rel).rstrip("/")) and r.split("/", 1)[0] not in excl and not os.path.lexists(area / r)
    }) if is_remote else []
    cands = {r for rel in (ignored or ()) if (r := rel.rstrip("/")) and r.split("/", 1)[0] not in excl and os.path.lexists(area / r)}
    has_git_dir = is_git_seat and ((area / ".git").exists() or (area / ".git").is_symlink() or bool(git_meta and git_meta.get("objects")))
    probe: Optional[Dict[str, Any]] = None
    if has_git_dir:
        check_tree = ""
        delta_patch = b""
        diff_gaps: List[str] = []
        if receipt is not None and not receipt.get("auto_captured") and source.get("kind") == "git_tree" and source.get("tree"):
            check_tree = str(source.get("tree") or "")
            diff_gaps = [
                str(g.get("path") or "") for g in (receipt.get("gaps") or ())
                if isinstance(g, dict) and g.get("reason") in (delegate_named_evidence.INSTALLATION_SETTINGS_GAP, "unsupported_entry_type") and g.get("path")
            ]
            if "patch_sha256" in receipt:
                ev_dir = str(receipt.get("evidence_dir") or "")
                p_file = (pathlib.Path(ev_dir) / "delta.patch") if ev_dir else None
                try:
                    if p_file is None or p_file.is_symlink():
                        return False
                    delta_patch = p_file.read_bytes()
                    if len(delta_patch) != int(receipt.get("patch_bytes") or 0) or hashlib.sha256(delta_patch).hexdigest() != str(receipt["patch_sha256"]):
                        return False
                except OSError:
                    return False
        try:
            probe = safe_seat_release_probe(
                area, git_meta, seed_tree=str(source.get("tree") or ""), parent=str(source.get("parent") or ""),
                is_git_tree=(source.get("kind") == "git_tree"), check_tree=check_tree, delta_patch=delta_patch,
                diff_gaps=diff_gaps, top_exclude_dirs=sorted(excl) if check_tree else (),
            )
        except Exception:
            return False
        if check_tree:
            kept_untracked: List[str] = []
            for u in probe["after_untracked"]:
                u_parts = pathlib.PurePosixPath(u).parts
                if u_parts and (u_parts[0] in _TOP_LEVEL_EXCLUDE_DIRS or any(seg in _ANY_SEGMENT_EXCLUDE_DIRS for seg in u_parts)):
                    if os.path.lexists(area / u):
                        cands.add(u.rstrip("/"))
                else:
                    kept_untracked.append(u)
            probe["after_untracked"] = kept_untracked
        cands.update(r for rel in probe["ignored"] if (r := rel.rstrip("/")) and r.split("/", 1)[0] not in excl and os.path.lexists(area / r))
    caches, non_cache = ([], []) if not cands else classify_ignored_paths(area, sorted(cands))
    if non_cache:
        return False
    if receipt is not None and not _verify_seat_matches_receipt(area, source, git_meta, receipt, excl, probe):
        return False
    tip = probe["tip"] if probe else ""
    commit_base = _seat_commit_base(area, {"tip": tip}, marker, probe=probe) if is_git_seat else ""
    if commit_base is None:
        return False
    commits_bytes, bundle_bytes = (b"", b"")
    staged_paths = probe["staged_paths"] if probe else []
    staged_bytes = probe["staged_bytes"] if probe else b""
    try:
        s_vals = secret_masking.installation_secret_bytes()
        rev_args: List[str] = []
        if commit_base:
            commits_bytes, bundle_bytes, rev_args = capture_git_commits(area, commit_base, tip, git=git_meta)
        if (_has_installation_secrets(commits_bytes, s_vals) or _has_installation_secrets(staged_bytes, s_vals)
                or _has_installation_secrets(os.fsencode(cap_id), s_vals)
                or scan_git_objects_for_secrets(area, rev_args, s_vals, git=git_meta, include_staged_exclude=(() if staged_paths else None), staged_base=(probe.get("staged_base") if probe else None))):
            return False
    except Exception:
        return False
    if caches or remote_caches or commits_bytes or bundle_bytes or staged_bytes:
        try:
            tag = hashlib.sha256(os.fsencode(f"seat:{home.name}:{area}:{cap_id}" if cap_id else f"seat:{home.name}:{area}")).hexdigest()[:12]
            tid, c_path = _container_target(data_root, task_id, f"{area}:seat-{tag}")
            r_bytes: Optional[bytes] = None
            if caches or remote_caches:
                released_list = [
                    *({"path": rel, "size": (area / rel).lstat().st_size if (area / rel).is_file() else 0} for rel in caches),
                    *({"path": rel, "size": 0, "remote_only": True} for rel in remote_caches),
                ]
                rc_doc = {"schema": 1, "policy": "fork_2a_rebuildable_caches", "path": str(area), "released_caches": released_list}
                r_bytes = (utils.json_dumps_utf8(rc_doc, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                if (_has_installation_secrets(r_bytes, s_vals)
                        or any(_has_installation_secrets(os.fsencode(rel), s_vals) for rel in [*caches, *remote_caches])):
                    return False
            totals = [0, 0, 0]
            if r_bytes is not None:
                _put_verified_bytes(data_root, tid, f"{RESIDUAL_CATEGORY}/seat-verify-{tag}/residual_receipt.json",
                                    r_bytes, source_id=f"seat-verify-{tag}-receipt", c_path=c_path, totals=totals)
            for pname, pbytes in (("staged.patch", staged_bytes), ("commits.patch", commits_bytes), ("commits.bundle", bundle_bytes)):
                if pbytes:
                    _put_verified_bytes(data_root, tid, f"{RESIDUAL_CATEGORY}/seat-verify-{tag}/{pname}",
                                        pbytes, source_id=f"seat-verify-{tag}-{pname.split('.')[0]}", c_path=c_path, totals=totals)
            if totals[2]:
                with contextlib.suppress(OSError, ValueError):
                    tss.record_write_amp(data_root, logical_bytes=totals[0], stored_bytes=totals[1], category=RESIDUAL_CATEGORY, writes=totals[2])
        except Exception:
            log.debug("Seat %s residual custody write failed", home, exc_info=True)
            return False
    return True


def _seat_commit_base(
    area: pathlib.Path, work: Dict[str, Any], marker: Dict[str, Any], *, probe: Optional[Mapping[str, Any]] = None,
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
        unanchored = probe.get("unanchored") if probe is not None else safe_seat_unanchored_count(area, tip, git=git_meta)
        if unanchored is None:
            return None
        if unanchored == 0:
            return ""
        if unanchored == 1 and source.get("kind") == "git_tree":
            hdr = probe.get("commit_header") if probe is not None else safe_commit_header(area, tip, git=git_meta)
            if hdr == [_EMPTY_TREE, "", "ouroboros: empty base of a review seat"]:
                return ""
    except Exception:
        return None
    return "__root__" if source.get("kind") == "git_tree" else None


def prepare_review_seat_release(
    data_root: pathlib.Path, task_id: str, area: pathlib.Path, home: pathlib.Path, *, marker: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Auto-capture uncaptured diffs/commits/files + disclose caches and write durable receipt."""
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
        git_meta = marker.get("git") if isinstance(marker.get("git"), dict) else None
        if (area / ".git").is_symlink() and not (git_meta and git_meta.get("objects")):
            return {"ok": False, "reason": CAPTURE_UNPROVEN}
        work = safe_checkout_work(area, git_meta)
        if not work.get("tip"):
            return {"ok": False, "reason": CAPTURE_UNPROVEN}
        commit_base = _seat_commit_base(area, work, marker)
        if commit_base is None:
            return {"ok": False, "reason": "commits_unprotected"}
        caches, non_cache = classify_ignored_paths(area, work["ignored"])
        if non_cache:
            return {"ok": False, "reason": CAPTURE_UNPROVEN, "non_cache_ignored": non_cache}
        capture: Optional[Dict[str, Any]] = None
        cap_id = str(marker.get("capture_id") or "")
        if safe_has_diff(area, git=git_meta) or work["tracked"] or work["untracked"] or caches or commit_base:
            tag = hashlib.sha256(os.fsencode(f"seat:{home.name}:{area}:{cap_id}" if cap_id else f"seat:{home.name}:{area}")).hexdigest()[:12]
            capture = capture_workspace_to_container(
                pathlib.Path(data_root), task_id, area, work, caches, source_tag=f"seat-{tag}", commit_base=commit_base, git=git_meta,
            )
        evidence_dir = _capture_dir(home, marker)
        receipt = {
            "status": "retained", "auto_captured": True, "evidence_dir": str(evidence_dir),
            "source": dict(marker.get("source") or {}), **({"residual_capture": capture} if capture else {}),
            "cleanup_error": "",
        }
        atomic_write_json(evidence_dir / "summary.json", receipt)
        return {"ok": True, "receipt": receipt}
    except ResidualCaptureRefused as exc:
        log.debug("Seat %s release preparation refused (%s)", home, exc.reason, exc_info=True)
        return {"ok": False, "reason": exc.reason}
    except (OSError, sqlite3.Error, subprocess.SubprocessError, ValueError):
        log.debug("Seat %s release preparation refused", home, exc_info=True)
        return {"ok": False, "reason": CAPTURE_UNPROVEN}
