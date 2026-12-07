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
    host_git_capture_env,
    safe_checkout_work,
    safe_has_diff,
    scan_git_objects_for_secrets,
)

log = logging.getLogger(__name__)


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
                "staged_bytes": b"", "after_modified": False, "after_untracked": []}
    with host_git_capture_env(area, git=git, preserve_index=True, include_refs=not bool(parent)) as (op_env, layout):
        is_work = work_domain.is_work(area)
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
        _write_ctrl_bytes(seed_idx, b"", is_work, mode=0o600)
        ign_env = {**op_env, "GIT_INDEX_FILE": str(seed_idx)}
        _populate_seed_index(area, ign_env, seed_tree, tip)
        inv = _git_run(area, *_SAFE_GIT_FLAGS, "ls-files", "--others", "--ignored", "--exclude-standard", "-z", env=ign_env)
        ignored = sorted({r for raw in inv.stdout.split(b"\0") if raw and (r := os.fsdecode(raw).rstrip("/"))})
        after_modified = False
        after_untracked: List[str] = []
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
            oth_args.extend(f"--exclude=/{name}/" for name in sorted(set(top_exclude_dirs)))
            oth_raw = _git_run(area, *_SAFE_GIT_FLAGS, *oth_args, env=after_env).stdout
            after_untracked = sorted({os.fsdecode(raw) for raw in oth_raw.split(b"\0") if raw})
    return {"ignored": ignored, "tip": tip, "unanchored": unanchored, "commit_header": commit_header,
            "staged_paths": staged_paths, "staged_bytes": staged_bytes,
            "after_modified": after_modified, "after_untracked": after_untracked}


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


def _verify_named_evidence_matches_receipt(area: pathlib.Path, receipt: Mapping[str, Any]) -> bool:
    from ouroboros import delegate_named_evidence
    from ouroboros.review_checking import EVIDENCE_DIRNAME, _same_bytes

    ev_root = area / EVIDENCE_DIRNAME
    if ev_root.is_symlink():
        return False
    if not ev_root.exists():
        return True
    if not ev_root.is_dir():
        return False
    ev_dir = str(receipt.get("evidence_dir") or "")
    ev_files = (pathlib.Path(ev_dir) / "files") if ev_dir else None
    expected = {str(e["path"]): int(e["size"]) for e in (receipt.get("named_evidence") or ()) if isinstance(e, dict) and e.get("path")}
    gaps = {str(g.get("path") or "") for g in (receipt.get("gaps") or ()) if isinstance(g, dict) and g.get("path")}
    try:
        for current, dirs, files in os.walk(ev_root, onerror=_raise_walk, followlinks=False):
            for name in list(dirs) + files:
                p = pathlib.Path(current) / name
                st = p.lstat()
                rel = p.relative_to(area).as_posix()
                if delegate_named_evidence._linked_stat(st) or (not stat.S_ISDIR(st.st_mode) and not stat.S_ISREG(st.st_mode)):
                    if name in dirs:
                        dirs.remove(name)
                    if rel not in gaps:
                        return False
                elif stat.S_ISREG(st.st_mode):
                    if rel not in gaps and (
                        rel not in expected or st.st_size != expected[rel]
                        or ev_files is None or not (ev_files / rel).is_file() or not _same_bytes(ev_files / rel, p)
                    ):
                        return False
    except OSError:
        return False
    return True


def _verify_directory_seat_matches_receipt(area: pathlib.Path, source: Mapping[str, Any], receipt: Mapping[str, Any]) -> bool:
    from ouroboros import delegate_named_evidence
    from ouroboros.review_checking import EVIDENCE_DIRNAME, _same_bytes

    view = pathlib.Path(str(source.get("view") or ""))
    entries = receipt.get("entries")
    if not view.is_dir() or not isinstance(entries, dict):
        return False
    gaps = {str(g.get("path") or "") for g in (receipt.get("gaps") or ()) if isinstance(g, dict) and g.get("path")}
    ev_dir = str(receipt.get("evidence_dir") or "")
    ev_files = (pathlib.Path(ev_dir) / "files") if ev_dir else None
    try:
        for current, dirs, files in os.walk(area, onerror=_raise_walk, followlinks=False):
            if pathlib.Path(current) == area and EVIDENCE_DIRNAME in dirs:
                dirs.remove(EVIDENCE_DIRNAME)
            for name in list(dirs) + files:
                p = pathlib.Path(current) / name
                rel = p.relative_to(area).as_posix()
                if rel in gaps:
                    if name in dirs:
                        dirs.remove(name)
                    continue
                st = p.lstat()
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
    except OSError:
        return False
    return True


def _verify_seat_matches_receipt(
    area: pathlib.Path, source: Mapping[str, Any], git_meta: Optional[Mapping[str, Any]],
    receipt: Mapping[str, Any], excl: Iterable[str], probe: Optional[Mapping[str, Any]],
) -> bool:
    if receipt.get("auto_captured"):
        return True
    if not _verify_named_evidence_matches_receipt(area, receipt):
        return False
    kind = str(source.get("kind") or "")
    if kind == "git_tree":
        disclosed_gaps = {
            str(g.get("path") or "") for g in (receipt.get("gaps") or ())
            if isinstance(g, dict) and g.get("reason") in ("unsupported_entry_type", "installation_secret") and g.get("path")
        }
        if probe is not None and source.get("tree"):
            remaining = [u for u in (probe.get("after_untracked") or ()) if u not in disclosed_gaps]
            return not probe.get("after_modified") and not remaining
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
    from ouroboros import secret_masking, task_source_store as tss
    from ouroboros.review_checking import EVIDENCE_DIRNAME, _IGNORED_EVIDENCE_DIRS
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
                if isinstance(g, dict) and g.get("reason") in ("installation_secret", "unsupported_entry_type") and g.get("path")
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
                or scan_git_objects_for_secrets(area, rev_args, s_vals, git=git_meta, include_staged_exclude=(() if staged_paths else None))):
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
    from ouroboros.review_checking import _EMPTY_TREE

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
        evidence_dir = _capture_directory(home, marker)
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
