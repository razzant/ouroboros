"""Residual capture of a finished review seat whose own capture left no receipt."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pathlib
import sqlite3
import subprocess
from typing import Any, Dict, List, Mapping, Optional

from ouroboros.workspace_residual import (
    CAPTURE_UNPROVEN,
    capture_workspace_to_container,
    is_nested_repository_entry,
)
from ouroboros.workspace_residual_git import (
    ResidualCaptureRefused,
    _capture_env,
    _git,
    safe_checkout_work,
    safe_has_diff,
)

log = logging.getLogger(__name__)
_EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


def _capture_dir(home: pathlib.Path, marker: Mapping[str, Any]) -> pathlib.Path:
    capture_id = str(marker.get("capture_id") or "")
    if capture_id and (len(capture_id) != 32 or any(c not in "0123456789abcdef" for c in capture_id)):
        raise ValueError("invalid checking evidence capture identity")
    return home / (f"evidence-{capture_id}" if capture_id else "evidence")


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


def prepare_review_seat_release(
    data_root: pathlib.Path, task_id: str, area: pathlib.Path, home: pathlib.Path, *, marker: Optional[Dict[str, Any]] = None,
    receipt: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Auto-capture uncaptured diffs/commits/files, list the released Git-ignored entries and write a durable receipt.
    ``receipt``: the seat's own durable capture receipt; the residual capture adds what its patch rules left out."""
    from ouroboros.utils import atomic_write_json

    if area.is_symlink():
        return {"ok": False, "reason": CAPTURE_UNPROVEN}
    if not area.is_dir():
        return {"ok": True, "receipt": receipt or {"status": "retained", "auto_captured": True, "cleanup_error": ""}}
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
        if any(is_nested_repository_entry(area, rel) for rel in work["ignored"]):
            return {"ok": False, "reason": "nested_repository"}
        ignored = list(work["ignored"])
        capture: Optional[Dict[str, Any]] = None
        cap_id = str(marker.get("capture_id") or "")
        if safe_has_diff(area, git=git_meta) or work["tracked"] or work["untracked"] or ignored or commit_base:
            tag = hashlib.sha256(os.fsencode(f"seat:{home.name}:{area}:{cap_id}" if cap_id else f"seat:{home.name}:{area}")).hexdigest()[:12]
            capture = capture_workspace_to_container(
                pathlib.Path(data_root), task_id, area, work, ignored, source_tag=f"seat-{tag}", commit_base=commit_base, git=git_meta,
            )
        if receipt is not None:  # the seat's own receipt stands; the container's manifest names what joined it
            return {"ok": True, "receipt": {**receipt, **({"residual_capture": capture} if capture else {})}}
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
