"""Managed-update status, official tags and update preparation, split out of
``supervisor/git_ops.py`` (module-size discipline, v7 G1 split).

Owns update status, official tags, Colab checkout identity (``read_managed_repo_record``,
``colab_checkout_kind``, ``colab_update_pending``, ``colab_boot_source_matches``) and its
recovery-point endorsement (``advance_colab_recovery_point``); explicit hard-reset
preparation arms the intent against an exact disclosure.
The parent keeps the rebindable module state (``init`` REBINDS REPO_DIR/BRANCH_*
and friends), the capture plumbing, the marker/meta probes and the update_source
bindings, and re-exports every name here, so ``supervisor.git_ops`` stays the
one public surface. Parent members and rebindable globals are read through the
call-time handle ``_go()`` — never a from-import, which would freeze the binding
this module saw at import time.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import pathlib
import re
import subprocess
import threading
from time import monotonic
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from ouroboros.git_observation import local_git_objects
from ouroboros.git_selection import (
    BOOT_CHECKOUT_TIMEOUT_SEC, SOURCE_BOOTSTRAP_PENDING, BootCheckoutUnverified, checkout_for_boot,
)
from ouroboros.launch_roots import packaged_body, packaged_commit


def _go():
    """The parent module, read at call time.

    ``supervisor.git_ops`` owns the rebindable module state (``init`` REBINDS
    REPO_DIR, DRIVE_ROOT and BRANCH_*) and the helpers tests monkeypatch on the
    parent (``git_capture``, ``_managed_update_target``, ``git_fetch_bounded``,
    the sibling re-exports). Reading them through the module keeps one binding:
    a from-import here would freeze the value this module saw at import time.
    """
    from supervisor import git_ops

    return git_ops


# The parent's logger name is pinned so moved log records keep their `%(name)s`
# in server.log/stdout — the same logger object the parent binds.
log = logging.getLogger("supervisor.git_ops")

UPDATE_TX_MARKER_NAME = "ouroboros-update-tx.json"
LEGACY_COLAB_REPO_DIR = pathlib.Path("/content/ouroboros_repo")
COLAB_BOOT_KINDS = frozenset({"legacy_here", "bound"})
FOREIGN_COLAB_CHECKOUT = ("Managed update belongs to another Colab checkout. Return to its original folder "
                          "or use a separate clean installation; leave this copy intact.")


def local_boot_checkout(repo: pathlib.Path, *, deadline: float | None = None, require_head: bool = False) -> bool:
    """Observe the checkout with the same Git and environment the supervisor uses. An installed package has none: every
    door that asks refuses in its owner's words, and no repository is created or looked for around its folder."""
    if packaged_body(repo):
        from ouroboros.deployment_policy import body_status

        raise BootCheckoutUnverified(body_status())
    deadline = min(monotonic() + BOOT_CHECKOUT_TIMEOUT_SEC, deadline if deadline is not None else float("inf"))
    def capture(args):
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise BootCheckoutUnverified("Git checkout identification timed out")
        with local_git_objects():
            return _go()._run_git_process_bounded(["git", *args], cwd=repo, env=_go().host_git_env(),
                                                  text=False, timeout=remaining)

    if not checkout_for_boot(repo, capture):
        return False
    if require_head:
        try:
            rc, head, stderr = capture(["rev-parse", "--verify", "HEAD^{commit}"])
        except InterruptedError:
            raise
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            raise BootCheckoutUnverified(f"Git could not verify local HEAD: {exc}") from exc
        if rc or not head.strip():
            raise BootCheckoutUnverified(f"The local Git checkout has no verified HEAD commit (exit {rc}): "
                                         f"{os.fsdecode(stderr).strip()}")
    return True


def boot_checkout_refusal(repo: pathlib.Path) -> str:
    return _checkout_refusal(repo)


_boot_checkout_hold: tuple[pathlib.Path | None, str] = (None, "")


def record_boot_checkout_refusal(repo: pathlib.Path, detail: str) -> None:
    """Carry a failed boot observation to passive readers, never positive mutation authority."""
    global _boot_checkout_hold
    _boot_checkout_hold = (repo, detail) if detail else (None, "")


def _checkout_refusal(repo: pathlib.Path, *, deadline: float | None = None, require_head: bool = True) -> str:
    try:
        if local_boot_checkout(repo, deadline=deadline, require_head=require_head):
            if require_head and _boot_checkout_hold[0] == repo:
                record_boot_checkout_refusal(repo, "")
            return ""
    except BootCheckoutUnverified as exc:
        return str(exc)
    return "This checkout has no .git metadata"


def initialize_source_checkout(repo: pathlib.Path) -> None:
    """Seed an archive after proven absence; failed preparation cannot grant downstream writes."""
    import dulwich.repo

    repo.mkdir(parents=True, exist_ok=True)  # live source: never replace it
    dulwich.repo.Repo.init(str(repo))
    if not local_boot_checkout(repo):
        raise BootCheckoutUnverified("Source archive init did not create its own Git metadata")
    pending = repo / ".git" / SOURCE_BOOTSTRAP_PENDING
    pending.touch(exist_ok=False)  # survive a failed first setup; never resume by staging fresh owner work
    _go()._ensure_repo_gitignore(repo)
    with local_git_objects():
        rc, _, error = _go().rescue_git_capture(["git", "status", "--porcelain"])
    if rc:
        raise BootCheckoutUnverified(f"Could not inspect source archive (exit {rc}): {error}")
    if error := _go()._ensure_git_identity():
        raise BootCheckoutUnverified(error)
    dev, stable = _go().BRANCH_DEV, _go().BRANCH_STABLE
    steps = [("symbolic-ref", "HEAD", f"refs/heads/{dev}"), ("add", "-A"),
             ("commit", "-m", "Initial commit from bundle")]
    if stable != dev:
        steps.append(("branch", stable))
    for step in steps:
        rc, _, error = _go().git_capture(["git", *step])
        if rc:
            raise BootCheckoutUnverified(f"Could not initialize source archive: git {step[0]} (exit {rc}): {error}")
    pending.unlink()


def read_managed_repo_record(repo: pathlib.Path) -> dict[str, Any]:
    """Metadata for diagnostics and classification, even when it names another checkout."""
    try:
        raw = json.loads((repo / ".git" / _go().MANAGED_REPO_META_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def colab_checkout_kind(repo: pathlib.Path, record: dict[str, Any] | None = None) -> str:
    """Pathless records keep local update authority; automatic boot proof needs a location."""
    raw = read_managed_repo_record(repo) if record is None else record
    if raw.get("colab_source_mode") is not True:
        return ""
    git_dir, bound = repo / ".git", "managed_repo_dir" in raw
    try:
        here = repo.resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        here = None
    physical = here is not None and not git_dir.is_symlink() and git_dir.is_dir() and not (
        git_dir / _go().MANAGED_REPO_META_NAME).is_symlink()
    if bound:
        return "bound" if physical and raw["managed_repo_dir"] == str(here) else "foreign"
    branch, sha = raw.get("source_branch"), raw.get("source_sha")
    if (physical and here == LEGACY_COLAB_REPO_DIR and raw.get("schema_version") == 1
            and isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", sha)
            and branch in ("main", "ouroboros-stable", "ouroboros") and raw.get("managed_remote_branch") == branch
            and raw.get("managed_remote_name") == "managed" and raw.get("managed_remote_stable_branch") == "ouroboros-stable"
            and raw.get("managed_local_stable_branch") == "ouroboros-stable"
            and all(isinstance(raw.get(key), str) and raw[key].strip() for key in ("managed_remote_url", "managed_local_branch"))):
        return "legacy_here"
    return "legacy"


def managed_checkout_record(repo: pathlib.Path) -> dict[str, Any]:
    raw = read_managed_repo_record(repo)
    return {} if colab_checkout_kind(repo, raw) == "foreign" else raw


def colab_update_pending(repo: pathlib.Path) -> bool:
    """Check local markers without importing the update engine before notebook setup."""
    return any(os.path.lexists(repo / ".git" / name) for name in
               (UPDATE_TX_MARKER_NAME, _go().UPDATE_INTENT_MARKER_NAME))


def colab_boot_source_matches(repo: pathlib.Path, served_sha: str) -> bool:
    """Bind finalization and possible recovery-point promotion to this checkout and generation."""
    return bool(served_sha and _go().current_repo_dir().resolve() == repo
                and not boot_checkout_refusal(repo)
                and _go().git_capture(["git", "rev-parse", "--verify", "HEAD"])[:2] == (0, served_sha))


def advance_colab_recovery_point(repo: pathlib.Path, served_sha: str, result: dict) -> None:
    """Under the finalizer's update lock, endorse the independently smoked SHA of an idle or matching applied boot."""
    from ouroboros.deployment_policy import body_replacement_refusal
    from ouroboros.store_switch import INTENT_REL

    try:
        if (colab_checkout_kind(repo) not in COLAB_BOOT_KINDS or colab_update_pending(repo) or body_replacement_refusal()
                or os.path.lexists(_go().current_drive_root() / INTENT_REL)
                or os.environ.get("OUROBOROS_DISABLE_MANAGED_UPDATES", "").strip() == "1"):
            return
        seen = result.get("observed") or {}
        if (not seen and result.get("reason") == "no pending update" or
                result.get("finalized") is True and seen.get("outcome") == "applied" and seen.get("commit") == served_sha):
            _go().advance_recovery_point(True, served_sha=served_sha)
    except Exception:
        log.warning("Colab recovery point not confirmed after boot finalization", exc_info=True)


def list_versions(max_count: int = 50) -> List[Dict[str, Any]]:
    """Read tags newest-first. Restore displays a name but addresses its peeled SHA."""
    from supervisor.update_source import capture_ref_output

    rc, raw, _ = capture_ref_output([
        "git", "tag", "-l", "--sort=-creatordate",
        "--format=%(refname:short)\t%(creatordate:iso-strict)\t"
        "%(objectname)\t%(*objectname)\t%(subject)",
    ])
    if rc != 0 or not raw.strip():
        return []
    versions: List[Dict[str, Any]] = []
    for line in raw.split("\n"):
        parts = line.removesuffix("\r").split("\t", 4)
        if parts[0]:
            # An annotated tag's commit is the peeled *objectname; a
            # lightweight tag's objectname IS the commit already.
            peeled = parts[3] if len(parts) > 3 else ""
            versions.append({
                "tag": parts[0].encode("utf-8", "backslashreplace").decode("utf-8"),
                "date": parts[1] if len(parts) > 1 else "",
                "sha": peeled or (parts[2] if len(parts) > 2 else ""),
                "message": parts[4].encode("utf-8", "surrogateescape").decode("utf-8", "replace")
                if len(parts) > 4 else "",
            })
    return versions[:max_count]


def list_commits(max_count: int = 30) -> List[Dict[str, Any]]:
    """Return recent commits on current branch."""
    rc, raw, _ = _go().git_capture([
        "git", "log", f"--max-count={max_count}",
        "--format=%H\t%h\t%ai\t%s",
    ])
    if rc != 0 or not raw.strip():
        return []
    commits: List[Dict[str, Any]] = []
    for line in raw.splitlines():
        parts = line.split("\t", 3)
        if len(parts) >= 4:
            commits.append({
                "sha": parts[0], "short_sha": parts[1],
                "date": parts[2], "message": parts[3],
            })
    return commits


def managed_update_remote_url(meta: Optional[Dict[str, Any]] = None) -> str:
    """The URL the managed update remote must point at.

    The install's CONFIGURED source wins: ``managed_remote_url`` from the
    managed-repo metadata (launcher and Colab bootstraps both write it, and a
    fork/mirror/air-gapped install depends on it). The hardcoded official
    repository URL is only the DEFAULT for installs that configured no source —
    it must never silently retarget a configured install on an update fetch
    (W2-F2, owner sanction 2026-09-01 №4=A). The one exception is a former
    official home (``repo_remotes.LEGACY_OFFICIAL_REPOS``, the archived joi-lab
    repositories that builds before v6.8.0 store): that address was the
    project's own, never the owner's choice, so it resolves to the official
    repository (owner decision 2026-10-11 №3=A). The old launcher rewrites the
    stored address on every start, so the mapping applies on every resolution.
    """
    from ouroboros.repo_remotes import is_legacy_official_repo

    info = meta if meta is not None else _go()._read_managed_repo_meta()
    configured = str(info.get("managed_remote_url") or "").strip()
    if is_legacy_official_repo(configured):
        return _go().OFFICIAL_UPDATE_REMOTE_URL
    return configured or _go().OFFICIAL_UPDATE_REMOTE_URL


def ensure_official_update_remote(*, git_deadline: float | None = None) -> Tuple[bool, str]:
    """Ensure the managed update remote points at the install's update source
    (the configured ``managed_remote_url``, else the official repository)."""
    if colab_checkout_kind(_go().current_repo_dir()) == "foreign":
        return False, FOREIGN_COLAB_CHECKOUT
    if reason := _checkout_refusal(_go().current_repo_dir(), deadline=git_deadline):
        return False, f"git_checkout_unverified:{reason}"
    # Honor the manifest-selected remote name used by _managed_update_target.
    meta = _go()._read_managed_repo_meta()
    remote_name = _go()._managed_remote_name(meta)
    remote_url = _go().managed_update_remote_url(meta)
    remotes = _go()._list_remotes()
    if remote_name in remotes:
        rc, _out, err = _go().git_capture(["git", "remote", "set-url", remote_name, remote_url])
    else:
        rc, _out, err = _go().git_capture(["git", "remote", "add", remote_name, remote_url])
    return rc == 0, err


def list_official_update_tags(max_count: int = 30) -> Optional[List[Dict[str, Any]]]:
    """The newest official version tags as the last fetch mirrored them, never the owner's ``refs/tags``.

    Local only: the check that shows them has just fetched ``refs/ouroboros-managed/tags``
    (``git_fetch_bounded``), so listing adds no network wait. ``None`` means the list could not
    be read (no managed remote, or Git refused); ``[]`` means it was read and holds no release.
    ``sha`` is the tag ref's own object, an annotated tag's tag object included.
    """
    from supervisor.update_source import MANAGED_TAG_NAMESPACE, _is_version_tag, capture_ref_output

    if not _go()._has_remote(_go()._managed_remote_name()):
        return None
    rc, raw, _err = capture_ref_output([
        "git", "for-each-ref", "--sort=-version:refname",
        "--format=%(objectname) %(refname:strip=3)", f"{MANAGED_TAG_NAMESPACE}/v*",
    ])
    if rc != 0:
        return None
    tags: List[Dict[str, Any]] = []
    for line in raw.split("\n"):
        sha, _space, name = line.removesuffix("\r").partition(" ")
        if _is_version_tag(name):
            tags.append({"tag": name, "sha": sha, "source": "official"})
    return tags[:max_count]


def _public_repo_url(url: str) -> str:
    """Strip URL userinfo before the remote URL reaches a browser payload: an
    HTTPS remote may carry ``user:token@host`` credentials (wave-2 review
    finding). The scp-like ``git@host:path`` form drops its login the same way."""
    cleaned = re.sub(r"^([a-z][a-z0-9+.-]*://)[^/@]*@", r"\1", url.strip())
    if "://" not in cleaned:
        cleaned = re.sub(r"^[^@/:]+@", "", cleaned)
    return cleaned


def local_changes_since_shared_base(
    head_sha: str, target_sha: str, ahead: int, *, capture: Optional[Callable[[List[str]], Tuple[int, str, str]]] = None,
) -> Dict[str, str]:
    """Whether the checkout carries content of its own against the update target.

    Commit counts are history: the updater's own merge commits, or a commit and
    its revert, put HEAD ahead without changing a byte. ``present`` means HEAD's
    tree differs from the tree of the one ``merge-base --all`` of HEAD and the
    target — a delta since that base, whether an owner commit, a conflict
    resolution or an edit the target also carries; never authorship. ``absent``:
    the trees are equal (HEAD with nothing ahead is the base itself). ``unknown``:
    a shallow history, several bases or none, or a Git read that failed.
    Read-only Git: no index, no lock, no network. ``ahead`` must be counted from
    this same ``head_sha``, never from a re-read HEAD. ``capture`` is the
    serving-Git reader; a target that lives only in the update probe's store
    needs one that also sees that store.
    """
    unknown = {"local_changes": "unknown", "local_changes_base": ""}
    git = capture or _go().git_capture
    if not head_sha or not target_sha:
        return {**unknown, "local_changes_reason": "unresolved_sha"}
    if not ahead:
        return {"local_changes": "absent", "local_changes_base": head_sha}
    rc, shallow, _err = git(["git", "rev-parse", "--is-shallow-repository"])
    if rc != 0 or shallow.strip() != "false":
        return {**unknown, "local_changes_reason": "shallow_history" if rc == 0 else "git_error"}
    rc, out, _err = git(["git", "merge-base", "--all", head_sha, target_sha])
    bases = out.split()
    if rc != 0 or len(bases) != 1:
        reason = "several_bases" if rc == 0 and bases else "no_shared_base" if rc == 1 else "git_error"
        return {**unknown, "local_changes_reason": reason}
    rc, trees, _err = git(["git", "rev-parse", f"{bases[0]}^{{tree}}", f"{head_sha}^{{tree}}"])
    trees = trees.split()
    if rc != 0 or len(trees) != 2:
        return {**unknown, "local_changes_reason": "git_error"}
    return {"local_changes": "absent" if trees[0] == trees[1] else "present", "local_changes_base": bases[0]}


_CACHE_VALUE_KEYS = (
    "remote", "remote_branch", "target_ref", "update_channel", "available",
    "safe_to_apply", "latest_sha", "latest_short_sha", "latest_message",
    "behind", "ahead", "local_changes", "local_changes_base", "checked_head_sha",
)
# One small in-process lock guards the two check-activity counters so the 6 h background
# probe stays strictly subordinate to every manual, boot, and check-and-describe check.
_CHECK_ACTIVITY_LOCK = threading.Lock()
_CHECKS_STARTED = 0
_CHECKS_RUNNING = 0
_IN_FETCHING_CHECK = threading.local()


class _ProbeDropped(Exception):
    """Internal sentinel: abort the probe's state write inside the state lock without writing."""


def _cache_changed(prev: Any, snapshot: Dict[str, Any]) -> bool:
    return not (isinstance(prev, dict) and all(prev.get(k) == snapshot.get(k) for k in _CACHE_VALUE_KEYS))


@contextlib.contextmanager
def fetching_update_check() -> Iterator[None]:
    """Mark one fetching update check (manual press, boot check, or check-and-describe) in flight
    so the 6 h probe yields before starting and drops any result it was computing."""
    global _CHECKS_STARTED, _CHECKS_RUNNING
    depth = getattr(_IN_FETCHING_CHECK, "depth", 0)
    if depth == 0:
        with _CHECK_ACTIVITY_LOCK:
            _CHECKS_STARTED += 1
            _CHECKS_RUNNING += 1
    _IN_FETCHING_CHECK.depth = depth + 1
    try:
        yield
    finally:
        _IN_FETCHING_CHECK.depth = depth
        if depth == 0:
            with _CHECK_ACTIVITY_LOCK:
                _CHECKS_RUNNING -= 1


def _initial_status(
    *, managed: bool, remote_name: str, remote_branch: str, branch_ref: str,
    update_channel: str, fetch: bool, official_repo_url: str = "",
) -> Dict[str, Any]:
    return {
        "managed": managed, "remote": remote_name, "remote_branch": remote_branch,
        "target_ref": branch_ref, "official_repo_url": official_repo_url,
        "update_channel": update_channel, "current_branch": "unknown",
        "current_sha": "", "current_short_sha": "", "latest_sha": "",
        "latest_short_sha": "", "latest_message": "", "ahead": 0, "behind": 0,
        "dirty": False, "dirty_count": 0, "dirty_preview": [], "warnings": [],
        "check_ok": None if not fetch else False, "available": False, "safe_to_apply": False,
    }

def _read_local_checkout(state: Dict[str, Any]) -> bool:
    """Populate HEAD branch, SHA, and clean/dirty tree status without locking the Git index."""
    rc, branch, err = _go().git_capture(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    if rc == 0:
        state["current_branch"] = branch
    elif err:
        state["warnings"].append(f"branch_error:{err}")

    rc, sha, err = _go().git_capture(["git", "rev-parse", "HEAD"])
    if rc == 0:
        state["current_sha"] = sha
        state["current_short_sha"] = sha[:8]
    if not state["current_sha"]:
        state.update(current_branch="unknown", remote="", remote_branch="", target_ref="", official_repo_url="", check_ok=False)
        state["warnings"].append(f"git_checkout_unverified:{err or 'No local HEAD commit could be read.'}")
        return False

    # Progress notifications can trigger this read during checkout/reset/stash.
    # Do not refresh the index under its optional write lock from a status read.
    rc, dirty, err = _go().git_capture(["git", "--no-optional-locks", "status", "--porcelain"])
    if rc == 0:
        dirty_lines = [line for line in dirty.splitlines() if line.strip()]
        state["dirty"] = bool(dirty_lines)
        state["dirty_count"] = len(dirty_lines)
        state["dirty_preview"] = dirty_lines[:20]
        return True
    state["warnings"].append(f"status_error:{err or 'unknown error'}")
    return False


def _evaluate_update_target(
    state: Dict[str, Any], target_ref: str, latest_sha: str, *,
    capture: Optional[Callable[[List[str]], Tuple[int, str, str]]] = None,
) -> bool:
    """Populate target metadata, divergence counts, and local-content classification from Git."""
    git = capture or _go().git_capture
    state["target_ref"] = target_ref
    state["latest_sha"] = latest_sha
    state["latest_short_sha"] = latest_sha[:8]

    rc, latest_msg, _err = git(["git", "log", "-1", "--format=%s", latest_sha])
    if rc == 0:
        state["latest_message"] = latest_msg

    head = state["current_sha"]  # the captured HEAD: counts, local_changes and the cache describe one tree
    rc, counts, err = git(
        ["git", "rev-list", "--left-right", "--count", f"{head}...{latest_sha}"]
    ) if head else (1, "", "HEAD is unresolved")
    if rc == 0:
        try:
            ahead, behind = (int(part) for part in counts.split())
        except Exception:
            ahead, behind = 0, 0
            state["warnings"].append(f"divergence_parse_error:{counts}")
        else:
            state["check_ok"] = True
            state.update(local_changes_since_shared_base(state["current_sha"], latest_sha, ahead, capture=git))
        state["ahead"] = ahead
        state["behind"] = behind
        state["available"] = behind > 0
        state["safe_to_apply"] = (
            behind > 0 and not state["dirty"] and state.get("local_changes") == "absent"
        )
    elif err:
        state["warnings"].append(f"divergence_error:{err}")
    return bool(state["check_ok"])


def probe_managed_update_status(
    *, owner_busy: Optional[Callable[[], bool]] = None
) -> Tuple[Dict[str, Any], str, bool]:
    """Isolated 6 h background discovery probe: fetches only the selected feed into the update probe's
    own bare Git under the installation's data (``state/update-probe.git``), where its objects, refs
    and ``FETCH_HEAD`` stay. The serving checkout is only read: a comparison with the local HEAD
    lends the probe's objects to that one read child. Strictly subordinate to manual, boot, and
    check-and-describe checks and to owner updates.
    Returns ``(status, aborted_reason, published)``: ``published`` is true only when the state store
    committed this probe's record, whether or not the feed's tip changed."""
    from ouroboros.update_channels import get_update_channel
    from supervisor import state as sup_state
    from supervisor.git_ops_reset import _foreign

    if owner_busy is not None and owner_busy():
        return {}, "owner", False
    with _CHECK_ACTIVITY_LOCK:
        if _CHECKS_RUNNING > 0:
            return {}, "press", False
        started = _CHECKS_STARTED
    update_channel = get_update_channel()
    meta = _go()._read_managed_repo_meta()
    remote_name, remote_branch, branch_ref = _go()._managed_update_target(update_channel) if meta else ("", "", "")
    if not meta or not remote_name or not branch_ref or _foreign("Update check"):
        return {}, "", False
    if sup_state.read_state(_go().current_drive_root()).quality == "uninitialized":
        return {}, "", False
    if reason := boot_checkout_refusal(_go().current_repo_dir()):
        log.warning("Background update probe skipped: %s", reason)
        return {}, "", False
    remote_url = _go().managed_update_remote_url(meta)
    rc, _out, _err = _go()._update_source.git_fetch_probe_bounded(remote_url, update_channel=update_channel)
    if rc != 0:
        # A category, never the remote's stderr: the automatic probe's log carries no text from the network.
        log.info("background update probe fetch failed (%s)",
                 "timeout" if rc == _go()._update_source.FETCH_TIMEOUT_RC else "error")
        return {}, "", False
    branch_dev, _branch_stable = _go().managed_branch_defaults()
    state = _initial_status(
        managed=True, remote_name=remote_name, remote_branch=remote_branch,
        branch_ref=branch_ref, update_channel=update_channel, fetch=True,
        official_repo_url=_public_repo_url(remote_url),
    )
    with local_git_objects():
        if not _read_local_checkout(state) or state["current_branch"] != branch_dev:
            return {}, "", False
    probe_read, serving_read = _go()._update_source.probe_readers()
    target_ref, latest_sha, _err = _go()._update_source.resolve_managed_update_target(
        remote_name, remote_branch, branch_ref,
        update_channel=update_channel, capture=probe_read, probe=True,
    )
    if not target_ref or not latest_sha or not _evaluate_update_target(
            state, target_ref, latest_sha, capture=serving_read):
        return {}, "", False
    state["checked_target_sha"] = latest_sha
    snapshot = {key: state.get(key) for key in _CACHE_VALUE_KEYS[:-1]}
    # The HEAD the counts and local_changes describe: a later reader that sees
    # another HEAD knows the cached content fact is not about its tree.
    snapshot["checked_head_sha"] = state["current_sha"]
    snapshot["checked_at"] = _go().utc_now_iso()
    published = False
    aborted = ""

    def _publish(saved: Dict[str, Any]) -> None:
        nonlocal published, aborted
        with _CHECK_ACTIVITY_LOCK:
            if _CHECKS_STARTED != started or _CHECKS_RUNNING > 0:
                aborted = "press"
                raise _ProbeDropped()
        if get_update_channel() != update_channel:
            raise _ProbeDropped()
        if owner_busy is not None and owner_busy():
            aborted = "owner"
            raise _ProbeDropped()
        prev = saved.get("managed_update_cache")
        # The same tip keeps its facts and takes only the new time; a page reading again sees a fresh check.
        saved["managed_update_cache"] = (
            snapshot if _cache_changed(prev, snapshot) else {**prev, "checked_at": snapshot["checked_at"]}
        )
        published = True

    try:
        sup_state.update_state_for(_go().current_drive_root(), _publish)
    except _ProbeDropped:
        return {}, aborted, False
    except sup_state.StateUnavailable as exc:
        log.debug("background update probe skipped state publish (%s)", exc.reason, exc_info=True)
        return {}, "", False
    except Exception:
        log.debug("background update probe state publish failed", exc_info=True)
        return {}, "", False
    state["checked_at"] = snapshot["checked_at"]
    return state, "", published


def compute_managed_update_status(fetch: bool = False, *, git_deadline: float | None = None) -> Dict[str, Any]:
    """Return current managed-remote divergence for the UI Update panel.

    ``ahead``/``behind`` count commits (history); ``local_changes`` says whether
    HEAD carries content of its own (``local_changes_since_shared_base``), and
    only that or uncommitted work makes an available update unsafe to apply
    blindly. The apply path plans from Git on its own (``merge_plan``).
    A manual check passes a deadline it also uses for the description's Git reads."""
    if fetch:
        with fetching_update_check():
            return _compute_managed_update_status(fetch=True, git_deadline=git_deadline)
    with local_git_objects():
        return _compute_managed_update_status(fetch=False)


def _compute_managed_update_status(*, fetch: bool, git_deadline: float | None = None) -> Dict[str, Any]:
    branch_dev, _branch_stable = _go().managed_branch_defaults()
    from ouroboros.update_channels import get_update_channel
    from supervisor.git_ops_reset import _foreign

    if packaged_body(_go().current_repo_dir()):  # its installer updates it: no feed to compare with, no channel to name
        sha = packaged_commit(_go().current_repo_dir())
        return {**_initial_status(managed=False, remote_name="", remote_branch="", branch_ref="", update_channel="",
                                  fetch=False), "current_sha": sha, "current_short_sha": sha[:8]}
    update_channel = get_update_channel()
    remote_name, remote_branch, branch_ref = _go()._managed_update_target(update_channel)
    # Decided first (#4696): another checkout over the launch's data root gets no remote repair, fetch, target or
    # verified check, so a consumer that records only check_ok (update_letter.refresh_after_check) records nothing.
    foreign = _foreign("Update check") if fetch else ""
    state = _initial_status(
        managed=bool(_go()._read_managed_repo_meta()), remote_name=remote_name,
        remote_branch=remote_branch, branch_ref=branch_ref, update_channel=update_channel, fetch=fetch,
    )
    if foreign:
        state["warnings"].append(f"foreign_checkout:{foreign}")
        return state
    repo = _go().current_repo_dir()
    if not fetch or not remote_name:
        boot_repo, held = _boot_checkout_hold
        reason = held if not fetch and boot_repo == repo else ""
        if reason or (reason := _checkout_refusal(repo, deadline=git_deadline, require_head=fetch)):
            state.update(remote="", remote_branch="", target_ref="", warnings=[f"git_checkout_unverified:{reason}"], check_ok=False)
            return state

    # Fetch before recording the local base: a long network call gives a live
    # writer time to advance HEAD, and the returned SHA becomes the apply pin.
    fetch_failed = False
    if remote_name:
        deadline_arg = {} if git_deadline is None else {"git_deadline": git_deadline}
        if fetch and not (remote_ok := _go().ensure_official_update_remote(**deadline_arg))[0]:
            detail = remote_ok[1] or "unknown error"
            if not detail.startswith("git_checkout_unverified:"):
                detail = f"remote_config_error:{detail}"
                state["managed"] = False
            else:
                state.update(remote="", remote_branch="", target_ref="")
            state["warnings"].append(detail)
            return state
        url_rc, remote_url, _url_err = _go().git_capture(["git", "remote", "get-url", remote_name])
        state["official_repo_url"] = _public_repo_url(
            remote_url.strip() if url_rc == 0 and remote_url.strip() else _go().managed_update_remote_url()
        )
        if fetch:
            remaining = git_deadline - monotonic() if git_deadline is not None else None
            if remaining is not None and remaining <= 0:
                rc, err = _go().FETCH_TIMEOUT_RC, "The check's Git time ran out before fetching."
            else:
                bound = {} if remaining is None else {"timeout": remaining}
                rc, _out, err = _go().git_fetch_bounded(remote_name, update_channel=update_channel, **bound)
            if rc != 0:
                fetch_failed = True
                state["warnings"].append(f"fetch_error:{err or 'unknown error'}")

    if not _read_local_checkout(state):
        return state

    if fetch_failed:
        return state
    if not branch_ref:
        state["warnings"].append("managed_updates_unavailable")
        return state
    if state["current_branch"] != branch_dev:
        state["warnings"].append(f"managed_update_requires_branch:{branch_dev}")
        return state
    if not fetch:
        # A cached target the background probe discovered may exist only in the probe's own Git:
        # these reads also see it, without lending it to any writer (``update_source.probe_readers``).
        probe_read, serving_read = _go()._update_source.probe_readers()
        cached_target_ref, cached_target_sha, _cached_target_error = (
            _go()._resolve_managed_update_target(
                remote_name, remote_branch, branch_ref, update_channel
            )
        )
        if cached_target_ref:
            state["target_ref"] = cached_target_ref
        state["warnings"].append("official_status_requires_check")
        try:
            from supervisor import state as sup_state
            saved = {} if _foreign("Update cache read") else sup_state.load_state_for(
                _go().current_drive_root(), fallback=_go().load_state)  # another checkout's cache is not this one's
            cache = (saved or {}).get("managed_update_cache") or {}
            feed_matches = all(
                str(cache.get(key) or "") == str(state.get(key) or "")
                for key in ("remote", "remote_branch", "update_channel")
            )
            cached_ref = str(cache.get("target_ref") or "")
            cached_sha = str(cache.get("latest_sha") or "")
            if feed_matches and update_channel == "stable":
                # Validate the specific published tag and commit without searching probe refs for newer tags.
                # If install refs already hold a newer valid release than the cached probe tag, do not serve
                # the stale cache: fall back to the base "needs a check" state on install refs' target_ref.
                cached_ver = _go()._update_source.release_tag_version(cached_ref)
                install_ver = _go()._update_source.release_tag_version(cached_target_ref)
                if cached_target_ref and cached_ref == cached_target_ref and (
                    not cached_target_sha or not cached_sha or cached_target_sha == cached_sha
                ):
                    identity_matches = True
                elif (
                    cached_ref
                    and cached_sha
                    and cached_ver is not None
                    and (install_ver is None or cached_ver > install_ver)
                    and _go()._update_source.stable_target_matches(
                        remote_name, cached_ref, cached_sha, capture=serving_read, probe_capture=probe_read
                    )
                ):
                    state["target_ref"] = cached_ref
                    identity_matches = True
                else:
                    identity_matches = False
            else:
                identity_matches = feed_matches and cached_ref == str(state.get("target_ref") or "")
            consumed = bool(cached_sha and cached_sha == state["current_sha"])
            if cached_sha and state["current_sha"] and not consumed:
                consumed = serving_read(
                    ["git", "merge-base", "--is-ancestor", cached_sha, state["current_sha"]]
                )[0] == 0
            # Counted from the HEAD captured above, never a re-read one ("...X" alone would mean HEAD).
            counts_rc, cached_counts, _counts_error = serving_read(
                ["git", "rev-list", "--left-right", "--count", f"{state['current_sha']}...{cached_sha}"]
            ) if cached_sha and state["current_sha"] else (1, "", "")
            try:
                cached_ahead, cached_behind = (
                    (int(part) for part in cached_counts.split()) if counts_rc == 0 else (0, 0)
                )
            except Exception:
                counts_rc, cached_ahead, cached_behind = 1, 0, 0
            divergence_validated = not cached_sha or consumed or counts_rc == 0
            if identity_matches and not divergence_validated:
                state["warnings"].append("status_error:The last checked update could not be read from local Git.")
            if identity_matches and divergence_validated and str(cache.get("checked_at") or ""):
                # Additive truthfulness: the passive read discloses WHEN the
                # official channel was last actually checked, even when the
                # cached result is "no update". Deliberately NOT `from_cache`,
                # which keeps its narrow meaning "availability came from the
                # cache overlay" (a consumed target must not read as cached).
                # A cached tip that can no longer be resolved locally is NOT
                # disclosed: the timestamp would let the panel claim "up to
                # date, checked N ago" over a check whose availability can no
                # longer be validated (final-review finding, 2026-08-31).
                state["checked_at"] = str(cache.get("checked_at") or "")
                # A consumed checkout target still matters to a server generation
                # that has not restarted. Keep this fact separate from availability.
                state["checked_target_sha"] = cached_sha
            # Availability is recomputed against the cached official tip on
            # every passive read (NOT read off the cached "available" flag):
            # a HEAD that moved after the check — e.g. a rollback below a
            # tip that was "current" when checked — must not inherit the
            # stale verdict (final-review finding, 2026-08-31).
            if (
                identity_matches
                and cached_sha
                and not consumed
                and counts_rc == 0
                and cached_behind > 0
            ):
                state.update({
                    "available": True,
                    "latest_sha": cached_sha,
                    "latest_short_sha": str(cache.get("latest_short_sha") or ""),
                    "latest_message": str(cache.get("latest_message") or ""),
                    "behind": cached_behind,
                    "ahead": cached_ahead,
                    "checked_at": str(cache.get("checked_at") or ""),
                    "from_cache": True,
                })
                # Recomputed for the captured HEAD, like the counts: never the cached verdict.
                state.update(local_changes_since_shared_base(
                    state["current_sha"], cached_sha, cached_ahead, capture=serving_read))
                state["safe_to_apply"] = not state["dirty"] and state["local_changes"] == "absent"
            elif identity_matches and cached_sha and counts_rc == 0:
                # Nothing incoming (e.g. a commit of its own adopted on top of the tip): this HEAD's relation to the
                # last checked tip stays a fact. Content of its own is the check's when it described this HEAD.
                state.update({"behind": cached_behind, "ahead": cached_ahead})
                if str(cache.get("checked_head_sha") or "") == state["current_sha"] and cache.get("local_changes"):
                    state.update({key: str(cache.get(key) or "") for key in ("local_changes", "local_changes_base")})
                else:
                    state.update(local_changes_since_shared_base(
                        state["current_sha"], cached_sha, cached_ahead, capture=serving_read))
        except Exception:
            state["warnings"].append("status_error:The last official check could not be read.")
            log.debug("managed update status cache overlay failed", exc_info=True)
        return state
    if not _go()._has_remote(remote_name):
        state["warnings"].append(f"missing_remote:{remote_name}")
        return state

    target_ref, latest_sha, target_error = _go()._resolve_managed_update_target(
        remote_name, remote_branch, branch_ref, update_channel
    )
    if not target_ref or not latest_sha:
        state["warnings"].append(f"target_ref_error:{target_error or branch_ref}")
        return state
    if not _evaluate_update_target(state, target_ref, latest_sha):
        # A failed divergence read is NOT a completed check: minting checked_at
        # here (or overwriting the last good cache) would let a later passive
        # read present the failure as a verified "up to date" (wave-2 review
        # finding, 2026-08-31).
        return state
    state["checked_target_sha"] = latest_sha
    try:
        snapshot = {key: state.get(key) for key in _CACHE_VALUE_KEYS[:-1]}
        # The HEAD the counts and local_changes describe: a later reader that sees
        # another HEAD knows the cached content fact is not about its tree.
        snapshot["checked_head_sha"] = state["current_sha"]
        snapshot["checked_at"] = _go().utc_now_iso()
        state["checked_at"] = snapshot["checked_at"]
        from supervisor import state as sup_state
        sup_state.update_state_for(
            _go().current_drive_root(), lambda saved: saved.__setitem__("managed_update_cache", snapshot)
        )
    except Exception:
        log.debug("managed update status cache save failed", exc_info=True)
        # Git answered (`check_ok`); the save is its own fact for whoever pressed. The reason belongs in the log.
        state["check_saved"] = False
        state["warnings"].append("This update check could not be saved. Other windows may show an older result.")
    return state


def prepare_managed_update(
    strategy: str = "replace",
    *,
    expected_base_sha: str = "",
    expected_target_sha: str = "",
    arm_intent: bool = True,
) -> Tuple[bool, Dict[str, Any]]:
    """Prepare the explicit hard-reset recovery path against an exact disclosure."""
    strategy = str(strategy or "").strip().lower()
    if strategy != "replace":
        return False, {"error": f"Unsupported recovery strategy: {strategy or 'missing'}"}
    if not expected_base_sha or not expected_target_sha:
        return False, {
            "error": "Recovery requires the exact base and target SHA from a fresh preflight.",
            "reason": "missing_update_pins",
        }
    if colab_checkout_kind(_go().current_repo_dir()) == "foreign":
        return False, {"error": FOREIGN_COLAB_CHECKOUT, "reason": "foreign_colab_checkout"}
    if reason := boot_checkout_refusal(_go().current_repo_dir()):
        return False, {"error": reason, "reason": "git_checkout_unverified"}
    if not _go()._read_managed_repo_meta():
        return False, {"error": "Managed updates are unavailable for this checkout."}
    from ouroboros.update_channels import get_update_channel

    update_channel = get_update_channel()
    remote_name, remote_branch, branch_ref = _go()._managed_update_target(update_channel)
    target_ref, target_sha, target_error = _go()._resolve_managed_update_target(
        remote_name, remote_branch, branch_ref, update_channel
    )
    rc_b, current_branch, _ = _go().git_capture(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    rc_h, current_sha, _ = _go().git_capture(["git", "rev-parse", "--verify", "HEAD"])
    if not target_ref or not target_sha:
        return False, {
            "error": target_error or "Managed update target is unavailable.",
            "reason": "target_unavailable",
        }
    if rc_b != 0 or current_branch != _go().BRANCH_DEV:
        return False, {
            "error": f"Managed updates require the local {_go().BRANCH_DEV!r} branch.",
            "reason": "wrong_local_branch",
        }
    for label, expected, actual in (
        ("base", expected_base_sha, current_sha if rc_h == 0 else ""),
        ("target", expected_target_sha, target_sha),
    ):
        if expected != actual:
            return False, {
                "error": (
                    f"Managed update {label} moved from {expected[:12]} to "
                    f"{actual[:12] or 'unknown'}; rerun preflight."
                ),
                "reason": "release_moved",
            }
    repo_state = _go()._collect_repo_sync_state()
    recovery_needed = target_sha != current_sha or bool(repo_state.get("dirty_lines"))
    status = {
        "managed": True,
        "remote": remote_name,
        "remote_branch": remote_branch,
        "target_ref": target_ref,
        "update_channel": update_channel,
        "current_branch": current_branch,
        "current_sha": current_sha,
        "latest_sha": target_sha,
        "available": recovery_needed,
    }
    if not status["available"]:
        return False, {"error": "No managed update is available.", "status": status}

    # Before the snapshot, whose stash commit would archive an ignored file that the index already dropped.
    from supervisor.git_ops_rescue import ignored_transition_refusal

    if at_risk := ignored_transition_refusal(target_sha):
        return False, {
            "error": f"The update was not applied because Git-ignored files could not be kept safe: {at_risk}",
            "reason": "ignored_files_at_risk", "outcome": "not_applied", "status": status,
        }

    rescue_refusal = {"reason": "update_rescue_incomplete", "outcome": "not_applied", "status": status}
    rescue_info: Dict[str, Any] = {}
    try:
        rescue_info = _go()._create_rescue_snapshot(
            branch=str(repo_state.get("current_branch") or _go().BRANCH_DEV),
            reason=f"ui_update_{strategy}",
            repo_state=repo_state,
        )
    except Exception as exc:
        return False, {"error": f"Rescue snapshot failed: {exc!r}", **rescue_refusal}
    if isinstance(path := rescue_info.get("path"), str) and path:
        rescue_refusal["rescue_path"] = path
    if rescue_info.get("diff_error"):
        return False, {"error": f"Rescue diff capture failed: {rescue_info['diff_error']}", **rescue_refusal}
    incomplete = _go()._rescue_untracked_incomplete(rescue_info)
    if incomplete:
        return False, {"error": f"Untracked-file rescue incomplete: {incomplete}", **rescue_refusal}

    target_sha = str(status.get("latest_sha") or "").strip()
    if not target_sha:
        return False, {"error": "Managed update target SHA is missing.", "status": status}
    keep_branch = ""
    count_ok, ahead, count_error = _go()._compute_ref_ahead_count(_go().BRANCH_DEV, target_sha)
    if not count_ok:
        return False, {
            "error": f"Could not compare local branch with managed update target: {count_error}",
            "status": status,
        }
    if ahead > 0:
        ok, keep_branch_or_error = _go().preserve_local_ref_branch(_go().BRANCH_DEV)
        if not ok:
            return False, {"error": f"Could not preserve local branch: {keep_branch_or_error}", "status": status}
        keep_branch = keep_branch_or_error
    update_intent = {
        "schema_version": 1,
        "branch": _go().BRANCH_DEV,
        "target_sha": target_sha,
        "target_ref": status.get("target_ref") or "",
        "strategy": strategy,
        "keep_branch": keep_branch,
        "requested_at": _go().utc_now_iso(),
    }
    if arm_intent:
        _go()._write_update_intent(update_intent)

    _go().append_jsonl(
        _go().current_drive_root() / "logs" / "supervisor.jsonl",
        {
            "ts": _go().utc_now_iso(),
            "type": "ui_update_requested",
            "strategy": strategy,
            "status": status,
            "rescue": rescue_info,
            "keep_branch": keep_branch,
        },
    )
    return True, {
        "status": status,
        "rescue": rescue_info,
        "keep_branch": keep_branch,
        "update_intent": update_intent,
    }
