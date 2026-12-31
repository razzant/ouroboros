"""Git transport for every git-hosted skill source: one shallow cache clone per repository.

A hub and a plain skills repository are both read from a clone under
``data/state/skill_sources/repos/<key>/repo`` (the two public hub rows share one clone because they read
one repository). A GitHub HTTPS read first goes without the configured token (this computer's git
credentials still apply), then retries an authentication refusal once with that token alone (no
credential helper, so its refusal never erases a stored login); other sources use this computer's git
credentials. Reads are local files;
a refresh fetches the newest commit of the configured
branch (or the pinned commit) and is started in the background by whoever shows or searches a catalog.
A pointer entry's author repository is fetched at its exact commit into ``pointers/<key>/repo``.
A source clone keeps the last ``HISTORY_DEPTH`` commits so its catalog can say when each skill last
changed (``last_changed``); a skill unchanged within them has no date. Probes and pointers fetch one.

Git never prompts here (``GIT_TERMINAL_PROMPT=0``, batch SSH): an unreachable or private repository is
an error message on its source row, never a hidden dialog. No credential is written into a URL, an
argument or a log line. Every git process runs through the shared bounded runner, which kills the whole
process tree on timeout. A preparation interrupted by a process death records its writer before it
touches the index, so a retry can reclaim an index lock only against that recorded writer proven gone
(#6779); a lock of unknown ownership is left for Git's own refusal (#6771: its age proves nothing).
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import logging
import os
import pathlib
import threading
import time
import urllib.parse
import uuid
from typing import Any, Dict, Optional

from ouroboros.git_selection import (BOOT_CHECKOUT_TIMEOUT_SEC, BootCheckoutUnverified, checkout_for_boot,
                                     without_repository_overrides)
from ouroboros.secret_masking import redact_known_values
from ouroboros.utils import atomic_write_json, read_json_dict, utc_now_iso

log = logging.getLogger(__name__)

STATE_DIRNAME = "skill_sources"
FETCH_TIMEOUT_SEC = 180
HISTORY_DEPTH = 100
_LOCK_STALE_SEC = 3 * FETCH_TIMEOUT_SEC
_INDEX_WRITER_STAMP_NAME = "ouroboros-index-writer"  # the cache's recorded index writer, inside its .git
_INDEX_LOCK_GRACE_SEC = 5.0  # an orphaned child of a proven-dead writer still finishes its own index write within this
_THREADS: Dict[str, threading.Thread] = {}
_THREADS_LOCK = threading.Lock()


class SkillSourceFetchError(RuntimeError):
    """A git fetch of a source failed; the message names the repository, never a credential."""


def sources_state_root(drive_root: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(drive_root) / "state" / STATE_DIRNAME


def _key(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()[:20]


def repo_cache_dir(drive_root: pathlib.Path, row: Dict[str, Any]) -> pathlib.Path:
    """The cache folder of the repository a git-hosted row reads (shared by rows of one repository)."""
    selector = str(row.get("commit") or row.get("ref") or "")
    return sources_state_root(drive_root) / "repos" / _key(str(row.get("url") or ""), selector)


def clone_dir(drive_root: pathlib.Path, row: Dict[str, Any]) -> pathlib.Path:
    return repo_cache_dir(drive_root, row) / "repo"


def view_cache_dir(drive_root: pathlib.Path, row: Dict[str, Any]) -> pathlib.Path:
    """A snapshot belongs to url/ref/path; parts of the same view share it and all views share the clone."""
    cache = repo_cache_dir(drive_root, row)
    path = str(pathlib.PurePosixPath(str(row.get("path") or ".")))
    return cache if path == "." else cache / "views" / _key(path)


def read_meta(drive_root: pathlib.Path, row: Dict[str, Any]) -> Dict[str, Any]:
    return read_json_dict(repo_cache_dir(drive_root, row) / "meta.json") or {}


def _git_env(url: str) -> tuple[Dict[str, str], list[str]]:
    env = without_repository_overrides(os.environ)
    env.update({"GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never", "GIT_LFS_SKIP_SMUDGE": "1"})
    env.setdefault("GIT_SSH_COMMAND", "ssh -o BatchMode=yes")
    secrets = []
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme == "https" and parsed.hostname == "github.com":
        from ouroboros.tools.github import github_token_from_env_or_settings

        token = github_token_from_env_or_settings()
        if token:
            encoded = base64.b64encode(f"x-access-token:{token}".encode("utf-8")).decode("ascii")
            secrets = [token, encoded]
    return env, secrets


def _git(args: list[str], *, cwd: pathlib.Path, timeout: float = FETCH_TIMEOUT_SEC, url: str = "") -> str:
    from supervisor.git_ops import _run_git_process_bounded

    env, secrets = _git_env(url)
    first = None
    try:
        code, out, err = _run_git_process_bounded(["git", *args], timeout=timeout, cwd=cwd, env=env)
        # GitHub hides private repositories from readers without access. Other failures (DNS,
        # missing refs, local I/O) cannot be repaired by sending a credential.
        if code and args[0] == "fetch" and secrets and any(marker in str(err or out).lower() for marker in (
                "could not read username", "could not read password", "authentication failed",
                "repository not found", "returned error: 401", "returned error: 403")):
            first = str(err or out or "")
            # The empty helper clears this computer's credential helpers for the retry: a
            # refused token must not make git erase the login a helper stored.
            index = int(env.get("GIT_CONFIG_COUNT") or "0")
            env = {**env, "GIT_CONFIG_COUNT": str(index + 2),
                   f"GIT_CONFIG_KEY_{index}": "http.https://github.com/.extraheader",
                   f"GIT_CONFIG_VALUE_{index}": f"AUTHORIZATION: basic {secrets[1]}",
                   f"GIT_CONFIG_KEY_{index + 1}": "credential.helper",
                   f"GIT_CONFIG_VALUE_{index + 1}": ""}
            code, out, err = _run_git_process_bounded(["git", *args], timeout=timeout, cwd=cwd, env=env)
    except Exception as exc:
        code, out, err = 1, "", str(exc)
    if code != 0:
        def clean(text: Any) -> str:
            return " ".join(redact_known_values(str(text or ""), secrets).split())

        detail = clean(err or out)[:400] or f"git {args[0]} failed with exit code {code}"
        if first is not None:  # both answers: a refused token can hide a mistyped or deleted repository
            detail = f"{clean(first)[:300]} Retrying with the configured GitHub token failed too: {detail}"
        raise SkillSourceFetchError(detail) from None
    return str(out or "")


def _origin_text(url: str) -> str:
    return url if "://" in url or "@" in url else pathlib.Path(url).as_uri()


def _index_paths(target: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """This cache's Git index lock and the stamp of the preparation that last wrote its index."""
    git_dir = target / ".git"  # every cache owns a standalone Git directory (``_cache_checkout``)
    return git_dir / "index.lock", git_dir / _INDEX_WRITER_STAMP_NAME


def _writer_gone(pid: int, born: str) -> bool:
    """Whether a recorded writer is proven dead: only confirmed death or a different measured birth
    disproves a stamped owner (#6771's distinction); an unrecorded or unknown birth never does."""
    from ouroboros.platform_layer import pid_provably_gone
    from ouroboros.process_identity import different_birth, own_kernel_birth, process_kernel_birth

    if pid_provably_gone(pid):
        return True
    if not born:
        return False
    live = own_kernel_birth() if pid == os.getpid() else process_kernel_birth(pid) or ""
    return different_birth(live, born)


def _read_index_writer_stamp(stamp_path: pathlib.Path) -> Optional[tuple[int, str]]:
    """The ``(pid, birth)`` of the preparation that last recorded this cache's index writer, or None."""
    from ouroboros import platform_lock_stamp

    try:
        with open(stamp_path, "rb", buffering=0) as stream:
            pid, born, _completed = platform_lock_stamp.read(stream.read(512), windows=os.name == "nt")
    except OSError:
        return None
    return (pid, born) if pid > 0 else None


def _recover_abandoned_index_lock(target: pathlib.Path) -> None:
    """Reclaim the index lock an interrupted preparation of THIS cache abandoned (#6779).

    The preparation recorded its writer before touching the index; only a recorded writer proven
    dead (#6771: the lock's age and emptiness prove nothing) is reclaimed, after a short grace for
    an orphaned child of the dead parent to finish its own fast index write and release the lock.
    The abandoned lock is moved aside, never removed, so its bytes stay inspectable. A lock with no
    record, or a record of a possibly live owner, is left untouched for Git's own refusal: such
    ownership cannot be told from a live writer safely.
    """
    lock_path, stamp_path = _index_paths(target)
    try:
        lock_path.lstat()
    except FileNotFoundError:
        return
    recorded = _read_index_writer_stamp(stamp_path)
    if recorded is None or not _writer_gone(*recorded):
        return  # no recorded writer, or the recorded one may still hold the lock
    pid = recorded[0]
    deadline = time.monotonic() + _INDEX_LOCK_GRACE_SEC
    while time.monotonic() < deadline:
        try:
            lock_path.lstat()
        except FileNotFoundError:
            return  # the orphaned writer finished its own write and released the lock
        time.sleep(0.05)
    abandoned = lock_path.with_name(f"{lock_path.name}.abandoned-{pid}-{uuid.uuid4().hex[:8]}")
    try:
        lock_path.rename(abandoned)
    except OSError as exc:
        log.warning("Could not move the abandoned index lock %s aside: %s", lock_path, exc)
        return
    log.info("Moved the index lock abandoned by the proven-dead writer %s of %s aside to %s",
             pid, target, abandoned)


def _write_index_writer_stamp(target: pathlib.Path) -> pathlib.Path:
    """Record this process as the writer of the cache's index for the duration of its preparation.

    The stamp survives a process death that skips the phase's cleanup, so a later attempt can tell
    an abandoned lock from one a live Git process holds. It is removed when the phase ends.
    """
    from ouroboros.process_identity import own_kernel_birth

    _lock_path, stamp_path = _index_paths(target)
    stamp_path.parent.mkdir(parents=True, exist_ok=True)
    birth = own_kernel_birth()
    stamp = f"pid={os.getpid()}" + (f" birth={birth}" if birth else "") + f" ts={time.time()}\n"
    stamp_path.write_bytes(stamp.encode("utf-8"))
    return stamp_path


def _remove_index_writer_stamp(stamp_path: pathlib.Path) -> None:
    with contextlib.suppress(OSError):
        stamp_path.unlink()


def _checkout_source(target: pathlib.Path, revision: str) -> None:
    """Materialize a disposable source cache without host-default newline conversion.

    A pending retry restores the current HEAD's index before changing revisions so
    checkout still removes tracked files absent from the target, including attributes.
    Initial preparation then empties the index and checks out again to repair stat-clean
    CRLF files: config plus a forced checkout alone can leave them untouched. Payload
    files stay in place until checkout; a partially completed checkout is not rolled back.
    Repository-authored attributes still apply; release hashes remain authoritative.
    An index lock an interrupted preparation of this cache abandoned is reclaimed only against
    its recorded writer proven dead (#6779); every other lock stays for Git to refuse.
    Callers hold the source lock (or own a fresh private probe directory).
    """
    policy = _git(["config", "--local", "--default", "", "--get",
                   "ouroboros.sourceCheckoutPolicy"], cwd=target).strip()
    if policy != "1":
        _git(["config", "--local", "ouroboros.sourceCheckoutPolicy", "pending"], cwd=target)
        _git(["config", "--local", "core.autocrlf", "false"], cwd=target)
        _git(["config", "--local", "core.eol", "lf"], cwd=target)
    _recover_abandoned_index_lock(target)
    stamp = _write_index_writer_stamp(target)
    try:
        if policy == "pending":
            try:
                head = _git(["rev-parse", "--verify", "HEAD"], cwd=target).strip()
            except SkillSourceFetchError:  # A fresh cache may have failed before its first checkout.
                head = ""
            if head:
                _git(["read-tree", head], cwd=target)
        _git(["checkout", "--quiet", "--force", "--detach", revision], cwd=target)
        if policy != "1":
            _git(["read-tree", "--empty"], cwd=target)
            _git(["checkout", "--quiet", "--force", "--detach", revision], cwd=target)
            _git(["config", "--local", "ouroboros.sourceCheckoutPolicy", "1"], cwd=target)
    finally:
        _remove_index_writer_stamp(stamp)


def _cache_checkout(target: pathlib.Path) -> bool:
    """Each cache owns a standalone Git directory; inherited repository paths belong to other children."""
    from supervisor.git_ops import _run_git_process_bounded, host_git_env

    try:
        if target.is_symlink():
            raise BootCheckoutUnverified("the cache directory is a link")
        if (target / ".git").is_file():
            raise BootCheckoutUnverified("the cache does not own a standalone Git directory")
        env = host_git_env(without_repository_overrides(os.environ))
        return checkout_for_boot(target, lambda args: _run_git_process_bounded(
            ["git", *args], cwd=target, env=env, text=False, timeout=BOOT_CHECKOUT_TIMEOUT_SEC), env=env)
    except BootCheckoutUnverified as exc:
        raise SkillSourceFetchError(f"Cannot use the skill source cache: {exc}") from exc


def fetch_tree(target: pathlib.Path, url: str, selector: str, *, depth: int = 1) -> str:
    """Make ``target`` a shallow checkout of ``selector`` (branch, commit or '' for the default branch)
    holding its last ``depth`` commits."""
    if not _cache_checkout(target):
        target.mkdir(parents=True, exist_ok=True)
        if next(target.iterdir(), None) is not None:
            raise SkillSourceFetchError("The skill source cache has files but no Git directory; move it aside before retrying")
        _git(["init", "--quiet"], cwd=target)
        if not _cache_checkout(target):
            raise SkillSourceFetchError("Git did not create a cache checkout")
        _git(["remote", "add", "origin", _origin_text(url)], cwd=target)
    else:
        _git(["remote", "set-url", "origin", _origin_text(url)], cwd=target)
    _git(["fetch", "--depth", str(depth), "--no-tags", "--quiet", "origin", selector or "HEAD"], cwd=target, url=url)
    _checkout_source(target, "FETCH_HEAD")
    _git(["clean", "-ffdxq"], cwd=target)
    return _git(["rev-parse", "HEAD"], cwd=target).strip()


def _locked(lock_path: pathlib.Path, wait_sec: float):
    from ouroboros.platform_layer import acquire_exclusive_file_lock

    return acquire_exclusive_file_lock(lock_path, timeout_sec=wait_sec, stale_sec=_LOCK_STALE_SEC,
                                       owner_aware_stale=True)


def update_clone(drive_root: pathlib.Path, row: Dict[str, Any], *, wait_sec: float = FETCH_TIMEOUT_SEC,
                 after_fetch: Any = None) -> Dict[str, Any]:
    """Fetch the row's repository into its cache clone and return the meta record.

    ``after_fetch(clone_dir, commit)`` runs under the same lock, so a caller can derive a snapshot from
    exactly this commit before another refresh moves the files. A busy cache (another process is
    fetching it) returns the current meta with ``busy: true``; a failure retains the cache and records
    the error, but a partially completed checkout is not rolled back.
    """
    from ouroboros.platform_layer import release_exclusive_file_lock

    cache = repo_cache_dir(drive_root, row)
    cache.mkdir(parents=True, exist_ok=True)
    lock_path = cache / ".lock"
    fd = _locked(lock_path, wait_sec)
    if fd is None:
        return {**read_meta(drive_root, row), "busy": True}
    try:
        meta = read_meta(drive_root, row)
        meta.update({"url": str(row.get("url") or ""), "ref": str(row.get("ref") or ""),
                     "pinned": str(row.get("commit") or "")})
        try:
            commit = fetch_tree(cache / "repo", str(row.get("url") or ""),
                                 str(row.get("commit") or row.get("ref") or ""), depth=HISTORY_DEPTH)
            if after_fetch is not None:
                after_fetch(cache / "repo", commit)
            meta.update({"commit": commit, "fetched_at": utc_now_iso(), "error": "", "error_at": ""})
        except Exception as exc:  # retain the cache; a failed checkout may have partially changed it
            meta.update({"error": str(exc)[:500] or type(exc).__name__, "error_at": utc_now_iso()})
            log.info("Skill source fetch failed for %s: %s", row.get("id"), meta["error"])
        atomic_write_json(cache / "meta.json", meta)
        return meta
    finally:
        release_exclusive_file_lock(lock_path, fd)


def is_refreshing(drive_root: pathlib.Path, row: Dict[str, Any]) -> bool:
    with _THREADS_LOCK:
        thread = _THREADS.get(str(view_cache_dir(drive_root, row)))
        return bool(thread and thread.is_alive())


def refresh_in_background(drive_root: pathlib.Path, row: Dict[str, Any], refresh: Any) -> bool:
    """Run one refresh per view; the shared clone lock serializes different paths of a repository."""
    key = str(view_cache_dir(drive_root, row))
    with _THREADS_LOCK:
        current = _THREADS.get(key)
        if current is not None and current.is_alive():
            return False
        thread = threading.Thread(target=refresh, args=(drive_root, row), daemon=True,
                                  name=f"skill-source-refresh-{row.get('id')}")
        _THREADS[key] = thread
        thread.start()
        return True


def wait_for_refresh(drive_root: pathlib.Path, row: Dict[str, Any], *, timeout: float = 15.0) -> bool:
    """Wait up to ``timeout`` seconds for this view's active background refresh to finish without
    cancelling it; returns True when no refresh thread remains alive."""
    key = str(view_cache_dir(drive_root, row))
    with _THREADS_LOCK:
        thread = _THREADS.get(key)
    if thread is None or not thread.is_alive():
        return True
    thread.join(timeout=max(0.0, float(timeout)))
    return not thread.is_alive()


def fetch_signals(clone: pathlib.Path, branch: str = "signals", *, url: str = "") -> Optional[bytes]:
    """The ``signals.json`` of a hub's signals branch, or ``None`` when it is unavailable."""
    try:
        if not _cache_checkout(clone):
            return None
        _git(["fetch", "--depth", "1", "--no-tags", "--quiet", "origin",
              f"+refs/heads/{branch}:refs/remotes/origin/{branch}"], cwd=clone, timeout=60, url=url)
        return _git(["show", f"refs/remotes/origin/{branch}:signals.json"], cwd=clone, timeout=30).encode("utf-8")
    except SkillSourceFetchError:
        return None


def last_changed(clone: pathlib.Path, paths: Dict[str, str]) -> Dict[str, str]:
    """When each of ``paths`` (``{key: path in the repository}``, ``""`` = all of it) last changed:
    ``{key: ISO time}`` of the newest commit of the fetched history touching it. A path whose newest
    commit is where the shallow history is cut off is left out: its real change may be older."""
    from datetime import datetime, timezone

    wanted: Dict[str, list] = {}
    for key, path in paths.items():
        wanted.setdefault(str(path or "").strip("/"), []).append(key)
    if not wanted:
        return {}
    shallow = clone / ".git" / "shallow"
    cut = set(shallow.read_text(encoding="utf-8").split()) if shallow.is_file() else set()
    out = _git(["log", "-z", "--date-order", "--no-renames", "--no-follow", "--no-color", "--no-show-signature",
                "--name-only", "--format=%x01%H %ct", "HEAD", "--", *([] if "" in wanted else sorted(wanted))],
               cwd=clone, timeout=60)
    seen: Dict[str, str] = {}
    for chunk in out.split("\x01")[1:]:
        header, _, names = chunk.partition("\0")
        sha, _, stamp = header.partition(" ")
        when = "" if sha in cut else datetime.fromtimestamp(int(stamp), timezone.utc).isoformat()
        for name in filter(None, (part.strip("\n") for part in names.split("\0"))):
            path = pathlib.PurePosixPath(name)
            for prefix in (path, *path.parents):  # the newest commit touching a path is listed first
                for key in wanted.get("" if str(prefix) == "." else str(prefix), ()):
                    seen.setdefault(key, when)
    return {key: when for key, when in seen.items() if when}


def checkout_at_commit(drive_root: pathlib.Path, url: str, commit: str) -> pathlib.Path:
    """A local tree of ``url`` at exactly ``commit`` (a pointer entry or a base release), cached by both."""
    from ouroboros.platform_layer import release_exclusive_file_lock
    from ouroboros.skill_sources import validate_git_url

    validate_git_url(url)
    cache = sources_state_root(drive_root) / "pointers" / _key(url, commit)
    target = cache / "repo"
    cache.mkdir(parents=True, exist_ok=True)
    fd = _locked(cache / ".lock", FETCH_TIMEOUT_SEC)
    if fd is None:
        raise SkillSourceFetchError("another process is fetching this release; try again shortly")
    try:
        if _cache_checkout(target):
            try:
                current = _git(["rev-parse", "HEAD"], cwd=target, timeout=30).strip()
            except SkillSourceFetchError:
                current = ""
            if current == commit:
                # Matching pointers are immutable once prepared: consumers keep
                # reading after this lock is released. Publish only after success.
                policy = _git(["config", "--local", "--default", "", "--get",
                               "ouroboros.sourceCheckoutPolicy"], cwd=target).strip()
                if policy != "1":
                    _checkout_source(target, commit)
                return target
        if fetch_tree(target, url, commit) != commit:
            raise SkillSourceFetchError(f"the repository did not serve commit {commit}")
        return target
    finally:
        release_exclusive_file_lock(cache / ".lock", fd)


def scratch_dir(drive_root: pathlib.Path, label: str) -> pathlib.Path:
    """A fresh private folder under the sources state root (probes, merge inputs)."""
    path = sources_state_root(drive_root) / ".scratch" / f"{label}-{uuid.uuid4().hex[:12]}"
    path.mkdir(parents=True)
    return path


__all__ = [
    "FETCH_TIMEOUT_SEC", "HISTORY_DEPTH", "SkillSourceFetchError", "checkout_at_commit", "clone_dir",
    "fetch_signals", "fetch_tree", "is_refreshing", "last_changed", "read_meta", "refresh_in_background",
    "repo_cache_dir", "scratch_dir", "sources_state_root", "update_clone", "view_cache_dir", "wait_for_refresh",
]
