"""Own-body authoring candidates: unfinished self-change never enters serving imports.

An ordinary author of Ouroboros's body — a queued root, a direct turn, an
evolution cycle — writes a task-owned linked ``git worktree`` of the serving
repository instead of the checkout the running server imports. The candidate
starts from the serving HEAD COMMIT (never the serving tree's dirt), lives under
the existing isolated worktree root, and is one more ``kind`` of row in the
existing worktree registry, which is what restores the same binding through a
retry, a Resume or a new worker.

Binding is one fact used by every consumer. ``bind`` points the tool context's
body root (``repo_dir`` / ``system_repo_dir`` / ``branch_dev``) at the
candidate, so target resolution, the mode and protected-path guards, the
handlers, process cwd, the review subject and commit all see ONE identity and
keep treating it as Ouroboros's own body — a candidate is never an external
workspace. The checkout that is actually running stays reachable as
``serving_repo_dir_for``: governance for review, restart and rollback read it.

Nothing here chooses an adoption. ``body_adoption`` owns the restart-bound
transition of an exact reviewed candidate commit into the serving checkout.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pathlib
import re
import subprocess
import sys
import threading
import time
from typing import Any, Dict, Iterable, List, Optional

from ouroboros import ready_copy, subagent_worktrees as _wt, worktree_removal
from ouroboros.launch_roots import packaged_body
from ouroboros.utils import append_jsonl, utc_now_iso

log = logging.getLogger(__name__)

KIND = "body_candidate"
BRANCH_PREFIX = "candidate/"
# Private preservation pins: reachable objects for retained work, never a published line.
PIN_PREFIX = "refs/ouroboros/candidates/"
# Parallel tool calls of one task reach the seam together: only one may provision, and none
# may bind a checkout that is still being populated.
_prepare_lock = threading.RLock()
_BODY_ROOTS = ("active_workspace", "system_repo")


class CandidateRefused(Exception):
    """A typed refusal to prepare or resume a candidate; nothing was changed."""

    def __init__(self, code: str, text: str):
        super().__init__(text)
        self.code, self.text = code, text


# --------------------------------------------------------------------------- #
# Identity and accessors
# --------------------------------------------------------------------------- #
def _metadata(ctx: Any) -> Dict[str, Any]:
    metadata = getattr(ctx, "task_metadata", None)
    return metadata if isinstance(metadata, dict) else {}


def owner_id(ctx: Any) -> str:
    """The task lineage that owns a candidate: the root task, else this task."""
    return str(_metadata(ctx).get("root_task_id") or getattr(ctx, "task_id", "") or "").strip()


def descriptor(ctx: Any) -> Dict[str, Any]:
    """The candidate this context is bound to, or ``{}``."""
    value = _metadata(ctx).get("body_candidate")
    return value if isinstance(value, dict) and value.get("path") else {}


def is_bound(ctx: Any) -> bool:
    return bool(descriptor(ctx)) and getattr(ctx, "serving_repo_dir", None) is not None


def serving_repo_dir_for(ctx: Any) -> pathlib.Path:
    """The checkout the running server imports, whatever this context authors."""
    serving = getattr(ctx, "serving_repo_dir", None)
    return pathlib.Path(serving or getattr(ctx, "system_repo_dir", None) or getattr(ctx, "repo_dir"))


def serving_alias_root(ctx: Any, root: Any) -> Optional[pathlib.Path]:
    """The serving checkout whose spelling of a body path still names ``root``'s file.

    Only when ``root`` IS this context's bound candidate and holds no entry named like
    the serving checkout (which would make ``repo/x`` a genuine nested path).
    """
    bound = descriptor(ctx)
    if not bound or not is_bound(ctx):
        return None
    candidate = pathlib.Path(str(bound["path"])).resolve(strict=False)
    serving = serving_repo_dir_for(ctx).resolve(strict=False)
    if pathlib.Path(root).resolve(strict=False) != candidate or (candidate / serving.name).exists():
        return None
    return serving


def _git(cwd: Any, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return _wt._git(pathlib.Path(cwd), *args, check=check)


# Git's own whole plain discovery miss (normal, or at a filesystem boundary), read in a
# probe-local C locale so a localized build can neither hide the miss nor turn some
# other failure into "no repository"; a diagnostic that merely starts like it is not it.
# At a filesystem boundary Git names the first parent it did NOT search (setup.c shortens
# to the parent and stops on its other device before checking its .git).
_PROBE_NO_REPO = re.compile(  # die() ends its message with exactly one newline
    r"fatal: not a git repository (?:\(or any of the parent directories\): \.git"
    r"|\(or any parent up to mount point (?P<unsearched>[^\n]+)\)\n"
    r"Stopping at filesystem boundary \(GIT_DISCOVERY_ACROSS_FILESYSTEM not set\)\.)\n")
_PROBE_LOCALE = {"LC_ALL": "C", "LANG": "C", "LANGUAGE": "C"}
# Trace targets that config can also enable; "0" in the environment overrides config.
_TRACE2_TARGETS = ("GIT_TRACE2", "GIT_TRACE2_PERF", "GIT_TRACE2_EVENT")
# Git for Windows reroutes a child's whole stream per these (git(1) on Windows: a path, "off",
# and "2>&1" on stderr), so a setting inherited from the owner's shell reads the miss off the
# captured pipe, into stdout or a named file. Absent, as on every plain install, Git writes the
# handles it was spawned with: this probe's normal capture environment.
_REDIRECT_VARS = ("GIT_REDIRECT_STDOUT", "GIT_REDIRECT_STDERR")


def _probe_env() -> Dict[str, str]:
    """This one read's environment: C locale, Git tracing off and Git for Windows' stream
    redirection off, as review capture does for its listing, so requested trace lines or
    rerouted streams cannot hide the canonical miss. Every other Git command keeps the
    owner's tracing and redirection."""
    quiet = {key: "0" for key in (*os.environ, *_TRACE2_TARGETS) if key.startswith("GIT_TRACE")}
    env = _wt._host_env(**_PROBE_LOCALE, **quiet)
    for key in _REDIRECT_VARS:
        env.pop(key, None)
    return env


def _serving_worktree(serving: Any) -> bool:
    """Whether the serving checkout is the root of its own Git working tree, by one Git read.

    False only for Git's whole plain discovery miss (nothing on stdout, the canonical stderr) with
    no ``.git`` where Git searched (``workspace_admission.has_git_metadata``, bounded by a
    filesystem boundary Git names and by ``GIT_CEILING_DIRECTORIES`` as Git reads it):
    an image without Git, the disclosed in-place contract. An installed package refuses
    ``PACKAGED_INSTALLATION`` before Git is asked. Anything else refuses
    ``CANDIDATE_UNAVAILABLE`` and never provisions (#4277): a folder inside another
    repository's working tree (no packaging contract proves an in-place install there),
    a directory Git answers is outside the working tree (``false``), a probe Git failed
    (its redacted diagnostic; stdout when stderr is empty) or one that could not run (its
    error class only, never the raw exception).
    """
    from ouroboros.workspace_admission import _git_root_probe_failure, has_git_metadata, kept_path

    if packaged_body(serving):  # before any Git: neither a candidate nor an edit in place
        from ouroboros.deployment_policy import body_replacement_refusal

        raise CandidateRefused("PACKAGED_INSTALLATION", body_replacement_refusal())

    # Git on macOS reads its cwd as the spelling the volume keeps (getcwd) and compares a
    # GIT_CEILING_DIRECTORIES entry against that spelling literally, so the confirmation
    # walks in Git's own frame (``kept_path``): a case-respelled address cannot extend the
    # metadata search past a configured ceiling, and an entry spelled in another case keeps
    # not matching, exactly as Git treats it. Elsewhere kept_path is the resolved spelling,
    # so this changes nothing off macOS.
    checkout = kept_path(pathlib.Path(serving).resolve(strict=False))
    refusal = f"no candidate can be prepared and nothing was edited in place: the serving body at {checkout}"
    try:  # --show-prefix: empty at a working tree's root, the path below it when nested
        probe = _wt._git(checkout, "rev-parse", "--is-inside-work-tree", "--show-prefix",
                         check=False, env=_probe_env())
    except (OSError, subprocess.SubprocessError) as exc:  # the raw exception may name paths
        raise CandidateRefused("CANDIDATE_UNAVAILABLE", f"{refusal} could not be probed ({type(exc).__name__}).") from exc
    answer = (probe.stdout or "").split("\n")  # Git's whole answer: its word, its prefix line, then nothing
    if probe.returncode == 0 and len(answer) == 3 and answer[0] == "true" and answer[2] == "":
        if not answer[1]:
            return True
        raise CandidateRefused(
            "CANDIDATE_UNAVAILABLE",
            f"{refusal} is a folder inside another repository's Git working tree, not its root, and "
            f"no packaging contract proves an in-place install there.")
    stderr = probe.stderr or ""
    miss = _PROBE_NO_REPO.fullmatch(stderr) if probe.returncode == 128 and not probe.stdout else None
    unsearched = pathlib.Path(miss["unsearched"]).resolve(strict=False) if miss and miss["unsearched"] else None
    if miss and not has_git_metadata(checkout, mount_boundary=unsearched):
        return False
    if probe.returncode == 0 and answer[0] == "false":
        raise CandidateRefused("CANDIDATE_UNAVAILABLE",
                               f"{refusal} is outside the Git working tree, by Git's own answer.")
    diagnostic = _git_root_probe_failure(subprocess.CompletedProcess(  # stdout stands in for empty stderr
        probe.args, probe.returncode, probe.stdout, stderr or probe.stdout or ""))
    raise CandidateRefused("CANDIDATE_UNAVAILABLE", f"{refusal} could not be confirmed a Git working tree ({diagnostic}).")


def packaged_refusal(ctx: Any, resume: str = "") -> CandidateRefused:
    """Why an installed package opens no candidate, and where this work's (or the one ``resume`` names) goes on: its
    record, branch and files stay with the source checkout that made them, which may share this data root (#6067)."""
    from ouroboros.deployment_policy import body_replacement_refusal

    row = _select(resume) if resume else find(owner_id(ctx)) or find(continuation_predecessor(ctx))
    kept = (f" Candidate {row.get('candidate_id')} (branch {row.get('branch')}, folder {row.get('path')}) is kept. To "
            f"continue it, run Ouroboros from its source checkout {row.get('repo_dir')}." if row else "")
    return CandidateRefused("PACKAGED_INSTALLATION", body_replacement_refusal() + kept)


def _rows(data_dir: Optional[Any] = None, *, op: str = "", strict: bool = False) -> List[Dict[str, Any]]:
    return [row for row in _wt._records(data_dir, op=op, strict=strict) if row.get("kind") == KIND]


def list_candidates(data_dir: Optional[Any] = None) -> List[Dict[str, Any]]:
    """Registered candidates (soft read for context facts and inspection)."""
    return _rows(data_dir)


def find(owner: str, data_dir: Optional[Any] = None, *, strict: bool = False) -> Optional[Dict[str, Any]]:
    owner = str(owner or "").strip()  # ``strict``: an unreadable copy record raises
    return next((row for row in (_rows(data_dir, strict=strict) if owner else [])
                 if row.get("task_id") == owner and not row.get("retiring")), None)


def context_fact(owner: str = "", data_dir: Optional[Any] = None, *, limit: int = 8) -> List[Dict[str, Any]]:
    """Retained candidates as one compact Runtime fact: a registry read, no Git process.

    The mind sees what exists and who owns it, so continuing one is a deliberate
    ``prepare_self_change(resume=...)`` and never an inference from a room or a date.
    A candidate the GC is retiring is left out: no resume would accept it. An installed
    package opens none, so there each names the source checkout to continue it in.
    """
    elsewhere = packaged_body()
    rows = sorted((row for row in list_candidates(data_dir) if not row.get("retiring")),
                  key=lambda row: float(row.get("created_at") or 0), reverse=True)
    shown: List[Dict[str, Any]] = [{
        "id": row.get("candidate_id"), "owner_task": row.get("task_id"), "branch": row.get("branch"),
        "path": row.get("path"), "base": str(row.get("base_sha") or "")[:12],
        "reviewed_commits": len(row.get("reviewed_commits") or []),
        "yours": bool(owner) and row.get("task_id") == owner,
        **({"continue_in_source_checkout": row.get("repo_dir")} if elsewhere else {}),
    } for row in rows[:limit]]
    if len(rows) > limit:
        shown.append({"omitted": len(rows) - limit, "source": "state/private_copies/*.json (kind=body_candidate records)"})
    return shown


# One wall-clock bound for all open neighbours' lock-free Git reads at a bind: a transport bound, never a judgment.
_NEIGHBOUR_READ_SECONDS = 3.0


def _changed_now(row: Dict[str, Any], deadline: float) -> str:
    """One neighbour's changed paths at this moment against its base (committed, staged, unstaged, untracked),
    read without its index lock; a failure or the time bound reads as such, never as nothing changed."""
    from ouroboros.git_observation import host_git_env

    path, base = str(row.get("path") or ""), str(row.get("base_sha") or "")
    if not os.path.isdir(path):
        return "its checkout is missing"
    names: set = set()
    for argv in (["status", "--porcelain=v1", "-z", "--no-renames"],
                 *([["diff", "--name-only", "-z", "--no-renames", base, "HEAD", "--"]] if base else [])):
        try:
            if (left := deadline - time.monotonic()) <= 0:
                raise subprocess.TimeoutExpired(argv, 0)
            out = subprocess.run(["git", *argv], cwd=path, capture_output=True, env=host_git_env(), check=True,
                                 timeout=left).stdout
        except subprocess.TimeoutExpired:
            return "changed paths not read (time bound)"
        except Exception as exc:
            return f"changed paths unreadable ({type(exc).__name__})"
        entries = out.decode("utf-8", "surrogateescape").split("\0")
        names.update(entry[3:] if argv[0] == "status" else entry for entry in entries if entry)
    shown = sorted(names)
    return (f"changed {', '.join(shown[:8])}" + (f" (+{len(shown) - 8} more in that path)" if len(shown) > 8 else "")
            if shown else "nothing changed yet")


def neighbour_note(ctx: Any, *, with_ended: bool = False) -> str:
    """Other body candidates at a bind, read now and never stored: open owners in full with this moment's changed
    paths, ended owners as a count (``with_ended``; the Runtime ``body_candidates`` fact lists them). Without an
    open neighbour or ``with_ended`` it says nothing. Never raises into the write it accompanies."""
    try:
        owner = owner_id(ctx)
        rows = [row for row in list_candidates() if not row.get("retiring") and row.get("task_id") != owner]
        try:
            from ouroboros.task_store import task_drive_status

            stored = {task_id: status for task_id, (status, _drive) in task_drive_status(
                _wt._data_dir(_results_root(ctx)), [str(row.get("task_id") or "") for row in rows]).items()}
        except Exception:
            stored = None  # unknown stays unknown: only a stored final status counts as ended
        from ouroboros.task_status import FINAL_STATUSES

        rows.sort(key=lambda row: max(float(row.get("created_at") or 0), float(row.get("used_at") or 0)), reverse=True)
        unknown = "status unreadable" if stored is None else "no task record"
        open_rows = [(row, state) for row in rows
                     if (state := (stored or {}).get(str(row.get("task_id") or ""), unknown)) not in FINAL_STATUSES]
        ended = len(rows) - len(open_rows)
        if not open_rows and not (with_ended and ended):
            return ""
        deadline = time.monotonic() + _NEIGHBOUR_READ_SECONDS
        lines = [f"- {row.get('candidate_id')}: task {row.get('task_id')} ({state}), branch {row.get('branch')}, "
                 f"base {str(row.get('base_sha') or '')[:12]}, path {row.get('path')}: {_changed_now(row, deadline)}"
                 for row, state in open_rows[:8]]
        if len(open_rows) > 8:
            lines.append(f"- {len(open_rows) - 8} more open: state/private_copies/*.json (kind=body_candidate records)")
        if with_ended and ended:
            lines.append(f"- {ended} more belong to ended tasks: retained work, listed in the Runtime body_candidates "
                         "fact; prepare_self_change(resume=<id>) continues one.")
        return "Other body candidates, read now (never stored):\n" + "\n".join(lines)
    except Exception as exc:
        log.debug("body candidate neighbour note failed", exc_info=True)
        return f"Other body candidates: unreadable now ({type(exc).__name__})."


def _select(selector: str, data_dir: Optional[Any] = None) -> Optional[Dict[str, Any]]:
    selector = str(selector or "").strip()
    for row in _rows(data_dir) if selector else []:
        if not row.get("retiring") and selector in (
                row.get("candidate_id"), row.get("task_id"), row.get("path"), row.get("branch")):
            return row
    return None


def _event(data_dir: Optional[Any], kind: str, **fields: Any) -> None:
    try:
        append_jsonl(_wt._data_dir(data_dir) / "logs" / "events.jsonl",
                     {"ts": utc_now_iso(), "type": kind, **fields})
    except Exception:
        log.debug("body candidate event append failed", exc_info=True)


# --------------------------------------------------------------------------- #
# Provisioning and ownership
# --------------------------------------------------------------------------- #
def _provision(serving: pathlib.Path, owner: str, data_dir: Optional[Any]) -> Dict[str, Any]:
    """A new candidate at the serving HEAD commit: row first, then the admin dir."""
    serving = serving.resolve()
    if not _serving_worktree(serving):
        raise CandidateRefused(
            "CANDIDATE_UNAVAILABLE",
            f"the serving body at {serving} is not a Git working tree, so no candidate can be prepared.")
    root, data_root = _wt._resolve_root(), _wt._data_dir(data_dir)
    safe = _wt._safe_name(owner)
    candidate_id = f"body_{safe}"
    wt_path = _wt.copy_path(root, candidate_id).resolve()
    _wt._assert_root_isolated(wt_path, serving, data_root)
    base_sha = _git(serving, "rev-parse", "--verify", "HEAD^{commit}").stdout.strip()
    serving_branch = _git(serving, "symbolic-ref", "-q", "--short", "HEAD", check=False).stdout.strip()
    common = pathlib.Path(_git(serving, "rev-parse", "--git-common-dir").stdout.strip())
    git_dir = str((common if common.is_absolute() else serving / common).resolve())
    branch = f"{BRANCH_PREFIX}{safe}"
    row: Dict[str, Any] = {
        "kind": KIND, "candidate_id": candidate_id, "task_id": owner, "owners": [owner],
        "path": str(wt_path), "branch": branch, "base_sha": base_sha, "repo_dir": str(serving),
        "git_dir": git_dir, "serving_branch": serving_branch, "created_at": time.time(),
        "reviewed_commits": [],
    }
    root.mkdir(parents=True, exist_ok=True)
    with _wt._record_lock(wt_path, data_dir, op="provision_body_candidate", task_id=owner):
        if _wt._record_at(wt_path, data_dir, op="provision_body_candidate") is not None or wt_path.exists():
            raise CandidateRefused(
                "CANDIDATE_PATH_OCCUPIED",
                f"{wt_path} already holds work that is not recorded for this task; it was left untouched.")
        # A branch left by an earlier candidate of this owner may carry unique
        # commits: never move it, take the next free name instead.
        suffix = 1
        while _git(serving, "show-ref", "--verify", "--quiet", f"refs/heads/{branch}", check=False).returncode == 0:
            suffix += 1
            branch = f"{BRANCH_PREFIX}{safe}-{suffix}"
        row["branch"] = branch
        _wt._put_record(row, data_dir)  # the record before the admin dir
        _wt._forget_checkout(serving, wt_path)  # a crashed earlier attempt's registration of this path
        _git(serving, "worktree", "add", "--no-checkout", "-b", branch, str(wt_path), base_sha)
    row = _populate(row, data_dir)
    _event(data_dir, "body_candidate_prepared", candidate_id=candidate_id, owner=owner,
           path=str(wt_path), branch=branch, base_sha=base_sha)
    return row


# --------------------------------------------------------------------------- #
# A leftover worktree index lock (#6771)
# --------------------------------------------------------------------------- #
def _index_lock_of(checkout: Any) -> Optional[pathlib.Path]:
    """The checkout's own ``index.lock`` if one is there, else ``None``.

    A linked worktree's index lives in its OWN Git dir — the ``gitdir:`` its ``.git``
    gitfile names — never in the common dir; that is where an interrupted checkout's
    leftover lock sits. An unreadable gitfile names no lock: the populate proceeds as
    before and Git answers for itself."""
    try:
        gitdir = worktree_removal.worktree_gitdir(pathlib.Path(str(checkout)))
    except (OSError, ValueError):
        return None
    lock = gitdir / "index.lock"
    return lock if lock.is_file() else None


def _proc_fd_verdict(lock: pathlib.Path) -> str:
    """Linux: the kernel's own answer — every process's open descriptors, read from
    ``/proc``, matched against the lock's path. A process whose descriptor table cannot
    be read leaves the verdict ``unknown``: an unreadable neighbour may hold it."""
    target = str(lock)
    try:
        canonical = os.path.realpath(target)
    except OSError:
        return "unknown"
    try:
        entries = os.listdir("/proc")
    except OSError:
        return "unknown"
    for entry in entries:
        if not entry.isdigit():
            continue
        fd_dir = f"/proc/{entry}/fd"
        try:
            descriptors = os.listdir(fd_dir)
        except OSError:
            return "unknown"
        for descriptor in descriptors:
            try:
                linked = os.readlink(f"{fd_dir}/{descriptor}")
            except FileNotFoundError:
                continue  # closed mid-scan
            except OSError:
                return "unknown"
            if linked == target or linked == canonical:
                return "held"
    return "stale"


def _lsof_verdict(lock: pathlib.Path) -> str:
    """Elsewhere (macOS, the BSDs): ``lsof``'s open-file table is the holder list.
    Without ``lsof`` the lock stays: unproven, so kept."""
    try:
        probe = subprocess.run(["lsof", "-t", "--", str(lock)], capture_output=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if probe.returncode == 0:
        return "held"
    if probe.returncode == 1:
        return "stale"  # lsof found nothing
    return "unknown"


def _windows_writer_verdict(lock: pathlib.Path, checkout: Any) -> str:
    """Windows: Git for Windows leaves no open handle that blocks a write or a delete, so
    the file itself cannot show a live writer; liveness is read from the process table
    instead. A ``git`` whose cwd is inside the checkout, or whose command line names the
    checkout or its Git dir, may still be using the index. Another account's unreadable
    process cannot write this user's lock and is skipped; psutil missing or a failed
    enumeration reads as ``unknown`` — never as stale."""
    try:
        import psutil
    except ImportError:
        return "unknown"
    checkout_s = os.path.normcase(str(checkout))
    try:
        gitdir = worktree_removal.worktree_gitdir(pathlib.Path(str(checkout)))
    except (OSError, ValueError):
        gitdir = None
    gitdir_s = os.path.normcase(str(gitdir)) if gitdir is not None else ""
    try:
        processes = psutil.process_iter(["pid", "name"])
    except Exception:
        return "unknown"
    for proc in processes:
        try:
            name = (proc.info.get("name") or "").lower()
        except Exception:
            continue
        if not name.startswith("git"):
            continue
        try:
            cwd = os.path.normcase(proc.cwd() or "")
        except psutil.NoSuchProcess:
            continue
        except (psutil.AccessDenied, OSError):
            cwd = ""  # another account's process: it cannot write this lock; the cmdline still reads
        try:
            argv = [os.path.normcase(part) for part in (proc.cmdline() or [])]
        except psutil.NoSuchProcess:
            continue
        except (psutil.AccessDenied, OSError):
            argv = []
        near = bool(cwd) and (cwd == checkout_s or cwd.startswith(checkout_s + os.sep))
        if not near and any(checkout_s in part or (gitdir_s and gitdir_s in part) for part in argv):
            near = True
        if near:
            return "held"
    return "stale"


def _index_lock_verdict(lock: pathlib.Path, checkout: Any) -> str:
    """Whether a process may still be using ``lock``: ``absent``, ``stale``, ``held`` or
    ``unknown``. Only ``stale`` — a positive proof that nothing can hold it — reclaims
    the lock; its age and its emptiness prove nothing either way (#6771)."""
    try:
        lock.stat()
    except FileNotFoundError:
        return "absent"
    except OSError:
        return "unknown"
    if sys.platform == "win32":
        return _windows_writer_verdict(lock, checkout)
    if sys.platform.startswith("linux"):
        return _proc_fd_verdict(lock)
    return _lsof_verdict(lock)


def _reclaim_leftover_index_lock(row: Dict[str, Any], data_dir: Optional[Any]) -> None:
    """Reclaim an interrupted checkout's leftover ``index.lock`` — and only that one (#6771).

    The lock belongs to whichever process holds it, never to its age: an old empty file
    proves as little as a fresh one. Only a positive proof that no process can still be
    using it (``_index_lock_verdict``) reclaims it, and the re-populate that follows then
    loses nothing: the row is not ``ready``, so no author ever saw this checkout, its
    branch and record keep whatever they hold, and ``reset --hard`` rebuilds the index.
    A lock that may still be in use — or one this platform cannot prove unheld — is KEPT
    and the prepare refused, never removed from under a live writer."""
    lock = _index_lock_of(row.get("path"))
    if lock is None:
        return
    verdict = _index_lock_verdict(lock, row.get("path"))
    if verdict != "stale":
        reason = ("a live process may still be using it" if verdict == "held"
                  else "this platform cannot prove that no process holds it")
        raise CandidateRefused(
            "CANDIDATE_INDEX_LOCKED",
            f"candidate {row.get('candidate_id')}'s worktree still holds an index lock at {lock}: {reason}. "
            "It was kept and nothing was changed; retry prepare_self_change once that writer has finished.")
    try:
        lock.unlink()
    except FileNotFoundError:
        return  # its writer finished between the proof and the reclaim
    except OSError as exc:
        raise CandidateRefused(
            "CANDIDATE_INDEX_LOCKED",
            f"candidate {row.get('candidate_id')}'s index lock at {lock} could not be reclaimed "
            f"({type(exc).__name__}); it was kept and nothing was changed.")
    log.info("reclaimed candidate %s's stale worktree index lock at %s", row.get("candidate_id"), lock)
    _event(data_dir, "body_candidate_index_lock_reclaimed",
           candidate_id=row.get("candidate_id"), path=str(row.get("path")), lock=str(lock))


def _populate(row: Dict[str, Any], data_dir: Optional[Any] = None) -> Dict[str, Any]:
    """Check the files out (outside the lock: tree-proportional; no post-checkout hook), then mark ``ready``.

    A row that is not ``ready`` was never handed to an author — a crash between
    the admin dir and the checkout leaves an EMPTY index, where a commit would
    delete the whole body — so populating it again loses nothing.

    An interrupted checkout can leave its ``index.lock`` behind (#6771): a stale one is
    reclaimed before the checkout runs, while a lock a process may still hold refuses
    this populate and is kept.
    """
    if row.get("ready"):
        return row
    _reclaim_leftover_index_lock(row, data_dir)
    ready_copy.start_from_ready(row["path"])
    _git(row["path"], "reset", "--hard", "--quiet", "--no-recurse-submodules")
    return _update_row(row, lambda entry: entry.__setitem__("ready", True), data_dir)


def _update_row(row: Dict[str, Any], change, data_dir: Optional[Any] = None) -> Dict[str, Any]:
    """Read-modify-write of one candidate record under that record's lock."""
    def apply(entry: Dict[str, Any]) -> Dict[str, Any]:
        if entry.get("kind") != KIND:
            raise CandidateRefused("CANDIDATE_MISSING", "the candidate's record is gone; nothing was changed.")
        if entry.get("retiring"):
            raise CandidateRefused("CANDIDATE_MISSING", "the candidate is being retired; nothing was changed.")
        change(entry)
        return entry

    updated = _wt._update_record(str(row.get("path") or ""), apply, data_dir, op="update_body_candidate",
                                 task_id=str(row.get("task_id") or ""))
    if updated is None:
        raise CandidateRefused("CANDIDATE_MISSING", "the candidate's record is gone; nothing was changed.")
    return dict(updated)


def _recorded_terminal(task_id: str, results_root: Any) -> bool:
    """Positive lifecycle evidence only: an unreadable or missing record is not terminal (a missing one by its typed row).
    A row its writer derived as a stable final (``task_store.stable_finals``) answers from its columns, its body unread:
    a body damaged later without its columns is not seen here (``live_lineage_processes`` still reads the owner's)."""
    try:
        from ouroboros.task_status import FINAL_STATUSES, load_effective_task_result
        from ouroboros.task_store import exists, stable_finals
        root = _wt._data_dir(results_root)
        if not exists(root, task_id):  # a recurring GC asking about an owner with no record asks no body row
            return False
        if stable_finals(root, [task_id]).get(str(task_id)):
            return True
        record = load_effective_task_result(root, task_id, materialize_artifacts=False)
        return (record or {}).get("status") in FINAL_STATUSES
    except Exception:
        log.debug("candidate owner status unavailable for %s", task_id, exc_info=True)
        return False


def _results_root(ctx: Any) -> pathlib.Path:
    return pathlib.Path(str(_metadata(ctx).get("budget_drive_root")
                            or getattr(ctx, "budget_drive_root", "") or getattr(ctx, "drive_root")))


def _owner_is_terminal(ctx: Any, task_id: str) -> bool:
    return _recorded_terminal(task_id, _results_root(ctx))


def live_lineage_processes(results_root: Any, task_id: str, *, custody=None, read_spared_roots=None) -> List[int]:
    """Known processes of this candidate's root AND its children that have not settled.

    The installation's indexed ownership set is the bounded address, not a disk walk.
    A terminal task can still own a kept service. Unknown ownership/exit evidence
    on a matching record retains its checkout; unrelated records do not block it.
    A ledgered launch (a local executor service is one too) comes from the one selection of all
    custody stores (``launch_custody.read_custody``) and is read by its whole recorded reach, in
    one census for all of them: an owed or marker-only member outlives its leader, and a reused
    leader pid is not the launch.
    """
    try:
        from ouroboros.launch_custody import read_custody, retained_processes
        from ouroboros.task_status import load_effective_task_result
        from ouroboros.task_store import stated_roots

        root = _wt._data_dir(results_root)
        effective = load_effective_task_result(root, task_id, materialize_artifacts=False)
        owners = {task_id, str(effective.get("task_id") or effective.get("id") or task_id)}
        owners.update(str(row.get("task_id") or "") for row in effective.get("retry_lineage", []))
        owners.discard("")
        lineage: Dict[str, str] = {}

        def ours(member: str, attributed_root: str = "") -> bool:
            if not member:
                return False  # no known task attribution to this candidate
            if member in owners or attributed_root in owners:
                return True
            if member not in lineage:
                lineage[member] = str(load_effective_task_result(
                    root, member, materialize_artifacts=False).get("root_task_id") or "")
            return lineage[member] in owners

        custody = read_custody(root, every_drive=True) if custody is None else custody
        # The root each owner ``ours`` will ask about states in its own body, in one read (what its effective read
        # answers); ``ours`` reads whole only an owner that states none or is redirected by a retry.
        named = {str(entry.get("owner_task") or entry.get("task_id") or "") for entry in custody.records
                 if str(entry.get("root_task_id") or "") not in owners}
        named.update(str(row.get("owner_task") or "") for row in custody.rows)
        lineage.update(stated_roots(root, named - owners))
        found = retained_processes(root, custody, matches=ours, read_spared_roots=read_spared_roots)
        return list(dict.fromkeys(pid if pid > 0 and state != "unreadable" else -1 for _, pid, state in found))
    except Exception:
        log.debug("ownership set unavailable for %s", task_id, exc_info=True)
        return [-1]


def lineage_hold_probe(root):
    """A pass may reuse custody and spared roots for holds only; a later negative re-reads both."""
    from functools import cache

    from ouroboros.launch_custody import read_custody
    from ouroboros.process_custody import spared_daemon_roots

    custody = None
    read_spared_roots = cache(spared_daemon_roots)

    def held(task_id):
        nonlocal custody
        if custody is None:
            custody = read_custody(root, every_drive=True)
            return live_lineage_processes(root, task_id, custody=custody, read_spared_roots=read_spared_roots)
        return (live_lineage_processes(root, task_id, custody=custody, read_spared_roots=read_spared_roots)
                or live_lineage_processes(root, task_id))
    return held


def continuation_predecessor(carrier: Any) -> str:
    """The host-validated predecessor whose candidate ``prepare`` inherits: the contract's
    source, or a queued row's admitted pointer before its worker projects it there."""
    row = carrier if isinstance(carrier, dict) else {}
    contract = row.get("task_contract") if row else getattr(carrier, "task_contract", None)
    authority = contract.get("predecessor_authority") if isinstance(contract, dict) else None
    source = authority.get("source") if isinstance(authority, dict) else row.get("predecessor_authority_source")
    return str(source.get("task_id") or "").strip() if isinstance(source, dict) else ""


def _transfer(ctx: Any, row: Dict[str, Any], owner: str, *, via: str) -> Dict[str, Any]:
    """Hand a retained candidate to this lineage once its previous owner has ended."""
    previous = str(row.get("task_id") or "")
    if previous == owner:
        return _update_row(row, lambda entry: None)  # recheck retirement even for an explicit self-resume
    if not _owner_is_terminal(ctx, previous):
        raise CandidateRefused(
            "CANDIDATE_OWNER_LIVE",
            f"candidate {row.get('candidate_id')} belongs to task {previous}, which has no terminal "
            "record. Its work stays with that owner; continue or stop that task first.")
    live = live_lineage_processes(_results_root(ctx), previous)
    if live:
        # Positive entries are the pids RECORDS are addressed by, not a verified live process;
        # a -1 is a gap (state unreadable), never a pid. Say each as what it is.
        pids = sorted({pid for pid in live if pid > 0})
        parts = []
        if pids:
            parts.append("the ownership set still holds records addressed by pid "
                         + ", ".join(str(pid) for pid in pids)
                         + " (a record address, not proof of a live process)")
        if any(pid <= 0 for pid in live):
            parts.append("at least one holding entry's state could not be read (or the ownership set is unreadable)")
        raise CandidateRefused(
            "CANDIDATE_OWNER_PROCESSES_LIVE",
            f"candidate {row.get('candidate_id')} belongs to task {previous}, whose custody has not settled: "
            + "; ".join(parts)
            + ". A leader that ended does not close its group's record on its own. Its work stays with that "
            "owner: while this hold stands, do not clean or write into the candidate's folder — either apply "
            "the saved patch in a separate candidate if the author decides, or return after the group's "
            "completion is confirmed.")

    def change(entry: Dict[str, Any]) -> None:
        if str(entry.get("task_id") or "") != previous:
            raise CandidateRefused(
                "CANDIDATE_OWNER_CHANGED", "another task took this candidate first; nothing was changed.")
        entry["task_id"] = owner
        entry["owners"] = [*list(entry.get("owners") or [previous]), owner]

    moved = _update_row(row, change, None)
    _event(None, "body_candidate_transferred", candidate_id=row.get("candidate_id"),
           previous_owner=previous, owner=owner, via=via)
    return moved


def bind(ctx: Any, row: Dict[str, Any], *, fresh: bool = False) -> Dict[str, Any]:
    """Make the candidate this context's body root; the serving root stays addressable."""
    if getattr(ctx, "serving_repo_dir", None) is None:
        ctx.serving_repo_dir = pathlib.Path(row.get("repo_dir") or serving_repo_dir_for(ctx))
    candidate = pathlib.Path(str(row["path"]))
    ctx.repo_dir = ctx.system_repo_dir = candidate
    ctx.branch_dev = str(row.get("branch") or getattr(ctx, "branch_dev", ""))
    bound = {key: row.get(key) for key in ("candidate_id", "path", "branch", "base_sha", "repo_dir")}
    _metadata(ctx)["body_candidate"] = bound
    attribution = _attribute_surface(ctx, candidate, row, fresh=fresh)
    if time.time() - float(row.get("used_at") or 0) > 3600:
        # Retention counts from last use, so a long-lived owner keeps a clean candidate.
        try:
            _update_row(row, lambda entry: entry.__setitem__("used_at", time.time()))
        except Exception:
            log.debug("candidate last-use stamp failed", exc_info=True)
    return {**bound, "attribution": attribution}


def _identity(row: Dict[str, Any]) -> Dict[str, Any]:
    """What makes a checkout this candidate: a path or branch name reused after a loss is another copy."""
    return {key: row.get(key) for key in ("candidate_id", "branch", "base_sha", "created_at")}


def _recorded_surface(results_root: Any, task_id: str, candidate: pathlib.Path) -> Dict[str, Any]:
    from ouroboros.task_results import load_task_result

    evidence = (load_task_result(results_root, task_id) or {}).get("mutation_evidence") or {}
    root = str(candidate.expanduser().resolve(strict=False))
    return next((dict(row) for row in (evidence.get("baseline") or {}).get("surfaces") or []
                 if isinstance(row, dict) and row.get("canonical_root") == root and isinstance(row.get("git"), dict)), {})


def _carried_basis(results_root: Any, row: Dict[str, Any], lineage: str, candidate: pathlib.Path) -> Dict[str, Any]:
    """The previous owner's positively established row for this copy, copied into this lineage's own baseline."""
    from ouroboros.mutation_attribution import ESTABLISHED_BASES, attribution_task_id, carried_surface_git

    owners = [str(entry) for entry in (row.get("owners") or []) if str(entry)]
    source = attribution_task_id(results_root, (owners[-2],)) if owners[-1:] == [lineage] and len(owners) > 1 else ""
    surface = _recorded_surface(results_root, source, candidate) if source else {}
    git, basis = surface.get("git") or {}, surface.get("basis") or {}
    stamped = surface.get("candidate") == _identity(row) and basis.get("kind") in ESTABLISHED_BASES
    # An earlier row (no basis) that later joined this copy's identity is still that legacy observation.
    clean_legacy = (not basis and surface.get("candidate") in (None, _identity(row)) and not git.get("dirty_paths")
                    and git.get("base_commit")
                    and git["base_commit"] in {row.get("base_sha"), *(row.get("reviewed_commits") or [])})
    if not (stamped or clean_legacy) or not (git := carried_surface_git(results_root, source, surface)):
        return {}
    return {"git": dict(git), "basis": {"kind": "carried", "source": f"task {source}", "task_id": source,
                                         "from_basis": str(basis.get("kind") or "unrecorded")}}


def _creation_basis(row: Dict[str, Any], candidate: pathlib.Path) -> Dict[str, Any]:
    """``_provision``/``_populate`` hand a copy out only clean at ``base_sha``: that creation is a clean basis."""
    base = str(row.get("base_sha") or "")
    try:
        tree = _git(candidate, "rev-parse", "--verify", f"{base}^{{tree}}").stdout.strip() if row.get("ready") else ""
    except Exception:
        tree = ""
    return {"base_commit": base, "base_tree": tree, "dirty_paths": [], "dirty_fingerprints": {}} if base and tree else {}


def _attribute_surface(ctx: Any, candidate: pathlib.Path, row: Dict[str, Any], *, fresh: bool = False) -> Dict[str, Any]:
    """Record the candidate in this lineage's mutation baseline (evidence only) and say what was established.

    A freshly prepared copy is observed clean before its first edit (``original``). A lineage attaching it
    later — a direct turn continued in a worker, a retry, a transfer from an interrupted owner — records
    the previous owner's established row (``carried``), else the copy's clean creation (``derived``), never
    today's files as its start: changes made in the copy since then are this continued work, which does
    not prove who wrote each line. A dirty row recorded later for the same creation base, or one whose files
    could not be listed, is superseded (it
    stays whole in history); any other recorded row is kept, its dirt uncertain for an explicit selection,
    and joins this copy's identity when it lacks one.
    Without a host baseline of the body (a direct turn, whose baseline observes only its admitted folder; a
    manual context) the explicit/whole-tree contract applies.
    """
    task_id = str(getattr(ctx, "task_id", "") or "").strip()
    if not task_id or str(_metadata(ctx).get("delegation_role") or "").lower() == "subagent":
        return {}
    try:
        from ouroboros.mutation_attribution import ESTABLISHED_BASES, attribution_task_id, capture_mutation_baseline

        results_root, lineage = _results_root(ctx), owner_id(ctx)
        evidence_task_id = attribution_task_id(results_root, (lineage, task_id), surface_type="system_repo")
        if not evidence_task_id:
            return {"state": "no_baseline"}
        existing = _recorded_surface(results_root, evidence_task_id, candidate)
        recorded = existing.get("candidate")
        kept_dirt = list((existing.get("git") or {}).get("dirty_paths") or [])
        if existing and not fresh and not existing["git"].get("unlisted") and (recorded == _identity(row) if recorded else (
                not kept_dirt or existing["git"].get("base_commit") != row.get("base_sha"))):
            if not recorded:  # it names this copy from now on, so no reader mistakes it for the serving checkout
                capture_mutation_baseline(results_root, evidence_task_id, [{
                    "surface_type": "system_repo", "host_root": str(candidate), "candidate": _identity(row)}],
                    owner_kind="task_root", owner_id=lineage)
            basis = existing.get("basis") or {"kind": "unrecorded"}
            return {"state": "attached", "basis": basis,
                    "uncertain": 0 if basis.get("kind") in ESTABLISHED_BASES else len(kept_dirt)}
        surface: Dict[str, Any] = {"surface_type": "system_repo", "host_root": str(candidate),
                                   "candidate": _identity(row), "supersede": bool(existing)}
        owners = [str(entry) for entry in (row.get("owners") or []) if str(entry)]
        predecessor = owners[-2] if len(owners) >= 2 and owners[-1] == lineage else ""
        if fresh:
            surface["basis"] = {"kind": "original", "source": "preparation"}
        elif carried := _carried_basis(results_root, row, lineage, candidate):
            surface.update(carried)
        elif created := _creation_basis(row, candidate):
            surface.update(git=created, basis={"kind": "derived", "source": f"its clean creation at {created['base_commit'][:12]}"})
        else:
            surface["basis"] = {"kind": "observed", "source": "a later observation; its clean creation is not established"}
        evidence = capture_mutation_baseline(
            results_root, evidence_task_id, [surface], owner_kind="task_root", owner_id=lineage,
            predecessor_source={"task_id": predecessor} if predecessor and surface["basis"]["kind"] == "observed" else None)
        written = next((entry for entry in evidence["baseline"]["surfaces"] if entry.get("candidate") == _identity(row)), {})
        uncertain = 0 if surface["basis"]["kind"] in ESTABLISHED_BASES else len((written.get("git") or {}).get("dirty_paths") or [])
        return {"state": surface["basis"]["kind"], "basis": surface["basis"], "superseded": bool(existing), "uncertain": uncertain}
    except Exception as exc:
        log.warning("candidate %s was not added to the mutation baseline", row.get("candidate_id"), exc_info=True)
        return {"state": "failed", "error": f"{type(exc).__name__}: {exc}"}


def attach_attribution(ctx: Any) -> Dict[str, Any]:
    """Re-establish the bound candidate's surface before a commit consumer reads it (idempotent)."""
    bound = descriptor(ctx)
    if not bound or not is_bound(ctx):
        return {}
    try:
        row = find(owner_id(ctx))
    except Exception as exc:
        return {"state": "failed", "error": f"{type(exc).__name__}: {exc}"}
    if not row or row.get("path") != bound.get("path"):
        return {"state": "failed", "error": "this context's candidate record is not owned by its lineage"}
    return _attribute_surface(ctx, pathlib.Path(str(bound["path"])), row)


def attribution_note(attribution: Optional[Dict[str, Any]]) -> str:
    """The prepare receipt's sentence about commit attribution: a typed fact, not a log line."""
    state, basis = str((attribution or {}).get("state") or ""), (attribution or {}).get("basis") or {}
    uncertain = int((attribution or {}).get("uncertain") or 0)
    if state == "no_baseline":
        return " This task has no host mutation baseline, so commit_reviewed keeps the explicit/whole-tree staging contract."
    if state == "failed":
        return (f" Commit attribution was not recorded ({attribution.get('error')}); commit_reviewed "
                "records it again before staging.")
    if uncertain:
        return (f" Commit attribution: {uncertain} changed path(s) of this copy were recorded by a later observation "
                "and stay out of automatic staging; name them in commit_reviewed(paths=...) to send them to review "
                "with that gap disclosed.")
    if basis.get("kind") in {"derived", "carried"}:
        return (f" Commit attribution: this lineage's baseline records the copy as {basis['kind']} from "
                f"{basis.get('source')}; changes made in it since then count as this continued work, which does "
                "not prove that each line was written by this task.")
    return " Its clean start is recorded for commit attribution." if state == "original" else ""


def restore(ctx: Any) -> Dict[str, Any]:
    """Rebind the candidate this lineage already owns (retry, Resume, new worker). An installed package binds none: it
    is a source checkout's, and work bound to it would take that checkout, not the package, for the running body."""
    if packaged_body():
        _metadata(ctx).pop("body_candidate", None)  # nor the binding a task brought along; the record and files stay
        return {}
    try:
        if str(_metadata(ctx).get("delegation_role") or "").lower() == "subagent":
            return {}
        row = find(owner_id(ctx))
        if row and pathlib.Path(str(row.get("path") or "")).is_dir():
            return bind(ctx, _populate(row))
    except Exception:
        log.warning("body candidate binding could not be restored", exc_info=True)
    return {}


def _refusal_before_prepare(ctx: Any) -> Optional[CandidateRefused]:
    from ouroboros.config import get_runtime_mode
    from ouroboros.consciousness_authority import effective_runtime_mode
    from ouroboros.contracts.task_constraint import normalize_task_constraint

    if not owner_id(ctx):
        return CandidateRefused("CANDIDATE_OWNER_UNKNOWN", "this context has no task identity to own a candidate.")
    try:
        mode = effective_runtime_mode(get_runtime_mode(), _metadata(ctx))
    except Exception:
        mode = "advanced"
    if mode == "light":
        return CandidateRefused(
            "LIGHT_MODE_BLOCKED", "runtime_mode=light does not author Ouroboros's own body, in a candidate or in place.")
    constraint = normalize_task_constraint(getattr(ctx, "task_constraint", None))
    if constraint is not None and getattr(constraint, "mode", "") in {"acting_subagent", "local_readonly_subagent"}:
        return CandidateRefused(
            "CANDIDATE_NOT_APPLICABLE",
            "a subagent works in the copy or the read-only view its parent selected; the parent owns the candidate.")
    try:
        from ouroboros.tools.registry_guards import _authorized_managed_update_resolver

        if _authorized_managed_update_resolver(ctx):
            return CandidateRefused(
                "CANDIDATE_NOT_APPLICABLE", "the managed-update resolver completes its merge in the serving checkout.")
    except Exception:
        log.debug("managed-update resolver check unavailable", exc_info=True)
    return None


def prepare(ctx: Any, *, resume: str = "") -> Dict[str, Any]:
    """Prepare this lineage's candidate, or deliberately resume an exact retained one.

    Idempotent for a bound context. With no selector the lineage's own row wins,
    then the host-validated continuation predecessor's candidate; otherwise a
    new candidate starts at the serving HEAD commit. ``resume`` names one exact
    retained candidate (id, owner task, path or branch). Ownership moves only
    from an owner whose task record is terminal.
    """
    with _prepare_lock:
        return _prepare_locked(ctx, resume)


def _forget_missing(row: Dict[str, Any]) -> None:
    """Drop the row of a checkout that is gone; its branch keeps whatever it committed."""
    path = str(row.get("path") or "")
    with _wt._record_lock(path, None, op="forget_body_candidate", task_id=str(row.get("task_id") or "")):
        current = _wt._record_at(path, None, op="forget_body_candidate")
        if current is not None and current.get("kind") == KIND:
            _wt._drop_record(path, None)
        _wt._forget_checkout(pathlib.Path(str(row.get("git_dir") or row.get("repo_dir") or ".")), pathlib.Path(path))
    _event(None, "body_candidate_checkout_missing", candidate_id=row.get("candidate_id"), branch=row.get("branch"))


def _prepare_locked(ctx: Any, resume: str) -> Dict[str, Any]:
    if is_bound(ctx) and not resume:
        return {**descriptor(ctx), "state": "bound", "attribution": attach_attribution(ctx)}
    refusal = _refusal_before_prepare(ctx)
    if refusal is not None:
        raise refusal
    owner = owner_id(ctx)
    serving = serving_repo_dir_for(ctx)
    if packaged_body(serving):  # no candidate starts from, or returns to, an installed package
        raise packaged_refusal(ctx, resume)
    state = "resumed"
    if resume:
        row = _select(resume)
        if row is None:
            raise CandidateRefused("CANDIDATE_MISSING", f"no retained candidate matches {resume!r}.")
        if not pathlib.Path(str(row.get("path") or "")).is_dir():
            raise CandidateRefused("CANDIDATE_MISSING", f"candidate {row.get('candidate_id')} has no checkout left.")
        mine = find(owner)
        if mine is not None and mine.get("path") != row.get("path"):
            raise CandidateRefused(
                "CANDIDATE_ALREADY_OWNED",
                f"this task already owns candidate {mine.get('candidate_id')}; one task authors one candidate.")
        row = _transfer(ctx, row, owner, via="explicit_resume")
    else:
        row = find(owner)
        predecessor = continuation_predecessor(ctx)
        if row is None and predecessor and (inherited := find(predecessor)) is not None \
                and pathlib.Path(str(inherited.get("path") or "")).is_dir():
            try:
                row = _transfer(ctx, inherited, owner, via="continuation")
            except CandidateRefused as exc:
                if exc.code != "CANDIDATE_MISSING":
                    raise
                # GC won the decision lock after find: continue in a fresh checkout.
        lost_branch = ""
        if row is not None and not pathlib.Path(str(row.get("path") or "")).is_dir():
            # Nothing on disk to lose: start again; the old branch keeps its commits.
            lost_branch = str(row.get("branch") or "")
            _forget_missing(row)
            row = None
        if row is None:
            row, state = _provision(serving, owner, None), "new"
        if lost_branch:
            return {**bind(ctx, row, fresh=True), "state": state, "previous_branch": lost_branch}
    return {**bind(ctx, _populate(row), fresh=state == "new"), "state": state}


def choose_in_place(ctx: Any) -> None:
    """Record Cyber Pro's deliberate decision to author the serving checkout directly."""
    _metadata(ctx)["body_candidate"] = {"in_place": True}


# --------------------------------------------------------------------------- #
# Dispatch seam, process environment, commit facts
# --------------------------------------------------------------------------- #
def _targets_body(ctx: Any, root: str) -> bool:
    from ouroboros.tools.tool_resolution import active_repo_dir_for, system_repo_dir_for

    if root == "system_repo":
        return True
    try:
        return root == "active_workspace" and (
            active_repo_dir_for(ctx).resolve(strict=False) == system_repo_dir_for(ctx).resolve(strict=False))
    except Exception:
        return False


def authoring_seam(ctx: Any, name: str, args: Dict[str, Any]) -> CandidateRefused | str | None:
    """Bind the candidate BEFORE an ordinary body write, a PR-integration verb or an acting
    body child resolves a target; the bind that prepared or resumed it returns the neighbour note and the body's
    closed roads (``closed_roads_contact``).

    Process tools are deliberately absent: no command text is classified. The
    mind prepares explicitly before process-first work. A refusal that the
    existing mode gates own (light, subagent, resolver) is left to them.
    """
    from ouroboros.tools.git_pr import BODY_WORKTREE_TOOLS
    from ouroboros.tools.tool_resolution import _ROOT_ARG_REPO_WRITE_TOOLS

    marker = _metadata(ctx).get("body_candidate")
    held = is_bound(ctx) or (isinstance(marker, dict) and marker.get("in_place"))
    if held and _metadata(ctx).get(ENTERED) != ROADS_LOST:
        return None
    if name in _ROOT_ARG_REPO_WRITE_TOOLS:  # the one set every repo-write fence keys on
        applies = _targets_body(ctx, str(args.get("root") or "active_workspace"))
    elif name in BODY_WORKTREE_TOOLS:  # PR integration checks out and commits in the body itself
        applies = True
    elif name == "schedule_subagent":  # only an own-body copy asks the scheduler's own folder selection
        from ouroboros.tools.control_scheduling import child_copies_serving_body

        applies = (str(args.get("write_surface") or "").strip().lower() == "self_worktree"
                   and child_copies_serving_body(ctx, args))
    else:
        applies = False
    if not applies or _refusal_before_prepare(ctx) is not None:
        return None
    if held:  # the result that carried this work's roads never returned (a refused first write): this write carries them
        return entry_contact(ctx) or None
    serving = serving_repo_dir_for(ctx)
    if packaged_body(serving):
        return packaged_refusal(ctx)
    try:
        if not _serving_worktree(serving):
            # No Git body (an image without it): the legacy in-place contract, disclosed in the map; its first write
            # is this work's entry into a body change all the same.
            return entry_contact(ctx) or None
        bound = prepare(ctx)
    except CandidateRefused as exc:
        return exc
    except Exception as exc:
        return CandidateRefused("CANDIDATE_UNAVAILABLE", f"the candidate could not be prepared: {type(exc).__name__}: {exc}")
    # A fresh bind returns the neighbour note and, on the work's first entry, the body's closed roads: the write that
    # caused it already ran.
    return None if bound.get("state") == "bound" else "\n\n".join(filter(None, (neighbour_note(ctx), entry_contact(ctx)))) or None


def process_environment(ctx: Any, work_dir: Any, *, source=None) -> Optional[Dict[str, str]]:
    """The isolated environment for a process whose cwd is inside the bound candidate.

    Reuses the test-environment owner: its own HOME, data root, settings, caches
    and temp beside the candidate, so candidate code never resolves the serving
    ``DATA_DIR`` or repository; a process on this host is also told where its test runs
    record (the copy owner's task evidence: the only data-root path this adds; a carried pinned
    Node names its own). ``None`` for every other cwd. When the cwd IS
    inside the candidate and the isolated environment cannot be prepared, the
    refusal is typed (``CANDIDATE_ENVIRONMENT_UNAVAILABLE``): the process is not
    started with the serving environment instead.
    """
    bound = descriptor(ctx)
    if bound and is_bound(ctx):
        candidate = pathlib.Path(str(bound["path"])).resolve(strict=False)
    else:
        from ouroboros.workspace_copies import is_system_copy
        from ouroboros.tools.tool_resolution import active_repo_dir_for

        if not is_system_copy(ctx):
            return None
        candidate = active_repo_dir_for(ctx).resolve(strict=False)
    cwd = pathlib.Path(work_dir).resolve(strict=False)
    if cwd != candidate and not cwd.is_relative_to(candidate):
        return None
    try:
        from ouroboros.settings_integrity import runtime_environ
        from ouroboros.test_environment import SCRATCH_MARKER, declare_scratch, isolated_environment

        env_root = candidate.with_name(candidate.name + ".env")
        try:
            env_root.mkdir(parents=True)
        except FileExistsError:
            # A new process invalidates a prior quiescent observation. An older,
            # undeclared environment keeps its unknown provenance.
            if (env_root / SCRATCH_MARKER).is_file() and not (env_root / SCRATCH_MARKER).is_symlink():
                (env_root / SCRATCH_MARKER).touch()
        else:
            declare_scratch(env_root, "body-process", owner=json.dumps({
                "task_id": str((bound or {}).get("task_id") or getattr(ctx, "task_id", "") or ""), "copy": str(candidate)}))
        env = isolated_environment(env_root, candidate,
                                   source=runtime_environ() if source is None else source)
        if source is None:  # a process on this host; an executor's container runs its own runtime, never a host path
            from ouroboros.config import DATA_DIR
            from ouroboros.node_runtime import carry_pinned_node, forward_playwright_node
            from ouroboros.test_evidence import EVIDENCE_DEFAULT_ENV, EVIDENCE_ENV, private_copy_evidence_parent

            # The serving installation's pinned Node as one carried executable, never its store: the candidate's
            # lookups find it by its record (``claudexor_node_seed.generation_roots``), a nested safe_test keeps it.
            # An operator's literal driver stays the driver's, unmarked, even when it equals that executable.
            forward_playwright_node(env)
            carry_pinned_node(env, str(DATA_DIR))
            # Where this work's test runs record: the copy owner's task evidence in the data root that holds the
            # copy's record, which the commit gate's exhibit reads (``preflight_receipts._host_runs``). Only that
            # folder is named, and named again as the host's default (while the parent still equals it, one that
            # cannot be created falls back to retained scratch, unlike an author's explicit choice); an
            # unregistered copy keeps its checkout-parent default.
            if evidence := private_copy_evidence_parent(candidate, str(_wt._data_dir())):
                env[EVIDENCE_ENV] = env[EVIDENCE_DEFAULT_ENV] = str(evidence)
        return env
    except Exception as exc:
        log.warning("candidate process environment unavailable", exc_info=True)
        raise CandidateRefused(
            "CANDIDATE_ENVIRONMENT_UNAVAILABLE",
            f"the isolated environment for body candidate {bound.get('candidate_id')} could not be prepared "
            f"({type(exc).__name__}: {exc}); a process inside the candidate is not started with the serving "
            "environment") from exc


def executor_environment(ctx: Any, cwd: Any, *, executor, map_path) -> Optional[Dict[str, str]]:
    """Project the body's isolated defaults into an executor without inherited credentials."""
    env = process_environment(ctx, cwd, source={} if executor.kind != "local" else None)
    if env is None or executor.kind == "local":
        return env
    try:
        return {key: "/dev/null" if key == "GIT_CONFIG_GLOBAL" else
                map_path(executor, pathlib.Path(value)) if pathlib.Path(value).is_absolute() else value
                for key, value in env.items()}
    except ValueError as exc:
        raise CandidateRefused(
            "CANDIDATE_ENVIRONMENT_UNAVAILABLE",
            f"the executor must map both the body copy and its sibling .env directory: {exc}") from exc


def record_reviewed_commit(ctx: Any, commit_sha: str, *, row: Optional[Dict[str, Any]] = None, created_tag: str = "") -> None:
    """The commit gate created ``commit_sha`` on this candidate
    (``row``: the candidate whose interrupted gate an evolution intent proves). The author's
    test widening stays with that commit, so a later run of the same unadopted delta keeps it."""
    bound = row or descriptor(ctx)
    if not bound or not commit_sha:
        return
    request = getattr(ctx, "_commit_test_request", None)

    def record(entry: Dict[str, Any]) -> None:
        entry["reviewed_commits"] = [
            *[sha for sha in entry.get("reviewed_commits") or [] if sha != commit_sha], str(commit_sha)]
        if isinstance(request, dict):  # an explicit default is known; recovery without a context is not
            entry["test_requests"] = {**(entry.get("test_requests") or {}), str(commit_sha):
                                      {**request, "extra_tests": list(request.get("extra_tests") or ())}}
        if created_tag:
            entry["reviewed_release_tags"] = {
                **(entry.get("reviewed_release_tags") or {}), str(commit_sha): str(created_tag)}

    try:
        _update_row(bound, record)
    except Exception:
        log.warning("reviewed candidate commit %s was not recorded on its row", commit_sha[:12], exc_info=True)


def interval_widening(row: Dict[str, Any], base: str, head: str = "HEAD") -> Dict[str, Any]:
    """Combine first-parent ``base..head`` widening still owed before adoption."""
    recorded, reviewed = row.get("test_requests") or {}, set(row.get("reviewed_commits") or ())
    listed = _git(row["path"], "rev-list", "--first-parent", f"{base}..{head}").stdout.split()
    requests = [recorded.get(sha) for sha in reversed(listed) if sha in reviewed]
    if any(not isinstance(request, dict) for request in requests):
        return {"extra_tests": [], "full_tests": True, "test_reason": "prior reviewed test scope is unknown"}
    reasons = (str(request.get("test_reason") or "").strip() for request in requests)
    return {"extra_tests": sorted({str(p) for request in requests for p in request.get("extra_tests") or ()}),
            "full_tests": any(request.get("full_tests") is True for request in requests),
            "test_reason": "; ".join(dict.fromkeys(reason for reason in reasons if reason))}


def qualification_request(ctx: Any, request: Dict[str, Any]) -> Dict[str, Any]:
    """Select against the adoption base; adoption independently re-checks any unreadable earlier widening."""
    from ouroboros.test_selection import inherit_widening

    base, earlier = adoption_base(ctx), {}
    try:
        row = find(owner_id(ctx))
        earlier = interval_widening(row, base) if row and base else {}
    except Exception:
        log.warning("earlier authored test widening unreadable for this candidate", exc_info=True)
    return {**inherit_widening(pathlib.Path(ctx.repo_dir), request, earlier), **({"base": base} if base else {})}


def intent_capture(task_id: str, serving_capture):
    """``(capture, recover)`` for matching an interrupted evolution gate's commit intent.

    A task that authored in its body candidate committed THERE: ``capture`` runs Git
    in that checkout and ``recover`` restores the reviewed provenance the gate writes
    after the receipt. Otherwise (no task, no candidate) the serving capture, unchanged.
    """
    row = find(task_id) if task_id else None
    if row is None or not pathlib.Path(str(row.get("path") or "")).is_dir():
        return serving_capture, lambda sha: sha

    def capture(cmd):
        done = subprocess.run(cmd, cwd=str(row["path"]), capture_output=True, text=True, timeout=30)
        return done.returncode, done.stdout, done.stderr

    def recover(sha: str) -> str:
        record_reviewed_commit(None, sha, row=row)
        return sha

    return capture, recover


def holds_commit(task_id: str, commit_sha: str, data_dir: Optional[Any] = None) -> Optional[bool]:
    """Whether ``task_id``'s own candidate still holds ``commit_sha`` on its branch (what adoption needs).

    ``False`` only on evidence: no candidate of that task, no checkout, or Git
    answering that the commit is gone or off the branch. An unreadable record or
    an unanswered Git is ``None``: unknown never proves the reviewed commit lost.
    """
    try:
        row = next((entry for entry in _rows(data_dir, op="read_body_candidate_commit")
                    if task_id and entry.get("task_id") == task_id), None)
        if row is None and task_id:  # a listing skips an unreadable record; this task's own one raises
            name = f"body_{_wt._safe_name(task_id)}"  # under either name the copy may have been born with
            for path in (_wt._resolve_root() / name, _wt.copy_path(_wt._resolve_root(), name)):
                _wt._record_at(path, data_dir, op="read_body_candidate_commit")
    except Exception:
        return None
    if row is None or not commit_sha or not row.get("path") or not pathlib.Path(str(row["path"])).is_dir():
        return False
    try:
        for args in (("rev-parse", "--verify", "--quiet", f"{commit_sha}^{{commit}}"),
                     ("merge-base", "--is-ancestor", commit_sha, "HEAD")):
            code = subprocess.run(["git", *args], cwd=str(row["path"]), capture_output=True, timeout=30).returncode
            if code:
                return False if code == 1 else None
        return True
    except Exception:
        return None


def adoption_base(ctx: Any) -> str:
    """Where the bound candidate forks from the serving HEAD (``""`` if unresolved): the selection
    base of its post-commit tests, so a proof covers the whole delta an adoption switches."""
    try:
        serving = _git(serving_repo_dir_for(ctx), "rev-parse", "--verify", "HEAD^{commit}").stdout.strip()
        return _git(ctx.repo_dir, "merge-base", serving, "HEAD").stdout.strip()
    except Exception:
        log.warning("candidate adoption base unresolved; its run selects against the last commit only", exc_info=True)
        return ""


def publication_note(ctx: Any) -> str:
    """Why a candidate commit is not auto-pushed: the serving push publishes the serving line only."""
    if not is_bound(ctx):
        return ""
    return (f" [not pushed: commit is on candidate branch {descriptor(ctx).get('branch')}; "
            "publication stays an explicit Git/PR step]")


def unreviewed_commits(row: Dict[str, Any], candidate_sha: str) -> List[str]:
    """First-parent commits ``base..candidate`` that did not come through the commit gate."""
    listed = _git(row["path"], "rev-list", "--first-parent", f"{row['base_sha']}..{candidate_sha}").stdout.split()
    reviewed = set(row.get("reviewed_commits") or [])
    return [sha for sha in listed if sha not in reviewed]


# --------------------------------------------------------------------------- #
# Retention: unique work outlives age; an incomplete capture keeps the original
# --------------------------------------------------------------------------- #
def unique_work(row: Dict[str, Any], *, raw: Optional[Dict[str, Any]] = None, run: Any = None,
                index_control: Any = None) -> Dict[str, Any]:
    """What only this candidate holds: dirty/untracked/ignored files and unadopted commits.

    Env/cache/junk paths (the patch-capture static rules) are not part of a capture; they are
    listed as ``excluded``, since those rules decide transport and no producer declared them
    disposable. A failed read is reported as unique: unknown never means empty.
    """
    from ouroboros.workspace_patch_rules import _patch_exclude_reason, standing_environments
    from ouroboros.workspace_residual import safe_checkout_work

    path = pathlib.Path(str(row.get("path") or ""))
    try:
        raw = raw if raw is not None else safe_checkout_work(path, run=run, index_control=index_control)
        environments = standing_environments(path, raw["untracked"])
        loose = [rel for rel in raw["untracked"] if not _patch_exclude_reason(rel, environments)]
        serving = pathlib.Path(str(row["repo_dir"]))
        # Only the serving checkout establishes adoption. Another candidate or a
        # temporary child's branch can retain this tip without ever having adopted it.
        git = _git if run is None else lambda cwd, *args: _wt._git(cwd, *args, run=lambda cmd, **kw: run(cmd, timeout=300, **kw))
        ahead = git(serving, "rev-list", "--count", raw["tip"], "--not", "HEAD").stdout.strip()
        return {"readable": True, "tracked": raw["tracked"], "loose": loose, "tip": raw["tip"], "ignored": raw["ignored"],
                "held_gitlinks": raw.get("held_gitlinks", []),
                "unadopted_commits": int(ahead or 0), "excluded": sorted((set(raw["untracked"]) - set(loose)) | set(raw["ignored"]))}
    except Exception as exc:
        return {"readable": False, "error": f"{type(exc).__name__}: {exc}", "held_gitlinks": (raw or {}).get("held_gitlinks", [])}


def has_unique_work(work: Dict[str, Any]) -> bool:
    return (not work.get("readable")) or bool(
        work.get("tracked") or work.get("loose") or work.get("unadopted_commits"))


def _residual_files(work: Dict[str, Any]) -> set[str]:
    return set(work.get("excluded") or ()) - set(work.get("ignored") or ())


def _work_signature(row: Dict[str, Any], work: Dict[str, Any]) -> str:
    """Content of the paths a removing verdict captured, including its staged index."""
    path = pathlib.Path(str(row["path"]))
    try:
        digest = hashlib.sha256()
        digest.update(worktree_removal.index_entries(path))
        for rel in sorted(set(work.get("tracked") or []) | set(work.get("loose") or []) | _residual_files(work)):
            target = path / rel
            digest.update(rel.encode("utf-8", "surrogateescape") + b"\0")
            if target.is_symlink():
                digest.update(b"link\0" + os.fsencode(os.readlink(target)))
            elif target.is_file():
                digest.update(b"file\0")
                with target.open("rb") as source:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(chunk)
            elif not target.exists():
                digest.update(b"deleted\0")
            else:
                return ""  # a directory/special file was not captured as a blob
            digest.update(b"\0")
        return digest.hexdigest()
    except (OSError, ValueError, subprocess.CalledProcessError):
        return ""


def _preserve(row: Dict[str, Any], work: Dict[str, Any]) -> str:
    """Prepare the candidate's Git objects for retirement; return the commit id only on complete capture.

    A private index keeps the staged tree, refreshes tracked paths, then adds each selected loose file
    by its exact name. The ``excluded`` paths are never staged, nor written as
    objects: ``retention_verdict`` captures the non-ignored ones into the task's container first, and
    Git-ignored ones would carry whole caches into Git. Each loose path must become a blob entry,
    and the resulting index must match the files on disk. Only a revalidated verdict may publish the pin.
    """
    from ouroboros.work_domain_commands import checkpoint
    from ouroboros.workspace_residual import _private_scratch

    path = pathlib.Path(str(row["path"]))
    checkpoint()
    try:
        with _private_scratch(path, "obo-candidate-index-") as private:
            env = _wt._host_env(GIT_INDEX_FILE=str(private / "index"))
            env.update({"GIT_AUTHOR_NAME": "Ouroboros", "GIT_AUTHOR_EMAIL": "ouroboros@localhost",
                        "GIT_COMMITTER_NAME": "Ouroboros", "GIT_COMMITTER_EMAIL": "ouroboros@localhost"})
            # Start with the real index: what was staged before another edit is unique work too.
            real_index = worktree_removal.index_entries(path)
            _wt._git_env(path, "read-tree", "--empty", env=env)
            if real_index.strip(b"\0"):
                _wt._git_env(path, "update-index", "-z", "--index-info", env=env, input_bytes=real_index)
            staged_tree = _wt._git_env(path, "write-tree", env=env).stdout.decode().strip()
            _wt._git_env(path, "add", "-u", "--", ".", env=env)
            loose = [str(rel) for rel in work.get("loose") or []]
            if loose:  # a pattern ("*") would sweep in the excluded paths too
                spec = b"\0".join(rel.encode("utf-8", "surrogateescape") for rel in loose) + b"\0"
                _wt._git_env(path, "add", "-f", "--pathspec-from-file=-", "--pathspec-file-nul",
                             env={**env, "GIT_LITERAL_PATHSPECS": "1"}, input_bytes=spec)
                staged = _wt._git_env(path, "ls-files", "-s", "-z", env=env).stdout
                blobs = {chunk.partition(b"\t")[2].decode("utf-8", "surrogateescape")
                         for chunk in staged.split(b"\0") if chunk and not chunk.startswith(b"160000")}
                if not set(loose) <= blobs:
                    return ""
            if _wt._git_env(path, "diff-files", "--quiet", env=env, check=False).returncode != 0:
                return ""
            tree = _wt._git_env(path, "write-tree", env=env).stdout.decode().strip()
            parent = work["tip"]
            head_tree = _git(path, "rev-parse", f"{parent}^{{tree}}").stdout.strip()
            message = f"ouroboros: retained body candidate {row.get('candidate_id')}"
            if staged_tree not in (tree, head_tree):
                parent = _wt._git_env(path, "commit-tree", staged_tree, "-p", parent, "-m", message + " (staged index)",
                                      env=env).stdout.decode().strip()
            return _wt._git_env(path, "commit-tree", tree, "-p", parent, "-m", message, env=env).stdout.decode().strip()
    except Exception:
        checkpoint()
        log.warning("candidate %s could not be captured; the checkout is retained", row.get("candidate_id"),
                    exc_info=True)
        return ""


def retention_verdict(row: Dict[str, Any], *, expired: bool, data_dir: Optional[Any] = None,
                      owed: Optional[Any] = None) -> Dict[str, Any]:
    """Whether the worktree GC may delete this candidate's checkout, and with what kept."""
    from ouroboros.work_domain_commands import checkpoint

    path = pathlib.Path(str(row.get("path") or ""))
    if not row.get("retiring") and not path.is_dir():
        # Nothing on disk to lose; the branch keeps any commits it carries.
        return {"remove": True, "keep_branch": True, "reason": "checkout_missing", "pin": ""}
    if not expired:
        return {"remove": False, "keep_branch": True, "reason": "within_retention", "pin": ""}
    if not _recorded_terminal(str(row.get("task_id") or ""), data_dir):
        # Its owner may still be working, or its record is unreadable: unknown is not ended.
        return {"remove": False, "keep_branch": True, "reason": "owner_not_terminal", "pin": ""}
    if live_lineage_processes(data_dir, str(row.get("task_id") or "")):
        return {"remove": False, "keep_branch": True, "reason": "owner_processes_live", "pin": ""}
    if _capture_owed(row, data_dir, owed() if owed else None):
        return {"remove": False, "keep_branch": True, "reason": "kept_service_capture_owed", "pin": ""}
    if _retained_scratch(row, classify=True, data_dir=data_dir):
        return {"remove": False, "keep_branch": True, "reason": "retained_process_environment", "pin": ""}
    if row.get("retiring"):
        proof = row.get("retirement")
        if not isinstance(proof, dict) or not proof.get("subject"):
            return {"remove": False, "keep_branch": True, "reason": "capture_incomplete", "pin": ""}
        return {"remove": True, "keep_branch": proof.get("keep_branch") is not False, "reason": "retry_retirement",
                "pin": proof.get("pin", ""), "owner": _owner_stamp(row)}
    work = unique_work(row)
    if gitlinks := work.get("held_gitlinks"):
        return {"remove": False, "keep_branch": True, "reason": "populated_gitlink", "cause_path": gitlinks[0], "pin": ""}
    from ouroboros.workspace_residual import is_nested_repository_entry

    ignored = list(work.get("ignored") or ())
    if any(is_nested_repository_entry(path, rel) for rel in ignored):
        return {"remove": False, "keep_branch": True, "reason": "unproven_excluded_inputs", "pin": ""}
    evidence = {"work": work, "owner": _owner_stamp(row)}
    if ignored and not _residual_files(work):
        evidence["ignored"] = ignored
    if not has_unique_work(work):
        if _residual_files(work):
            evidence["signature"] = _work_signature(row, work)
        return {"remove": True, "keep_branch": False, "reason": "no_unique_work", "pin": "", **evidence}
    before = _work_signature(row, work) if work.get("readable") else ""
    commit = _preserve(row, work) if before else ""
    after = _work_signature(row, work) if commit else ""
    if not commit or before != after:
        checkpoint()  # a final Git result can race Stop without saying the capture failed
        _event(data_dir, "body_candidate_retained", candidate_id=row.get("candidate_id"), path=str(path),
               reason="capture_incomplete", detail=str(work.get("error") or ""))
        return {"remove": False, "keep_branch": True, "reason": "capture_incomplete", "pin": ""}
    return {"remove": True, "keep_branch": True, "reason": "preserved_on_pin", "signature": after,
            "pin": f"{PIN_PREFIX}{row.get('candidate_id')}", "commit": commit, **evidence}


def _capture_owed(row: Dict[str, Any], data_dir: Optional[Any], owed: Any = None) -> bool:
    """A kept service's declared outputs, not yet captured, live in this checkout (its working directory, an output
    or the declaration): it stays until a complete capture (``kept_service_outputs.owed_output_hold``); ``owed``, the
    selection a pass over many rows already read."""
    from ouroboros.tools.kept_service_outputs import owed_output_hold

    return bool(row.get("path")) and bool(owed_output_hold(_wt._data_dir(data_dir), str(row["path"]), owed=owed))


def _owner_stamp(row: Dict[str, Any]) -> Dict[str, Any]:
    return {"task_id": str(row.get("task_id") or ""), "used_at": float(row.get("used_at") or 0)}


def verdict_holds(row: Dict[str, Any], verdict: Dict[str, Any], *, data_dir: Optional[Any] = None) -> bool:
    """Recheck a removing verdict under the registry lock before deleting its checkout.

    Owner lifecycle/process custody and the captured bytes must still agree. Only here may the
    prepared commit advance the stable pin. A later GC pass can judge changes.
    """
    from ouroboros.work_domain_commands import checkpoint

    if not verdict.get("remove"):
        return True
    if _retained_scratch(row):
        return False
    if verdict.get("reason") == "checkout_missing":
        return not pathlib.Path(str(row.get("path") or "")).is_dir()
    if verdict.get("owner") != _owner_stamp(row):
        return False
    if not _recorded_terminal(str(row.get("task_id") or ""), data_dir) or live_lineage_processes(
            data_dir, str(row.get("task_id") or "")) or _capture_owed(row, data_dir):
        return False
    path, pin = pathlib.Path(row["path"]), verdict["pin"]
    try:
        if row.get("retiring"):
            if verdict.get("reason") != "retry_retirement" or not worktree_removal.candidate_retry_holds(
                    row, path, PIN_PREFIX + row["candidate_id"]):
                return False
            if not path.is_dir():
                verdict["keep_branch"] = True
            return True  # do not replace either the pin or the residual container with remnants
        return _publish_retirement(row, path, pin, verdict, data_dir)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        checkpoint()
        log.warning("Candidate retirement proof not confirmed for %s; the checkout is retained", path, exc_info=True)
        return False


def _publish_retirement(row, path, pin, verdict, data_dir) -> bool:
    from ouroboros.work_domain_commands import checkpoint
    from ouroboros.workspace_residual import capture_body_candidate_residual, record_body_candidate_ignored

    subject = worktree_removal.candidate_subject(row, path)
    seen = verdict.get("work") or {}
    now = unique_work(row)
    if not (bool(now.get("readable")) and not now.get("held_gitlinks") and all(now.get(key) == seen.get(key)
                                                for key in ("tip", "tracked", "loose", "excluded", "ignored"))):
        return False
    if now["tip"] != subject["tip"] or (not pin and has_unique_work(now)):
        return False
    residual = bool(_residual_files(now))
    signature = verdict.get("signature")
    if (pin or residual) and (not signature or _work_signature(row, now) != signature):
        return False
    if residual:
        if not capture_body_candidate_residual(_wt._data_dir(data_dir), row):
            verdict["refusal"] = "unproven_excluded_inputs"
            return False
        if unique_work(row) != now or _work_signature(row, now) != signature:
            return False
    if worktree_removal.candidate_subject(row, path) != subject:
        return False
    saved = verdict.get("commit", "")
    if pin:
        old = worktree_removal.direct_ref_target(path, pin)
        # A writer whose exit is unknown may still reach Git after it lost our record lock.
        checkpoint()
        _git(path, "update-ref", "--no-deref", pin, saved, old)
        _event(data_dir, "body_candidate_preserved", candidate_id=row.get("candidate_id"), pin=pin,
               branch=row.get("branch"), tip=now.get("tip"))
    checkpoint()
    record_body_candidate_ignored(_wt._data_dir(data_dir), row, verdict)
    verdict["keep_branch"] |= subject["branch"] != subject["tip"]
    verdict["retirement"] = {"pin": pin, "commit": saved, "subject": subject, "keep_branch": verdict["keep_branch"]}
    return True


def _retained_scratch(row: Dict[str, Any], *, classify: bool = False, data_dir=None, record_witness: bool = True) -> bool:
    """Keep a candidate's one quiescent scratch observation on its existing row
    (``record_witness=False``: the same answer for a reader that must write nothing)."""
    from ouroboros.test_environment import scratch_retention

    path = pathlib.Path(str(row.get("path") or ""))
    env_root = path.with_name(path.name + ".env")
    previous = row.get("scratch_retention")
    previous = previous if isinstance(previous, dict) else {}
    owner = _owner_stamp(row)
    observed = scratch_retention(env_root, previous=previous.get("observation")
                                 if previous.get("owner") == owner else None, classify=classify)
    record = {"owner": owner, "observation": observed}
    if record_witness and classify and row.get("kind") == KIND and record != previous:
        # The walk is outside the lock. Publish only against its exact preview,
        # including retirement/ownership; update that preview for GC's same-row check.
        with _wt._record_lock(path, data_dir, op="record_scratch_retention"):
            if _wt._record_at(path, data_dir, op="record_scratch_retention") != row:
                return True
            _wt._put_record({**row, "scratch_retention": record}, data_dir)
            row["scratch_retention"] = record
    return observed["retained"]


def discard_scratch(row: Dict[str, Any]) -> None:
    """Delete declared disposable scratch only when no nested teardown retained it."""
    path = pathlib.Path(str(row.get("path") or ""))
    env_root = path.with_name(path.name + ".env")
    if path.name and _wt._deletable(env_root, _wt._resolve_root()) and env_root.exists() and not _retained_scratch(
            row, classify=row.get("kind") != KIND):
        _wt._force_rmtree(env_root)


# --------------------------------------------------------------------------- #
# Contacts: the host names the manuals' addresses where the body is touched (BIBLE P1)
# --------------------------------------------------------------------------- #
CLOSED_ROADS = "10.2 Closed roads"
ROADS_HEAD = "[Own body — roads already closed"
ENTERED = "body_change_entered"  # task metadata: True once this work received the closed roads (``settle_entry``)
ROADS_OFFERED, ROADS_LOST = "offered", "lost"  # composed into a result not yet seen returned; seen returned without them


def own_body_root(ctx: Any, target: Any) -> Optional[pathlib.Path]:
    """The root of Ouroboros's own body that physically holds ``target``, else ``None``.

    Decided by where the path resolved to, never by its name: this task's bound candidate, a copy the host
    recorded as made from the body (``workspace_copy`` with ``source_is_system_repo`` true), the serving checkout
    or the system repository, and the task's own folder when ``review_body_fact`` recognizes it as the body (one
    probe per folder, kept on the context). A foreign project with the same file names is none of these.
    """
    from ouroboros.tools.tool_resolution import active_repo_dir_for, system_repo_dir_for
    from ouroboros.workspace_copies import copy_binding

    physical = pathlib.Path(target).resolve(strict=False)
    copy = copy_binding(ctx)
    roots = [descriptor(ctx).get("path") if is_bound(ctx) else None,
             copy.get("execution_root") if copy.get("source_is_system_repo") is True else None,
             serving_repo_dir_for(ctx), system_repo_dir_for(ctx)]
    for root in (pathlib.Path(str(root)).resolve(strict=False) for root in roots if root):
        if physical == root or root in physical.parents:
            return root
    try:
        active = pathlib.Path(active_repo_dir_for(ctx)).resolve(strict=False)
    except (OSError, ValueError):
        return None
    if physical != active and active not in physical.parents:
        return None
    probed = getattr(ctx, "_own_body_folders", None)
    if not isinstance(probed, dict):
        probed = {}
        try:
            setattr(ctx, "_own_body_folders", probed)
        except Exception:  # a context that keeps no attributes probes again
            pass
    if str(active) not in probed:
        from ouroboros.review_body_fact import BODY_TRUE, body_fact

        try:
            probed[str(active)] = body_fact(active, system_repo=system_repo_dir_for(ctx), data_dir=getattr(
                ctx, "budget_drive_root", None) or getattr(ctx, "drive_root", None)).body == BODY_TRUE
        except Exception:
            log.debug("own-body probe unavailable; the folder stays unrecognized", exc_info=True)
            probed[str(active)] = False
    return active if probed[str(active)] else None


def read_contact(ctx: Any, target: Any) -> str:
    """One short line for a read of a source file of Ouroboros's own body: the first manual
    ``ouroboros/domains.toml`` ``[references]`` declares for it (its owner), how many more it declares, and §10 of the
    Body Map, whose rendered entry carries that chapter's title and path in every frame. ``""`` for any other read:
    documentation (Markdown that is not a ruled text such as a prompt), tests, a path the manifest declares no
    owner for, or an unreadable manifest. A fact the host has, never a judgment of what the mind should read, and
    never part of the file's text (the caller delivers it as a host note beside the result). It keeps no state:
    each read of the same file is followed by the same line, and the manifest is parsed per read."""
    from ouroboros.code_shape_facts import is_test_source
    from ouroboros.reference_books import ruled_text_of
    from ouroboros.tools.governance_context import BODY_INVARIANTS_CHAPTER

    try:
        root = own_body_root(ctx, target)
        if root is None:
            return ""
        relative = pathlib.Path(target).resolve(strict=False).relative_to(root).as_posix()
        if is_test_source(relative) or (relative.lower().endswith(".md") and not ruled_text_of(relative)):
            return ""  # documentation and tests, by their source role
        from ouroboros.code_intelligence_architecture import load_domain_manifest

        manuals = load_domain_manifest(root).manuals_for(relative)
    except Exception:
        log.debug("own-body read contact unavailable", exc_info=True)
        return ""
    if not manuals:
        return ""
    more = f" (+{len(manuals) - 1} in domains.toml [references])" if len(manuals) > 1 else ""
    beside = "" if manuals[0] == BODY_INVARIANTS_CHAPTER else "; invariants and closed roads: Body Map §10"
    return f"[Own body: owning manual `{manuals[0]}`{more}{beside}]"


def entry_contact(ctx: Any) -> str:
    """The closed roads (``closed_roads_contact``) on this work's first entry into a change of its own body, ``""``
    on every later one. One decision for every entry: a candidate prepared fresh, a first explicit resume (by this
    work or another that takes it over), Cyber Pro's in-place choice, the first automatic bind and the first write
    of an install with no Git body. The work's task metadata records the delivery, so a repeated resume of the
    candidate it already holds, a second in-place choice or a later write carries none. Composing them is not yet
    delivering them (``settle_entry``): a write refused after this returns no roads, and the next entry carries them."""
    metadata = _metadata(ctx)
    if metadata.get(ENTERED) not in (None, False, ROADS_LOST):
        return ""
    roads = closed_roads_contact(ctx)
    if roads:
        metadata[ENTERED] = ROADS_OFFERED
    return roads


def settle_entry(ctx: Any, returned: Iterable[str]) -> None:
    """After a batch of results returned to the work: roads composed for it are delivered if one of those results
    carries them, else lost (a first body write refused after the bind), so the work's next entry carries them
    again. A caller that never settles keeps the composed roads as said once."""
    metadata = _metadata(ctx)
    if metadata.get(ENTERED) == ROADS_OFFERED:
        metadata[ENTERED] = True if any(ROADS_HEAD in text for text in returned) else ROADS_LOST


def closed_roads_contact(ctx: Any) -> str:
    """What ``entry_contact`` adds on a work's first entry into a change of Ouroboros's own body: the Closed roads
    section of the serving body's key invariants chapter, whole, and that chapter's address. Stated as what the
    body holds; where it rides the result of a first write it cannot tell the mind what to do before that write.
    ``""`` when the chapter or the section cannot be read."""
    from ouroboros.reference_books import load_reference_book, read_book_section
    from ouroboros.tools.governance_context import BODY_INVARIANTS_CHAPTER

    try:
        book = load_reference_book(serving_repo_dir_for(ctx), "architecture")
        roads = read_book_section(book, CLOSED_ROADS).text.strip()
    except (OSError, ValueError, KeyError):
        log.debug("closed roads contact unavailable", exc_info=True)
        return ""
    return (f"{ROADS_HEAD}, from `{BODY_INVARIANTS_CHAPTER}`, which also holds the invariants "
            f"every part keeps; the manuals that own each file are named where it is read]\n{roads}")
