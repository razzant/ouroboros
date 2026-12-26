"""Records which files were clean when a root began and which changed while it ran.

This module answers one pure evidence question: which paths were clean when
the host captured a task's baseline and changed during the task's observed
window?  The window is observational — nothing here claims or enforces
exclusive ownership of a surface. An explicitly selected predecessor can pass
its exact retained candidates to a new root; the original dirty baseline stays
recorded, and this transfer supplies no reviewer approval. The evidence lives in the existing task
result; no second ledger is introduced, and honest ambiguity (a pre-existing
dirty path that changed, a stale baseline) is reported as blockers for the
reviewing LLM panels to weigh, never as an automatic verdict.

No observation waits for one file (``tree_reading``). A file nobody could read in time is
``unread`` in its fingerprint: it proves neither a change nor equality, and no reader credits it to the task.

A body candidate's surface may carry the basis its owner established
(``body_candidate``): ``original`` (observed when prepared), ``derived`` (its
clean creation) or ``carried`` (a predecessor's row). Dirt in any other
observation of such a copy is uncertain rather than known foreign: automatic
staging leaves it out, an explicit selection may carry it to review.
"""

from __future__ import annotations

import hashlib
import json
import logging
import pathlib
import subprocess
import threading
import time
from collections import deque
from contextvars import copy_context
from typing import Any, Callable, Iterable, Mapping, Sequence

from ouroboros import work_domain
from ouroboros.store import STORE_WAIT_SEC, StoreError
from ouroboros.store_access import acquisition_until
from ouroboros.task_results import STATUS_RUNNING, load_task_result, validate_task_id, write_task_result
from ouroboros.task_store import patch_document
from ouroboros.tree_reading import (
    OBSERVE_SEC, TreeUnlisted, changed_tree, fingerprint_matches, git_path_fingerprints, path_fingerprints, untouched_since,
)
from ouroboros.utils import json_dumps_utf8, path_for_prose, safe_relpath, utc_now_iso

MUTATION_EVIDENCE_VERSION = 1
_GIT_SURFACE_TYPES = frozenset({"system_repo", "external_workspace"})
# A trashed worktree (build generations, browser caches) can list tens of
# thousands of dirty paths; storing/fingerprinting them would stall task start
# and bloat the durable task result. Past this cap the baseline is honestly
# unusable for attribution instead of expensively pretending.
_BASELINE_DIRTY_PATHS_MAX = 4096
_OBSERVED_EFFECT_STATES = frozenset({"observed_window", "quiescent"})
ESTABLISHED_BASES = frozenset({"original", "derived", "carried"})
UNREAD_BLOCKER = "unread_files"
TERMINAL_OVERFLOW_BLOCKER = "terminal_changes_overflow"  # the same cap at the end; the start itself was recorded
# Commits of Ouroboros's own code go by these observations and no conversation waits for them: an overloaded computer
# must not cost a task its commits. One silent file holds up neither (``changed_tree``).
_BODY_OBSERVE_SEC = 120.0
_READS_AT_ONCE = 8  # ``LiveReads``
_READ_BYTES_PER_SEC = 100 * 1024 * 1024  # slower than a disk
_SAVE_UNREAD_SEC = 2 * STORE_WAIT_SEC  # two full waits for a busy store, and as long for one that refuses at once
_SAVE_UNREAD_PAUSE_SEC = 0.5
_LIST_SHARE = 0.75  # of an observation's time; the second look at HEAD and the digests of what changed come after the list


def attribution_task_id(results_drive_root: Any, candidates: Iterable[Any], *, repo_root: Any = None,
                        surface_type: str = "") -> str:
    """Return the first task id in lineage order with a durable baseline; with ``repo_root``, one whose baseline
    observes that Git root, and with ``surface_type`` one observing a Git surface of that type (``system_repo``:
    the body, by its serving checkout or a candidate copy). A baseline of another admitted folder says nothing
    about either. "" is proven absence: a record that cannot be read raises, or a commit would take every changed file."""
    root = str(_canonical_root(repo_root)) if repo_root is not None else ""
    for candidate in candidates:
        try:
            task_id = validate_task_id(candidate)
        except ValueError:  # no record can have this name
            continue
        try:
            evidence = (load_task_result(results_drive_root, task_id, strict=True) or {}).get("mutation_evidence")
        except Exception as exc:
            raise RuntimeError(f"the record of task {task_id} could not be read, so whether it holds a baseline is unknown "
                               f"and no files were selected ({type(exc).__name__}: {exc})") from exc
        baseline = evidence.get("baseline") if isinstance(evidence, dict) else None
        if isinstance(baseline, dict) and (not (root or surface_type) or any(
                isinstance(row, dict) and isinstance(row.get("git"), dict)
                and (not root or row.get("canonical_root") == root)
                and (not surface_type or row.get("surface_type") == surface_type)
                for row in baseline.get("surfaces") or [])):
            return task_id
    return ""


def _canonical_root(value: Any) -> pathlib.Path:
    text = str(value or "").strip()
    if not text:
        raise ValueError("mutation surface root is required")
    return work_domain.settle(pathlib.Path(text).expanduser())  # a work folder keeps its spelling; any other resolves


def _stable_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _run_git(root: pathlib.Path, *args: str, timeout: float | None = None) -> str:
    from ouroboros.git_observation import host_git_env

    proc = work_domain.run(  # a work folder's Git, with its config and filters, runs as the work domain
        ["git", *args],
        cwd=str(root),
        capture_output=True,
        check=False,
        env=host_git_env(),
        timeout=timeout,
    )
    # Git writes paths as UTF-8 bytes, never in the locale's code page (cp1252 on Windows); decoded as bytes, since
    # text mode's newline translation would turn a carriage return inside a name into a line feed.
    stdout, stderr = (stream.decode("utf-8", "surrogateescape") for stream in (proc.stdout or b"", proc.stderr or b""))
    if proc.returncode != 0:
        detail = (stderr or stdout or "git command failed").strip()
        raise RuntimeError(detail)
    return stdout


_GIT_PROBE_TIMEOUT_SEC = 10.0  # one rev-parse of a surface's HEAD or top level


def _left(deadline: float | None, most: float = _GIT_PROBE_TIMEOUT_SEC) -> float:
    """Seconds one read may still take of its observation's shared budget."""
    return most if deadline is None else max(0.1, min(most, deadline - time.monotonic()))


def _deadline(surface: Mapping[str, Any], shared: float | None = None) -> float:
    """When the observation of one surface ends: a folder's ``shared`` or short budget, the body's own longer one."""
    if surface.get("surface_type") == "system_repo":
        return time.monotonic() + _BODY_OBSERVE_SEC
    return time.monotonic() + OBSERVE_SEC if shared is None else shared


def _current_head(root: pathlib.Path, deadline: float | None = None) -> str:
    """HEAD's commit, or "" on a positively unborn branch (a folder initialized with nothing committed yet), read
    with ``workspace_preflight.git_head_basis``'s bounded probes. A HEAD proven neither is asked once more while time is
    left (a first commit can land between two probes) and then raises: never a guessed empty tree."""
    from ouroboros.workspace_preflight import git_head_basis

    for _attempt in range(2):
        head, state = git_head_basis(root, work_probe=lambda cmd, cwd: work_domain.run(
            cmd, cwd=str(cwd), capture_output=True, timeout=_left(deadline, 5.0)))
        if state != "unknown":
            return head
        if deadline is not None and time.monotonic() >= deadline:
            break
    raise RuntimeError(f"HEAD of {root} is neither a readable commit nor a proven unborn branch")


def _inside_git(root: pathlib.Path, deadline: float, *top: str) -> tuple[bool, str]:
    """Whether ``root`` lies in a Git tree (with ``--show-cdup``: is its top level), and why Git could not say although
    a ``.git`` is there or may be. Git's own no and a folder without one are no tree; a failed question is not."""
    try:  # at the top level cdup is empty: Git in a container prints its own spelling of any address
        return _run_git(root, "rev-parse", "--is-inside-work-tree", *top, timeout=_left(deadline)).strip() == "true", ""
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        if isinstance(exc, (RuntimeError, ValueError)) and getattr(exc, "process_not_started", None) is not True:
            return False, ""  # Git's own no; a marked one is the executor's refusal, which asked Git nothing
        try:
            work_domain.lstat(root / ".git")
        except (FileNotFoundError, NotADirectoryError):
            return False, ""
        except (OSError, work_domain.WorkDomainRefused):
            pass
        return True, f"{type(exc).__name__}: {exc}"[:400]


def _git_basis(root: pathlib.Path, deadline: float | None = None) -> dict[str, str]:
    """The commit and tree a Git surface's observation starts from: HEAD's, or on an unborn branch no commit and the
    empty tree (``workspace_patch_capture._git_empty_tree_oid``, in the repository's own object format), marked
    ``head_state="unborn"``. Its first commit is then a moved base like any other."""
    head = _current_head(root, deadline)
    if head:
        return {"base_commit": head,
                "base_tree": _run_git(root, "rev-parse", f"{head}^{{tree}}", timeout=_left(deadline)).strip()}
    from ouroboros.workspace_patch_capture import _git_empty_tree_oid

    errors: list[dict[str, Any]] = []
    tree = _git_empty_tree_oid(root, errors)
    if not tree:
        raise RuntimeError(f"the empty tree of unborn {root} could not be named: {errors}")
    return {"base_commit": "", "base_tree": tree, "head_state": "unborn"}


def _observe(root: pathlib.Path, deadline: float, known: Mapping[str, Any] | None = None,
             ) -> tuple[dict[str, str], list[str], dict[str, dict[str, Any]]]:
    """``(basis, changed paths, unread files)`` of one surface by ``deadline``: both rename sides and Gitlink changes, not
    dirt inside a submodule. HEAD stood still meanwhile, or a commit landing between two reads would turn somebody's
    older edit into a change made after the start. A failure carries the basis it had (``basis``)."""
    basis: dict[str, str] = {}
    try:
        while True:
            basis = _git_basis(root, deadline)
            now = time.monotonic()
            reading = changed_tree(root, deadline=now + (deadline - now) * _LIST_SHARE, known=known)
            if _current_head(root, deadline) == basis["base_commit"]:
                return basis, sorted(set(reading.names)), reading.unread
    except Exception as exc:
        failure = TreeUnlisted(str(exc)) if isinstance(exc, subprocess.SubprocessError) else exc
        failure.basis = basis
        raise failure


def _git_status_paths(root: pathlib.Path) -> list[str]:
    """Every path of the body's checkout that differs from HEAD or may differ: a file nobody could read in time is
    listed, never left out as clean."""
    _basis, changed, unread = _observe(root, time.monotonic() + _BODY_OBSERVE_SEC)
    return sorted({*changed, *unread})


def _git_committed_paths(root: pathlib.Path, base_commit: str, current_head: str,
                         deadline: float | None = None) -> list[str]:
    """Return both sides of paths changed after the baseline commit."""
    if not base_commit or not current_head or base_commit == current_head:
        return []
    raw = _run_git(
        root,
        "diff",
        "--name-only",
        "-z",
        "--no-renames",
        "--ignore-submodules=none",
        base_commit,
        current_head,
        timeout=_left(deadline, OBSERVE_SEC),
    )
    return sorted(dict.fromkeys(path for path in raw.split("\0") if path))


def baseline_gap(git: Mapping[str, Any]) -> str:
    """The blocker of a Git baseline that names no usable set of earlier changes, else "": nothing is attributed over it."""
    return ("baseline_dirty_overflow" if git.get("dirty_overflow") else
            "baseline_unlisted" if git.get("unlisted") else "")


def _normalize_known_paths(root: pathlib.Path, values: Iterable[Any]) -> list[str]:
    normalized: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if not text:
            continue
        candidate = pathlib.Path(text).expanduser()
        if not candidate.is_absolute():
            candidate = root / candidate
        resolved = candidate.resolve(strict=False)
        try:
            rel = resolved.relative_to(root).as_posix()
        except ValueError as exc:
            raise ValueError(f"known mutation target escapes surface root: {text}") from exc
        if rel not in normalized:
            normalized.append(rel)
    return sorted(normalized)


def _surface_identity(surface: Mapping[str, Any]) -> tuple[str, pathlib.Path]:
    surface_type = str(surface.get("surface_type") or surface.get("type") or "").strip()
    if surface_type not in {
        "system_repo",
        "skill_payload",
        "external_workspace",
        "user_files",
    }:
        raise ValueError(f"unknown mutation surface type: {surface_type!r}")
    # ``host_root`` is the durable surface identity.  Accept the ``root``
    # spelling only when reading transitional in-memory evidence.
    root = _canonical_root(surface.get("host_root") or surface.get("root"))
    return surface_type, root


def _capture_surface(surface: Mapping[str, Any], deadline: float) -> dict[str, Any]:
    surface_type, root = _surface_identity(surface)
    known_paths = _normalize_known_paths(root, surface.get("known_paths") or [])
    row: dict[str, Any] = {
        "surface_type": surface_type,
        "canonical_root": str(root),
        "known_paths": known_paths,
        "captured_at": utc_now_iso(),
        **{key: dict(surface[key]) for key in ("basis", "candidate") if isinstance(surface.get(key), Mapping)},
    }
    if surface_type in _GIT_SURFACE_TYPES and isinstance(surface.get("git"), Mapping):
        row["git"] = dict(surface["git"])  # a basis the caller established instead of today's files
        return row
    if surface_type in _GIT_SURFACE_TYPES:
        inside, silent = _inside_git(root, deadline)
        if silent:
            row["git"] = {"unlisted": silent}
            return row
        if inside:
            try:  # an unborn branch starts from the empty tree, before any commit
                basis, changed, unread = _observe(root, deadline)
            except Exception as exc:
                # Written down, never left out: a later turn would take the files for a start after work was done.
                row["git"] = {**getattr(exc, "basis", {}), "unlisted": f"{type(exc).__name__}: {exc}"[:400]}
                return row
            dirty_paths = sorted({*changed, *unread})  # what may have changed before the start is never this task's
            if len(dirty_paths) > _BASELINE_DIRTY_PATHS_MAX:
                row["git"] = {**basis, "dirty_overflow": len(dirty_paths)}
                return row
            row["git"] = {
                **basis,
                "dirty_paths": dirty_paths,
                "dirty_fingerprints": git_path_fingerprints(root, dirty_paths, deadline, unread),
            }
            return row
    row["known_path_fingerprints"] = path_fingerprints(root, known_paths, deadline)
    return row


def capture_mutation_baseline(
    results_drive_root: Any,
    task_id: str,
    surfaces: Sequence[Mapping[str, Any]],
    *,
    owner_kind: str = "task_root",
    owner_id: str = "",
    predecessor_source: Mapping[str, Any] | None = None,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Capture and strictly confirm surface baselines for one task, by ``deadline`` for its folders together.

    The host calls this when a root task starts (and may append a late,
    previously unseen surface before its first write).  Existing roots and
    known-target fingerprints are immutable once captured, unless a caller
    ``supersede``s a row with a basis it established; the whole earlier row
    then stays in ``extensions``. A Git row recorded before rows named their
    copy may join that ``candidate`` identity, its observation unchanged.
    """
    task_id = str(task_id or "").strip()
    if not task_id:
        raise ValueError("task_id is required for mutation evidence")
    existing = load_task_result(results_drive_root, task_id) or {}
    prior = existing.get("mutation_evidence")
    prior_baseline = prior.get("baseline") if isinstance(prior, dict) else None
    captured = [dict(row) for row in (prior_baseline or {}).get("surfaces") or []]
    owner_kind = str(owner_kind or "task_root")
    owner_id = str(owner_id or task_id)
    if isinstance(prior_baseline, dict):
        if (
            str(prior_baseline.get("owner_kind") or "") != owner_kind
            or str(prior_baseline.get("owner_id") or "") != owner_id
        ):
            raise RuntimeError("mutation baseline owner cannot change")
    existing_by_key = {
        (str(row.get("surface_type") or ""), str(row.get("canonical_root") or "")): row
        for row in captured
    }
    added: list[dict[str, Any]] = []
    for surface in surfaces:
        surface_type, root = _surface_identity(surface)
        key = (surface_type, str(root))
        existing_surface = existing_by_key.get(key)
        if existing_surface is not None and not surface.get("supersede"):
            # Git baselines already cover the complete worktree. Bounded
            # non-Git surfaces add a newly declared exact target before that
            # target's first write without re-fingerprinting older targets.
            if not isinstance(existing_surface.get("git"), dict):
                requested = _normalize_known_paths(root, surface.get("known_paths") or [])
                prior_paths = {
                    str(path) for path in existing_surface.get("known_paths") or []
                }
                new_paths = sorted(path for path in requested if path not in prior_paths)
                if new_paths:
                    fingerprints = dict(existing_surface.get("known_path_fingerprints") or {})
                    fingerprints.update(path_fingerprints(root, new_paths, _deadline(surface, deadline)))
                    existing_surface["known_paths"] = sorted(prior_paths | set(new_paths))
                    existing_surface["known_path_fingerprints"] = fingerprints
                    added.append({
                        "surface_type": key[0],
                        "canonical_root": key[1],
                        "known_paths": new_paths,
                    })
            elif isinstance(surface.get("candidate"), Mapping) and "candidate" not in existing_surface:
                # Which copy it observes: its dates, observation and basis stay exactly as recorded.
                existing_surface["candidate"] = dict(surface["candidate"])
                added.append({"surface_type": key[0], "canonical_root": key[1],
                              "candidate": existing_surface["candidate"]})
            continue
        until = _deadline(surface, deadline)
        candidate = _capture_surface(surface, until)
        if predecessor_source and isinstance(candidate.get("git"), dict) and "git" not in surface:
            candidate["git"]["predecessor_adoption"] = _predecessor_git_changes(
                results_drive_root, task_id, candidate, predecessor_source, until,
            )
        extension: dict[str, Any] = {"surface_type": key[0], "canonical_root": key[1]}
        if existing_surface is not None:  # never erased: the whole earlier row stays in this history
            captured.remove(existing_surface)
            extension.update(basis=candidate.get("basis") or {}, superseded=existing_surface)
        captured.append(candidate)
        existing_by_key[key] = candidate
        added.append(extension)
    if isinstance(prior_baseline, dict) and not added:
        return dict(prior)
    captured.sort(key=lambda item: (item["surface_type"], item["canonical_root"]))
    baseline = dict(prior_baseline or {})
    baseline.update({
        "captured_at": str(baseline.get("captured_at") or utc_now_iso()),
        "owner_kind": owner_kind,
        "owner_id": owner_id,
        "surfaces": captured,
    })
    if prior_baseline and added:
        extensions = [
            dict(row) for row in baseline.get("extensions") or [] if isinstance(row, dict)
        ]
        extensions.append({"captured_at": utc_now_iso(), "surfaces": added})
        baseline["extensions"] = extensions
    baseline.pop("baseline_hash", None)
    baseline["baseline_hash"] = _stable_hash(baseline)
    evidence = dict(prior or {})
    evidence.update({
        "version": MUTATION_EVIDENCE_VERSION,
        "baseline": baseline,
        "effect_state": str(evidence.get("effect_state") or "observed_window"),
        "flags": list(evidence.get("flags") or []),
    })
    status = str(existing.get("status") or STATUS_RUNNING)
    written = write_task_result(
        results_drive_root,
        task_id,
        status,
        _field_projector=_with_saved_unread,
        mutation_evidence=evidence,
    )
    confirmed = written.get("mutation_evidence") if isinstance(written, dict) else None
    if not isinstance(confirmed, dict) or confirmed.get("baseline") != baseline:
        raise RuntimeError("mutation baseline was not durably confirmed")
    return dict(confirmed)


def capture_root_baseline(
    results_drive_root: Any, task: Mapping[str, Any], *, system_repo: Any, workspace: Any, conversation: bool,
) -> dict[str, Any] | None:
    """The baseline a root task's admitted resources start from, captured before its first operation: the
    serving repository for a queued root (commit staging attributes against it), and the admitted folder it
    works in when that is a Git tree of its own, for every root, a conversation's too (owner, 8 Nov 2026: queue
    membership is not what makes production attributable). A resumed task keeps the surfaces it started with:
    a folder its start never observed is not baselined after work was done. A freshly initialized folder starts
    from the empty tree (``_git_basis``). The folder's reads share one short budget; a Git folder whose changes could not be
    listed in it is recorded as ``unlisted``, so that no later turn takes its files for a start, and nothing is
    credited there. A surface whose capture still fails is left without a baseline (a named gap at its readers),
    never at the cost of the other."""
    task_id, deadline = str(task.get("id") or "").strip(), time.monotonic() + OBSERVE_SEC
    surfaces = [] if conversation else [{"surface_type": "system_repo", "host_root": str(system_repo)}]
    folder, silent = _canonical_root(workspace) if str(workspace or "").strip() else None, {}
    if folder is not None and folder != _canonical_root(system_repo):
        own_tree, why = _inside_git(folder, deadline, "--show-cdup")
        silent = {"git": {"unlisted": why}} if why else {}
        evidence = (load_task_result(results_drive_root, task_id) or {}).get("mutation_evidence") if own_tree else None
        prior = evidence.get("baseline") if isinstance(evidence, dict) else None
        if own_tree and (not isinstance(prior, dict) or any(
                isinstance(row, dict) and row.get("canonical_root") == str(folder) for row in prior.get("surfaces") or [])):
            surfaces.insert(0, {"surface_type": "external_workspace", "host_root": str(folder), **silent})  # it is waited for
    if not surfaces:
        return None
    predecessor = (task.get("predecessor_authority") or {}).get("source")

    def capture(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return capture_mutation_baseline(results_drive_root, task_id, rows, owner_kind="task_root",
                                         owner_id=str(task.get("root_task_id") or task_id), deadline=deadline,
                                         predecessor_source=predecessor if isinstance(predecessor, Mapping) else None)

    try:
        return capture(surfaces)
    except Exception:
        if len(surfaces) < 2:
            raise
    captured = None
    for surface in surfaces:  # one failing surface never costs the other its baseline
        try:
            captured = capture([surface])
        except Exception:
            logging.getLogger(__name__).warning("%s %s of task %s has no baseline", surface["surface_type"],
                                                surface["host_root"], task_id, exc_info=True)
    return captured


def _predecessor_git_changes(
    results_drive_root: Any, task_id: str, surface: Mapping[str, Any], source: Mapping[str, Any], deadline: float,
) -> dict[str, Any]:
    """Bind a host-selected predecessor's exact terminal work at task start.

    A path is adopted only with exact retained content: a sha256, a missing path
    or a symlink; a size-only, unread or mode-unknown regular file proves no transfer.
    That the predecessor could not read some other file says nothing against such a proof.
    """
    from ouroboros.task_status import FINAL_STATUSES, load_effective_task_result

    previous_id = str(source.get("task_id") or "")
    adoption: dict[str, Any] = {"task_id": previous_id, "source": dict(source), "paths": []}
    if not previous_id or previous_id == task_id:
        return adoption
    previous = load_effective_task_result(results_drive_root, previous_id, materialize_artifacts=False) or {}
    if previous.get("status") not in FINAL_STATUSES:
        return adoption
    evidence = previous.get("mutation_evidence") or {}
    baseline = evidence.get("baseline") or {}
    terminal = evidence.get("terminal_candidate_snapshot") or {}
    if (evidence.get("effect_state") != "quiescent"
            or not baseline.get("baseline_hash")
            or terminal.get("baseline_hash") != baseline.get("baseline_hash")):
        return adoption
    root = _canonical_root(surface["canonical_root"])
    matching = [row for row in terminal.get("surfaces") or [] if isinstance(row, dict)
                and row.get("canonical_root") == str(root)
                and row.get("surface_type") == surface.get("surface_type")]
    if len(matching) != 1 or set(matching[0].get("blockers") or []) - {UNREAD_BLOCKER}:
        return adoption
    retained = matching[0]
    fingerprints = retained.get("candidate_fingerprints") or {}
    git, unknown = surface["git"], _unread_rows(evidence, root, {})  # a look beside the end may have found one unread
    # Unrelated landed changes need not forbid continuation, but a changed base
    # for a retained path cannot be mistaken for that path's original patch.
    previous_head = str(retained.get("base_commit") or "")
    if not previous_head:
        return adoption
    try:
        changed_base = set(_git_committed_paths(root, previous_head, str(git.get("base_commit") or ""), deadline))
    except Exception:
        return adoption
    for path in git.get("dirty_paths") or []:
        fingerprint = fingerprints.get(path)
        if (path not in changed_base and path not in unknown and path in (retained.get("candidates") or [])
                and isinstance(fingerprint, dict)
                and (fingerprint.get("sha256") or fingerprint.get("kind") in {"missing", "symlink"})
                and (fingerprint.get("kind") != "file"
                     or fingerprint.get("git_mode") in {"100644", "100755", "120000"})
                and fingerprint == (git.get("dirty_fingerprints") or {}).get(path)):
            adoption["paths"].append(path)
    return adoption


def _foreign_dirty_paths(git: Mapping[str, Any]) -> set[str]:
    """Keep the observed dirty set intact while recognizing explicit custody."""
    adoption = git.get("predecessor_adoption") or {}
    return set(git.get("dirty_paths") or []) - set(adoption.get("paths") or [])


def _uncertain_dirt(row: Mapping[str, Any], dirty: set[str], candidate_root: bool) -> set[str]:
    """A body candidate's dirt from any observation but an established basis: maybe this work's, never known foreign."""
    basis = row.get("basis") if isinstance(row.get("basis"), Mapping) else {}
    copy = candidate_root or isinstance(row.get("candidate"), Mapping)
    return set(dirty) if copy and basis.get("kind") not in ESTABLISHED_BASES else set()


def _unread_rows(evidence: Mapping[str, Any], root: Any, git: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """What nobody could read of one surface so far: at its start (its fingerprint says so) and at an earlier end."""
    ended = (evidence.get("unread_paths") or {}).get(str(root)) or {}
    start = git.get("dirty_fingerprints") or {}
    return {**ended, **{path: row for path, row in start.items() if isinstance(row, dict) and row.get("unread")}}


def _joined_unread(stored: Mapping[str, Any], found: Mapping[str, Any]) -> dict[str, Any]:
    """The unread files of every surface that ``stored`` or ``found`` names, with the later fact of each."""
    return {root: {**(stored.get(root) or {}), **(found.get(root) or {})} for root in sorted({*stored, *found})}


def _with_saved_unread(existing: Mapping[str, Any], fields: dict[str, Any]) -> dict[str, Any]:
    """Evidence is composed over seconds of observation: what another look recorded as unread meanwhile stays recorded."""
    stored = (existing.get("mutation_evidence") or {}).get("unread_paths")
    if not stored:
        return fields
    evidence = fields["mutation_evidence"]
    return {**fields, "mutation_evidence": {
        **evidence, "unread_paths": _joined_unread(stored, evidence.get("unread_paths") or {})}}


def _save_unread(results_drive_root: Any, task_id: str, root: Any, found: Mapping[str, dict[str, Any]]) -> None:
    """Record at once, beside whatever the row holds by now, what a look before the end could not read: once the file
    answers with other bytes, only this says that nobody knows whose they are. A look that found nothing new writes
    nothing. A store that refuses is asked again for ``_SAVE_UNREAD_SEC``: the join adds nothing twice, even after a
    write whose answer was lost. A finding that still cannot be recorded raises."""
    if not found:
        return

    def join(current: dict[str, Any]) -> dict[str, Any] | None:
        evidence = current.get("mutation_evidence")
        if not isinstance(evidence, dict):
            raise RuntimeError(f"the evidence of task {task_id} is gone: its unread files cannot be recorded")
        stored = evidence.get("unread_paths") or {}
        joined = _joined_unread(stored, {str(root): found})
        return None if joined == stored else {**current, "mutation_evidence": {**evidence, "unread_paths": joined}}

    until = time.monotonic() + _SAVE_UNREAD_SEC
    while True:
        try:
            with acquisition_until(until):
                patch_document(results_drive_root, task_id, join)
            return
        except (OSError, StoreError):
            if (left := until - time.monotonic()) <= 0:
                raise
            time.sleep(min(_SAVE_UNREAD_PAUSE_SEC, left))


def _attribute_changes(evidence: Mapping[str, Any], root: pathlib.Path, surface: Mapping[str, Any], changed: Sequence[str],
                       unread: Mapping[str, dict[str, Any]], *, copy: bool, deadline: float) -> dict[str, Any]:
    """Whose the changed paths of one surface are, for the commit's selection, the result's material and the terminal
    snapshot alike: clean at the start and changed since is the task's (``candidates``); changed before stays foreign
    (``excluded``) or, on a body copy without an established basis, ``uncertain``. A file unread at the start, at an
    earlier end or now is nobody's for the rest of the task, also once it can be read again: which version was whose
    stays unknown. ``unread`` names those that may have changed; it is a blocker, as a foreign path that provably
    changed is one."""
    git = surface["git"]
    dirty = _foreign_dirty_paths(git)
    uncertain = _uncertain_dirt(surface, dirty, copy)
    live = sorted({*changed, *unread})
    now = git_path_fingerprints(root, live, deadline, unread)
    earlier = _unread_rows(evidence, root, git)
    named = {**earlier, **{path: row for path, row in now.items() if row.get("unread")}}
    folders = tuple(path for path in named if path.endswith("/"))
    excluded = [path for path in live if path in dirty - uncertain]
    open_unread = sorted(path for path in named if path in now or not untouched_since(root / path, named[path]))
    start = git.get("dirty_fingerprints") or {}
    return {
        "candidates": [path for path in live if path not in dirty and path not in named and not path.startswith(folders)],
        "fingerprints": now,
        "excluded": excluded,
        "uncertain": [path for path in live if path in uncertain],
        "dirty": dirty - uncertain,
        "unread": {path: str(named[path]["unread"]) for path in open_unread},
        # Kept with the evidence: a later turn, or a new epoch, would otherwise see only that it was clean at the start.
        "unread_since": {path: row for path, row in named.items() if path not in dirty},
        # Unchanged owner WIP merely persisting must not wedge the task's commits; only a known change of it does.
        "blockers": ([UNREAD_BLOCKER] if open_unread else []) + (["preexisting_dirty_changed"] if any(
            path not in named and not fingerprint_matches(start.get(path), now[path]) for path in excluded) else []),
    }


def carried_surface_git(results_drive_root: Any, task_id: str, surface: Mapping[str, Any]) -> dict[str, Any]:
    """A recorded surface's Git basis for its next owner, what could not be read at an earlier end counted with what had
    changed before; {} when it names no usable set."""
    git = surface.get("git") or {}
    if not git or baseline_gap(git):
        return {}
    evidence = (load_task_result(results_drive_root, task_id) or {}).get("mutation_evidence") or {}
    unread = _unread_rows(evidence, surface.get("canonical_root"), git)
    return {**git, "dirty_paths": sorted({*(git.get("dirty_paths") or []), *unread}),
            "dirty_fingerprints": {**(git.get("dirty_fingerprints") or {}), **unread}} if unread else dict(git)


def mutation_evidence_projection(evidence: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return bounded host evidence suitable for acceptance and outcome gates."""
    if not isinstance(evidence, Mapping) or not evidence:
        return {}

    blockers: list[str] = []
    baseline = evidence.get("baseline")
    surfaces = baseline.get("surfaces") if isinstance(baseline, Mapping) else None
    if not isinstance(baseline, Mapping) or not isinstance(surfaces, list) or not surfaces:
        blockers.append("baseline_missing")
        surfaces = []
    baseline_hash = str(baseline.get("baseline_hash") or "") if isinstance(baseline, Mapping) else ""
    if surfaces and not baseline_hash:
        blockers.append("baseline_hash_missing")

    surface_counts: dict[str, int] = {}
    known_path_count = 0
    preexisting_dirty_count = 0
    adopted_path_count = 0
    for row in surfaces[:64]:
        if not isinstance(row, Mapping):
            blockers.append("baseline_surface_malformed")
            continue
        surface_type = str(row.get("surface_type") or "unknown")[:40]
        surface_counts[surface_type] = surface_counts.get(surface_type, 0) + 1
        known_path_count += len(row.get("known_paths") or [])
        git = row.get("git")
        if isinstance(git, Mapping):
            preexisting_dirty_count += len(git.get("dirty_paths") or [])
            adopted_path_count += len((git.get("predecessor_adoption") or {}).get("paths") or [])
    if len(surfaces) > 64:
        blockers.append("baseline_surface_limit_exceeded")

    effect_state = str(evidence.get("effect_state") or "")[:80]
    if effect_state not in _OBSERVED_EFFECT_STATES:
        blockers.append(effect_state or "effect_state_unknown")
    # ``flags`` is a reserved evidence field: no runtime writer exists in
    # v6.66.0, but a populated flag (from older evidence or a future writer)
    # must still surface as a blocker rather than vanish.
    flags = sorted(dict.fromkeys(
        str(row.get("flag") or "")[:80]
        for row in evidence.get("flags") or []
        if isinstance(row, Mapping) and str(row.get("flag") or "").strip()
    ))[:32]
    blockers.extend(flags)

    terminal = evidence.get("terminal_candidate_snapshot")
    terminal_candidate_count = 0
    terminal_excluded_count = 0
    if terminal is None and effect_state == "quiescent":
        blockers.append("terminal_snapshot_missing")
    elif terminal is not None:
        if not isinstance(terminal, Mapping):
            blockers.append("terminal_snapshot_malformed")
        else:
            terminal_rows = terminal.get("surfaces")
            if not isinstance(terminal_rows, list):
                blockers.append("terminal_snapshot_malformed")
            else:
                for row in terminal_rows[:64]:
                    if not isinstance(row, Mapping):
                        blockers.append("terminal_snapshot_malformed")
                        continue
                    terminal_candidate_count += len(row.get("candidates") or [])
                    excluded = row.get("excluded_preexisting_dirty") or []
                    terminal_excluded_count += len(excluded)
                    # The row's own blockers say whether one changed; a row without any says only that they are there.
                    if excluded and row.get("blockers") is None:
                        blockers.append("preexisting_dirty_changed")
                    if row.get("uncertain"):  # a body candidate's unresolved observation, not foreign work
                        blockers.append("attribution_uncertain")
                    blockers.extend(
                        str(item)[:80]
                        for item in row.get("blockers") or []
                        if str(item).strip()
                    )
                if len(terminal_rows) > 64:
                    blockers.append("terminal_surface_limit_exceeded")

    blockers = sorted(dict.fromkeys(item for item in blockers if item))
    # The union above serves retained patch custody. Only the separately
    # observed dirty set answers what remains outside HEAD; a retained clean
    # commit is not an uncommitted file. Old snapshots carry no such claim.
    remainder_rows = [row for row in (terminal.get("surfaces") or [] if isinstance(terminal, Mapping) else [])
                      if isinstance(row, Mapping) and "uncommitted_paths" in row]
    remainder = ({
        "state": "unknown" if any(row.get("uncommitted_state") != "known" for row in remainder_rows) else "known",
        "count": sum(len(row["uncommitted_paths"]) for row in remainder_rows),
        # Exact paths stay in the existing task detail's mutation_evidence.
        # Result axes, terminal rows and WS carry only this disclosed omission.
        "paths_omitted": sum(len(row["uncommitted_paths"]) for row in remainder_rows),
        "snapshot_at": str(terminal.get("captured_at") or ""),
        "baseline_hash": str(terminal.get("baseline_hash") or ""),
    } if remainder_rows else {})
    if remainder.get("state") == "unknown":
        remainder["count"] = None
    return {
        "version": MUTATION_EVIDENCE_VERSION,
        "present": True,
        "baseline_hash": baseline_hash,
        "effect_state": effect_state,
        "flags": flags,
        "surface_counts": dict(sorted(surface_counts.items())),
        "known_path_count": known_path_count,
        "preexisting_dirty_count": preexisting_dirty_count,
        **({"adopted_predecessor_path_count": adopted_path_count} if adopted_path_count else {}),
        "terminal_snapshot_present": isinstance(terminal, Mapping),
        "terminal_candidate_count": terminal_candidate_count,
        "terminal_excluded_count": terminal_excluded_count,
        **({"uncommitted_remainder": remainder} if remainder else {}),
        "blockers": blockers,
        "clean_eligible": not blockers,
    }


def load_mutation_evidence_projection(
    results_drive_root: Any,
    task_id: str,
) -> dict[str, Any]:
    """Load compact attribution; the named task's existing Details read retains exact paths."""
    try:
        result = load_task_result(results_drive_root, str(task_id or "")) or {}
    except Exception:
        return {
            "version": MUTATION_EVIDENCE_VERSION,
            "present": False,
            "effect_state": "unavailable",
            "flags": [],
            "surface_counts": {},
            "blockers": ["mutation_evidence_unavailable"],
            "clean_eligible": False,
        }
    projection = mutation_evidence_projection(result.get("mutation_evidence"))
    if projection.get("uncommitted_remainder"):
        projection["uncommitted_remainder"]["task_id"] = str(task_id)
    return projection


def attributed_git_candidates(
    results_drive_root: Any,
    task_id: str,
    repo_root: Any,
    *,
    candidate_root: bool = False,
) -> dict[str, Any]:
    """Compute the exact clean-at-baseline Git candidate set for one root.

    ``candidate_root`` is the caller's host fact that this root is its bound body
    candidate; it also covers rows recorded before candidate surfaces carried an
    identity. Dirt in such a copy is ``uncertain`` unless an established basis
    recorded it; only known foreign dirt is ``excluded`` and can block. ``unread`` names the files nobody could
    read, with why (``_attribute_changes``).
    """
    root = _canonical_root(repo_root)
    result = load_task_result(results_drive_root, task_id) or {}
    evidence = result.get("mutation_evidence")
    blockers: list[str] = []
    if not isinstance(evidence, dict):
        return {
            "candidates": [],
            "excluded_preexisting_dirty": [],
            "blockers": ["baseline_missing"],
            "baseline_hash": "",
        }
    baseline = evidence.get("baseline")
    if not isinstance(baseline, dict):
        blockers.append("baseline_missing")
        surfaces: list[dict[str, Any]] = []
    else:
        surfaces = [row for row in baseline.get("surfaces") or [] if isinstance(row, dict)]
    matching = [
        row for row in surfaces
        if str(row.get("canonical_root") or "") == str(root)
        and isinstance(row.get("git"), dict)
    ]
    if len(matching) != 1:
        blockers.append("baseline_surface_missing" if not matching else "baseline_surface_ambiguous")
        return {
            "candidates": [],
            "excluded_preexisting_dirty": [],
            "blockers": blockers,
            "baseline_hash": str((baseline or {}).get("baseline_hash") or ""),
        }
    row, git = matching[0], matching[0]["git"]
    if gap := baseline_gap(git):
        return {
            "candidates": [],
            "excluded_preexisting_dirty": [],
            "blockers": [gap],
            "baseline_hash": str(baseline.get("baseline_hash") or ""),
        }
    deadline = _deadline(row)
    try:
        basis_now, changed, unread = _observe(root, deadline, _unread_rows(evidence, root, git))
        current_head = basis_now["base_commit"]  # "" while an unborn baseline's branch still has no commit
    except Exception:
        blockers.append("candidate_scan_failed")
        current_head, changed, unread = "", [], _unread_rows(evidence, root, git)
    if current_head != str(git.get("base_commit") or ""):
        blockers.append("baseline_stale")
    copy = candidate_root or isinstance(row.get("candidate"), dict)
    basis = dict(row["basis"]) if isinstance(row.get("basis"), dict) else {"kind": "unrecorded"}
    found = _attribute_changes(evidence, root, row, changed, unread, copy=copy, deadline=deadline)
    if found["unread_since"] != ((evidence.get("unread_paths") or {}).get(str(root)) or {}):
        _save_unread(results_drive_root, task_id, root, found["unread_since"])
    blockers.extend(found["blockers"])
    blockers.extend(_evidence_blockers(evidence, _OBSERVED_EFFECT_STATES))
    return {
        "candidates": found["candidates"],
        "excluded_preexisting_dirty": found["excluded"],
        "blockers": sorted(dict.fromkeys(blockers)),
        **({"unread": found["unread"]} if found["unread"] else {}),
        "baseline_hash": str(baseline.get("baseline_hash") or ""),
        "base_commit": str(git.get("base_commit") or ""),
        "base_tree": str(git.get("base_tree") or ""),
        "canonical_root": str(root),
        **({"predecessor_adoption": dict(git["predecessor_adoption"])} if git.get("predecessor_adoption") else {}),
        **({"uncertain": found["uncertain"],
            "copy": {"basis": basis, **({"candidate": dict(row["candidate"])}
                                       if isinstance(row.get("candidate"), dict) else {})}} if copy else {}),
    }


def attributed_commit_paths(results_drive_root: Any, task_id: str, repo_root: Any) -> list[str]:
    """Paths the task's own reviewed commits changed in ``repo_root``, read from its ``attributed_commit`` epochs
    (``advance_mutation_baseline``): committed work stays visible after a clean commit. A HEAD move no epoch
    records (a shell commit, a pull) attributes nothing here and stays ``baseline_stale``; base..HEAD alone is
    never authorship."""
    root = _canonical_root(repo_root)
    evidence = (load_task_result(results_drive_root, str(task_id or "")) or {}).get("mutation_evidence")
    baseline = evidence.get("baseline") if isinstance(evidence, dict) else None
    paths: list[str] = []
    for epoch in baseline.get("epochs") or [] if isinstance(baseline, dict) else []:
        if (isinstance(epoch, dict) and epoch.get("reason") == "attributed_commit" and epoch.get("commit")
                and any(isinstance(row, dict) and row.get("canonical_root") == str(root) for row in epoch.get("previous") or [])):
            raw = _run_git(root, "diff-tree", "--root", "--no-commit-id", "--name-only", "-r", "-z", "--no-renames",
                           "--ignore-submodules=none", str(epoch["commit"]),
                           timeout=_GIT_PROBE_TIMEOUT_SEC)  # --root: include the first commit's files
            paths.extend(path for path in raw.split("\0") if path)
    return sorted(dict.fromkeys(paths))


def _evidence_blockers(evidence: Mapping[str, Any], states: frozenset) -> list[str]:
    """An effect state outside ``states`` and every populated flag, as blockers."""
    effect_state = str(evidence.get("effect_state") or "")
    return ([] if effect_state in states else [effect_state or "effect_state_unknown"]) + [
        str(row["flag"]) for row in evidence.get("flags") or []
        if isinstance(row, dict) and str(row.get("flag") or "")]


def resolve_attributed_git_paths(
    results_drive_root: Any,
    task_id: str,
    repo_root: Any,
    explicit_paths: Sequence[Any] | None,
    *,
    candidate_root: bool = False,
    retained: bool = False,
) -> tuple[list[str], dict[str, Any], str]:
    """Resolve omitted/explicit staging paths against one attributed candidate set.

    Automatic selection stays cautious: any blocker refuses it and uncertain
    paths stay out. On a body candidate copy an explicit selection may also name
    uncertain paths and pass a stale base (an overlapping move, never re-anchored
    here); ``selection`` then carries that gap to review and the author. Known
    foreign dirt is never selectable, and empty never means everything.
    ``retained`` marks a call collecting a review over the index it keeps: with
    paths omitted, that staged composition is the explicit selection, retaining
    its uncertainty and moved-base disclosure rather than selecting fresh work.
    """
    evidence = attributed_git_candidates(results_drive_root, task_id, repo_root, candidate_root=candidate_root)
    blockers = [str(item) for item in evidence.get("blockers") or [] if str(item)]
    if blockers == ["baseline_stale"] and try_reanchor_stale_baseline(
        results_drive_root, task_id, repo_root,
    ):
        evidence = attributed_git_candidates(results_drive_root, task_id, repo_root, candidate_root=candidate_root)
        blockers = [str(item) for item in evidence.get("blockers") or [] if str(item)]
    implicit_collection = explicit_paths is None and retained
    if implicit_collection:
        try:  # the composition the collected review froze stays its selection
            explicit_paths = [path for path in _run_git(_canonical_root(repo_root), "diff", "--cached",
                                                        "--ignore-submodules=none", "--no-renames", "--name-only",
                                                        "-z").split("\0") if path] or None
        except RuntimeError:
            pass  # unreadable: the fresh rules below answer
    copy = evidence.get("copy") if isinstance(evidence.get("copy"), dict) else None
    if candidate_root and blockers == ["baseline_surface_missing"]:  # a body copy younger than the task's baseline:
        try:  # its own changes are this continued work, each uncertain, as on a moved base (06.11)
            evidence["uncertain"] = sorted(_git_status_paths(_canonical_root(repo_root)))
        except Exception:
            evidence["uncertain"] = []
        copy = evidence.setdefault("copy", {"basis": {"kind": "unrecorded"}})
    gaps = blockers if copy is not None and set(blockers) <= {"baseline_stale", "baseline_surface_missing"} else []
    if blockers and not (gaps and explicit_paths is not None):
        unread = evidence.get("unread")
        named = f": paths={json_dumps_utf8(evidence['uncertain'], ensure_ascii=False)}" if evidence.get("uncertain") else ""
        return [], evidence, (
            f"⚠️ GIT_ATTRIBUTION_BLOCKED: automatic staging is disabled ({', '.join(blockers)}). "
            "Preserve the unattributed changes and resolve the evidence conflict before review."
            + (f" Not read: {json_dumps_utf8(unread, ensure_ascii=False)}." if unread else "")
            + (" To send this body candidate's composition to review with this gap "
               f"disclosed, name its paths explicitly{named}." if gaps else "")
        )
    candidates = [str(item) for item in evidence.get("candidates") or [] if str(item)]
    uncertain = [str(item) for item in evidence.get("uncertain") or [] if str(item)]
    if explicit_paths is None:
        selected = candidates
    else:
        try:
            selected = sorted(dict.fromkeys(
                safe_relpath(str(path)) for path in explicit_paths if str(path or "").strip()
            ))
        except ValueError as exc:
            return [], evidence, f"⚠️ PATH_ERROR: {exc}"
        outside = sorted(set(selected) - set(candidates) - set(uncertain))
        if outside:
            return [], evidence, (
                "⚠️ GIT_ATTRIBUTION_BLOCKED: explicit paths must be a subset of "
                f"the task-attributed candidates. Outside set: {', '.join(outside)}"
            )
    if not selected:
        return [], evidence, (
            "⚠️ GIT_NO_ATTRIBUTED_CHANGES: no clean-at-baseline task-owned paths "
            "are available to stage."
            + (f" Uncertain attribution in this body candidate: {', '.join(uncertain)}; name such paths "
               "explicitly to send them to review with that gap disclosed." if uncertain else "")
        )
    if copy is not None:
        evidence["selection"] = {**copy, "base_commit": str(evidence.get("base_commit") or ""), "gaps": gaps,
                                 "uncertain": sorted(set(selected) & set(uncertain)),
                                 "explicit_uncertain": [] if implicit_collection else sorted(set(selected) & set(uncertain)),
                                 "left_out": sorted(set(uncertain) - set(selected)),
                                 "excluded_known_foreign": len(evidence.get("excluded_preexisting_dirty") or [])}
    return selected, evidence, ""


def selection_disclosure(selection: Mapping[str, Any] | None) -> str:
    """The attribution facts of one selected body-candidate composition, for its reviewers and author:
    every uncertain name, since an identical diff can hide which of its paths are."""
    if not isinstance(selection, Mapping):
        return ""
    basis = selection.get("basis") if isinstance(selection.get("basis"), Mapping) else {}
    kind, notes = str(basis.get("kind") or "unrecorded"), []
    if kind not in {"original", "derived", "carried"}:
        notes.append(f"the copy's recorded basis is {kind}, a later observation")
    elif kind != "original":
        notes.append(f"the copy's baseline is {kind} from {basis.get('source') or 'an earlier record'}: changes "
                     "made in it since then count as this continued work, which does not prove that each "
                     "line was written by this task")
    if "baseline_surface_missing" in (selection.get("gaps") or ()):
        notes.append("the copy has no recorded task baseline, so which of its changes this task made is unknown")
    elif selection.get("gaps"):
        notes.append(f"its HEAD moved from the recorded base {str(selection.get('base_commit') or '')[:12]} over "
                     "paths it changes, and this explicit selection was not re-anchored")
    for key, label in (("uncertain", "selected with uncertain attribution"), ("left_out", "left out as uncertain")):
        if selection.get(key):
            notes.append(f"{label}: {', '.join(selection[key])}")
    return ("Task attribution of this body-candidate composition: " + "; ".join(notes) + ".") if notes else ""


def record_terminal_mutation_candidates(
    results_drive_root: Any,
    task_id: str,
    *,
    candidate_roots: Iterable[Any] = (),
) -> dict[str, Any]:
    """Persist one quiescent projection from the existing baseline authority.

    ``candidate_roots`` names the lineage's body candidate (rows recorded before
    surfaces carried an identity): its uncertain dirt is listed as such and stays
    in the remainder, as the commit consumer reads the same copy.
    """
    copies = {str(_canonical_root(path)) for path in candidate_roots if str(path or "").strip()}
    shared = time.monotonic() + OBSERVE_SEC
    current = load_task_result(results_drive_root, task_id) or {}
    evidence = dict(current.get("mutation_evidence") or {})
    # The final task-result write publishes terminal candidates and the
    # ``quiescent`` effect state atomically.  Until it succeeds the durable
    # evidence keeps its earlier state (``observed_window``), so a claimed
    # quiescence without a snapshot stays detectable.
    evidence["effect_state"] = "quiescent"
    baseline = evidence.get("baseline") if isinstance(evidence.get("baseline"), dict) else {}
    rows: list[dict[str, Any]] = []
    for surface in baseline.get("surfaces") or []:
        if not isinstance(surface, dict):
            continue
        root_text, deadline = str(surface.get("canonical_root") or ""), _deadline(surface, shared)
        row: dict[str, Any] = {
            "surface_type": str(surface.get("surface_type") or ""),
            "canonical_root": root_text,
        }
        if isinstance(surface.get("git"), dict):
            git = surface["git"]
            blockers: list[str] = []
            nothing_attributed = {
                "candidates": [],
                "excluded_preexisting_dirty": [],
                # An admitted folder's work is its delivery, never a body candidate's uncommitted remainder.
                **({} if row["surface_type"] == "external_workspace" else
                   {"uncommitted_paths": [], "uncommitted_state": "unknown"}),
            }
            if gap := baseline_gap(git):
                rows.append({**row, **nothing_attributed, "blockers": [gap]})
                continue
            root = _canonical_root(root_text)
            try:
                basis_now, uncommitted, unread = _observe(root, deadline, _unread_rows(evidence, root, git))
                current_head = basis_now["base_commit"]
                changed = sorted(dict.fromkeys(
                    uncommitted
                    + _git_committed_paths(
                        root,
                        # An unborn baseline has no commit: its interval starts at the empty tree.
                        str(git.get("base_commit") or git.get("base_tree") or ""),
                        current_head,
                        deadline,
                    )
                ))
            except Exception:
                current_head, uncommitted, changed, unread = "", [], [], _unread_rows(evidence, root, git)
                blockers.append("candidate_scan_failed")
            if (many := len({*changed, *unread})) > _BASELINE_DIRTY_PATHS_MAX:
                # As at a start: too many to read and keep. The start is known, their number is said, none is anybody's.
                if late := {path: fact for path, fact in unread.items() if path not in (git.get("dirty_paths") or [])}:
                    evidence["unread_paths"] = _joined_unread(evidence.get("unread_paths") or {}, {root_text: late})
                rows.append({**row, **nothing_attributed, "blockers": [TERMINAL_OVERFLOW_BLOCKER], "changed_count": many,
                             "base_commit": current_head})
                continue
            found = _attribute_changes(evidence, root, surface, changed, unread, copy=root_text in copies, deadline=deadline)
            blockers.extend(found["blockers"])
            blockers.extend(_evidence_blockers(evidence, frozenset({"quiescent"})))
            if found["unread_since"]:
                evidence["unread_paths"] = {**(evidence.get("unread_paths") or {}), root_text: found["unread_since"]}
            row.update({
                "candidates": found["candidates"],
                "candidate_fingerprints": {path: found["fingerprints"][path] for path in found["candidates"]},
                "base_commit": current_head,
                "excluded_preexisting_dirty": found["excluded"],
                **({"uncertain": found["uncertain"]} if found["uncertain"] else {}),
                **({"unread": found["unread"]} if found["unread"] else {}),
                "blockers": sorted(dict.fromkeys(blockers)),
                "uncommitted_paths": sorted({*uncommitted, *unread} - found["dirty"]),
                "uncommitted_state": "unknown" if blockers else "known",
                "head_advanced": bool(
                    current_head
                    and current_head != str(git.get("base_commit") or "")
                ),
            })
            if row["surface_type"] == "external_workspace":  # an admitted folder's work is its delivery, not a
                row.pop("uncommitted_paths"), row.pop("uncommitted_state")  # body candidate's uncommitted remainder
        else:
            prior = surface.get("known_path_fingerprints") or {}
            known = [str(path) for path in surface.get("known_paths") or [] if str(path or "")]
            current_known = path_fingerprints(_canonical_root(root_text), known, deadline)
            unread = {path: why for path, now in current_known.items()
                      if (why := now.get("unread") or (prior.get(path) or {}).get("unread"))}
            row.update({"candidates": sorted(path for path, now in current_known.items()
                                             if path not in unread and now != prior.get(path)),
                        "blockers": [UNREAD_BLOCKER] if unread else [], **({"unread": unread} if unread else {})})
        rows.append(row)
    evidence["terminal_candidate_snapshot"] = {
        "captured_at": utc_now_iso(),
        "baseline_hash": str(baseline.get("baseline_hash") or ""),
        "surfaces": rows,
    }
    status = str(current.get("status") or STATUS_RUNNING)
    written = write_task_result(
        results_drive_root,
        task_id,
        status,
        _field_projector=_with_saved_unread,
        mutation_evidence=evidence,
    )
    confirmed = written.get("mutation_evidence") if isinstance(written, dict) else None
    if (
        not isinstance(confirmed, dict)
        or str(confirmed.get("effect_state") or "") != "quiescent"
        or confirmed.get("terminal_candidate_snapshot")
        != evidence["terminal_candidate_snapshot"]
    ):
        raise RuntimeError("terminal mutation evidence was not durably confirmed")
    return dict(confirmed)


def try_reanchor_stale_baseline(
    results_drive_root: Any,
    task_id: str,
    repo_root: Any,
) -> bool:
    """Heal a stale baseline when HEAD moved past it harmlessly.

    A foreign fast-forward commit that touches NONE of the currently dirty
    paths cannot change what this task may attribute, so wedging every later
    ``commit_reviewed`` on ``baseline_stale`` would punish the task for someone
    else's unrelated work. Conditions are strict: the baseline commit must be
    an ancestor of HEAD and the committed interval must be disjoint from every
    currently dirty path; anything else keeps the fail-closed stale blocker.
    The re-anchor is auditable as a ``foreign_ff_reanchor`` epoch row.
    """
    root = _canonical_root(repo_root)
    result = load_task_result(results_drive_root, str(task_id or "")) or {}
    evidence = result.get("mutation_evidence")
    baseline = evidence.get("baseline") if isinstance(evidence, dict) else None
    if not isinstance(baseline, dict):
        return False
    git_row = next(
        (
            row.get("git")
            for row in baseline.get("surfaces") or []
            if isinstance(row, dict)
            and str(row.get("canonical_root") or "") == str(root)
            and isinstance(row.get("git"), dict)
        ),
        None,
    )
    if not isinstance(git_row, dict):
        return False
    base_commit = str(git_row.get("base_commit") or "")
    try:
        current_head = _run_git(root, "rev-parse", "HEAD").strip()
        if not base_commit or base_commit == current_head:
            return False
        ancestor_probe = work_domain.run(
            ["git", "merge-base", "--is-ancestor", base_commit, current_head],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
        if ancestor_probe.returncode != 0:
            return False
        interval = set(_git_committed_paths(root, base_commit, current_head))
        current_dirty = set(_git_status_paths(root))
    except Exception:
        return False
    if interval & current_dirty:
        return False
    try:
        advance_mutation_baseline(
            results_drive_root, task_id, root, reason="foreign_ff_reanchor",
        )
    except Exception:
        return False
    return True


def advance_mutation_baseline(
    results_drive_root: Any,
    task_id: str,
    repo_root: Any,
    *,
    reason: str = "attributed_commit",
    commit: str = "",
    attribution: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Open a new baseline epoch after the task's own attributed commit.

    The committed content is now part of HEAD, so a fresh capture re-marks the
    surviving foreign dirt as pre-existing and the next attributed staging
    window opens from the new commit instead of failing ``baseline_stale``.
    An unexplained HEAD move (no advance) still surfaces as a stale baseline.
    The epoch row keeps the whole replaced surface and, for a commit, its
    ``selection`` facts, so a gap disclosed at review stays in history.
    """
    root = _canonical_root(repo_root)
    current = load_task_result(results_drive_root, str(task_id or "")) or {}
    evidence = dict(current.get("mutation_evidence") or {})
    baseline = evidence.get("baseline")
    if not isinstance(baseline, dict):
        raise RuntimeError("cannot advance a missing mutation baseline")
    surfaces = [dict(row) for row in baseline.get("surfaces") or [] if isinstance(row, dict)]
    replaced: list[dict[str, Any]] = []
    for idx, row in enumerate(surfaces):
        if str(row.get("canonical_root") or "") != str(root) or not isinstance(row.get("git"), dict):
            continue
        # The new epoch inherits the INTERSECTION of the original pre-existing
        # dirty set with what is still dirty now. A blind re-capture would
        # re-mark the task's own not-yet-committed leftovers as foreign
        # pre-existing dirt and wedge their follow-up commit. What was unread at
        # the start stays so: a file that reads clean now says nothing about then.
        prior = row["git"].get("dirty_fingerprints") or {}
        never_read = {path: fact for path, fact in prior.items() if isinstance(fact, dict) and fact.get("unread")}
        deadline = _deadline(row)
        basis, changed, unread = _observe(root, deadline, _unread_rows(evidence, root, row["git"]))
        # A file clean at the start and silent now is in no fingerprint of the new epoch: its mark goes beside it.
        found = {path: fact for path, fact in unread.items() if path not in (row["git"].get("dirty_paths") or [])}
        if found:
            evidence["unread_paths"] = _joined_unread(evidence.get("unread_paths") or {}, {str(root): found})
        still_dirty = sorted({str(path) for path in row["git"].get("dirty_paths") or []} & {*changed, *unread} | {*never_read})
        fingerprints = git_path_fingerprints(root, still_dirty, deadline, {**unread, **never_read})
        new_row = dict(row)
        new_row["captured_at"] = utc_now_iso()
        new_row["git"] = {
            **basis,
            "dirty_paths": still_dirty,
            # A file that only now gives no answer keeps the content it had before.
            "dirty_fingerprints": {path: prior.get(path, fact) if fact.get("unread") else fact
                                   for path, fact in fingerprints.items()},
            **{key: row["git"][key] for key in ("dirty_overflow", "unlisted") if row["git"].get(key)},
            **({"predecessor_adoption": {
                **row["git"]["predecessor_adoption"],
                "paths": sorted(set(row["git"]["predecessor_adoption"].get("paths") or []) & set(still_dirty)),
            }} if row["git"].get("predecessor_adoption") else {}),
        }
        surfaces[idx] = new_row
        replaced.append(row)
    if not replaced:
        raise RuntimeError("no git baseline surface matches the committed root")
    epochs = [dict(r) for r in baseline.get("epochs") or [] if isinstance(r, dict)]
    epochs.append({"advanced_at": utc_now_iso(), "reason": str(reason or "attributed_commit"),
                   "previous": replaced,
                   **({"commit": str(commit)} if commit else {}),
                   **({"attribution": dict(attribution)} if attribution else {})})
    baseline = dict(baseline)
    baseline.update({"surfaces": surfaces, "epochs": epochs})
    baseline.pop("baseline_hash", None)
    baseline["baseline_hash"] = _stable_hash(baseline)
    evidence.update({
        "version": MUTATION_EVIDENCE_VERSION,
        "baseline": baseline,
        "effect_state": "observed_window",
    })
    # A terminal snapshot from the previous epoch must not linger as current.
    evidence.pop("terminal_candidate_snapshot", None)
    status = str(current.get("status") or STATUS_RUNNING)
    written = write_task_result(
        results_drive_root,
        task_id,
        status,
        _field_projector=_with_saved_unread,
        mutation_evidence=evidence,
    )
    confirmed = written.get("mutation_evidence") if isinstance(written, dict) else None
    if not isinstance(confirmed, dict) or confirmed.get("baseline") != baseline:
        raise RuntimeError("advanced mutation baseline was not durably confirmed")
    return dict(confirmed)


def baseline_expected(ctx: Any, repo: Any) -> bool:
    """Whether a missing baseline is a gap to name: a root in a Git folder of its own got one at its start, while a
    helper goes by its root's, and a conversation without a folder has none of the running body."""
    from ouroboros.task_results import resolve_ctx_lineage

    body = getattr(ctx, "system_repo_dir", None) or getattr(ctx, "repo_dir", None)
    return (bool(resolve_ctx_lineage(ctx).get("is_root_task")) and work_domain.lexists(pathlib.Path(str(repo)) / ".git")
            and work_domain.settle(str(repo)) != work_domain.settle(str(body)))


def unread_names(snapshot: Mapping[str, Any], task_id: str, limit: int = 20) -> str:
    """The files nobody could read, by name: whether they changed, and who changed them, stays unknown. Those left out
    are counted, with the reader of the record that names every one."""
    rows = [f"{path_for_prose(path)} ({why})" for path, why in (snapshot.get("unread") or {}).items()]
    more = (f" and {len(rows) - limit} more, named in this task's record under unread_paths, or under dirty_paths if already "
            f"changed at the start: get_task_result(task_id={task_id!r}, authority_fields=['mutation_evidence'])"
            if len(rows) > limit else "")
    return f"; unread, so claimed for nobody: {', '.join(rows[:limit])}{more}" if rows else ""


class _Read(threading.Event):
    """Set once nobody waits for these reads any more: as the sink of one it counts its bytes and then ends it."""
    got = 0

    def write(self, chunk: bytes) -> None:
        if self.is_set():
            raise TimeoutError("no answer in time")
        self.got += len(chunk)


# One live file of a result that was not read; its reader may have been silent or never asked.
NOT_READ_ITEM = {"size": 0, "sha256": "unreadable (not read in time)", "retained_gap": "it was not read to its end in time"}


class LiveReads:
    """The time in which a result reads its live files, their metadata too. Silence spends it, ``seconds`` together: an
    answer or bytes end a silence, which then cost nothing, and bytes earn time for the copy that reads them once more
    without a word. All reads end within six times ``seconds``. Half of both is kept for the last pass, and an earlier
    question gets half of what is left above that. On daemon threads: a read the system holds for good cannot be ended,
    only left."""

    def __init__(self, seconds: float = OBSERVE_SEC) -> None:
        self.left, self.most = seconds, 6 * seconds
        self.kept = self.left / 2, self.most / 2
        self.places: dict[pathlib.Path, dict[str, Any]] = {}

    def ask(self, question: Callable[[Any, _Read], Any], items: Iterable[Any], *, last: bool = False) -> dict[Any, Any]:
        """``question(item, read)`` by item, side by side in their order. An item without an answer in time, or never asked
        because others were silent, is missing; whoever still works on it sees ``read`` set. An exception is raised here."""
        todo, done, read, began = deque(dict.fromkeys(items)), {}, _Read(), time.monotonic()

        def work() -> None:
            while not read.is_set():
                try:
                    item = todo.popleft()
                except IndexError:
                    return
                try:
                    done[item] = question(item, read)
                except Exception as exc:
                    done[item] = exc

        share, most = (self.left, self.most) if last else ((self.left - self.kept[0]) / 2, (self.most - self.kept[1]) / 2)
        heard, threads, seen = began, [], ()
        while True:
            beside = min(_READS_AT_ONCE, len(todo))  # the first ones, and more whenever all have been silent for a while
            if seen != (seen := (len(done), read.got)):  # some answer or bytes came: those at work go on
                heard, beside = time.monotonic(), 0 if threads else beside
            if (wait := min(heard + share + read.got / _READ_BYTES_PER_SEC, began + most) - time.monotonic()) <= 0:
                break
            fresh = [threading.Thread(target=copy_context().run, args=(work,), daemon=True, name="result-read")
                     for _ in range(beside)]
            for thread in fresh:
                thread.start()
            threads = [thread for thread in (*threads, *fresh) if thread.is_alive()]
            if not threads:
                break
            threads[0].join(min(wait, max(share / 8, 0.05)))
        read.set()
        answers, now = dict(done), time.monotonic()
        self.left -= max(0.0, min(share, now - heard - read.got / _READ_BYTES_PER_SEC))
        self.most -= min(most, now - began)
        for answer in answers.values():
            if isinstance(answer, Exception):
                raise answer
        return answers

    def locate(self, paths: Iterable[pathlib.Path], spell: Callable[[Any], str],
               follow: Iterable[pathlib.Path] = ()) -> dict[pathlib.Path, dict[str, Any]]:
        """Where live files lie, as ``spell`` says it, and their sizes now: ``places``, each path asked once for the
        whole result. One without an answer stands there as not read, by its given spelling, and its caller touches it
        nowhere else; for those in ``follow`` the answer covers what a link there points at, which the caller resolves."""

        def place(path: pathlib.Path, _read: _Read) -> dict[str, Any]:
            key = str(path)
            try:
                key = spell(path)
                if path in follow:
                    path.resolve(strict=False)
                return {"path": key, "size": int(work_domain.lstat(pathlib.Path(key)).st_size)}
            except (OSError, ValueError, RuntimeError) as exc:
                gone = isinstance(exc, FileNotFoundError) and not getattr(exc, "process_not_started", False)
                return {"path": key, "size": 0, **({"sha256": "deleted"} if gone else {})}

        fresh = [path for path in paths if path not in self.places]
        answers = self.ask(place, fresh) if fresh else {}
        self.places.update({path: answers.get(path) or {**NOT_READ_ITEM, "path": str(path)} for path in fresh})
        return self.places

    def keep_unread(self, results_drive_root: Any, task_id: str, root: str, live: Mapping[str, str],
                    items: Iterable[Mapping[str, Any]], issues: list[str]) -> dict[str, dict[str, Any]]:
        """Those of ``live`` (the path of each name) whose metadata, bytes or copy did not come in time, recorded at once: a
        look at the folder reads only the beginning of a large file, so it may have credited one to the task, and a later
        one may find somebody else's bytes there. A folder, a file that changed meanwhile or a read error is an answer."""
        silent = {str(item["path"]) for item in (*items, *self.places.values())
                  if any(item.get(key) == NOT_READ_ITEM[key] for key in ("sha256", "retained_gap"))}
        late = {name: {"unread": "not read for the result"} for name, path in live.items() if path in silent}
        try:
            _save_unread(results_drive_root, task_id, root, late)
        except Exception as exc:
            names = ", ".join(map(path_for_prose, [*late][:20])) + (f" and {len(late) - 20} more" if len(late) > 20 else "")
            issues.append("files not read in time could not be recorded as such, so a later look may credit them to this "
                          f"task: {names} ({type(exc).__name__}: {exc})")
        return late


__all__ = [
    "LiveReads",
    "MUTATION_EVIDENCE_VERSION",
    "NOT_READ_ITEM",
    "advance_mutation_baseline",
    "attribution_task_id",
    "attributed_commit_paths",
    "attributed_git_candidates",
    "baseline_expected",
    "baseline_gap",
    "capture_mutation_baseline",
    "capture_root_baseline",
    "load_mutation_evidence_projection",
    "mutation_evidence_projection",
    "record_terminal_mutation_candidates",
    "resolve_attributed_git_paths",
    "try_reanchor_stale_baseline",
    "unread_names",
]
