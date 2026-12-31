"""Read-only external workspace preflight helpers, session environment facts and the
service directories a writable session's engine may grant besides its copy."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import pathlib
import platform
import shlex
import shutil
import stat
import subprocess
import sys
import uuid
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Tuple

from ouroboros import work_domain
from ouroboros.session_scratch import _owned_directory
from ouroboros.platform_layer import (
    IS_LINUX,
    IS_MACOS,
    IS_WINDOWS,
    bootstrap_process_path,
    node_runtime_health,
    resolve_bundled_node,
)
from ouroboros.utils import utc_now_iso

_CURATED_TOOLS = (
    "git", "python", "python3", "pip", "pip3", "pytest", "uv",
    "node",
    "npm",
    "npx",
    "pnpm",
    "yarn",
    "go",
)
_MACOS_PACKAGE_TOOLS = (
    "brew",
)
_LINUX_PACKAGE_TOOLS = (
    "apt-get",
    "apt",
    "dnf",
    "yum",
    "apk",
    "pacman",
)
_WINDOWS_PACKAGE_TOOLS = (
    "winget",
)
# The exec probe covers ONLY node (the incident class: `which` succeeds but the
# kernel SIGKILLs the binary on launch). npm/npx/pnpm/yarn follow node — they
# get no exec probes of their own; python/git/other tools are out of class.
# The probe timeout is SHORT so the bounded admission path (8s wall-clock cap in
# workspace_admission.bounded_workspace_preflight) stays safe; verdicts are
# memoized in the platform layer.
_NODE_PROBE_TIMEOUT_SEC = 3.0
_NODE_DEPENDENT_TOOLS = ("npm", "npx", "pnpm", "yarn")
_MANIFEST_TYPES = {
    "package.json": "node",
    "pyproject.toml": "python",
    "setup.py": "python",
    "setup.cfg": "python",
    "requirements.txt": "python",
    "requirements-runtime.lock": "manifest",
    "uv.lock": "manifest",
    "tox.ini": "python",
    "go.mod": "go",
    "Cargo.toml": "rust",
    "Makefile": "make",
}


def collect_workspace_preflight(workspace_root: pathlib.Path, report: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Collect a compact, read-only snapshot of a target workspace. ``report``, the caller's own dict, holds each part as it
    is measured, the starting commit first: a caller that stops waiting or meets a failure keeps what was read."""

    report = {} if report is None else report
    added_dirs = bootstrap_process_path()
    root = work_domain.settle(workspace_root)
    head, head_state = git_head_basis(root)
    report.update(schema_version=1, created_at=utc_now_iso(), workspace_root=str(root),
                  git={"head": head, "head_state": head_state}, path_bootstrap={"added_dirs": added_dirs})
    branch = _git_stdout(root, ["git", "rev-parse", "--abbrev-ref", "HEAD"], timeout=5) or ""
    report["git"] = {**report["git"], "branch": branch.strip()}
    report["manifests"] = manifests = _collect_manifests(root)
    inferred_tools = sorted(set(_infer_tools_from_manifests(manifests)))
    probe_tools = sorted(set(_platform_curated_tools()).union(inferred_tools))
    report["tools"] = _probe_tools(probe_tools)
    report["git"] = {**report["git"], **_git_status(root)}
    return report


def summarize_workspace_preflight(preflight: Dict[str, Any]) -> Dict[str, Any]:
    """Return the task-metadata/prompt-safe preflight summary. A part nobody measured is None or absent, never empty."""

    git = preflight.get("git") if isinstance(preflight.get("git"), dict) else {}
    manifests = preflight.get("manifests") if isinstance(preflight.get("manifests"), list) else []
    tools = preflight.get("tools") if isinstance(preflight.get("tools"), dict) else {}
    available = sorted(k for k, v in tools.items() if isinstance(v, dict) and v.get("available"))
    broken_names = sorted(
        k for k, v in tools.items()
        if isinstance(v, dict)
        and not v.get("available")
        and v.get("status") in ("found_but_broken", "interpreter_broken")
    )
    missing = sorted(
        k for k, v in tools.items()
        if isinstance(v, dict) and not v.get("available") and k not in set(broken_names)
    )
    broken: List[Dict[str, str]] = []
    for name in broken_names:
        entry = tools[name]
        reason = str(entry.get("probe_reason") or entry.get("reason") or entry.get("status") or "broken")
        if entry.get("bundled_fallback"):
            reason += "; bundled fallback available"
        broken.append({"tool": name, "reason": reason})
    manifest_summary = []
    for item in manifests[:20]:
        if not isinstance(item, dict):
            continue
        manifest_summary.append({
            "path": item.get("path", ""),
            "type": item.get("type", ""),
            "scripts": list(item.get("scripts", []) or [])[:20],
        })
    return {
        "schema_version": 1,
        "workspace_root": str(preflight.get("workspace_root") or ""),
        "git": {
            "head": str(git.get("head") or ""),
            "head_state": str(git.get("head_state") or ("known" if git.get("head") else "unknown")),
            "branch": str(git.get("branch") or ""),
            "dirty": git.get("dirty"),
            "status_count": git.get("status_count"),
        },
        **({"manifests": manifest_summary} if "manifests" in preflight else {}),
        **({"tools": {
            "available": available,
            "missing": missing,
            # Present only when a which-found tool failed its exec probe (or
            # follows a broken interpreter) — the healthy-path summary stays
            # byte-identical.
            **({"broken": broken} if broken else {}),
        }} if "tools" in preflight else {}),
        **({"error": preflight["error"]} if preflight.get("error") else {}),
    }


def render_workspace_preflight_summary(summary: Dict[str, Any]) -> str:
    """Render a stable short block for the headless task prompt."""

    git = summary.get("git") if isinstance(summary.get("git"), dict) else {}
    tools = summary.get("tools") if isinstance(summary.get("tools"), dict) else {}
    manifests = summary.get("manifests") if isinstance(summary.get("manifests"), list) else []

    def listed(names: Any, part: str) -> str:  # an empty list says "none" only where somebody looked
        return ", ".join(names or []) or ("<none detected>" if part in summary else "<unknown>")

    lines = [
        "workspace_preflight:",
        f"- git_head: {git.get('head') or '<unknown>'}",
        f"- git_branch: {git.get('branch') or '<unknown>'}",
        "- git_dirty: " + ("<unknown>" if git.get("dirty") is None else f"{git['dirty']} ({git.get('status_count')} status entries)"),
        "- manifests: " + listed([str(item.get("path") or "") for item in manifests if isinstance(item, dict)], "manifests"),
        # "on PATH" is what shutil.which actually measured; "available" over-
        # claimed executability (a broken binary on PATH counted as available).
        # The structured summary keys stay unchanged — they ride durable
        # task metadata and old rows must keep replaying.
        "- tools_on_path: " + listed(tools.get("available"), "tools"),
        "- tools_missing_from_path: " + listed(tools.get("missing"), "tools"),
    ]
    broken = [item for item in (tools.get("broken") or []) if isinstance(item, dict)]
    if broken:
        # Which-found but execution-probe-dead tools: NOT available, and the
        # reason (plus a bundled-node fallback fact, when one exists) is what
        # keeps the agent from treating the miss as a syntax/config problem.
        lines.append(
            "- broken_tools: "
            + ", ".join(
                f"{item.get('tool') or '<tool>'} ({item.get('reason') or 'broken'})"
                for item in broken
            )
        )
    if summary.get("error"):
        lines.append(f"- preflight_error: {summary.get('error')}")
    return "\n".join(lines)


# The body documents its dependency-only bootstrap once, in this DEVELOPMENT section;
# session facts point at it inside the candidate and never restate its commands.
_BODY_BOOTSTRAP_SECTION = "Safe local verification and dirty browser candidates"
_SESSION_TOOLS = ("uv", "git", "python3", "node", "npm")
# The Ouroboros-owned download cache that session bootstraps share (owner choice A, quiz 44dd72,
# 2026-10-21: one shared cache, never a personal cache, a shared environment or a toolchain
# location, and no bespoke cleaner). Each package manager locks it, and it is pruned only when
# someone runs that manager's own prune explicitly; the host only names it.
PACKAGE_DOWNLOADS_DIRNAME = "package-downloads"
_CACHE_VARIABLES = (("uv", "UV_CACHE_DIR"), ("pip", "PIP_CACHE_DIR"), ("npm", "npm_config_cache"))
_LISTED_DEPENDENCY_FILES = 16
# Where a root-started Git copy may build an environment (#2642); its evidence folder consults no ignore rule.
SNAPSHOT_ENVIRONMENT_NOTE = ("either outside every Git working tree or inside this copy as new files Git ignores "
                             "here, never in its evidence folder: generated build/dependency output is not "
                             "automatically excluded from the capture; Git ignore rules keep new untracked files out, "
                             "and tracking overrides them")
ENVIRONMENT_FACTS_HEADING = (
    "\n\nPROJECT ENVIRONMENT (host facts observed when this session started; nothing was installed for it)\n")


def package_downloads_root(data_root: Any) -> pathlib.Path:
    """The shared package download cache under the canonical data root (PERSISTENCE)."""
    return pathlib.Path(data_root) / PACKAGE_DOWNLOADS_DIRNAME


# The starting task's drive holds ownership records, never the physical scratch: nesting
# safe_test beneath that long path breaks AF_UNIX consumers on macOS (PERSISTENCE).
SESSION_SCRATCH_DIRNAME = "session_scratch_owners"
# The typed limitations of a preparation that FAILED, with what each left its run without: at full access the scratch
# alone (no grant was ever due), at workspace_write every folder its engine would have been granted.
SCRATCH_UNAVAILABLE, SERVICE_DIRECTORIES_UNAVAILABLE = "scratch_unavailable", "service_directories_unavailable"
PREPARATION_FAILURES = {SCRATCH_UNAVAILABLE: "a dedicated scratch directory",
                        SERVICE_DIRECTORIES_UNAVAILABLE: ("the dedicated scratch directory and download-cache folders "
                                                          "its engine would have been granted")}
# Under the canonical root, ``<task_id>/<key>.json`` names each record's folder while its task may still
# reuse the scratch; the copy-retirement pass releases it once that task is over (``release_finished_scratch``).
OPEN_SCRATCH_DIR = pathlib.Path("state") / "session_scratch"
# A reviewer seat's record key (``review_session_preparation.seat_service_directories``): held by the
# seat's copy, not by its task (``session_scratch.seat_hold``).
SEAT_SCRATCH_KEY_PREFIX = "seat-"


class ServiceDirectories(NamedTuple):
    """What ONE writable session start may write outside its copy, as its engine negotiated (#1775).

    ``roots`` (the scratch, then the download cache's uv/pip/npm folders) ride the start request
    as ``execution.auxiliaryWritableRoots``, and ``scratch`` is the place its instructions name:
    at full access the host still owns and names one, but ``roots`` stays empty, since full
    access needs no grant; ``limitation`` says, typed, why a writable session got none. All
    empty: nothing to make (read-only, or a ``workspace_write`` ``tool_policy`` route, whose
    on-demand behavior needs no engine grant)."""

    roots: Tuple[str, ...] = ()
    scratch: str = ""
    limitation: str = ""


def preparation_failure(limitation: Any) -> str:
    """The bare code of a preparation that FAILED, from a typed limitation (its detail may name paths) or from a
    recorded code; "" for a limitation that left nothing due, and for anything else."""
    code = limitation.partition(":")[0] if isinstance(limitation, str) else ""
    return code if code in PREPARATION_FAILURES else ""


def _route_row(gateway: Any, route_id: str, capabilities: Any = None) -> Dict[str, Any]:
    """The route's row in this admission, empty when unavailable."""
    try:
        rows = (gateway.agent_capabilities() if capabilities is None else capabilities).get("harnesses")
    except Exception:
        return {}
    if not isinstance(rows, list):
        return {}
    return next((item for item in rows if isinstance(item, dict) and item.get("id") == route_id), {})


def route_grants_auxiliary_roots(row: Dict[str, Any]) -> bool:
    """The catalog bit ``accessControl.auxiliaryWritableRoots``, never a guess from the route's name,
    model, write mechanism or environment: an engine that predates the row negotiates nothing."""
    control = row.get("accessControl")
    return isinstance(control, dict) and control.get("auxiliaryWritableRoots") is True


def _session_scratch(owner: pathlib.Path, execution: pathlib.Path, private: bool = False) -> pathlib.Path:
    """One short workspace; its container's record stays in the ungranted task drive until its task is
    over (``release_finished_scratch``) or the drive retires, whichever comes first.

    A same-task/key start reuses it. Literal retries never call this function. Allocation is
    serialized using the existing file lock; no process owns an in-memory cleanup obligation.
    """
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
    from ouroboros.session_scratch_allocation import prepare_session_scratch

    lock = owner / "prepare.lock"
    fd = acquire_exclusive_file_lock(lock, timeout_sec=5, stale_sec=120, owner_aware_stale=True)
    if fd is None:
        raise OSError(f"session scratch preparation is busy: {owner}")
    try:
        return prepare_session_scratch(owner / "scratch.json", execution, private)
    finally:
        release_exclusive_file_lock(lock, fd)


def _note_open_scratch(data_root: Any, task_id: str, key: str, owner: pathlib.Path) -> None:
    """Name ``owner`` under its task in the canonical root (``OPEN_SCRATCH_DIR``). Best-effort: a
    missing note only leaves the scratch to its drive's retirement, as before it existed."""
    from ouroboros.utils import atomic_write_json

    if not str(data_root or "").strip():
        return
    note = pathlib.Path(data_root) / OPEN_SCRATCH_DIR / task_id / f"{key}.json"
    try:
        if not note.is_file():
            note.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(note, {"schema_version": 1, "owner": str(owner)})
    except OSError:
        logging.getLogger(__name__).warning("Open session scratch note not written: %s", note, exc_info=True)


_RELEASE_MARK = "+scratch-"  # '+' is in no task id: a released record's entry is never a moved drive's


def _plain_directory(path: pathlib.Path) -> bool:
    """A real directory, never a link or a Windows junction (a reparse point, as ``force_remove`` judges it)."""
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and not getattr(info, "st_file_attributes", 0) & 0x400


def review_scratch_held(data_root: Any, drive: pathlib.Path) -> bool:
    """Whether a legacy seat-keyed record under DRIVE still serves a checking copy.

    New seats keep their record beside the seat; this read covers the task-drive records
    written before that handoff, including nested headless layouts.
    """
    from ouroboros.review_checking_prune import seat_scratch_released
    from ouroboros.session_scratch import _nested_drives, owner_records

    for holder in (pathlib.Path(drive), *_nested_drives(pathlib.Path(drive))):
        try:
            owners = owner_records(holder)
            for owner in owners:
                if owner.name.startswith(SEAT_SCRATCH_KEY_PREFIX) and not seat_scratch_released(data_root, owner.name):
                    return True
        except OSError:
            return True  # an unreadable ownership layout cannot prove the drive free
    return False


def restore_seat_scratch_notes(data_root: Any, *, stop: Any = None) -> None:
    """Recover older unnoted task-drive seat records on the existing startup views pass."""
    from ouroboros.task_results import validate_task_id

    root = pathlib.Path(data_root)
    seats = root / "state" / "review_checkouts" / "seats"
    for home in sorted(seats.iterdir()) if _plain_directory(seats) else ():
        if stop is not None and stop():
            break
        try:
            if not _plain_directory(home):
                continue
            marker = json.loads((home / "checking.json").read_text(encoding="utf-8"))
            if not isinstance(marker, dict):
                continue
            task = validate_task_id(str(marker.get("task_id") or ""))
            key = f"seat-{home.name}"
            owner = root / "task_drives" / task / SESSION_SCRATCH_DIRNAME / key
            if _plain_directory(owner) and (owner / "scratch.json").is_file():
                _note_open_scratch(root, task, key, owner)
        except (OSError, ValueError, TypeError):
            continue  # no readable producer record: never infer a release


def _publish_released(root: pathlib.Path, staged: pathlib.Path) -> None:
    """Rename a staged release entry into the custody trash whole: its remover never meets it half-made."""
    from ouroboros.task_custody import _TRASH_DIR

    (root / _TRASH_DIR).mkdir(parents=True, exist_ok=True)
    os.replace(staged, root / _TRASH_DIR / staged.name)


HANDOFF_RECORD = "handoff.json"


def handoff_owner_unproven(record: pathlib.Path, task: str) -> bool:
    """A direct handoff needs its stage's binding; a moved drive retains its layout proof."""
    from ouroboros.session_scratch import _scratch_record

    holder = record.parents[2]
    entry = holder.parent if holder.name == "data" else holder
    if _RELEASE_MARK not in entry.name:
        return False
    with contextlib.suppress(OSError, ValueError):
        return _scratch_record(record.with_name(HANDOFF_RECORD)) != {"task_id": task}
    return True


def _retire_record(root: pathlib.Path, task_id: str, owner: pathlib.Path, *, handoff: List[pathlib.Path] | None = None) -> bool:
    """Hand OWNER's record to the custody trash, then drop OWNER; False when no folder was there. The
    record file itself moves through the drive, private staging (published by the next pass after an
    interruption), then trash, byte for byte. Stage its source task's binding beside it before moving it.
    A child's Keep still counts an unaccepted handoff. Callers serialize relocation with that child's
    custody lock. ``handoff``, if supplied, gives an isolated caller the entry containing the moved record:
    staging after the move, trash after publication. Binding and move failures leave it with OWNER."""
    from ouroboros.force_remove import force_rmtree
    from ouroboros.session_scratch import has_record
    from ouroboros.task_custody import _STAGING_DIR, _TRASH_DIR
    from ouroboros.utils import atomic_write_json, fsync_folder

    if not _plain_directory(owner):
        return False
    if has_record(owner):  # else an uncompleted preparation: nothing to release
        record = owner / "scratch.json"
        staged = root / _STAGING_DIR / f"{task_id}{_RELEASE_MARK}{uuid.uuid4().hex[:12]}"
        target = staged / SESSION_SCRATCH_DIRNAME / owner.name
        target.mkdir(parents=True)
        try:
            if not owner.name.startswith(SEAT_SCRATCH_KEY_PREFIX):
                atomic_write_json(target / HANDOFF_RECORD, {"task_id": task_id}, fsync=True)
                fsync_folder(target)
            os.replace(record, target / "scratch.json")
        except OSError:
            force_rmtree(staged)  # it holds no record yet
            raise
        if handoff is not None:
            handoff[:] = [staged]
        _publish_released(root, staged)
        if handoff is not None:
            handoff[:] = [root / _TRASH_DIR / staged.name]
    force_rmtree(owner)  # only its preparation lock is left; a survivor names no scratch
    return True


def release_finished_scratch(data_root: Any, live: Any, *, stop: Any = None) -> Dict[str, Any]:
    """Hand the session scratch of every task proven over to the custody trash (#2586).

    A same-task start reuses its scratch while the task lives (``_session_scratch``), so the scratch
    waits for its task, not for its drive's retention term: terminal, not live by the supervisor's
    probe ``live``, no lineage process (``subagent_worktrees._task_proven_over``), no delegated run
    or pending start still open (``session_scratch.task_hold``), no recorded parent line still waiting on its current result
    (``session_scratch.parent_hold``) and not kept by the owner (``owner_keep.gate``, the recorded facts
    read again inside). A seat-keyed record (``SEAT_SCRATCH_KEY_PREFIX``, written into a task drive
    before seats held their own records, the Skills-page and marketplace pseudo task ids included) is
    judged by its seat instead (``session_scratch.seat_hold``): it goes once the seat's copy is gone,
    whatever the task is doing (#2706, #2707). Each noted record goes to ``state/custody_trash``
    (``_retire_record``), whose remover deletes the scratch in the maintenance child, off the serving
    process (``session_scratch.release_session_scratch``). A note whose record already retired with its
    drive, or that names no record of its task, is dropped; every record kept is reported as a typed
    hold with its reason and since when (``holds``: ``session_scratch.task_hold`` and ``parent_hold`` words,
    ``seat_open``, ``owner_keep``, ``busy``, ``task_not_terminal``, ``kept_service_capture_owed``: a kept
    service's declared outputs in this scratch still owe their capture, read once for the pass); a busy
    custody lock or a failed step keeps it for the next pass. Links and junctions are never followed. A stopped pass reports ``partial`` or ``rested``."""
    from ouroboros.body_candidate import _recorded_terminal
    from ouroboros.owner_keep import gate
    from ouroboros.payload_release import recover
    from ouroboros.session_scratch import (
        aggregate_holds,
        child_parent,
        entry_task_id,
        parent_hold,
        scratch_capture_owed,
        seat_hold,
        task_hold,
    )
    from ouroboros.task_custody import _STAGING_DIR, task_custody_lock
    from ouroboros.task_reads import TaskReads
    from ouroboros.task_results import validate_task_id
    from ouroboros.tools.kept_service_outputs import owed_declarations

    root = pathlib.Path(data_root)
    report: Dict[str, Any] = {"released": [], "holds": [], "errors": list(recover(root)["errors"])}  # an owner's release a stop interrupted: recorded, then published
    held: List[Tuple[str, str, Any]] = []
    reads, members = TaskReads(root), {}
    owed = owed_declarations(root)
    with contextlib.suppress(OSError):  # what a stopped pass left (one at a time: its latch); an entry another mover still stages goes too, and that mover reports it
        for staged in sorted((root / _STAGING_DIR).glob(f"*{_RELEASE_MARK}*")):
            try:
                task = entry_task_id(staged.name)
                lock = task_custody_lock(root, task, timeout_sec=0) if child_parent(root, task) else contextlib.nullcontext(True)
                with lock as locked:
                    if locked:
                        _publish_released(root, staged)
            except Exception as exc:
                report["errors"].append(f"{staged}: {type(exc).__name__}: {exc}")
    try:
        folders = [] if (root / OPEN_SCRATCH_DIR).is_symlink() else sorted((root / OPEN_SCRATCH_DIR).iterdir())
    except (FileNotFoundError, NotADirectoryError):
        return report
    base = root.resolve()

    def since(note: pathlib.Path) -> Any:
        with contextlib.suppress(OSError):
            return note.lstat().st_mtime
        return None

    for folder in folders:
        if stop is not None and stop():  # between tasks: the rest is still held, so the row's holds stand (``record_pass``)
            return {**report, "holds": aggregate_holds(held), **({"partial": True} if report["released"] or report["errors"] else {"rested": True})}
        task_id = folder.name
        try:
            validate_task_id(task_id)
        except ValueError:
            continue  # no note of a task: nothing in it is read
        if not _plain_directory(folder):
            continue
        notes = [note for note in sorted(folder.glob("*.json")) if not note.is_symlink() and note.is_file()]
        seats = {note for note in notes if note.stem.startswith(SEAT_SCRATCH_KEY_PREFIX)}
        # The task's proof, then its parent line's (``parent_hold``), read once and outside the keep gate.
        hold = (task_hold(root, task_id, live) or parent_hold(
            root, task_id, live, reads=reads, members=members)) if len(seats) < len(notes) else ""
        with gate(root, task_id, timeout_sec=0) as kept:
            for note in notes:
                try:
                    owner = pathlib.Path(str(json.loads(note.read_text(encoding="utf-8"))["owner"]))
                    if (owner.name != note.stem or owner.parent.name != SESSION_SCRATCH_DIRNAME
                            or owner.parent.parent.name != task_id or base not in owner.parents
                            or owner.resolve() != owner):
                        raise ValueError(f"names no scratch record of {task_id}: {owner}")
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    report["errors"].append(f"{note}: {type(exc).__name__}: {exc}")
                    with contextlib.suppress(OSError):
                        note.unlink()  # its record, if any, still retires with its drive
                    continue
                why = seat_hold(root, note.stem) if note in seats else hold
                if not why and kept:
                    why = kept
                if not why and note not in seats and not _recorded_terminal(task_id, root):
                    why = "task_not_terminal"  # continued since it was proven over, read again under the lock
                if not why:
                    why = scratch_capture_owed(owner, owed)
                if why:
                    if os.path.lexists(owner / "scratch.json"):
                        held.append((why, str(owner), since(note)))
                    continue
                try:
                    if _retire_record(root, task_id, owner):
                        report["released"].append(str(owner))
                    note.unlink()
                except OSError as exc:
                    report["errors"].append(f"{owner}: {type(exc).__name__}: {exc}")
            with contextlib.suppress(OSError):
                folder.rmdir()  # empty once every note went
    report["holds"] = aggregate_holds(held)
    return report


def session_service_directories(gateway: Any, route_id: str, *, access: str, mode: str, data_root: Any,
                                drive_root: Any, task_id: str, key: str, execution_root: Any,
                                holder: Any = None, private: bool = False, capabilities: Any = None) -> ServiceDirectories:
    """The directories one writable session may write besides its copy, made and named once (#1775).

    An Agent start gets a short physical scratch under ``session_scratch_parent()`` (macOS and
    Linux ``/var/tmp``, which the OS may still age: its holder's release is the one remover), recorded
    under ``task_drives/<task_id>/session_scratch_owners/<key>`` in the starting task's own
    drive, when it is ``workspace_write`` on a route that negotiates auxiliary writable roots, or
    ``full``. Only the former is granted it, with the shared download cache's ``uv``/``pip``/``npm``
    folders: these exact directories, never the temp parent or ownership records. Full access
    reaches the scratch already, so no catalog is read and nothing is sent: the host only owns and
    names it. ``private`` (a full in-place run) puts a NEW scratch in one ``<home>/.obs-<id>`` child
    when the home qualifies (``test_environment.private_scratch_problem``), else under the shared parent. No install,
    no links, and no Git ancestor. The engine never creates, captures or
    deletes them; the instructions declare the scratch disposable before use
    (``DISPOSABLE_SCRATCH``); the record is noted under its task (``OPEN_SCRATCH_DIR``), the copy-retirement
    pass retires it once that task is over (``release_finished_scratch``), or its drive's settlement
    does, unless its producer retained it; the cache stays (PERSISTENCE). ``holder`` names another
    owner of the scratch than the task: a reviewer seat's home, whose copy the scratch serves, so the
    record lives there (``<holder>/session_scratch_owners/<key>``), is handed to the custody trash
    when that copy is released (``session_scratch.release_seat_scratch``) and is noted under no
    task, which therefore holds nothing for it (#2706, #2707). A route without that capability
    prepares nothing, and a folder that cannot be made grants nothing either: both are a typed
    ``limitation`` and the start goes on without the field. A retry replays its recorded request and never comes here.
    """
    if mode != "agent" or access not in ("workspace_write", "full"):
        return ServiceDirectories()
    granted = access == "workspace_write"
    row = _route_row(gateway, route_id, capabilities) if granted else {}
    if row.get("writeMechanism") == "tool_policy":  # relevance read from confinement, never support
        return ServiceDirectories()
    if granted and not route_grants_auxiliary_roots(row):
        return ServiceDirectories(limitation="auxiliary_roots_unsupported: this route's engine negotiates no "
                                             "writable directory outside the copy")
    try:
        from ouroboros.session_scratch import work_download_caches
        from ouroboros.task_results import validate_task_id

        execution = work_domain.settle(execution_root)
        task_id = validate_task_id(task_id)
        owner = (_owned_directory(holder, (SESSION_SCRATCH_DIRNAME, key), execution) if holder is not None
                 else _owned_directory(drive_root, ("task_drives", task_id, SESSION_SCRATCH_DIRNAME, key), execution))
        caches = ((work_download_caches(execution) if granted else []) if work_domain.managed() else
                  [_owned_directory(data_root, (PACKAGE_DOWNLOADS_DIRNAME, name), execution)
                   for name, _variable in (_CACHE_VARIABLES if granted else ())])
        scratch = _session_scratch(owner, execution, private)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return ServiceDirectories(limitation=f"{SERVICE_DIRECTORIES_UNAVAILABLE if granted else SCRATCH_UNAVAILABLE}: "
                                             f"{type(exc).__name__}: {exc}")
    if holder is None:
        _note_open_scratch(data_root, task_id, key, owner)
    return ServiceDirectories(roots=tuple(str(path) for path in (scratch, *caches)) if granted else (),
                              scratch=str(scratch))


def _dependency_files(root: pathlib.Path) -> List[Tuple[str, str]]:
    """``(relative path, sha256)`` of the copy's own manifests and locks, top level and one folder down."""
    from ouroboros.workspace_patch_rules import _ANY_SEGMENT_EXCLUDE_DIRS, _LOCKFILE_MANIFESTS

    names = sorted(set(_MANIFEST_TYPES) | set(_LOCKFILE_MANIFESTS) | set(_LOCKFILE_MANIFESTS.values()))
    try:
        folders = [root, *sorted(path for path in root.iterdir() if path.is_dir() and not path.is_symlink()
                                 and not path.name.startswith(".") and path.name not in _ANY_SEGMENT_EXCLUDE_DIRS)]
    except OSError:
        folders = [root]
    found = []
    for folder in folders:
        for name in names:
            path = folder / name
            if path.is_file() and not path.is_symlink():
                try:
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                except OSError as exc:
                    digest = f"unreadable ({type(exc).__name__})"
                found.append((path.relative_to(root).as_posix(), digest))
    return found


def _body_bootstrap_reference(body_root: pathlib.Path) -> str:
    """Where the candidate body documents its bootstrap, by physical path, lines and digest."""
    from ouroboros.reference_books import load_reference_book

    try:
        book = load_reference_book(body_root, "development")
    except (OSError, ValueError) as exc:
        return (f"the body's DEVELOPMENT book could not be read in this copy ({type(exc).__name__}: {exc}); "
                "report that gap rather than guess commands")
    for source in book.chapters or (book.entrypoint,):
        for heading in source.headings:
            if heading.title == _BODY_BOOTSTRAP_SECTION:
                return (f'the dependency-only setup this candidate documents, "{heading.title}" in '
                        f"{body_root / source.source_path} lines {heading.section.start_line}-"
                        f"{heading.section.end_line} (sha256 {source.sha256})")
    return (f'this copy\'s DEVELOPMENT book has no "{_BODY_BOOTSTRAP_SECTION}" section; report that gap '
            "rather than guess commands")


def _host_tools() -> str:
    """What THIS process's PATH resolves, through the preflight's own probe (node exec-probed)."""
    tools = _probe_tools(_SESSION_TOOLS)
    parts = []
    for name in _SESSION_TOOLS:
        entry = tools.get(name) or {}
        if entry.get("available"):
            parts.append(f"{name} {entry['path']}")
        elif entry.get("path"):
            reason = entry.get("probe_reason") or entry.get("reason") or entry.get("status") or "broken"
            parts.append(f"{name} {entry['path']} (not runnable: {reason})")
        else:
            parts.append(f"{name} not found")
    bundled = (tools.get("node") or {}).get("bundled_fallback")
    if bundled:
        parts.append(f"bundled node {bundled}")
    parts.append(f"host interpreter {sys.executable} (Python {platform.python_version()})")
    return ", ".join(parts)


def session_environment_facts(copy_root: Any, *, data_root: Any, body: bool = False,
                              environment_note: str = SNAPSHOT_ENVIRONMENT_NOTE, write_root: Any = None,
                              service: ServiceDirectories = ServiceDirectories(), remote: bool = False) -> str:
    """The PROJECT ENVIRONMENT facts of one writable session's private copy (#1775).

    Facts, never commands or an install (owner 3B): the copy's own dependency files by
    digest, whether an environment already exists there, the body's documented bootstrap
    and verification launcher by reference (a project without one is a named gap), the
    download cache and the host process's PATH tools. A session whose ``write_root`` is a
    folder below the copy's root still reads the root's dependency files, but keeps its
    environment outside every Git working tree. ``service`` is what the host made for it
    outside the copy (``session_service_facts``). A fact that cannot be gathered is a
    named gap, never a reason the session does not start.
    """
    try:
        return _environment_facts(pathlib.Path(copy_root), data_root, body, environment_note,
                                  pathlib.Path(write_root if write_root is not None else copy_root), service, remote=remote)
    except Exception as exc:  # e.g. an unreadable folder in the copy
        logging.getLogger(__name__).warning("Session environment facts unavailable", exc_info=True)
        return (f"\n\nPROJECT ENVIRONMENT facts unavailable ({type(exc).__name__}: {exc}); nothing was "
                "installed for this session: read the copy's own files and report that gap rather than guess."
                + ("\n" + session_service_facts(service, data_root, remote=remote).rstrip("\n")
                   if service.scratch or service.limitation else ""))


def _environment_facts(root: pathlib.Path, data_root: Any, body: bool, environment_note: str,
                       start: pathlib.Path, service: ServiceDirectories, *, remote: bool = False) -> str:
    from ouroboros.delegate_start_instructions import EVIDENCE_DIRNAME, scratch_fact

    if start.resolve() != root.resolve():  # started in a folder of its copy, it may write only there
        environment_note = ("outside every Git working tree, as disposable process state "
                            "(follow this run's execution binding for temporary files), "
                            f"since this session writes only in {start}, a folder of the copy")
    files = _dependency_files(root)
    shown = "; ".join(f"{path} {digest}" for path, digest in files[:_LISTED_DEPENDENCY_FILES])
    more = f"; +{len(files) - _LISTED_DEPENDENCY_FILES} more" if len(files) > _LISTED_DEPENDENCY_FILES else ""
    folders = sorted({str(pathlib.PurePosixPath(path).parent) for path, _digest in files} | {"."})
    existing = [str(root / folder / name) for folder in folders for name in (".venv", "node_modules")
                if (root / folder / name).is_dir()]
    state = (f"present: {', '.join(existing)} (made earlier in this copy, not verified against those files)"
             if existing else "none")
    recipe = (_body_bootstrap_reference(root) if body else
              "none known to the host for this project: use its own documentation, and report a gap "
              "rather than guess commands")
    launcher = (f"- Verification launcher: this copy's own {root / 'scripts' / 'safe_test.py'} "
                f"({scratch_fact(launcher=True, granted=service.scratch, remote=remote)}); its --evidence-dir for evidence the "
                f"host retains is {start / EVIDENCE_DIRNAME}.\n") if body else ""
    return (
        ENVIRONMENT_FACTS_HEADING +
        f"- Dependency files in {root} (sha256): {shown + more if files else 'none at its top level or one folder down'}.\n"
        f"- Environment in this copy: {state}. Build one only when a check needs it, from this copy's own "
        f"files and {environment_note}; never from or into another checkout's environment; then give the "
        "verification command its absolute interpreter.\n"
        f"- Bootstrap recipe: {recipe}.\n" + launcher + session_service_facts(service, data_root, remote=remote) +
        "- Tools on the host process's PATH at start (your session's PATH may differ; check before relying "
        f"on one): {_host_tools()}."
    )


def session_service_facts(service: ServiceDirectories, data_root: Any, *, remote: bool = False) -> str:
    """What a writable session may write outside its copy: its engine's grant, the scratch the host owns at
    full access, or the typed limitation, then the download cache this run reaches. A failed preparation is said
    of the host, never of the engine, and names no second place: the run's instructions hold that rule. On a
    ``remote`` engine each named folder is this run's own on that host, so none is called shared or durable."""
    from ouroboros.delegate_start_instructions import DISPOSABLE_SCRATCH
    from ouroboros.deployment_policy import DeploymentPolicyError

    cache, failed = package_downloads_root(data_root), preparation_failure(service.limitation)
    caches = service.roots[1:] if service.roots else [str(cache / name) for name, _variable in _CACHE_VARIABLES]
    assigned = ", ".join(f"{variable}={path}" for (_name, variable), path in zip(_CACHE_VARIABLES, caches)) + (
        "" if sys.platform == "darwin" else "; with it set UV_LINK_MODE=copy so no installed file is shared")
    held = (f"the scratch {service.scratch} for disposable process state (test temporaries, package-manager "
            f"temporaries through TMPDIR, build output and tool caches, a folder session's environment), "
            + ("this run's own folder on the engine's host, removed with its host folder and never captured."
               if remote else f"{DISPOSABLE_SCRATCH}."))
    grant = (f"- Writes your engine grants this run outside this copy (execution.auxiliaryWritableRoots): {held}\n"
             if service.roots else
             "- Outside this copy the host made this run's own scratch; no engine grant is sent, since full "
             f"access already reaches it: {held}\n" if service.scratch else
             f"- Outside this copy: no disposable scratch could be made for this run ({service.limitation}): follow "
             "your instructions for temporary files, and report that gap.\n" if failed == SCRATCH_UNAVAILABLE else
             "- Writes outside this copy: " + ("the host could not prepare the folders to grant this run" if failed else
                                               "your engine grants this run none") + f" ({service.limitation}); if your "
             "harness refuses one a check needs, report that limitation rather than widen access or work around it.\n"
             if service.limitation else "")
    absent = "keep any tool caches in disposable scratch outside every Git working tree.\n"
    if remote:  # what a remote host holds for this run lives and goes with the run (HOST PATH MAP places it)
        return grant + ("- Download caches on the engine's host: this run's own folders, empty at start, removed with "
                        f"its host folder and never shared across sessions: {assigned}.\n" if service.roots else
                        "- Download cache: the Ouroboros host's package-download cache is local to that computer and "
                        f"is not mounted on this remote engine; {absent}")
    state = "present" if service.roots else "none was granted to this run"
    try:  # a managed or unusable domain reaches only what it was granted, never this computer's cache
        with contextlib.suppress(DeploymentPolicyError):
            if not service.roots and not work_domain.managed():
                state = "created on first use"
                with contextlib.suppress(FileNotFoundError):
                    state = "present" if stat.S_ISDIR(cache.stat().st_mode) else "not a directory"
    except OSError as exc:
        state = "not a directory" if isinstance(exc, NotADirectoryError) else f"not readable here: {type(exc).__name__}"
    if state not in {"present", "created on first use"}:
        return f"{grant}- Download cache: {state}; {absent}"
    return (f"{grant}- Shared download cache (Ouroboros-owned, shared across sessions; the one durable place outside "
            "this copy your package manager may write, through it only; that manager locks it, and it is pruned "
            "only explicitly, with the package manager; never an environment or toolchain location; "
            + ("granted to this run; " if service.roots else
               "your full access reaches it; " if service.scratch or failed == SCRATCH_UNAVAILABLE
               else "your harness may not permit writing it; ") +
            f"{state}): {assigned}.\n")


def git_head_basis(root: pathlib.Path, *, work_probe=None) -> Tuple[str, str]:
    """A readable commit, positively unborn branch, or unknown. An explicit executor probe keeps its unsettled exit."""
    from ouroboros.git_observation import git_output_line, git_reflog_empty

    def probe(*args):
        return (work_probe(["git", *args], root) if work_probe is not None else
                work_domain.run(["git", *args], cwd=str(root), capture_output=True, timeout=5))

    try:
        head = probe("rev-parse", "--verify", "HEAD^{commit}")
        if head.returncode == 0 and head.stdout.strip():
            return git_output_line(head.stdout).strip(), "known"
        branch = probe("symbolic-ref", "--quiet", "HEAD")
        if (not branch.returncode and (ref := git_output_line(branch.stdout)).startswith("refs/heads/") and
                probe("show-ref", "--verify", "--quiet", ref).returncode == 1):
            history = probe("rev-parse", "--path-format=absolute", "--git-path", "logs/HEAD")
            if history.returncode == 0 and git_reflog_empty(root, git_output_line(history.stdout)):
                return "", "unborn"
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        if work_probe is not None and isinstance(exc, work_domain.WorkDomainUnsettled):
            raise
    return "", "unknown"


def _git_status(root: pathlib.Path) -> Dict[str, Any]:
    """What is uncommitted; nothing where Git did not answer: nobody looked, which is not "clean"."""
    status = _git_stdout(root, ["git", "-c", "core.quotePath=false", "status", "--porcelain=v1", "--untracked-files=all"],
                         timeout=8)
    if status is None:
        return {}
    entries = [line for line in status.split("\n") if line.strip()]
    return {
        "dirty": bool(entries),
        "status_count": len(entries),
        "status_porcelain": entries[:200],
        "status_truncated": len(entries) > 200,
    }


def _collect_manifests(root: pathlib.Path) -> List[Dict[str, Any]]:
    manifests: List[Dict[str, Any]] = []
    for name, manifest_type in _MANIFEST_TYPES.items():
        path = root / name
        if work_domain.is_work(path):
            kind = work_domain.kind(path)
            if kind == "link":  # Only the executor can say whether the link leads to a regular file.
                probe = work_domain.run(["test", "-f", str(path)], cwd=root, capture_output=True, timeout=5)
                if probe.returncode != 1:
                    probe.check_returncode()
                    kind = "file"
            is_file = kind == "file"
        else:
            is_file = path.is_file()
        if not is_file:
            continue
        entry: Dict[str, Any] = {"path": name, "type": manifest_type, "scripts": []}
        if name == "package.json":
            scripts, script_commands = _package_json_scripts(path)
            entry["scripts"] = scripts
            entry["script_commands"] = script_commands
        elif name == "Makefile":
            entry["scripts"] = _makefile_targets(path)
        manifests.append(entry)
    return manifests


def _platform_curated_tools() -> List[str]:
    tools = list(_CURATED_TOOLS)
    if IS_MACOS:
        tools.extend(_MACOS_PACKAGE_TOOLS)
    elif IS_LINUX:
        tools.extend(_LINUX_PACKAGE_TOOLS)
    elif IS_WINDOWS:
        tools.extend(_WINDOWS_PACKAGE_TOOLS)
    return tools


def _package_json_scripts(path: pathlib.Path) -> Tuple[List[str], Dict[str, str]]:
    try:
        data = json.loads(work_domain.read_text(path))
    except (work_domain.WorkDomainRefused, work_domain.WorkDomainUnsettled):
        raise
    except (OSError, ValueError, RecursionError):
        return [], {}
    scripts = data.get("scripts") if isinstance(data, dict) else {}
    if not isinstance(scripts, dict):
        return [], {}
    names = sorted(str(key) for key in scripts.keys())[:50]
    commands = {str(key): str(value) for key, value in scripts.items() if isinstance(value, str)}
    return names, {key: commands[key] for key in names if key in commands}


def _makefile_targets(path: pathlib.Path) -> List[str]:
    out: List[str] = []
    try:
        lines = work_domain.read_text(path, errors="replace").splitlines()
    except work_domain.WorkDomainUnsettled:
        raise
    except OSError:
        return out
    for line in lines:
        if line.startswith(("\t", " ", ".", "#")) or ":" not in line:
            continue
        target = line.split(":", 1)[0].strip()
        if target and all(ch not in target for ch in " $/\\"):
            out.append(target)
    return sorted(set(out))[:50]


def _infer_tools_from_manifests(manifests: Iterable[Dict[str, Any]]) -> List[str]:
    tools: set[str] = set()
    for entry in manifests:
        kind = str(entry.get("type") or "")
        if kind == "node":
            tools.update({"node", "npm", "npx"})
        elif kind == "go":
            tools.add("go")
        elif kind == "python":
            tools.update({"python", "python3", "pytest", "pip", "uv"})
        elif kind == "rust":
            tools.update({"cargo", "rustc"})
        elif kind == "make":
            tools.add("make")
        script_commands = entry.get("script_commands") if isinstance(entry.get("script_commands"), dict) else {}
        for script in script_commands.values():
            binary = _first_script_binary(str(script))
            if binary:
                tools.add(binary)
    return sorted(tools)


def _first_script_binary(script: str) -> str:
    try:
        parts = shlex.split(str(script))
    except ValueError:
        parts = str(script).split()
    skip_next = False
    for token in parts:
        if skip_next:
            skip_next = False
            continue
        text = str(token)
        if not text:
            continue
        if "=" in text and not text.startswith(("=", "-", "./", "../", "/")):
            continue
        name = pathlib.PurePath(text).name
        if name in {"cd", "set", "export", "source", ".", "&&", "||", ";"}:
            if name == "cd":
                skip_next = True
            continue
        if name.startswith("-"):
            continue
        return name
    return ""


def _probe_tools(names: Iterable[str]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for name in names:
        clean = str(name or "").strip()
        if not clean:
            continue
        path = shutil.which(clean)
        out[clean] = {"available": bool(path), "path": path or ""}
    _apply_node_exec_probe(out)
    return out


def _apply_node_exec_probe(tools: Dict[str, Dict[str, Any]]) -> None:
    """Exec-probe node in place; a dead node also downgrades its dependents.

    ``shutil.which`` proves existence, not runnability. Statuses on the node
    entry: ``available`` / ``found_but_broken`` / ``missing``. When node is
    execution-probed broken OR absent entirely, npm/npx/pnpm/yarn that
    ``which`` found are marked unavailable with reason ``interpreter_broken``
    (no exec probes on them — their `#!/usr/bin/env node` launchers cannot run
    without node), and a healthy bundled node is disclosed as a fallback fact
    for the agent-facing summary.
    """
    node = tools.get("node")
    if not isinstance(node, dict):
        return
    if node.get("path"):
        health = node_runtime_health(str(node["path"]), timeout_sec=_NODE_PROBE_TIMEOUT_SEC)
        if health.healthy:
            node["status"] = "available"
            node["version"] = health.version
            return
        node["available"] = False
        # A which-hit that stat/access-fails mid-probe is missing, not broken.
        node["status"] = "found_but_broken" if health.status == "broken" else "missing"
        node["probe_reason"] = health.reason or health.status
    else:
        node["status"] = "missing"
    bundled = resolve_bundled_node()
    if bundled and node_runtime_health(bundled, timeout_sec=_NODE_PROBE_TIMEOUT_SEC).healthy:
        node["bundled_fallback"] = bundled
    # npm/npx/pnpm/yarn start through `#!/usr/bin/env node`: with node broken OR
    # absent they are equally dead, however present their own files are.
    for name in _NODE_DEPENDENT_TOOLS:
        entry = tools.get(name)
        if isinstance(entry, dict) and entry.get("path"):
            entry["available"] = False
            entry["status"] = "interpreter_broken"
            entry["reason"] = "interpreter_broken"


def _git_stdout(root: pathlib.Path, cmd: List[str], *, timeout: int) -> Optional[str]:
    from ouroboros.git_observation import host_git_env
    try:
        result = work_domain.run(
            cmd,
            cwd=str(root),
            capture_output=True,
            encoding="utf-8", errors="backslashreplace",  # as Git writes a name on every system
            timeout=timeout,
            check=False,
            env=host_git_env(),
        )
    except Exception:
        return None
    return result.stdout if result.returncode == 0 else None


__all__ = [
    "collect_workspace_preflight",
    "render_workspace_preflight_summary",
    "summarize_workspace_preflight",
]
