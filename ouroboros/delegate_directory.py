"""Prepares a delegated run on a plain folder without Git and saves the files it changed.

The host retains complete immutable artifact bytes and ordinary run custody. It
does not make a second execution copy, invent a Git baseline, or apply files itself.
An in-place Git writer (``workspace="in_place"``, or no ``workspace`` in the starter's own
private copy: ``placed_workspace``), which works in its starter's folder and so has nothing
to capture, is recognized and projected here too (with a run that worked in a declared
remote workspace: ``worked_in_place_block``), as is whether a task's direct writers of a
folder may still be live. Applying or discarding a copy's
captured result is ``delegate_folder_delivery``'s.
"""
from __future__ import annotations

from functools import partial
import errno
import json
import os
import re
import sqlite3
import stat
from pathlib import Path
from posixpath import normpath
import subprocess

from ouroboros import delegate_custody as custody, task_source_store as tss
from ouroboros.artifact_storage import sparse_file_sink, temporary_sibling
from ouroboros.configured_subagents import SESSION_ACCESS_PROFILES
from ouroboros.artifacts import stream_artifact_file, task_artifact_dir_path
from ouroboros.delegate_folder_delivery import (  # noqa: F401 - the folder-copy apply and discard, named here too
    NOTHING_HELD, _ancestors, _discard, _selects, engine_delivered, fold_apply_row, integrate_directory_result,
    pending_apply_refusal, unconfirmed_apply_text)
from ouroboros.utils import atomic_write_json


DIRECTORY_OPTIONS_NEED_WRITE = (
    "copy and non-empty scope_paths need a write-capable child on an ordinary folder; "
    "a read-only child reads the folder as it is, so omit directory_strategy and scope_paths "
    "(direct with no scope is the same as omitting them) — give the child a write surface only "
    "if it genuinely has to change files."
)


def is_directory_run(entry) -> bool:
    return bool(entry and isinstance(entry.resource_ref, dict)
                and entry.resource_ref.get("workspace_kind") == "directory")


IN_PLACE = "in_place"  # a Git writer working directly in its starter's own write root (owner 25.10 Q2-A, 26.12)


def in_place_ref():
    return {"workspace_kind": "git", "strategy": IN_PLACE}


def is_in_place_run(record) -> bool:
    """A custody entry, request row or invocation record of an in-place Git writer."""
    ref = record.get("resource_ref") if isinstance(record, dict) else getattr(record, "resource_ref", None)
    return isinstance(ref, dict) and ref.get("workspace_kind") == "git" and ref.get("strategy") == IN_PLACE


def direct_writer_ended(entry) -> bool:
    """Whether custody proves this direct writer's end: a terminal state the engine reported, from its sourced observation
    or SETTLED, or CLOSED_ABSENT, the owning store's proven absence (settled, never in the ledger). A SETTLED row that
    names no terminal state proves nothing."""
    reported = entry.terminal_state in custody.TERMINAL_STATES and (entry.settled or entry.terminal_source)
    return bool(reported or entry.settled and not entry.ledger_recorded)


def writes_directly(record) -> bool:
    """Whether the run of a custody entry, its facts or a start's request writes a folder itself: an ``in_place`` Git
    writer or a ``direct`` folder run."""
    ref = record.get("resource_ref") if isinstance(record, dict) else getattr(record, "resource_ref", None)
    shape = (ref.get("workspace_kind"), ref.get("strategy")) if isinstance(ref, dict) else ()
    return shape in (("git", IN_PLACE), ("directory", "direct"))


def direct_writers(runs, starts):
    """``(name, record, folder)`` of each of these runs and pending starts, whoever asked for it, that writes a folder
    itself (``writes_directly``) and whose end is not proven (``direct_writer_ended``); ``folder`` is "" where its
    record names none. A reader, a review's seat among them, and a writer of a private copy are none."""
    going = ((f"run {rid}", vars(entry)) for rid, entry in runs.items() if not direct_writer_ended(entry))
    for name, record in (*going, *((f"start {row.get('invocation_id') or 'unknown'}", row) for row in starts)):
        if writes_directly(record):
            yield name, record, record.get("target_root") or record.get("execution_root") or ""


def live_direct_writers(root, task_id, target, *, anyone=False) -> list:
    """Why TASK_ID, or ``anyone``, may still be writing TARGET, read once from current custody: each of its own runs
    and pending starts that writes a folder itself with no proven end (``direct_writers``) at TARGET, or for TASK_ID at
    no recorded target. An unreadable read is itself the answer; a run an earlier kill left unreconciled counts only
    while custody still shows it so."""
    from ouroboros.delegate_custody_current import open_held_and_pending, task_snapshot
    from ouroboros.workspace_copies import same_directory

    try:
        read = open_held_and_pending(root) if anyone else task_snapshot(root, task_id)
        runs, starts = read if anyone else (read["runs"], read["pending"])
    except Exception as exc:  # a store that cannot answer leaves every such writer unknown
        return [f"its delegated custody is unreadable ({type(exc).__name__})"]
    return [name for name, record, where in direct_writers(runs, starts)
            if (same_directory(where, target) if where else record.get("task_id") == task_id)]


def in_place_writers(root, task) -> dict:
    """Every session that has written in this task's own copy, those already ended included, as its capture records them."""
    from ouroboros.delegate_custody_current import task_snapshot
    from ouroboros.headless import _workspace_root_from_task, native_capture_owner

    task_id = str(task.get("id") or task.get("task_id") or "")
    pending = dict(task.get("native_capture_pending") or {})
    if not task_id or not native_capture_owner(root, task_id, _workspace_root_from_task(task)):
        return pending
    snapshot = task_snapshot(root, task_id)
    for entry in snapshot["runs"].values():
        if is_in_place_run(entry) and native_capture_owner(root, task_id, entry.target_root):
            pending[entry.run_id] = {"run_id": entry.run_id, "invocation_id": entry.invocation_id,
                                     "target_root": entry.target_root, "effect": IN_PLACE}
    for request in snapshot["pending"]:
        if is_in_place_run(request) and native_capture_owner(root, task_id, request.get("target_root")):
            pending["invocation:" + request["invocation_id"]] = {
                "invocation_id": request["invocation_id"], "target_root": request["target_root"], "effect": IN_PLACE}
    return pending


def run_folder_parameters(whose: str, waits: str, without_right: str = "") -> dict:
    """``workspace``, ``directory_strategy`` and ``scope_paths`` as ``delegate_start`` and ``schedule_subagent`` share
    them; ``whose`` opens each with the run it speaks of, ``waits`` says for whom the changes of a copy wait,
    ``without_right`` what a task that may not write gets."""
    return {
        "workspace": {"type": "string", "enum": ["copy", IN_PLACE], "description": (
            f"{whose} that writes in Git. copy: in a private copy; what it brings waits {waits}. in_place: in the folder its task may "
            "write; only Git takes the edits back, and they mix with anyone else's there. Omitted: copy, but in_place in a "
            "self_worktree helper's private copy, unless another run may still write there, the continued run had a copy, or my "
            "body's protected files are closed to the helper. A copy there keeps one run's work apart.")},
        "directory_strategy": {"type": "string", "enum": ["direct", "copy"], "description": (
            f"{whose} that writes in a folder without Git. direct (default): it edits the files themselves, and nothing takes "
            "that back whole. copy: it works on copies of the scope_paths, and what it brings waits to be applied." + without_right)},
        "scope_paths": {"type": "array", "items": {"type": "string"}, "description": (
            f"{whose} in a folder without Git: relative paths, also of files still to be made; ['.'] is all of it. With copy: "
            "what it gets and can bring back, never empty. With direct: what the host records as changed, which may be "
            "incomplete without them.")},
    }


def _never_in_place(authority, selector_root, mode, strategy, scope_paths) -> str:
    """The shape rule for ``in_place``: why this start is no Git writer's, else ""."""
    return ("a skill payload is always edited in its private snapshot" if selector_root else
            "an evidence-only investigation or a read-only run never writes your folder"
            if authority.investigation or authority.access == "readonly" or mode in ("ask", "plan") else
            "directory options apply to ordinary folders; use directory_strategy='direct' there"
            if not default_shaped_directory_options(strategy, scope_paths) else "")


def in_place_refusal(authority, selector_root, workspace, mode, strategy, scope_paths):
    """Only a Git writer may be put in place: the refusal of an explicit ``workspace`` this start cannot have."""
    from ouroboros.delegate_shared import _fail

    if workspace in (None, "", "copy"):
        return None
    reason = ("workspace must be 'copy' or 'in_place'" if workspace != IN_PLACE else
              _never_in_place(authority, selector_root, mode, strategy, scope_paths))
    return _fail("delegate_start", "workspace_in_place_unavailable",
                 f"workspace='in_place' was refused: {reason}. Nothing was started.", definitely_unrun=True) if reason else None


def placed_workspace(ctx, workspace, root, gateway, authority, target_root, strategy, scope_paths, continues) -> str:
    """Where a start's writer works: the ``workspace`` it names, else ``in_place`` where TARGET_ROOT already is the
    private copy of the starting task itself (``headless.native_capture_owner``: that folder is captured whole as the
    task's result, which its parent accepts or rejects) and ``copy`` everywhere else (owner 26.12). The default refuses
    nothing, mixes no two writers, moves no continued run and drops no check: the copy stays beside a direct writer that
    may still be live there, after a run that worked in a copy (``continues``), on an engine that cannot reach this
    folder, in a body copy whose starter may not write protected paths, and where a fact cannot be read."""
    from ouroboros import work_domain
    from ouroboros.delegate_custody_current import run
    from ouroboros.headless import native_capture_owner
    from ouroboros.workspace_copies import guarded_body_copy

    if workspace:
        return workspace
    task_id = str(ctx.task_id or "")
    try:
        own = (not _never_in_place(authority, "", authority.mode, strategy, scope_paths)
               and not getattr(gateway, "stages_workspace", False) and work_domain.exists(Path(target_root) / ".git")
               and native_capture_owner(root, task_id, target_root) and not guarded_body_copy(ctx)
               and (not continues or is_in_place_run(run(root, continues)))
               and not live_direct_writers(root, task_id, target_root, anyone=True))
    except Exception:
        own = False
    return IN_PLACE if own else "copy"


def in_own_copy(ctx, target_root) -> bool:
    """Whether TARGET_ROOT is the private copy of the starting task itself, so that a private copy's facts are true of a
    run working there. Only host words hang on it: a row that cannot be read leaves them out and stops no start."""
    from ouroboros.headless import native_capture_owner

    try:
        return bool(native_capture_owner(custody.custody_root(ctx), str(ctx.task_id or ""), target_root))
    except Exception:
        return False


def in_place_start(adopted_copy, target_root, service=None, own_copy=False):
    """(snapshot, refusal, resource_ref, binding, prepared) for an in-place Git writer: no copy is made. ``own_copy``
    (``in_own_copy``) chooses the binding's words.
    ``service`` makes its disposable scratch (``subagent_work_order.session_service_directories``),
    called only once the start is accepted, so a refusal leaves nothing behind; ``prepared`` is its
    one answer, which the start records and its caller's receipt reads."""
    from ouroboros import work_domain
    from ouroboros.delegate_shared import _fail
    from ouroboros.delegate_start_instructions import in_place_binding_instruction

    if adopted_copy is not None or not work_domain.exists(Path(target_root) / ".git"):
        detail = ("this continuation resumes an undisposed private copy; omit workspace if you selected it for "
                  "this call, or start a fresh executor with the retained plan or result if in-place placement is assigned"
                  if adopted_copy is not None else "the write root is not a Git working tree; ordinary folders "
                  "use directory_strategy='direct'")
        return None, _fail("delegate_start", "workspace_in_place_unavailable",
                           f"workspace='in_place' was refused: {detail}. Nothing was started.", definitely_unrun=True), {}, "", None
    prepared = service() if service else None
    return None, "", in_place_ref(), in_place_binding_instruction(target_root, prepared, own_copy=own_copy), prepared


def in_place_block(entry):
    """The terminal projection of an in-place run: nothing was captured and nothing is owed."""
    target = str(entry.target_root or entry.execution_root or "")
    return {"status": IN_PLACE, "capture_kind": IN_PLACE, "disposition": IN_PLACE, "execution_root": target,
            "authority_target_root": target, "patch_artifact": None, "manifest_artifact": None,
            "note": (f"This run worked directly in {target} (workspace='in_place'): its edits "
                     "are already there. There is nothing to apply or reject; inspect them with vcs_read diff. To undo, put "
                     "the old text back from Git (`git show HEAD:<path>`), which also drops any uncommitted edit of your own there.")}


def worked_in_place_block(drive, entry, gateway=None):
    """The terminal capture block of a run whose edits stay where it made them, else ``None`` (capture goes on).
    A run in a declared remote workspace is projected by its owner (``remote_workspace.remote_workspace_block``):
    its effects are on that host. An in-place Git writer first refreshes its task's native capture
    (``headless.refresh_in_place_native_capture``), then takes ``in_place_block`` with that note as
    ``native_capture`` when there is one; a projection that must not capture calls ``in_place_block`` itself."""
    if (entry.engine_ref or {}).get("workspace"):
        from ouroboros.remote_workspace import remote_workspace_block

        return remote_workspace_block(entry, gateway, drive=drive)
    if not is_in_place_run(entry):
        return None
    from ouroboros.headless import refresh_in_place_native_capture

    note = refresh_in_place_native_capture(drive, entry)
    block = in_place_block(entry)  # no run patch, disposition or fictitious apply
    return {**block, "native_capture": note} if note else block


def started_receipt(payload, resource_ref, target_root, *, durable, investigation, receipt=""):
    """Receipt facts and note of a folder or in-place start (delegate_start's started result); ``receipt``, what
    custody holds beside it (``delegate_accepted.ended_note``), then what reached the run (``helper_receipt``),
    follows the folder's own statement. While custody's binding is not shown to be the command this start's receipt
    names (``bound_elsewhere``), the folder is stated as this request's setting, never as that run's effect, and no
    delegate_wait is offered for its result: ``receipt`` says what that call reaches."""
    lead = "CUSTODY IS NOT DURABLE. " if not durable else ""
    asked = "bound_elsewhere" in payload  # the folder this request chose; the binding custody holds may be another's
    if is_in_place_run({"resource_ref": resource_ref}):
        payload.update(workspace=IN_PLACE, authority_target_root=target_root, execution_root=target_root)
        where = (f"This request places its writer DIRECTLY in your write root {target_root} (workspace='in_place'), "
                 "where its edits land as it makes them" if asked else f"This run works DIRECTLY in your write root "
                 f"{target_root} (workspace='in_place'): its edits land there as it makes them")
        payload["note"] = (lead + where + ". Nothing is captured for apply or reject (integrate_delegated_patch refuses); "
                           "to undo, put the old text back from Git (`git show HEAD:<path>`). Do not edit the same files "
                           "meanwhile and do not start a second in-place writer in this folder: their edits would mix. The "
                           "protected paths of the Ouroboros body are not checked for this writer (the commit gate still checks them)."
                           + ("" if asked else " Use delegate_wait for its result.") + "\n" + receipt)
        return
    direct = resource_ref.get("strategy") == "direct"
    source = "scoped staged inputs, not the live task drive" if resource_ref.get("source_root") else "selected inputs"
    payload.update(authority_target_root=target_root,
                   execution_root=target_root if direct else None,
                   directory_strategy=resource_ref["strategy"], scope_paths=resource_ref["scopePaths"])
    payload["note"] = (
        lead
        + (("This request chose direct work in the selected folder, where effects land on site, without a full "
            "rollback promise. " if direct else f"This request chose a separate copy of {source}. ") if asked
           else ("This run writes directly in the selected folder; effects are already on site, without a full "
                 "rollback promise. " if direct else f"The engine copies {source}; its execution directory is not "
                 "yet observed. ") + "Use delegate_wait for its complete file "
           "manifest and result. ")
        + ("This evidence-only investigation's results are kept as evidence, never applied "
           "(integrate_delegated_patch refuses); never let it commit." if investigation
           else "Copy results use integrate_delegated_patch for apply or reject.")
        + "\n" + receipt
    )


def default_shaped_directory_options(strategy, scope_paths) -> bool:
    """True when the request names only the documented default and nothing else.

    ``direct`` IS the documented meaning of omitting the strategy, and an empty
    ``scope_paths`` selects nothing, so on a shape that never reads these two values
    naming either is the same request as passing neither. It is NOT a general
    identity: a write-capable child's ``[]`` still rides the wire as ``scopePaths:
    []``, its own attested "capture nothing", which only the engine interprets.
    Geometry becomes a REAL request at ``copy`` or a non-empty footprint.
    """
    return strategy in (None, "direct") and not scope_paths


def git_directory_options_refusal(target_root, strategy, scope_paths, *, git_workspace=False):
    """One argument-shape check for scheduling and direct Git session starts."""
    from ouroboros import work_domain

    if (git_workspace or work_domain.exists(Path(target_root) / ".git")) and not default_shaped_directory_options(strategy, scope_paths):
        return ("Directory options apply to ordinary folders; Git workspaces keep their snapshot contract. "
                f"Omit {_named_directory_options(strategy, scope_paths)} for this Git workspace.")
    return ""


def _named_directory_options(strategy, scope_paths):
    return " and ".join(name for name, selected in (("directory_strategy", strategy not in (None, "direct")),
                                                   ("scope_paths", bool(scope_paths))) if selected)


def git_start_geometry_refusal(ctx, target, strategy, scope_paths, *, git_workspace=False):
    """Type and record the same pre-POST refusal for a new checkout and a retained Git snapshot."""
    from ouroboros.delegate_evidence import record_start_blocked
    from ouroboros.delegate_shared import _fail

    if detail := git_directory_options_refusal(target, strategy, scope_paths, git_workspace=git_workspace):
        reason = "directory_execution_unavailable"
        record_start_blocked(ctx, str(getattr(ctx, "task_id", "") or ""), reason)
        return _fail("delegate_start", reason, detail, definitely_unrun=True)
    return None


def snapshot_checkout(ctx, target_root, authority) -> str:
    """The Git worktree a session start snapshots, or "" for the ordinary-folder session.

    A worktree root is its own checkout. An evidence-only investigation (#1609) started
    in a Git SUBDIRECTORY (schedule_subagent's named starting folder) snapshots the
    enclosing worktree, so every checking input is present, and starts in the matching
    folder of that private clone. A writer keeps the worktree-root rule, and a worktree
    overlapping the data drive is never cloned: the folder session then refuses it typed.
    """
    from ouroboros import work_domain  # a work folder's Git and metadata are the work domain's, by its spelling
    from ouroboros.platform_layer import bootstrap_process_path
    from ouroboros.tool_access import paths_overlap_casefold
    from ouroboros.workspace_admission import has_git_metadata

    root = Path(target_root)
    if work_domain.exists(root / ".git"):
        return str(root)
    if not getattr(authority, "investigation", False) or not has_git_metadata(work_domain.settle(root)):
        return ""
    bootstrap_process_path()
    try:
        probe = work_domain.run(["git", "rev-parse", "--show-toplevel"], cwd=str(root),
                                capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return ""
    top = work_domain.settle(probe.stdout.strip()) if probe.returncode == 0 and probe.stdout.strip() else None
    if top is None or paths_overlap_casefold(top, Path(custody.custody_root(ctx)).resolve()):
        return ""
    return str(top)


_PLAN_EXECUTOR_GEOMETRY = "Plan turns read the selected folder; choose directory geometry when starting an executor."


def blocked_geometry_refusal(ctx, authority, selector_root, strategy, scope_paths, *, mode=None, continuing=False, workspace=None):
    """Typed pre-POST refusal for geometry this shape can never serve, else ``None``.

    Read-only access, explicit ask (even with writable access) and payload selectors
    never open the ordinary-folder session, so real geometry is refused before the daemon
    call. A fresh Plan likewise cannot use copy geometry; a continued Plan keeps its
    binding checks and workspace diagnostics. The parent repairs an argument refusal
    in one move at $0, and the refusal names that repair instead of recommending a
    mutating session for an audit. ``definitely_unrun`` is the producer's own verdict
    (nothing was started), so the host ends the child on the zero-spend terminal path
    rather than waking the model with a startup fault it cannot act on.

    The documented default named explicitly is NOT such a request: it asks for exactly
    what omission asks for, so the caller proceeds as the omitted form. Nothing has to
    be unset for that — the folder branch that reads these two values is reachable only
    from the write-capable non-selector shape this refusal does not touch.

    It lives HERE, not at its one call site, because this module already owns
    ``directory_execution``'s geometry validation and because ``_delegate_start`` sits
    at the 300-line function cap on a shrink-only band path.
    """
    if default_shaped_directory_options(strategy, scope_paths):
        return None
    readonly_or_payload = selector_root or getattr(authority, "access", "") not in SESSION_ACCESS_PROFILES
    fresh_plan = mode == "plan" and not continuing and not readonly_or_payload
    if not (mode == "ask" or readonly_or_payload or fresh_plan):
        return None
    from ouroboros.delegate_evidence import record_start_blocked
    from ouroboros.delegate_shared import AGENT_FAULT_CODE, _fail

    if fresh_plan and (refusal := in_place_refusal(authority, selector_root, workspace, mode, strategy, scope_paths)):
        record_start_blocked(ctx, str(getattr(ctx, "task_id", "") or ""), "workspace_in_place_unavailable")
        return refusal  # preserve the in-place diagnostic if that option was also invalid
    reason = "directory_execution_unavailable"
    record_start_blocked(ctx, str(getattr(ctx, "task_id", "") or ""), reason)
    if mode == "ask":
        return _fail("delegate_start", reason,
                     "mode='ask' is read-only: omit directory_strategy and scope_paths; use input_files to select regular files.",
                     definitely_unrun=True, host_code=AGENT_FAULT_CODE)
    if fresh_plan:
        return _fail("delegate_start", reason, f"{_PLAN_EXECUTOR_GEOMETRY} Omit "
                     f"{_named_directory_options(strategy, scope_paths)} from this Plan call.",
                     definitely_unrun=True, host_code=AGENT_FAULT_CODE)
    return _fail("delegate_start", reason, DIRECTORY_OPTIONS_NEED_WRITE, definitely_unrun=True)


def directory_execution_refusal(exc, *, ctx=None):
    """The typed pre-POST refusal of a folder start ``prepare_directory_execution`` refused. Only a folder its
    validation refused (``WorkspaceRootError``: missing, overlapping, or not its Git root) adds that the working
    folder was not prepared (``workspace_unprepared``); an engine without folder work, or options it cannot serve,
    are refused as before, without that word. A start supplies its context to record one blocked attempt."""
    from ouroboros.delegate_evidence import record_start_blocked
    from ouroboros.delegate_shared import _fail
    from ouroboros.workspace_admission import WorkspaceRootError

    reason = "directory_execution_unavailable"
    if ctx is not None:
        record_start_blocked(ctx, str(getattr(ctx, "task_id", "") or ""), reason)
    return _fail("delegate_start", reason, str(exc), definitely_unrun=True,
                 **({"workspace_unprepared": True} if isinstance(exc, WorkspaceRootError) else {}))


def engine_scope_path(path: str) -> str:
    """One scope path as the engine reads it. Its scope grammar (Claudexor's ``WorkspaceScopePath``) refuses a ``.``
    segment, so a leading ``./``, or a run of them, before an ordinary relative path is dropped: ``./docs`` is
    ``docs``. Every other spelling is sent as written and answered by the engine as before, a trailing ``/`` or
    ``/.`` among them (it asks for a folder where a file or a future output may be meant), as are ``./`` and every
    spelling other than ``.`` itself, which alone selects the whole folder. Nothing on disk is read."""
    rest = path
    while rest.startswith("./"):
        rest = rest[2:]
    return rest if rest != path and _plain(rest) else path


def _plain(path):
    """A relative path the engine's scope grammar reads as written: no empty, ``.`` or ``..`` segment, backslash, NUL
    or drive. Its one other spelling is ``.`` itself, the whole folder."""
    return not re.match(r"[A-Za-z]:", path) and "\\" not in path and "\0" not in path and all(
        part not in ("", ".", "..") for part in path.split("/"))


def conflicts_with_assigned_placement(field, requested, assigned) -> bool:
    """Compare the specified writer choices by the names that reach the engine, not their spelling. An assigned
    ``workspace="copy"`` only fills an omitted one (``placed_workspace``): its writer may still choose in_place."""
    if (field, assigned) == ("workspace", "copy"):
        return False
    if field == "scope_paths" and isinstance(requested, list) and all(isinstance(path, str) for path in requested):
        return [engine_scope_path(path) for path in requested] != [engine_scope_path(path) for path in assigned]
    return requested != assigned


def folderless_scope_refusal(ctx, scope_paths):
    """Refuse once before staging: report confirmed collisions and failed checks in this task's scratch.

    Either blocks the start; only a confirmed collision makes the refusal a caller error.
    """
    from ouroboros.confined_files import confined_directory, relative_parts
    from ouroboros.delegate_evidence import record_start_blocked
    from ouroboros.delegate_shared import AGENT_FAULT_CODE, SUBSTRATE_REFUSAL_CODE, _fail
    from ouroboros.tool_access import folderless_scratch_dir

    if not isinstance(scope_paths, list) or not scope_paths or not all(isinstance(path, str) for path in scope_paths):
        return None
    paths = dict.fromkeys(engine_scope_path(path) for path in scope_paths)
    if any(path != "." and not _plain(path) for path in paths):
        return None  # leave malformed scopes to their normal diagnostics
    if not (scratch := folderless_scratch_dir(ctx, create=False)):
        return None
    blocked, has_collision = [], False
    for path in paths:
        if path == ".":
            continue
        collision = bool(parts := relative_parts(path))
        if collision:  # a name this host cannot address is unverified, not absent
            try:
                with confined_directory(scratch, parts[:-1]) as parent:
                    parent.identity(parts[-1])
            except FileNotFoundError:
                continue
            except IsADirectoryError:  # Windows' metadata open accepts only regular files
                pass
            except (OSError, UnicodeError):  # includes links in the descent; ENOTDIR is not absence
                collision = False
        has_collision |= collision
        observed = ("names an existing task-drive entry" if collision else
                    "could not be verified as absent from this task's drive")
        blocked.append(f"scope_paths entry {path!r} {observed}.")
    if not blocked:
        return None
    reason = "directory_execution_unavailable"
    record_start_blocked(ctx, str(getattr(ctx, "task_id", "") or ""), reason)
    repair = "Remove this selector" if len(blocked) == 1 else "Remove the named selectors"
    return _fail("delegate_start", reason, " ".join(blocked) + " In a folderless copy, scope_paths selects staged paths, "
                 f"not live task files. {repair} and list each needed "
                 "regular file in input_files; inputs.json maps the copies without preserving layout. "
                 "For a new output, choose a fresh path. "
                 "Only if you intend to send all eligible lineage files, pass input_files=[] and omit directory options "
                 "to preserve their layout under inputs/task_drive/<n>/ and inputs/artifact_store/<n>/. "
                 "Nothing was started.", definitely_unrun=True, engine_discovery_completed=True,
                 host_code=AGENT_FAULT_CODE if has_collision else SUBSTRATE_REFUSAL_CODE)


def directory_execution(gateway, strategy=None, scope_paths=None, *, investigation=False, staged_selection=False):
    """Compile the already-authorized folder strategy against engine capability. A new start's request and its
    custody record carry each scope path as ``engine_scope_path`` spells it; a retry replays its recorded request."""
    kinds = gateway.agent_capabilities().get("mutability", {}).get("workspaceKinds", [])
    if "directory" not in kinds:
        raise ValueError("the serving engine does not support directory work products")
    strategy = "copy" if investigation else strategy or "direct"
    if strategy not in {"direct", "copy"}:
        raise ValueError("directory_strategy must be direct or copy")
    if scope_paths is not None and (not isinstance(scope_paths, list) or any(
        not isinstance(path, str) or not path or Path(path).is_absolute()
        or ".." in Path(path).parts for path in scope_paths
    )):
        raise ValueError("scope_paths must contain relative paths within the selected folder")
    if investigation:
        scope_paths = scope_paths or ["."]
        if staged_selection and "." not in {engine_scope_path(path) for path in scope_paths}:
            from ouroboros.delegate_readonly_inputs import SELECTED_DIR

            scope_paths = [*scope_paths, *(path for path in ("inputs.json", SELECTED_DIR) if path not in scope_paths)]
    if strategy == "copy" and not scope_paths:
        raise ValueError("choose scope_paths for a copy; use '.' for the complete folder")
    scope_paths = None if scope_paths is None else [engine_scope_path(path) for path in scope_paths]
    execution = {"workspaceKind": "directory", "isolation": "live" if strategy == "direct" else "envelope"}
    if scope_paths is not None:
        execution["scopePaths"] = list(scope_paths)
    reference = {"workspace_kind": "directory", "strategy": strategy,
                 "scopePaths": list(scope_paths or [])}
    return execution, reference


def prepare_directory_execution(ctx, gateway, target_root, authority, strategy, scope_paths, inputs=None):
    """Keep the selected folder's physical validation and engine preparation together.

    ``inputs`` (``delegate_readonly_inputs.ReadonlyInputs``) holds a folderless Project investigation's
    per-invocation input copy, its ``scope_root``, made from the live scratch by the input owner: the engine
    copies that folder (``source_root``), not the scratch, even if scratch itself contains Git metadata.
    ``folderless_scope_refusal`` checked the caller's selectors. A narrower scope still holds the explicit selection,
    every entry mandatory and named inside it: ``inputs.json`` and ``inputs/selected`` join the scope's selectors,
    and nothing else of the copy does. A folder no private copy can serve tells an investigation its one repair,
    the explicit readonly lowering.
    """
    from dataclasses import replace
    from ouroboros.workspace_admission import WorkspaceRootError, child_source_hint, validate_workspace_root

    staged = getattr(inputs, "scope_root", "") or ""
    if authority.mode == "plan":
        if not default_shaped_directory_options(strategy, scope_paths):
            raise ValueError(_PLAN_EXECUTOR_GEOMETRY)
        return authority, {}, {"plan_workspace_kind": "directory"}
    investigation = getattr(authority, "investigation", False)
    if not staged:
        try:
            validate_workspace_root(target_root, system_repo_dir=ctx.repo_dir, drive_root=custody.custody_root(ctx))
        except ValueError as exc:
            if not investigation:
                if hint := child_source_hint(exc, operation="delegated"):
                    raise WorkspaceRootError(f"{exc}{hint}") from exc
                raise
            raise WorkspaceRootError(f"{exc}; an evidence-only investigation has no private copy for this folder, "
                                     "so lower this call with access='readonly' to read it in place") from exc
    if investigation and strategy == "direct":
        raise ValueError("an investigation without write authority works in a private copy; "
                         "omit directory_strategy or choose copy")
    options, reference = directory_execution(gateway, strategy, scope_paths, investigation=investigation,
                                             staged_selection=bool(staged and inputs.selected))
    if staged:
        reference["source_root"] = str(staged)
    return replace(authority, isolation=options["isolation"]), options, reference


def _download(gateway, run_id, source, destination, expected=None, *, secrets=(), budget=None, check_manifest=None,
              place=None, contain=None, local=None):
    """``source``'s bytes read into a temporary beside ``destination`` (by ``local`` instead when given: a file still
    unchanged in the run's folder, ``_local_source``), verified, then put there: by ``place`` when given (a remote
    folder copy's ``RemoteReturn._place``), which answers False when their address was freed while they were read,
    so nothing stays here and nothing is spent; by ``contain`` (the temporary and what the read measured) into the
    task's container at ``destination``'s address (``_keep``)."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_sibling(destination)  # the atomic signature: no deliverable, and reaped after a hard kill
    try:
        from ouroboros.secret_masking import SecretScan
        with temporary.open("xb") as sink, sparse_file_sink(sink) as output:
            scan = SecretScan(secrets, output)
            stream = scan
            if budget is not None:
                from ouroboros.remote_returns import ArtifactSink

                stream = ArtifactSink(scan, budget, listing=check_manifest is not None)
            measured = (local(stream) if local
                        else gateway.stream_run_artifact(run_id, source, stream, expected=expected))
        if scan.found:
            return {"reason": "installation_settings", "size": scan.size}
        if budget is not None:
            from ouroboros.gateways.claudexor import ClaudexorUnavailable

            size = temporary.stat().st_size
            if size != measured["size"]:
                raise ClaudexorUnavailable("artifact_integrity_error", "The kept artifact differs from the read.")
        if check_manifest is not None:
            check_manifest(temporary)
        record = {"kind": "workspace_file_output", "name": destination.name,
                  "path": str(destination), **measured, "immutable": True}
        if contain is not None:
            contain(temporary, measured)
        elif place is None:
            temporary.replace(destination)
        elif not place(temporary, destination):
            return record
        if budget is not None:
            budget.spend(size)
        return record
    finally:
        temporary.unlink(missing_ok=True)


def _settled(path: object) -> Path:
    from ouroboros import work_domain  # a work folder by its spelling, any other resolved as before

    return work_domain.settle(path)


def _files_manifest_ref(product, *, require_source=True):
    files, meta = product.get("files"), product.get("meta")
    source = files.get("manifest") if isinstance(files, dict) else None
    sha = meta.get("manifest_sha256") if isinstance(meta, dict) else None
    digest = sha.removeprefix("sha256:") if isinstance(sha, str) else ""
    if (not re.fullmatch(r"[a-f0-9]{64}", digest) or (require_source and (not isinstance(source, str) or not source))):
        raise ValueError("the file work product has no verifiable manifest")
    return source, digest


def _container_call(fn, drive, task_id, path, *args, **kwargs):
    """``fn``, a ``task_source_store`` call, for ``path``'s artifact address in its task's container; a failure of the
    container is an ``OSError`` (EIO), which a capture retries or records as a gap as it does a failed download."""
    relative = Path(path).relative_to(task_artifact_dir_path(drive, task_id)).as_posix()
    try:
        return fn(drive, task_id, relative, *args, **kwargs)
    except (sqlite3.Error, tss.SourceContainerError) as exc:
        raise OSError(errno.EIO, f"the task's source container: {exc}") from exc


def _reused(drive, task_id, relative, *args, **kwargs):
    """``tss.reuse_source_by_sha``, which only saves a download: a container that cannot answer it (any SQLite error)
    answers ``None``, and the capture goes on to the verified write, whose own handling covers that container (the
    loose fallback of a damaged root container, the retry of a busy one)."""
    try:
        return tss.reuse_source_by_sha(drive, task_id, relative, *args, **kwargs)
    except sqlite3.Error:
        return None


def _keep(gateway, run_id, source, destination, state, *, secrets, budget=None, store=None, local=None):
    """One file side's verified bytes kept at ``destination``'s address: with ``store`` (its drive and task) as a
    ``delegated_capture`` row of this run in the task's container, else as a loose file there. A row that already
    holds the manifest's exact identity is reused and nothing is read, unless the capture scans for installation
    secrets (an investigation's): bytes another run kept unscanned are never its own. Else ``local`` (a file still
    unchanged in the run's folder) is read first, and the engine's copy when that read cannot prove it."""
    from ouroboros.task_source_export import CAPTURE_CATEGORY

    contain = None
    if store is not None:
        row = {"category": CAPTURE_CATEGORY, "source_id": run_id}
        sha, size = state.get("sha256"), state.get("sizeBytes")
        if (not secrets and isinstance(sha, str) and re.fullmatch(r"sha256:[a-f0-9]{64}", sha) and type(size) is int
                and (reused := _container_call(_reused, *store, destination,
                                               sha.removeprefix("sha256:"), size, **row))):
            return {"kind": "workspace_file_output", "name": destination.name, "path": str(destination),
                    "size": reused["size"], "sha256": reused["sha256"], "immutable": True}

        def contain(temporary, measured):
            _container_call(tss.put_source_file, *store, destination, temporary, digest=measured["sha256"],
                            size=measured["size"], **row)

    if local is not None:
        try:
            return _download(gateway, run_id, source, destination, state, secrets=secrets, contain=contain,
                             local=local)
        except OSError:  # an identity mismatch included: the engine's copy is read instead
            pass
    return _download(gateway, run_id, source, destination, state, secrets=secrets, budget=budget, contain=contain)


def _local_source(rel_path, expected, source_root):
    """How a file still unchanged in ``source_root`` is read in place of the engine's copy (``_keep``): by its resolved
    name, inside ``source_root`` and naming the folder entry's own file (one device and inode), for an identity the
    manifest states whole, its bytes verified against that identity as they are read (``stream_artifact_file``, which
    borrows a store file's held descriptor and refuses a WAL index). None, and the engine's copy, for a work-domain
    path (its bytes reach the service only through the work domain) or an entry these checks disprove."""
    from ouroboros import work_domain

    sha, size = expected.get("sha256"), expected.get("sizeBytes")
    if (not _manifest_relative(rel_path) or not isinstance(sha, str) or not re.fullmatch(r"sha256:[a-f0-9]{64}", sha)
            or type(size) is not int or work_domain.is_work(candidate := Path(source_root) / rel_path)):
        return None
    try:
        info = os.lstat(candidate)
        # os.path.realpath, not Path.resolve: an entry replaced since by a link loop is then an OSError (the engine's
        # copy) on every Python, where Path.resolve raised RuntimeError for it before 3.13
        if (not stat.S_ISREG(info.st_mode) or info.st_size != size
                or not (real := Path(os.path.realpath(candidate, strict=True))).is_relative_to(
                    Path(os.path.realpath(source_root, strict=True)))
                or not os.path.samestat(info, os.stat(real))):  # the name it is read by reaches the entry's file
            return None
    except OSError:
        return None
    return partial(stream_artifact_file, real, expected={"sha256": sha.removeprefix("sha256:"), "size": size})


def _fetch_manifest_files(gateway, run_id, original, cap_dir, *, secrets, direct, budget=None, way=None,
                         source_root=None, store=None):
    """``way`` (``delegate_folder_results.RemoteReturn``, an evidence-only folder copy staged on a remote host): only
    a created or content-changed file comes home, in its order and through it, and a gap is each path's own.
    ``store``: the drive and task whose container keeps the files (``_keep``); without it they stay loose.
    ``source_root``: a local run's folder, whose still unchanged files are read there (``_local_source``)."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    records, retained, gaps = [], {}, []
    for index, row in way.rows(original["entries"]) if way else enumerate(original["entries"]):
        for side in ("before", "after"):
            if way and side == "before":
                continue  # every preimage is this computer's own staged input (``RemoteReturn.rows``)
            state = row.get(side)
            if not isinstance(state, dict) or state.get("kind") != "file":
                continue
            source = state.get("artifactPath")
            if not source:
                if direct and side == "before":
                    continue  # a live manifest records the identity, not necessarily the preimage bytes
                raise ValueError(f"file {side} has no complete reference: {row.get('path')}")
            identity = (state.get("sha256"), state.get("sizeBytes"))
            kept = way.kept(row["path"], state) if way else None  # a rule-named path never takes reused bytes
            if way and not kept and (identity not in retained or "reason" in retained[identity]):
                dest = cap_dir / f"{side}-{index}"
                retained[identity] = way.fetch(row["path"], dest, state, partial(
                    _download, gateway, run_id, source, dest, state, secrets=secrets, budget=way.budget))
            if not way and identity not in retained:
                dest = cap_dir / f"{side}-{index}"
                local = _local_source(row["path"], state, source_root) if source_root else None
                try:
                    retained[identity] = _keep(gateway, run_id, source, dest, state, secrets=secrets, budget=budget,
                                               store=store, local=local)
                except (ClaudexorUnavailable, OSError) as exc:
                    if budget is None:
                        raise  # legacy local directory capture retains its existing retry path
                    retained[identity] = {"reason": str(getattr(exc, "code", "") or type(exc).__name__)}
            item = kept or retained[identity]
            if "reason" in item:
                gaps.append({"path": row["path"], "side": side, **item})
            else:
                records.append({**item, "source_path": row["path"], "side": side})
    return records, gaps


def _manifest_relative(path):
    return (isinstance(path, str) and not any(c in path for c in ('\\', '\0'))
            and not re.match(r"^[A-Za-z]:", path)
            and all(part not in ('', '.', '..') for part in path.split('/')))


def _bound_remote_files(path, entry):
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.remote_engines import remote_path_error

    original = json.loads(path.read_text(encoding="utf-8"))
    binding = entry.resource_ref or {}
    workspace = (entry.engine_ref or {}).get("workspace")
    if (not isinstance(original, dict) or type(original.get("version")) is not int or original["version"] != 1
            or not isinstance(original.get("entries"), list) or type(original.get("complete")) is not bool
            or binding.get("workspace_kind") != "directory" or binding.get("strategy") != "direct"
            or original.get("isolation") != "live" or not isinstance(original.get("scopePaths"), list)
            or original["scopePaths"] != binding.get("scopePaths", [])
            or remote_path_error(workspace, home_ok=False)
            or any(remote_path_error(original.get(key), home_ok=False)
                   or normpath(original[key]) != normpath(workspace) for key in ("sourceRoot", "executionRoot"))):
        raise ClaudexorUnavailable("artifact_integrity_error", "The file manifest differs from the recorded remote workspace.")
    seen = set()
    for row in original["entries"]:
        if not isinstance(row, dict) or not _manifest_relative(row.get("path")) or row["path"] in seen:
            raise ValueError("invalid directory manifest entry")
        seen.add(row["path"])
        for side in ("before", "after"):
            state = row[side] if side in row else False
            if state is None or (side == "before" and state == "unknown"):
                continue
            if not isinstance(state, dict) or state.get("kind") not in ("file", "directory", "symlink"):
                raise ValueError("invalid directory file state")
            if state["kind"] != "file":
                continue
            sha, size = state.get("sha256"), state.get("sizeBytes")
            if (not isinstance(sha, str) or not re.fullmatch(r"sha256:[a-f0-9]{64}", sha)
                    or type(size) is not int or size < 0
                    or ((side == "after" or "artifactPath" in state)
                        and not _manifest_relative(state.get("artifactPath")))):
                raise ValueError("invalid directory file reference")
    return original


def retain_remote_files_product(gateway, entry, product, capture, budget, drive):
    """Return verified artifact bytes for this live directory manifest, not an inventory of all remote edits: each
    file a row of the task's container on ``drive`` (``_keep``), the listing a loose file in ``capture``."""
    from ouroboros.delegate_registration_policy import evidence_only
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.secret_masking import installation_secret_bytes

    spent = budget.spent
    files, original = [], {}
    result = {"kind": "files", "files": files, "complete": False}
    try:
        source, digest = _files_manifest_ref(product)
        if not _manifest_relative(source):
            raise ValueError("invalid directory manifest reference")
        cap = capture / "files" / digest
        result["manifest_sha256"] = digest
        secrets = installation_secret_bytes() if evidence_only(entry) else ()

        def check(path):
            original.update(_bound_remote_files(path, entry))

        raw = _download(gateway, entry.run_id, source, cap / "engine-files-manifest.json", {"sha256": digest},
                        secrets=secrets, budget=budget, check_manifest=check)
        if "reason" in raw:
            result["unread"] = raw["reason"]
        else:
            files.append(raw)
            records, gaps = _fetch_manifest_files(gateway, entry.run_id, original, cap, secrets=secrets,
                                                   direct=True, budget=budget, store=(drive, entry.task_id))
            files.extend(records)
            result.update(scope_paths=original["scopePaths"], manifest_complete=original["complete"], gaps=gaps,
                          complete=original["complete"] and not gaps)
            if not result["complete"]:
                result["unread"] = "incomplete_return"
    except (ClaudexorUnavailable, OSError, ValueError, RecursionError) as exc:
        result["unread"] = str(getattr(exc, "code", "") or type(exc).__name__)
    result["bytes"] = budget.spent - spent
    return result


def copy_note(manifest):
    """What a folder copy's capture says of itself, whatever applies did since: which bytes it keeps and how to compare
    them. It states no delivery: what applies wrote or may have left unfinished is custody's and the integration
    answers', never this note (one an earlier capture saved, "not applied", may be false after any apply)."""
    gaps = manifest.get("gaps") or []
    return ("This capture keeps only the files listed in file_outputs, the engine's manifest among them when kept: "
            "compare each with its source_path in the target (side \"after\" holds the run's bytes, \"before\" the "
            "captured preimage). "
            + (f"Entries listed in gaps ({len(gaps)}) have no bytes kept here, each with its reason. " if gaps else "")
            + "It records no apply: what earlier applies delivered or may have left unfinished is in this run's "
            "integration answers.")


def capture_directory_result(drive, entry, gateway, *, publish=True):
    """Capture observed terminal work independently of its pending money record.

    A finished run whose engine reports no file work product is captured ready, never retried
    on later sweeps: as ``no_changes`` after success, otherwise as an absent work product whose
    changes, if any, were not captured (Apply applies nothing; Reject releases the copy).
    One capture fetches each content identity (digest and size) once: every file side keeps
    its own row, and a later side with the same identity names the first verified file.
    A local run keeps each file as a ``delegated_capture`` row of the run in the task's container at its
    own address, a row that holds its identity reused with nothing read (``_keep``); a file still unchanged
    in its folder is read there, verified, else the engine's copy (``_local_source``). The listing and this
    record stay loose, as do a remote folder copy's files and a local investigation copy's, whose results
    are published from them (``delegate_folder_results``); a reader reads a loose file first, then the
    container. Modes stay in the exact engine manifest.
    """
    if not entry.settled and entry.terminal_state not in custody.TERMINAL_STATES:
        raise ValueError("the directory run has not completed")
    from ouroboros import delegate_folder_results as results
    cap_dir = custody.delegated_capture_dir(drive, entry.task_id, entry.run_id)
    manifest_path = cap_dir / "workspace_patch.json"
    if entry.patch_captured and manifest_path.is_file():
        raw = manifest_path.read_bytes()
        saved = json.loads(raw.decode("utf-8"))
        if not results.published_capture(entry, cap_dir, raw):  # a folder copy's published results are task files
            releases = results.release_view(drive, entry)  # one read of them for this pass
            for record in {(row["name"], row.get("sha256"), row.get("size")): row for row in saved.get("file_outputs", [])
                           }.values():  # each physical file once: a later side of the same identity names it too
                kept = cap_dir / record["name"]
                if results.released_copy(drive, entry, kept, releases):  # freed: not read
                    continue
                if os.path.lexists(kept):  # loose first: an older capture's file, or one a damaged container left
                    stream_artifact_file(kept, expected=record)
                elif not _container_call(tss.verify_source_sha256, drive, entry.task_id, kept, record["sha256"],
                                         record["size"]):
                    raise FileNotFoundError(f"the capture keeps no file of its recorded identity: {kept}")
        return saved
    from ouroboros.execution_domain import run_store_refusal

    if refusal := run_store_refusal(gateway, entry):  # only a new read needs the engine, not a retained capture
        raise refusal
    detail = gateway.get_run(entry.run_id)
    product = detail.get("workProduct") or {}
    if product.get("kind") != "files":
        # The engine's answer for a finished run is final, never a capture to retry every
        # sweep pass. Only a successful run without a file work product made no changes;
        # after any other end the absence proves nothing, and the note says so.
        state = str((detail.get("summary") or {}).get("state") or entry.terminal_state or "")
        succeeded = state in custody.SUCCEEDED_STATES
        note = ("The finished run produced no file work product: it made no changes to capture." if succeeded else
                f"The run ended {state or 'without success'} and published no file work product: "
                "changes, if any, were not captured."
                + (" In-place effects, if any, are already in the folder." if entry.resource_ref["strategy"] == "direct" else ""))
        manifest = {
            "schema_version": 1, "capture_kind": "engine_directory", "status": "ready", "no_changes": succeeded,
            "work_product": "absent", "workspace_root": "", "authority_target_root": entry.target_root,
            "engine_manifest": None, "engine_manifest_sha256": "", "complete": succeeded, "scope_paths": None,
            "strategy": entry.resource_ref["strategy"], "file_outputs": [], "apply_state": None, "note": note,
        }
        cap_dir.mkdir(parents=True, exist_ok=True)
        if succeeded and (way := results.RemoteReturn.of(entry, cap_dir, drive)):
            way.settle(entry.invocation_id, [], state="no_changes")  # its card: nothing changed, nothing owed
        atomic_write_json(manifest_path, manifest, trailing_newline=True)
        if publish:
            custody.record_patch_captured(drive, entry, status="ready", sha256="", capture_dir=str(cap_dir),
                                         execution_root="", no_changes=succeeded)
        return manifest
    source, digest = _files_manifest_ref(product)
    raw_path = cap_dir / results.LISTING
    from ouroboros.delegate_registration_policy import evidence_only
    from ouroboros.secret_masking import installation_secret_bytes
    secrets = installation_secret_bytes() if evidence_only(entry) else ()
    way = results.RemoteReturn.of(entry, cap_dir, drive)  # a remote folder copy's way home, else None
    listing = partial(_download, gateway, entry.run_id, source, raw_path, {"sha256": digest}, secrets=secrets)
    raw = way.listing(raw_path.name, listing) if way else listing()
    if "reason" in raw:
        status, gaps = results.settled_gaps(entry, [{"path": raw_path.name, **raw}], listing=True)
        manifest = {"schema_version": 1, "capture_kind": "engine_directory", "status": status, "gaps": gaps,
                    "file_outputs": [], "complete": False, "scope_paths": None, "workspace_root": "",
                    "strategy": entry.resource_ref["strategy"], "engine_manifest_sha256": digest}
        if way:
            way.settle(entry.invocation_id, None, final=gaps)  # no listing: it names nothing, unless gone
        atomic_write_json(manifest_path, manifest, trailing_newline=True)
        if publish:
            custody.record_patch_captured(drive, entry, status=status, sha256=digest, capture_dir=str(cap_dir))
        return manifest
    original = json.loads(raw_path.read_text(encoding="utf-8"))
    source_root = entry.resource_ref.get("source_root") or entry.target_root  # a staged folderless input copy
    if (original.get("version") != 1 or not original.get("executionRoot")
            or (normpath(str(original.get("sourceRoot") or "")) != way.source if way
                else _settled(original.get("sourceRoot") or "") != _settled(source_root))
            or not isinstance(original.get("entries"), list)):
        raise ValueError("engine directory manifest has an invalid source or execution binding")
    if way and not all(isinstance(row, dict) and _manifest_relative(row.get("path")) for row in original["entries"]):
        raise ValueError("invalid directory manifest entry")  # another host's names stay relative, as a workspace's do
    direct = entry.resource_ref["strategy"] == "direct"
    if original.get("isolation") != ("live" if direct else "envelope"):
        raise ValueError("engine directory strategy differs from the recorded request")
    if not direct and original.get("complete") is not True:
        raise ValueError("the selected execution copy was not completely captured")
    if way:
        file_records, gaps = _fetch_manifest_files(gateway, entry.run_id, original, cap_dir, secrets=secrets,
                                                   direct=direct, way=way)
    else:  # a local run: a still unchanged source file is read in its folder in place of the engine's copy
        file_records, gaps = _fetch_manifest_files(
            gateway, entry.run_id, original, cap_dir, secrets=secrets, direct=direct, source_root=source_root,
            store=None if results.folder_evidence(entry) else (drive, entry.task_id),
        )
    records = [raw, *file_records]
    status, gaps = results.settled_gaps(entry, gaps)
    if way:  # the complete listing's every path: come home, a final gap (withheld once marked) or a debt
        way.settle(entry.invocation_id, file_records, final=gaps)
    manifest = {
        "schema_version": 1, "capture_kind": "engine_directory", "status": status,
        **({"gaps": gaps} if gaps else {}),
        "workspace_root": original["executionRoot"], "authority_target_root": entry.target_root,
        "engine_manifest": raw, "engine_manifest_sha256": digest,
        "complete": original.get("complete") and not gaps, "scope_paths": original.get("scopePaths"),
        "strategy": entry.resource_ref["strategy"], "file_outputs": records,
        "apply_state": (product.get("meta") or {}).get("apply_state"),
        "note": ("Direct effects are already in the source folder; no separate apply or full rollback."
                 if direct else copy_note({"gaps": gaps})),
    }
    atomic_write_json(manifest_path, manifest, trailing_newline=True)
    if publish:
        custody.record_patch_captured(drive, entry, status=manifest["status"], sha256=digest,
                                     capture_dir=str(cap_dir), execution_root=original["executionRoot"])
    return manifest


def directory_capture_block(drive, entry, manifest):
    """The capture's projection. A copy's note is read from its kept bytes now (``copy_note``), never the note its
    capture saved: an earlier one said "not applied", which an apply since may have made false."""
    from ouroboros.delegate_folder_results import published_ref
    from ouroboros.delegate_registration_policy import INVESTIGATION_NOTE, evidence_only

    copy = manifest["strategy"] != "direct" and not manifest.get("no_changes") and manifest.get("work_product") != "absent"
    cap_dir = custody.delegated_capture_dir(drive, entry.task_id, entry.run_id)
    return {"status": manifest["status"], "capture_kind": "engine_directory",
            "sha256": manifest.get("engine_manifest_sha256", ""),
            **({"no_changes": manifest["no_changes"]} if "no_changes" in manifest else {}),
            "execution_root": manifest["workspace_root"], "authority_target_root": entry.target_root,
            "manifest_artifact": str(cap_dir / "workspace_patch.json"),
            "manifest_read": {"root": "artifact_store", "path": f"delegated_runs/{cap_dir.name}/workspace_patch.json"},
            **published_ref(entry, cap_dir),  # a folder copy's results as task files, once published
            "file_outputs": manifest["file_outputs"], "patch_artifact": None,
            **({"gaps": manifest["gaps"]} if manifest.get("gaps") else {}),
            "retained_bytes": sum({f["path"]: f["size"] for f in manifest["file_outputs"] if f.get("side")}.values()),
            "complete": manifest["complete"], "scope_paths": manifest["scope_paths"],
            "strategy": manifest["strategy"],
            "note": INVESTIGATION_NOTE if evidence_only(entry) else (copy_note(manifest) + (
                " The capture file at manifest_read still holds the note an earlier version saved with it (that the "
                "copy was not yet applied then): the capture's history, never this copy's delivery."
                if manifest.get("note") not in (None, copy_note(manifest)) else "")) if copy else manifest["note"]}
