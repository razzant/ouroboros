"""Directory work products use the engine's existing capture and delivery owner.

The host retains complete immutable artifact bytes and ordinary run custody. It
does not make a second execution copy, invent a Git baseline, or apply files itself.
An explicit ``workspace="in_place"`` Git writer, which works in its starter's own
folder and so has nothing to capture, is recognized and projected here too (with a run
that worked in a declared remote workspace: ``worked_in_place_block``), as is whether a
task's direct writers of a folder may still be live.

Applying a copy (``integrate_directory_result``): the engine journals each apply and discard under
its Idempotency-Key and answers that key again with its first outcome. A lost reply, an engine that
could not record the run's state, or an answer whose record could not be saved keeps an apply's intent
open: only its recorded request under its key settles it, or an acknowledged reject has the engine
discard what it still holds, keeping whatever that apply wrote. A confirmed refusal is recorded with its
receipt, what it wrote, what it may have left half made and the folders it may have made; it alone spends
its key. A partial delivery records every change its selection covered, those found in place included.
A later explicit apply sends only changes no earlier apply delivered, whatever the target now holds, and
holds back for comparison a half-made change and what lies under it, a folder an apply may have made, a
change whose writing would make again a folder an apply delivered or may have made that is missing now
(the engine makes every missing folder above what it writes), a change below a file or link of the original
whose own change is not sent with it (the engine checks a request on a copy of the original), and a folder
entry above any of these (``apply_plan``). After a recorded apply, a refusal that wrote nothing included, it also
holds back a change below a link of the original and the folder entries above it, as the engine reads no path
through a link; a first apply sends its selection as given. What a refused apply found
in place only the engine's delivery record names, read as the engine wrote it
(``engine_delivered``). Older hosts named neither what a refusal wrote nor what a partial delivery found in
place, nor kept an open intent's request: such a copy sends no apply (``older_apply``) unless each partial
delivery's key proves its request (``older_covered``); its files stay readable and reject stays available.
If the engine answers a discard that nothing of the run is left (``_nothing_held``) and the run detail
shows this exact manifest wholly applied (``delivered_before``), reject closes the copy as applied; a
discard the journal answered for good is asked again under a new key, any other under the same key.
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
from hashlib import sha256
import subprocess

from ouroboros import delegate_custody as custody, task_source_store as tss
from ouroboros.artifact_storage import temporary_sibling
from ouroboros.configured_subagents import SESSION_ACCESS_PROFILES
from ouroboros.artifacts import stream_artifact_file, task_artifact_dir_path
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


IN_PLACE = "in_place"  # a Git writer its starter put directly in its own write root (owner 25.10, Q2-A)


def in_place_ref():
    return {"workspace_kind": "git", "strategy": IN_PLACE}


def is_in_place_run(record) -> bool:
    """A custody entry, request row or invocation record of an explicitly in-place Git writer."""
    ref = record.get("resource_ref") if isinstance(record, dict) else getattr(record, "resource_ref", None)
    return isinstance(ref, dict) and ref.get("workspace_kind") == "git" and ref.get("strategy") == IN_PLACE


def live_direct_writers(root, task_id, target) -> list:
    """Why TASK_ID may still be writing TARGET, read once from current custody: each of its own runs that writes a
    folder directly (an ``in_place`` Git writer or a ``direct`` folder run) at TARGET or at no recorded target and
    whose end custody does not prove, and each such start still pending. Only ``settled`` (SETTLED, written after the
    engine reported a terminal state, or CLOSED_ABSENT, the owning store's proven absence) or a sourced observation of
    a terminal state proves it. An unreadable read is itself the answer; a run an earlier kill left unreconciled
    counts only while custody still shows it so."""
    from ouroboros.delegate_custody_current import task_snapshot
    from ouroboros.workspace_copies import same_directory

    def writes_target(record, where) -> bool:
        ref = record.get("resource_ref") if isinstance(record, dict) else getattr(record, "resource_ref", None)
        shape = (ref.get("workspace_kind"), ref.get("strategy")) if isinstance(ref, dict) else ()
        return shape in (("git", IN_PLACE), ("directory", "direct")) and (not where or same_directory(where, target))

    try:
        snapshot = task_snapshot(root, task_id)
    except Exception as exc:  # a store that cannot answer leaves every such writer unknown
        return [f"its delegated custody is unreadable ({type(exc).__name__})"]
    return [*(f"run {rid}" for rid, entry in snapshot["runs"].items()
              if writes_target(entry, entry.target_root or entry.execution_root)
              and not (entry.settled or entry.terminal_source and entry.terminal_state in custody.TERMINAL_STATES)),
            *(f"start {request.get('invocation_id') or 'unknown'}" for request in snapshot["pending"]
              if writes_target(request, request.get("target_root") or request.get("execution_root")))]


def in_place_refusal(authority, selector_root, workspace, mode, strategy, scope_paths):
    """The shape rule for ``workspace``: only a Git writer may work in place."""
    from ouroboros.delegate_shared import _fail

    if workspace in (None, "", "copy"):
        return None
    reason = ("workspace must be 'copy' or 'in_place'" if workspace != IN_PLACE else
              "a skill payload is always edited in its private snapshot" if selector_root else
              "an evidence-only investigation or a read-only run never writes your folder"
              if authority.investigation or authority.access == "readonly" or mode in ("ask", "plan") else
              "directory options apply to ordinary folders; use directory_strategy='direct' there"
              if not default_shaped_directory_options(strategy, scope_paths) else "")
    return _fail("delegate_start", "workspace_in_place_unavailable",
                 f"workspace='in_place' was refused: {reason}. Nothing was started.", definitely_unrun=True) if reason else None


def in_place_start(adopted_copy, target_root, service=None):
    """(snapshot, refusal, resource_ref, binding) for an in-place Git writer: no copy is made.
    ``service`` makes its disposable scratch (``subagent_work_order.session_service_directories``),
    called only once the start is accepted, so a refusal leaves nothing behind."""
    from ouroboros import work_domain
    from ouroboros.delegate_shared import _fail
    from ouroboros.delegate_start_instructions import in_place_binding_instruction

    if adopted_copy is not None or not work_domain.exists(Path(target_root) / ".git"):
        detail = ("this continuation resumes an undisposed private copy; continue it there (omit workspace)"
                  if adopted_copy is not None else "the write root is not a Git working tree; ordinary folders "
                  "use directory_strategy='direct'")
        return None, _fail("delegate_start", "workspace_in_place_unavailable",
                           f"workspace='in_place' was refused: {detail}. Nothing was started.", definitely_unrun=True), {}, ""
    return None, "", in_place_ref(), in_place_binding_instruction(target_root, service() if service else None)


def in_place_block(entry):
    """The terminal projection of an in-place run: nothing was captured and nothing is owed."""
    target = str(entry.target_root or entry.execution_root or "")
    return {"status": IN_PLACE, "capture_kind": IN_PLACE, "disposition": IN_PLACE, "execution_root": target,
            "authority_target_root": target, "patch_artifact": None, "manifest_artifact": None,
            "note": (f"This run worked directly in {target} by its starter's choice (workspace='in_place'): its edits "
                     "are already there. There is nothing to apply or reject; inspect them with vcs_read diff and undo "
                     "through git, which also reverts any uncommitted edit of your own there.")}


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
        where = (f"This request chose to work DIRECTLY in your write root {target_root} (workspace='in_place'), where "
                 "a writer's edits land as it makes them" if asked else f"This run works DIRECTLY in your write root "
                 f"{target_root}, as you chose (workspace='in_place'): its edits land there as it makes them")
        payload["note"] = (lead + where + ". Nothing is captured for apply or reject (integrate_delegated_patch refuses); "
                           "undo through git. Do not edit the same files meanwhile and do not start a second in-place "
                           "writer in this folder: their edits would mix. When this folder is the Ouroboros body, its "
                           "protected paths are not checked for this writer (the commit gate still checks them)."
                           + ("" if asked else " Use delegate_wait for its result.") + "\n" + receipt)
        return
    direct = resource_ref.get("strategy") == "direct"
    payload.update(authority_target_root=target_root,
                   execution_root=target_root if direct else None,
                   directory_strategy=resource_ref["strategy"], scope_paths=resource_ref["scopePaths"])
    payload["note"] = (
        lead
        + (("This request chose direct work in the selected folder, where effects land on site, without a full "
            "rollback promise. " if direct else "This request chose a separate copy of the selected inputs. ") if asked
           else ("This run writes directly in the selected folder; effects are already on site, without a full "
                 "rollback promise. " if direct else "The engine prepares a separate copy of the selected inputs; its "
                 "actual execution directory is not yet observed. ") + "Use delegate_wait for its complete file "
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
        named = " and ".join(name for name, off in (("directory_strategy", strategy not in (None, "direct")),
                                                     ("scope_paths", bool(scope_paths))) if off)
        return ("Directory options apply to ordinary folders; Git workspaces keep their snapshot contract. "
                f"Omit {named} for this Git workspace.")
    return ""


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


def blocked_geometry_refusal(ctx, authority, selector_root, strategy, scope_paths):
    """Typed pre-POST refusal for geometry this shape can never serve, else ``None``.

    A read-only child and a payload selector never open the ordinary-folder session,
    so a real geometry request is refused before the daemon call — the parent repairs
    it in one move at $0, and the refusal names that repair instead of recommending a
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
    if not (selector_root or getattr(authority, "access", "") not in SESSION_ACCESS_PROFILES):
        return None
    if default_shaped_directory_options(strategy, scope_paths):
        return None
    from ouroboros.delegate_evidence import record_start_blocked
    from ouroboros.delegate_shared import _fail

    record_start_blocked(ctx, str(getattr(ctx, "task_id", "") or ""), "directory_execution_unavailable")
    return _fail("delegate_start", "directory_execution_unavailable",
                 DIRECTORY_OPTIONS_NEED_WRITE, definitely_unrun=True)


def directory_execution_refusal(exc):
    """The typed pre-POST refusal of a folder start ``prepare_directory_execution`` refused. Only a folder its
    validation refused (``WorkspaceRootError``: missing, overlapping, or not its Git root) adds that the working
    folder was not prepared (``workspace_unprepared``); an engine without folder work, or options it cannot serve,
    are refused as before, without that word."""
    from ouroboros.delegate_shared import _fail
    from ouroboros.workspace_admission import WorkspaceRootError

    return _fail("delegate_start", "directory_execution_unavailable", str(exc), definitely_unrun=True,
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


def directory_execution(gateway, strategy=None, scope_paths=None):
    """Compile the already-authorized folder strategy against engine capability. A new start's request and its
    custody record carry each scope path as ``engine_scope_path`` spells it; a retry replays its recorded request."""
    kinds = gateway.agent_capabilities().get("mutability", {}).get("workspaceKinds", [])
    if "directory" not in kinds:
        raise ValueError("the serving engine does not support directory work products")
    strategy = strategy or "direct"
    if strategy not in {"direct", "copy"}:
        raise ValueError("directory_strategy must be direct or copy")
    if scope_paths is not None and (not isinstance(scope_paths, list) or any(
        not isinstance(path, str) or not path or Path(path).is_absolute()
        or ".." in Path(path).parts for path in scope_paths
    )):
        raise ValueError("scope_paths must contain relative paths within the selected folder")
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
    copies THAT host-prepared folder, recorded as ``source_root``, so the scratch itself is never the engine's
    source or a workspace. A scope narrower than that copy still holds the copy's explicit selection, every entry
    mandatory and named inside it: ``inputs.json`` and ``inputs/selected`` join the scope's own selectors, and
    nothing else of the copy does. A folder no private copy can serve tells an investigation its one repair, the
    explicit readonly lowering.
    """
    from dataclasses import replace
    from ouroboros.delegate_readonly_inputs import SELECTED_DIR
    from ouroboros.workspace_admission import WorkspaceRootError, child_source_hint, validate_workspace_root

    staged = getattr(inputs, "scope_root", "") or ""
    if authority.mode == "plan":
        if not default_shaped_directory_options(strategy, scope_paths):
            raise ValueError("Plan turns read the selected folder; choose directory geometry when starting an executor.")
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
    if investigation:
        # An evidence-only investigation (#1609) never writes the folder itself: it
        # works in the engine's private copy of the whole folder unless it names a scope.
        if strategy == "direct":
            raise ValueError("an investigation without write authority works in a private copy; "
                             "omit directory_strategy or choose copy")
        strategy, scope_paths = "copy", scope_paths or ["."]
        if staged and inputs.selected and "." not in {engine_scope_path(path) for path in scope_paths}:
            scope_paths = [*scope_paths, *(path for path in ("inputs.json", SELECTED_DIR) if path not in scope_paths)]
    options, reference = directory_execution(gateway, strategy, scope_paths)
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
        with temporary.open("xb") as sink:
            scan = SecretScan(secrets, sink)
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
                and (reused := _container_call(tss.reuse_source_by_sha, *store, destination,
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


def _ancestors(path):
    """The folder prefixes above PATH as the engine's selector rule reads them: ``a`` and ``a/b`` for ``a/b/c``."""
    parts = path.split("/")
    return ("/".join(parts[:end]) for end in range(1, len(parts)))


def _selects(path, chosen):
    """The engine's selector rule over the set CHOSEN: ``None`` selects everything, a selector its exact path and,
    as a folder prefix, everything under it."""
    return chosen is None or path in chosen or any(prefix in chosen for prefix in _ancestors(path))


def _chosen(paths):
    return None if paths is None else set(paths)


_COMPARED = {"file": ("sha256", "sizeBytes", "mode"), "directory": ("mode",), "symlink": ("target",)}


def _changed(row):
    """A recorded change as the engine's ``sameWorkspaceFile`` reads one: an unknown preimage always differs."""
    before, after = row.get("before"), row.get("after")
    if before == "unknown":
        return True
    if not isinstance(before, dict) or not isinstance(after, dict):
        return before != after  # a creation or a removal; no file on either side is no change
    names = _COMPARED.get(before.get("kind"))
    return before.get("kind") != after.get("kind") or names is None or any(before.get(n) != after.get(n) for n in names)


def _selection(paths):
    """A selection as an open intent records it: a repeat of it in another order is the same selection."""
    return None if paths is None else sorted(set(paths))


def _listed(paths, shown=20):
    """PATHS in prose, the first SHOWN of them and how many more."""
    paths = list(paths)
    return ", ".join(paths[:shown]) + (f" and {len(paths) - shown} more" if len(paths) > shown else "")


def _deliverable(entries, request):
    """The rows of the changes REQUEST lets the engine write (``deliverableWorkspaceChanges``): each recorded change
    its selectors select whose preimage is known; one whose preimage is unknown stays the engine's custody fact."""
    chosen = _chosen(request.get("paths"))
    return [row for row in entries if _changed(row) and row.get("before") != "unknown" and _selects(row["path"], chosen)]


def _touched(entries, request):
    """The paths REQUEST lets the engine change: each deliverable change it selects and, above one it writes, every
    folder, which the engine makes when it is missing then (``ensureTargetParents``), whatever the manifest said
    stood there. An unchanged entry beside them is never written, so its rights are not asked."""
    rights = set()
    for row in _deliverable(entries, request):
        rights.add(row["path"])
        if row.get("after") is not None:
            rights.update(_ancestors(row["path"]))
    return sorted(rights)


def _replaces(row):
    """Whether the engine removes ROW's original before its new state exists: a folder and a file or symlink trading
    places (``applyWorkspaceFiles``)."""
    before, after = row.get("before"), row.get("after")
    return (isinstance(before, dict) and isinstance(after, dict)
            and (before.get("kind") == "directory") != (after.get("kind") == "directory"))


def _stopped_at(receipt):
    """Where a refused delivery says it stopped: only a stop for want of room names its path (``refusal.paths``)."""
    refusal = receipt.get("refusal") if isinstance(receipt.get("refusal"), dict) else {}
    paths = refusal.get("paths") if refusal.get("code") == "space_insufficient" else None
    return [path for path in paths if isinstance(path, str)] if isinstance(paths, list) and paths else []


def unfinished_paths(receipt, entries, request):
    """``(uncertain, made)``: what a refused apply of REQUEST may have left by its RECEIPT, beyond what it wrote.

    Nothing when it changed nothing (``treeMutated`` false: it stopped before any write). Otherwise the change it was
    writing when it stopped (a stop for want of room names it; with no stop named, any unwritten change of REQUEST
    may be it) may have changed the target before failing: an exchange of a folder and a file removes its original
    first (``_replaces``: UNCERTAIN), a new folder may stand without its mode, and every folder above it may have
    been made (``ensureTargetParents``): MADE. A file's bytes are staged and renamed over their path, never half
    written."""
    if receipt.get("treeMutated") is not True:
        return [], []
    written, stopped = set(_written(receipt)), _stopped_at(receipt)
    rows = {row["path"]: row for row in _deliverable(entries, request) if row["path"] not in written}
    named = stopped if stopped and set(stopped) <= set(rows) else list(rows)
    made = {prefix for path in named for prefix in _ancestors(path)}
    made.update(path for path in named if rows[path].get("before") is None
                and (rows[path].get("after") or {}).get("kind") == "directory")
    return sorted(path for path in named if _replaces(rows[path])), sorted(made)


_KEPT = {"unfinished": "an earlier apply may have left it changed but incomplete",
         "under": "it lies under such a path",
         "made": "a new folder an earlier apply may have made: its own entry is never sent again",
         "gone": "a folder above it that an earlier apply delivered or may have made is missing now, and sending it "
                 "would make that folder again",
         "link": "a folder above it replaced a link: the engine reads no path through a link, and its check on a copy "
                 "of the original still holds that link, so sending it, with that folder or without, would refuse the "
                 "whole apply",
         "folder": "a folder entry the engine applies with everything under it, delivered or held-back files included",
         "baseline": "a folder above it replaced a file or link and is not sent with it: the engine checks each apply "
                     "on a copy of the original, where that file or link still stands, so sending it would refuse the "
                     "whole apply"}
COMPARE = ("Compare with the run's files (manifest_read; each file_outputs row with side \"after\" holds the run's bytes "
           "for its source_path) and write what you keep with your ordinary file tools.")


def kept_text(kept):
    """KEPT (path to its ``_KEPT`` reason) in words: what an apply holds back from the engine, and why."""
    return "Kept for comparison, never sent: " + "; ".join(
        f"{_listed([path for path, why in kept.items() if why == reason])} ({text})"
        for reason, text in _KEPT.items() if reason in kept.values()) + ". " + COMPARE


def _present(target, path, seen):
    """Whether PATH stands in the target folder now as a folder, every folder above it too: its own metadata through
    the work domain's reader, which follows no link (``work_domain.kind``); an unreadable one is not there."""
    from ouroboros import work_domain

    if path not in seen:
        parent = path.rpartition("/")[0]
        try:
            seen[path] = (not parent or _present(target, parent, seen)) and work_domain.kind(target / path) == "dir"
        except OSError:
            seen[path] = False
    return seen[path]


def apply_plan(entry, entries, paths, delivered=frozenset(), present=lambda path: False):
    """``(request, kept, refusal, standing)`` of a folder-copy apply of PATHS, selectors read as the engine reads them.

    A selector covering no recorded change is refused before any intent. Until an apply of this copy delivered
    something or may have changed the target unreported, the request carries the selection as given: a first apply's
    always; after refusals recorded with nothing written, any but one covering a change below a link of the original,
    which the engine refuses whole every time. After that it
    names only the selected changes still owed, never one an earlier apply delivered (``RunCustody.patch_applied_paths``
    and DELIVERED, what the engine's own record or a proven older request adds), whatever the target holds now. KEPT
    names, with its reason, each owed change held back: one an apply may have left unfinished (``unfinished_paths``)
    and every change under it; a new folder it may have made; a change whose writing would make again a folder an
    earlier apply delivered or may have made, missing now (PRESENT reads the target folder as it stands: the engine
    makes every missing folder above what it writes); a change below a link of the original, its own change sent or
    not: the engine reads no path through a link (``workspaceFilePath``), and its check copy still holds it; a folder
    entry above a delivered or kept path, which the engine applies with everything under it, so a link's own entry
    stays too; and a change below a file or link of the original whose own change is not sent with it: the engine
    checks a request on a copy of the original (``finalVerifyFiles``), cannot make that change there and would refuse
    every change beside it. The rest is sent; when nothing is left, nothing is sent.
    STANDING names the folders the request needs still there when it is sent (``integrate_directory_result`` checks
    them again before resending an open intent)."""
    chosen = _chosen(paths)
    changes = [row["path"] for row in entries if _changed(row) and _selects(row["path"], chosen)]
    covered = {*changes, *(prefix for path in changes for prefix in _ancestors(path))}
    if unmatched := [selector for selector in paths or () if selector not in covered]:
        return None, {}, ("⚠️ TOOL_ARG_ERROR (integrate_delegated_patch): paths names no recorded change: "
                          f"{', '.join(unmatched)}."), []
    delivered = {*entry.patch_applied_paths, *delivered}
    unfinished, made = (set(entry.patch_delivery.get(name) or ()) for name in ("uncertain", "made"))
    request = {"target": {"kind": "original_project"}, "mode": "apply"}
    rows, kept = {row["path"]: row for row in entries}, {}
    links = {path for path, row in rows.items()  # a link of the original: the engine reads no path through it
             if isinstance(row.get("before"), dict) and row["before"].get("kind") == "symlink"}
    linked = entry.patch_apply_refusals and any(links.intersection(_ancestors(path)) for path in changes)
    if not (delivered or unfinished or made or linked):
        return ({**request, "paths": list(paths)} if paths is not None else request), {}, "", []
    anchors = {*made, *delivered, *(prefix for path in delivered | unfinished | made for prefix in _ancestors(path))}
    for path in (path for path in changes if path not in delivered):
        prefixes = list(_ancestors(path))  # a made folder's own creation would make it again; any write, its parents
        if why := ("unfinished" if path in unfinished else "under" if unfinished.intersection(prefixes) else
                   "made" if path in made and rows[path].get("before") is None else
                   "gone" if rows[path].get("after") is not None and any(
                       prefix in anchors and not present(prefix) for prefix in prefixes) else
                   "link" if links.intersection(prefixes) else ""):
            kept[path] = why
    above = {prefix for path in delivered | set(kept) for prefix in _ancestors(path)}
    kept.update((path, "folder") for path in changes if path in above and path not in delivered and path not in kept)
    sent = {path for path in changes if path not in delivered and path not in kept}
    originals = {path for path, row in rows.items()  # a file or link in the original, as the engine's check copy holds
                 if isinstance(row.get("before"), dict) and row["before"].get("kind") != "directory"}
    kept.update((path, "baseline") for path in sent if rows[path].get("before") != "unknown"
                and any(prefix in originals and prefix not in sent for prefix in _ancestors(path)))
    request["paths"] = [path for path in changes if path not in delivered and path not in kept]
    if request["paths"]:
        return request, kept, "", sorted({prefix for path in request["paths"] if rows[path].get("after") is not None
                                          for prefix in _ancestors(path) if prefix in anchors})
    problem = (kept_text(kept) + " Nothing was sent; reject discards what remains without touching the target folder."
               if kept else "earlier applies already delivered every selected change; nothing was sent.")
    return request, kept, f"⚠️ TOOL_ARG_ERROR (integrate_delegated_patch): {problem}", []


def apply_attempt_key(entry, manifest_sha, request):
    """The Idempotency-Key a folder-copy apply of REQUEST sends: the body's digest and its attempt.

    The engine journals an apply under its key and answers that key again with its first outcome, a refusal
    included. Only a refusal recorded with its key spends it: after N of them the attempt is ``:N``, so a lost
    reply or a host stop before sending is resent under the same key, and a request after a recorded refusal
    is a new one. Every key this host mints names its attempt; an older host's names none (``older_apply``)."""
    return f"{_request_digest(entry, manifest_sha, request)}:{entry.patch_apply_refusals}"


def _request_digest(entry, manifest_sha, request):
    """The digest an apply key carries of its exact REQUEST (an older host's key is this digest alone)."""
    return sha256(json.dumps([entry.run_id, manifest_sha, request], sort_keys=True).encode()).hexdigest()


def older_covered(entry, manifest_sha, entries):
    """What older hosts' partial deliveries of this copy covered, or ``None`` when one's request is not proven.

    Such a delivery names only what it wrote. Its intent's key is the digest of its exact request, so a request whose
    digest matches is proven: the whole result, or exactly the files it wrote (as listed or sorted). An applied
    delivery covered every deliverable change it selected, those it found already in place included; for any other
    request what it found in place, and so what it delivered, is not known."""
    covered = set()
    for older in entry.patch_delivery.get("older") or ():
        for paths in (None, older["written"], sorted(older["written"])):
            request = {"target": {"kind": "original_project"}, "mode": "apply", **({} if paths is None else {"paths": paths})}
            if paths != [] and _request_digest(entry, manifest_sha, request) == older["key"]:
                covered.update(row["path"] for row in _deliverable(entries, request))
                break
        else:
            return None
    return covered


def older_apply(entry):
    """Why no apply of this folder copy may be sent, else "": an older Ouroboros applied it and kept no record of
    every file that delivered (``RunCustody.patch_apply_unknown``), or the open intent is one it recorded (its key
    names no attempt, and no request is kept beside it), whose request may never have reached the engine, so
    sending that key again could start it now. Either apply may have delivered a file that was changed or put back
    since, and another would write over it; only reading the copy and reject remain."""
    if entry.patch_apply_pending and (":" not in entry.patch_apply_key or not entry.patch_delivery.get("request")):
        return "that apply has no known outcome: its request may never have reached the engine"
    return ("its records do not name every file those applies delivered, written or found already in place"
            if entry.patch_apply_unknown else "")


def older_apply_refusal(entry, why, projection):
    """The answer to an apply ``older_apply`` stops: nothing is sent, and the copy's files are named for reading."""
    reject = "reject with acknowledge_ambiguous=true" if entry.patch_apply_pending else "reject"
    return (f"⚠️ INTEGRATE_DELEGATED_APPLY_AMBIGUOUS: an older Ouroboros started applying run {entry.run_id}'s copy "
            f"into {entry.target_root} before this update, and {why}. Another apply could write over a file that "
            "apply wrote and that was changed or put back since, so this copy sends no apply, acknowledged or not. "
            "Compare its files with the target instead: read manifest_read and its file artifacts (each file_outputs "
            "row with side \"after\" holds the run's bytes for its source_path) and write what you keep with your "
            f"ordinary file tools. {reject} discards what the engine still holds and removes or restores no file in "
            "the target. Nothing was sent now.\n" + json.dumps(projection, ensure_ascii=False, indent=2))


def pending_apply_refusal(entry):
    """The answer to anything but an acknowledged call while a folder-copy apply's outcome is unknown."""
    selection = entry.patch_delivery.get("selection")
    named = "the whole result" if selection is None else "paths " + _listed(selection)
    resend = ("An older Ouroboros recorded it, so it is not sent again: an acknowledged apply returns this "
              "copy's files to compare instead. " if older_apply(entry) else
              f"Call again with its exact selection ({named}) and acknowledge_ambiguous=true: the engine answers "
              "its recorded key from its journal, or applies it once if it never arrived. ")
    return (f"⚠️ INTEGRATE_DELEGATED_APPLY_AMBIGUOUS: an earlier apply of run {entry.run_id}'s copy into "
            f"{entry.target_root} has no known outcome; the engine may have written any of its selection. " + resend
            + "Or reject with acknowledge_ambiguous=true: the engine discards what it still holds, and nothing that "
            "apply wrote is removed or restored. Nothing was changed now.")


def unconfirmed_apply_text(entry, exc):
    """The answer to a folder-copy decision the engine never confirmed (an error or a lost reply)."""
    still = (" Its apply stays open under its key: an acknowledged call with the same paths selection asks the "
             "engine again, and an acknowledged reject discards what it still holds instead." if entry.patch_apply_pending else "")
    return (f"⚠️ INTEGRATE_DELEGATED_APPLY_UNCONFIRMED: {type(exc).__name__}: {exc}. "
            f"Retain this run; no replacement was started.{still}")


def _state_unrecorded(exc):
    """The engine's answer that it journaled this apply's receipt but could not record the run's state (HTTP 500
    ``delivery_state_unavailable``, ``files-apply-route.ts``): its context states that delivery's own facts, its
    path list bounded, and the same key answers the journaled receipt once the state is recorded."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    problem = getattr(exc, "problem", None)
    return (isinstance(exc, ClaudexorUnavailable) and exc.status_code == 500 and exc.code == "delivery_state_unavailable"
            and isinstance(problem, dict) and isinstance(problem.get("context"), dict))


def _written(receipt):
    """The paths an engine receipt says its delivery wrote (``appliedPaths``)."""
    paths = receipt.get("appliedPaths")
    return [path for path in paths if isinstance(path, str)] if isinstance(paths, list) else []


def fold_apply_row(entry, kind, row):
    """Custody's reduction of an apply intent and its answers, for replay and the live entry alike.

    PATCH_APPLY_STARTED opens the intent under its key, keeping a folder copy's exact request, selection and the
    folders that request needs standing (``patch_delivery``): only that request settles it. PATCH_APPLY_RESOLVED ends it; a refusal recorded with the
    intent's key spends that key. What an engine answer delivered accumulates: ``applied_paths`` it wrote and
    ``delivered_paths``, every change a delivered selection covered, those it found in place included. So does what a
    refusal may have left unfinished (``uncertain_paths``) or made (``made_paths``); a refusal that wrote part of its
    selection names no change it found in place, which only the engine's record then tells (``unread``). An older
    host's refusal names none of it, so what its applies delivered stays unknown (``RunCustody.patch_apply_unknown``);
    its partial delivery names only its writes, kept with its intent's key (``older``) until that key proves the
    request (``older_covered``). PATCH_DISCARD_REFUSED spends the discard key of its attempt, once."""
    facts = entry.patch_delivery
    if kind == custody.PATCH_DISCARD_REFUSED:
        attempt = int(facts.get("discards") or 0)
        if row.get("discard_attempt") == attempt and row.get("final", True):
            entry.patch_delivery = {**facts, "discards": attempt + 1}
        return
    if kind == custody.PATCH_APPLY_STARTED:
        entry.patch_apply_pending = True
        entry.patch_apply_key = str(row.get("apply_idempotency_key") or "")
        entry.patch_apply_by = str(row.get("applied_by_task_id") or "")
        intent = ({"request": row["apply_request"], "selection": row.get("apply_selection"),
                   **({"standing": row["apply_standing"]} if row.get("apply_standing") else {})}
                  if isinstance(row.get("apply_request"), dict) else {})
        entry.patch_delivery = {**{name: value for name, value in facts.items()
                                   if name not in ("request", "selection", "standing")}, **intent}
        return
    receipt = row["engine_receipt"] if isinstance(row.get("engine_receipt"), dict) else {}
    written = next((found for found in (row.get("applied_paths"), receipt.get("appliedPaths"))
                    if isinstance(found, list)), None)
    delivered = row.get("delivered_paths") if isinstance(row.get("delivered_paths"), list) else None
    key, reason = row.get("apply_idempotency_key"), row.get("reason")
    if reason == "engine_refused" and key and key == entry.patch_apply_key:
        entry.patch_apply_refusals += 1
    older = reason == "engine_partial_delivery" and delivered is None
    if reason == "engine_refused" and written is None:
        entry.patch_apply_unknown = True
    entry.patch_apply_pending = False
    entry.patch_applied_paths = sorted({*entry.patch_applied_paths, *map(str, written or []), *map(str, delivered or [])})
    lists = {name: [path for path in row.get(f"{field}_paths") or () if isinstance(path, str)]
             for name, field in (("uncertain", "uncertain"), ("made", "made"))}
    unread = reason == "engine_refused" and bool(written)
    if any(lists.values()) or unread or older:
        entry.patch_delivery = {**facts, **{name: sorted({*(facts.get(name) or ()), *paths}) for name, paths in lists.items()},
                                **({"unread": True} if unread else {}),
                                **({"older": [*(facts.get("older") or ()), {"key": entry.patch_apply_key,
                                                                            "written": list(map(str, written or []))}]}
                                   if older else {})}


def refused_apply_text(entry, written, receipt, recorded, doubts=((), ()), kept=None):
    """The answer to a confirmed engine refusal: what it wrote stays, what it may have left unfinished or made is held
    back (DOUBTS, ``unfinished_paths``), and only a recorded refusal opens a new attempt."""
    uncertain, made = doubts
    stay = (f"Before it stopped it wrote {len(written)} of the selected paths into {entry.target_root} "
            "(engine_receipt.appliedPaths); they stay there. " if written else "")
    half = (("The engine named no stop, so any unwritten change of this apply may be where it stopped. "
             if receipt.get("treeMutated") is True and not _stopped_at(receipt) else "")
            + (f"It may have left {_listed(uncertain)} changed but incomplete: such a change, every change under it and "
               "a folder entry above it are never sent again. " if uncertain else "")
            + (f"It may have made {_listed(made)}: a new folder of these is never sent again, and a change under one only "
               "while that folder stands. " if made else "") + (COMPARE + " " if uncertain or made else ""))
    step = ("Remove the cause the receipt names, then apply again: that new attempt sends only the changes no "
            "earlier apply delivered" + (", first reading from the engine's delivery record which selected files this "
            "one found already in place" if written else "") + "; reject discards what remains. " if recorded else
            "Its record could not be saved, so this apply stays open under its original key: repeat the same "
            "selection with acknowledge_ambiguous=true, which gets this refusal again and records it. ")
    return ("⚠️ INTEGRATE_DELEGATED_APPLY_REFUSED: the engine refused this apply and keeps the rest of the result. "
            + stay + half + step + (kept_text(kept) + " " if kept else "")
            + json.dumps({"run_id": entry.run_id, "engine_receipt": receipt}, ensure_ascii=False))


def _effect(entry, receipt, *, resent):
    """This call's typed file effect, the meta ``reviewable_effect_projection`` reads: only an engine receipt's own
    writes are evidence (``appliedPaths``, or ``treeMutated`` for a folder made or replaced before a path was
    completed); a receipt naming neither changed nothing, and no answer at all claims nothing. A RESENT key's
    receipt names its keyed attempt's writes, made on this send or on an earlier one whose reply was lost: they
    stand as that attempt's (``files_attempted``), never as a fresh write of this call (``files_changed`` null)."""
    written = _written(receipt)
    if not written and receipt.get("treeMutated") is not True:
        return {"target_files_changed": False}
    from ouroboros.tools.subagent_integration_delegated import _typed_transfer

    return _typed_transfer({"target_root": str(entry.target_root), "files_changed": len(written), "unindexed": []},
                           settled=not resent)


def _answer(ctx, text, effect, *, done):
    """TEXT published with EFFECT, this call's typed file effect; a decision not DONE stays an integration refusal."""
    from ouroboros.tools.tool_result import ToolResult, _publish_tool_result

    return _publish_tool_result(ctx, ToolResult("ok" if done else "blocked", "OK" if done else "INTEGRATION_BLOCKED",
                                                text, effect))


# The released discard route's own refusal when it holds neither a pending files result nor a kept source
# copy of the run (``run-discard.ts``), thrown without a typed code.
NOTHING_HELD = ("Only an unapplied copied files result or a kept stopped run can be discarded; "
                "direct effects remain in place")


def _nothing_held(exc):
    """Whether a discard's error is the engine's definite answer that it held nothing of this run to discard:
    HTTP 409 carrying ``NOTHING_HELD`` exactly, not marked retryable. The engine throws it untyped, so its wire
    code is a generic fallback (``invalid_request``, or ``delivery_failed`` when the same key replays it) that
    other failures share; its exact message is the one field that tells it apart. A lost reply, a 5xx, another
    409 (a kept source copy whose release failed, an interrupted or running delivery) or an answer without
    ``accepted`` is no such answer."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    problem = getattr(exc, "problem", None)
    return (isinstance(exc, ClaudexorUnavailable) and exc.status_code == 409 and str(exc) == NOTHING_HELD
            and not (isinstance(problem, dict) and problem.get("retryable") is True))


# What proves a discard key answered for good (``run-apply-routes.ts``, ``delivery-command.ts``): a failed command's
# replay (``delivery_failed``, at its stored status, 500 when it had none) or one interrupted by a restart; or a
# completed command's own result, a documented ``ControlRunDecisionResponse`` (its ``accepted`` and ``status``).
_FINAL = ("delivery_failed", "delivery_interrupted")
_DECIDED = ("applied", "requeued", "rejected", "unsupported", "discarded", "taken")


def _discard(gateway, drive, entry, base):
    """``(receipt, refusal)`` of the engine's discard of what it still holds for apply.

    The engine journals a decision under its Idempotency-Key and answers that key again with its first outcome, so
    the key names its attempt: BASE, then ``BASE:N`` after N answers proven final and recorded
    (``PATCH_DISCARD_REFUSED``). Only ``_FINAL`` codes and a documented decision result prove it. Any other answer
    leaves the next reject on the same key, never a second discard: a lost reply, a bare status, a command in progress
    or with an unsaved receipt, an unparsed 200, and an engine code of its own (EACCES, say), which 6.6.0 answers alike
    whether its command failed, is replayed or was refused before its journal took it, and no public route reads that
    command's outcome. The engine's definite answer that it held nothing (``_nothing_held``) is marked ``nothing_held``."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    attempt = int(entry.patch_delivery.get("discards") or 0)
    key = f"{base}:{attempt}" if attempt else base
    try:
        receipt = gateway.decide_run(entry.run_id, {"action": "discard"}, idempotency_key=key) or {}
        final = isinstance(receipt.get("accepted"), bool) and receipt.get("status") in _DECIDED
    except ClaudexorUnavailable as exc:
        receipt = {"error": f"{type(exc).__name__}: {exc}", **({"nothing_held": True} if _nothing_held(exc) else {})}
        final = exc.code in _FINAL
    except OSError as exc:
        receipt, final = {"error": f"{type(exc).__name__}: {exc}"}, False
    if receipt.get("accepted") is True and receipt.get("status") == "discarded":
        return receipt, ""
    recorded = final and custody._record(drive, entry, custody.PATCH_DISCARD_REFUSED, discard_attempt=attempt,
                                         final=True, engine_answer=receipt)
    step = ("That answer is final for its key: another reject sends a fresh discard. " if recorded else
            "That answer is final for its key, but its record could not be saved: another reject asks again under the "
            "same key, whose answer the engine repeats, and records it. " if final else
            "Another reject asks again under the same key, so the engine answers this request and never discards twice. ")
    return receipt, ("⚠️ INTEGRATE_DELEGATED_DISCARD_UNCONFIRMED: engine disposition was not confirmed; all results "
                     "remain retained. " + step + json.dumps({**receipt, "idempotency_key": key}, ensure_ascii=False))


def _rejected_note(entry):
    """What a reject leaves in the copy's target: it removes or restores nothing an earlier apply delivered or may have
    left unfinished."""
    delivered, unfinished = entry.patch_applied_paths, entry.patch_delivery.get("uncertain") or []
    unknown = entry.patch_apply_pending or entry.patch_apply_unknown or bool(entry.patch_delivery.get("older"))
    if not delivered and not unfinished and not unknown:
        return "Original effects are unchanged."
    return ((f"Reject removes or restores no file earlier applies delivered: {_listed(delivered)}. " if delivered else "")
            + (f"An earlier apply may have left {_listed(unfinished)} changed but incomplete; reject restores nothing "
               "there either. " if unfinished else "")
            + ("An earlier apply's outcome is not recorded: reject undoes nothing it wrote either. " if unknown else "")
            + "The engine discarded only what it still held for apply.")


def _engine_detail(gateway, entry, manifest):
    """The run's published summary (``GET /v2/runs/:id``) when its detail is this run's and its immutable work product
    names this copy's captured manifest, else ``None``. The delivery record beside that product is the same run's and,
    the product never changing, of that manifest."""
    try:
        detail = gateway.get_run(entry.run_id)
        summary, product = detail["summary"], detail["workProduct"]
        found, digest = summary["runId"], _files_manifest_ref(product, require_source=False)[1]
    except Exception:  # noqa: BLE001 - a detail that cannot be read or lacks a field is no record
        return None
    if found != entry.run_id or product.get("kind") != "files" or digest != manifest.get("engine_manifest_sha256"):
        return None
    return summary


DELIVERY_STATE = "final/delivery_state.yaml"  # the run's mutable delivery record (the engine's ``RunDeliveryState``)
# The plain scalars the engine's serializer types (``yaml`` 2.9.1, the YAML 1.2 core schema), in its order. Any other
# name it writes plain (``ON``, ``1_000``, ``1:20``, ``2026-11-29``) is a string there, as its own reader reads it back.
_CORE_SCALARS = (("null", r"~|[Nn]ull|NULL|"), ("bool", r"[Tt]rue|TRUE|[Ff]alse|FALSE"),
                 ("int", r"0o[0-7]+|[-+]?[0-9]+|0x[0-9a-fA-F]+"),
                 ("float", r"[-+]?\.(?:inf|Inf|INF)|\.nan|\.NaN|\.NAN"
                           r"|[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)[eE][-+]?[0-9]+|[-+]?(?:\.[0-9]+|[0-9]+\.[0-9]*)"))
# NEL, LS and PS: PyYAML's YAML 1.1 reader breaks a line at each, as at CR and LF. In the engine's YAML 1.2 each is one
# character of the text, which its serializer writes literally (NEL inside double quotes, LS and PS plain too): read as
# a break, NEL folds into a space or a newline and the white beside each is dropped, so one name would read as another.
_YAML11_BREAKS = "\x85\u2028\u2029"
# A \u or \U0000 escape of a private-use character (U+E000..U+F8FF), from which ``_engine_yaml`` picks stand-ins.
_PRIVATE_ESCAPE = r"\\(?:u|U0000)([Ee][0-9A-Fa-f]{3}|[Ff][0-8][0-9A-Fa-f]{2})"


def _engine_yaml(text):
    """TEXT typed as the engine types what it wrote (``_CORE_SCALARS``), never by ``yaml.safe_load``'s YAML 1.1 rules,
    which make booleans, dates and numbers of such names or fail on ``<<`` and ``=``. White space inside a line is a
    space or a tab, as in the engine's YAML 1.2: a name it writes plain keeps its inner tab, which PyYAML's own scanner
    refuses in any plain scalar. Only a line feed or a carriage return breaks a line there: while PyYAML reads, each
    ``_YAML11_BREAKS`` character stands as a private-use one the text neither holds nor spells as an escape, and every
    string read gets it back, so a name holding one is that name, never a neighbour it would fold into."""
    import re
    import yaml

    class Core(yaml.SafeLoader):
        yaml_implicit_resolvers = {}

        def scan_plain_spaces(self, indent, start_mark):
            length = 0
            while self.peek(length) in " \t":
                length += 1
            white = self.prefix(length)
            self.forward(length)
            folded = super().scan_plain_spaces(indent, start_mark)  # a line break folds, dropping the white before it
            return [white] if white and folded == [] else folded

    for tag, pattern in _CORE_SCALARS:
        Core.add_implicit_resolver(f"tag:yaml.org,2002:{tag}", re.compile(f"^(?:{pattern})$"), None)
    text = text.decode("utf-8") if isinstance(text, bytes) else text  # the engine writes its record in UTF-8
    odd = [char for char in _YAML11_BREAKS if char in text]
    if not odd:
        return yaml.load(text, Loader=Core)
    used = set(text) | {chr(int(code, 16)) for code in re.findall(_PRIVATE_ESCAPE, text)}
    free = [char for char in map(chr, range(0xE000, 0xF900)) if char not in used][:len(odd)]
    if len(free) < len(odd):
        raise ValueError("no private-use character is free to stand for a line separator the engine wrote")
    back = str.maketrans(dict(zip(free, odd)))

    def restored(value):
        if isinstance(value, str):
            return value.translate(back)
        if isinstance(value, list):
            return [restored(item) for item in value]
        if isinstance(value, dict):
            return {restored(key): restored(item) for key, item in value.items()}
        return value

    return restored(yaml.load(text.translate(str.maketrans(dict(zip(odd, free)))), Loader=Core))


def engine_delivered(gateway, entry, manifest, entries):
    """The recorded changes the engine's own delivery record says applies of this copy delivered, else ``None``.

    That record accumulates each delivery's coverage of the manifest (``RunDeliveryState.appliedPaths``): what it wrote
    and what it found already holding the run's result, which no answer on the wire names. It is read through the
    run-artifact route once the run detail binds it to this run and manifest (``_engine_detail``) and read as the
    engine wrote it (``_engine_yaml``). A record that cannot be read or parsed (the route serves at most 4 MiB of
    text, masking secret-shaped text), names a path that is no deliverable change of this manifest or leaves out one
    this copy's answers named delivered, is none."""
    if _engine_detail(gateway, entry, manifest) is None:
        return None
    try:
        record = _engine_yaml(gateway.get_run_artifact(entry.run_id, DELIVERY_STATE))
    except Exception:  # noqa: BLE001 - an unread or unparsable record is no record
        return None
    paths = record.get("appliedPaths") if isinstance(record, dict) else None
    deliverable = {row["path"] for row in _deliverable(entries, {})}
    # Whole or none: every name a deliverable change of exactly this manifest (the route masks secret-shaped text,
    # so a name it rewrote is no name of it) and every change this copy's own answers named delivered among them.
    if (not isinstance(paths, list) or not all(isinstance(path, str) and path in deliverable for path in paths)
            or not set(entry.patch_applied_paths) <= set(paths)):
        return None
    return frozenset(paths)


def unread_refusal(entry):
    """The answer to an apply that would rest on the engine's delivery record while that record cannot be read."""
    return (f"⚠️ INTEGRATE_DELEGATED_DELIVERY_UNREAD: a refused apply of run {entry.run_id}'s copy wrote part of its "
            "selection, and which of its other selected files it found already holding the run's result only the "
            f"engine's delivery record of that run names ({DELIVERY_STATE}), which could not be read now. Another "
            "apply could write over such a file after it was changed or put back, so nothing was sent. Apply again "
            "once the engine serves that record; reject discards what remains and removes or restores no file in the "
            "target.")


def delivered_before(gateway, entry, manifest):
    """The engine's own record that earlier applies delivered this copy's whole captured manifest, else ``None``.

    Read fresh from the published run detail bound to this run and manifest (``_engine_detail``): its
    ``summary.result.applyState`` is applied, which the engine records for a files result only once every
    deliverable change of that manifest is applied. A refused discard, the capture's saved snapshot, another run or
    manifest, an unreadable detail or a narrower delivery is no such record. It sends nothing and reads no target file."""
    state = (((_engine_detail(gateway, entry, manifest) or {}).get("result")) or {}).get("applyState")
    if state not in {"applied", "applied_review_blocked"}:
        return None
    return {"source": "engine_run_detail", "apply_state": state, "manifest_sha256": manifest["engine_manifest_sha256"]}


DELIVERED_BEFORE = ("The engine answered that it held nothing of this run left to discard, and its run detail shows "
                    "the whole captured file manifest applied by an earlier apply. No apply was sent, and nothing was "
                    "discarded or written now; no file in the target is removed or restored. The host record of this "
                    "copy is closed as applied.")


def integrate_directory_result(ctx, entry, decision, reason, gateway, *, acknowledge_ambiguous=False,
                               paths=None, orphan=False, admission_check=None, prepared=None):
    """Use engine CAS/disposition, retaining unknown effects under the same host intent.

    An unknown apply outcome is reconciled only under its recorded request and key, or discarded by an
    acknowledged reject, which keeps whatever it wrote; a confirmed refusal is recorded with its receipt, its
    writes and what it may have left unfinished, and a later explicit apply is a new attempt for what remains
    (``apply_plan``, ``apply_attempt_key``). A copy an older host applied without such records sends no apply
    (``older_apply``). When the engine answers a reject that it holds nothing of the copy left to discard, only
    its record of the whole delivery closes it (``_nothing_held``, ``delivered_before``).
    Each answer publishes this call's typed file effect (``_effect``). A run that worked in a declared remote
    workspace is answered as its collection projects it (``worked_in_place_block``, refused as a Git run's explicit
    disposition refuses it): its work is on that host, so no local file is captured, read, applied or discarded."""
    drive = custody.custody_root(ctx)
    if (remote := worked_in_place_block(drive, entry, gateway)) is not None:
        from ouroboros.tools.subagent_integration_delegated import _capture_failed_refusal

        return _capture_failed_refusal(entry.run_id, str(remote.get("status") or ""), str(remote.get("note") or ""),
                                       "After fixing that cause, call again." if remote.get("retry") == "transient"
                                       else "")
    prepared = not entry.patch_captured if prepared is None else prepared
    try:
        manifest = capture_directory_result(drive, entry, gateway)
        original = None
        if decision == "apply" and manifest.get("engine_manifest") and manifest["strategy"] != "direct":
            cap_dir = custody.delegated_capture_dir(drive, entry.task_id, entry.run_id)
            original = json.loads((cap_dir / manifest["engine_manifest"]["name"]).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return (f"⚠️ INTEGRATE_MANIFEST_UNREADABLE: {type(exc).__name__}: {exc}. "
                "No request was submitted by this call; retained work and any earlier apply intent remain unresolved.")
    from ouroboros.delegate_shared import orphan_apply_target_ok
    active, target = Path(ctx.active_repo_dir()).resolve(), Path(entry.target_root).resolve()
    if decision == "apply" and not (orphan_apply_target_ok(target, active) if orphan else active == target):
        return "⚠️ INTEGRATE_DELEGATED_TARGET_MISMATCH: the run belongs to another folder."
    if paths is not None and (not isinstance(paths, list) or not paths or any(not isinstance(path, str) or not path for path in paths)):
        return "⚠️ TOOL_ARG_ERROR (integrate_delegated_patch): paths must be a nonempty list of captured file paths."
    if admission_check and (refusal := admission_check()):
        return refusal
    from ouroboros.tools.subagent_integration_delegated import prepared_capture_inspection
    from ouroboros.delegate_collection import capture_projection

    copies = not manifest.get("no_changes") and manifest.get("work_product") != "absent" and manifest["strategy"] != "direct"
    if inspection := prepared_capture_inspection(entry.run_id, decision, copies,
                                                 lambda: capture_projection(drive, entry, reader_task_id=ctx.task_id),
                                                 prepared=prepared):
        return inspection
    receipt, effect, note = {}, {"target_files_changed": False}, "Original effects are unchanged."
    absent = manifest.get("work_product") == "absent" and not manifest.get("no_changes")
    if absent and decision == "apply":
        # An unsuccessful run's missing work product is not "no changes": nothing is applied
        # and the engine copy is kept; Reject is the disposition that releases it.
        return ("⚠️ INTEGRATE_DELEGATED_NOTHING_CAPTURED: " + manifest["note"]
                + " Nothing was applied and the engine copy is kept; reject the run to release it.")
    if manifest.get("no_changes") or absent:
        # Nothing to apply or undo; an envelope copy is still discarded so the engine releases it.
        if manifest["strategy"] != "direct":
            receipt, refusal = _discard(gateway, drive, entry, sha256(f"discard:{entry.run_id}:no_changes".encode()).hexdigest())
            if refusal:
                return refusal
        disposition = "applied" if decision == "apply" else "rejected"
    elif decision == "reject":
        if manifest["strategy"] == "direct":
            return "⚠️ INTEGRATE_DIRECTORY_ALREADY_APPLIED: direct effects remain in the folder; rejecting a report cannot undo them."
        if entry.patch_apply_pending and not acknowledge_ambiguous:  # an unknown outcome is discarded only deliberately
            return pending_apply_refusal(entry)
        note = _rejected_note(entry)  # before the disposition closes an open intent
        key = sha256(f"discard:{entry.run_id}:{manifest['engine_manifest_sha256']}".encode()).hexdigest()
        receipt, refusal = _discard(gateway, drive, entry, key)
        disposition = "rejected"
        if refusal:
            # Only both engine facts close it, as a whole delivery whose reply or receipt was lost, an open intent of
            # this host's or an older one's: the engine's definite answer that it held nothing left to discard and its
            # record of this manifest wholly applied. Any other refusal, a lost reply or 5xx included, keeps the copy.
            if not (receipt.get("nothing_held") is True and (delivered := delivered_before(gateway, entry, manifest))):
                return refusal
            receipt, disposition, note = {**delivered, "discard": receipt}, "applied", DELIVERED_BEFORE
    elif manifest["strategy"] == "direct":
        if manifest.get("apply_state") not in {"applied", "applied_review_blocked"}:
            return "⚠️ INTEGRATE_DIRECTORY_UNCONFIRMED: the engine has not confirmed direct effects; inspect its retained result."
        receipt, effect = {"source": "engine_work_product", "apply_state": manifest["apply_state"]}, {}
        disposition = "applied"
    else:
        from ouroboros.workspace_copies import copy_apply_refusal, target_write_refusal

        if entry.patch_apply_pending and not acknowledge_ambiguous:
            return pending_apply_refusal(entry)
        older = older_covered(entry, manifest["engine_manifest_sha256"], original["entries"])
        if why := older_apply(entry) or ("" if older is not None else "an older apply's record names only what it "
                                         "wrote, never what it found already in place, and its key proves no request"):
            return older_apply_refusal(entry, why, capture_projection(drive, entry, reader_task_id=ctx.task_id))
        replaying_intent, kept, seen, standing = entry.patch_apply_pending, {}, {}, []
        if replaying_intent:  # only its recorded request settles it, under its own key, whatever the copy reads now
            if _selection(paths) != entry.patch_delivery.get("selection"):
                return ("⚠️ INTEGRATE_DELEGATED_APPLY_AMBIGUOUS: retry the original path selection; its apply request "
                        "still has an unknown outcome.")
            request, key = entry.patch_delivery["request"], entry.patch_apply_key
            # Its request may never have reached the engine: sent now, it would make again a folder it needed standing.
            if gone := [path for path in entry.patch_delivery.get("standing") or () if not _present(target, path, seen)]:
                return (f"⚠️ INTEGRATE_DELEGATED_APPLY_AMBIGUOUS: the open apply of run {entry.run_id}'s copy was not "
                        f"sent again: it would make again {_listed(gone)}, which an earlier apply delivered or may have "
                        "made and which is missing now. Its request and key stay as they were: once that folder stands "
                        "again, repeat the same selection with acknowledge_ambiguous=true; or reject with "
                        "acknowledge_ambiguous=true, which removes or restores nothing. " + COMPARE)
        else:
            engine = frozenset()
            if entry.patch_delivery.get("unread"):  # what a refused apply found in place: the engine's record alone
                if (engine := engine_delivered(gateway, entry, manifest, original["entries"])) is None:
                    return unread_refusal(entry)
            request, kept, refusal, standing = apply_plan(entry, original["entries"], paths, engine | older,
                                                          lambda path: _present(target, path, seen))
            if refusal:
                return refusal
            key = apply_attempt_key(entry, manifest["engine_manifest_sha256"], request)
        # Write rights are checked on every path the request lets the engine change, a new parent folder included.
        touched = _touched(original["entries"], request)
        if write_refusal := copy_apply_refusal(ctx, target, touched):
            return target_write_refusal(target, write_refusal)
        if not custody.record_patch_apply_started(drive, entry, target_root=entry.target_root, apply_idempotency_key=key,
                                                  apply_request=request, apply_selection=_selection(paths),
                                                  apply_standing=(entry.patch_delivery.get("standing") or []
                                                                  if replaying_intent else standing)):
            return "⚠️ INTEGRATE_INTENT_UNWRITTEN: the apply intent could not be saved; nothing was submitted."
        refusal = admission_check() if admission_check else ""
        if not refusal and (write_refusal := copy_apply_refusal(ctx, target, touched)):
            refusal = target_write_refusal(target, write_refusal)
        if refusal:
            if not replaying_intent:
                custody.record_patch_apply_resolved(drive, entry, reason="authority_changed")
            return refusal
        try:
            receipt = gateway.apply_run(entry.run_id, request, idempotency_key=key)
        except Exception as exc:
            if not _state_unrecorded(exc):
                raise
            # The journaled delivery's own facts stand as its attempt's effect; its intent stays open for that key.
            context = exc.problem["context"]
            return _answer(ctx, unconfirmed_apply_text(entry, exc) + " " + json.dumps(
                {"run_id": entry.run_id, "engine_code": exc.code, "engine_context": context}, ensure_ascii=False),
                _effect(entry, context, resent=True), done=False)
        effect = _effect(entry, receipt, resent=replaying_intent)
        if receipt.get("refused") is True:
            # The engine's known answer, journaled under this key: the record keeps it with what it wrote and what
            # it may have left unfinished.
            written, doubts = _written(receipt), unfinished_paths(receipt, original["entries"], request)
            recorded = custody.record_patch_apply_resolved(drive, entry, reason="engine_refused", engine_receipt=receipt,
                                                           apply_idempotency_key=key, applied_paths=written,
                                                           uncertain_paths=doubts[0], made_paths=doubts[1])
            entry.patch_apply_pending = not recorded  # unrecorded, only the original key and request reconcile it
            return _answer(ctx, refused_apply_text(entry, written, receipt, recorded, doubts, kept), effect, done=False)
        if receipt.get("applied") is not True:  # no known outcome: the intent stays pending for its own key
            return "⚠️ INTEGRATE_DELEGATED_APPLY_UNCONFIRMED: " + json.dumps(receipt, ensure_ascii=False)
        disposition = "applied"
        try:
            summary = gateway.get_run(entry.run_id).get("summary") or {}
        except Exception as exc:  # noqa: BLE001 - the receipt's writes stand; whether all is applied is unknown
            return _answer(ctx, unconfirmed_apply_text(entry, exc) + " " + json.dumps(
                {"run_id": entry.run_id, "engine_receipt": receipt}, ensure_ascii=False), effect, done=False)
        state = (summary.get("result") or {}).get("applyState")
        if state not in {"applied", "applied_review_blocked"}:
            # A delivered selection covers every change it selected, those it found already in place included.
            covered = [row["path"] for row in _deliverable(original["entries"], request)]
            if not custody.record_patch_apply_resolved(drive, entry, reason="engine_partial_delivery", engine_receipt=receipt,
                                                       applied_paths=_written(receipt), delivered_paths=covered):
                entry.patch_apply_pending = True  # unrecorded, only the original key and request reconcile it
                return _answer(ctx, "⚠️ INTEGRATE_DISPOSITION_UNWRITTEN: the engine applied the selected results, but the "
                               "record of this partial delivery could not be saved, so this apply stays open under its "
                               "original key: repeat the same selection with acknowledge_ambiguous=true, which gets this "
                               "answer again and records it. " + json.dumps(
                                   {"run_id": entry.run_id, "engine_receipt": receipt}, ensure_ascii=False), effect,
                               done=False)
            return _answer(ctx, json.dumps({"status": "partially_applied", "run_id": entry.run_id, "engine_receipt": receipt,
                                            "note": "Selected results are applied; remaining results are retained for "
                                            "explicit apply or reject." + (" " + kept_text(kept) if kept else "")},
                                           ensure_ascii=False), effect, done=True)
    from ouroboros.tools.patch_verdict import write_patch_verdict
    write_patch_verdict(ctx, f"run_{entry.run_id}", outcome=disposition, reason=reason, files=[],
                        manifest=manifest, applied=disposition == "applied", conflicts=[], protected=[],
                        target=entry.target_root)
    if not custody.record_patch_disposed(drive, entry, disposition=disposition,
                                         reason=reason, engine_receipt=receipt,
                                         disposed_by_task_id=str(getattr(ctx, "task_id", "") or "")):
        return _answer(ctx, "⚠️ INTEGRATE_DISPOSITION_UNWRITTEN: the engine completed the operation but its host "
                       "receipt could not be saved.", effect, done=False)
    return _answer(ctx, json.dumps({"status": disposition, "run_id": entry.run_id, "target": entry.target_root,
                                    "engine_receipt": receipt,
                                    "note": manifest["note"] if manifest.get("no_changes") else
                                    note if disposition == "rejected" or note == DELIVERED_BEFORE else
                                    "Results are already in the target folder; this disposition does not commit or "
                                    "publish."}, ensure_ascii=False), effect, done=True)
