"""Source identity for task-owned isolated copies, independent of isolation.

The supervisor records this binding after provisioning. Legacy self_worktree
rows without it retain their original meaning: a copy of Ouroboros's body.
The working folder is a target address, not evidence that a foreign project is
Ouroboros source merely because both use the same isolated-copy mechanism.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Any, Mapping

from ouroboros.launch_roots import packaged_body
from ouroboros.platform_layer import IS_WINDOWS
from ouroboros.workspace_patch_rules import _PATCH_MAX_UNTRACKED_FILE_BYTES


def copy_binding(value: Any) -> dict:
    """Read the host's existing task metadata carrier, preserving legacy absence."""
    metadata = (value.get("metadata", value) if isinstance(value, dict)
                else getattr(value, "task_metadata", {}))
    binding = metadata.get("workspace_copy") if isinstance(metadata, dict) else None
    return binding if isinstance(binding, dict) else {}


def same_directory(left: Any, right: Any) -> bool:
    """Physical directory identity, including case aliases on macOS/Windows."""
    if not left or not right:
        return False
    left, right = Path(left).resolve(), Path(right).resolve()
    if left == right:
        return True
    try:
        return left.samefile(right)
    except OSError:
        return False


def source_is_system_repo(source: Any, system_repo: Any, *, require_known: bool = False) -> bool:
    """Admission-time Git identity, including nested/linked copies of the body. A work-domain folder never is:
    the mappings may not reach the checkout, and a Git directory its repository names is the work's spelling,
    never one the service may resolve into its own. Destructive callers can require a measured answer."""
    from ouroboros import work_domain

    if work_domain.is_work(source):
        return False
    source, system = Path(source).resolve(), Path(system_repo).resolve()
    if same_directory(source, system):
        return True
    if packaged_body(system):  # it has no repository, so no copies: the one its library lies in is its owner's project
        return source.is_relative_to(system)

    def common(root, *, plain_install_ok=False):
        try:
            proc = work_domain.run(["git", "rev-parse", "--git-common-dir"], cwd=str(root),
                                   capture_output=True, timeout=5)
            raw = proc.stdout
            ending = b"\r\n" if IS_WINDOWS and raw.endswith(b"\r\n") else b"\n"
            name = raw.removesuffix(ending)
            if proc.returncode or not name:
                if proc.returncode == 128 and plain_install_ok:
                    from ouroboros.body_candidate import _serving_worktree

                    if not _serving_worktree(root):
                        return None  # a proven Git-less install has no linked checkout
                raise OSError("Git could not identify the common directory.")
            path = Path(name.decode("utf-8", "surrogateescape"))
            return (path if path.is_absolute() else root / path).resolve()
        except (OSError, subprocess.SubprocessError):
            if require_known:
                raise
            return None

    source_common = common(source)
    if source_common is None:
        return False
    system_common = common(system, plain_install_ok=require_known)
    if system_common is None:
        return False
    return source_common.samefile(system_common) if require_known else same_directory(source_common, system_common)


def workspace_copy_source_is_system(ctx: Any, selected_root: str = "") -> bool:
    """The selected copy source before scheduling; absence selects the own body."""
    from ouroboros.tools.tool_resolution import system_repo_dir_for

    if not selected_root:
        return True
    binding = copy_binding(ctx)
    if binding and same_directory(selected_root, binding.get("execution_root")):
        return binding.get("source_is_system_repo") is not False
    return source_is_system_repo(selected_root, system_repo_dir_for(ctx))


def is_system_copy(ctx: Any) -> bool:
    """Own-body policy of an already admitted isolated child; old rows stay old."""
    from ouroboros.contracts.task_constraint import normalize_task_constraint

    constraint = normalize_task_constraint(getattr(ctx, "task_constraint", None))
    isolated = ((constraint is not None and constraint.surface == "self_worktree")
                or getattr(ctx, "workspace_mode", "") == "self_worktree")
    if not isolated:
        return False
    binding = copy_binding(ctx)
    if not binding:
        return True
    selected = (constraint.write_root if constraint is not None else "") or getattr(ctx, "workspace_root", "")
    if not selected or not same_directory(selected, binding.get("execution_root")):
        return True
    return binding.get("source_is_system_repo") is not False


def own_folder_wait(result: dict) -> dict:
    """What a requested writer waits for, from the phase its preparation stored (``supervisor.workspace_preparation``)
    and since when: its own folder not begun, being copied, or ready for admission; ``{}`` for any other row
    (a copy about to be refused has no folder, an admission cut short by a crash stays unknown)."""
    constraint, marker = result.get("task_constraint"), result.get("workspace_preparation")
    if (str(result.get("status") or "") != "requested" or not isinstance(constraint, dict)
            or constraint.get("surface") != "self_worktree"):
        return {}
    marker = marker if isinstance(marker, dict) else {}
    phase = str(marker.get("phase") or "queued")
    if phase == "queued":
        return {"state": "waiting", "reason": "waiting_for_own_folder", "since": result.get("created_at")}
    if phase == "copying" or phase == "ready" and marker.get("resource"):
        return {"state": "waiting", "reason": "copying_own_folder" if phase == "copying" else "own_folder_ready",
                "since": marker.get("updated_at")}
    return {}


def admitted_copy_metadata(write_root: str, data_dir: Any = None) -> dict:
    """Materialize the newly provisioned host registry fact in durable task state."""
    from ouroboros.subagent_worktrees import list_worktrees

    for row in list_worktrees(data_dir):
        if row.get("path") != write_root or row.get("kind") == "delegated_exec":
            continue
        return {
            "source_root": row["repo_dir"], "execution_root": row["path"],
            "source_is_system_repo": row.get("source_is_system_repo", True),
            "baseline_sha": row["base_sha"], "target_head": row.get("target_head", ""),
            "source_index_clean": row.get("source_index_clean", False),
            **{key: row[key] for key in ("clean_dispatch", "provisioning_sec", "received_git_preimages",
                                         "untracked_files") if key in row},
            "file_baseline": row.get("file_baseline", {}),
        }
    raise ValueError("provisioned isolated child has no task-owned registry binding")


_LARGEST_NAMED = 5
_UNTRACKED_NOTE = (
    "Git neither tracks nor ignores these files (paths from the repository root), so the copy has them. The repository's "
    "own Git store keeps each version a copy took, once, also after the copies are gone. A Git ignore rule keeps out a "
    "file that no helper needs; a helper then neither gets such a file nor returns a new one with its result.")


def weigh_untracked(sizes: Mapping[str, int], manifest: bytes) -> dict:
    """The files a copy took along that Git does not track, as its record keeps them: how many and their bytes, with the
    largest named where one is over what a helper's patch carries of a single new file (``workspace_patch_rules``).
    ``manifest``, the snapshot's ``ls-tree -r -z``, leaves out a file that went before it was staged. A size is the
    file's own as the snapshot read it: a filter such as Git LFS puts the bytes elsewhere in the same ``.git``."""
    if not sizes:
        return {}
    held = {row.partition(b"\t")[2] for row in manifest.split(b"\0")}
    taken = [(size, name) for path, size in sizes.items() if (name := path.encode("utf-8", "surrogateescape")) in held]
    large = sorted((row for row in taken if row[0] > _PATCH_MAX_UNTRACKED_FILE_BYTES), key=lambda row: (-row[0], row[1]))
    weighed: dict = {"count": len(taken), "bytes": sum(size for size, _ in taken)} if taken else {}
    if large:  # a name that is no UTF-8 is spelled with escapes: every reader has to be able to keep it
        weighed["largest"] = [{"path": name.decode("utf-8", "backslashreplace"), "bytes": size}
                              for size, name in large[:_LARGEST_NAMED]]
    if len(large) > _LARGEST_NAMED:
        weighed["largest_omitted"] = len(large) - _LARGEST_NAMED
    return weighed


def untracked_facts(weighed: Any) -> dict:
    """``weigh_untracked``'s record as whoever ordered the copy reads it, on a run's start receipt and beside a helper's
    result: the measure whenever there is one, and for a named file what became of it and what an ignore rule would do.
    Small new files are mostly the work itself, which such a rule would hide from the next helper (#6854)."""
    return {"untracked_files": weighed,
            **({"untracked_files_note": _UNTRACKED_NOTE} if weighed.get("largest") else {})} if weighed else {}


# Records folder -> (its generation, the data root's folds, the drive layouts its records' sources lie in).
_HELD_LAYOUTS: dict = {}


def _folds(path: Any) -> set:
    """``path``'s folder parts case-folded, as resolved and as its volume keeps it (``workspace_admission.kept_path``):
    the geometry admission compares folders by (``folders_overlap``)."""
    from ouroboros.workspace_admission import kept_path

    resolved = Path(path).resolve(strict=False)
    return {tuple(part.casefold() for part in form.parts) for form in (resolved, kept_path(resolved))}


def _layout(folds: set, root: set) -> str:
    """The data root's child drive layout a path (its ``_folds``) lies in, case-folded: ``task_drives/<id>``, or
    ``state/headless_tasks/<id>/data`` for anything under ``state/headless_tasks/<id>``, the whole folder settlement
    removes with that drive; else ``""``."""
    for form in folds:
        for prefix in root:
            rest = form[len(prefix):] if form[:len(prefix)] == prefix else ()
            if len(rest) >= 2 and rest[0] == "task_drives":
                return f"task_drives/{rest[1]}"
            if len(rest) >= 3 and rest[:2] == ("state", "headless_tasks"):
                return f"state/headless_tasks/{rest[2]}/data"
    return ""


def _generation(data_dir: Any, folder: Path) -> Any:
    """The copy records' cheap identity, taken before they are read: the records folder's ``stat`` (a record written,
    replaced or removed, the folder's mode changed; a record's lock lies elsewhere), ``"absent"`` before the first copy, or ``None``
    while that is unknown: a legacy registry awaits its import (``private_copy_read``) or a ``stat`` failed."""
    from ouroboros.subagent_worktrees import _legacy_registry_path

    try:
        if _legacy_registry_path(data_dir).is_file():
            return None
        st = folder.stat()
    except FileNotFoundError:
        return "absent"
    except OSError:
        return None
    return st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size, st.st_mode


def held_layouts(data_dir: Any = None, *, fresh: bool = True) -> tuple | None:
    """``(the data root's folds, the drive layouts a private copy's source lies in)``, or ``None`` while that is
    unknown. A record's source is its checkout (``repo_dir``: the child's patch returns there, and Git may run or read
    objects through it, a submodule's configured worktree or a shared clone's pool), its Git store (``git_dir``: the
    copy's link, branch and pins) and a delegated run's target (``target_root``). A complete reading, whoever took it,
    stands while the records' generation (``_generation``) does; every writer replaces a record whole, which moves it,
    so a record made unreadable in place (its mode changed, not rewritten) is seen when the folder next changes.
    ``fresh=False`` (a retirement's last check, under the queue lock) reads no record: a changed or missing reading is
    ``None``. An unknown answer is never kept: the records folder cannot be listed, a legacy registry awaits its import,
    or a record cannot be read now. A record corrupt for good names nothing: its copy is already kept and reported, and
    no remover reads it. A delegated row whose checkout and pins are both released depends on no drive. A work-domain
    path is never resolved by the service (``work_domain.settle``) and never lies in its data root."""
    from ouroboros import private_copy_read, work_domain
    from ouroboros.subagent_worktrees import _data_dir, _parse_record, _records_dir

    folder = _records_dir(data_dir)
    key = str(folder)
    cached, generation = _HELD_LAYOUTS.get(key), _generation(data_dir, folder)
    if cached and generation is not None and cached[0] == generation:
        return cached[1:]
    _HELD_LAYOUTS.pop(key, None)  # an unknown or changed answer leaves no older reading behind
    if generation is None or not fresh:
        return None
    read = private_copy_read.read_records(data_dir)
    if read.unlistable or read.import_pending:
        return None
    rows = list(read.rows)
    for name in sorted(read.unreadable):  # once more: a record unreadable now is unknown, one corrupt for good is not
        try:
            row = _parse_record(folder / name)
        except ValueError:
            continue
        except OSError:
            return None
        if row is not None:
            rows.append(row)
    root = _folds(_data_dir(data_dir))
    paths = {str(value) for row in rows if not (row.get("checkout_released") and row.get("pins_released"))
             for value in (row.get("repo_dir"), row.get("git_dir"), row.get("target_root")) if value}
    layouts = frozenset(filter(None, (_layout(_folds(path), root) for path in paths if not work_domain.is_work(path))))
    _HELD_LAYOUTS[key] = (generation, root, layouts)
    return root, layouts


def copy_source_hold(data_dir: Any, drive: Any, *, fresh: bool = True) -> str:
    """``copy_source_in_use`` while a private copy's source lies in the drive layout ``drive`` (a worktree child copied
    a repository in this work's task drive, ``held_layouts``), ``copy_records_unreadable`` while that is unknown,
    ``copy_records_changed`` when ``fresh=False`` finds no reading that still stands, else ``""``. A worktree copy's
    checkout is linked into its source's Git store: a drive deleted under a live copy would leave it a copy no retention
    pass, Free group or discard can judge again (PERSISTENCE ``state/private_copies``), so the drive outlives every copy
    of it and goes on its next eligible settlement turn after the last one retires."""
    held = held_layouts(data_dir, fresh=fresh)
    if held is None:
        return "copy_records_unreadable" if fresh else "copy_records_changed"
    root, layouts = held
    key = _layout(_folds(drive), root)
    return "copy_source_in_use" if key and key in layouts else ""


def removal_began(copy: Any, data_dir: Any = None) -> str:
    """Why a copy is no longer whole, or "": its record carries the mark a removal writes before its first unlink, under
    the task custody a late writer holds as well."""
    from ouroboros.private_copy_read import record_at

    return "the removal of this copy has begun" if (record_at(copy, data_dir) or {}).get("retiring") else ""


def copy_apply_refusal(ctx: Any, target: Path, touched: list[str]) -> str:
    """Recheck the parent's existing write rights; selecting a copy grants none.

    Use the same physical-root and per-file resolution as file/process tools,
    without rebinding the task's workspace. Presence remains an intersection.
    """
    from ouroboros.tool_access import build_resolved_resource_binding
    from ouroboros.tool_access_paths import optional_canonical_data_root
    from ouroboros.presence_authority import presence_ceiling_from_context, presence_ceiling_allows_binding
    from ouroboros.tools.tool_resolution import system_repo_dir_for
    from ouroboros.tools.subagent_integration import _integration_runtime_mode, _capped_self_repo_refusal
    from ouroboros.runtime_mode_policy import protected_paths_in
    from ouroboros.contracts.task_constraint import normalize_task_constraint

    try:
        if why := removal_began(target, optional_canonical_data_root(ctx)):
            return f"COPY_RETIRING: {why}, so nothing can be applied to it."
        selected = build_resolved_resource_binding(ctx, operation="write", process_cwd=str(target))
        ceiling = presence_ceiling_from_context(ctx)
        for relative in touched:
            binding = build_resolved_resource_binding(
                ctx, root=selected.root, operation="write", path=str(target / relative))
            if ceiling is not None and not presence_ceiling_allows_binding(ceiling, binding):
                return "PRESENCE_RESOURCE_BLOCKED: copy result is outside the parent's current write ceiling."
        if source_is_system_repo(target, system_repo_dir_for(ctx)):
            mode = _integration_runtime_mode(ctx)
            if mode == "light" or _capped_self_repo_refusal(ctx, "copy"):
                return "LIGHT_MODE_BLOCKED: the parent's current mode forbids writing the Ouroboros body."
            constraint = normalize_task_constraint(getattr(ctx, "task_constraint", None))
            acting = bool(constraint and constraint.mode == "acting_subagent")
            grant = bool(constraint and constraint.protected_paths_grant)
            if (protected := protected_paths_in(touched)) and not protected_write_admitted(mode, acting=acting, grant=grant):
                # The patch doors' own words: the mode that refuses, or the applying task's missing grant.
                return protected_apply_refusal(path=protected[0].path, runtime_mode=mode, grant_ok=not acting or grant,
                                               action="apply an isolated copy's result to").removeprefix("⚠️ ")
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        return f"INTEGRATE_TARGET_FORBIDDEN: {exc}"
    return ""


def target_write_refusal(target: Path, refusal: str) -> str:
    """One marked integration refusal at either current-authority recheck."""
    detail = refusal.removeprefix("⚠️ ").removeprefix("INTEGRATE_TARGET_FORBIDDEN: ")
    return (f"⚠️ INTEGRATE_TARGET_FORBIDDEN: current write authority at the recorded target "
            f"{target} does not admit this apply: {detail}")


def protected_write_admitted(runtime_mode: str, *, acting: bool, grant: bool) -> bool:
    """The one rule for a protected body path: the dispatcher's direct write and all three integration doors.

    Pro and Cyber Pro admit protected paths; below Pro nothing does, a consciousness Act/Observe tree
    included (``runtime_mode`` is the effective mode, its ``light`` cap applied). An acting child also
    needs its own ``protected_paths_grant``, the grant of the task applying the change, never of its
    author, except in Cyber Pro: there no internal grant vetoes Ouroboros (BIBLE P0), so the child may
    apply a nested child's finished patch to a protected file as it may already write that file itself
    (owner decision 6A, 21.11.2026). The doors' grant check came with the patch door (06.06,
    5d4f75110), the delegated door (31.08, 782b5fe35) and the copy target (30.09, 9b79876de); the
    dispatcher's Cyber Pro exception (11.09, 5b07a9a7b) never reached them, and 2adb54751 (10.11, an
    Ouroboros commit, not an owner decision) only said whose grant it is. What the refusal protected,
    and the cost the owner accepted: a nested child's changes reach protected files without the
    delegator's own look at them.
    """
    from ouroboros.runtime_mode_policy import mode_allows_protected_write, mode_has_unrestricted_agency

    return mode_allows_protected_write(runtime_mode) and (
        not acting or grant or mode_has_unrestricted_agency(runtime_mode))


def guarded_body_copy(ctx: Any) -> bool:
    """Whether CTX's helper works in a copy of the body whose protected paths it may not write itself: what a run of its
    own did to them is then checked only when it applies that run's private copy (``delegate_directory.placed_workspace``)."""
    from ouroboros.contracts.task_constraint import normalize_task_constraint
    from ouroboros.tools.subagent_integration import _integration_runtime_mode

    constraint = normalize_task_constraint(getattr(ctx, "task_constraint", None))
    return is_system_copy(ctx) and not protected_write_admitted(
        _integration_runtime_mode(ctx), acting=True, grant=bool(constraint and constraint.protected_paths_grant))


def protected_apply_refusal(*, path: str, runtime_mode: str, action: str, grant_ok: bool) -> str:
    """The protected-path refusal of both integration doors, naming the cause that holds.

    ``grant_ok`` is False for an acting caller without its own ``protected_paths_grant``. A mode refusal
    keeps the policy's own words; a missing grant is named, since no switch to Pro supplies it, and the
    captured result stays for the caller's parent to decide.
    """
    from ouroboros.runtime_mode_policy import (
        mode_allows_protected_write, normalize_repo_path, protected_path_category, protected_write_block_message,
    )

    if grant_ok:
        return protected_write_block_message(path=path, runtime_mode=runtime_mode, action=action)
    norm = normalize_repo_path(path)
    grant = ("its own protected_paths_grant (the grant of the task applying a patch; its author's does not "
             "carry over)")
    cause = (f"runtime_mode={runtime_mode!r} admits an acting subagent's protected writes only with {grant}, "
             "which this task lacks" if mode_allows_protected_write(runtime_mode) else
             f"runtime_mode={runtime_mode!r} refuses protected writes, and this acting subagent also lacks {grant}, "
             "so 'pro' alone would not admit it")
    return (f"⚠️ CORE_PROTECTION_BLOCKED: this task may not {action} protected "
            f"{protected_path_category(norm) or 'core'} path: {norm}. {cause}. The captured "
            "result is kept unapplied: report it to your parent, which decides with its own authority and may "
            "schedule the work with protected_paths_grant.")
