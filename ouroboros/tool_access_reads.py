"""Shared runtime and inherited workspace bindings for read operations.

Ordinary foci can address canonical runtime data independently of their execution
drive. Only children inherit ancestor workspaces, through exact parent links.
Dispatch still enforces task and Presence restrictions; writes never consult
this projection.

In every mode, settings included, absolute or omitted-root paths reach the original;
relative paths keep execution-drive bytes.
"""
from __future__ import annotations

import pathlib
from typing import Any
from ouroboros.store import StoreError
from ouroboros.tool_access_types import ResolvedResourceBinding


def _access():
    from ouroboros import tool_access
    return tool_access


def canonical_runtime_reader(ctx: Any, canonical_root: pathlib.Path, rel: str) -> str:
    """Address canonical bytes through existing READ aliases; dispatch owns admission.

    Relative runtime paths keep execution-drive bytes (fork-relative reads stay local).
    This recipe predicts no permission, existence or freshness and reads no file to
    construct its address. Identity reads name their physical source and byte revision
    (``core_file_tools._stamp_read_view``), and they and ``update_identity`` answers
    end with this reader.
    """
    if ctx is None:
        source = (canonical_root / rel).resolve(strict=False)
        return f"{source} (no tool context here, so whether this actor can open it is unknown)"
    return (f"read_file(root='runtime_data', path={canonical_runtime_path(ctx, canonical_root, rel)!r})"
            " (reader address, subject to this task's tool/resource restrictions and Presence grants; see Runtime context)")


def canonical_runtime_path(ctx: Any, canonical_root: pathlib.Path, rel: str) -> str:
    """``rel`` where the actor's drive is the canonical one (or no actor is known), else the absolute canonical path."""
    source = (canonical_root / rel).resolve(strict=False)
    same = ctx is None or pathlib.Path(ctx.drive_root).resolve(strict=False) == canonical_root.resolve(strict=False)
    return rel if same else str(source)


def capture_parent_workspace(ctx: Any) -> dict[str, str]:
    """Capture the parent's actual focus before choosing the child's folder."""
    from ouroboros import work_domain
    from ouroboros.tools.tool_resolution import active_repo_dir_for

    access = _access()
    meta = getattr(ctx, "task_metadata", None) or {}
    if (getattr(ctx, "is_direct_chat", False) and not getattr(ctx, "workspace_root", None)
            and isinstance(meta, dict) and meta.get("_project_room_note")):
        return {"root": str(meta.get("_project_room_dir") or ""), "mode": "", "source": "project_room",
                "availability": "unavailable", "detail": str(meta["_project_room_note"])}
    if getattr(ctx, "workspace_root", None):
        source = "active_workspace"
    elif access.project_room_lens_dir(ctx) is not None:
        source = "project_room"
    elif access.folderless_scratch_dir(ctx) is not None:
        source = "task_drive"
    else:
        source = "system_repo"
    return {"root": str(work_domain.settle(active_repo_dir_for(ctx))),
            "mode": str(getattr(ctx, "workspace_mode", "") or ""), "source": source}


def folder_from_parent(parent: dict, named: str, field: str) -> pathlib.Path:
    """A folder a call names for its child: a relative name is read from the folder ``capture_parent_workspace`` gave."""
    from ouroboros import work_domain

    path = pathlib.Path(named).expanduser()
    if path.is_absolute():
        return path
    if not parent["root"] or parent.get("availability") == "unavailable":
        raise ValueError(f"relative {field} needs an available parent folder; name an absolute folder")
    return work_domain.settle(pathlib.Path(parent["root"]) / path)


def _value(record: dict, key: str):
    meta = record.get("metadata")
    return record.get(key) or (meta.get(key) if isinstance(meta, dict) else None)


def _parent_records(ctx: Any):
    """Read exact ancestry only; never enumerate tasks or a mutable project map."""
    from ouroboros.task_results import load_task_result, validate_task_id

    meta = getattr(ctx, "task_metadata", None)
    current = meta if isinstance(meta, dict) else {}
    yield current
    seen = {str(getattr(ctx, "task_id", "") or "")}
    canonical = _access().canonical_data_root(ctx)
    while parent := _value(current, "parent_task_id"):
        try:
            parent = validate_task_id(parent)
            if parent in seen:
                return
            seen.add(parent)
            current = load_task_result(canonical, parent, strict=True) or {}
        except (OSError, ValueError, TypeError, StoreError):
            return  # Missing historical provenance does not invent a different folder.
        if not current:
            return
        yield current


def inherited_read_roots(ctx: Any) -> list[tuple[str, pathlib.Path]]:
    """Physical aliases of existing logical roots, for READ operations alone."""
    access = _access()
    roots = [("runtime_data", access.canonical_data_root(ctx))]
    if access.active_tool_profile(ctx) not in {"local_readonly_subagent", "acting_subagent"}:
        from ouroboros.presence_authority import presence_ceiling_from_context

        # A Presence grant addresses its existing physical roots; ordinary
        # read parity must not expand a selected runtime_data='.' ceiling.
        return roots if presence_ceiling_from_context(ctx) is None else []
    for record in _parent_records(ctx):
        edge = _value(record, "parent_workspace")
        candidates = [("active_workspace", edge.get("root"))] if isinstance(edge, dict) else []
        # The current context already contributes its own default. Ancestor rows
        # also retain the selected folder and any nonstandard execution drive.
        candidates += [("active_workspace", _value(record, "workspace_root")),
                       ("runtime_data", _value(record, "drive_root")),
                       ("runtime_data", _value(record, "child_drive_root"))]
        for label, raw in candidates:
            if not str(raw or "").strip():
                continue
            try:
                roots.append((label, pathlib.Path(raw).expanduser().resolve(strict=False)))
            except (OSError, ValueError, RuntimeError):
                continue
    return list(dict.fromkeys(roots))


def inherited_read_base(ctx: Any, root: str, target: pathlib.Path) -> pathlib.Path | None:
    access = _access()
    bases = [base for label, base in inherited_read_roots(ctx)
             if label == root and access.path_is_relative_to(target, base)]
    return max(bases, key=lambda base: len(base.parts), default=None)


def shell_on_this_host(ctx: Any) -> bool:
    """Whether this actor's shell runs on the host filesystem its file tools read (no container or pinned executor)."""
    from ouroboros.workspace_executor import executor_ref_from_ctx

    try:
        executor = executor_ref_from_ctx(ctx)
    except (ValueError, TypeError):
        return False
    return executor is None or (executor.kind == "local" and not executor.forbids_host_fallback)


def _actor_holds_shell(ctx: Any, profile: str) -> bool:
    from ouroboros.tools.registry_guards import _disabled_tools

    if "run_command" in _disabled_tools(ctx):
        return False
    access = _access()
    return "shell" in access._POLICY.get(access._effective_policy_profile(profile), {}).get("user_files", set())


def host_reach(ctx: Any) -> bool:
    """Whether a top-level actor meets the Fork 1B host-reach preconditions (owner 10.12, 4B/1B): a top-level
    principal (Light, Advanced, Pro, Cyber Pro) whose shell runs on this same host filesystem, has no Presence
    ceiling or disabled shell, and has no configured user_files jail. Children keep their own path class."""
    import os
    from ouroboros.presence_authority import presence_ceiling_from_context

    access = _access()
    profile = access.active_tool_profile(ctx)
    if profile in {"local_readonly_subagent", "acting_subagent"} or presence_ceiling_from_context(ctx) is not None:
        return False
    if (os.environ.get("OUROBOROS_USER_FILES_ROOT") or "").strip():
        return False
    return _actor_holds_shell(ctx, profile) and shell_on_this_host(ctx)


def outside_home_allowed(ctx: Any) -> bool:
    """Whether explicit ``user_files`` / shell cwd may reach paths outside home: preserves external-workspace
    reach (including Presence ceilings checked downstream) alongside unjailed host-shell top-level principals."""
    access = _access()
    if access.active_tool_profile(ctx) in {"local_readonly_subagent", "acting_subagent"}:
        return False
    return access.is_external_workspace(ctx) or host_reach(ctx)


def host_file_reach(ctx: Any, operation: str) -> bool:
    """Whether an absolute path unclaimed by any finite root auto-routes directly to ``user_files`` on first call."""
    access = _access()
    return (host_reach(ctx)
            and access.decide_tool_access(profile=access.active_tool_profile(ctx),
                                          root="user_files", operation=operation).allow)


def host_reach_hint(ctx: Any, root: str, operation: str, target: pathlib.Path | None = None) -> str:
    """Actionable hint when an explicit non-user_files root rejects a path this host's user_files admits."""
    if root == "user_files" or not host_file_reach(ctx, operation):
        return ""
    if target is not None and _access().user_files_path_block_reason(ctx, target, operation=operation):
        return ""
    return " Your shell reaches it on this host, and so does this call with root='user_files'."


def _under_runtime_or_serving(ctx: Any, text: str) -> bool:
    from ouroboros.body_candidate import serving_alias_root
    from ouroboros.tool_access_user_files import ouroboros_owns
    from ouroboros.tools.tool_resolution import active_repo_dir_for

    access = _access()
    try:
        target = pathlib.Path(text).expanduser().resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        return False
    try:
        active = active_repo_dir_for(ctx)
        ws_bases = [active] + ([alias] if (alias := serving_alias_root(ctx, active)) is not None else [])
        if any(access.path_is_relative_to(target, base) for base in ws_bases):
            return True
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        pass
    try:
        return ouroboros_owns(ctx, target)
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return False


def inferred_outside_root(ctx: Any, path: str, operation: str) -> str:
    """Fallback ``user_files`` root for an absolute path outside every finite root, serving alias, and runtime root."""
    access = _access()
    if not access.is_absolute_path_text(path) or _under_runtime_or_serving(ctx, path):
        return ""
    return "user_files" if host_file_reach(ctx, operation) else ""


def read_allows_outside_home(ctx: Any) -> bool:
    """Inherit the parent's READ path class without changing action authority."""
    access = _access()
    if access.active_tool_profile(ctx) not in {"local_readonly_subagent", "acting_subagent"}:
        return outside_home_allowed(ctx)
    found_edge = False
    for record in _parent_records(ctx):
        edge = _value(record, "parent_workspace")
        if isinstance(edge, dict):
            found_edge = True
            if edge.get("mode") == "external":
                return True
    # Legacy children have no captured source edge; keep their former path class.
    return not found_edge and access.is_external_workspace(ctx)


def readonly_start_folder(value: Any) -> str:
    """A read starting place is a directory, not a Git mutation boundary."""
    path = pathlib.Path(str(value or "").strip()).expanduser().resolve(strict=False)
    if not path.is_dir():
        raise ValueError(f"workspace_root is not a directory: {value}")
    return str(path)


def admit_child_start_folder(ctx: Any, value: Any, params: dict) -> str:
    """Select an existing parent READ binding; the folder grants no authority."""
    return str(child_start_folder_binding(ctx, value, params).target_path)


def child_start_folder_binding(ctx: Any, value: Any, params: dict, *, exact: bool = False) -> ResolvedResourceBinding:
    """The physical read binding behind a selected review or child starting folder."""
    if str(params.get("write_surface") or "").strip().lower() == "genesis":
        raise ValueError("workspace_root cannot select a starting folder for genesis, which creates its own empty project; "
                         "omit workspace_root")
    from ouroboros.workspace_executor import executor_ref_from_ctx
    from ouroboros.workspace_executor_paths import map_executor_backend_folder

    if exact:
        from ouroboros import work_domain
        from ouroboros.tool_access_roots import refuse_unusable_work_root
        from ouroboros.workspace_executor_paths import BackendPathNoMatch

        # A work path's own spelling takes precedence over an executor alias or service-side resolution.
        address = str(value)
        if address != address.strip():
            raise ValueError("the existing read binding cannot preserve whitespace at the edge of this folder name")
        if work_domain.managed():
            if ".." in pathlib.Path(value).parts:
                raise ValueError("name a direct absolute review folder in a managed deployment")
            selected = work_domain.settle(value)
            if not work_domain.is_work(selected):
                try:
                    selected = work_domain.mapped_host_path(address)
                except BackendPathNoMatch:
                    pass  # an address outside all mappings is an ordinary service folder
        else:
            selected = work_domain.settle(map_executor_backend_folder(executor_ref_from_ctx(ctx), value))
        refuse_unusable_work_root(selected, launch=True)
        if not work_domain.is_work(selected) and not selected.is_dir():
            raise ValueError(f"workspace_root is not a directory: {value}")
        folder = str(selected)
    else:
        executor = executor_ref_from_ctx(ctx)
        folder = readonly_start_folder(map_executor_backend_folder(executor, value))
        write_root = map_executor_backend_folder(executor, params.get("write_root") or "")
        if (str(params.get("write_surface") or "").strip().lower() == "external_workspace" and write_root
                and pathlib.Path(write_root).expanduser().resolve(strict=False) != pathlib.Path(folder)):
            raise ValueError("workspace_root and write_root name different folders; omit one of them or pass the same folder")
    from ouroboros.tools.tool_resolution import _root_containing_absolute_path

    root = _root_containing_absolute_path(ctx, "read_file", folder)
    # External/Cyber parents can already READ off-home addresses through
    # user_files even when no finite root contains the address. Its existing
    # resolver decides that reach, including refusals for ordinary parents.
    binding = _access().build_resolved_resource_binding(
        ctx, root=root or "user_files", operation="read", path=folder, allow_virtual=False)
    if exact and str(binding.target_path) != folder:
        raise ValueError("the existing read binding selected a different folder; review cannot preserve this address")
    return binding


def scheduled_origin(ctx: Any, *, strict: bool = False) -> str:
    """The task a scheduled follow-up was registered from, for READS only (#1488, owner 2026-10-13 A).

    Related and independent schedules alike: the origin's materials, not its money,
    deadline, controls, candidate or Git paths. Named only by the HOST-written
    occurrence receipt (``schedule_admission``) of this actor's root, never by task
    metadata an ordinary admission may carry, so its retry and its children read
    that root's origin and nothing further back. Absent or malformed grants nothing.
    An unreadable receipt grants nothing NOW and is read again next time: only what a
    completed read showed is remembered for this actor, never a transient fault.
    ``strict``: an unreadable receipt raises instead, for a reader that would otherwise take
    the origin's absence for a completed answer.
    Disclosed default cost: each folderless readonly start without a nonempty ``input_files``
    selection stages eligible lineage files, including the origin's (``delegate_readonly_inputs``).
    The attachment selector excludes ancestor attachment copies. Staging clones where the volume
    shares blocks, else streams the bytes; one unreadable eligible file or receipt (``strict``)
    refuses it. A nonempty selection replaces this automatic walk.
    """
    meta = getattr(ctx, "task_metadata", None)
    root_id = str((meta if isinstance(meta, dict) else {}).get("root_task_id") or getattr(ctx, "task_id", "") or "")
    cached = getattr(ctx, "_scheduled_origin", None)  # (root it was read for, origin)
    if isinstance(cached, tuple) and cached[0] == root_id:
        return cached[1]
    try:
        from ouroboros.task_results import load_task_result, validate_task_id

        task_id = validate_task_id(root_id)
    except Exception:
        return ""  # no root of its own: no receipt names an origin
    try:
        row = load_task_result(_access().canonical_data_root(ctx), task_id, strict=True) or {}
    except Exception:
        if strict:
            raise
        return ""  # unknown is not absence: deny this read, ask the receipt again on the next one
    origin = ""
    try:
        receipt = row.get("schedule_admission") if isinstance(row.get("schedule_admission"), dict) else {}
        frozen = receipt.get("task") if isinstance(receipt.get("task"), dict) else {}
        if receipt.get("status") == "accepted" and receipt.get("token") and str(frozen.get("id") or "") == root_id:
            origin = str(((frozen.get("metadata") or {}).get("followup_origin") or {}).get("task_id") or "")
    except Exception:
        origin = ""  # a malformed receipt proves no origin
    try:
        setattr(ctx, "_scheduled_origin", (root_id, origin))
    except Exception:
        pass
    return origin
