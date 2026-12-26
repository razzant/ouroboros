"""Argument normalization and physical target binding for tool dispatch.

The facade re-exports these definitions so existing imports and monkeypatch
targets retain the same bindings.
"""

from __future__ import annotations

import inspect
import os
import pathlib
from dataclasses import dataclass, replace

from typing import TYPE_CHECKING

from ouroboros.process_interpreters import record_interpreter_resolution, resolve_process_python
from ouroboros.shell_parse import VERIFY_RUN_KINDS, verify_run_kind

from ouroboros.tools.arg_feedback import (
    arg_name_hints,
    full_row_arguments,
    missing_public_params,
    shown_arg_name,
)
from ouroboros.tools.tool_result import ToolResult

if TYPE_CHECKING:  # annotation-only imports (inert at runtime)
    from typing import Any
    from typing import Callable
    from typing import Dict
    from typing import List
    from typing import Literal

    from ouroboros.tools.tool_catalog import ToolEntry


def _registry():
    """The parent module, read at call time.

    The parent owns the rebindable module state and the members tests
    monkeypatch there; reading them through the module at each call keeps
    one binding, where a from-import would freeze the value this leaf saw
    at import time.
    """
    from ouroboros.tools import registry

    return registry


def _coerce_real_path(value: Any) -> pathlib.Path | None:
    if value is None or value.__class__.__module__.startswith("unittest.mock"):
        return None
    try:
        return pathlib.Path(os.fspath(value))
    except TypeError:
        return None


def active_repo_dir_for(ctx: Any) -> pathlib.Path:
    """Return the active repo/workspace root for real and lightweight test contexts."""
    active = getattr(ctx, "active_repo_dir", None)
    if callable(active):
        candidate = active()
        path = _coerce_real_path(candidate)
        if path is not None:
            return path

    workspace_root = getattr(ctx, "workspace_root", None)
    workspace_path = _coerce_real_path(workspace_root)
    if workspace_path is not None:
        workspace_mode = str(getattr(ctx, "workspace_mode", "") or "").strip()
        if workspace_mode:
            return workspace_path

    from ouroboros.tool_access import folderless_scratch_dir, project_room_lens_dir

    room = project_room_lens_dir(ctx)
    if room is not None:
        return room
    return folderless_scratch_dir(ctx) or pathlib.Path(getattr(ctx, "repo_dir"))


def system_repo_dir_for(ctx: Any) -> pathlib.Path:
    """Return the Ouroboros system repo root, not an external active workspace."""

    return pathlib.Path(getattr(ctx, "system_repo_dir", None) or getattr(ctx, "repo_dir"))


_PATH_NORMALIZED_TOOLS = frozenset({"read_file", "write_file", "edit_text", "apply_patch", "edit_batch", "list_files", "search_code", "query_code"})
_ROOT_SELECTED_READ_TOOLS = frozenset({"read_file", "list_files", "search_code"})


_ROOT_ARG_REPO_WRITE_TOOLS = frozenset({"write_file", "edit_text", "apply_patch", "edit_batch"})
# Every editor retains the same explicit wrong-root redirect before a write.
_TOP_LEVEL_PATH_WRITE_TOOLS = _ROOT_ARG_REPO_WRITE_TOOLS


@dataclass(frozen=True)
class _DispatchPathNormalization:
    """Exact dispatch note plus any explicit root required before dispatch."""

    text: str = ""
    required_root: Literal["active_workspace", "mixed"] | None = None
    checked_entries: frozenset[str] = frozenset()


def _payload_write_paths(name: str, args: Dict[str, Any]) -> List[str]:
    """The paths a write call names, as it spells them: what an omitted root is inferred from and an explicit
    `user_files` path is checked against. The gates judge the bound targets instead.

    write_file/edit_text carry `path`/`files[]`; apply_patch addresses files inside the patch text
    (`*** Update File: <path>`) and edit_batch inside `edits[]`.
    """

    paths: List[str] = []
    if name == "write_file":
        if isinstance(args.get("path"), str) and args["path"]:
            paths.append(args["path"])
        for entry in args.get("files") or []:
            if isinstance(entry, dict) and isinstance(entry.get("path"), str):
                paths.append(entry["path"])
    elif name == "edit_text":
        if isinstance(args.get("path"), str):
            paths.append(args["path"])
    elif name == "edit_batch":
        for entry in args.get("edits") or []:
            if isinstance(entry, dict) and isinstance(entry.get("path"), str):
                paths.append(entry["path"])
    elif name == "apply_patch":
        # Derived from the REAL parser (lazy import: edit_ops imports this
        # module), so the gate can never drift from what apply_patch will do.
        # An unparseable patch yields no paths and is refused by the handler
        # before any write, so the gate has nothing to miss.
        from ouroboros.tools.edit_ops import patch_target_paths

        paths.extend(patch_target_paths(str(args.get("patch") or "")))
    return [p for p in paths if str(p or "").strip()]


def body_relative_path(ctx: Any, item: Any, *, own_body_copy: bool) -> str | None:
    """Repo-relative identity of a bound target that lands on Ouroboros's body.

    A target physically inside the serving repository is the body. An admitted
    copy of the body (``own_body_copy``: the existing ``workspace_copies``
    provenance) is the body too for targets in its own repo lanes; a foreign
    project's copy stays foreign. ``None`` for every other target.
    """
    target = getattr(item, "target_path", None)
    if target is None:
        return None
    bases = [system_repo_dir_for(ctx)]
    if own_body_copy and item.root in {"active_workspace", "system_repo"} \
            and item.source in {"active_workspace", "system_repo"}:
        bases.append(pathlib.Path(item.base_path))
    physical = pathlib.Path(target).resolve(strict=False)
    for base in bases:
        try:
            return physical.relative_to(pathlib.Path(base).resolve(strict=False)).as_posix()
        except ValueError:
            continue
    return None


def protected_repo_write_paths(ctx: Any, binding: Any, *, acting_system_worktree: bool) -> list[str]:
    """Only members of a mixed binding that land on the body reach the protected gate."""
    return [rel for item in _binding_items(binding)
            if (rel := body_relative_path(ctx, item, own_body_copy=acting_system_worktree)) is not None]


def _root_containing_absolute_path(ctx: Any, name: str, text: str) -> str:
    """Owner 7A: the root that physically contains an absolute path given WITHOUT
    a root — among the roots THIS profile may use for the tool's operation plus
    the actor's lineage task roots — or "" when none holds it. The deepest
    containing base wins (``runtime_data`` holds the task roots, the owner home
    holds Deliverables); the path itself is never rewritten, so the `01aea0663`
    mirror stays closed. The file-tool twin of ``tool_access._select_process_target``."""
    if not _registry().is_absolute_path_text(text):
        return ""
    from ouroboros.tool_access import (
        active_tool_profile, decide_tool_access, lineage_read_base,
        path_is_relative_to, profile_readable_root_paths,
    )

    operation = _TARGET_BINDING_OPERATIONS[name]
    try:
        target = pathlib.Path(text).expanduser().resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        return ""
    holders = [(label, base) for label, base in profile_readable_root_paths(ctx, operation=operation)
               if path_is_relative_to(target, base)]
    profile = active_tool_profile(ctx)
    from ouroboros.body_candidate import serving_alias_root
    if decide_tool_access(profile=profile, root="active_workspace", operation=operation).allow:
        try:
            if (alias := serving_alias_root(ctx, active_repo_dir_for(ctx))) is not None and path_is_relative_to(target, alias):
                holders.append(("active_workspace", alias))
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
            pass
    for label in ("task_drive", "artifact_store"):
        if decide_tool_access(profile=profile, root=label, operation=operation).allow:
            base = lineage_read_base(ctx, label, target)
            if base is not None:
                holders.append((label, base))
    return max(holders, key=lambda item: len(str(item[1])), default=("", None))[0]


_MIXED_ROOTS_ERROR = "⚠️ TOOL_ARG_ERROR: paths infer different roots; pass an explicit common root or use separate calls."


def inferred_file_root(ctx: Any, name: str, root: str | None, paths: list[str]) -> tuple[str, str]:
    """Use the existing physical root selector for an omitted file root."""
    if root:
        return root, ""
    from ouroboros.tool_access_reads import inferred_outside_root
    op = _TARGET_BINDING_OPERATIONS[name]
    selected = {
        _root_containing_absolute_path(ctx, name, path) or inferred_outside_root(ctx, path, op) or "active_workspace"
        for path in paths
    }
    if len(selected) > 1:
        return "", _MIXED_ROOTS_ERROR
    return next(iter(selected), "active_workspace"), ""


def _share_edit_batch_path(name: str, args: Dict[str, Any]) -> str:
    """edit_batch's top-level ``path`` (outside its schema; the handler lists it) becomes the path of
    each edit without a ``path`` key and leaves the call, before root inference, binding or any guard reads
    the call, so every reader sees only per-edit targets. Returns the dispatch note."""
    if name != "edit_batch" or "path" not in args:
        return ""
    shared, edits = args.pop("path"), args.get("edits")
    if not isinstance(shared, str) or not shared.strip() or not isinstance(edits, list):
        return f"path={shared!r} ignored: edit_batch takes each edit's path"
    filled = [isinstance(item, dict) and "path" not in item for item in edits]  # a present path, even empty, stays
    args["edits"] = [{**item, "path": shared} if fill else item for item, fill in zip(edits, filled)]
    return (f"path={shared!r} named the {sum(filled)} edit(s) that had no path" if any(filled)
            else f"path={shared!r} ignored: every edit names its own path")


def _normalize_dispatch_path_args_result(
    ctx: Any,
    name: str,
    args: Dict[str, Any],
) -> _DispatchPathNormalization:
    """Dispatch path normalization (below) after edit_batch's shared path is given to its edits."""
    shared_note = _share_edit_batch_path(name, args)
    result = _normalize_dispatch_paths(ctx, name, args)
    if not shared_note or result.required_root:
        return result
    return replace(result, text="\n\n".join(part for part in (result.text, shared_note) if part))


def _respell_paths(name: str, args: Dict[str, Any], respell: Callable[[str], str]) -> None:
    """Replace, in place, every path a file call carries: its own, those of its items and those of its patch."""
    holders = [(args, ("path", "dir")), *((item, ("path",)) for items in (args.get("files"), args.get("edits"))
                                          for item in (items if isinstance(items, list) else []) if isinstance(item, dict))]
    for holder, keys in holders:
        for key in keys:
            if isinstance(holder.get(key), str) and holder[key]:
                holder[key] = respell(holder[key])
    if name == "apply_patch" and isinstance(args.get("patch"), str):
        from ouroboros.tools.edit_ops import normalize_patch_paths

        args["patch"] = normalize_patch_paths(args["patch"], respell)


def _normalize_dispatch_paths(
    ctx: Any,
    name: str,
    args: Dict[str, Any],
) -> _DispatchPathNormalization:
    """Normalize repo path arguments in place before binding for guards and handlers alike.

    ``~/…`` is first spelled out as the home it names, or it would become a folder called ``~`` in the project.
    Omitted roots infer the permitted containing root. Explicit ``user_files`` paths under the workspace
    get a trailing redirect note for reads, an actionable refusal for writes; ``query_code`` owns its
    external-target contract. Correcting a label grants no authority. A write entry's Safety role is
    kept even if normalization resolves an absolute spelling to a different name."""
    if name not in _PATH_NORMALIZED_TOOLS:
        return _DispatchPathNormalization()
    root_arg = str(args.get("root") or "")
    from ouroboros.tool_access_reads import shell_on_this_host
    from ouroboros.tool_access_user_files import spell_out_home

    if shell_on_this_host(ctx):  # a project in a container has a home of its own, never this machine's
        _respell_paths(name, args, spell_out_home)
    if not root_arg and name in _ROOT_ARG_REPO_WRITE_TOOLS:
        selected, mixed = inferred_file_root(ctx, name, None, _payload_write_paths(name, args))
        if mixed:
            return _DispatchPathNormalization(text=mixed, required_root="mixed")
        if selected != "active_workspace":
            args["root"] = root_arg = selected
    if not root_arg and name in _ROOT_SELECTED_READ_TOOLS:
        from ouroboros.tool_access_reads import inferred_outside_root
        raw_p = str(args.get("path") or args.get("dir") or "")
        selected = (_root_containing_absolute_path(ctx, name, raw_p)
                    or inferred_outside_root(ctx, raw_p, _TARGET_BINDING_OPERATIONS[name]))
        if selected and selected != "active_workspace":
            args["root"] = root_arg = selected
    root_arg = root_arg or "active_workspace"
    if root_arg in ("active_workspace", "system_repo"):
        checked_entries = set()
        try:
            from ouroboros.body_candidate import serving_alias_root
            from ouroboros.safety_gates import _is_high_risk_write_path

            norm_root = active_repo_dir_for(ctx) if root_arg == "active_workspace" else system_repo_dir_for(ctx)
            # A bound candidate keeps the serving spelling of a body path (`repo/x`, the
            # absolute serving path) naming the same file it named on the binding write.
            serving_alias = serving_alias_root(ctx, norm_root)

            def _normalize(text: str) -> str:
                text = text.strip().replace("\\", "/")
                relative = _registry().normalize_root_relative(norm_root, text)
                if serving_alias is not None and relative == text:
                    relative = _registry().normalize_root_relative(serving_alias, text)
                if name in _ROOT_ARG_REPO_WRITE_TOOLS and relative != text and _is_high_risk_write_path(text):
                    checked_entries.add(relative)
                return relative

            _respell_paths(name, args, _normalize)
        except Exception:
            pass
        return _DispatchPathNormalization(checked_entries=frozenset(checked_entries))
    if root_arg != "user_files" or name == "query_code":
        return _DispatchPathNormalization()
    try:
        workspace = pathlib.Path(active_repo_dir_for(ctx)).resolve(strict=False)
    except Exception:
        return _DispatchPathNormalization()

    def _under_workspace(text: str) -> bool:
        if not _registry().is_absolute_path_text(text):
            return False
        try:
            pathlib.Path(text).expanduser().resolve(strict=False).relative_to(workspace)
            return True
        except (ValueError, OSError, RuntimeError):
            return False

    candidates = (_payload_write_paths(name, args) if name in _ROOT_ARG_REPO_WRITE_TOOLS
                  else [v for k in ("path", "dir") if isinstance(v := args.get(k), str) and v])
    hits = [text for text in candidates if _under_workspace(text)]
    if not hits:
        return _DispatchPathNormalization()
    if name in _TOP_LEVEL_PATH_WRITE_TOOLS:
        return _DispatchPathNormalization(
            text=(
                "⚠️ ROOT_REQUIRED_ACTIVE_WORKSPACE: absolute path "
                f"{hits[0]!r} is under the active workspace, but root='user_files' does not "
                "write there. Retry the same call with root='active_workspace' (the same "
                "path is accepted)."
            ),
            required_root="active_workspace",
        )
    args["root"] = "active_workspace"
    try:
        for _key in ("path", "dir"):
            if isinstance(args.get(_key), str) and args[_key]:
                args[_key] = _registry().normalize_root_relative(workspace, args[_key])
    except Exception:
        pass
    return _DispatchPathNormalization(
        text=(
            "⚠️ AUTO_ROUTED_TO_ACTIVE_WORKSPACE: absolute path "
            f"{hits[0]!r} is under the active workspace; the call ran with "
            "root='active_workspace'. Pass root='active_workspace' directly for "
            "workspace paths."
        )
    )


def _normalize_dispatch_path_args(ctx: Any, name: str, args: Dict[str, Any]) -> str:
    """Compatibility projection of the typed dispatch-path normalization."""
    return _normalize_dispatch_path_args_result(ctx, name, args).text


_TOOL_ARG_ALIASES: dict[str, dict[str, str]] = {
    "*": {"max_entries": "max_results", "timeout": "timeout_sec"},
    "manage_schedules": {"id": "schedule_id"},  # its own list calls it ``id``
}


# Empty: the commit tools declare ``root`` and refuse every root but the system
# repository themselves; the name stays for ``registry.py``'s re-export.
_IGNORE_ROOT_ARG_TOOLS: frozenset[str] = frozenset()


_GENERIC_VCS_TARGET_TOOLS = frozenset({
    "vcs_read",
    "vcs_pull_ff",
    "vcs_restore",
    "vcs_revert",
    "review_change",
})


_TARGET_BINDING_OPERATIONS = {
    "read_file": "read",
    "list_files": "list",
    "search_code": "search",
    "query_code": "search",
    "write_file": "write",
    "edit_text": "edit",
    "apply_patch": "edit",
    "edit_batch": "edit",
    **{name: "vcs" for name in _GENERIC_VCS_TARGET_TOOLS},
}


_SKILL_LIFECYCLE_TARGET_TOOLS = frozenset({
    "skill_review",
    "skill_preflight",
    "submit_skill_to_hub",
})


_PROCESS_TARGET_TOOLS = frozenset({"run_command", "run_script", "start_service"})
_VERIFY_RUN_KINDS = frozenset(VERIFY_RUN_KINDS)  # Re-exported by registry.


def _target_binding_operation(name: str, args: dict[str, Any]) -> str | None:
    if name == "review_change" and str(args.get("subject") or "").strip() == "result":
        return None  # Result review reads this task's frozen result.
    if name == "set_task_cost_cap":
        return "work_cap"  # one work and the decision the call stands on, not a path
    operation = _TARGET_BINDING_OPERATIONS.get(name)
    if operation is not None:
        return operation
    if name in _SKILL_LIFECYCLE_TARGET_TOOLS:
        return "review"
    if name in _PROCESS_TARGET_TOOLS:
        return "service" if name == "start_service" else "shell"
    if name == "verify_and_record" and verify_run_kind(args):
        return "shell"
    # CONDITIONAL, never a static map entry (R1 item 1): delegate_start becomes
    # target-bound only when it explicitly selects an exact skill payload; a
    # plain or retry call keeps its current active-workspace behavior untouched.
    # ONLY a COMPLETE known selector binds here — any other root value or an
    # incomplete selector falls through to the handler's TYPED unsupported_root /
    # payload_selector_incomplete refusal instead of an untyped ValueError from
    # binding construction (gate fix 9, #1304).
    if (name == "delegate_start"
            and str(args.get("root") or "").strip() == "skill_payload"
            and str(args.get("bucket") or "").strip() and str(args.get("skill_name") or "").strip()
            and not str(args.get("retry_of") or "").strip()):
        return "write"
    return None


def _handler_public_params(handler: Callable[..., Any]) -> list[str]:
    try:
        params = list(inspect.signature(handler).parameters)
    except (TypeError, ValueError):
        return []
    return [name for name in params if name not in {"ctx", "_resolved_binding"}]


def _entry_public_params(entry: "ToolEntry") -> list[str]:
    try:
        params = entry.schema.get("parameters") or {}
        props = params.get("properties")
        if isinstance(props, dict):
            return [str(name) for name in props]
    except Exception:
        pass
    return _handler_public_params(entry.handler)


def _entry_has_public_param_schema(entry: "ToolEntry") -> bool:
    try:
        params = entry.schema.get("parameters") or {}
        return isinstance(params.get("properties"), dict)
    except Exception:
        return False


def _normalize_tool_call_args(entry: "ToolEntry", args: dict[str, Any]) -> None:
    tool_name = entry.name
    accepted = set(_entry_public_params(entry))
    aliases: dict[str, str] = {}
    aliases.update(_TOOL_ARG_ALIASES.get("*", {}))
    aliases.update(_TOOL_ARG_ALIASES.get(tool_name, {}))
    for alias, canonical in aliases.items():
        if alias in args and canonical in accepted and alias not in accepted and canonical not in args:
            args[canonical] = args.pop(alias)
    if tool_name == "delegate_start" and str(args.get("root") or "").strip() == "active_workspace":
        # #1304: the schema's documented default IS omission (the #882 rule), removed
        # before the configured-session selector check and the payload binder read it.
        args.pop("root")


def _prepare_public_builtin_args(entry: "ToolEntry", args: dict[str, Any], *, ctx: Any, registry: Any = None) -> str | ToolResult:
    """Normalize and validate only the model-visible builtin argument surface.

    This runs after capability/lineage availability checks but before path
    normalization, target selection, Python predispatch, or target-sensitive
    guards. Private dispatch carriers therefore cannot be supplied by the model
    and invalid public calls cannot trigger target work before rejection.
    A refused key and a forgotten required field are explained HERE, before any
    target is touched, in the names ``registry`` shows this caller (without one,
    the entry's own); that view never changes what is accepted. The late
    signature bind in the invocation gate keeps the generic message.
    """

    supplied = {str(key) for key in args}  # normalization may move or drop a name the call did send
    _normalize_tool_call_args(entry, args)
    supplied.update(str(key) for key in args)
    public_params = set(_entry_public_params(entry))
    # A handler may name a bounded set of execution-only parameters outside its
    # model-visible schema: a former wire shape, or another spelling with exactly one
    # meaning.  They stay absent from the schema, so only callers that send them
    # reach the handler, through this real registry path.  The handler still owns
    # the deterministic translation, named in its result, or a refusal naming the
    # ready call; this legacy-parameter step neither chooses a route nor special-cases a tool name.
    hidden_legacy = {
        str(name)
        for name in (getattr(entry.handler, "_hidden_legacy_params", ()) or ())
        if str(name)
    }
    accepted_params = public_params | hidden_legacy
    if _entry_has_public_param_schema(entry):
        unknown = [str(key) for key in args if key not in accepted_params]
        if unknown:
            return _format_tool_arg_error(
                entry,
                rejected=tuple(unknown),
                supplied=frozenset(supplied),
                registry=registry,
                args=args,
            )
    try:
        inspect.signature(entry.handler).bind(object(), **args)
    except TypeError:
        return _format_bind_failure(entry, args, registry)
    if (refusal := full_row_arguments(ctx, entry.name, args)) is not None:
        return refusal
    if entry.name == "verify_and_record":
        from ouroboros.tools.verify import verify_command_argument_error

        if command_error := verify_command_argument_error(ctx, args):
            return command_error
    if args.get("env_from_settings") is not None or args.get("secret_files_from_settings") is not None:
        from ouroboros.tools.process_facts import settings_reference_refusal  # before any model reads the call

        if (refusal := settings_reference_refusal(ctx, entry.name, args)) is not None:
            return refusal
    if entry.name == "browser_action" and isinstance(args.get("action"), str):
        norm_action = args["action"].strip().lower()
        if norm_action in {"click", "fill", "select", "evaluate", "screenshot", "scroll", "wait"}:
            args["action"] = norm_action
        if norm_action == "evaluate":
            from ouroboros.browser_policy import browser_script_block_reason

            if block_reason := browser_script_block_reason(ctx):
                return ToolResult(status="blocked", code="ACCESS_BLOCKED", text=f"⚠️ {block_reason}")
    elif entry.name in {"manage_schedules", "manage_project_folder"} and isinstance(args.get("action"), str):
        args["action"] = args["action"].strip().lower()
    return ""


def _build_builtin_target_binding(ctx: Any, name: str, args: dict[str, Any], *, checked_entries=frozenset()) -> Any:
    """Build the one private physical-target carrier for a builtin call."""

    operation = _target_binding_operation(name, args)
    if operation is None:
        return None
    if name == "review_change":
        from ouroboros.tools.review_change_binding import bind_review_change_dispatch

        return bind_review_change_dispatch(ctx, args, _registry().build_resolved_resource_binding)
    if operation == "work_cap":
        from ouroboros.tools.control_mind import prepare_task_cost_cap

        return prepare_task_cost_cap(ctx, args)
    if name in _SKILL_LIFECYCLE_TARGET_TOOLS:
        if name == "skill_review":
            from ouroboros.skill_review import bind_skill_review

            return bind_skill_review(ctx, args, bind=_registry().build_resolved_resource_binding)
        return _registry().build_resolved_resource_binding(
            ctx,
            root="skill_payload",
            operation="review",
            path=".",
            skill_name=str(args.get("skill") or ""),
        )
    if name in _PROCESS_TARGET_TOOLS or name == "verify_and_record":
        return _registry().build_resolved_resource_binding(
            ctx,
            operation=operation,
            process_cwd=str(args.get("cwd") or ""),
            bucket=str(args.get("bucket") or ""),
            skill_name=str(args.get("skill_name") or ""),
        )
    root = str(args.get("root") or "active_workspace")
    bucket = str(args.get("bucket") or "")
    skill_name = str(args.get("skill_name") or "")

    def _one(path: str, selected_operation: str = operation) -> Any:
        binding = _registry().build_resolved_resource_binding(
            ctx,
            root=root,
            operation=selected_operation,
            path=path or ".",
            bucket=bucket,
            skill_name=skill_name,
        )
        return replace(binding, checked_write_entry=True) if path in checked_entries else binding

    # Repository selection is a dispatch fact, shared by the handler and every
    # guard. A path filter is resolved inside that selected repository; it must
    # never choose the repository by itself.
    if name == "vcs_read":
        repository = str(args.get("repository") or ".")
        selected = _one(repository)
        repo = selected.target_path
        from ouroboros.launch_roots import packaged_body

        if packaged_body(repo):  # Git there would answer for whatever repository the library lies in
            raise ValueError("this installation runs Ouroboros from a Python package, which has no Git history: read its "
                             "files with read_file(root='system_repo'); history needs a source checkout.")
        if not repo.is_dir() or (args.get("repository") and not (repo / ".git").exists()):
            seen = ("there is no such folder" if not repo.exists() else "that is not a folder" if not repo.is_dir() else
                    "that folder holds no .git of its own; status, diff, log and show take such a folder as path")
            raise ValueError(f"a repository was looked for at {repo}, and {seen}. repository names a Git worktree root "
                             "inside one of vcs_read's two roots; without it that root itself is read. Nothing was read.")
        path = str(args.get("path") or "")
        if path:
            from ouroboros.tools.vcs_read import repository_entry

            normalized_path = repository_entry(
                ctx, root, repo, path, worktree_spelling=str(args.get("action") or "") in {"status", "diff"})
            parts = pathlib.PurePosixPath(normalized_path).parts
            if (pathlib.PurePosixPath(normalized_path).is_absolute() or ".." in parts
                    or normalized_path.startswith(":") or not normalized_path.strip()):
                raise ValueError(f"path={path!r} is not a literal path inside {repo}: it is written from that folder, "
                                 "neither blank nor with '..' or a leading ':'. Nothing was read.")
            # The target is the entry Git reads: matchers that resolve still see a symlink's
            # current referent, ancestry checks see the entry; confinement uses the referent.
            target = pathlib.Path(os.path.normpath(repo / normalized_path))
            if not target.resolve(strict=False).is_relative_to(repo):
                raise ValueError(f"path={path!r} resolves outside {repo}. Nothing was read.")
        else:
            target = repo
        # Preserve the original resource root for Presence grants and relative
        # protected-artifact policy paths. Git executes only in the selected
        # worktree, carried separately from those policy coordinates.
        return replace(selected, target_path=target, repository_path=repo)

    if name == "write_file" and args.get("files"):
        return tuple(
            _one(str(item.get("path") or ""))
            for item in args.get("files") or []
            if isinstance(item, dict)
        )
    if name == "apply_patch":
        from ouroboros.tools.edit_ops import _parse_patch

        ops, error = _parse_patch(str(args.get("patch") or ""))
        return tuple(_one(op.path, "edit" if op.kind == "update" else "write") for op in ops) if not error else ()
    if name == "edit_batch":
        return tuple(
            _one(str(item.get("path") or ""))
            for item in args.get("edits") or []
            if isinstance(item, dict)
        )
    return _one("." if name == "delegate_start" else str(args.get("path") or "."))


def _binding_items(binding: Any) -> tuple[Any, ...]:
    """The resource targets a binding reaches; a decision subject (a dict: ``prepare_task_cost_cap``) reaches none."""
    if binding is None or isinstance(binding, dict):
        return ()
    return binding if isinstance(binding, tuple) else (binding,)


def _binding_set_targets_system_repo(ctx: Any, binding: Any) -> bool:
    items = _binding_items(binding)
    return bool(items) and any(_registry().binding_targets_system_repo(ctx, item) for item in items)


def serving_body_refusal(ctx: Any, binding: Any, name: str, *, intrinsic: bool) -> tuple[str, ...]:
    """``(code, words)`` of the body owner's refusal (a managed deployment, an installed package) of the repository
    mutation ``name`` that lands in the serving checkout itself (``deployment_policy.body_replacement_refusal``): an edit
    there or a moved HEAD reaches the program at its next restart. A bound body candidate, an isolated child's worktree
    and every other workspace answer ``()``, as does an install that owns its checkout. ``intrinsic`` tools act on the
    context's own body root (the candidate, when one is bound)."""
    from ouroboros.body_candidate import serving_repo_dir_for
    from ouroboros.deployment_policy import PACKAGED_BODY, body_owner, body_replacement_refusal
    from ouroboros.launch_roots import packaged_body
    from ouroboros.tool_access import path_is_relative_to

    refusal = body_replacement_refusal()
    if not refusal:
        return ()
    serving = serving_repo_dir_for(ctx).resolve(strict=False)
    items = () if intrinsic else _binding_items(binding)
    targets = [item.repository_path or item.target_path for item in items] or [system_repo_dir_for(ctx)]
    if not any(path_is_relative_to(pathlib.Path(target).resolve(strict=False), serving) for target in targets):
        return ()
    if body_owner() == PACKAGED_BODY:
        return "PACKAGED_INSTALLATION", f"{name!r} would change the installed program. {refusal}"
    # An administrator's package is a library too: no body candidate is made of it (``body_candidate``).
    changed, elsewhere = (("installed program", "a separate source checkout") if packaged_body() else
                          ("serving checkout", "a body candidate or another workspace"))
    return "MANAGED_BY_DEPLOYMENT", (
        f"{name!r} would change the {changed}. {refusal} Author the change in {elsewhere}; it reaches this "
        "installation only through its administrator.")


def required_extension_refusal(binding: Any) -> str:
    """A managed deployment's refusal of a file edit landing in a package it requires, or starting a second package
    of that name under the data skills folder (``deployment_extensions.payload_write_refusal``); "" otherwise, and
    always unmanaged. A shell or process outside these editors is the deployment's operating-system boundary."""
    from ouroboros.deployment_extensions import payload_write_refusal

    for item in _binding_items(binding):
        if refusal := payload_write_refusal(item.target_path, data_root=item.state_drive_root):
            return refusal
    return ""


def _user_files_binding_reaches_repo(ctx: Any, binding: Any) -> bool:
    """Whether a ``user_files`` target physically lands in what Ouroboros owns: its repository, or the data drive with
    its settings, memory and state.

    ``binding_targets_system_repo`` compares the SELECTED ROOT's base, and
    ``user_files`` resolves to the owner's home (the whole host on a cyber_pro
    install), which can CONTAIN both. A path of theirs reached under that name
    therefore answers no there while still being self-modification, so the
    light gate reads the resolved target instead of the root name. Only
    ``user_files`` needs this: every other root's base is a data/payload
    location the gate already classifies correctly.
    """
    from ouroboros.tool_access_user_files import ouroboros_owns

    return any(item.root == "user_files" and item.target_path is not None
               and ouroboros_owns(ctx, pathlib.Path(item.target_path)) for item in _binding_items(binding))


def _binding_set_is_light_restricted(ctx: Any, binding: Any) -> bool:
    """Whether light mode must treat this file/VCS target as internal state."""
    items = _binding_items(binding)
    return bool(items) and any(
        _registry().binding_targets_system_repo(ctx, item)
        or (item.root == "runtime_data" and item.source == "runtime_data")
        for item in items
    )


def _light_binding_failure_redirect(name: str, args: dict[str, Any]) -> str:
    """Project an existing light-mode UX redirect after a failed target bind."""

    try:
        from ouroboros.config import get_runtime_mode

        if get_runtime_mode() == "light":
            return _registry().light_cognitive_or_root_redirect(name, args) or ""
    except Exception:
        pass
    return ""


def _light_binding_failure_result(
    name: str,
    args: dict[str, Any],
) -> str | ToolResult | None:
    """Retain cognitive text while typing the structurally distinct root redirect."""

    redirect = _light_binding_failure_redirect(name, args)
    if not redirect:
        return None
    try:
        root = _registry().normalize_root(str(args.get("root") or "active_workspace"))
    except ValueError:
        root = "active_workspace"
    if root == "active_workspace":
        # This branch is reached only for the user_files redirect (the cognitive
        # one needs root=runtime_data), so the code names the demanded root: the
        # recovery walk credits the retry only against the root it names.
        return ToolResult(
            status="blocked",
            code="ROOT_REQUIRED_USER_FILES",
            text=redirect,
        )
    return redirect


def delegate_payload_binding_refusal(ctx: Any, exc: Exception) -> ToolResult:
    """A complete skill-payload selector the binder could not resolve (#1304): a typed,
    definite no-run that names the selector and its repair, plus the one durable
    START_BLOCKED attempt row a pre-custody refusal owes (D5)."""
    from ouroboros.delegate_evidence import record_start_blocked
    from ouroboros.delegate_shared import _fail

    record_start_blocked(ctx, str(getattr(ctx, "task_id", "") or ""), "payload_selector_unresolved")
    return _fail("delegate_start", "payload_selector_unresolved",
                 f"root='skill_payload' with this bucket/skill_name selects no payload you can write: {exc}. "
                 "Name an installed skill exactly, or omit root (root='active_workspace') for ordinary "
                 "workspace delegation.", definitely_unrun=True)


_VCS_READ_ROOTS = (" vcs_read itself takes root='active_workspace' or 'system_repo' only. A delegated run's private copy "
                   "is read with read_file/list_files by its path; after the run, its saved result through the run "
                   "result's patch_read/manifest_read, or vcs_read(action='diff', base=<baseline_id>, head=<result_commit>).")


class BindingRefused(Exception):
    """A binder's own typed refusal of the call (``control_mind.prepare_task_cost_cap``), answered as it is."""

    def __init__(self, result: ToolResult):
        super().__init__(result.text)
        self.result = result


def _binding_error_text(name: str, root: str, exc: Exception) -> str | ToolResult:
    if isinstance(exc, BindingRefused):
        return exc.result
    if name == "review_change":
        from ouroboros.tools.review_change_binding import ReviewChangeArgumentError

        if isinstance(exc, ReviewChangeArgumentError):
            return ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
                f"⚠️ TOOL_ARG_ERROR (review_change): {exc}. No reviewer was dispatched."))
    detail = str(exc)
    if detail.startswith("SKILL_REDIRECT_BLOCKED:"):
        return f"⚠️ {detail}"
    if detail.startswith("profile=") and " cannot " in detail:
        return ToolResult(
            status="blocked",
            code="ACCESS_BLOCKED",
            text=f"⚠️ TOOL_ACCESS_BLOCKED: {detail.rstrip('.')}.",
        )
    if isinstance(exc, _registry().UserFilesPathBlockedError) and name in {
        "read_file", "list_files", "search_code",
    }:
        return f"⚠️ USER_FILES_PATH_BLOCKED: {detail}"
    if root == "skill_payload" and name in {"write_file", "edit_text", "edit_batch", "apply_patch"}:
        return f"⚠️ SKILL_PAYLOAD_ARG_ERROR: {detail}"
    prefixes = {
        "read_file": "READ_FILE_ERROR",
        "list_files": "LIST_FILES_ERROR",
        "search_code": "SEARCH_ERROR",
        "query_code": "TOOL_ARG_ERROR (query_code)",
        "write_file": "WRITE_FILE_ERROR",
        "edit_text": "EDIT_TEXT_ERROR",
        "edit_batch": "EDIT_BATCH_ERROR",
        "apply_patch": "APPLY_PATCH_ERROR",
        "vcs_read": "GIT_ERROR",
        "vcs_pull_ff": "PULL_ERROR",
        "vcs_restore": "RESTORE_ERROR",
        "vcs_revert": "REVERT_ERROR",
        "skill_review": "SKILL_REVIEW_ERROR",
        "skill_preflight": "SKILL_PREFLIGHT_ERROR",
        "submit_skill_to_hub": "SUBMIT_BLOCKED",
        "run_command": "SHELL_CWD_BLOCKED",
        "run_script": "SCRIPT_CWD_BLOCKED",
        "start_service": "SHELL_CWD_BLOCKED",
        "verify_and_record": "VERIFY_ERROR",
    }
    text = f"⚠️ {prefixes.get(name, 'TOOL_ERROR')}: {type(exc).__name__}: {detail}"
    if name == "query_code":
        return ToolResult(status="error", code="TOOL_ARG_ERROR", text=text)
    if name == "vcs_read":  # the profile's vcs roots above are wider than this reader's own two
        if isinstance(exc, ValueError):
            # A root, repository or path the call named wrongly is the call's own argument fault, typed
            # like query_code's (status error, so tools.jsonl and the task feed count it); a failure of
            # the binding machinery itself (OSError, RuntimeError) stays the Git terminal below.
            return ToolResult(status="error", code="TOOL_ARG_ERROR",
                              text=f"⚠️ TOOL_ARG_ERROR (vcs_read): {detail}{_VCS_READ_ROOTS}")
        return ToolResult(status="ok", code="GIT_ERROR", text=text + _VCS_READ_ROOTS)
    if name not in prefixes:
        return ToolResult(status="error", code="TOOL_ERROR", text=text)
    return text


def _shown_parameters(entry: "ToolEntry", registry: Any) -> Dict[str, Any]:
    """The ``parameters`` this caller is shown: the registry's projection for its profile, else the entry's own."""
    schema = entry.schema if registry is None else registry._schema_for_entry(entry)["function"]
    parameters = schema.get("parameters") if isinstance(schema, dict) else None
    return parameters if isinstance(parameters, dict) else {}


def _format_tool_arg_error(entry: "ToolEntry", *, rejected: tuple[str, ...] = (),
                           supplied: frozenset[str] = frozenset(), registry: Any = None,
                           args: Dict[str, Any] | None = None) -> str:
    """The text of a refusal already made: it decides nothing and prints no argument value."""
    shown = _shown_parameters(entry, registry)
    properties = shown.get("properties")
    params = [str(name) for name in properties] if isinstance(properties, dict) else _entry_public_params(entry)
    accepted = ", ".join(params) if params else "none"
    # ``rejected`` holds every refused key; only those safe to repeat are listed. The
    # later invocation gate passes no keys, names or registry and gets the generic form.
    listed = [text for name in sorted(rejected) if (text := shown_arg_name(name, params))]
    # A slipped NAME is explained, never applied: the call stays the model's to make.
    # Without the registry's catalog another tool's real parameter cannot be told
    # from a slip, so nothing is guessed.
    root_note = "root" in rejected and "cwd" in params and entry.name in {"run_command", "run_script", "start_service"}
    hints: list[tuple[str, str]] = []
    if rejected and registry is not None:
        vocabulary = {name for other in registry._entries.values() for name in _entry_public_params(other)}
        # The existing root guidance already points to cwd; a second key cannot unambiguously claim it.
        hints = arg_name_hints(rejected, params, supplied=supplied | {"cwd"} if root_note else supplied,
                               vocabulary=vocabulary)
    guess = "".join(f"Did you mean '{candidate}' for '{slipped}'? " for slipped, candidate in hints)
    renamed = {candidate for _, candidate in hints}  # a field this reply renames a key to is not also forgotten
    # ``args`` is the refused call itself (the generic form has none): beside the refused keys the reply
    # also names the required fields the call forgot, read from the projection above.
    missing = ([name for name in missing_public_params(entry.handler, shown, args) if name not in renamed]
               if args is not None else [])
    named = ((f"unsupported argument(s): {', '.join(listed)}. " if listed else "")
             + (f"missing required argument(s): {', '.join(missing)}. " if missing else ""))
    hint = ""
    if root_note:
        hint = (" Use cwd=system_repo or cwd=system_repo/subdir, not root."
                if len(rejected) == 1 and "cwd" not in supplied
                else " Choose the working directory with cwd, not root.")
    return (
        f"⚠️ TOOL_ARG_ERROR ({entry.name}): invalid arguments for {entry.name}. "
        f"{named}{guess}Accepted parameters: {accepted}.{hint}"
    )


def _format_bind_failure(entry: "ToolEntry", args: Dict[str, Any], registry: Any = None) -> str:
    """The message for a call the handler's OWN signature refused.

    Nothing here refuses on its own: the signature already did. The shown
    schema only NAMES what the call forgot, and only for a field the handler
    declares with no default. A call the signature accepts is never refused here.
    """
    return _format_tool_arg_error(entry, args=args, registry=registry)


def _resolve_python_predispatch(
    registry: Any,
    name: str,
    args: Dict[str, Any],
    runtime_mode: str,
    effective_constraint: Any,
    resolved_binding: Any = None,
    targets_system_repo: bool = False,
) -> tuple[Dict[str, Any], Any, str | ToolResult | None]:
    """Resolve an exact python/python3 request ONCE, before the shell guard.

    Every downstream guard and the handler therefore see byte-identical
    argv; launchers must not select an interpreter after this boundary.
    Python never EXECUTES a candidate; node probes post-gates instead.

    start_service's ``cmd`` shape is judged here, on the original list that
    resolution would stringify. Dispatch's admission refusals precede this
    call; its Light start_service refusal follows it, so that launch is left
    to it.
    """
    if name == "start_service" and not (runtime_mode == "light" and targets_system_repo):
        from ouroboros.tools.services import start_service_command_refusal

        if refusal := start_service_command_refusal(args.get("cmd")):
            return args, None, refusal
    args, python_resolution = resolve_process_python(
        registry._ctx,
        name,
        args,
        runtime_mode=runtime_mode,
        effective_constraint=effective_constraint,
        resolved_binding=resolved_binding,
    )
    record_interpreter_resolution(registry._ctx, python_resolution)
    if python_resolution is not None and python_resolution.error_reason:
        if python_resolution.error_reason == "cwd_resolution_failed":
            # The failure is the CWD CONFINEMENT policy, not interpreter
            # availability: the resolver could not prove the working directory
            # is inside an allowed root, so no interpreter question was ever
            # reachable. Reuse the canonical shell-CWD denial so the agent gets
            # the actionable root list instead of a misleading "interpreter
            # unavailable" (which twice sent agents hunting for python instead
            # of fixing cwd). The resolver refused the LAUNCH for a policy
            # reason, and the typed SHELL_CWD_BLOCKED status lands in the
            # policy-denial family instead of degrading execution.
            return args, python_resolution, _registry().shell_cwd_block_message(
                registry._ctx,
                str((args or {}).get("cwd") or ""),
                operation="service" if name == "start_service" else "shell",
            )
        return args, python_resolution, ToolResult(
            status="unavailable",
            code="CAPABILITY_UNAVAILABLE",
            text=(
                "⚠️ PYTHON_INTERPRETER_UNAVAILABLE: Ouroboros could not prove "
                "the target interpreter for this launch surface "
                f"({python_resolution.error_reason}). The process was not started."
                + (" The skill's Python packages need their own environment: toggle_skill enabled=true re-points "
                   "or reinstalls it; an explicitly named interpreter runs as written."
                   if python_resolution.error_reason == "skill_env_python_unavailable" else "")
            ),
            meta={"reason": python_resolution.error_reason},
        )
    return args, python_resolution, None
