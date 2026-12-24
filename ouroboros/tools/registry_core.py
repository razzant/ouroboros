"""Tool registry execution authority: load modules, expose schemas, dispatch safely.

The class body is the parent's tip bytes (D04 remainder), re-homed by the F3.1
typed-organ lane; the parent ``ouroboros/tools/registry.py`` stays as the
compatibility facade and re-exports every moved name, so historical imports and
monkeypatch targets keep working unchanged. The D02 deltas carried here are the
typed dispatch path (``execute_result``/``_execute_legacy_text`` + the
``LegacyTextResultAdapter`` boundary) and the first-party/scoped duplicate-name
hard-fail with visible extension/MCP collision evidence.
"""

from __future__ import annotations

import copy
import inspect
import logging
import pathlib
from dataclasses import replace
from typing import Any, Callable, Dict, List, NamedTuple, Optional

import ouroboros.tools.extension_dispatch as extension_dispatch
import ouroboros.tools.registry_guard_process as registry_guard_process
import ouroboros.tools.registry_guards as registry_guards
import ouroboros.tools.shell_guards as shell_guards
import ouroboros.tools.tool_resolution as tool_resolution
from ouroboros.runtime_mode_policy import (
    PROTECTED_RUNTIME_PATHS,
    core_patch_notice,
    mode_allows_protected_write,
    mode_has_unrestricted_agency,
    protected_paths_in,
    protected_write_block_message,
)
from ouroboros.tool_policy import (BUILTIN_NAMESPACE, call_label, miss_form, miss_label, miss_namespace,
                                   name_miss_guidance, tool_namespace, unaddressed_miss_guidance, usable_selectors)
from ouroboros.tool_capabilities import (
    ACTING_SUBAGENT_MODE,
    acting_tool_names_for_context,
    schema_selection_tools_for_context,
    LOCAL_READONLY_SUBAGENT_MODE,
    LOCAL_READONLY_SUBAGENT_TOOL_NAMES,
)
from ouroboros.tool_access import (
    active_tool_profile,
    decide_tool_access,
    light_cognitive_or_root_redirect,
    shell_cwd_block_message,
    workspace_mode_block_reason,
)
from ouroboros.tools.arg_feedback import argument_type_refusal
from ouroboros.tools.tool_catalog import (
    DuplicateToolNameError as _DuplicateToolNameError,
    ToolCatalog as _ToolCatalog,
    ToolEntry,
    partition_shadowed_tools as _partition_shadowed_tools,
)
from ouroboros.tools.tool_context import ToolContext
from ouroboros.tools.tool_resolution import (
    _GENERIC_VCS_TARGET_TOOLS,
    _binding_set_is_light_restricted,
    _binding_set_targets_system_repo,
    _build_builtin_target_binding,
    _target_binding_operation,
    _user_files_binding_reaches_repo,
    active_repo_dir_for,
    system_repo_dir_for,
)
from ouroboros.tools.tool_result import (
    LegacyTextResultAdapter,
    ToolResult,
    _TOOL_RESULT_ATTR,
    _compose_execute_result_result,
    _install_tool_result_sidecar,
    _published_tool_result,
    _restore_tool_result_sidecar,
    _replace_tool_result,
    safety_refusal,
)
from ouroboros.tools.registry_guards import (
    _builtin_tool_availability,
    _disabled_tools,
    _resource_allowed,
)
from ouroboros.contracts.task_constraint import VALID_WRITE_SURFACES, normalize_task_constraint

# The logger name is pinned to the parent's literal namespace so the re-homing
# does not silently rename the log stream.
log = logging.getLogger("ouroboros.tools.registry")


_PROCESS_COMMAND_TOOLS = frozenset({"run_command", "run_script", "start_service"})
# verify_and_record runs the agent's declared `check` like a command, so it must clear the
# same PRE-EXECUTION shell guards (subagent-secret read, protected-artifact read, sudo,
# protected-root / workspace-state / light-mode writes) — that pre-exec filter is the
# security boundary and blocks a forbidden mutation BEFORE the handler runs, so a guarded
# check cannot mutate protected state and then leave a host-attested PASS receipt. It is
# deliberately NOT in _PROCESS_COMMAND_TOOLS: those POST-execution checks (owner-file
# restore, light-repo diff, git-ref tripwire) run AFTER the handler has already written the
# receipt, so they would only annotate the returned text, not gate the durable receipt —
# adding them would give false assurance while the pre-exec guards already do the gating.
_SHELL_GUARDED_TOOLS = _PROCESS_COMMAND_TOOLS | {"verify_and_record"}


def _shell_guard_required(name: str, args: Dict[str, Any]) -> bool:
    """A verification receipt needs shell guards only when it runs a check."""
    from ouroboros.shell_parse import verify_run_kind

    return name in _SHELL_GUARDED_TOOLS and (name != "verify_and_record" or bool(verify_run_kind(args)))


_REPO_MUTATION_TOOLS = frozenset({
    "write_file",
    "commit_reviewed",
    "vcs_commit_reviewed",
    "edit_text",
    "apply_patch",
    "edit_batch",
    "vcs_revert",
    "vcs_pull_ff",
    "vcs_restore",
    "vcs_rollback",
    "promote_to_stable",
    # PR integration tools mutate the local worktree/refs.
    "fetch_pr_ref",
    "create_integration_branch",
    "cherry_pick_pr_commits",
    "stage_adaptations",
    "stage_pr_merge",
})
_SYSTEM_INTRINSIC_REPO_MUTATION_TOOLS = frozenset({
    "commit_reviewed",
    "vcs_commit_reviewed",
    "vcs_rollback",
    "promote_to_stable",
    "fetch_pr_ref",
    "create_integration_branch",
    "cherry_pick_pr_commits",
    "stage_adaptations",
    "stage_pr_merge",
})


def _alias_hidden(ctx: Any, entry: ToolEntry) -> bool:
    """Hide exact duplicate spellings and legacy MCP-only door outside sealed ceilings."""
    if entry.name == "call_mcp_tool" or (entry.name in {"vcs_commit_reviewed", "ocr_pdf"} and entry.alias_for):
        from ouroboros.presence_authority import presence_ceiling_from_context

        return presence_ceiling_from_context(ctx) is None
    return bool(entry.alias_for)


def _presence_tool_allowed(ctx: Any, name: str) -> bool:
    """Positive ceiling for host-admitted presence work; absent is byte-compatible."""

    from ouroboros.presence_authority import (
        presence_ceiling_allows_tool,
        presence_ceiling_from_context,
    )

    ceiling = presence_ceiling_from_context(ctx)
    if name == "finish_task":
        from ouroboros.dialogue_provenance import is_presence_task
        return ceiling is None or not is_presence_task({"metadata": getattr(ctx, "task_metadata", {})})
    if name in {"presence_finish", "presence_cancel_work"}:
        return ceiling is not None
    return ceiling is None or presence_ceiling_allows_tool(ceiling, name)


PRESENCE_RESOURCE_BLOCKED = "⚠️ PRESENCE_RESOURCE_BLOCKED: the resolved target is outside this presence task's positive resource ceiling."


def _presence_binding_allowed(ctx: Any, binding: Any) -> bool:
    """The ceiling, or a read of exactly a retained ``input_files`` copy handed to this task (#2593)."""
    from ouroboros.delegate_readonly_inputs import prepared_copy_read
    from ouroboros.presence_authority import presence_ceiling_allows_binding, presence_ceiling_from_context

    ceiling = presence_ceiling_from_context(ctx)
    if ceiling is None or binding is None:
        return True
    items = binding if isinstance(binding, tuple) else (binding,)
    return bool(items) and all(presence_ceiling_allows_binding(ceiling, item) or prepared_copy_read(ctx, item)
                               for item in items)


def _presence_bound_args(ctx: Any, name: str, args: Any, *, bound_search: bool = False) -> tuple[dict[str, Any], str]:
    try:
        from ouroboros.presence_authority import apply_presence_argument_bindings, presence_ceiling_from_context

        ceiling = presence_ceiling_from_context(ctx)
        if ceiling is not None and dict(args or {}).get("repo"):
            from ouroboros.tools.github import get_tools as github_tools

            if name in {entry.name for entry in github_tools()}:
                grant = next((item for item in ceiling.tool_grants if item.name == name), None)
                if grant is None or not any(binding.argument_path == ("repo",) for binding in grant.bindings):
                    return {}, (
                        "⚠️ PRESENCE_ARGUMENT_BINDING_BLOCKED: an explicit GitHub repository "
                        "requires the presence's host-selected repo argument binding."
                    )
        bound = apply_presence_argument_bindings(ctx, name, dict(args or {}))
        admission = "web_search" if bound_search else name
        if not _presence_tool_allowed(ctx, admission):
            return {}, (f"⚠️ PRESENCE_CAPABILITY_BLOCKED: {miss_label(admission)} is outside this presence task's "
                        f"positive capability ceiling.{miss_form(admission)}")
        if ceiling is not None and name == "forward_to_worker":
            # A selected forward keeps its own tree and reaches only this binding's work.
            from ouroboros.presence_authority import presence_work_refusal

            refusal = presence_work_refusal(ctx, str(bound.get("task_id") or ""), same_tree=True)
            if refusal:
                return {}, refusal
        return bound, ""
    except Exception as exc:
        return {}, f"⚠️ PRESENCE_ARGUMENT_BINDING_BLOCKED: {exc}"


def _configured_delegate_selector(ctx: Any, name: str, args: dict[str, Any]) -> bool:
    """Configured-actor validation PRECEDES generic target binding.

    A configured session child passing any exact-resource selector gets the
    handler's precise configured_actor_resource_mismatch (which also records
    the START_BLOCKED attempt row), not the generic payload-binding
    TOOL_ACCESS_BLOCKED that twice read as "workspace authority lost" and
    pushed the nanny into native rebuilds."""
    return (
        name == "delegate_start"
        and isinstance(getattr(ctx, "_configured_actor_bootstrap", None), dict)
        and not str(args.get("retry_of") or "").strip()
        and any(str(args.get(key) or "").strip()
                for key in ("root", "bucket", "skill_name"))
    )


_ACTING_NO_WORKSPACE_REPO_RESULT = ToolResult(
    status="blocked",
    code="ACCESS_BLOCKED",
    text=(
        "⚠️ ACTING_NO_WORKSPACE_BLOCKED: this acting subagent has no resolved isolated "
        "workspace; write only to root=task_drive, root=artifact_store, or root=user_files. "
        "active_workspace/system_repo map to the live Ouroboros repo and are blocked."
    ),
)
_ACTING_NO_WORKSPACE_PROCESS_RESULT = ToolResult(
    status="blocked",
    code="ACCESS_BLOCKED",
    text=(
        "⚠️ ACTING_NO_WORKSPACE_BLOCKED: shell/coding/service/integration tools need an "
        "isolated workspace (their default target is the live repo). Schedule a self_worktree "
        "/ external_workspace child for that work."
    ),
)
_LIGHT_START_SERVICE_RESULT = ToolResult(
    status="blocked",
    code="LIGHT_MODE_BLOCKED",
    text="⚠️ LIGHT_MODE_BLOCKED: runtime_mode=light refuses start_service against the Ouroboros repository because long-running services can mutate after initial tool checks. For external services, set cwd under user_files, task_drive, or artifact_store; switch to advanced/pro only for reviewed Ouroboros self-modification.",
)



def _dynamic_tool_schema(tool: Dict[str, Any]) -> Dict[str, Any]:
    """The provider tool schema of one extension/MCP descriptor."""
    return {"type": "function", "function": {
        "name": tool["name"], "description": tool.get("description", ""),
        "parameters": tool.get("schema", {"type": "object", "properties": {}}),
    }}


def _protected_write_block_result(*, path: str, runtime_mode: str, action: str) -> ToolResult:
    return ToolResult(
        status="blocked",
        code="CORE_PROTECTION_BLOCKED",
        text=protected_write_block_message(
            path=path,
            runtime_mode=runtime_mode,
            action=action,
        ),
    )


def _append_shell_core_notice(
    result: str | ToolResult, raw_cmd: Any, *, paths: list[str] | None = None,
) -> str | ToolResult:
    """Attach the same protected-change notice used by editor writes.

    The shell guard deliberately returns ``None`` for Pro/Cyber rewrites, so
    the post-execution path records that a protected surface was attempted
    without turning the mode-aware allowance into an unreviewed success claim.
    """
    text = (" ".join(str(part) for part in raw_cmd)
            if isinstance(raw_cmd, list) else str(raw_cmd or "")).replace("\\", "/").lower()
    paths = list(paths or [path for path in sorted(PROTECTED_RUNTIME_PATHS) if path.lower() in text])
    if not paths:
        return result
    notice = core_patch_notice(paths)
    if isinstance(result, ToolResult):
        if result.status == "blocked":
            return result
        return _replace_tool_result(result, text=result.text + "\n\n" + notice)
    return str(result) + "\n\n" + notice


def _stamp_safety_override(name: str, res: str | ToolResult, safety_msg: Any) -> str | ToolResult:
    """Preserve ``safety_overridden`` on early/environment error returns after a released DANGEROUS call."""
    if not getattr(safety_msg, "overridden", False):
        return res
    typed = res if isinstance(res, ToolResult) else LegacyTextResultAdapter.from_text(name, res)
    return _replace_tool_result(typed, meta_updates={"safety_overridden": True})


# What policy_hidden_reason says for each cause the one built-in visibility rule names; an alias says
# nothing (callable, never advertised: discovery answers as for any non-public name).
_HIDDEN_REASON_TEXT = {
    "disabled": "disabled by this task's contract (disabled_tools)",
    "presence": "outside this presence task's positive capability ceiling",
    "network": "resource_blocked (network=false)",
    "readonly": "hidden by the read-only subagent profile",
    "acting": "hidden by the acting subagent profile",
}


class _BuiltinView(NamedTuple):
    """The task facts the built-in visibility rule reads, taken once per reader call."""

    disabled: frozenset
    readonly: bool
    acting_names: Optional[frozenset]
    for_dispatch: bool


class ToolRegistry:
    """Tool registry; modules export ``get_tools()``."""

    def __init__(self, repo_dir: pathlib.Path, drive_root: pathlib.Path):
        self._entries: Dict[str, ToolEntry] = {}
        self._ctx = ToolContext(repo_dir=repo_dir, drive_root=drive_root)
        # Load-time omissions are FACTS OF THIS PROCESS (a tool module that failed
        # to import stays missing until restart); schemas() rebuilds start from
        # them instead of an empty list so the ledger never forgets them (H3).
        self._module_load_omissions: List[Dict[str, Any]] = []
        self._capability_omissions: List[Dict[str, Any]] = []
        self._base_catalog = self._load_modules()
        self._capability_omissions = [dict(item) for item in self._module_load_omissions]
        self._entries.update(self._base_catalog.entries)
        self._entry_origins = dict(self._base_catalog.origins)
        self._scoped_entries: Dict[str, ToolEntry] = {}
        self._handler_overrides: Dict[str, Callable] = {}

    _FROZEN_TOOL_MODULES = [
        "browser", "compact_context", "control",
        "core", "delegate", "edit_ops", "followup", "git", "git_pr", "git_rollback", "github",
        "health", "imagegen", "join_ledger", "knowledge", "mcp_sign_in", "media", "memory_tools", "plan_review",
        "preflight_review",
        "project_journal", "presence", "peer_letter", "peer_delegate",
        "recent_tasks",
        "query_code", "query_data", "review", "review_change", "search", "secret_hitl", "services", "shell", "skill_exec",
        "skill_publish", "skill_preflight", "skill_source_tools", "subagent_integration", "task_retention", "task_tree",
        "tool_discovery", "vcs_read", "verify", "video_tools", "vision",
    ]

    def _load_modules(self) -> _ToolCatalog:
        """Load frozen or package-discovered tool modules."""
        import importlib
        import sys

        if getattr(sys, 'frozen', False):
            module_names = self._FROZEN_TOOL_MODULES
        else:
            import pkgutil
            import ouroboros.tools as tools_pkg
            module_names = [
                m for _, m, _ in pkgutil.iter_modules(tools_pkg.__path__)
                if not m.startswith("_") and m != "registry"
            ]

        catalog_entries = []
        for modname in module_names:
            try:
                mod = importlib.import_module(f"ouroboros.tools.{modname}")
                if hasattr(mod, "get_tools"):
                    for index, entry in enumerate(mod.get_tools()):
                        catalog_entries.append(
                            (f"ouroboros.tools.{modname}.get_tools[{index}]", entry)
                        )
            except Exception as exc:
                log.warning(
                    "Failed to load tool module %s", modname, exc_info=True)
                # A failed module silently omits EVERY tool it exports; record it
                # in the durable capability ledger, not only the process log (H3).
                self._module_load_omissions.append({
                    "surface": "tools",
                    "reason": "module_load_failed",
                    "module": modname,
                    "error": f"{type(exc).__name__}: {exc}",
                })
        # Duplicate detection deliberately happens outside the import-degrade
        # boundary: a first-party name collision is a broken catalog, not an
        # optional module import failure that startup may silently omit.
        return _ToolCatalog(catalog_entries)

    def set_context(self, ctx: ToolContext) -> None:
        self._ctx = ctx
        self._bind_schedule_door()

    def _bind_schedule_door(self) -> None:
        """Each task binding drops this registry's own adapter and binds it again only for a run of an older schedule
        its receipt confirms (``loop_completion_schema.schedule_door``). A frozen registry's door keeps its name."""
        from ouroboros.loop_completion_schema import SCHEDULE_DOOR, schedule_door_entry, schedule_finish

        entry = self._scoped_entries.get(SCHEDULE_DOOR)
        if entry is not None and entry.handler is schedule_finish:
            for table in (self._entries, self._scoped_entries, self._entry_origins):
                table.pop(SCHEDULE_DOOR, None)
        if SCHEDULE_DOOR not in self._entries and (door := schedule_door_entry(self._ctx)) is not None:
            self.register(door, origin="ouroboros.loop_completion_schema.schedule_door_entry")

    def _retry_schedule_door(self) -> bool:
        """A busy first receipt read is not a lifetime unbind: catalog reads and dispatch read it again (no-op once bound,
        and for any task without a frozen ceiling). True when the adapter is bound now."""
        from ouroboros.loop_completion_schema import SCHEDULE_DOOR, schedule_door_entry

        ctx = getattr(self, "_ctx", None)
        if SCHEDULE_DOOR in self._entries:
            return bool(getattr(ctx, "_schedule_door", None))
        if ctx is None or not (getattr(ctx, "task_contract", {}) or {}).get("capability_ceiling"):
            return False
        if (door := schedule_door_entry(ctx)) is None:
            return False
        self.register(door, origin="ouroboros.loop_completion_schema.schedule_door_entry")
        return True

    def copy_for(self, ctx: ToolContext) -> "ToolRegistry":
        """This catalog bound to ``ctx``; handlers the copy rebinds (``override_handler``) stay its own."""
        view = copy.copy(self)
        view._ctx = ctx
        view._entries, view._scoped_entries = dict(self._entries), dict(self._scoped_entries)
        view._entry_origins, view._handler_overrides = dict(self._entry_origins), dict(self._handler_overrides)
        return view

    def register(self, entry: ToolEntry, *, origin: str = "") -> None:
        """Register one task-scoped entry without mutating the base catalog."""
        scoped_origin = str(origin or "").strip()
        if not scoped_origin:
            handler = entry.handler
            handler_module = str(getattr(handler, "__module__", "") or "unknown")
            handler_name = str(
                getattr(handler, "__qualname__", "")
                or getattr(handler, "__name__", "")
                or type(handler).__qualname__
            )
            scoped_origin = f"{handler_module}.{handler_name}"
        if entry.name in self._entries:
            raise _DuplicateToolNameError(
                entry.name,
                self._entry_origins.get(entry.name, "unknown"),
                scoped_origin,
            )
        self._scoped_entries[entry.name] = entry
        self._entries[entry.name] = entry
        self._entry_origins[entry.name] = scoped_origin

    # Contract.

    def _ctx_is_delegated_subagent(self) -> bool:
        for attr in ("task_metadata", "task_contract"):
            data = getattr(self._ctx, attr, None)
            if isinstance(data, dict) and str(data.get("delegation_role") or "").strip() == "subagent":
                return True
        return False

    def _is_local_readonly_subagent(self) -> bool:
        tc = normalize_task_constraint(getattr(self._ctx, "task_constraint", None))
        if tc and tc.mode == LOCAL_READONLY_SUBAGENT_MODE:
            return True
        # Fail-closed (mirror active_tool_profile): a valid acting constraint is
        # acting; a malformed acting constraint, or any delegated subagent without
        # a valid acting constraint (incl. a missing constraint), resolves read-only.
        if self._is_acting_subagent():
            return False
        if tc and tc.mode == ACTING_SUBAGENT_MODE:
            return True
        return self._ctx_is_delegated_subagent()

    def _is_acting_subagent(self) -> bool:
        tc = normalize_task_constraint(getattr(self._ctx, "task_constraint", None))
        return bool(
            tc and tc.mode == ACTING_SUBAGENT_MODE
            and str(getattr(tc, "surface", "") or "") in VALID_WRITE_SURFACES
        )

    def _acting_self_worktree(self) -> bool:
        tc = normalize_task_constraint(getattr(self._ctx, "task_constraint", None))
        return bool(
            tc and getattr(tc, "mode", "") == ACTING_SUBAGENT_MODE
            and str(getattr(tc, "surface", "") or "") == "self_worktree"
        )

    def _acting_tool_grants(self) -> set | None:
        from ouroboros.config import get_runtime_mode

        if mode_has_unrestricted_agency(get_runtime_mode()):
            return None  # No inherited name filter; explicit task/resource facts still apply.
        tc = normalize_task_constraint(getattr(self._ctx, "task_constraint", None))
        return set(getattr(tc, "external_tool_grants", ()) or ()) if tc else set()

    def _readonly_tool_allowed(self, name: str) -> bool:
        """Return the read-only child allowlist, including the narrow actor receipt.

        ``verify_and_record`` is normally an acting/workspace code tool because its
        other contract kinds execute commands or inspect deliverables.  An
        actor-first configured session needs one exceptional, non-shell use: a
        typed ``delegation_zero_run`` receipt before a physical leaf exists.
        Restoring cognition clears auto-start activity, not this eligibility.
        The private host marker binds the exception; the handler proves custody.
        """
        if name in LOCAL_READONLY_SUBAGENT_TOOL_NAMES | schema_selection_tools_for_context(self._ctx):
            return True
        if name != "verify_and_record" or not self._is_local_readonly_subagent():
            return False
        bootstrap = getattr(self._ctx, "_configured_actor_bootstrap", None)
        return (
            isinstance(bootstrap, dict)
            and not bool(bootstrap.get("physical_started"))
            and not bool(bootstrap.get("zero_run_receipt_recorded"))
        )

    def _builtin_view(self, *, for_dispatch: bool = False) -> _BuiltinView:
        """``for_dispatch``: whether it can be CALLED. A consciousness-origin task is shown an owner
        turn's tools (its disabled_tools bind at dispatch only, В31=B), and the web resource gate binds
        the call, not the schema."""
        dispatch_only = registry_guards.disabled_tools_dispatch_only(self._ctx)
        acting = self._is_acting_subagent()
        return _BuiltinView(
            disabled=_disabled_tools(self._ctx) if for_dispatch or not dispatch_only else frozenset(),
            readonly=self._is_local_readonly_subagent(),
            acting_names=acting_tool_names_for_context(self._ctx, self._entries) if acting else None,
            for_dispatch=for_dispatch,
        )

    def _builtin_hidden(self, entry: ToolEntry, view: _BuiltinView,
                        availability: Optional[tuple] = None) -> Optional[str]:
        """The ONE visibility rule of a registered built-in: None when this task is shown it (or, for
        dispatch, may call it), else the first cause (``_builtin_verdict``). schemas(), available_tools,
        policy_hidden_reason, get_schema_by_name and callable_rows all read it; dispatch keeps its own
        argument-aware admission."""
        return self._builtin_verdict(entry, view, availability)[0]

    def _builtin_verdict(self, entry: ToolEntry, view: _BuiltinView,
                         availability: Optional[tuple] = None) -> tuple:
        """``(cause, availability)`` in one order: contract, Presence ceiling, alias, network, local
        availability, web (dispatch only), child profile. Availability (a key, a backend, the GitHub CLI's
        settings) is read only when no earlier cause decided, unless the caller already holds it."""
        name = entry.name
        if name in view.disabled:
            return "disabled", availability
        if not _presence_tool_allowed(self._ctx, name):
            return "presence", availability
        if _alias_hidden(self._ctx, entry):
            return "alias", availability
        if not registry_guards._builtin_network_allowed(self._ctx, name):
            return "network", availability
        availability = availability or _builtin_tool_availability(name, self._ctx)
        if not availability[0]:
            return "unavailable", availability
        if view.for_dispatch and name in registry_guards._WEB_TOOLS and not _resource_allowed(self._ctx, "web"):
            return "web", availability
        if view.readonly and not self._readonly_tool_allowed(name):
            return "readonly", availability
        if view.acting_names is not None and name not in view.acting_names:
            return "acting", availability
        return None, availability

    def is_builtin(self, name: str) -> bool:
        """Whether ``name`` is a registered built-in of this catalog (aliases included), shown or not."""
        return str(name or "").strip() in self._entries

    def available_tools(self) -> List[str]:
        view = self._builtin_view()
        return [entry.name for entry in self._entries.values() if self._builtin_hidden(entry, view) is None]

    def _schema_for_entry(self, entry: ToolEntry) -> Dict[str, Any]:
        schema = entry.schema
        if entry.name == "finish_task" and (self._is_local_readonly_subagent() or self._is_acting_subagent()):
            schema = copy.deepcopy(schema)
            for field in ("pending_review", "about_work"):
                schema["parameters"]["properties"].pop(field, None)
        if self._is_local_readonly_subagent():
            if entry.name == "verify_and_record" and self._readonly_tool_allowed(entry.name):
                # The read-only actor is allowed to mint exactly one kind of
                # host receipt.  Do not expose the general verification schema,
                # whose other kinds can execute shell commands or inspect files.
                schema = copy.deepcopy(schema)
                schema["description"] = (
                    "Record the typed zero-run decision for this configured actor-first "
                    "session. No physical leaf may have started. This receipt is the "
                    "only verification available to a read-only actor."
                )
                parameters = schema.setdefault("parameters", {})
                properties = parameters.setdefault("properties", {})
                parameters["properties"] = {
                    key: properties[key]
                    for key in ("contract_kind", "criterion_id", "zero_run_decision", "zero_run_basis")
                    if key in properties
                }
                if "contract_kind" in parameters["properties"]:
                    parameters["properties"]["contract_kind"]["enum"] = ["delegation_zero_run"]
                parameters["required"] = ["contract_kind", "zero_run_decision", "zero_run_basis"]
            elif entry.name in {"read_file", "list_files", "search_code", "query_code", "query_data"}:
                # The advertised roots are the matrix's answer for this profile and
                # operation (the same SSOT the dispatcher enforces), never a second list.
                schema = self._schema_with_matrix_roots(entry)
            elif entry.name in {"browse_page", "browser_action"}:
                schema = copy.deepcopy(entry.schema)
                if entry.name == "browse_page":
                    from ouroboros.tools.browser_download import DOWNLOAD_DESCRIPTION

                    schema["description"] = "Open an HTTP(S) URL (external, or localhost on non-Ouroboros ports) or a parent-readable file:// path in this task's own headless Playwright browser (not the owner's signed-in Chrome) and return its content as text, html, markdown, or screenshot (base64 PNG) — use it with analyze_screenshot to visually verify your own built apps. The Ouroboros API ports, private/link-local IPs, and other URL schemes are blocked for subagents. Use viewport to test mobile layouts (e.g. '375x812')."
                    schema["description"] += " " + DOWNLOAD_DESCRIPTION
                if entry.name == "browser_action":
                    schema["description"] = "Act on the page open in this task's headless browser (from browse_page: external HTTP(S), localhost on non-Ouroboros ports, or a parent-readable file:// page). Actions: click (selector), fill (selector + value), select (selector + value), screenshot (base64 PNG), scroll (value: up/down/top/bottom), wait (selector + state, without navigation). JavaScript evaluate is unavailable to local-readonly subagents."
                    props = schema.get("parameters", {}).get("properties", {})
                    action_schema = props.get("action", {})
                    if isinstance((action_enum := action_schema.get("enum")), list):
                        action_schema["enum"] = [name for name in action_enum if name != "evaluate"]
                    if isinstance((value_schema := props.get("value", {})), dict): value_schema["description"] = "Value for fill/select or direction for scroll"
            elif entry.name == "schedule_subagent":
                # A read-only subagent may delegate read-only children only — hide the
                # acting (mutative) fields so it cannot spawn an acting grandchild, and the
                # write-side geometry a read-only child refuses or treats as omitted.
                schema = copy.deepcopy(schema)
                props = schema.get("parameters", {}).get("properties", {})
                for field in ("write_surface", "write_root", "workspace", "directory_strategy", "scope_paths",
                              "protected_paths_grant", "external_tool_grants"):
                    props.pop(field, None)
            elif entry.name == "delegate_start":
                # Same selector trap the acting branch hides: a readonly child
                # can never start a skill-payload resource either.
                schema = copy.deepcopy(schema)
                props = schema.get("parameters", {}).get("properties", {})
                for field in ("root", "bucket", "skill_name"):
                    props.pop(field, None)
        elif self._is_acting_subagent() and self._acting_tool_grants() is not None:
            # Advertise only what the acting profile can actually execute: writes go
            # ONLY to the isolated surface (active_workspace); reads use the read roots;
            # browser evaluate remains available on the current page; the browser
            # handler retains its owner/self-lowering checks.
            if entry.name == "delegate_start":
                # The exact-resource selector is a TRAP here: an acting child
                # can never write root=skill_payload, yet the schema advertised
                # it as root's only enum value - twice a nanny took the bait,
                # was refused by generic binding before the precise
                # configured_actor_resource_mismatch could answer, and rebuilt
                # the work natively (the two Minecraft-widget incidents). Hide
                # the selector triple; bound starts and retry_of need none of
                # it; the top-level principal's schema is untouched.
                schema = copy.deepcopy(schema)
                props = schema.get("parameters", {}).get("properties", {})
                for field in ("root", "bucket", "skill_name"):
                    props.pop(field, None)
            elif (entry.name in tool_resolution._ROOT_ARG_REPO_WRITE_TOOLS
                  or entry.name in _GENERIC_VCS_TARGET_TOOLS
                  or entry.name in {"read_file", "list_files", "search_code", "query_code", "query_data"}):
                schema = self._schema_with_matrix_roots(entry)
            if entry.name == "review_change":
                schema = copy.deepcopy(schema)
                props = schema["parameters"]["properties"]
                props["subject"]["enum"] = ["index", "worktree", "base..head", "result"]
                props["subject"]["description"] = ("The assigned repository's staged index, worktree or base..head "
                                                   "change, or result: your own task's result (reply and produced work).")
                props["surface"]["enum"] = ["change", "preflight"]
                props["surface"]["description"] = "change = the panel review; preflight = one named reviewer's early look."
                props["workspace_root"]["description"] = "An optional repository inside your assigned write root."
                schema["description"] = (
                    "Ask independent reviewers about a change in your assigned write root, or about your own result. "
                    "This never approves, commits or integrates your work; the parent retains integration and recheck. "
                    "Use subject=index, worktree or base..head for a change and subject=result for your result; "
                    "surface=change uses the review pool, preflight uses one named reviewer. The same unchanged call "
                    "collects an existing paid operation."
                )
        return {"type": "function", "function": schema}

    def _schema_with_matrix_roots(self, entry: ToolEntry) -> Dict[str, Any]:
        """A copy of the schema whose ``root`` enum is what the matrix grants this
        profile for the tool's operation; tool-specific root enums remain intact."""
        schema = copy.deepcopy(entry.schema)
        root_schema = schema.get("parameters", {}).get("properties", {}).get("root", {})
        operation = _target_binding_operation(entry.name, {})
        if isinstance(root_schema.get("enum"), list) and operation:
            root_schema["enum"] = [root for root in root_schema["enum"]
                if decide_tool_access(profile=active_tool_profile(self._ctx), root=root,
                                      operation=operation).allow]
        return schema

    def _schemas_for_entry(self, entry: ToolEntry) -> List[Dict[str, Any]]:
        return [self._schema_for_entry(entry)]

    def _visible_dynamic_tools(
        self, surface: str, tools: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        visible, shadowed = _partition_shadowed_tools(tools, self._entries)
        if not shadowed:
            return visible
        collisions = []
        for tool in shadowed:
            name = str(tool.get("name") or "")
            if surface == "extensions":
                dynamic_origin = str(tool.get("skill") or "unknown extension")
            else:
                server_id = str(tool.get("server_id") or "unknown server")
                raw_name = str(tool.get("raw_name") or "unknown tool")
                dynamic_origin = f"{server_id}:{raw_name}"
            collisions.append({
                "name": name,
                "authoritative_origin": self._entry_origins.get(name, "unknown"),
                "dynamic_origin": dynamic_origin,
            })
        collisions.sort(key=lambda item: (item["name"], item["dynamic_origin"]))
        names = sorted({item["name"] for item in collisions})
        log.error(
            "%s tool name collision omitted; authoritative catalog wins: %s",
            surface,
            ", ".join(names),
        )
        self._capability_omissions.append({
            "surface": surface,
            "reason": "name_collision",
            "kind": "registry_shadow",
            "tools": names,
            "collisions": collisions,
        })
        return visible

    def _record_mcp_slug_collisions(self, collisions: List[Dict[str, Any]]) -> None:
        if not collisions:
            return
        rows = [dict(item) for item in collisions]
        rows.sort(key=lambda item: (
            str(item.get("prefixed_name") or ""),
            str(item.get("dropped_raw_name") or ""),
        ))
        names = sorted({str(item.get("prefixed_name") or "") for item in rows})
        self._capability_omissions.append({
            "surface": "mcp",
            "reason": "name_collision",
            "kind": "provider_slug",
            "tools": [name for name in names if name],
            "collisions": rows,
        })

    def _extension_rows(self, *, record: bool) -> List[Dict[str, Any]]:
        """Live, presence-allowed, granted, unshadowed extension descriptors.

        ``record`` (``schemas()`` only) writes shadow collisions to the omission
        ledger; a name-miss read leaves it untouched. A loader failure raises.
        """
        from ouroboros.extension_loader import _lock as _ext_lock, _tools as _ext_tools, is_extension_live as _ext_is_live

        grants = self._acting_tool_grants() if self._is_acting_subagent() else None
        meta = getattr(self._ctx, "task_metadata", {})
        capability_root = pathlib.Path((meta.get("budget_drive_root") if isinstance(meta, dict) else "") or getattr(self._ctx, "budget_drive_root", "") or getattr(self._ctx, "drive_root", "") or ".").resolve(strict=False)
        with _ext_lock:
            # One verdict per skill in this enumeration; the next call reads anew.
            live = {}
            rows = []
            seen = {name: extension_dispatch._descriptor_generation(tool) for name, tool in _ext_tools.items()}
            for tool in _ext_tools.values():
                key = (str(tool.get("skill") or ""), str(tool.get("skills_repo_path") or "") or None)
                if key not in live:
                    live[key] = _ext_is_live(key[0], capability_root, repo_path=key[1])
                if (live[key] and _presence_tool_allowed(self._ctx, tool["name"])
                        and (grants is None or tool["name"] in grants)):
                    rows.append(dict(tool))
        if not all(live.values()):
            # A registered descriptor that is not live may belong to a previous published generation (#2933),
            # which no dispatch miss adopts. Probe once; enumerate again only when the registry now holds other
            # generations than this enumeration saw (a reload, once per generation, by this or any caller).
            try:
                extension_dispatch._adopt_extension_generation(self._ctx)
            except Exception:
                pass
            with _ext_lock:
                changed = seen != {name: extension_dispatch._descriptor_generation(tool) for name, tool in _ext_tools.items()}
            if changed:
                return self._extension_rows(record=record)
        return self._visible_dynamic_tools("extensions", rows) if record else _partition_shadowed_tools(rows, self._entries)[0]

    def _mcp_rows(self, *, record: bool) -> List[Dict[str, Any]]:
        """Current published MCP rows under the task's unchanged capability filters."""
        from ouroboros.mcp_client import ensure_configured_from_settings as _mcp_ensure_configured, get_manager as _mcp_get_manager

        _mcp_ensure_configured()
        manager = _mcp_get_manager()
        grants = self._acting_tool_grants() if self._is_acting_subagent() else None
        rows = [tool for tool in manager.list_tools_for_registry()
                if _presence_tool_allowed(self._ctx, tool["name"])
                if grants is None or tool["name"] in grants]
        if not record:
            return _partition_shadowed_tools(rows, self._entries)[0]
        rows = self._visible_dynamic_tools("mcp", rows)
        self._record_mcp_slug_collisions([
            item for item in getattr(manager, "tool_name_collisions", lambda: [])()
            if grants is None or str(item.get("prefixed_name") or "") in grants
        ])
        empty = manager.enabled_servers_without_tools()
        if empty:
            self._capability_omissions.append({"surface": "mcp", "reason": "server_no_tools", "servers": empty})
        for notice in manager.catalog_notices():
            self._capability_omissions.append({"surface": "mcp", "reason": "catalog_provenance",
                                              "servers": [{"id": notice["id"]}],
                                              "error": f"{notice['id']}: {notice['detail']}"})
        return rows

    def schemas(self) -> List[Dict[str, Any]]:
        self._retry_schedule_door()
        # Dispatch-only policy (В31=B): a consciousness-origin task is filtered by nothing here and
        # records no disabled_by_contract omission, so its prefix matches an owner turn's exactly.
        view = self._builtin_view()
        disabled_tools = view.disabled
        # Rebuild from the load-time facts, never from empty: a rebuilt schema
        # list must not erase module_load_failed omissions (H3, capinv-447).
        self._capability_omissions = [dict(item) for item in self._module_load_omissions]
        availability = {entry.name: _builtin_tool_availability(entry.name, self._ctx) for entry in self._entries.values()}
        # Every locally unavailable built-in is withheld under its own cause, not only a missing key.
        unavailable_tools = {name: (reason, detail) for name, (available, reason, detail) in availability.items()
                             if not available and name not in disabled_tools}
        built_in = [
            schema
            for entry in self._entries.values()
            if self._builtin_hidden(entry, view, availability[entry.name]) is None
            for schema in self._schemas_for_entry(entry)
        ]
        if disabled_tools:
            self._capability_omissions.append({"surface": "tools", "reason": "disabled_by_contract", "tools": sorted(disabled_tools)})
        for cause in dict.fromkeys(reason for reason, _detail in unavailable_tools.values()):
            names = sorted(name for name, (reason, _detail) in unavailable_tools.items() if reason == cause)
            self._capability_omissions.append({
                "surface": "tools",
                "reason": cause,
                "tools": names,
                "details": {name: unavailable_tools[name][1] for name in names},
            })
        # Live (enabled, granted, reviewed) extension tool schemas join normal tool
        # discovery: liveness, acting-child grants and the network resource
        # gate remain their filters.
        extension_schemas: List[Dict[str, Any]] = []
        if not _resource_allowed(self._ctx, "network"):
            self._capability_omissions.append({"surface": "extensions", "reason": "resource_blocked", "resource": "network=false"})
        else:
            try:
                extension_schemas = [_dynamic_tool_schema(tool) for tool in self._extension_rows(record=True)]
            except Exception as exc:
                self._capability_omissions.append({"surface": "extensions", "reason": "discovery_error", "error": f"{type(exc).__name__}: {exc}"})

        mcp_schemas = []
        # Owner-configured MCP tools retain the network resource gate.
        if not _resource_allowed(self._ctx, "network"):
            self._capability_omissions.append({"surface": "mcp", "reason": "resource_blocked", "resource": "network=false"})
        else:
            try:
                mcp_schemas = [_dynamic_tool_schema(tool) for tool in self._mcp_rows(record=True)]
            except Exception as exc:
                self._capability_omissions.append({"surface": "mcp", "reason": "discovery_error", "error": f"{type(exc).__name__}: {exc}"})
        combined = built_in + extension_schemas + mcp_schemas
        from ouroboros.context_assembly_trace import note_schema_origin

        for origin, schemas in (('builtin', built_in), ('extension', extension_schemas), ('mcp', mcp_schemas)):
            for schema in schemas:
                note_schema_origin(self._ctx, schema, origin)
        if disabled_tools:
            # Apply the declarative tool policy to dynamic extension/MCP schemas too, not just
            # built-ins, so a disabled name can never surface from any discovery source.
            combined = [
                s for s in combined
                if (s.get("function", {}) or {}).get("name") not in disabled_tools
            ]
        return combined

    def capability_omissions(self) -> List[Dict[str, Any]]:
        return [dict(item) for item in self._capability_omissions]

    def policy_hidden_reason(self, name: str) -> Optional[str]:
        """Why a REGISTERED built-in tool is invisible to THIS task, or None.

        The one visibility rule's cause, in words: it distinguishes "hidden by policy" from "does
        not exist" so discovery answers can stop reporting a policy-filtered tool as nonexistent
        (F3, 2026-08-10 saga). None means visible OR unknown name — callers that got no schema
        and no reason may honestly say "not found". The contract and the Presence ceiling also
        answer for a name that is not a built-in (2026-08-10 amendments), so a contract-disabled
        extension/MCP name says why; deeper extension/MCP reasons (grants, network) would need
        new plumbing — disclosed residual, not built.
        """
        requested = str(name or "").strip()
        if not requested:
            return None
        entry = self._entries.get(requested)
        if entry is None:
            if requested in _disabled_tools(self._ctx) and not registry_guards.disabled_tools_dispatch_only(self._ctx):
                return _HIDDEN_REASON_TEXT["disabled"]
            # A Presence ceiling hides tools; a built-in-shaped name no catalog holds (a skill's name, a
            # typo) is no tool at all, so it is not reported as hidden by it.
            if tool_namespace(requested) == BUILTIN_NAMESPACE:
                return None
            return None if _presence_tool_allowed(self._ctx, requested) else _HIDDEN_REASON_TEXT["presence"]
        cause, availability = self._builtin_verdict(entry, self._builtin_view())
        return f"unavailable ({availability[1]})" if cause == "unavailable" else _HIDDEN_REASON_TEXT.get(cause or "")

    def get_schema_by_name(self, name: str) -> Optional[Dict[str, Any]]:
        """Return the full schema for a specific tool."""
        from ouroboros.context_assembly_trace import note_schema_origin

        requested = str(name or "").strip()
        if requested == "presence_finish":
            self._retry_schedule_door()
        entry = self._entries.get(requested)
        if entry:  # a built-in answers by the one rule, which holds the contract and the Presence ceiling
            cause, availability = self._builtin_verdict(entry, self._builtin_view())
            if cause == "unavailable" and availability[1]:
                self._capability_omissions.append({
                    "surface": "tools",
                    "reason": availability[1],
                    "tools": [requested],
                    "details": {requested: availability[2]},
                })
            return None if cause else note_schema_origin(self._ctx, self._schema_for_entry(entry), 'builtin')
        # Declarative tool policy applies across ALL discovery sources (built-in, extension, MCP),
        # so enable_tools/discovery can never surface a disabled name — consistent with schemas()/execute().
        if requested in _disabled_tools(self._ctx) and not registry_guards.disabled_tools_dispatch_only(self._ctx):
            return None
        if not _presence_tool_allowed(self._ctx, requested):
            return None
        acting_subagent = self._is_acting_subagent()
        acting_grants = self._acting_tool_grants() if acting_subagent else set()
        try:
            from ouroboros.extension_loader import parse_extension_surface_name as _ext_parse_name
        except Exception:
            _ext_parse_name = None
        if _ext_parse_name and _ext_parse_name(name):
            if acting_subagent and acting_grants is not None and requested not in acting_grants:
                return None
            if not _resource_allowed(self._ctx, "network"):
                self._capability_omissions.append({"surface": "extensions", "reason": "resource_blocked", "resource": "network=false"})
                return None
            try:
                # Named discovery resolves as dispatch does: a miss or a
                # descriptor from a previous generation adopts before answering.
                ext_tool, _unavailable = extension_dispatch._extension_dispatch_candidate(self._ctx, name)
            except Exception:
                ext_tool = None
            if ext_tool and not ext_tool.get("internal_search_adapter"):
                return note_schema_origin(self._ctx, _dynamic_tool_schema(ext_tool), 'extension')
        try:
            from ouroboros.mcp_client import (
                ensure_configured_from_settings as _mcp_ensure_configured,
                get_manager as _mcp_get_manager,
                is_mcp_tool_name as _mcp_is_name,
            )
            _mcp_ensure_configured()
        except Exception:
            _mcp_get_manager = None
            _mcp_is_name = None
        if _mcp_get_manager and _mcp_is_name and _mcp_is_name(requested):
            if acting_subagent and acting_grants is not None and requested not in acting_grants:
                return None
            if not _resource_allowed(self._ctx, "network"):
                self._capability_omissions.append({"surface": "mcp", "reason": "resource_blocked", "resource": "network=false"})
                return None
            mcp_tool = _mcp_get_manager().get_tool(requested)
            if mcp_tool:
                return note_schema_origin(self._ctx, _dynamic_tool_schema(mcp_tool), 'mcp')
        return None

    def on_demand_schema_names(self) -> frozenset:
        """Visible MCP tools whose server the owner did not pin: their schemas start unloaded (#2332)."""
        if not _resource_allowed(self._ctx, "network"):
            return frozenset()
        try:
            return frozenset(row["name"] for row in self._mcp_rows(record=False) if not row.get("schemas_at_start"))
        except Exception:
            return frozenset()  # the same failure keeps MCP out of schemas(), recorded there

    def callable_rows(self, namespace: str = "") -> Optional[List[Dict[str, Any]]]:
        """Tools this task can dispatch now, as ``name`` rows (MCP rows add ``raw_name``).

        The ``schemas()`` filters with current catalog adoption but no discovery or omission rebuild, and
        without names dispatch refuses (``task_contract.disabled_tools`` even where a
        schema stays visible): no transport, refresh or safety call. ``namespace``
        (``tool_policy.tool_namespace``) selects one; ``None`` means that selected
        extension/MCP catalog could not be read (an unselected failing surface is
        left out, its failure being ``schemas()``'s recorded omission).
        """
        from ouroboros.mcp_schema import annotation_marks

        disabled = _disabled_tools(self._ctx)
        view = self._builtin_view(for_dispatch=True)
        rows: List[Dict[str, Any]] = [{"name": entry.name} for entry in self._entries.values()
                                      if self._builtin_hidden(entry, view) is None]
        for surface in ("ext_", "mcp_"):
            if namespace and not namespace.startswith(surface) or not _resource_allowed(self._ctx, "network"):
                continue
            try:
                rows += ([{"name": tool["name"]} for tool in self._extension_rows(record=False)] if surface == "ext_"
                         else [{"name": tool["name"], "raw_name": str(tool.get("raw_name") or ""),
                                "raw_description": str(tool.get("raw_description") or ""),
                                "marks": annotation_marks((tool.get("metadata") or {}).get("annotations"))}
                               for tool in self._mcp_rows(record=False)])
            except Exception:
                if namespace:
                    return None
        return [row for row in rows if row["name"] not in disabled
                and (not namespace or tool_namespace(row["name"]) == namespace)]

    def _name_miss_result(
        self, name: str, reason: Optional[ToolResult] = None, *, extension_unavailable: bool = False,
    ) -> ToolResult:
        """ONE answer for every name dispatch cannot run: builtin, extension or MCP.

        ``reason`` is the source's own typed fact (an MCP catalog lookup); a
        registered-but-dead extension is ``EXTENSION_UNAVAILABLE``; otherwise the
        name is outside this task's callable catalog (``UNKNOWN_TOOL``). Beside the
        reason stands the current callable view of the ONE namespace the name
        addresses — never another namespace, never a policy-hidden name — plus, for
        a genuine MCP miss, an exact naming-rule identity. Nothing is called.
        """
        refused, namespace, requested = reason is not None, miss_namespace(name), name.partition("__")[2]
        if extension_unavailable:
            text = f"⚠️ Unknown tool: {miss_label(name)}: its extension is not live for this task right now. Nothing was executed."
            reason = ToolResult(status="unavailable", code="EXTENSION_UNAVAILABLE", text=text, meta={"dynamic_provider": True})
        elif reason is None:  # a source's own refusal keeps its words; it never repeats a name that is no bare token
            text = f"⚠️ Unknown tool: {miss_label(name)} is not in this task's current callable catalog. Nothing was executed."
            reason = ToolResult(status="error", code="UNKNOWN_TOOL", text=text)
        if namespace is None:
            guidance = unaddressed_miss_guidance(name, self, refused=refused)
            return _replace_tool_result(reason, text="\n".join([reason.text, *guidance]))
        rows = self.callable_rows(namespace)
        identity = []
        if rows and reason.code == "UNKNOWN_TOOL" and namespace.startswith("mcp_"):
            from ouroboros.mcp_client import naming_rule_matches

            identity = naming_rule_matches(requested, rows)
        guidance = name_miss_guidance(requested or name, namespace, rows, identity=identity,
                                      discovery="list_available_tools" in usable_selectors(self))
        return _replace_tool_result(reason, text="\n".join([reason.text, *guidance]))

    def _mcp_dispatch_resolution(self, name: str):
        """Adopt current settings/catalogs before timeout, name resolution and Safety."""
        from ouroboros.mcp_client import (
            ensure_configured_from_settings as ensure,
            get_manager,
        )

        ensure(event_queue=getattr(self._ctx, "event_queue", None))
        return get_manager().resolve_tool_name(name)

    def _mcp_name_miss(self, name: str) -> Optional[ToolResult]:
        """Resolve before Safety; a miss runs no safety, transport or refresh."""
        try:
            resolution = self._mcp_dispatch_resolution(name)
        except Exception as exc:
            text = f"⚠️ TOOL_ERROR ({call_label(name)}): MCP catalog lookup failed: {type(exc).__name__}: {exc}"
            return ToolResult(status="error", code="TOOL_ERROR", text=text)
        return None if resolution.status == "callable" else self._name_miss_result(name, resolution.refusal(name))

    def get_timeout(self, name: str) -> Optional[int]:
        """Return timeout_sec for the named tool (default 360; ``None`` = a long-lived entry)."""
        entry = self._entries.get(str(name or "").strip())
        if entry is not None:
            return entry.timeout_sec
        # Extension tools carry timeout_sec in the loader descriptor.
        try:
            from ouroboros.extension_loader import parse_extension_surface_name as _ext_parse_name
        except Exception:
            _ext_parse_name = None
        if _ext_parse_name and _ext_parse_name(name):
            try:
                # Resolve (and adopt a newer published generation) BEFORE the
                # outer timeout is chosen; inside the caller's call scope the
                # dispatch consumes this same descriptor.
                ext_tool, _unavailable = extension_dispatch.timeout_dispatch_candidate(self._ctx, name)
            except Exception:
                ext_tool = None
            if ext_tool:
                # Add cleanup grace around the inner async wait_for.
                return int(ext_tool.get("timeout_sec") or 60) + 3
        try:
            from ouroboros.mcp_client import (
                get_manager as _mcp_get_manager,
                is_mcp_tool_name as _mcp_is_name,
            )
        except Exception:
            _mcp_get_manager = None
            _mcp_is_name = None
        if _mcp_get_manager and _mcp_is_name and _mcp_is_name(name):
            try:
                # The loop obtains the OUTER timeout before registry execution.
                # Use the same settings/catalog adoption as dispatch, or a
                # changed valid timeout would be strangled by the old outer one.
                self._mcp_dispatch_resolution(name)
                return int(_mcp_get_manager().tool_timeout_sec()) + 3
            except Exception:
                return 63
        return 360

    def _invoke_builtin_handler(
        self,
        name: str,
        entry: Any,
        args: Dict[str, Any],
        resolved_binding: Any,
        interpreter_resolution: Any,
        worktree_before: Any,
        handoff: Optional[Dict[str, Any]] = None,
    ) -> tuple[str | None, Any]:
        """Run one builtin handler under the scoped attestation."""
        from ouroboros.process_interpreters import interpreter_attestation
        from ouroboros.owner_pause import OwnerPauseRefused, run_tool_handler
        from ouroboros.model_wait import ModelWaitInterrupted
        from ouroboros.usage_accounting import UsageAccountingError

        observed_skill = None
        missing = object()
        prior_tool_result_attr = getattr(self._ctx, _TOOL_RESULT_ATTR, missing)
        tool_result_sentinel = object()
        tool_result_token = _install_tool_result_sidecar(
            self._ctx,
            tool_result_sentinel,
        )
        try:
            with interpreter_attestation(self._ctx, interpreter_resolution):
                try:
                    handler_args = dict(args)
                    if resolved_binding is not None:
                        parameters = inspect.signature(entry.handler).parameters
                        if "_resolved_binding" not in parameters:
                            return (
                                f"⚠️ TOOL_INTERNAL_ERROR ({name}): target-sensitive handler "
                                "does not declare the private _resolved_binding keyword.",
                                None,
                            )
                        handler_args["_resolved_binding"] = resolved_binding
                    try:
                        inspect.signature(entry.handler).bind(self._ctx, **handler_args)
                    except TypeError:
                        return tool_resolution._format_tool_arg_error(entry), None
                    constraint = normalize_task_constraint(getattr(self._ctx, "task_constraint", None))
                    if _shell_guard_required(name, args) and constraint and constraint.has_selected_skill:
                        from ouroboros.skill_repair_admission import repair_write_cas_error
                        from ouroboros.tool_access import canonical_data_root

                        state_root = canonical_data_root(self._ctx)
                        refusal = repair_write_cas_error(
                            state_root, constraint, task_id=self._ctx.task_id, repair_task=True,
                        )
                        if refusal:
                            return refusal, None
                        observed_skill = (state_root, constraint)
                    result = run_tool_handler(self._ctx, entry.handler, self._ctx, **handler_args)
                    published = _published_tool_result(
                        self._ctx,
                        tool_result_sentinel,
                    )
                    if (
                        isinstance(published, ToolResult)
                        and isinstance(result, str)
                        and published.text == result
                    ):
                        return None, published
                    return None, result
                except (OwnerPauseRefused, ModelWaitInterrupted, UsageAccountingError):
                    raise
                except TypeError as e:
                    return f"⚠️ TOOL_ERROR ({name}): {e}", None
                except Exception as e:
                    from ouroboros.body_candidate import CandidateRefused
                    from ouroboros.store import StoreError

                    if isinstance(e, StoreError) and handoff and handoff.get("not_started") is True:
                        raise  # the invocation owner retains its actual entry phase
                    if isinstance(e, CandidateRefused):  # e.g. a process inside the candidate without its isolation
                        return ToolResult(status="blocked", code=e.code, text=f"⚠️ {e.code}: {e.text}"), None
                    return f"⚠️ TOOL_ERROR ({name}): {e}", None
        finally:
            if observed_skill is not None:
                from ouroboros.skill_repair_admission import advance_repair_expected_hash

                advance_repair_expected_hash(
                    *observed_skill, task_id=self._ctx.task_id,
                    attribution="opaque_operation_unproven",
                )
            _restore_tool_result_sidecar(tool_result_token)
            if prior_tool_result_attr is missing:
                try:
                    delattr(self._ctx, _TOOL_RESULT_ATTR)
                except AttributeError:
                    pass
            else:
                setattr(self._ctx, _TOOL_RESULT_ATTR, prior_tool_result_attr)
            # Central advisory invalidation by OBSERVED worktree diff: runs on
            # success, tool error, and exception paths alike (the per-tool
            # manual calls missed early-return/error paths), and skips
            # invalidation when a flagged tool ran read-only.
            if entry.mutates_worktree:
                self._invalidate_advisory_if_worktree_changed(name, worktree_before)

    def _execute_legacy_text(self, name: str, args: Dict[str, Any], check_types: bool = False) -> str | ToolResult:
        from ouroboros.owner_pause import OwnerPauseRefused, tool_handoff
        from ouroboros.store import StoreError

        try:
            with tool_handoff(self._ctx, str(name or "")) as handoff:
                result = self._execute_admitted_text(name, args, handoff, check_types)
                typed = result if isinstance(result, ToolResult) else LegacyTextResultAdapter.from_text(name, result)
                # Host unwind/transport owners settle local execution. Business status and
                # tool-authored metadata cannot create or negate a join, nor can this fold: a held
                # runner may record its own end concurrently, so the fold only ever adds one.
                if handoff.get("local_extension_returned") is True or handoff.get("mcp_call_returned") is True:
                    handoff["settled"] = True
                return typed
        except OwnerPauseRefused as exc:
            from ouroboros.tools.tool_result import launch_refusal_result

            return launch_refusal_result(exc)
        except StoreError as exc:
            from ouroboros.tools.tool_result import launch_refusal_result
            if getattr(exc, "invocation_not_started", None) is True:
                return launch_refusal_result(exc)
            raise  # preserve the outer executor's post-entry error handling

    def _execute_admitted_text(self, name: str, args: Dict[str, Any], handoff: Optional[Dict[str, Any]] = None,
                               check_types: bool = False) -> str | ToolResult:
        name = str(name or "").strip()
        if name == "presence_finish" and (getattr(self._ctx, "_schedule_door", None) or self._retry_schedule_door()):
            from ouroboros.loop_completion_schema import fixed_refusal
            if (refusal := fixed_refusal(self._ctx)) is not None:  # a frozen outcome is applied below, never refused
                return refusal
        bound_search = extension_dispatch.bound_search_adapter(self._ctx, name)
        args, presence_arg_error = _presence_bound_args(self._ctx, name, args, bound_search=bound_search)
        if presence_arg_error:
            return presence_arg_error
        # Admission may canonicalize top-level values in place. Judge the bound JSON values,
        # but keep admission and dispatch on their existing, shared argument mapping.
        type_args = dict(args) if check_types else args
        _route_note = ""
        task_constraint = normalize_task_constraint(getattr(self._ctx, "task_constraint", None))
        local_readonly_subagent = self._is_local_readonly_subagent()
        acting_subagent = self._is_acting_subagent()
        acting_self_worktree = acting_subagent and str(getattr(task_constraint, "surface", "") or "") == "self_worktree"
        from ouroboros.workspace_copies import is_system_copy, protected_write_admitted

        acting_system_worktree = acting_self_worktree and is_system_copy(self._ctx)
        acting_protected_grant = acting_subagent and bool(getattr(task_constraint, "protected_paths_grant", False))
        acting_tool_grants = self._acting_tool_grants() if acting_subagent else set()
        entry = self._entries.get(name)
        ext_tool, extension_unavailable = extension_dispatch.bound_dispatch_candidate(self._ctx, name) if entry is None else (None, False)
        if entry is None and ext_tool is None:
            from ouroboros.mcp_client import is_mcp_tool_name

            is_mcp = is_mcp_tool_name(name)
        else:
            is_mcp = False
        _resource_gate = registry_guards._capability_resource_guard_result(
            self._ctx, name, args, ext_tool, is_mcp)
        if _resource_gate is not None:
            return _resource_gate
        # Cover the full repo-mutating surface explicitly (CODE_TOOLS ∪ _REPO_MUTATION_TOOLS):
        # write_file/edit_text AND shell/process tools (run_command/run_script/
        # start_service) are all is_code_tool=True, but gating on the union makes the
        # "no OTHER task writes the repo while a merge is staged" contract robust to flag drift.
        if (_gate := registry_guards._subagent_and_update_guard_result(
            self, name, entry, ext_tool, is_mcp, local_readonly_subagent,
            acting_subagent, acting_tool_grants,
            entry is not None and (name in self.CODE_TOOLS or name in _REPO_MUTATION_TOOLS), bound_search=bound_search,
        )) is not None:
            return _gate
        try:
            workspace_block_reason = workspace_mode_block_reason(self._ctx)
        except Exception as exc:
            workspace_block_reason = f"workspace metadata validation failed: {type(exc).__name__}: {exc}"
        if workspace_block_reason:
            return ToolResult(status="blocked", code="WORKSPACE_BLOCKED", text=(
                "⚠️ WORKSPACE_MODE_BLOCKED: invalid external workspace metadata: "
                f"{workspace_block_reason}. Workspace tasks must not overlap the "
                "Ouroboros repo, runtime data, or control plane."
            ))
        if entry is not None:
            if public_arg_error := tool_resolution._prepare_public_builtin_args(entry, args, ctx=self._ctx, registry=self) or (
                    check_types and argument_type_refusal(self, name, type_args)):
                return public_arg_error
            # Normalize the public target first. Candidate binding must observe the
            # same canonical path/root that the guard and handler will consume.
            path_normalization = tool_resolution._normalize_dispatch_path_args_result(self._ctx, name, args)
            _route_note = path_normalization.text
            if path_normalization.required_root == "active_workspace":
                return ToolResult(status="blocked", code="ROOT_REQUIRED_ACTIVE_WORKSPACE", text=_route_note, meta={"required_root": "active_workspace"})
            if path_normalization.required_root == "mixed":
                return ToolResult(status="error", code="TOOL_ARG_ERROR", text=_route_note)
            from ouroboros import body_candidate

            seam = body_candidate.authoring_seam(self._ctx, name, args)  # a refusal, or a fresh bind's neighbour note
            if isinstance(seam, body_candidate.CandidateRefused):
                return ToolResult(status="blocked", code=seam.code, text=f"⚠️ {seam.code}: {seam.text}")
            _route_note = "\n\n".join(part for part in (_route_note, seam) if part)
        selected_skill = bool(task_constraint and task_constraint.has_selected_skill)
        workspace_mode = bool(getattr(self._ctx, "is_workspace_mode", lambda: False)())
        effective_constraint = task_constraint
        if entry is not None and not (skip_binding := _configured_delegate_selector(self._ctx, name, args)):
            effective_constraint, payload_result = registry_guards._payload_dispatch_constraint(
                self._ctx,
                name=name,
                args=args,
                task_constraint=task_constraint,
                workspace_mode=workspace_mode,
            )
            if payload_result is not None:
                return payload_result
        resolved_binding = None
        if entry is not None and not skip_binding and _target_binding_operation(name, args) is not None:
            try:
                checked = path_normalization.checked_entries
                resolved_binding = (_build_builtin_target_binding(self._ctx, name, args, checked_entries=checked)
                                    if checked else _build_builtin_target_binding(self._ctx, name, args))
            except Exception as exc:
                redirect = tool_resolution._light_binding_failure_result(name, args)
                if redirect is not None:
                    return redirect
                if name == "delegate_start":
                    return tool_resolution.delegate_payload_binding_refusal(self._ctx, exc)
                operation = tool_resolution._target_binding_operation(name, args)
                if operation in {"shell", "service"}:
                    return shell_cwd_block_message(
                        self._ctx, str(args.get("cwd") or ""), operation=operation, error=exc)
                return tool_resolution._binding_error_text(
                    name, str(args.get("root") or "active_workspace"), exc)
        # Asked three times below (light start_service, protected writes, the
        # light repo tripwire snapshot) and always with the same answer: an
        # isolated child counts as the body only when its admitted source does.
        targets_system_repo = (
            _binding_set_targets_system_repo(self._ctx, resolved_binding) or acting_system_worktree
        )
        if not _presence_binding_allowed(self._ctx, resolved_binding):
            return PRESENCE_RESOURCE_BLOCKED
        # Fail-closed: an acting child WITHOUT a resolved isolated workspace would
        # have active_workspace/system_repo fall back to the LIVE repo. Confine it
        # to data roots and block shell/coding/service (whose default target is the repo).
        if acting_subagent and not workspace_mode:
            if name in tool_resolution._ROOT_ARG_REPO_WRITE_TOOLS and str(args.get("root", "") or "active_workspace") in ("active_workspace", "system_repo"):
                return _ACTING_NO_WORKSPACE_REPO_RESULT
            if name in ("run_command", "run_script", "start_service",
                        "integrate_subagent_patch", "integrate_delegated_patch"):
                return _ACTING_NO_WORKSPACE_PROCESS_RESULT
        # Hardcoded sandbox: light blocks repo mutation; advanced protects
        # core/contracts/release; pro still relies on commit review.
        try:
            from ouroboros.config import get_runtime_mode as _get_runtime_mode
            _runtime_mode = _get_runtime_mode()
        except Exception:
            _runtime_mode = "advanced"
        # A task's own mode cap (metadata.runtime_mode_cap — a consciousness wake-up at
        # Act/Observe, В21=A) can only NARROW the install mode: every light gate below
        # (repo mutation, protected writes, start_service, the shell write block) reads
        # the stricter of the two through this one local; get_runtime_mode() is unchanged.
        from ouroboros.consciousness_authority import effective_runtime_mode as _effective_runtime_mode
        _runtime_mode = _effective_runtime_mode(_runtime_mode, getattr(self._ctx, "task_metadata", None))
        if is_mcp:  # the exact catalog lookup precedes the paid safety check; types wait for the tool the manager sends
            return self._mcp_name_miss(name) or extension_dispatch._dispatch_mcp_tool_result(
                self._ctx, name, args, **({"check_types": True} if check_types else {}))
        if entry is None:
            if ext_tool and callable(ext_tool.get("handler")):
                refused = check_types and argument_type_refusal(self, name, type_args, ext_tool)
                return refused or extension_dispatch._dispatch_extension_tool_result(self._ctx, name, ext_tool, args, handoff=handoff)
            return self._name_miss_result(name, extension_unavailable=extension_unavailable)
        args, interpreter_resolution, interpreter_block = tool_resolution._resolve_python_predispatch(
            self, name, args, _runtime_mode, effective_constraint, resolved_binding, targets_system_repo,
        )
        if interpreter_block is not None:
            return interpreter_block
        allow_short_relative = bool(
            effective_constraint and effective_constraint.has_selected_skill
        )
        light_skill_scoped_str_replace = resolved_binding is None and (
            registry_guards._light_mode_payload_mutation_allowed(
                ctx=self._ctx, tool_name=name, args=args, runtime_mode=_runtime_mode,
                effective_constraint=effective_constraint,
                implicit_skill_cwd_allowed=selected_skill,
                allow_short_relative=allow_short_relative,
            ))
        if name in _REPO_MUTATION_TOOLS and (managed := tool_resolution.serving_body_refusal(
                self._ctx, resolved_binding, intrinsic=name in _SYSTEM_INTRINSIC_REPO_MUTATION_TOOLS)):
            return ToolResult(status="blocked", code="MANAGED_BY_DEPLOYMENT", text=(
                f"⚠️ MANAGED_BY_DEPLOYMENT: {name!r} would change the serving checkout. {managed} Author the change "
                "in a body candidate or another workspace; it reaches this installation only through its administrator."))
        if name in tool_resolution._ROOT_ARG_REPO_WRITE_TOOLS and (
                managed := tool_resolution.required_extension_refusal(resolved_binding)):
            return ToolResult(status="blocked", code="MANAGED_BY_DEPLOYMENT", text=f"⚠️ MANAGED_BY_DEPLOYMENT: {managed}")
        if name in _SYSTEM_INTRINSIC_REPO_MUTATION_TOOLS:
            light_targets_system = True
        elif resolved_binding is not None:
            # The light gate reads the RESOLVED target, not the root label,
            # exactly as it does for direct shell writes: a cyber_pro install
            # resolves user_files to the whole host, so a repository path
            # reached under THAT root is still Ouroboros self-modification.
            light_targets_system = (
                _binding_set_is_light_restricted(self._ctx, resolved_binding) or acting_system_worktree
                or _user_files_binding_reaches_repo(self._ctx, resolved_binding)
            )
        else:
            light_targets_system = not workspace_mode or acting_system_worktree
        if (
            _runtime_mode == "light"
            and name in _REPO_MUTATION_TOOLS
            and light_targets_system
            and not light_skill_scoped_str_replace
            and not registry_guards._authorized_managed_update_resolver(self._ctx)
        ):
            light_redirect = light_cognitive_or_root_redirect(name, args)
            if light_redirect:
                return light_redirect
            return ToolResult(
                status="blocked",
                code="LIGHT_MODE_BLOCKED",
                text=(
                    "⚠️ LIGHT_MODE_BLOCKED: runtime_mode=light blocks Ouroboros "
                    f"self-repo/control-plane mutation via {name!r}. For user-visible "
                    "deliverables use root=user_files (for example Desktop/file.html), "
                    "root=artifact_store for the canonical task artifact, or root=task_drive "
                    "for scratch. Skill payload edits remain allowed only through "
                    "root=skill_payload with bucket and skill_name "
                    "(data/skills/<bucket>/<skill>/) or skill_repair constraints. "
                    "Switch to advanced/pro only for reviewed Ouroboros self-modification."
                ),
            )
        if name in tool_resolution._ROOT_ARG_REPO_WRITE_TOOLS:
            protected_matches = protected_paths_in(tool_resolution.protected_repo_write_paths(
                self._ctx, name, args, resolved_binding,
                workspace_mode=workspace_mode, acting_system_worktree=acting_system_worktree))
            # The one protected-path rule, shared with the three integration doors (owner decision 6A).
            allow_protected = registry_guards._authorized_managed_update_resolver(self._ctx) or protected_write_admitted(
                _runtime_mode, acting=acting_subagent, grant=acting_protected_grant)
            if protected_matches and not allow_protected:
                first = protected_matches[0]
                return _protected_write_block_result(
                    path=first.path,
                    runtime_mode=_runtime_mode,
                    action=f"run tool {name!r} against",
                )

        if _shell_guard_required(name, args):
            if name == "start_service" and _runtime_mode == "light" and targets_system_repo:
                return _LIGHT_START_SERVICE_RESULT
            block_result = registry_guard_process._run_shell_safety_check(
                self,
                shell_guards.process_shell_guard_args(name, args, ctx=self._ctx, runtime_mode=_runtime_mode),
                _runtime_mode,
                resolved_binding,
            )
            if block_result is not None:
                return block_result

        # LLM safety supervisor; only this first-party path carries a declaration.
        from ouroboros.peer_letters import message_approval_scope
        from ouroboros.safety import check_safety
        from ouroboros.tools.browser_download import page_reading_scope
        from ouroboros.tools.process_facts import note_settings_file_cleanup, process_environment_scope

        with message_approval_scope(self._ctx, name, args), page_reading_scope(self._ctx, name):
            is_safe, safety_msg = check_safety(
                name,
                args,
                messages=getattr(self._ctx, "messages", None),
                ctx=self._ctx,
                python_resolution=interpreter_resolution,
                resolved_binding=resolved_binding,
                declared_policy=entry.safety_policy,
            )
            if not is_safe:
                if name == "browser_action" and safety_msg.startswith("SAFETY_DOCUMENT_UNAVAILABLE:"):
                    return ToolResult("blocked", "ACCESS_BLOCKED", text=f"⚠️ {safety_msg}",
                                      meta={"operation_outcome": "completed_no_effect"})
                return ToolResult(*safety_refusal(safety_msg), text=safety_msg)
            light_repo_before = (
                registry_guard_process._light_repo_snapshot(system_repo_dir_for(self._ctx))
                if name in _PROCESS_COMMAND_TOOLS and _runtime_mode == "light" and targets_system_repo else None
            )
            workspace_refs_before = (
                registry_guard_process._git_ref_snapshot(active_repo_dir_for(self._ctx))
                if name in _PROCESS_COMMAND_TOOLS and workspace_mode and acting_self_worktree else None
            )
            worktree_before = self._worktree_status_snapshot() if entry.mutates_worktree else None
            settings_before = registry_guard_process._owner_settings_snapshot() if name in _PROCESS_COMMAND_TOOLS else None
            kept: list[str] = []
            with process_environment_scope(self._ctx, name, args, cleanup_errors=kept) as environment_error:
                if environment_error is None and interpreter_resolution is None:  # node: post-gates (A-F4)
                    from ouroboros.process_interpreters import resolve_node_postgates

                    args, interpreter_resolution = resolve_node_postgates(
                        self._ctx, name, args, runtime_mode=_runtime_mode,
                        effective_constraint=effective_constraint, resolved_binding=resolved_binding,
                    )
                if environment_error is None:
                    early_error, result = self._invoke_builtin_handler(
                        name, entry, args, resolved_binding, interpreter_resolution, worktree_before, handoff,
                    )
            if environment_error is not None:
                return _stamp_safety_override(name, note_settings_file_cleanup(environment_error, kept, preparation_refused=True), safety_msg)
            if early_error is not None:
                early_error = note_settings_file_cleanup(early_error, kept)
            else:
                result = note_settings_file_cleanup(result, kept)
        if name in _PROCESS_COMMAND_TOOLS:
            # Tripwires run on the TOOL_ERROR path too: two early_error returns
            # fire AFTER the process already ran (#447 B2).
            checked = registry_guard_process._run_shell_post_checks(
                self, early_error if early_error is not None else result,
                light_repo_before=light_repo_before, workspace_refs_before=workspace_refs_before,
                settings_before=settings_before, tool_name=name,
            )
            if early_error is not None:
                return _stamp_safety_override(name, checked, safety_msg)
            result = checked
        elif early_error is not None:
            return _stamp_safety_override(name, early_error, safety_msg)
        if (name in _PROCESS_COMMAND_TOOLS and mode_allows_protected_write(_runtime_mode)
                and targets_system_repo and getattr(self._ctx, "_protected_shell_notice_paths", None)):
            result = _append_shell_core_notice(
                result, args.get("cmd", args.get("command", "")),
                paths=getattr(self._ctx, "_protected_shell_notice_paths", None),
            )

        return _compose_execute_result_result(name, result, _route_note, safety_msg) if _route_note or safety_msg else result

    def execute_result(self, name: str, args: Dict[str, Any], *, check_types: bool = False) -> ToolResult:
        """Dispatch once and adapt only producers that still return legacy text. ``check_types`` is asked by the
        executor of a reply whose route leaves its calls' JSON types to the caller; no nested or host call inherits it."""
        result = self._execute_legacy_text(name, args, **({"check_types": True} if check_types else {}))
        if isinstance(result, ToolResult):
            return result
        return LegacyTextResultAdapter.from_text(name, result)

    def execute(self, name: str, args: Dict[str, Any]) -> str:
        """Compatibility ABI: return the exact model-facing text projection."""
        return self.execute_result(name, args).text

    def _worktree_status_snapshot(self) -> Optional[str]:
        try:
            from ouroboros.utils import run_cmd

            return run_cmd(["git", "status", "--porcelain"], cwd=self._ctx.repo_dir, timeout=20)
        except Exception:
            return None

    def _invalidate_advisory_if_worktree_changed(self, tool_name: str, before: Optional[str]) -> None:
        after = self._worktree_status_snapshot()
        if before is not None and after is not None and after == before:
            return
        try:
            from ouroboros.review_ledger import ledger_root
            from ouroboros.review_state import invalidate_advisory_after_mutation

            invalidate_advisory_after_mutation(
                pathlib.Path(self._ctx.drive_root),
                ledger_root=ledger_root(self._ctx),
                mutation_root=pathlib.Path(self._ctx.repo_dir),
                source_tool=tool_name,
                mutating_task_id=str(getattr(self._ctx, "task_id", "") or ""),
            )
        except Exception:
            logging.getLogger(__name__).debug(
                "Central advisory invalidation failed for %s", tool_name, exc_info=True
            )

    def override_handler(self, name: str, handler) -> None:
        """Override the handler for a registered tool (used for closure injection)."""
        entry = self._entries.get(name)
        if entry:
            projected = replace(entry, handler=handler)
            self._handler_overrides[name] = handler
            self._entries[name] = projected
            if name in self._scoped_entries:
                self._scoped_entries[name] = projected

    @property
    def CODE_TOOLS(self) -> frozenset:
        return frozenset(e.name for e in self._entries.values() if e.is_code_tool)
