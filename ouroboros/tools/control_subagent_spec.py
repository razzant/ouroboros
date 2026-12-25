"""The published schedule_subagent parameter surface, and its validation.

One mapping is the SSOT: the public JSON schema the model sees is built from it,
and the handler's closed keyword set is derived from the same object, so what a
parent may pass and what the schema advertises cannot drift apart. Field
normalization and the refusals for a malformed request live here beside it.
"""

from __future__ import annotations

from typing import Any, Dict

from ouroboros.persistent_reasoning import persistent_parameter, scheduled_intent

VALID_SUBTASK_MEMORY_MODES = frozenset({"forked", "empty"})
# The fields a parent may widen a child's memory view by: the ones its description offers, no other ViewSpec field.
MEMORY_VIEW_FIELDS = ("story", "room_page", "room_lanes", "origin_words", "other_conversations", "marks", "knowledge",
                      "owner_words")


def schedule_subagent_properties() -> Dict[str, Any]:
    """SSOT for the schedule_subagent parameter surface: ONE object, TWO derived consumers.

    The PUBLIC schema is the model contract (`ToolEntry("schedule_subagent", …)` in `get_tools`,
    with `additionalProperties: False`). Ordinary arguments are derived from this one mapping;
    the only non-public exceptions are the bounded D23 legacy selector set carried through the
    registry for deterministic migration and ``title``, refused there with the call that works. This avoids the former pair of hand-maintained public
    parameter lists drifting apart (BIBLE P7).

    Returns a FRESH mapping per call, exactly as the inline literal did, so a caller that mutates
    a returned schema cannot corrupt every later `get_tools()`."""
    from ouroboros.tool_access import SUBAGENT_CAPABILITIES
    from ouroboros.configured_subagents import SESSION_ACCESS_LOWERING
    from ouroboros.delegate_directory import run_folder_parameters
    from ouroboros.delegate_documents import attachment_parameters
    from ouroboros.delegate_readonly_inputs import input_files_parameter
    from ouroboros.persistent_reasoning import effort_parameter
    from ouroboros.remote_placement import computer_request_parameters
    from ouroboros.subagent_work_order import knowledge_notes_parameter

    return {
        "mode": {"type": "string", "enum": ["ask", "plan", "agent"], "description":
            "For an agent session. ask answers and plan writes a plan, both only reading; agent does the work. Omitted: ask "
            "where its access is readonly, else agent, also without a write_surface. The questions of a plan come back as files."},
        "subagent_id": {
            "type": "string",
            "description": (
                "The exact id of a row in Available subagents. The helper keeps that row as it is now, whatever Settings say later."
            ),
        },
        **computer_request_parameters(),
        "supervisor": {
            "type": "string",
            "description": (
                "For an agent session: the API-model row (one on a subscription too) that watches it as nanny, with its model, "
                "effort, account and tier. Omitted: the model this work is set to, never a temporary fallback; in my human's "
                "live voice call, the room's own where it has one."
            ),
        },
        "access": {"type": "string", "enum": ["inherit", *SESSION_ACCESS_LOWERING], "default": "inherit", "description":
            (
                "For an agent session: what it may do on the computer. inherit keeps what its row allows, the others only lower "
                "it, and with readonly it just reads. Whether its changes are ever applied is write_surface's matter: without one "
                "a writing session works in a private copy that is kept as evidence, with nothing to apply or reject. An API "
                "helper ignores this field."
            )},
        "objective": {"type": "string", "description": "The outcome and its bounds, not the steps: a nanny passes these words on to its session, and would take steps for orders to itself. Whom to tell on the way, and when to stop, belongs here too; an API helper or a nanny can write to any task of this tree."},
        "expected_output": {"type": "string", "description": "What the helper hands back: its content and its form."},
        "role": {"type": "string", "description": "A short label such as architecture-reviewer: the helper reads it, and my human sees it as its name. Omit for none."},
        "context": {"type": "string", "description": "Background, not instructions: purpose, earlier decisions, paths, recipes, details; a session reads it in its order. The helper does not see this conversation: input_sources says what the host adds."},
        "input_sources": {
            "type": "string", "enum": ["shared", "declared"],
            "description": (
                "Every helper gets this assignment, my human's words for the work, the marks in force and the knowledge outline. "
                "shared (default) adds the opening texts of the notes held for this room and of those they link. A session also gets what was said in a linked conversation since the link, "
                "again at each start. An API helper or a nanny also gets my identity, the page of the room and the files that came "
                "with the work; an API helper my story too (memory_view). "
                "declared adds nothing but knowledge_notes and the files I name: for a blind judge or an independent first "
                "position. The question and the common sources then go into objective and context, without my answer or a "
                "peer's. A helper with declared input can only pass declared on. It is no wall: an API helper or a nanny can "
                "still open my memory, and results and mail tell it more. That it writes a first position down before it reads "
                "those of others, only the assignment can ask."
            ),
        },
        "constraints": {"type": "string", "description": "What the helper must leave alone: writes, running the code under review, services, publication."},
        "memory_view": {
            "type": "object",
            "description": (
                "For an API helper or a nanny: more or less of my memory than its role gives, by field: story, room_page, "
                "room_lanes, origin_words, other_conversations, knowledge as true or false, owner_words as true, marks as all or "
                "room_and_global. An API helper gets my story at the level my memory fits at now, whole if I hold no such level; "
                "story true sends it whole, false none. room_page false omits the room's page. knowledge true gives every note "
                "whole instead of the outline. My human's words and the marks in force cannot be taken away. Any other value "
                "stops nothing: the helper then starts with the view of its role."),
        },
        "memory_mode": {
            "type": "string",
            "enum": sorted(VALID_SUBTASK_MEMORY_MODES),
            "description": (
                "What lies in the helper's own data folder at its start. forked (default): copies of my identity, world map, "
                "list of data sources and, outside a Project, knowledge. empty: none of them. It changes no view: what the "
                "helper is shown is input_sources and memory_view."),
        },
        "workspace_root": {"type": "string", "description": "For a reader: the folder it starts in, any that I can read. For self_worktree: the Git folder to copy, always the root of its worktree. Omitted: my folder. It gives no right to write, and genesis takes none."},
        "write_surface": {
            "type": "string",
            # No empty-string member: Google Gemini's function-calling validator
            # rejects empty enum values (400 INVALID_ARGUMENT). Read-only is the
            # default by OMITTING this param; `read_only` is an explicit, provider-safe
            # (non-empty) alias for the SAME read-only path, so an audit/read-only child
            # can NAME its intent instead of reaching for an acting surface like
            # self_worktree (the trap behind the read-only-audit cancel-storm). It is NOT
            # an acting VALID_WRITE_SURFACES member — it normalizes to the omit path.
            "enum": ["read_only", "self_worktree", "external_workspace", "genesis"],
            "description": "Omitted or read_only: the helper changes no file. Which of the others I may grant now for my own folder stands in Runtime context (mutative_subagent_surfaces); for another folder self_worktree can differ.",
        },
        "write_root": {"type": "string", "description": "Folder whose files an external_workspace child writes directly, shared with whoever else works there: an ordinary folder, or inside Git the root of the worktree (a subfolder is refused: name it in objective). Omitted: workspace_root, else my own folder, else the work's one Git tree, made once. The other surfaces ignore it."},
        **run_folder_parameters("With a write_surface, for an agent session",
                                waits="for the helper to apply or reject (integrate_delegated_patch)"),
        **attachment_parameters(
            "Only for an agent session's first start; a later start names its own. Files of my human's later mail (owner_text) "
            "count too, and the order lists them all. Under declared input no other file comes with the assignment, but a "
            "session without a folder still gets this tree's files unless input_files names some."),
        "inherited_attachment_paths": {
            "type": "array", "items": {"type": "string"},
            "description": "Under shared input: which files of this work the helper gets with its assignment, by 'attachments/<name>', "
            "at most 32, images too. Omitted: the usual ones. []: none. A file counts if it came with the work or in my human's mail "
            "(owner_text, late answers too) before this call, read or not; the answer to a live question card does not. The helper can still open the "
            "others, and later files addressed to it still come. attachment_paths chooses among these.",
        },
        **input_files_parameter(
            "Only for a helper without a write_surface. An API helper opens them with read_file."),
        **knowledge_notes_parameter(
            "They go into the first start of a session; a later start names its own. An API helper gets the addresses and opens "
            "them itself. Omitted or []: none."),
        "protected_paths_grant": {"type": "boolean", "default": False, "description": "The helper may change protected files in its self_worktree, itself or by applying its own helpers' patches. Pro needs this grant, Cyber Pro does not, lower modes refuse either way. I check such files again when I integrate."},
        "external_tool_grants": {"type": "array", "items": {"type": "string"}, "description": "Names of extension or MCP tools for a helper with a write_surface. Without this it has none, except in Cyber Pro."},
        "allowed_origins": {
            "type": "array", "items": {"type": "string"},
            "description": "Private services that the helper's browser may open, as exact HTTP(S) origins such as http://192.168.1.20:5173, without paths or credentials. A root names those the task calls for; a helper and an outside chat only pass on what they were given. Omitted: mine. []: none. Other limits stay.",
        },
        "delegation_intent": {"type": "string", "description": "Whether and how the helper should ask helpers of its own, at every level below it. Omitted: the instruction I was given myself."},
        "may_mutate": {"type": "boolean", "default": False, "description": "Only for a helper with a write_surface: it may start helpers that write, as far as the switches and limits allow. A reading helper never can."},
        "may_fan_out": {"type": "boolean", "default": True, "description": "false: the helper may start one helper in its whole lifetime, a finished one included."},
        "max_children": {"type": "integer", "default": 0, "description": "How many helpers it may ever start, finished ones included. 0 (default) does not forbid them: my own limit holds, which no number raises."},
        "requested_depth": {
            "type": "integer", "default": 0,
            "description": "How deep I mean this tree to go, counted from the root as 0: a helper of the root is 1, its own helper 2. It is only recorded and changes no limit. 0: nothing said.",
        },
        "required_capabilities": {
            "type": "array",
            "items": {"type": "string", "enum": list(SUBAGENT_CAPABILITIES)},
            "description": "What the work cannot do without. If the rights given here do not cover it, the call is refused before a helper exists.",
        },
        "effort": effort_parameter("The helper's result tells of such a change. For an agent session it is the session's effort, "
                                   "not its nanny's."),
        "persistent": persistent_parameter(),
        "deadline_at": {
            "type": "string",
            "description": "ISO-8601 UTC time after which the helper's work is no longer useful. It only shortens: the earlier of this and my own deadline holds. Omitted: mine.",
        },
        "acceptance_claims": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "What must be true for the work to be done, as sentences somebody can check. They become claim_1, claim_2 and so "
                "on in this order, and verify_and_record links a receipt to one by that id. Mine are not handed down. Omitted or "
                "empty: none."
            ),
        },
        "route_options": {
            "type": "object",
            "description": (
                "OpenRouter choices for this child alone, from its first request on: only, ignore, order, sort, quantizations, "
                "allow_fallbacks, max_price and others (inspect_route shows what the route offers). Omitted: my standing choice for "
                "that exact route. {}: without that choice, while Settings, my human's words and the host's pins still hold. On a "
                "route outside OpenRouter {} changes nothing, and anything else refuses the start. Its descendants never inherit them."
            ),
        },
    }


def schedule_subagent_param_names() -> frozenset:
    """The handler's closed keyword set, DERIVED from the public schema above.

    Anything the schema does not expose is refused with the strict v6 message instead of being
    silently accepted — and because the set is derived, "what the schema exposes" is the only
    definition of it there is."""
    return frozenset(schedule_subagent_properties())


_INTERNAL_SCHEDULE_OPTIONS: frozenset = frozenset()
SCHEDULE_REFUSAL = "⚠️ TOOL_ARG_ERROR (schedule_subagent): "
_STRICT_SCHEMA = ("Use the strict schema: subagent_id, objective, expected_output, optional role/context/constraints/"
                  "memory_mode/workspace_root/effort and (for mutative children) write_surface/write_root/"
                  "protected_paths_grant/external_tool_grants.")


def one_refusal(problems: list) -> str:
    """Every problem of one request in one refusal, each worded as its own check words it (the W2 shape of
    ``arg_feedback.argument_refusal``; DEVELOPMENT 02: field, value and repair in one reply), so fixing one never
    meets the next on the following call. One problem reads exactly as it always did."""
    return SCHEDULE_REFUSAL + "; ".join(str(problem).rstrip(". ") for problem in problems) + "."


def _shape_problems(params: Dict[str, Any], unsupported: Any) -> tuple[list[str], dict]:
    """Independent problems and normalized selections before any route is selected.

    The shape pass checks each field on its own. Checks that depend on other fields, the parent's grants
    or the route follow once these pass.
    """
    problems = [f"unsupported argument(s): {', '.join(unsupported)}. {_STRICT_SCHEMA}"] if unsupported else []
    if params.get("mode") not in (None, "ask", "plan", "agent"):
        problems.append("mode must be ask, plan or agent.")
    deadline_at = str(params.get("deadline_at") or "").strip()
    if deadline_at:
        # `deadline_at` became MODEL-AUTHORED in v6.87.7; it used to be computed by
        # plan_review, where neither check could fail. Both failures below are SILENT
        # without them (BIBLE P1): an unparseable stamp rides into the child contract
        # verbatim and simply never fires, so the parent believes it bound a child that is
        # running deadline-blind; and a past stamp makes the child emit its canned
        # "produce your best answer NOW" on round one, having done no work at all.
        from ouroboros.deadline_utils import parse_deadline_ts, utc_now

        parsed = parse_deadline_ts(deadline_at)
        if parsed is None:
            problems.append("deadline_at must be an ISO-8601 UTC instant such as 2026-08-02T18:30:00Z "
                            f"(got: {deadline_at!r}).")
        elif parsed <= utc_now():
            problems.append(f"deadline_at is already in the past ({deadline_at}); a child bound to it would "
                            "finalize before doing any work.")
    if "title" in params:  # start_task's card name; this call names no card
        problems.append(f"title={params['title']!r} is no schedule_subagent field: objective names the work"
                        + ("" if str(params.get("objective") or "").strip() else " and is required")
                        + ", and the optional role becomes part of the child's assignment; send the call without title.")
    for field in ("objective", "expected_output"):
        if not str(params.get(field) or "").strip() and (field, "title" in params) != ("objective", True):
            problems.append(f"{field} is required.")
    raw_claims = params.get("acceptance_claims")
    if raw_claims is not None and (not isinstance(raw_claims, list) or any(not isinstance(item, str) for item in raw_claims)):
        problems.append("acceptance_claims must be an array of plain strings (one checkable claim per entry).")
    if str(params.get("memory_mode") or "forked").strip().lower() not in VALID_SUBTASK_MEMORY_MODES:
        problems.append(f"memory_mode must be one of: {', '.join(sorted(VALID_SUBTASK_MEMORY_MODES))}. memory_mode=shared "
                        "is disabled for live local subagents until a sanitized shared-context mode exists.")
    effort_error = requested_child_effort(params.get("effort"), "schedule_subagent")[1]
    if effort_error:
        problems.append(effort_error.removeprefix(SCHEDULE_REFUSAL))
    view = params.get("memory_view")
    if isinstance(view, dict) and (view.get("owner_words") is False or view.get("marks") == "none"):
        problems.append("memory_view cannot take away your human's words or the marks in force.")
    if isinstance(view, dict) and not set(view) <= set(MEMORY_VIEW_FIELDS):
        problems.append(f"memory_view fields are {', '.join(MEMORY_VIEW_FIELDS)} "
                        f"(got: {', '.join(sorted(map(str, set(view) - set(MEMORY_VIEW_FIELDS))))}).")
    if "directory_strategy" in params and params["directory_strategy"] not in ("direct", "copy"):
        problems.append("directory_strategy must be direct or copy.")
    if "scope_paths" in params and not _relative_paths(params["scope_paths"]):
        problems.append("scope_paths must be an array of nonempty relative paths.")
    if params.get("workspace") not in (None, "copy", "in_place"):
        problems.append("workspace must be copy or in_place.")

    selections: dict = {}
    if params.get("input_files") is not None:
        from ouroboros.delegate_readonly_inputs import InputSelectionError, selection_entries

        try:
            selections["input_files"] = selection_entries(params["input_files"])
        except InputSelectionError as exc:
            problems.append(exc.detail)
    if params.get("knowledge_notes") is not None:
        from ouroboros.subagent_work_order import NamedNoteError, named_note_arguments

        try:
            selections["named_note_selection"] = named_note_arguments(params["knowledge_notes"])
        except NamedNoteError as exc:
            problems.append(f"{exc.code}: {exc.detail}")
    if "allowed_origins" in params:
        from ouroboros.contracts.task_contract import normalize_browser_origin

        requested = params["allowed_origins"]
        origins = [normalize_browser_origin(item, origin_only=True) for item in requested] if isinstance(requested, list) else None
        if origins is None or not all(origins):
            problems.append("allowed_origins must contain exact HTTP(S) origins without paths, credentials or wildcards.")
        else:
            selections["allowed_origins"] = list(dict.fromkeys(origins))
    if params.get("route_options") is not None:
        if not isinstance(params["route_options"], (dict, str)):
            problems.append("route_options must be a JSON object of OpenRouter serving preferences.")
        else:
            selections["route_options"] = params["route_options"]
    return problems, selections


def _relative_paths(paths: Any) -> bool:
    """``scope_paths`` as the folder geometry takes them: a list of nonempty relative paths inside the folder."""
    from pathlib import PurePosixPath, PureWindowsPath

    return isinstance(paths, list) and not any(
        not isinstance(path, str) or not path.strip() or "\x00" in path
        or PurePosixPath(path).is_absolute() or PureWindowsPath(path).drive
        or PureWindowsPath(path).root or ".." in PurePosixPath(path).parts for path in paths)


def readonly_placement_refusal(options: Dict[str, Any], selection: str) -> str:
    """A read-only session cannot honor a writer's placement. Reject it before queuing the child."""
    from ouroboros.delegate_directory import default_shaped_directory_options

    if options.get("workspace") == "in_place" or not default_shaped_directory_options(
            options.get("directory_strategy"), options.get("scope_paths")):
        return one_refusal([f"{selection} is read-only: omit directory_strategy and scope_paths; do not use workspace='in_place'"])
    return ""


def _validated_schedule_fields(params: Dict[str, Any], *, ctx: Any = None,
                               unsupported: Any = ()) -> tuple[Dict[str, Any], str]:
    """Normalize and validate the public schedule_subagent fields.

    Returns ``(fields, "")`` or ``({optional reason}, refusal)``. Extracted from ``_schedule_task`` so
    the handler stays inside the method-size gate — argument validation is a coherent
    phase with one job, not a slice taken to shed lines. The independent shape problems,
    with the ``unsupported`` names the handler found, are refused together (``_shape_problems``).
    """
    problems, selections = _shape_problems(params, unsupported)
    if problems:
        return {}, one_refusal(problems)
    deadline_at = str(params.get("deadline_at") or "").strip()
    memory_mode = str(params.get("memory_mode") or "forked").strip().lower()
    objective = str(params.get("objective") or "").strip()
    expected_output = str(params.get("expected_output") or "").strip()
    # Vacuous claims normalize to ABSENT, never an error (the v6.65.1/.2 lesson:
    # min-constraints shape placeholder junk instead of preventing it).
    acceptance_claims = [
        item.strip() for item in (params.get("acceptance_claims") or []) if isinstance(item, str) and item.strip()
    ]
    requested_effort = requested_child_effort(params.get("effort"), "schedule_subagent")[0]
    persistent, refusal = scheduled_intent(ctx, params.get("persistent"), requested_effort, params.get("mode"))
    if refusal:
        return {}, refusal
    directory_options = {}  # the folder fields' own values passed the shape pass
    if "directory_strategy" in params:
        directory_options["directory_strategy"] = params["directory_strategy"]
    if "scope_paths" in params:
        directory_options["scope_paths"] = list(params["scope_paths"])
    from ouroboros.delegate_directory import DIRECTORY_OPTIONS_NEED_WRITE, default_shaped_directory_options

    has_geometry = not default_shaped_directory_options(
        directory_options.get("directory_strategy"), directory_options.get("scope_paths"))
    mode, workspace = params.get("mode"), params.get("workspace")
    if mode in ("ask", "plan") and (error := readonly_placement_refusal(params, f"mode={mode!r}")):
        return {}, error
    if directory_options.get("directory_strategy") == "copy" and not directory_options.get("scope_paths"):
        return {}, "⚠️ TOOL_ARG_ERROR (schedule_subagent): copy requires scope_paths; use ['.'] to select the whole folder."

    if "attachment_paths" in params or "attachment_import" in params:  # membership is checked while copying
        from ouroboros.delegate_documents import DocumentSelectionError, selection_options

        try:
            new_import = selection_options(params.get("attachment_paths"), params.get("attachment_import"))
        except DocumentSelectionError as exc:
            return {}, f"⚠️ TOOL_ARG_ERROR (schedule_subagent): {exc.detail}"
        if "attachment_paths" in params:
            directory_options["attachment_paths"] = list(params["attachment_paths"])
        directory_options["attachment_import"] = "new" if new_import else "reuse"
        if new_import:  # the first start's one new intent, saved with the task: a restart never mints twice
            import uuid

            directory_options["document_import_intent"] = uuid.uuid4().hex
    if "input_files" in selections:  # permission and copying happen with the queued child's identity
        directory_options["input_files"] = selections["input_files"]
        if directory_options["input_files"] and str(params.get("write_surface") or "").strip().lower() not in {"", "read_only"}:
            return {}, ("⚠️ TOOL_ARG_ERROR (schedule_subagent): input_files_readonly_only: input_files prepares inputs "
                        "for a read-only child; omit it or write_surface.")
    if workspace == "in_place":  # the documented default geometry is no folder request, as at delegate_start
        surface = str(params.get("write_surface") or "").strip().lower()
        in_the_way = [] if surface in {"self_worktree", "external_workspace", "genesis"} else [
            f"write_surface={params['write_surface']!r}" if params.get("write_surface") else "no write_surface"]
        if has_geometry:
            in_the_way += ["directory_strategy='copy'"] * (directory_options.get("directory_strategy") == "copy") + [
                "scope_paths"] * bool(directory_options.get("scope_paths"))
        if in_the_way:
            return {}, ("⚠️ TOOL_ARG_ERROR (schedule_subagent): workspace='in_place' needs an acting Git write_surface "
                        f"and no directory options; in the way: {', '.join(in_the_way)}. Omitting workspace removes "
                        "this conflict.")
    if workspace:  # a named place is recorded, copy too: omitted, the start decides (``placed_workspace``)
        directory_options["workspace"] = workspace

    # Folder geometry is a WRITE-side request: a read-only child reads the selected
    # folder as it is, and the host's pre-start refuses geometry it can never serve —
    # after a worker, a queue row and the child's first paid round. Refusing it HERE
    # costs the parent one argument fix instead. `read_only` is the provider-safe
    # alias for omitting the surface, so both spellings take the read-only path the
    # scheduler's own constraint selector takes.
    if has_geometry and str(params.get("write_surface") or "").strip().lower() in {"", "read_only"}:
        return {}, "⚠️ TOOL_ARG_ERROR (schedule_subagent): " + DIRECTORY_OPTIONS_NEED_WRITE
    from ouroboros.contracts.task_contract import normalize_resource_policy
    from ouroboros.presence_authority import presence_ceiling_from_context
    from ouroboros.tools.core import is_restricted_subagent_profile

    metadata = getattr(ctx, "task_metadata", {})
    metadata = metadata if isinstance(metadata, dict) else {}
    # EMPTINESS decides, not type. `ToolContext.task_contract` defaults to `{}`, so testing
    # only `isinstance(..., dict)` let that empty default win over a contract that really is
    # in `task_metadata` — and the parent's `deadline_at` lives in the contract, so the miss
    # silently un-narrowed every child deadline. Same precedence the registry already uses.
    parent = metadata.get("task_contract") if isinstance(metadata.get("task_contract"), dict) else {}
    if not parent and isinstance(getattr(ctx, "task_contract", None), dict):
        parent = ctx.task_contract
    from ouroboros.contracts.task_contract import normalize_input_sources

    input_source_fields = {}
    try:
        if "input_sources" in parent:
            input_source_fields["input_sources"] = normalize_input_sources(parent["input_sources"])
        if "input_sources" in params:
            selected = normalize_input_sources(params["input_sources"])
            if input_source_fields.get("input_sources") == "declared" and selected != "declared":
                return {"reason": "INPUT_SOURCE_SELECTION_WIDENING"}, (
                    "⚠️ TOOL_ARG_ERROR (schedule_subagent): input_sources=shared cannot widen an inherited declared selection.")
            input_source_fields["input_sources"] = selected
    except ValueError as exc:
        return {"reason": "INPUT_SOURCE_SELECTION_INVALID"}, f"⚠️ TOOL_ARG_ERROR (schedule_subagent): {exc}."
    if "inherited_attachment_paths" in params:
        from ouroboros.delegate_documents import DocumentSelectionError, validate_attachment_paths

        paths = params["inherited_attachment_paths"]
        try:
            validate_attachment_paths(paths, "inherited_attachment_paths")
        except DocumentSelectionError as exc:
            return {}, SCHEDULE_REFUSAL + exc.detail
        if input_source_fields.get("input_sources") == "declared":
            return {}, SCHEDULE_REFUSAL + "inherited_attachment_paths requires shared input_sources."
        if not set(directory_options.get("attachment_paths", ())).issubset(paths):
            return {}, SCHEDULE_REFUSAL + "attachment_paths must be a subset of inherited_attachment_paths."
        input_source_fields["inherited_attachment_paths"] = list(paths)
    resource_policy = normalize_resource_policy(parent.get("resource_policy") or metadata.get("resource_policy"))
    if "allowed_origins" in selections:
        origins = selections["allowed_origins"]
        # The host caller class supplies authority; neither a URL in page prose
        # nor an external Presence event may manufacture a new owner grant.
        subset_only = (ctx is None or is_restricted_subagent_profile(ctx)
                       or presence_ceiling_from_context(ctx) is not None)
        if subset_only and not set(origins).issubset(resource_policy.get("allowed_origins", [])):
            return {}, "⚠️ BROWSER_ORIGIN_NOT_GRANTED: this caller may only narrow its inherited allowed_origins."
        resource_policy["allowed_origins"] = origins
    view = params.get("memory_view")
    return {
        "deadline_at": deadline_at, "objective": objective, "expected_output": expected_output,
        "role": str(params.get("role") or "").strip(),
        "context": str(params.get("context") or "").strip(),
        "constraints": str(params.get("constraints") or "").strip(),
        "memory_mode": memory_mode, "may_mutate": params.get("may_mutate", False),
        "requested_effort": requested_effort,
        **({"delegated_mode": params["mode"]} if params.get("mode") is not None else {}),
        **({"memory_view": view} if view is not None else {}),  # its values are checked at the child's start
        "acceptance_claims": acceptance_claims,
        "resource_policy": resource_policy,
        "parent_contract": parent,
        **({"named_note_selection": selections["named_note_selection"]} if "named_note_selection" in selections else {}),
        **({"route_options": selections["route_options"]} if "route_options" in selections else {}),
        **input_source_fields,
        **directory_options, **persistent,
    }, ""


def requested_child_effort(value: Any, tool_name: str) -> tuple[str, str]:
    """``(tier, "")`` for a child's ``effort`` argument — ``auto``, blank and omission all mean
    no request — or ``("", refusal)`` for an unknown tier (``settings_scales.choose_effort``
    decides the level at dispatch; the schedule result and the child record carry the request)."""
    from ouroboros.settings_scales import EFFORT_SCALE

    text = str(value or "").strip().lower()
    if text in ("", "auto"):
        return "", ""
    if text not in EFFORT_SCALE:
        return "", (f"⚠️ TOOL_ARG_ERROR ({tool_name}): effort must be auto or one of: "
                    f"{', '.join(EFFORT_SCALE)} (got {value!r}).")
    return text, ""
