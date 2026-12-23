"""Single source of truth for tool visibility, parallelism, and result limits."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Optional

OWNER_DELIVERY_TOOL_NAMES: frozenset[str] = frozenset({
    "send_user_message", "send_photo", "send_video", "send_file", "send_links", "show_card",
})

# One class: an actor's own memory. Reading and revising what I know about my
# work and about the people I talk with is a cognitive capability of this mind,
# not an authority over settings, delivery, or anything outside it. Every room
# carries it — the main chat, a project room, and an admitted presence
# conversation, whose ceiling compiles this set in
# ouroboros/presence_authority.py::build_presence_capability_ceiling.
# Reading the chronicle and marking what matters belong here; sealing
# (chronicle_write) is in the core set of every integrating focus, a presence
# turn included; a delegated child publishes drafts only (its sets below).
COGNITIVE_MEMORY_TOOL_NAMES: frozenset[str] = frozenset({
    "knowledge_read", "knowledge_write", "knowledge_list",
    "update_scratchpad", "update_identity", "update_world", "chat_history",
    "memory_read", "memory_mark",
})

# Meta-tools: always visible alongside standing tools
META_TOOL_NAMES: frozenset[str] = frozenset({
    "list_available_tools", "enable_tools",
})
# Universal text-loop gateway: calls any tool in the actor's catalog (built-in, skill extension, MCP)
# without loading its schema into the request's tools array; the inner dispatch keeps its own permissions & Safety.
TOOL_GATEWAY_NAME: str = "call_tool"
# Legacy MCP-only gateway, retained strictly for sealed Presence ceilings that named it explicitly.
MCP_GATEWAY_TOOL_NAME: str = "call_mcp_tool"
GATEWAY_TOOL_NAMES: frozenset[str] = frozenset({TOOL_GATEWAY_NAME, MCP_GATEWAY_TOOL_NAME})

# Unified standing built-in residency seeds (SSOT re-exported by ``ouroboros.tool_policy``).
# Every new built-in defaults to on-demand automatically unless added here by explicit review.
# Nano holds the 13-tool floor; Low and Max share the 50-tool standing seed (Nano 13 + 37), and stand
# the session trio (delegate_start, delegate_wait, delegate_message) where external sessions are configured
# (tool_policy.agent_sessions_configured).
NANO_STANDING_SEED: tuple[str, ...] = (
    "finish_task",
    "compact_context",
    "list_available_tools",
    "enable_tools",
    TOOL_GATEWAY_NAME,
    "read_file", "list_files", "search_code", "write_file", "edit_text",
    "run_command", "memory_read", "knowledge_read",
)
STANDARD_STANDING_SEED: tuple[str, ...] = NANO_STANDING_SEED + (
    # Coding, archives & verification (6)
    "read_archive", "vcs_read", "run_script", "query_code", "apply_patch", "verify_and_record",
    # Main 1-turn chat routing & owner delivery (6)
    "send_user_message", "start_task", "tell_task", "move_to_project", "update_focus", "continue_in_background",
    # Memory, history, journal, workpad & structured data (7)
    "knowledge_write", "chat_history", "journal_read", "journal_write", "workpad_read", "workpad_write", "query_data",
    # Web, browser, vision, batch edit, GitHub, route inspection & model switching (8)
    "web_search", "browse_page", "browser_action", "view_image", "edit_batch", "github_read", "inspect_route",
    "switch_model",
    # Delegation & task-tree coordination (9; session trio stands conditionally via tool_policy)
    "schedule_subagent", "wait_task", "wait_tasks", "get_task_result", "peek_task",
    "forward_to_worker", "tree_note", "tree_read", "await_messages",
    # Its own alarm clock (1), beside Main as beside a wake: the two share one cached prefix, tools[] first (owner 23 Dec 2026)
    "set_next_wakeup",
)
# Historical compatibility facade (``ouroboros.tools.registry`` re-exports it): equals the 50 standing built-ins.
CORE_TOOL_NAMES: frozenset[str] = frozenset(STANDARD_STANDING_SEED)

# An actor's own working form: which model thinks (switch_model) and how its own
# transcript is folded under its own note, exact sources kept (compact_context).
# For these actors both change only their own cognitive power or held view; the
# switch_model handler refuses room/Main writes, so every restricted actor profile below carries
# them in every context mode: a child that finds the work harder raises itself
# instead of failing, and one whose window fills folds instead of dying of
# overflow (BIBLE P1, P5).
OWN_FORM_TOOL_NAMES: frozenset[str] = frozenset({"switch_model", "compact_context"})

LOCAL_READONLY_SUBAGENT_MODE: str = "local_readonly_subagent"

# V1 subagents are read-only against local Ouroboros state, except the signed
# knowledge notes, memory marks and chronicle drafts below. Browser interaction remains available
# by explicit product decision, so this mode is not a remote website sandbox.
LOCAL_READONLY_SUBAGENT_TOOL_NAMES: frozenset[str] = frozenset({
    "inspect_harness",
    "inspect_route",
    "inspect_subagent",
    "finish_task",
    *OWN_FORM_TOOL_NAMES,
    "read_file", "list_files", "search_code", "query_code", "query_data",
    "vcs_read", "github_read",
    # Memory: a child reads, writes knowledge notes and marks in its own name (the
    # host signs both with its focus) and publishes chronicle tellings, pages and parts only as
    # drafts signed with its focus (it is not the integrating mind, so tools/chronicle.py
    # refuses its note, correction and decision); the integrating mind accepts or rejects the drafts,
    # keeps identity and scratchpad, and receives the child's result as a report.
    "knowledge_read", "knowledge_list", "knowledge_write", "memory_read", "memory_mark", "chronicle_write", "journal_read", "workpad_read",
    "chat_history", "recent_tasks", "get_task_result", "wait_task", "wait_tasks",
    "await_messages",
    "escalate",
    "forward_to_worker", "peek_task", "cancel_task", "discard_child_result",
    # A recursive parent selects its OWN budget-paused children (#1196, Q9); the
    # supervisor checks lineage and the root's live grant, so no authority the
    # child lacks is widened — the same reasoning as cancel_task above.
    "resume_child_task",
    "schedule_subagent",
    # Reading the schedule table is research: a child asked about what this mind
    # has standing can see it. The tool's own authority check refuses every
    # MUTATING action to a delegated task, so the name grants no control here.
    "manage_schedules",
    # Task-tree coordination: a child reads the shared frame and raises beacons. tree_note
    # is a bounded tree-scoped write; its tagged child-result disposition branch also
    # updates the existing child result through join_ledger's lineage/hash authority.
    # It has no repo/control-plane effect, so remains valid for read-only subagents.
    "tree_note", "tree_read", "override_delegation_constraint",
    # Nanny verbs grant no native child shell. A hosted session uses captured rights
    # in an evidence-only investigation copy when the task has no product-write
    # authority; explicit readonly, Observe and Presence ceilings still narrow it.
    # delegate_answer/message address only this task's owned run (like cancel);
    # speaking to its live turn grants neither shell nor candidate-apply authority.
    "delegate_start", "delegate_wait", "delegate_cancel", "delegate_answer",
    "delegate_message",
    "web_search", "browse_page", "browser_action", "analyze_screenshot", "vlm_query", "view_image",
    # Bounded media projection: writes derived frames only under artifact_store/video_frames (a native review
    # episode's: under its own scratch, removed when the episode ends).
    "ocr_pdf", "extract_pdf_text", "youtube_transcript", "extract_video_frames", "read_archive",
    # This child's own callable catalog (the name-miss answer points here) and the loader
    # of a permitted schema a route's ceiling or Nano left out; neither grants a tool.
    # Installed and connected-source skill discovery (read-only; mutations stay with root).
    "list_available_tools", "enable_tools", "list_image_models", "list_video_models", "list_skills", "skill_search",
    TOOL_GATEWAY_NAME, MCP_GATEWAY_TOOL_NAME,
})

ACTING_SUBAGENT_MODE: str = "acting_subagent"

# Mutative ("acting") subagents may write inside their assigned write root
# (isolated self_worktree / shared external_workspace) and run shell/services there.
# They explicitly CANNOT commit the live body (commit_reviewed /
# vcs_commit_reviewed), run runtime control, touch the skills lifecycle, grant
# themselves tools (enable_tools only loads a schema they may already call), or
# write identity, the world map or scratchpad (update_identity / update_world /
# update_scratchpad).
# Knowledge notes and memory marks they may write in their own name: the host
# signs both with the child's focus. chronicle_write publishes only their drafts of
# tellings, pages and parts, which the integrating mind accepts or rejects; a note, correction
# or decision is the mind's (tools/chronicle.py refuses them). The parent
# integrates and is the sole committer. Extension / MCP tools are denied unless
# explicitly granted per-child via TaskConstraint.external_tool_grants.
ACTING_SUBAGENT_TOOL_NAMES: frozenset[str] = frozenset({
    "inspect_harness",
    "inspect_route",
    "inspect_subagent",
    "finish_task",
    *OWN_FORM_TOOL_NAMES,
    "read_file", "list_files", "search_code", "query_code", "query_data",
    "vcs_read", "github_read",
    "write_file", "edit_text",
    "apply_patch", "edit_batch",
    "run_command", "run_script",
    "start_service", "service_status", "service_logs", "stop_service",
    "integrate_subagent_patch", "compare_subagent_patches",
    "schedule_subagent", "wait_task", "wait_tasks", "get_task_result",
    "await_messages",
    "escalate",
    "forward_to_worker", "peek_task", "cancel_task", "discard_child_result",
    "resume_child_task",
    "verify_and_record",
    # An independent look at the assigned work, never child approval or commit.
    # review_change admits the physical subject before freezing or dispatching.
    "review_change",
    "knowledge_read", "knowledge_list", "knowledge_write", "memory_read", "memory_mark", "chronicle_write", "journal_read", "workpad_read",
    "chat_history",
    "tree_note", "tree_read", "override_delegation_constraint",
    # Same nanny verbs, same host-derived profile — an acting child hosts a
    # workspace_write session confined to a private snapshot of its own write
    # root, and explicitly integrates the captured diff (C1).
    "delegate_start", "delegate_wait", "delegate_cancel", "delegate_answer",
    # A letter to my human's linked Ouroboros starts work there under that installation's own authority, which no
    # read-only ceiling here can narrow: acting children only (gateways/peer.py).
    "delegate_message", "delegate_to_ouroboros", "message_ouroboros",
    "integrate_delegated_patch",
    "web_search", "browse_page", "browser_action", "analyze_screenshot", "vlm_query", "view_image",
    "ocr_pdf", "extract_pdf_text", "youtube_transcript", "extract_video_frames", "read_archive",
    "list_available_tools", "enable_tools", "list_image_models", "generate_image", "recover_image",
    "list_video_models", "generate_video", "recover_video",
    "list_skills", "skill_search",
    TOOL_GATEWAY_NAME, MCP_GATEWAY_TOOL_NAME,
})

def schema_selection_tools_for_context(ctx: object) -> frozenset[str]:
    """Nano's schema selectors, for an actor whose set lacks them; they load schemas and grant nothing."""
    from ouroboros.config import get_context_mode

    mode = str(getattr(ctx, "active_context_mode", "") or get_context_mode())
    return META_TOOL_NAMES if mode == "nano" else frozenset()


def acting_tool_names_for_context(ctx: object, registered_names: Iterable[str]) -> frozenset[str]:
    """Project the actual catalog; inherited acting labels do not veto Cyber."""
    from ouroboros.config import get_runtime_mode
    from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency

    if mode_has_unrestricted_agency(get_runtime_mode()):
        return frozenset(registered_names)
    return ACTING_SUBAGENT_TOOL_NAMES | schema_selection_tools_for_context(ctx)


READ_ONLY_PARALLEL_TOOLS: frozenset[str] = frozenset({
    "inspect_harness",
    "inspect_subagent",
    "read_file", "list_files", "read_archive",
    "search_code", "query_code", "query_data", "recent_tasks",
    "web_search", "chat_history",
    "vcs_read", "service_status", "service_logs",
    "get_task_result", "list_projects", "memory_read", "search_ui_translations",
})

# The known pure reads: a failed one stays in a card's details instead of warning that no review checked the result
# (owner 06.11, A; _outcome_tool_errors.warns_without_review). Every parallel-safe read, plus reads that cannot run in
# parallel. A tool not named here stays loud unless its leftover is details-only (a command that ran and failed, a call
# refused before running: _outcome_tool_errors).
# Note: inspect_route stays in PURE_READ_TOOLS (not INERT_READ_TOOLS / READ_ONLY_PARALLEL_TOOLS)
# because refresh_catalog=True performs an outbound HTTP fetch to public OpenRouter /endpoints.
PURE_READ_TOOLS: frozenset[str] = READ_ONLY_PARALLEL_TOOLS | frozenset({
    "inspect_route", "browse_page", "view_image", "github_read", "knowledge_read", "youtube_transcript", "workpad_read",
})

# Enqueue-only tools safe to emit in parallel within one tool-call round.
# schedule_subagent is fire-and-forget: it writes a `requested` task result and
# does event_queue.put_nowait(...) with no blocking LLM/RPC on the parent path.
# Parent-side shared ctx state touched during emission is guarded by
# _SCHEDULE_EMIT_LOCK in tools/control.py; the supervisor still drains EVENT_Q
# serially, so cap/dedup/enqueue remain single-threaded and safe.
PARALLEL_SAFE_ENQUEUE_TOOLS: frozenset[str] = frozenset({"schedule_subagent"})

# The legacy pool, frozen history and not a property of a tool: a response of more than one call, every one named
# here, ran whole in the pool before calls ran in segments and still runs exactly so (``legacy_pool_response``);
# naming a read in the sets above never changes which responses do.
LEGACY_POOL_TOOLS: frozenset[str] = frozenset({
    "inspect_harness", "inspect_subagent", "read_file", "list_files", "read_archive", "search_code", "query_code",
    "query_data", "recent_tasks", "web_search", "chat_history", "vcs_read", "service_status", "service_logs",
    "get_task_result", "list_projects", "memory_read", "search_ui_translations", "schedule_subagent",
})

# Every other response runs in segments (``call_segments``): consecutive inert reads run at the same time, every
# other call alone, in written order. An inert read costs no money, publishes no file or record under an address a
# call of the same response names as its input, and changes no other call's result; a tool joins only by name, after
# its handler and its observable effects are checked, and any tool not named runs alone. It MAY lazily create a
# runtime-internal cache or one-time import (the code-intel inventory of query_code, the chronicle activation of the
# first memory_read, the dialogue import behind chat_history and list_projects, the usage store behind
# get_task_result and peek_task, a pack-only file read_file or search_code materializes), and read_file stamps
# ctx.last_read_view, which only the sequential native reviewer reads: a neighbour in the same group inspecting those
# internals may not see them yet, as every response made only of reads has behaved in the legacy pool. The finish door
# reads the same set: a registration of bytes found unchanged after a check is no change only across these reads.
INERT_READ_TOOLS: frozenset[str] = frozenset({
    "read_file", "list_files", "read_archive", "search_code", "query_code", "recent_tasks", "chat_history",
    "vcs_read", "get_task_result", "list_projects", "memory_read", "search_ui_translations", "inspect_subagent",
    "knowledge_read", "knowledge_list", "workpad_read", "journal_read", "tree_read", "peek_task", "live_roots",
    "memory_map", "list_skills", "youtube_transcript", "compare_subagent_patches",
})


def legacy_pool_response(names: Iterable[str]) -> bool:
    """Whether this response runs whole in the pool under its old exception rule (``LEGACY_POOL_TOOLS``). Names are
    taken lazily, as the old question took them: one is read only while every earlier one was legacy."""
    count = 0
    for count, name in enumerate(names, 1):
        if name not in LEGACY_POOL_TOOLS:
            return False
    return count > 1


def call_segments(names: Iterable[str]) -> list[list[int]]:
    """One response's calls, by index, in the written order: each maximal run of consecutive ``INERT_READ_TOOLS``
    is one group that runs at once; every other call is a segment of its own and runs alone."""
    segments: list[list[int]] = []
    previous = False
    for index, name in enumerate(names):
        together = name in INERT_READ_TOOLS
        if together and previous:
            segments[-1].append(index)
        else:
            segments.append([index])
        previous = together
    return segments


# Browser tools run one at a time on the task's sticky executor.
STATEFUL_BROWSER_TOOLS: frozenset[str] = frozenset({
    "browse_page", "browser_action",
})

# Results whose complete text is semantic (review verdicts, advisory findings,
# status). CLASSIFICATION ONLY: the Main loop no longer exempts any tool name or
# path from the measured first-show projection (`tool_result_delivery`) -- a
# verdict the frame cannot hold is delivered head+tail with its exact source,
# never silently whole. Readers of these sets are tests and documentation.
UNTRUNCATED_TOOL_RESULTS: frozenset[str] = frozenset({
    "commit_reviewed",
    "vcs_commit_reviewed",
    "plan_task",
    "preflight_review",
    "advisory_review",
    "review_change",
    "skill_review",
    "skill_owner_action",
    "review_status",
    "get_task_result",
    "wait_task",
    "wait_tasks",
    "await_messages",
    # A short receipt (id, operation, room); it never echoes the mark's text.
    "memory_mark",
})

# Governance sources, read whole: a tool READ of one is an ordinary result under
# the measured frame (BIBLE.md also rides the system prompt; the books, the Body Map).
UNTRUNCATED_REPO_READ_PATHS: frozenset[str] = frozenset({
    "BIBLE.md",
    "README.md",
    "docs/ARCHITECTURE.md",
    "docs/CHECKLISTS.md",
    "docs/DEVELOPMENT.md",
})

# Whole DIRECTORIES of the same class: the runtime prompts and the two reference
# books' chapters. A prefix rather than a list of the current chapter filenames,
# because a hand-maintained population is exactly what goes stale when a book
# gains, splits or renames a chapter. Several chapters exceed 80,000 chars; a
# chapter read the frame cannot hold is a range with an exact source, which is
# disclosed, not a silently capped source that reads like a complete one.
UNTRUNCATED_REPO_READ_PREFIXES: tuple[str, ...] = (
    "prompts/",
    "docs/architecture/",
    "docs/development/",
)

# Per-tool PRODUCER page sizes; omitted tools use DEFAULT_TOOL_RESULT_LIMIT.
# These bound what a self-paging producer emits per call (JSON pages that must
# stay parseable, continuation cursors). They are NOT an outer cap on what Main
# receives: the loop's first-show projection is measured per batch.
TOOL_RESULT_LIMITS: dict[str, int] = {
    "inspect_harness": 80_000,
    "maintain_harness": 80_000,
    "read_file": 80_000,
    "recent_tasks": 80_000,
    "knowledge_read": 80_000,
    "run_command": 80_000,
    "run_script": 80_000,
    "search_code": 80_000,
    "query_code": 80_000,
    "query_data": 80_000,
    "service_logs": 80_000,
    # Best-of-N patch comparison shows several candidate diffs side by side; the
    # default 15k cap would truncate after the first one and defeat the tool.
    "compare_subagent_patches": 80_000,
    # skill_exec wraps stdout/stderr; keep the full capped payload visible.
    "skill_exec": 300_000,
    # tree_read returns the shared task-tree coordination tail (up to 200 entries); the 15k
    # default would truncate the swarm blackboard and defeat the coordination contract.
    "tree_read": 80_000,
    # live_roots pages up to 100 catalogue rows of structured JSON; the 15k
    # default would head-truncate a valid page into unparseable text.
    "live_roots": 80_000,
    # A selected discovery namespace lists every callable tool of one MCP server
    # or the whole built-in set with purposes; the default cap would cut it.
    "list_available_tools": 80_000,
    # apply_patch results carry per-hunk diagnostics, edit_batch per-edit ones
    # (an aborted batch reports EVERY failed edit so one retry can fix them all);
    # write_file appends the overwrite diff.
    "apply_patch": 80_000,
    "edit_batch": 80_000,
    "write_file": 80_000,
    # memory_read pages itself at the source under this cap and names its
    # continuation; it is never in UNTRUNCATED_TOOL_RESULTS (a whole room is
    # millions of characters).
    "memory_read": 80_000,
}

DEFAULT_TOOL_RESULT_LIMIT: int = 15_000


def tool_result_limit(tool_name: str) -> int:
    """The chars a self-paging producer emits per call (always a positive int).

    Read by producers that page themselves at the source (chat history, journal,
    memory, delegated output, catalog pages): a structured JSON page bounds itself
    here so its continuation cursor stays truthful. The Main loop's own delivery
    no longer cuts at this number -- a result the measured frame cannot hold is
    shown head+tail with its exact source by ``tool_result_delivery`` -- so a
    producer that emits more than this is not cut mid-document by its name.
    """
    return TOOL_RESULT_LIMITS.get(str(tool_name or ""), DEFAULT_TOOL_RESULT_LIMIT)


def result_window(head: str, text: str, start: Any, limit: int, resume: Any, order: str = "") -> str:
    """One character window of a document a self-paging producer emits within ``limit``: ``head``, then a line naming
    the window and its continuation (``next_start`` and the call ``resume(next_start)``; ``order`` names the order the
    document reads in) or completeness, then the window. The continuation line is measured, and a page holds at least
    one character, so ``next_start`` always advances. Used by memory_read's modes and its version door."""
    total = len(text)
    start = min(max(int(start or 0), 0), total)
    label = f" ({order})" if order else ""
    widest = f"chars {total}–{total} of {total}; next_start={total}{label}; " + resume(total)
    room = max(limit - len(head) - len(widest) - 2, 1)
    end = min(start + room, total)
    cont = (f"chars {start}–{end} of {total}; next_start={end}{label}; " + resume(end) if end < total
            else f"chars {start}–{end} of {total}; complete")
    return head + "\n" + cont + "\n" + text[start:end]


# Explicit first-view request a call may carry: how many chars of the head and
# of the tail to show when the complete result cannot be delivered whole. The
# complete result is kept as an exact source either way; these only shape the
# first view, so every handler accepts them and none reinterprets them.
RESULT_VIEW_HEAD_ARG = "view_head_chars"
RESULT_VIEW_TAIL_ARG = "view_tail_chars"
# The one schema fragment the process tools splice into their parameters.
RESULT_VIEW_PARAMS: dict[str, dict[str, Any]] = {
    RESULT_VIEW_HEAD_ARG: {"type": "integer", "minimum": 0, "description": (
        "First-view head chars when complete output cannot be delivered whole (full output stays kept as an exact readable source; pair with view_tail_chars).")},
    RESULT_VIEW_TAIL_ARG: {"type": "integer", "minimum": 0,
                           "description": "First-view tail chars (see view_head_chars)."},
}

# Declared range parameters (and read_file's accepted end_line) where a non-null value means the caller
# chose the result's form (a page, a window, a cursor): such a result is a REQUESTED form that may
# use the free room of the frame, not an unsolicited body sharing the eighth.
EXPLICIT_RANGE_ARGS: frozenset[str] = frozenset({
    RESULT_VIEW_HEAD_ARG, RESULT_VIEW_TAIL_ARG,
    "max_chars", "max_lines", "start_char", "end_char", "start_line", "end_line",
    "source_start_char", "source_end_char", "offset", "limit", "tail_lines",
    "from", "to", "start", "after_seq",  # chronicle row bounds and continuation pages
})

# Tools whose own affordance IS paging: selects the recovery WORDING of a
# partial view only; it exempts nothing from source persistence.
PAGEABLE_TOOL_RESULTS: frozenset[str] = frozenset({
    "read_file", "chat_history", "journal_read", "tree_read", "recent_tasks", "query_code", "query_data",
    "knowledge_read",
})


def requested_result_view(tool_args: Any) -> Optional[tuple[Optional[int], Optional[int]]]:
    """What form the call asked its result to take: ``None`` when unsolicited.

    ``(head, tail)`` when the call named a head/tail view (either may be 0);
    ``(None, None)`` when it chose a range or page through other declared range
    parameters, so the produced form itself is the requested one.
    """
    if not isinstance(tool_args, dict):
        return None
    head, tail = tool_args.get(RESULT_VIEW_HEAD_ARG), tool_args.get(RESULT_VIEW_TAIL_ARG)
    if head is not None or tail is not None:
        return (_view_chars(head), _view_chars(tail))
    if EXPLICIT_RANGE_ARGS & {str(key) for key, value in tool_args.items() if value is not None}:
        return (None, None)
    return None


class DuplicateToolArgument(ValueError):
    """A tool argument has more than one value in the same object or parameter list."""

    def __init__(self, field: str):
        super().__init__("Repeated field in tool arguments; give each field once.")
        self.field = field


def unique_tool_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = {}
    for field, value in pairs:
        if field in fields:
            raise DuplicateToolArgument(field)
        fields[field] = value
    return fields


def load_unique_tool_json(raw: str) -> Any:
    """Check names at each depth before a later value can replace a selection with defaults."""
    import json

    return json.loads(raw, object_pairs_hook=unique_tool_fields)


def load_tool_call_arguments(raw: Any) -> dict[str, Any]:
    """Read the outer call object. A list of pairs must never turn into a dict at dispatch."""
    if raw == "" or (isinstance(raw, dict) and not raw):
        return {}
    args = load_unique_tool_json(raw) if isinstance(raw, str) else None
    if not isinstance(args, dict):
        raise ValueError("Expected one JSON object for tool arguments; use {} for no arguments.")
    return args


def mcp_gateway_arguments(value: Any) -> Optional[dict]:
    """The one reading of the ``arguments`` a ``call_mcp_tool`` envelope passes its MCP tool: an object, or ``None``.

    Omitted, ``null``, ``{}``, empty or blank text and the JSON text ``null`` are a call without arguments (``{}``);
    an object, or JSON text of one with unique names, passes as given. Anything else is never read as a call
    without arguments, nor corrected: text that is not JSON, an array, a number, a boolean, or JSON text of one of
    those or of a further string."""
    if isinstance(value, str):
        if not value.strip():
            return {}
        try:
            value = load_unique_tool_json(value)
        except (ValueError, RecursionError):  # nesting past the decoder's depth is no JSON this call can pass
            return None
    if value is None:
        return {}
    return value if isinstance(value, dict) else None


def requested_call_view(name: str, tool_args: Any) -> Optional[tuple[Optional[int], Optional[int]]]:
    """``requested_result_view`` of a whole call: the catalog view ``enable_tools`` returns, and any namespace
    ``list_available_tools`` was asked to list by name (the connections map points there for complete
    descriptions), are forms the mind asked for; a call through ``call_tool`` or ``call_mcp_tool`` asks for
    the view its inner arguments name."""
    if name == "enable_tools":
        return (None, None)
    if name == "list_available_tools" and isinstance(tool_args, dict) and str(tool_args.get("namespace") or "").strip():
        return requested_result_view(tool_args) or (None, None)
    if name in GATEWAY_TOOL_NAMES and isinstance(tool_args, dict):
        tool_args = mcp_gateway_arguments(tool_args.get("arguments"))
    return requested_result_view(tool_args)


def _view_chars(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


# Reviewed mutative tools must not end with ambiguous executor timeouts.
REVIEWED_MUTATIVE_TOOLS: frozenset[str] = frozenset({
    "commit_reviewed",
    "vcs_commit_reviewed",
})

# Foreground mutative tools may keep mutating after their soft timeout; the loop
# joins them to terminal completion instead of returning while they still run, so
# a file editor settles before a later call can target the same bytes. Only a
# worker kill (Stop now, the deadline reaper, Panic) ends a hung one.
FOREGROUND_MUTATIVE_TOOLS: frozenset[str] = frozenset({
    "submit_skill_to_hub",
    "write_file", "edit_text", "edit_batch", "apply_patch",
})


# The routing-verb family: each control tool whose call IS an addressing act,
# keyed by the tool the model calls, with the control event types it emits.
# The one owner of that membership: the typed action stamped on task_done reads
# the event side (``control_events._mark_typed_routing_action``), the receipt
# stamp on the live tool-call frames reads the tool side
# (``routing_action_for_tool`` in the tool executor), and the task metrics count
# the calls through the same table. The owner's message carries the routing
# receipt for such a call; the turn's activity block shows the call as a
# receipt row, never as content of its own (owner decision 11.09). The scope
# verb rides the same receipt rail (``ensure_project_scope`` moves THIS task;
# its receipt is the Started annotation and the project pointer).
ROUTING_VERBS: dict[str, frozenset[str]] = {
    "start_task": frozenset({"promote_chat_to_task"}),
    "tell_task": frozenset({"steer_task"}),
    "move_to_project": frozenset({"ensure_project_scope"}),
}


def routing_action_for_tool(name: object) -> str:
    """The addressing action one tool call represents; '' for ordinary work."""
    tool = str(name or "").strip()
    return tool if tool in ROUTING_VERBS else ""


# The verbs that START work or CHANGE the world outside this mind's own memory —
# the exception list a consciousness wake-up at the Observe level does without
# (``ouroboros/consciousness_authority.py``; owner decision В10', PLAN 5.4).
# An exception list, not an allowlist: a new READ tool is available to Observe
# by default (that is the point of the level), and a new mutating verb is added
# HERE, next to the routing family it extends. The registry's own
# ``mutates_worktree`` marker is the second source for the same fact —
# tests/test_consciousness_authority.py pins that every entry carrying it is
# named below, so the table cannot drift away from the catalog. The foreground
# set (``FOREGROUND_MUTATIVE_TOOLS``: publication and the file editors) joins it
# at the authority module.
OBSERVE_WORLD_MUTATION_TOOLS: frozenset[str] = frozenset({
    "pause_task", "resume_task", "continue_task", "set_task_cost_cap",
    "maintain_harness", "free_storage", "propose_payload_release",
    # starting or steering work (tell_task stays: the nanny of a running campaign)
    "start_task", "schedule_subagent", "schedule_followup", "plan_task",
    "move_to_project", "close_project", "manage_project_folder", "delegate_start", "initiate_presence",
    # words or work that leave for my human's linked Ouroboros: a letter, a message, and a letter root's question
    # to its sender (ask_sender: shown to that root alone, its class is still what it does)
    "delegate_to_ouroboros", "message_ouroboros", "ask_sender",
    "cancel_task", "resume_child_task", "override_delegation_constraint", "request_deep_self_review",
    "set_task_retention",
    # writing files, running processes, integrating patches
    "write_file", "edit_text", "apply_patch", "edit_batch",
    "generate_image", "recover_image",
    "generate_video", "recover_video",
    "run_command", "run_script", "start_service", "stop_service", "verify_and_record",
    "skill_exec",  # an enabled skill's script
    # repository refs the catalog marks mutates_worktree
    "vcs_pull_ff", "vcs_restore", "vcs_revert",
    "fetch_pr_ref", "create_integration_branch", "cherry_pick_pr_commits",
    "stage_adaptations", "stage_pr_merge",
    # disposing a captured patch — into a Git root, or LIVE into an installed
    # skill payload; an orphan capture may belong to an unrelated earlier task,
    # so a read-only-children rule alone does not cover this path
    "integrate_delegated_patch", "integrate_subagent_patch",
    # the world beyond the repository: forms, skills, project notes, the owner's interface wording
    # and the update description shown to the owner
    "browser_action", "submit_skill_to_hub", "toggle_skill", "skill_owner_action",
    "skill_install", "skill_update", "skill_sources",
    "journal_write", "workpad_write", "pin_ui_translation", "record_update_description",
    "github_write", "pr_merge",
    "remote_mcp_sign_in",  # stores or revokes the owner's sign-in to a remote MCP server
})


def completion_control_call(name: str) -> bool:
    """Host-owned local completion identity, independent of presentation or success."""
    return name in {"finish_task", "presence_finish"}


def substantive_tool_calls(calls: object) -> list:
    return [call for call in (calls or []) if isinstance(call, dict)
            and not (call.get("completion_control") and not call.get("is_error"))]


# Writes whose successful result is only a receipt of the write: the page, notes, marks and
# addressed messages a finishing response carries with its answer (owner decision 27.10, "answer
# first, then chronicle and forwards"). Any other answer from them, and every other tool, is read
# before a finish; ``update_identity``/``update_world`` stay out: their ok answers can report an
# edit that did not apply.
COMPLETION_RECEIPT_TOOLS = frozenset({
    "chronicle_write", "knowledge_write", "memory_mark", "update_scratchpad", "journal_write",
    "workpad_write", "update_focus", "tree_note", "tell_task", "forward_to_worker",
})


SCHEMA_DISCOVERY_TOOLS = frozenset({"enable_tools", "list_available_tools"})


def completion_observation_calls(calls: object) -> list:
    """Results a finish must observe. Exempt: successful schema bookkeeping, and a receipt
    write that answered exactly ``OK`` (a warning or a partial write is read first)."""
    return [call for call in substantive_tool_calls(calls) if call.get("is_error") or not (
        call.get("tool") in SCHEMA_DISCOVERY_TOOLS
        or (call.get("tool") in COMPLETION_RECEIPT_TOOLS and call.get("tool_result_code") == "OK"))]
