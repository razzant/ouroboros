"""Control tools: restart, timeout settings, scheduling, review, chat history, model switching, interface wording."""

from __future__ import annotations

import json  # noqa: F401
import logging
import os  # noqa: F401
import queue  # noqa: F401
import shutil  # noqa: F401
import threading  # noqa: F401
import time  # noqa: F401
import uuid  # noqa: F401
from hashlib import sha256  # noqa: F401
from pathlib import Path  # noqa: F401
from typing import Any, Callable, Dict, List, Optional  # noqa: F401

from ouroboros.config import (
    EFFORT_SCALE,
    apply_settings_to_env,  # noqa: F401
    get_max_subagent_depth,  # noqa: F401
    load_settings,  # noqa: F401
    save_settings,  # noqa: F401
)
from ouroboros.depth_evidence import parse_task_depth  # noqa: F401
from ouroboros.memory_texts import edit_properties
from ouroboros.headless import prepare_task_drive, task_state_dir  # noqa: F401
from ouroboros.contracts.task_contract import (
    build_task_contract,  # noqa: F401
    effective_acceptance_claims,  # noqa: F401
    normalize_allowed_resources,  # noqa: F401
)
from ouroboros.tools.control_delegation import (
    _move_to_project,
    admitted_depth_cap,  # noqa: F401
    child_budget_for_schedule,  # noqa: F401
    normalize_required_capabilities,  # noqa: F401
    profile_from_task_constraint,  # noqa: F401
    record_depth_limit_refusal,  # noqa: F401
    resolve_cooperative_write_root,  # noqa: F401
    schedule_delegation_refusal,  # noqa: F401
)
from ouroboros.tools.registry import active_repo_dir_for, system_repo_dir_for  # noqa: F401
from ouroboros.outcomes import normalize_outcome_axes  # noqa: F401
from ouroboros.task_results import (
    STATUS_COMPLETED,  # noqa: F401
    STATUS_REJECTED_DUPLICATE,  # noqa: F401
    STATUS_REQUESTED,  # noqa: F401
    validate_task_id,  # noqa: F401
    write_task_result,  # noqa: F401
)
from ouroboros.task_status import load_effective_task_result, wait_for_effective_tasks  # noqa: F401
from ouroboros.subagents import (
    LEGACY_SUBAGENT_FIELDS,  # noqa: F401
    build_subagent_envelope,  # noqa: F401
)
from ouroboros.subagent_runtime import (
    SubagentSelectionError,  # noqa: F401
    effective_runtime_subagent_settings,  # noqa: F401
    select_subagent_snapshot,  # noqa: F401
)
from ouroboros.tool_capabilities import ACTING_SUBAGENT_MODE, LOCAL_READONLY_SUBAGENT_MODE  # noqa: F401
from ouroboros.tools.registry import ToolContext, ToolEntry  # noqa: F401
from ouroboros.utils import append_jsonl, atomic_write_json, truncate_review_artifact, utc_now_iso, run_cmd  # noqa: F401

log = logging.getLogger(__name__)

GIST_RULE = (
    "On a root task or self-started run, `summary` is my gist of the run for my human and my later self, "
    "in my human's language; in a tight window it stands for this work's replies. "
    "Its first sentence says what the run did, found or decided: a clean finish shows it on the card, "
    "room row and portal, and that sentence represents this work in my other conversations. "
    "Further sentences, when the work needs them, keep what a later reader needs without the rows: "
    "numbers, paths, decisions, promises, what remains and whose step it is."
)


# Guards parent-side shared ctx state mutated during (possibly parallel)
# schedule_subagent emission within one tool-call round. Process-local: a parent
# ctx is never shared across processes, so a threading.Lock is sufficient.


# Runtime-INTERNAL scheduling options, deliberately absent from the public schema and
# structurally unreachable from a model tool call: they ride in the POSITIONAL-ONLY `internal`
# mapping, which no keyword argument produced from tool-call JSON can ever bind to. Keeping
# them out of the signature is also what holds the handler inside the <8-parameter contract.
#
# The set is EMPTY as of v6.87.7: its only member, `deadline_at`, became a public parameter
# once the caller judged to be the right one turned out to be the parent LLM itself — it is
# the parent that knows when a child's handoff stops being useful. The seam stays because it
# is closed and cheap, and an unknown key here still fails loudly rather than being ignored.


# A parameter this tool used to publish, mapped to the durable field it wrote.
# Separate from "unsupported" because a caller passing one is not guessing: it read
# a schema that was real, and "unsupported argument" hides that the capability still
# exists and is now derived. The REASON is not restated here — it is
# `LEGACY_SUBAGENT_FIELDS`, the same sentence the dispatch resolution puts on the
# record when it ignores a stored value, so the live refusal and the durable
# disclosure cannot come to disagree about why the field went away.

# D23: accepted only by the real registry invocation path and intentionally absent
# from ``schedule_subagent_properties``.  The handler attribute is consumed by the
# generic registry seam; no tool-name special case or public schema alias exists.


# Registration-race grace for a wait set in which NOTHING was minted (v6.91):
# "not YET registered" is a real state for a child scheduled moments ago, so a
# phantom-only wait still polls — but only for this long, instead of blocking
# the parent for the whole requested window on ids that exist nowhere.


# A cite: my human's exact words, copied from a message of theirs that reached this run. The host verifies only
# provenance (their confirmed account, not forwarded, the bytes inside that message); whether the words ask for
# this work is the citing mind's reading, shown on the card. Cited work is my human's (their allowance, not stopped
# by the consciousness switch); uncited work from a wake is my own.
_OWNER_WORDS_PARAM = (
    "Optional. Copy your human's words verbatim from one message that reached this run, or the complete label they "
    "pressed without adding words. The host verifies the words or press and records which one you cited. A place "
    "message must come directly from their confirmed account. A verified choice starts their work. A missing cite "
    "leaves work from a place turn or wake your own. In Main the work is already your human's.")
_START_TASK_DESCRIPTION = (
    "Start a NEW, separate independent work with its own task id and card. "
    "The work reading the current request already exists and can do that request itself. "
    "move_to_project places THIS work in a room with the same id. "
    "For an EXISTING artifact, ground-truth its existence with one cheap probe "
    "(list_skills/list_files): memory of past work is not evidence it still exists. "
    "Give the separate work a short title and objective. project_name creates a named room; "
    "project_id selects an existing room. workspace_root selects its folder; "
    "workspace='none' opts out of the room's default folder. "
    "A named model is this work's. With model_scope omitted or '' a room this start creates begins on it too, but not as "
    "your human's choice, even when you cite them; 'work' keeps it to this work; 'new_room' says the words you cite are "
    "about that room, which keeps it as their choice. An existing room keeps its own: switch_model(scope='room') "
    "changes it. "
    "From a Presence conversation or work acting for a place, name where each new work belongs with destination; "
    "without one nothing starts. Elsewhere omit it. "
    "Set context_requires_development=true only when the task itself needs the whole development handbook in every "
    "mode, never for its subject; a route too small for it refuses the task. "
    "A durable pending intent is recorded but not yet confirmed; inspect its recorded "
    "outcome before explicitly retrying."
)


_MESSAGE_DESTINATION_DESCRIPTION = (
    "'current' (default): this work's room (routine work updates belong here); a wake or scheduled root already in Main omits destination or "
    "uses 'current', which reaches the owner there. 'main': also interrupts the "
    "owner's Main chat while this work lives in a Project or Presence room — "
    "weigh what waiting would cost them against the live Main room facts. "
    "Correct a statement where you made it. If the owner relies on it beyond that room "
    "and would miss the correction there, reach them promptly in Main. One "
    "message: the Project shows it too, and it is read once; it is not "
    "this task's answer (if it is your latest live message and you finish cleanly with "
    "silent=true, no duplicate Main status card follows). A Presence root reports privately, with host-bound "
    "source attribution, including from Silent places: Main keeps its "
    "address, the Project its work lives in (if any) shows the same row, "
    "and its place never sees it. "
    "Delegated and agent-to-agent work cannot use it."
)


_ROOT_EFFORT_PARAM = {"type": "string", "enum": list(EFFORT_SCALE), "description": (
    "Optional: the reasoning effort the NEW task starts on; applied in Cyber Pro only — otherwise the "
    "task starts at my human's recommended level and the result says so. Omit for that level.")}
_START_CHOICE_PARAMS = {
    "reasoning_effort": _ROOT_EFFORT_PARAM,
    "destination": {"type": "string", "enum": ["place", "owner"], "description": (
        "Presence callers only. 'place': this place's work, which may answer its conversation. 'owner': the owner's own "
        "private work, asked for by their answer to a private question; it runs as ordinary owner work in Main or a "
        "Project chosen here without an automatic place reply; the place can still read and stop it. That root schedules "
        "its own follow-ups.")},
    "owner_quote": {"type": "string", "default": "", "description": (
        "With destination='owner': the held owner_quote_handle of the answer that asks for this work.")},
}


# Too large for the direct-OpenAI custom description bound, this tool goes there as its lead beside the bare
# structure of its schema; tests/test_openai_chat_custom_contract.py holds the lead whole on every actual profile.
# Facts SYSTEM holds in every mode, Nano included, stay there: the depth cap ("Depth bounds how DEEP delegation
# goes") and "Runtime `data/` is never a `write_surface`"; genesis as the deliverable also has its own carriers.
_SCHEDULE_SUBAGENT_DESCRIPTION = (
    "Child: one objective; read the handoff (task_id). Writes own knowledge notes, memory marks, "
    "chronicle drafts; no commits, tool self-grants or identity/scratchpad. "
    # The default child reads; only a write_surface value below makes it acting. Both words stay in this lead,
    # which is all a custom projection without parameter prose shows of that choice.
    "Default native READ-ONLY: repo/data/history, web/browser; no other writes or shell/review/runtime/skills. "
    "workspace_root: existing folder (default yours; omit for genesis). "
    "Owner alone picks computer. input_files: read-only file/git_range. "
    "ACTING write_surface: self_worktree (Git worktree root) isolates eligible files, even uncommitted "
    "(integrate_subagent_patch); "
    "external_workspace shares writes (write_root, else workspace_root, else new Git tree; both set must match); "
    "genesis: own empty durable Git repo. Private harness snapshots: integrate_delegated_patch. "
    "Non-acting sessions keep configured access in private evidence-only copies; access='readonly' forces read-only. "
    # The input choice stays here for the same reason: the ordinary choice first, then the deliberate exception.
    "Omit input_sources: share room context or inherit declared (blind starts only). "
    "Shared session start or Continue can carry eligible linked sources' full words. "
    "knowledge_notes even declared: first session start=whole, API=knowledge_read addresses; reselect; []/omit=none. "
    "Cyber children inherit bounded review/skill/runtime tools. Same-round starts run concurrently. "
    "Either input: cold parallel starts may pay a full prefix write. "
    "Native children message any task in-tree; name interim reports, recipients and when to stop. "
    "Continue: delegate_start(subagent_id=id, continue_from=run_id, prompt=''); work may repeat."
)

_COMPOSED_SUBAGENT_DESCRIPTION = (
    "Schedule an API child or nanny. Required context: a short parent brief. Required memory_view: {} keeps "
    "core and navigation. Send what the child needs to understand the task and make the right decision. Leave "
    "sources whose relevance may emerge later for retrieval; extra reads and rework also cost time and tokens. "
    "Omitted optional blocks are off. knowledge=whole|outline; room_page=whole|reference|off; "
    "world=whole|headings|off. whole|off: story, room_lanes, origin_words, other_conversations, held_notes, "
    "installed_skills, subagents, review_continuity, inherited_attachments, predecessor_notes. "
    "knowledge_notes: whole for exact text, summary for saved authored summaries, reference for API readers, "
    "off to omit named delivery. Held notes and linked rows, skills, attachments and predecessor/review notes "
    "also apply to the bound session leaf. Declared restrictions and explicit inputs still apply. "
    "Native read-only by default. Acting write_surface: self_worktree isolates, external_workspace shares, "
    "genesis creates. Integrate native and session copies with their patch tools. Only the owner picks computer. "
    "Same-round starts run concurrently. Read the task_id handoff."
)


def _schedule_subagent_entry() -> ToolEntry:
    from ouroboros.child_context import enabled

    composed = enabled()
    required = ["subagent_id", "objective", "expected_output"]
    if composed:
        required.extend(("context", "memory_view"))
    return ToolEntry("schedule_subagent", {
        "name": "schedule_subagent",
        "description": _COMPOSED_SUBAGENT_DESCRIPTION if composed else _SCHEDULE_SUBAGENT_DESCRIPTION,
        "parameters": {
            "type": "object",
            # One property mapping owns the schema and the handler's accepted keys.
            "properties": schedule_subagent_properties(),
            "required": required, "additionalProperties": False,
        },
    }, _schedule_task)


def _project_tool_entries() -> List[ToolEntry]:
    """Reversible project decisions and their paginated reader, beside work placement."""
    return [
        ToolEntry("close_project", {
            "name": "close_project",
            "description": "Close a finished project with a note, or reopen it. Closing makes the note the room's last page over its open rows, from what I hold (name what I did not re-read); its room and history stay; a new owner message or task reopens it.",
            "parameters": {"type": "object", "properties": {
                "project_id": {"type": "string"},
                "note": {"type": "string", "description": "Why I close or reopen this project; closing: also the room's page, so what it did, found and left open."},
                "reopen": {"type": "boolean", "default": False},
            }, "required": ["project_id", "note"], "additionalProperties": False},
        }, _close_project, safety_policy="skip"),
        ToolEntry("list_projects", {
            "name": "list_projects",
            "description": (
                "List projects with id, name, last_active_at, closed record and activity — read-only. "
                "Follow the next-page call to enumerate every match. "
                "Use it in a main-chat turn to decide whether a message belongs to an existing "
                "project, then place this work there with move_to_project."
            ),
            "parameters": {"type": "object", "properties": {
                "limit": {"type": "integer", "default": 50, "description": "Max projects to list."},
                "start": {"type": "integer", "minimum": 0, "default": 0, "description": "Offset in the filtered, sorted list; use the returned next-page call."},
                "closed": {"type": "boolean", "description": "False: open projects; true: closed projects; omit for both."},
                "oldest_first": {"type": "boolean", "default": False, "description": "List by last_active_at from oldest to newest."},
            }},
        }, _list_projects),
        ToolEntry("manage_project_folder", {
            "name": "manage_project_folder",
            "description": (
                "Read or repair a Project's working folder, where its new work starts; the owner's Project menu has "
                "the same door (Working folder…). action='view' (default) is read-only: the registered folder, what "
                "one look found (usable; missing; unusable; unset: no choice made, the first started task would "
                "provision one; none: the recorded No folder), the changes that state offers with what each means "
                "for the room's queued work, and expected. A change needs that expected and a reason. 'clear' records "
                "No folder: new work uses its own temporary area and nothing provisions a folder until one is chosen. "
                "'choose' attaches path, an existing folder that outlasts its tasks. Offered only where the room has "
                "no usable default (missing, unusable, unset; choose also over No folder): a folder in place is not "
                "moved here. Nothing is created, copied, restored or deleted. Admitted work keeps the folder it was "
                "admitted with, through Resume and Continue; only work moved into the room that has not restarted "
                "since takes the new default at its next start. The host tells nobody of a change: say what you "
                "changed and why."
            ),
            "parameters": {"type": "object", "properties": {
                "project_id": {"type": "string"},
                "action": {"type": "string", "enum": ["view", "clear", "choose"], "default": "view"},
                "path": {"type": "string", "default": "", "description": "choose: absolute path of an existing folder; never a host working copy, Ouroboros's own repository or data."},
                "expected": {"type": "string", "default": "", "description": "A change: view.expected as last read; a choice that moved since refuses as stale."},
                "reason": {"type": "string", "default": "", "description": "A change: why, kept on its receipt."},
            }, "required": ["project_id"], "additionalProperties": False},
        }, _manage_project_folder, safety_policy="skip"),  # view reads; changes: safety.CHECKED_ACTIONS
    ]


def _sibling_tool_entries() -> List[ToolEntry]:
    """The control tools homed in sibling modules: harness maintenance, the mind's Storage -> Free, the
    mind's lifecycle choices, UI translation and update descriptions."""
    from ouroboros.tools.control_maintenance import maintenance_tool_entries
    from ouroboros.tools.control_mind import mind_tool_entries
    from ouroboros.tools.control_storage import storage_tool_entries
    from ouroboros.tools.control_ui_translation import ui_translation_tool_entries
    from ouroboros.tools.control_update_description import update_description_tool_entries

    return [*maintenance_tool_entries(), *storage_tool_entries(), *mind_tool_entries(), *ui_translation_tool_entries(),
            *update_description_tool_entries()]


_UPDATE_IDENTITY_DESCRIPTION = (
    "Revise my identity manifest, who I am and who I want to become, after substantive reflection: one "
    "file in every room; never write memory/identity.md through file tools. Change parts with "
    "mode='edit': edits=[{old_str, new_str}, ...] (or one old_str with content), each old_str exact text "
    "found once in the revision I read, all applied or none, an empty new_str deleting; mode='overwrite' "
    "(default) replaces the whole text with content; mode='revert' puts back version=<revision> exactly. "
    "expected_revision (the revision under my resident identity) is required; a stale one writes nothing "
    "and returns what changed since. The result is never empty; reason is kept in history, not in the "
    "text. The receipt names the version replaced, who wrote it and what left, with the calls that read "
    "it (memory_read(source='identity', version=...)) and put it back."
)
_UPDATE_WORLD_DESCRIPTION = (
    "Update my map of my world (memory/WORLD.md): what lives in my environment (agents, services, "
    "hosts, devices), how I reach each, what worked, what is held or refused; compact, detail in "
    "knowledge; one file in every room and drive, never written through write_file/edit_text. Change "
    "parts with mode='edit': edits=[{old_str, new_str}, ...] (or one old_str with content), each old_str "
    "exact text found once in the revision I read, all or none; mode='overwrite' (default) replaces the "
    "whole map with content; mode='revert' puts back version=<revision>. The measured block (system, "
    "roots, tools found at startup) is the host's: an overwrite keeps or restores it, an edit must leave "
    "it byte for byte and add no marker line, a revert takes that version's own part with the current "
    "block (a new revision when the block changed since). expected_revision (the revision under my "
    "resident map) is required; a stale one writes nothing and returns what changed since. The result "
    "is never empty; reason is kept in history. The receipt names what it replaced and the calls that "
    "read it (memory_read(source='world', version=...)) and put it back."
)


def _finish_task_entry() -> ToolEntry:
    return ToolEntry("finish_task", {"name": "finish_task",
        "description": GIST_RULE + "\n\n" + "Select the complete answer after considering the work. Use finish when nothing of this work is left for you. If you end while a step of it is still yours (a deadline, a budget or a round limit can end a turn first), use stop, with a rationale naming what remains and why you end. "
            "A full window is not such a limit: after a real size refusal the host can renew this same task's view from its exact record, keeping its custody and budget; an irreducible or non-shrinking view, or an excess a directly required handbook alone causes, can still refuse. "
            "A root's stop records unfinished work for explicit Continue under the same limits (a reached deadline or money limit refuses it): your human's Continue or a later focus's continue_task starts a new root that reads this one, with a root's work room, also when this is a chat turn; continue_in_background keeps this same turn and its work room. Continue does not reopen an ordinary finish or a final reply without this tool, even when its text calls it partial. "
            "Ending closes this task's browser, task-session connections and services not kept alive, and any link they serve; when your work can go on only after your human's act or choice, a live root asks with escalate (wait_for_answer=true) before ending. "
            "Select exactly one of answer or a host-offered answer_sha256. Successful page, note, mark and addressed-message writes may ride with the finish; read other results first. Where this finish owes no one words (a wake, a schedule-born root without a place, a turn answering its place or a program's note, a letter's own root, a root whose live message already answered its human), silent=true sends no message (any answer stays your internal note). No answer is needed; a host notice may still be owed. Silence is refused while your human awaits a reply and changes no result, review or control.",
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string", "enum": ["finish", "stop"]}, "answer": {"type": "string", "description": "Complete answer with corrections; a child reports to its parent, a root replies in its owner chat or Presence conversation, as context names. [words](row:…) by memory_read's address: the app opens that row, Telegram shows words."},
            "answer_sha256": {"type": "string", "description": "Exact offered retained or whole held response hash."},
            "rationale": {"type": "string", "description": "For stop, what remains unfinished, whose step it is and why you end now; for a finish with pending_review=finish (required there) or over reviewers' findings, why you accept it now. The owner reads it on the task row."}, "acceptance_subject": {"type": "object", "properties": {"owner_source_sha256": {"type": "string"},
                "effective_criteria": {"type": "string"}, "material_tool_indices": {"type": "array", "items": {"type": "integer"}},
            }, "required": ["owner_source_sha256"]},
            "pending_review": {"type": "string", "enum": ["wait", "finish"], "description": "For a finish while your result's review still runs: wait (the default) for its verdict, or, where offered, finish now with a rationale saying why; the result then shows Done with warnings and the reviewers' late verdict is kept for you. A stop waits for nothing and this has no effect on it: to wait for a review of yours that still runs, do not end; collect it with its review_reference, a $0 call that waits for seats still running in this process; after a restart it returns what is recorded, possibly still pending."},
            "swarm_comparison": {"type": "string", "description": "Optional solo-versus-swarm comparison in your own words, attributed to you separately from measured tree facts."},
            "silent": {"type": "boolean", "default": False, "description": "Finish without a message where allowed above and no human reply is owed; any answer stays internal (wake_silent)."},
            "summary": {"type": "string", "default": "", "description": "The gist, as this tool's description says; a held cause takes precedence. An unnamed self-started run, including a schedule-born root without a Presence binding, may take its first sentence as its title; an authored title and an ordinary task's name stay. It also appears in the schedule's last-run line or Consciousness row; the next scheduled run or wake reads it, and my other foci read it beside this room until a page seals its rows. Your full answer stays as written. A child's sentence is dropped and named in its result (ignored: summary)."},
            "about_work": {"type": "string", "description": "For a final confirming handoff to a task this owner turn successfully started or told, select its exact id so a Reply addresses it. Omit for prose not about that handoff."},
            "fold_read": {"type": "boolean", "default": False, "description": "With summary, when this run read words here and owes nothing: my other conversations read the words this run was shown whole here as this gist with their address, until a page seals them. My human's words stay whole; nothing is sealed."},
        }, "required": ["action"]}}, _finish_task)


def get_tools() -> List[ToolEntry]:
    from ouroboros.native_task_wait import SLEEP_PARAMS
    from ouroboros.route_inspection import inspect_route_tool
    from ouroboros.subagent_inspection import inspect_subagent_tool

    return [
        *_sibling_tool_entries(),
        ToolEntry("inspect_route", {
            "name": "inspect_route",
            "description": (
                "Inspect any model route (current acting route by default, or named route, role, or configured subagent_id): "
                "active serving controls & floors, dated OpenRouter endpoint catalog (prices, cache discount, quantization, "
                "uptime, latency, throughput, context/output limits), bounded empirical usage.sqlite history (per-upstream cost, "
                "effective $/M, cache hit %, cache-base provenance (previous answer's upstream), p50/p90 latency/TTFT, "
                "accepted/failed/unresolved calls), cold/warm counterfactual cost, "
                "and passive subscription quota/computer facts for Claudexor subagents. Zero OpenRouter HTTP calls on non-OpenRouter lanes."
            ),
            "parameters": {"type": "object", "properties": {
                "route": {"type": "string", "description": "Exact model route (e.g. openrouter::z-ai/glm-5.3). Omit to inspect current acting route."},
                "subagent_id": {"type": "string", "description": "Configured actor id or handle from Available subagents."},
                "role": {"type": "string", "enum": ["main", "light", "consciousness"], "description": "Configured role slot to inspect."},
                "period": {"type": "string", "enum": ["24h", "7d", "30d"], "default": "24h", "description": "Empirical history window."},
                "request_kind": {"type": "string", "enum": ["text", "image"], "default": "text"},
                "refresh_catalog": {"type": "boolean", "default": False, "description": "Force live OpenRouter /endpoints refresh (no-op on other lanes)."},
                "sample_prompt_tokens": {"type": "integer", "default": 200000, "description": "Prompt size for conditional cold/warm cost math."},
                "sample_output_tokens": {"type": "integer", "default": 4000, "description": "Output size for conditional cold/warm cost math."},
                "sample_cache_hit_rate": {"type": "number", "default": 0.9, "description": "Cache hit rate (0..1) for conditional warm cost math."},
            }, "required": [], "additionalProperties": False},
        }, inspect_route_tool, safety_policy="skip"),
        ToolEntry("inspect_subagent", {
            "name": "inspect_subagent",
            "description": "Compatibility alias for inspect_route on a configured actor: exact route, model, account pin and access, with dated passive engine quota/resource facts.",
            "parameters": {"type": "object", "properties": {
                "subagent_id": {"type": "string", "description": "Exact configured actor id or handle."},
                "request_kind": {"type": "string", "enum": ["text", "image"], "default": "text"},
            }, "required": ["subagent_id"], "additionalProperties": False},
        }, inspect_subagent_tool, alias_for="inspect_route"),
        _finish_task_entry(),
        ToolEntry("set_tool_timeout", {
            "name": "set_tool_timeout",
            "description": (
                "Set the saved global tool-call timeout immediately. Tool minimums still apply; use a call's "
                'timeout_sec for a single long command.'
            ),
            "parameters": {"type": "object", "properties": {
                "seconds": {"type": "integer", "description": "New timeout in seconds (>= 1)"},
            }, "required": ["seconds"]},
        }, _set_tool_timeout),
        *self_change_tool_entries(),
        ToolEntry("promote_to_stable", {
            "name": "promote_to_stable",
            "description": (
                'Ask the supervisor to advance ouroboros-stable to ouroboros and push it. Evolution promotes its exact '
                'reviewed commit. Returns before completion; the owner receives the outcome.'
            ),
            "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]},
        }, _promote_to_stable),
        ToolEntry("start_task", {
            "name": "start_task",
            "description": _START_TASK_DESCRIPTION,
            "parameters": {
                "type": "object",
                "properties": {
                    "objective": {"type": "string", "description": "What the task must accomplish."},
                    "title": {"type": "string", "description": "Short task name the owner sees on its card and on the Main receipt, <=80 chars; also the Project name if the owner converts the task. The objective is not shown in its place."},
                    "project_name": {"type": "string", "description": "Display name of a NEW Project for the NEW task; its filesystem id is derived. Use move_to_project to move THIS task instead.", "default": ""},
                    "expected_output": {"type": "string", "description": "What done looks like.", "default": ""},
                    "project_id": {"type": "string", "description": "Optional EXISTING project scope (filesystem-clean id).", "default": ""},
                    "workspace_root": {"type": "string", "description": "Absolute ordinary folder or Git worktree root outside Ouroboros repo/data, validated at admission. File/process work supports ordinary folders; Git operations need a worktree. Omit for the Project's registered working_dir or, in Main, Ouroboros's own repo.", "default": ""},
                    "workspace": {"type": "string", "description": "'none' opts out of the Project's default folder; empty otherwise.", "default": ""},
                    "context_requires_self_body_docs": {"type": "boolean", "description": "True for work on Ouroboros code, UI design, mockups, or host-styled widgets, including copies elsewhere or projects in another folder: this task gets the design bible of docs/DESIGN.md from any folder, in every mode while it fits. It preloads no manual: read the chapters the body map names for what you touch, or set context_requires_development.", "default": False},
                    "context_requires_development": {"type": "boolean", "description": "true: all of docs/DEVELOPMENT.md in every mode; false: read on demand from the body map's addresses."},
                    "review_answer": {"type": "boolean", "default": False, "description": "true when your human asks that this work's answer itself be checked: under task review Required the host reviews its whole final answer before delivery even when no file was made."},
                    "source": {"type": "string", "description": "Attach an existing folder or clone a git URL (https://... or git@host:path) server-side into the projects root; private auth failures are typed auth_required. Registers the folder with provenance + trusted_at as the Project/task workspace. Use for work on a supplied repo/folder.", "default": ""},
                    **_START_CHOICE_PARAMS,
                    "model": {"type": "string", "description": "Model for this new work. Cite your human's words or their pressed choice in owner_words: it is then their choice for the work. An uncited choice is your own only in Cyber Pro; an owner choice still binds. Empty: the room's model; a new room begins on the one new work in the Main chat gets.", "default": ""},
                    # No enum: '' is as good as none here, and Gemini refuses a whole catalogue over an empty enum member.
                    "model_scope": {"type": "string", "default": "", "description": (
                        "With model: '' (default), 'work' or 'new_room', as this tool's description says. Where you may not set a "
                        "room's model, each keeps it to this work.")},
                    "model_as_typed": {"type": "boolean", "default": False, "description": "Use the exact typed id despite similar catalog suggestions. The route is unverified; this confirms your choice, not availability."},
                    "owner_words": {"type": "string", "description": _OWNER_WORDS_PARAM, "default": ""},
                    "owner_source": {"type": "string", "default": "", "description": (
                        "A held owner_quote_handle: which of your human's messages the new work answers (its Reply, files and source); "
                        "empty keeps the message this run answers, with its files. A held message's files never refuse the start; "
                        "a turn's own fresh files stage what they can and refuse it only if none can; others' stay named, not given. "
                        "Only a root your human started.")},
                    "mine": {"type": "boolean", "description": "true: your own work, not your human's: consciousness switch, allowance and task cap apply."},
                },
                "required": ["objective", "title"],
            },
        }, _start_task),
        ToolEntry("move_to_project", {
            "name": "move_to_project",
            "description": (
                "Place this work in a named Project room, keeping its task id and card. "
                "Use it when the current request belongs in a project; only this work moves. "
                "Its journal, knowledge tools and progress routing use the room immediately. "
                "The current execution keeps its folder and writer lease until readmission "
                "at the next execution boundary; knowledge is not automatically reloaded. "
                "The result reports the recorded durable binding, refusal or unconfirmed outcome. "
                "A task already bound to a room stays there; a requested name renames that room. "
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "project_name": {"type": "string", "description": "Display name for a NEW project (a filesystem id is derived from it). Honor the owner's stated name.", "default": ""},
                    "project_id": {"type": "string", "description": "Optional EXISTING project id (filesystem-clean) to attach to instead of creating one.", "default": ""},
                },
                "required": [],
            },
        }, _move_to_project),
        *_project_tool_entries(),
        ToolEntry("tell_task", {
            "name": "tell_task",
            "description": "Send a note to another work, with optional exact owner quotes selected from "
                           "your held owner_quote_handles. The note is yours; quoted words remain the owner's. "
                           "The work reads it at its next checkpoint. Paused work keeps the mail without resuming. "
                           "The owner sees it in that work's room as a note card: your summary first, the note on request. "
                           "Use forward_to_worker for messages inside your task tree. "
                           "Presence can address work of its own binding only.",
            "parameters": {"type": "object", "properties": {
                "task_id": {"type": "string", "description": "Work to receive the message."},
                "note": {"type": "string", "default": "", "description": "Your own words and context."},
                "summary": {"type": "string", "default": "",
                            "description": "One plain sentence for the owner, in the owner's language: what this note tells that work."},
                "quote": {"type": "array", "items": {"type": "string"}, "default": [],
                          "description": "Owner row addresses held by this turn; exact words and attachments travel together."},
                "arrival": {"type": ["boolean", "string"], "default": False,
                            "description": "Place focus only: forward the exact message as it arrived (your human's own words stay theirs, any other is context). true selects the opening "
                                           "message; a string, a later source_event_id delivered here from this conversation. One receiving work. "
                                           "Not with quote; note stays your own, separately."},
            }, "required": ["task_id"]},
        }, _tell_task),
        _schedule_subagent_entry(),
        # cancel_task + peek_task + discard_child_result are registered by ouroboros/tools/join_ledger.py.
        ToolEntry("request_deep_self_review", {
            "name": "request_deep_self_review",
            "description": "Request a deep self-review of the entire Ouroboros project against the Constitution: review_change(subject=system, surface=system) with one seat — the enabled catalog row you name in `reviewer` (review pool member or not), else the Main model. An API row runs a bounded read-only inspection episode, an agent-session row uses its configured access (writable sessions run in a private checking copy and retain evidence without applying changes); both receive the core memory whitelist inline byte-exact (memory is never receipt-checked). The report goes to chat and memory/deep_review.md, with the surface=system review record linked.",
            "parameters": {"type": "object", "properties": {
                "reason": {"type": "string", "description": "Why you want a review (context for the reviewer)"},
                "reviewer": {"type": "string", "description": "One enabled catalog row by id or handle; empty = the Main model"},
            }, "required": ["reason"]},
        }, _request_deep_self_review),
        ToolEntry("chat_history", CHAT_HISTORY_SCHEMA, _chat_history),
        ToolEntry("update_scratchpad", {
            "name": "update_scratchpad",
            "description": "Write working memory (scratchpad): append a timestamped block, or with replaces fold the named blocks (the sha256 after each heading; an "
                           "earlier fold too) into one text you accept, placed where the oldest was. Originals are journaled first, unnamed blocks stay, a stale or "
                           "ambiguous selection changes nothing; nothing leaves by count, size or age. Write what you carry now, in any form: intentions, concerns, "
                           "questions, debts, waits, decisions that coordinate work, and why you would return; several can stand side by side. Another work's status "
                           "stands in its own facts: repeat it only where it changes what you intend. Persists across sessions; integrating foci read it whole when "
                           "their context is built, delegated children do not; a write does not reach a work already running. Project "
                           "rooms included: one working memory in every room.",
            "parameters": {"type": "object", "properties": {
                "content": {"type": "string", "description": "The new block, or the accepted text of a fold"},
                "replaces": {"type": "array", "items": {"type": "string"}, "description": "Fold: sha256 of each "
                             "active block this text replaces (a byte-identical block once per copy); omit to append"},
                "draft_source": {"type": "string", "description": "Source of a helper draft you accept (its task id)"},
            }, "required": ["content"]},
        }, _update_scratchpad),
        ToolEntry("send_user_message", {
            "name": "send_user_message",
            "description": "Reach the owner for an expected opening, a welcome idea, a non-blocking question or invitation to collaborate, "
                           "or news they need before your next contact. Progress goes on update_focus. For decisions use escalate: "
                           "its card lists options, stays pending and brings the answer here. Default: this work's room. Use one final "
                           "if it reaches the requested audience. Direct dialogue begun in a Project stays there. Main's completion card "
                           "can carry eligible pooled or transferred roots' answers; its status text cannot. After a live message answers "
                           "your human, the finish may be silent. For Presence the room is local. A connector reaches the place conversation; "
                           "a final goes there only when context says so.",
            "parameters": {"type": "object", "properties": {
                "text": {"type": "string", "description": "Message text"},
                "reason": {"type": "string", "description": "Why you're reaching out (logged, not sent)"},
                "request_id": {"type": "string", "description": "Presence Main contact retry key (at most 128 characters). Reuse the same key and words after uncertain delivery; a new key permits a distinct identical report. Omitted: identical words from this work rejoin."},
                "about_work": {"type": "string", "description": "For a handoff acknowledgment in an owner conversation: exact task this turn confirmed starting or telling. Reply to this message addresses that work, not the speaker. Omit for unrelated prose."},
                "reply_to_relay": {"type": "string", "description": "Reply to a drained relay in its source room; this work's Project shows the same answer. Empty selects the single open relay; omit for an ordinary room message."},
                "destination": {"type": "string", "enum": ["current", "main"], "default": "current",
                                "description": _MESSAGE_DESTINATION_DESCRIPTION},
            }, "required": ["text"]},
        }, _send_user_message),
        ToolEntry("update_identity", {
            "name": "update_identity",
            "description": _UPDATE_IDENTITY_DESCRIPTION,
            "parameters": {"type": "object", "properties": edit_properties(
                "identity", "The current revision (under the resident identity, or a receipt's or refusal's)."),
                "required": []},
        }, _update_identity),
        ToolEntry("update_world", {
            "name": "update_world",
            "description": _UPDATE_WORLD_DESCRIPTION,
            "parameters": {"type": "object", "properties": edit_properties(
                "map", "The current revision (under the resident map, or a receipt's or refusal's)."),
                "required": []},
        }, _update_world),
        ToolEntry("toggle_evolution", {
            "name": "toggle_evolution",
            "description": "Enable or disable evolution mode. When enabled, Ouroboros runs continuous self-improvement cycles. Enabling requires runtime_mode 'advanced', 'pro', or 'cyber_pro'; it is refused in 'light' mode.",
            "parameters": {"type": "object", "properties": {
                "enabled": {"type": "boolean", "description": "true to enable, false to disable"},
                "objective": {"type": "string", "default": "", "description": "Optional Evolution Campaign objective when enabling."},
            }, "required": ["enabled"]},
        }, _toggle_evolution),
        ToolEntry("toggle_consciousness", {
            "name": "toggle_consciousness",
            "description": ("Control background consciousness: 'start' or 'stop' (the owner is told; a start does "
                            "not lift a stop the owner or Panic placed), or 'status' (answered to you only: the "
                            "persisted state with its source, never posted to the owner's chat)."),
            "parameters": {"type": "object", "properties": {
                "action": {"type": "string", "enum": ["start", "stop", "status"], "description": "Action to perform"},
            }, "required": ["action"]},
        }, _toggle_consciousness),
        ToolEntry("set_next_wakeup", {
            "name": "set_next_wakeup", "description": (
                "Choose the next consciousness wake-up: seconds, how long after a wake-up ends the next one starts, "
                "and/or at, a named time; the earlier wins, clamped into the owner's OUROBOROS_BG_WAKEUP_MIN/MAX. A "
                "wake-up calling this sets its own next one; one already pending keeps its time; with consciousness "
                "off it is stored for later. A failed wake-up doubles the interval (up to MAX), a skipped one retries "
                "after MIN (an exhausted allowance waits for its reset or a changed daily limit), and none starts "
                "sooner than MIN after the last wake-up, boot or skip. Events never bring a wake-up forward."),
            "parameters": {"type": "object", "properties": {
                "seconds": {"type": "integer", "description": "Seconds from the end of a wake-up to the next one (the interval)"},
                "at": {"type": "string", "description": (
                    "A named time: ISO 8601 with an explicit UTC offset or Z, e.g. 2026-11-21T09:00:00+03:00; a time "
                    "without an offset, or not in the future, is refused, and so is one at or before a wake-up already "
                    "appointed (that one keeps its time). It stands until a wake-up appointed after it was stored ends "
                    "at or after it, so a time beyond MAX is reached through intermediate wake-ups and one a wake-up "
                    "outlives adds none; seconds leaves it standing, a later at replaces it.")},
            }, "required": []},
        }, _set_next_wakeup),
        ToolEntry("switch_model", {
            "name": "switch_model",
            "description": (
                'Switch model or reasoning effort on the next round. No arguments lists available models. After a host '
                "fallback, primary='return' or 'wait' returns to this turn's primary route. "
                "A model beyond Main and Light needs your human's cited words or pressed choice (owner_words, scope)."
            ),
            "parameters": {"type": "object", "properties": {
                "model": {"type": "string", "description": "Exact model route. Cited work/Main choices require it; cited scope room or new accepts empty or main to follow Main. An uncited empty work switch keeps its acting route."},
                "model_as_typed": {"type": "boolean", "default": False, "description": "With owner_words, use the exact typed id despite similar catalog suggestions. It remains unverified; this grants no additional model authority."},
                "owner_words": {"type": "string", "description": "Copy your human's words verbatim or the complete label they pressed. The host verifies the cited source."},
                "scope": {"type": "string", "enum": ["work", "room", "new", "main"], "default": "work",
                          "description": "With owner_words: work sets this work's primary; room saves its room's model; new saves the model new work starts on in Main, which new rooms start on; main changes Main itself, the role. Without a cite, work keeps the existing Main/Light acting switch; in Cyber Pro use the settings writer for your own room or Main changes."},
                "project_id": {"type": "string", "description": "For scope room: existing room id; omitted uses this work's room."},
                "effort": {"type": "string", "enum": list(EFFORT_SCALE),
                           "description": "Reasoning effort for the next round, inside my human's effort range. Main keeps its level outside Cyber Pro (delegate deeper thinking: schedule_subagent(effort=…)); a child, an evolution task or a wake moves inside the range; a pinned or model-named focus keeps its level. Leave empty to keep current."},
                "primary": {"type": "string", "enum": ["return", "wait"],
                            "description": ("Omit to keep the current route. Return to this turn's primary route: its model, role and account policy "
                                            "(Auto stays Auto) plus the owner's wait-card choice; effort stays. 'return': "
                                            "if the primary refuses, configured routes are tried again. 'wait': if it "
                                            "refuses or is unreachable, wait for it where this turn may wait instead of "
                                            "paid alternatives; after its content filter's stop nothing is there to wait for, "
                                            "so this run ends as interrupted, without them. The next real request tests it; no timer or probe does. "
                                            "Not with model.")},
                "route_options": {"type": "object", "description": "OpenRouter provider routing object (only/ignore/order/sort/quantizations/max_price/preferred_*/allow_fallbacks/zdr/data_collection); {} clears caller's layer. Inspect options via inspect_route."},
                "route_scope": {"type": "string", "enum": ["work", "standing"], "default": "work",
                                "description": "With route_options: work applies to this task only; standing saves per-route preference for all calls on that route (integrating foci / Full Consciousness)."},
                "route": {"type": "string", "description": "With route_options and route_scope='standing': target exact route (e.g. openrouter::z-ai/glm-5.3) without switching this work's acting model."},
                "why": {"type": "string", "description": "Brief rationale recorded alongside a standing route_options preference."},
            }, "required": []},
        }, _switch_model),
        get_task_result_entry(),
        ToolEntry("wait_task", {
            "name": "wait_task",
            "description": "Wait for ONE subtask to reach a terminal status and return its effective result: the full single-child handoff once it settled (or when your known_result_sha256 no longer matches); a return BEFORE it settled carries the compact wait_tasks projection plus delegated_runs (its open delegated runs: the observation the host records when a run's state or the engine's answer changes, dated by when that began, never per read, so no date proves a recent read; no liveness verdict). May return EARLY (before terminal) if the child raises a tree_note blocker/question/interface_contract/review_requested/delegation_constraint beacon — the result then carries a [CHILD_BEACONS] block so you can steer, review, or override it. Unread mailbox messages return early for the ordinary loop to deliver and acknowledge; host-marked context-only place arrivals stay unread until a genuine wake. The child keeps running. Held by a stop or a lasting Project hold, a child unseen by you returns once with [HELD_DEPENDENCY] (its current_stop or project_admission_hold, door if yours); waiting again keeps waiting. Omitting sleep_mode sleeps even with timeout_sec (the wake time); saved state/obligations release your process unless live custody keeps it warm, named in the receipt. The result reaches your first request after wake. Explicit in_slot keeps the process and same-call result while yielding acting capacity; warm/cold choose the sleep mode. With SEVERAL children in flight, prefer wait_tasks(any_terminal) to absorb whichever finishes first rather than blocking on one id at a time.",
            "parameters": {"type": "object", "required": ["task_id"], "properties": {
                "task_id": {"type": "string", "description": "Task ID to check"},
                "view": {"type": "string", "enum": ["answer", "summary", "evidence", "full"], "description": "Settled result view; omitted/full preserves the existing handoff. Early returns remain compact wait observations, not a result or full read."},
                "known_result_sha256": {"type": "string", "description": "Prior child_result_sha256 in every view; current facts still refresh. This does not change when the wait ends."},
                "timeout_sec": {"type": "integer", "description":
                                "With no sleep_mode: the sleep's wake time, in seconds. With sleep_mode=in_slot: maximum seconds to wait (default 180); a larger value is clamped to "
                                f"{_WAIT_TASK_CLAMP_SEC}, and a deadline narrows it (named in the result). Size the window to the child's expected life."},
                **SLEEP_PARAMS,
            }},
        }, _wait_for_task, timeout_sec=7200),
        ToolEntry("wait_tasks", {
            "name": "wait_tasks",
            "description": "Wait for MULTIPLE subtasks at once: the right tool to ABSORB a batch of independent children you scheduled in one burst. With mode=any_terminal it returns as soon as the FIRST child finishes (handle it, then call again for the rest) instead of blocking serially. Each child gets a compact structural projection, its cost as accounted_upper_bound_usd with cost_final; the full per-child envelope stays in the task store (child_result_sha256 pins the exact result you saw; get_task_result returns the full result text plus trace/outcome summaries). The wait may early_return (before all terminal) on a child tree_note blocker/question/interface_contract/review_requested/delegation_constraint beacon so you can steer, review, or override mid-flight, or on unread mailbox messages (reason=owner_mailbox_pending); host-marked context-only place arrivals stay unread until a genuine wake. The ordinary loop handles delivery and acknowledgement. Held by a stop or a lasting Project hold, a child unseen by you returns once (reason=dependency_held); waiting again keeps waiting. An id no surface of this tree ever minted (no task result, queue row or tree-ledger row) is flagged unknown_task_id ('not yet registered or never scheduled'), with unknown_task_ids and a compact children_roster of your ACTUAL direct children so you can repair the wait set instead of re-polling phantoms. Omitting sleep_mode sleeps even with timeout_sec (the wake time); unminted ids are then refused. Saved state/obligations release your process unless named live custody keeps it warm; the result reaches your first request after wake. Explicit in_slot keeps the process and same-call result while yielding acting capacity; warm/cold choose the sleep mode.",
            "parameters": {"type": "object", "required": ["task_ids"], "properties": {
                "task_ids": {"type": "array", "items": {"type": "string"}, "description": "Task IDs returned by schedule_subagent."},
                "known_result_sha256_by_task": {"type": "object", "additionalProperties": {"type": "string"}, "description": "Optional task_id to previously obtained child_result_sha256 map. Matching children omit only result/trace and return result_unchanged plus a full-read reference. Missing or different hashes return the usual complete body/trace. Current status/cost/outcome/capability facts remain; wait timing is unchanged."},
                "timeout_sec": {"type": "integer", "description":
                                "With no sleep_mode: the sleep's wake time, in seconds. With sleep_mode=in_slot: maximum seconds to wait (default 600); a larger value is clamped to "
                                f"{_WAIT_TASKS_CLAMP_SEC}. Size the window to the children's expected life; "
                                "an expired wait returns the still-live ids and this ceiling; a deadline narrows it (window_bound)."},
                "mode": {"type": "string", "enum": ["all_terminal", "any_terminal"], "default": "all_terminal"},
                "view": {"type": "string", "enum": ["answer", "summary", "evidence", "full"], "description": "Optional: each settled child in this get_task_result view instead of the compact projection; unsettled children stay compact. Omitted keeps the compact batch."},
                **SLEEP_PARAMS,
            }},
        }, _wait_for_tasks, timeout_sec=_WAIT_TASKS_CLAMP_SEC + NESTED_SETTLEMENT_MARGIN_SEC),
        await_messages_entry(),
    ]


# v7next F1 (D08): moved spans live in their owner leaves; re-exported here
# so this facade stays the single import surface for callers and tests.
from ouroboros.tools.control_events import (  # noqa: E402, F401 -- intentional public re-exports
    _PROMOTE_CONFIRM_POLL_SEC,
    _PROMOTE_CONFIRM_TIMEOUT_SEC,
    _SCHEDULE_EMIT_LOCK,
    _emit_and_wait_for_routing,
    _emit_control_event,
    _promotion_pool_disabled_from_snapshot,
    _routing_status_root,
    _wait_for_promotion_admission,
    _wait_for_routing_annotation,
)
from ouroboros.tools.control_routing import (  # noqa: E402, F401 -- intentional public re-exports
    _attach_client_surface,
    _attach_origin_from_metadata,
    _finish_swarm_handoff,
    _close_project,
    _list_projects,
    _manage_project_folder,
    _start_task,
)
from ouroboros.tools.control_runtime import (  # noqa: E402, F401 -- intentional public re-exports
    CHAT_HISTORY_SCHEMA,
    _chat_history,
    _evolution_restart_block_reason,
    _prepare_self_change,
    _promote_to_stable,
    self_change_tool_entries,
    _request_deep_self_review,
    _request_restart,
    _finish_task,
    _send_user_message,
    _set_next_wakeup,
    _set_tool_timeout,
    _switch_model,
    _toggle_consciousness,
    _toggle_evolution,
    _update_identity,
    _update_scratchpad,
    _update_world,
)


# v7next F2 (D07): moved spans live in their owner leaves; re-exported here
# so this facade stays the single import surface for callers and tests.
from ouroboros.tools.control_subagent_spec import (  # noqa: E402, F401 -- intentional public re-exports
    VALID_SUBTASK_MEMORY_MODES,
    _INTERNAL_SCHEDULE_OPTIONS,
    _validated_schedule_fields,
    requested_child_effort,
    schedule_subagent_param_names,
    schedule_subagent_properties,
)
from ouroboros.tools.control_scheduling import (  # noqa: E402, F401 -- intentional public re-exports
    HIDDEN_LEGACY_SCHEDULE_PARAMS,
    _build_acting_constraint,
    _build_child_subagent_contract,
    _capability_mismatch_message,
    _context_task_depth,
    _earliest_deadline_at,
    _emit_swarm_fanout,
    _finalize_schedule_emission,
    _inherited_workspace_from_active_repo,
    _materialize_child_attachment_manifest,
    _populate_subagent_event_extras,
    _prepare_child_drive,
    _record_scheduled_subagent,
    _resolve_executor_ref,
    _schedule_task,
    _select_subagent_constraint,
    maybe_emit_delegated_run_fanout,
)
from ouroboros.tools.control_task_results import (  # noqa: E402, F401 -- intentional public re-exports
    NESTED_SETTLEMENT_MARGIN_SEC,
    _UNMINTED_WAIT_GRACE_SEC,
    _WAIT_TASK_CLAMP_SEC,
    _WAIT_TASKS_CLAMP_SEC,
    _await_messages,
    _children_roster_projection,
    await_messages_entry,
    get_task_result_entry,
    _count_live_sibling_children,
    _get_task_result,
    _subtask_outcome_summary,
    _unminted_wait_ids,
    _wait_attention_poll,
    _wait_for_task,
    _wait_for_tasks,
    disclosable_capability_delta,
)

# The D23 hidden-params handler attribute is stamped AFTER the re-exports bind
# _schedule_task and HIDDEN_LEGACY_SCHEDULE_PARAMS above (the moved spans own
# the definitions; the attribute consumer reads it off the registered handler).
setattr(_schedule_task, "_hidden_legacy_params", HIDDEN_LEGACY_SCHEDULE_PARAMS)

from ouroboros.tools.control_relay import _tell_task
