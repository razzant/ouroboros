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
    "Optional: verbatim human words from a message that reached this run, or the complete label of a button they press. "
    "Host verifies provenance (direct confirmed account in a place). Verified cite marks work as your human's; "
    "omitted in a place/wake leaves it yours. Main work is already your human's.")
_START_TASK_DESCRIPTION = (
    "Start separate independent work with its own task id, card, short title and objective (use move_to_project to place this work). "
    "For an existing artifact, ground-truth its existence with one cheap probe (list_skills/list_files); memory of past work is not evidence it still exists. "
    "project_name creates a named room; project_id selects an existing room; workspace_root selects its folder; workspace='none' opts out. "
    "A named model is this work's. With model_scope omitted or '' a room this start creates begins on it too, but not as your human's choice, even when you cite them; "
    "'work' keeps it to this work; 'new_room' says the words you cite are about that room, which keeps it as their choice. "
    "An existing room keeps its own: switch_model(scope='room') changes it. "
    "From a Presence conversation or work acting for a place, name where each new work belongs with destination; without one nothing starts. Elsewhere omit it. "
    "Set context_requires_development=true only when the task itself needs the whole development handbook in every mode, never for its subject; a route too small for it refuses the task. "
    "A durable pending intent is recorded but not yet confirmed; inspect its recorded outcome before explicitly retrying."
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
    "Optional starting reasoning effort (Cyber Pro only; elsewhere uses owner's recommended level).")}
_START_CHOICE_PARAMS = {
    "reasoning_effort": _ROOT_EFFORT_PARAM,
    "destination": {"type": "string", "enum": ["place", "owner"], "description": (
        "Presence only: 'place' may answer the place conversation; 'owner' runs private owner work (asked via private-question answer) in Main/Project with no auto place reply (place may read/stop it; that root schedules its own follow-ups).")},
    "owner_quote": {"type": "string", "default": "", "description": (
        "With destination='owner': held owner_quote_handle of the requesting answer.")},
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
                "Inspect or repair a Project's working folder (same as Project menu Working folder…). "
                "action='view' (default, read-only) returns status (usable/missing/unusable/unset/none), allowed actions and expected token. "
                "Changes require expected and reason, apply only when no usable default exists, create/copy/delete nothing, and take effect on new work (or un-restarted moved work): "
                "'clear' records No folder; 'choose' attaches an existing path. Tell the owner what you changed and why."
            ),
            "parameters": {"type": "object", "properties": {
                "project_id": {"type": "string"},
                "action": {"type": "string", "enum": ["view", "clear", "choose"], "default": "view"},
                "path": {"type": "string", "default": "", "description": "choose: existing absolute folder (not host working copy, repo or data)."},
                "expected": {"type": "string", "default": "", "description": "Required for changes: view.expected token (stale refuses)."},
                "reason": {"type": "string", "default": "", "description": "Required for changes: recorded on receipt."},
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
    "Revise shared memory/identity.md (never via file tools). "
    "mode='edit': edits=[{old_str, new_str}, ...] (or old_str+content), each found once in the revision I read, all applied or none; "
    "mode='overwrite' (default) replaces all with content; mode='revert' restores version. "
    "expected_revision required (stale refuses with diff); never empty; reason logged in history. "
    "Receipt links memory_read(source='identity', version=...) and revert."
)
_UPDATE_WORLD_DESCRIPTION = (
    "Update shared memory/WORLD.md (agents, services, hosts, devices; compact, details in knowledge; never via file tools). "
    "mode='edit': edits=[{old_str, new_str}, ...] (or old_str+content), all or none; mode='overwrite' (default) replaces user part; "
    "mode='revert' restores version's user part with current block. "
    "Host measured block stays untouched (edit keeps it byte for byte with no marker line; overwrite keeps/restores it). "
    "expected_revision required (stale refuses with diff); never empty; receipt links memory_read(source='world', version=...) and revert."
)


def _finish_task_entry() -> ToolEntry:
    return ToolEntry("finish_task", {"name": "finish_task",
        "description": GIST_RULE + "\n\n" + (
            "Ordinary replies finish as plain text without calling this tool. Use finish when nothing of this work is left for you "
            "(for silent completion, summary/fold_read/about_work, or selecting a host-offered answer_sha256). "
            "A root's stop records unfinished work for explicit Continue under the same limits (for a deadline, a budget or a round limit). "
            "A full window is not such a limit: after a real size refusal the host can renew this same task's view from its exact record "
            "(an irreducible or non-shrinking view, or an excess a directly required handbook alone causes, can still refuse). "
            "Continue does not reopen an ordinary finish or a final reply without this tool, even when its text calls it partial. "
            "Ending closes task browser, connections and unkept services; ask via escalate(wait_for_answer=true) first if human input is needed. "
            "Provide answer OR answer_sha256 (not both). Page/note/mark/addressed-message writes may ride with finish; read other results first. "
            "silent=true sends no message (any answer stays your internal note) where allowed (wakes, non-place schedules, place/letter roots, already-answered roots)."
        ),
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string", "enum": ["finish", "stop"]},
            "answer": {"type": "string", "description": "Complete reply: a child reports to its parent; a root replies in its owner chat or Presence conversation, as context names. Supports [words](row:...) links from memory_read."},
            "answer_sha256": {"type": "string", "description": "Exact offered retained or whole held response hash."},
            "rationale": {"type": "string", "description": "For stop, what remains and why; for pending_review=finish (required) or overriding review findings, why accepted now. The owner reads it on the task row."},
            "acceptance_subject": {"type": "object", "properties": {"owner_source_sha256": {"type": "string"},
                "effective_criteria": {"type": "string"}, "material_tool_indices": {"type": "array", "items": {"type": "integer"}},
            }, "required": ["owner_source_sha256"]},
            "pending_review": {"type": "string", "enum": ["wait", "finish"], "description": "On finish while review runs: wait (the default) or finish now with rationale (shows Done with warnings; late verdict kept). A stop waits for nothing: collect it with its review_reference ($0, still running in this process, or after a restart returning what is recorded, possibly still pending)."},
            "swarm_comparison": {"type": "string", "description": "Optional solo-vs-swarm comparison in your words."},
            "silent": {"type": "boolean", "default": False, "description": "Omit outbound message where allowed (answer stays internal as wake_silent)."},
            "summary": {"type": "string", "default": "", "description": "The gist, as this tool's description says; a held cause takes precedence. May title unnamed self-started runs; visible on schedule/Consciousness rows and sibling foci until sealed. Ignored on children."},
            "about_work": {"type": "string", "description": "Exact task id started/told in this owner turn so a Reply addresses it; omit otherwise."},
            "fold_read": {"type": "boolean", "default": False, "description": "With summary when no reply is owed: fold whole read rows into this gist+address for other conversations until sealed (owner words stay whole)."},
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
                "Inspect a model route (default: current acting route, or named route/role/subagent_id): "
                "serving controls/floors, OpenRouter endpoint prices/cache/quant/latency/limits, empirical usage.sqlite stats "
                "(cost, cache hit %, provenance, latency, call counts), cold/warm cost estimate, and passive Claudexor quota/computer facts. "
                "Zero OpenRouter HTTP on other lanes."
            ),
            "parameters": {"type": "object", "properties": {
                "route": {"type": "string", "description": "Exact route (e.g. openrouter::z-ai/glm-5.3); omit for current."},
                "subagent_id": {"type": "string", "description": "Configured actor id/handle."},
                "role": {"type": "string", "enum": ["main", "light", "consciousness"], "description": "Role slot."},
                "period": {"type": "string", "enum": ["24h", "7d", "30d"], "default": "24h", "description": "History window."},
                "request_kind": {"type": "string", "enum": ["text", "image"], "default": "text"},
                "refresh_catalog": {"type": "boolean", "default": False, "description": "Force OpenRouter /endpoints refresh."},
                "sample_prompt_tokens": {"type": "integer", "default": 200000, "description": "Prompt tokens for cost estimate."},
                "sample_output_tokens": {"type": "integer", "default": 4000, "description": "Output tokens for cost estimate."},
                "sample_cache_hit_rate": {"type": "number", "default": 0.9, "description": "Cache hit rate (0..1) for warm cost estimate."},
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
                    "title": {"type": "string", "description": "Short name the owner sees on its card (<=80 chars)."},
                    "project_name": {"type": "string", "description": "Display name for a NEW Project (id derived).", "default": ""},
                    "expected_output": {"type": "string", "description": "What done looks like.", "default": ""},
                    "project_id": {"type": "string", "description": "Existing project id.", "default": ""},
                    "workspace_root": {"type": "string", "description": "Absolute existing folder/Git worktree root outside repo/data (Git ops need worktree; omit for room default or Main repo).", "default": ""},
                    "workspace": {"type": "string", "description": "'none' opts out of Project's default folder.", "default": ""},
                    "context_requires_self_body_docs": {"type": "boolean", "description": "True for Ouroboros code/UI/widget work (including copies elsewhere): brings in the design bible of docs/DESIGN.md from any folder while it fits. It preloads no manual.", "default": False},
                    "context_requires_development": {"type": "boolean", "description": "True only when the task itself needs docs/DEVELOPMENT.md in every mode (refused if route too small); else read via body map."},
                    "review_answer": {"type": "boolean", "default": False, "description": "True when owner asks the answer itself be reviewed under Required review even without file outputs."},
                    "source": {"type": "string", "description": "Attach existing folder or clone git URL server-side as trusted workspace (private auth failure: auth_required).", "default": ""},
                    **_START_CHOICE_PARAMS,
                    "model": {"type": "string", "description": "Model for new work (cite owner_words for owner-chosen; uncited own choice Cyber Pro only; empty=room/Main default).", "default": ""},
                    # No enum: '' is as good as none here, and Gemini refuses a whole catalogue over an empty enum member.
                    "model_scope": {"type": "string", "default": "", "description": "With model: '' (default), 'work', or 'new_room'."},
                    "model_as_typed": {"type": "boolean", "default": False, "description": "Accept exact typed id despite catalog suggestions (unverified)."},
                    "owner_words": {"type": "string", "description": _OWNER_WORDS_PARAM, "default": ""},
                    "owner_source": {"type": "string", "default": "", "description": "Owner root only: held owner_quote_handle of the human message this work answers (empty=current message + files)."},
                    "mine": {"type": "boolean", "description": "True: your own work (consciousness switch/allowance/cap apply)."},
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
        ToolEntry("schedule_subagent", {
            "name": "schedule_subagent",
            "description": _SCHEDULE_SUBAGENT_DESCRIPTION,
            "parameters": {
                "type": "object",
                # DERIVED: schedule_subagent_properties() is the one source this schema and the handler's keys read.
                "properties": schedule_subagent_properties(),
                "required": ["subagent_id", "objective", "expected_output"], "additionalProperties": False,
            },
        }, _schedule_task),
        # cancel_task + peek_task + discard_child_result are registered by ouroboros/tools/join_ledger.py.
        ToolEntry("request_deep_self_review", {
            "name": "request_deep_self_review",
            "description": "Deep self-review of Ouroboros against BIBLE.md via review_change(subject=system, surface=system) with one seat (`reviewer` id/handle, else Main model). API seat runs read-only; writable session runs in a private checking copy (evidence only). Core memory whitelist passed inline. Posts report to chat and memory/deep_review.md.",
            "parameters": {"type": "object", "properties": {
                "reason": {"type": "string", "description": "Context/why for the reviewer"},
                "reviewer": {"type": "string", "description": "Enabled catalog row id/handle (empty=Main)"},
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
                "content": {"type": "string", "description": "New block or accepted fold text"},
                "replaces": {"type": "array", "items": {"type": "string"}, "description": "Block sha256s to fold (omit to append)"},
                "draft_source": {"type": "string", "description": "Helper draft task id"},
            }, "required": ["content"]},
        }, _update_scratchpad),
        ToolEntry("send_user_message", {
            "name": "send_user_message",
            "description": "Reach the owner mid-work (expected opening, idea, non-blocking question, urgent news). Use update_focus for progress, escalate for decisions. Default: current room (direct Project dialogue stays there; silent=true finish avoids duplicating a live answer). For Presence, local room only (connectors reach place).",
            "parameters": {"type": "object", "properties": {
                "text": {"type": "string", "description": "Message text"},
                "reason": {"type": "string", "description": "Why reaching out (logged only)"},
                "request_id": {"type": "string", "description": "Presence Main retry key (<=128 chars; reuse to deduplicate uncertain delivery)."},
                "about_work": {"type": "string", "description": "Exact task id started/told in this turn so a Reply addresses it."},
                "reply_to_relay": {"type": "string", "description": "Reply to a drained relay in its source room (empty=sole open relay; omit for ordinary message)."},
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
                "Switch model, reasoning effort, or OpenRouter route_options for the next round (no args lists models). "
                "primary='return'|'wait' returns after fallback. Models beyond Main/Light require owner_words + scope."
            ),
            "parameters": {"type": "object", "properties": {
                "model": {"type": "string", "description": "Exact model route (cited room/new allows empty/'main' to follow Main; uncited empty keeps acting route)."},
                "model_as_typed": {"type": "boolean", "default": False, "description": "With owner_words, accept exact typed id despite suggestions (unverified)."},
                "owner_words": {"type": "string", "description": "Copy your human's words verbatim or the complete label they pressed. The host verifies the cited source."},
                "scope": {"type": "string", "enum": ["work", "room", "new", "main"], "default": "work",
                          "description": "With owner_words: work=this primary, room=room default, new=Main/new-room default, main=Main role. Without cite: work switches Main/Light."},
                "project_id": {"type": "string", "description": "For scope='room': project id (omitted=current room)."},
                "effort": {"type": "string", "enum": list(EFFORT_SCALE),
                           "description": "Next-round reasoning effort within owner range (Main stays fixed outside Cyber Pro; pinned/model-named foci keep theirs)."},
                "primary": {"type": "string", "enum": ["return", "wait"],
                            "description": "Return to primary route (not with model; keeps effort): 'return' retries fallbacks on refusal; 'wait' waits for primary instead of paid fallbacks (ends interrupted on content-filter stop)."},
                "route_options": {"type": "object", "description": "OpenRouter routing object (only/ignore/order/sort/quantizations/max_price/preferred_*/allow_fallbacks/zdr/data_collection; {} clears caller layer)."},
                "route_scope": {"type": "string", "enum": ["work", "standing"], "default": "work",
                                "description": "work=this task; standing=save per-route preference (integrating foci/Full Consciousness)."},
                "route": {"type": "string", "description": "With route_scope='standing': exact route to configure without switching acting model."},
                "why": {"type": "string", "description": "Rationale saved with standing route_options."},
            }, "required": []},
        }, _switch_model),
        get_task_result_entry(),
        ToolEntry("wait_task", {
            "name": "wait_task",
            "description": (
                "Wait for ONE subtask to settle and return its full handoff (or compact projection + delegated_runs if early; "
                "delegated_runs is dated by when that began, never per read, so no date proves a recent read; no liveness verdict). "
                "May return early on child tree_note beacons ([CHILD_BEACONS]), unread mail (context-only place arrivals stay unread), "
                "or once for an unseen held dependency ([HELD_DEPENDENCY]; waiting again continues). "
                "With several children in flight, prefer wait_tasks(mode='any_terminal')."
            ),
            "parameters": {"type": "object", "required": ["task_id"], "properties": {
                "task_id": {"type": "string", "description": "Task ID"},
                "view": {"type": "string", "enum": ["answer", "summary", "evidence", "full"], "description": "Settled view (omitted/full=full handoff; early returns stay compact)."},
                "known_result_sha256": {"type": "string", "description": "Prior child_result_sha256 to skip unchanged body."},
                "timeout_sec": {"type": "integer", "description": f"Sleep wake time (no sleep_mode) or in_slot max wait for the child's expected life (default 180, clamp {_WAIT_TASK_CLAMP_SEC}, narrowed by deadline)."},
                **SLEEP_PARAMS,
            }},
        }, _wait_for_task, timeout_sec=7200),
        ToolEntry("wait_tasks", {
            "name": "wait_tasks",
            "description": (
                "Wait for MULTIPLE subtasks at once. With mode=any_terminal it returns as soon as the FIRST child finishes "
                "(handle it, then call again for the rest). Returns compact per-child projection with accounted_upper_bound_usd, "
                "cost_final, and child_result_sha256 (use get_task_result for full body/trace). "
                "May early_return on child tree_note beacons, unread mail (owner_mailbox_pending; context-only place arrivals stay unread), "
                "or once on an unseen held child (dependency_held). Unminted ids return unknown_task_id + children_roster (or refuse on sleep)."
            ),
            "parameters": {"type": "object", "required": ["task_ids"], "properties": {
                "task_ids": {"type": "array", "items": {"type": "string"}, "description": "Task IDs from schedule_subagent."},
                "known_result_sha256_by_task": {"type": "object", "additionalProperties": {"type": "string"}, "description": "Map task_id->child_result_sha256 to replace unchanged body/trace with result_unchanged while refreshing status/cost/outcome."},
                "timeout_sec": {"type": "integer", "description": f"Sleep wake time (no sleep_mode) or in_slot max wait for the children's expected life (default 600, clamp {_WAIT_TASKS_CLAMP_SEC}, narrowed by deadline)."},
                "mode": {"type": "string", "enum": ["all_terminal", "any_terminal"], "default": "all_terminal"},
                "view": {"type": "string", "enum": ["answer", "summary", "evidence", "full"], "description": "Optional get_task_result view for settled children (unsettled stay compact)."},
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
