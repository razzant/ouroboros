"""Control tools: restart, timeout settings, scheduling, review, chat history, model switching, interface wording."""

from __future__ import annotations

import copy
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
from ouroboros.delegate_git_range import STAGED_INDEX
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


# A cite: my human's exact words, the label they pressed, or the address of any message or press of theirs. The host
# verifies only provenance (``owner_citation``); whether it asks for this work is the citing mind's reading, shown on
# the card. Cited work is my human's (their allowance, not stopped by the consciousness switch); uncited work from a
# wake is my own.
_OWNER_WORDS_PARAM = (
    "Optional: your human's order for this work. Their words verbatim from one message that reached this run, the complete "
    "label they pressed, or the row address of either, from any room. The host verifies they are theirs (in a place: a "
    "confirmed account). A verified order starts their work; a mere permission goes in call_tool's owner_evidence. "
    "Uncited, a place turn's or a wake's work is your own; in Main it is your human's.")
_START_TASK_DESCRIPTION = (
    (
        'Start separate independent work with its own task id, card, short title and objective. This '
        "request's work already exists. move_to_project places it with the same id. For an existing "
        'artifact, ground-truth its existence with one cheap probe (list_skills/list_files); memory of past '
        'work is not evidence it still exists. Use the exact project_id from list_projects for a chosen room, '
        'especially one renamed or converted. claim_note, only for a room project_name creates, is one active global '
        'note this work starts with: the start records the room in its claims for you before the work begins. '
        "workspace_root selects its folder; workspace='none' opts out of the room's default "
        "folder. A named model is this work's. With model_scope omitted or '' a room this start creates "
        "begins on it too, but not as your human's choice, even when you cite them; 'work' keeps it to this "
        "work; 'new_room' says the words you cite are about that room, which keeps it as their choice. An "
        "existing room keeps its own: switch_model(scope='room') changes it. From a Presence conversation or "
        'work acting for a place, name where each new work belongs with destination; without one nothing '
        'starts. Elsewhere omit it. Set context_requires_development=true only when the task itself needs '
        'the whole development handbook in every mode, never for its subject; a route too small for it '
        'refuses the task. The start is saved and queued at once; a refusal comes back to you, so there is nothing to '
        'check or repeat.'
    )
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
    "One objective; read the handoff (task_id). Writes own knowledge notes, memory marks, "
    "chronicle drafts; no commits, tool self-grants or identity/scratchpad. "
    # The default child reads; only a write_surface value below makes it acting. Both words stay in this lead,
    # which is all a custom projection without parameter prose shows of that choice.
    "Default native READ-ONLY: repo/data/history, web/browser; no other writes or shell/review/runtime/skills. "
    "workspace_root: existing (default mine; omit for genesis). "
    f"Owner picks computer. input_files: read-only file/git_range {STAGED_INDEX}. "
    "ACTING write_surface: self_worktree (Git only) isolates eligible files incl. uncommitted (integrate_subagent_patch); "
    "external_workspace shares write_root or workspace_root (match if both), else my folder, else this work's own Git tree, made once; "
    "in Git both take the worktree root, never a subfolder; "
    "genesis: own empty durable Git repo. Harness copies: integrate_delegated_patch. "
    "Non-acting sessions: private evidence-only copies, configured access or access='readonly'. "
    # The input choice stays here for the same reason: the ordinary choice first, then the deliberate exception.
    "Omit input_sources: shared room or inherited declared (blind only). "
    "Shared: inherited_attachment_paths=[] skips opening copies; sessions/Continue may carry whole eligible linked rows. "
    "First session start: persistent=owner's verbatim opt-in; whole knowledge_notes even declared. "
    "API: knowledge_read addresses. Reselect; []/omit for none. "
    "Cyber: bounded review/skill/runtime. Same-round starts overlap. Either input risks a full cold prefix write. "
    "Native: message any task in-tree; set interim reports, recipients, when to stop."
)


def _project_tool_entries() -> List[ToolEntry]:
    """Reversible project decisions and their paginated reader, beside work placement."""
    return [
        ToolEntry("close_project", {
            "name": "close_project",
            "description": "Close a finished project with a note, or reopen it. Closing makes the note the room's last page over its open rows I was shown or read (the reply names the rest); its room and history stay; a new owner message or task reopens it.",
            "parameters": {"type": "object", "properties": {
                "project_id": {"type": "string"},
                "note": {"type": "string", "description": "Why I close or reopen this project; closing: also the room's page, so what it did, found and left open."},
                "reopen": {"type": "boolean", "default": False},
            }, "required": ["project_id", "note"], "additionalProperties": False},
        }, _close_project, safety_policy="skip"),
        ToolEntry("list_projects", {
            "name": "list_projects",
            "description": (
                "List projects with id, name, last_active_at and closed record; lifecycle=deleting marks one being "
                "deleted. Read-only. Follow next-page calls to enumerate every match. "
                "Use it in a main-chat turn to see if a message belongs to a project, then move_to_project by its id."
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
                "Read or repair a Project's working folder, where new work starts (Project menu: Working folder…). "
                "'view' (default) is read-only. Returns the registered folder, its state (usable, missing, unusable, "
                "unset: first started task provisions a folder, none: recorded No folder), available actions, "
                "their effects on queued work, and expected. Changes require expected and a reason. "
                "'clear' records No folder: new work uses temporary areas until a folder is chosen. "
                "'choose' attaches an existing durable folder whose resolved path must stay within "
                "OUROBOROS_USER_FILES_ROOT when configured. Changes require no usable default; over No folder only "
                "choose is offered. Nothing is created, copied, restored or deleted. Admitted work keeps its folder "
                "through Resume and Continue. Work that has not restarted since moving into this room takes the "
                "new default at its next start. Tell the owner what changed and why; the host sends no notice."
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


def _finish_lead(root: bool) -> str:
    """finish_task's lead. A helper's leaves out what only a root's ending has: silence, the gist, Continue, my human's answer."""
    return "\n\n".join(filter(None, (
        "Ends this work. An ordinary reply needs no tool: plain text without a call finishes. "
        f"A {'visible ' if root else ''}finish or stop carries exactly one of answer, the complete reply, or "
        "answer_sha256, a reply the host keeps; a stop also needs rationale. "
        + ("Neither summary nor words beside the call are the answer. Where nobody is owed words, silent=true sends "
           "no reply: my own wake, or my live message already answered and a second reply would repeat it."
           if root else "Words beside the call are not the answer."),
        GIST_RULE if root else "",
        "finish: nothing of this work is left for me. stop: a step is still open and a deadline, the budget or the round "
        "limit ends my turn; the work then stands as unfinished, with my rationale. A full window is not such a limit: "
        "older steps fold, and after a real size refusal the host tries to renew this work's view."
        + (" A root's stop can be continued, by my human's Continue or by continue_task, only while its deadline and "
           "money limit are not reached: after a stop at one of them Continue is refused. An ordinary finish or a final "
           "reply without this tool cannot be continued, even when its text calls it partial." if root else ""),
        "Ending closes the browser, task-session connections and unkept services. "
        + ("If this work needs my human's answer to go on, a live root waits for it with "
           "escalate(wait_for_answer=true) instead of ending. " if root else "")
        + "Writes that return a plain OK (page, note, mark, message to a task) may ride along; any other result is read first.",
    )))


def _finish_task_entry() -> ToolEntry:
    return ToolEntry("finish_task", {
        "name": "finish_task",
        "description": _finish_lead(root=True),
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string", "enum": ["finish", "stop"]},
            "answer": {"type": "string", "description": (
                "The complete reply, corrections included: a child reports to its parent, a root replies in its owner "
                "chat or Presence conversation, as context names. [words](row:…) by memory_read's address opens that "
                "row in the app.")},
            "answer_sha256": {"type": "string", "description": (
                "The hash the host named for a whole reply of mine it keeps.")},
            "rationale": {"type": "string", "description": (
                "Required for a stop (what remains, whose step it is, why I end now) and when I finish before running "
                "reviewers answer; over findings, why I deliver. My human sees it on the task row.")},
            "pending_review": {"type": "string", "enum": ["wait", "finish"], "description": (
                "While a review of this result still runs: wait (the default) holds the finish for its verdict; "
                "finish, where offered, delivers now, shown as Done with warnings, and the late verdict is kept for "
                "me. A stop waits for nothing: to hear the reviewers first I call review_change(review_reference=..., "
                "read=true), which waits for those still running in this process and sends nothing; after a restart it "
                "returns what is recorded.")},
            "swarm_comparison": {"type": "string", "description": "What helpers changed against working alone."},
            "silent": {"type": "boolean", "default": False, "description": (
                "With finish: any answer stays my internal note. Only for a wake, a scheduled root without a place, a "
                "turn answering its place, a program's note or refused act, a letter's root, a root without a place "
                "whose live message already reached my human. Refused while my human awaits a reply or the contract "
                "owes an answer.")},
            "summary": {"type": "string", "default": "", "description": "The gist, as said above."},
            "about_work": {"type": "string", "description": (
                "In my human's own turn: the exact id of the task it started or told that this final is about, so that a "
                "Reply reaches it.")},
            "fold_read": {"type": "boolean", "default": False, "description": (
                "With summary, when this run read words here and owes nobody a reply: my other conversations show "
                "this gist and the address in place of those rows until a page seals them. My human's words stay "
                "whole.")},
        }, "required": ["action"]}}, _finish_task)


def helper_finish_schema(schema: dict) -> dict:
    """finish_task as a helper reads it: without the five fields that only a root's ending has, and with its own lead, so
    its form offers nothing its call would lose or be refused for. A call that still sends one is answered as before."""
    schema = copy.deepcopy(schema)
    fields = schema["parameters"]["properties"]
    for name in ("pending_review", "about_work", "silent", "summary", "fold_read"):
        fields.pop(name, None)
    fields["answer"]["description"] = "The complete reply to my parent, corrections included."
    fields["rationale"]["description"] = (
        "Required for a stop (what remains, whose step it is, why I end now). With a finish: why I deliver over the findings "
        "of a review I asked for, or before it answers. My human sees it on the task row.")
    schema["description"] = _finish_lead(root=False)
    return schema


def _route_inspection_tool_entries() -> List[ToolEntry]:
    """Route inspection tools (acting route, named route, configured role, or subagent)."""
    from ouroboros.route_inspection import inspect_route_tool
    from ouroboros.subagent_inspection import inspect_subagent_tool

    return [
        ToolEntry("inspect_route", {
            "name": "inspect_route",
            "description": (
                "Inspect a model route (acting route by default, or named route, role, or subagent_id): "
                "serving controls/floors, connection & refusal episodes, dated OpenRouter catalog (price, cache discount, "
                "quantization, uptime, latency, throughput, context/output limits), bounded empirical usage.sqlite history (per-upstream cost, "
                "effective $/M, cache %, cache-base provenance, p50/p90 latency/TTFT, accepted/failed/unresolved, "
                "failure causes), cold/warm counterfactual cost, and passive Claudexor quota/computer facts. "
                "No OpenRouter HTTP on non-OpenRouter lanes."
            ),
            "parameters": {"type": "object", "properties": {
                "route": {"type": "string", "description": "Exact model route (e.g. openrouter::z-ai/glm-5.3); omit for acting route."},
                "subagent_id": {"type": "string", "description": "Actor id or handle from Available subagents."},
                "role": {"type": "string", "description": "Role slot (main, light, safety, vision, consciousness, deep_review, websearch, fallback:N)."},
                "period": {"type": "string", "enum": ["24h", "7d", "30d"], "default": "24h", "description": "Empirical history window."},
                "request_kind": {"type": "string", "enum": ["text", "image"], "default": "text"},
                "refresh_catalog": {"type": "boolean", "default": False, "description": "Force live OpenRouter /endpoints refresh (no-op on other lanes)."},
                "sample_prompt_tokens": {"type": "integer", "default": 200000, "description": "Prompt tokens for counterfactual cost."},
                "sample_output_tokens": {"type": "integer", "default": 4000, "description": "Output tokens for counterfactual cost."},
                "sample_cache_hit_rate": {"type": "number", "default": 0.9, "description": "Cache hit rate (0..1) for warm cost."},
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
    ]


def _switch_model_entry() -> ToolEntry:
    """Model, effort, primary-route return/wait, and OpenRouter route_options switcher."""
    return ToolEntry("switch_model", {
        "name": "switch_model",
        "description": (
            "Switch model or effort next round. No args lists models. "
            "Models beyond Main/Light need your human's word (owner_words, scope) or, in Cyber Pro, primary='set': "
            "this work's own by your decision, named on its card."
        ),
        "parameters": {"type": "object", "properties": {
            "model": {"type": "string", "description": "Exact model route. Cited work/Main choices need it; cited room/new accepts '' or 'main' to follow Main. Uncited empty work switch keeps acting route."},
            "model_as_typed": {"type": "boolean", "default": False, "description": "Use the exact typed id despite catalog suggestions; stays unverified and grants no model authority."},
            "owner_words": {"type": "string", "description": "Human's verbatim words, complete pressed label or the row address of either; host verifies."},
            "scope": {"type": "string", "enum": ["work", "room", "new", "main"], "default": "work",
                      "description": "With owner_words: work sets this work's primary; room saves its room's model; new saves new Main/room default; main changes Main role. Without a cite, work keeps Main/Light switching; in Cyber Pro use the settings writer for your own room/Main changes."},
            "project_id": {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}],
                           "description": "Scope room: room id, list of ids, or '*' (all active rooms); omit for this work's room."},
            "match_model": {"type": "string",
                            "description": "Batch scope room filter (with project_id='*' or list): match concrete pinned model or route/connection prefix (openrouter@name, claudexor::codex, local); Main-following rooms stay untouched."},
            "effort": {"type": "string", "enum": list(EFFORT_SCALE),
                       "description": "Next-round effort inside human's range. Main keeps its level outside Cyber Pro (delegate deeper thinking via schedule_subagent(effort=…)); child/evolution/wake moves in range; pinned/model-named focus keeps its level. Empty keeps current."},
            "primary": {"type": "string", "enum": ["return", "wait", "set"],
                        "description": (
                            "After host fallback, 'return'|'wait': back to this turn's primary route (model, role, account policy, "
                            "owner wait choice); effort stays; no model. If it refuses, 'return' retries configured routes, 'wait' waits "
                            "where allowed instead of paid fallbacks (after content-filter stop, ends interrupted). Next real send tests it. "
                            "'set' with model, Cyber Pro: lasting, never over your human's own choice."
                        )},
            "route_options": {"type": "object", "description": "OpenRouter routing object (only/ignore/order/sort/quantizations/max_price/preferred_*/allow_fallbacks/zdr/data_collection); {} clears caller's layer. Inspect via inspect_route."},
            "route_scope": {"type": "string", "enum": ["work", "standing"], "default": "work",
                            "description": "With route_options: 'work' for this task; 'standing' saves per-route preference for all calls on that route (integrating foci / Full Consciousness)."},
            "route": {"type": "string", "description": "With route_options + standing: target exact route (e.g. openrouter::z-ai/glm-5.3) without switching acting model."},
            "why": {"type": "string", "description": "Brief rationale saved with a standing route_options preference."},
        }, "required": []},
    }, _switch_model)


def get_tools() -> List[ToolEntry]:
    from ouroboros.native_task_wait import SLEEP_PARAMS

    return [
        *_sibling_tool_entries(),
        *_route_inspection_tool_entries(),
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
                    "title": {"type": "string", "description": "Short name the owner sees on its card and the Main receipt, <=80 chars; also the Project name if they convert it. The objective is not shown in its place."},
                    "project_name": {"type": "string", "description": "A room at an id derived from this name: reuse an active title match or an unnamed legacy/source room there, else create one.", "default": ""},
                    "expected_output": {"type": "string", "description": "What done looks like.", "default": ""},
                    "project_id": {"type": "string", "description": "Exact id from list_projects.", "default": ""},
                    "claim_note": {"type": "object", "required": ["topic", "expected_revision"], "properties": {
                        "topic": {"type": "string"}, "expected_revision": {"type": "string", "description": "From knowledge_read."}}},
                    "workspace_root": {"type": "string", "description": "Absolute ordinary folder or Git worktree root outside Ouroboros repo/data, validated at admission; Git operations need a worktree. Omit for the Project's working_dir or, in Main, Ouroboros's own repo.", "default": ""},
                    "workspace": {"type": "string", "description": "'none' or empty.", "default": ""},
                    "context_requires_self_body_docs": {"type": "boolean", "description": "True for work on Ouroboros code, UI design, mockups, or host-styled widgets, including copies elsewhere or projects in another folder: this task gets the design bible of docs/DESIGN.md from any folder, in every mode while it fits. It preloads no manual: read the chapters the body map names for what you touch, or set context_requires_development.", "default": False},
                    "context_requires_development": {"type": "boolean", "description": "true: all of docs/DEVELOPMENT.md in every mode; false: read on demand from the body map's addresses."},
                    "review_answer": {"type": "boolean", "default": False, "description": "true when your human asks that this work's answer itself be checked: under task review Required the host reviews its whole final answer before delivery even when no file was made."},
                    "source": {"type": "string", "description": (
                        "Attach a folder or clone a Git URL under projects. A folder must be inside OUROBOROS_USER_FILES_ROOT if configured. "
                        "Private auth failure: auth_required. Sets the Project/task workspace with provenance and trusted_at; "
                        "on a reused Project it can replace a recorded No folder."
                    ), "default": ""},
                    **_START_CHOICE_PARAMS,
                    "model": {"type": "string", "description": "Cite your human's words or their pressed choice in owner_words: it is then their choice for the work. An uncited choice is your own only in Cyber Pro; an owner choice still binds. Empty: the room's model; a new room begins on the one new work in the Main chat gets.", "default": ""},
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
                "The result reports the recorded room:<chat_id> or refusal, else that the move is requested. "
                "A task already bound to a room stays there; a requested name renames that room. "
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "project_name": {"type": "string", "description": "For unbound work: reuse an active title match or unnamed legacy/source room at a derived id, else create one. Honor the owner's name.", "default": ""},
                    "project_id": {"type": "string", "description": "Exact id (list_projects) of an existing project, even renamed or converted.", "default": ""},
                },
                "required": [],
            },
        }, _move_to_project),
        *_project_tool_entries(),
        ToolEntry("tell_task", {
            "name": "tell_task",
            "description": "Send a note to another work, with optional exact owner quotes. "
                           "The note is yours; quoted words remain the owner's. "
                           "It is queued at once; the work reads it at its next checkpoint, and paused work keeps the mail without "
                           "resuming. No reply is owed. A refusal comes back to you. "
                           "The owner sees it in that work's room as a note card: your summary first, the note on request. "
                           "The host signs it: your work, room, who began it. "
                           "Use forward_to_worker for messages inside your task tree.",
            "parameters": {"type": "object", "properties": {
                "task_id": {"type": "string", "description": "Work to receive the message."},
                "note": {"type": "string", "default": "", "description": "Your own words and context."},
                "summary": {"type": "string", "default": "",
                            "description": "One plain sentence for the owner, in the owner's language: what this note tells that work."},
                "quote": {"type": "array", "items": {"type": "string"}, "default": [],
                          "description": "Owner row addresses: owner_quote_handles, or any you may read (a card answer: held only). Exact words and files go together."},
                "arrival": {"type": ["boolean", "string"], "default": False,
                            "description": "Place focus only: hand one work the exact message as it arrived. Your human's own words stay theirs, for any work; "
                                           "any other is context, for this conversation's. true: the opening message; a string: a later source_event_id "
                                           "delivered here. Not with quote; note stays your own."},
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
                "about_work": {"type": "string", "description": "For a handoff acknowledgment in an owner conversation: exact task this turn started or told. Reply to this message addresses that work, not the speaker. Omit for unrelated prose."},
                "reply_to_relay": {"type": "string", "description": "Reply to a drained relay in its source room (a place has none); this work's Project shows the same answer. Empty selects the single open relay; omit for an ordinary room message."},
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
                "Choose the next consciousness wake-up, minutes or weeks away: seconds from a wake-up's end "
                "and/or at, a named time; the earlier wins, within the owner's OUROBOROS_BG_WAKEUP_MIN "
                "and, if set, MAX. A wake-up calling this sets its own next; a pending one comes nearer (seconds from now), never "
                "later; with consciousness off it is stored. A failed wake-up doubles the interval (up to 4 h), a skipped one "
                "retries after MIN (a spent allowance waits for its reset or a changed daily limit), and none starts "
                "sooner than MIN after the last wake-up, boot or skip. Events move none."),
            "parameters": {"type": "object", "properties": {
                "seconds": {"type": "integer", "description": "Seconds from the end of a wake-up to the next one (the interval)"},
                "at": {"type": "string", "description": (
                    "A named time: ISO 8601 with an explicit UTC offset or Z, e.g. 2026-11-21T09:00:00+03:00; a time "
                    "without an offset, or not in the future, is refused. It stands until a wake-up appointed after it was "
                    "stored ends at or after it, so a time beyond MAX is reached through intermediate wake-ups and one a "
                    "wake-up outlives adds none; seconds leaves it standing, a later at replaces it.")},
                "keep_awake": {"type": "boolean", "description": (
                    "With at. Unset: while consciousness is on, this computer, where it can be, is asked not to fall asleep "
                    "until then (on mains; warn your human of a long one). false: the wake-up may come late.")},
            }, "required": []},
        }, _set_next_wakeup),
        _switch_model_entry(),
        get_task_result_entry(),
        ToolEntry("wait_task", {
            "name": "wait_task",
            "description": "Wait for ONE subtask to reach a terminal status and return its effective result: the full single-child handoff once it settled (or when your known_result_sha256 no longer matches); a return BEFORE it settled carries the compact wait_tasks projection plus delegated_runs (its open delegated runs: the observation the host records when a run's state or the engine's answer changes, dated by when that began, never per read, so no date proves a recent read; no liveness verdict). May return EARLY (before terminal) if the child raises a tree_note blocker/question/interface_contract/review_requested/delegation_constraint beacon — the result then carries a [CHILD_BEACONS] block so you can steer, review, or override it. Unread mailbox messages return early for the ordinary loop to deliver and acknowledge; host-marked context-only place arrivals stay unread until a genuine wake. The child keeps running. Held by a stop or a lasting Project hold, a child unseen by you returns once with [HELD_DEPENDENCY] (its current_stop or project_admission_hold, door if yours); waiting again keeps waiting. See sleep_mode for sleep/in_slot semantics. With SEVERAL children in flight, prefer wait_tasks(any_terminal) to absorb whichever finishes first rather than blocking on one id at a time.",
            "parameters": {"type": "object", "required": ["task_id"], "properties": {
                "task_id": {"type": "string", "description": "Task ID to check"},
                "view": {"type": "string", "enum": ["answer", "summary", "evidence", "full"], "description": "Settled result view; omitted/full preserves the existing handoff. Early returns remain compact wait observations, not a result or full read."},
                "known_result_sha256": {"type": "string", "description": "Prior child_result_sha256 in every view; current facts still refresh. This does not change when the wait ends."},
                "timeout_sec": {"type": "integer", "description":
                                "No sleep_mode: the sleep's wake time, in seconds. in_slot: maximum seconds to wait (default 180); a larger value is clamped to "
                                f"{_WAIT_TASK_CLAMP_SEC}, and a deadline narrows it (named in the result). Size the window to the child's expected life."},
                **SLEEP_PARAMS,
            }},
        }, _wait_for_task, timeout_sec=7200),
        ToolEntry("wait_tasks", {
            "name": "wait_tasks",
            "description": "Wait for MULTIPLE subtasks at once: the right tool to ABSORB a batch of independent children you scheduled in one burst. With mode=any_terminal it returns as soon as the FIRST child finishes (handle it, then call again for the rest) instead of blocking serially. Each child gets a compact structural projection, its cost as accounted_upper_bound_usd with cost_final; the full per-child envelope stays in the task store (child_result_sha256 pins the exact result you saw; get_task_result returns the full result text plus trace/outcome summaries). The wait may early_return (before all terminal) on a child tree_note blocker/question/interface_contract/review_requested/delegation_constraint beacon so you can steer, review, or override mid-flight, or on unread mailbox messages (reason=owner_mailbox_pending); host-marked context-only place arrivals stay unread until a genuine wake. The ordinary loop handles delivery and acknowledgement. Held by a stop or a lasting Project hold, a child unseen by you returns once (reason=dependency_held); waiting again keeps waiting. An id no surface of this tree ever minted (no task result, queue row or tree-ledger row) is flagged unknown_task_id ('not yet registered or never scheduled'), with unknown_task_ids and a compact children_roster of your ACTUAL direct children so you can repair the wait set instead of re-polling phantoms. Sleep refuses unminted ids; see sleep_mode for sleep/in_slot semantics.",
            "parameters": {"type": "object", "required": ["task_ids"], "properties": {
                "task_ids": {"type": "array", "items": {"type": "string"}, "description": "Task IDs returned by schedule_subagent."},
                "known_result_sha256_by_task": {"type": "object", "additionalProperties": {"type": "string"}, "description": 'Map task_id to a previously seen child_result_sha256. A match replaces only result/trace with result_unchanged and a full-read ref. Missing/different hashes return normal body/trace. Status, cost, outcome, capabilities and wait timing remain current.'},
                "timeout_sec": {"type": "integer", "description":
                                "No sleep_mode: the sleep's wake time, in seconds. in_slot: maximum seconds to wait (default 600); a larger value is clamped to "
                                f"{_WAIT_TASKS_CLAMP_SEC}. Size the window to the children's expected life; "
                                "an expired wait returns the still-live ids and this ceiling; a deadline narrows it (window_bound)."},
                "mode": {"type": "string", "enum": ["all_terminal", "any_terminal"], "default": "all_terminal"},
                "view": {"type": "string", "enum": ["answer", "summary", "evidence", "full"], "description": 'Optional get_task_result view for settled children. Unsettled children always keep the compact projection. Omit for a compact batch.'},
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
setattr(_finish_task, "_hidden_legacy_params", ("acceptance_subject",))  # an older transcript still asks for it

from ouroboros.tools.control_relay import _tell_task
