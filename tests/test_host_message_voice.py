"""Authorship tripwire for runtime chat sends, not a semantic text classifier.

Every send call and literal chat/send_message envelope in the runtime roots is
examined. Host producers stamp both fields; dynamic transports and model/owner
speech need an exact, counted exception. New calls inside an excepted function
still fail. Arbitrary aliasing/computed envelopes remain a code-review duty.

A second tripwire counts the stamped types (DESIGN "Chat authorship and System
rows"): every host type sits in one closed class with its exact number of sites,
so a new type or a new site of a known one waits for a person to place it.

A third tripwire keeps a host row translatable (#5639): a stamped System row
carries a host_notice (a constant English template with its values), or its
words belong to someone else — a signed type, an authored receipt, a forwarded
envelope — each an exact counted exception with its reason. Empty metadata,
slot-only phrases, interpolation and drift in code-only fixed sends are checked separately.
Computed lookups and forwarding beyond the recognized source shapes still need review.

A fourth tripwire counts emit_progress-family calls and local aliases per file
(the turn's own progress channel) and the typed-row carriers a chat-type scan
misses (checkpoint, echo and read-side projection dicts), each with its count
and reason, so a new one waits for a person to place it.

Every live census here shares one disk read and one AST pass per file
(`_live_facts`); trees and sources are never retained between them.
"""
import ast
import functools
import gc
import re
from collections import Counter
from pathlib import Path

import pytest
from tests._source_scan import parse

REPO = Path(__file__).resolve().parents[1]
# (path, qualified function, shape): (number of sites, reason)
EXCEPTIONS = {
    ("ouroboros/cli_interactive.py", "Session.new_send", "envelope"): (1, "Terminal client forwards the owner's input to the gateway, which assigns the role. test_cli_interactive_session checks the submitted text and its explicit retry."),
    ("ouroboros/live_conversation.py", "ConversationHost.caption.write", "envelope"): (1, "Projects the durable owner/model/participant caption row with its recorded role and system_type; test_live_host_captions pins both spoken voices."),
    ("supervisor/message_ingress.py", "handle_web_message", "envelope"): (1, "Echoes the accepted canonical row: owner words remain user, host call openings retain system/call_open; test_call_open_ingress pins both paths."),
    ("ouroboros/upgrade_notices.py", "startup_upgrade_notices", "call"): (1, "Host notice uses literal system role and a type from its finite owed-notice tuples; test_reviewer_delivery_defaults and test_legacy_memory_notice pin every emitted type."),
    ("supervisor/message_bus.py", "_send_markdown", "call"): (1, "Forwards the caller's role/type to the bridge."),
    ("supervisor/message_bus.py", "_offer_progress.publish", "call"): (1, "Publishes the selected step with the original caller's role/type and selected route."),
    ("supervisor/message_bus.py", "send_with_budget", "call"): (1, "Forwards caller authorship, not a producer of new text."),
    ("supervisor/message_bus.py", "send_with_budget", "envelope"): (1, "Persists the caller's role/type for progress history."),
    ("ouroboros/skill_lifecycle_queue.py", "_send_progress", "call"): (1, "Forwards the lifecycle caller's role/type to send_with_budget when no worker lane takes the row; its callers are counted as sites."),
    ("ouroboros/skill_lifecycle_queue.py", "_send_progress", "envelope"): (1, "The worker-lane envelope of the same row, with the caller's role/type; no new text."),
    ("supervisor/message_bus.py", "LocalChatBridge.send_message", "envelope"): (1, "Wire projection preserves caller role/type; legacy assistant default is intentional."),
    ("supervisor/message_bus.py", "LocalChatBridge.send_quiz", "envelope"): (1, "Relays the model-authored question pointer with its recorded voice."),
    ("supervisor/events_chat_delivery.py", "_send_message", "call"): (1, "Relays producer role/type without classifying content."),
    ("supervisor/events_chat_delivery.py", "replay_deferred_deliveries", "envelope"): (1, "Continues the stored envelope with its original role/type, without producing new text."),
    ("supervisor/terminal_delivery.py", "replay_pending_deliveries", "envelope"): (1, "Replays the exact stored envelope, including legacy terminal notices (#1010)."),
    ("supervisor/terminal_delivery.py", "build_completed_result_event", "envelope"): (1, "Model final or legacy result; project_terminal_result_event owns terminal provenance (#1010 unchanged)."),
    ("ouroboros/agent_task_pipeline.py", "emit_task_results", "envelope"): (1, "Final model output; prepare_terminal_send_event applies host terminal provenance separately."),
    ("ouroboros/subagent_messages.py", "TaskProgress.__call__", "envelope"): (1, "Explicit narration fact selects model versus host; end-to-end voice test pins both branches."),
    ("ouroboros/tools/control_runtime.py", "_send_user_message", "envelope"): (1, "The model authors this nonterminal reply; proactive_message is not a System voice."),
    ("ouroboros/presence_owner_contact.py", "send_main_message", "envelope"): (1, "The model authors the private Main report; the host source signature attributes it without changing its voice."),
    ("ouroboros/owner_relay.py", "publish_relay", "call"): (1, "One relay row, drawn as a note card: the teller's own note and summary under the owner's host-held quoted words; no host-authored text."),
    ("ouroboros/peer_replies.py", "_send_claimed.attempt", "call"): (1, "One wire POST of the letter's model-authored words to the linked Ouroboros (PeerGateway.send_message, kind='message'); the receiving side delivers them into its place conversation under its own provenance, never a local chat row."),
}

# --- #5639: a host row the reader can see in its language ---------------------------------------
# Recognize the existing carrier shapes rather than require one spelling of a send.
META_CALLS = {"fields", "notice_meta", "evolution_block_notice", "owner_evolution_start", "lines_fields"}
KWARG_CALLS = {"with_notice", "boot_outcome_notice"}
NOTICE_PAIRS = {"phrase", "composed", "owed_notice_parts", "_hold_notice", "settings_change_notice", "lifecycle_progress_notice",
                "routing_refusal_notice", "_restart_intake_refusal", "environment_review_notice", "boot_notice",
                "restart_notice", "nano_notice"}
TEMPLATE_CARRIERS = {"notice": None, "fields": None, "notice_meta": None, "with_notice": None,
                     "phrase": 1, "command_line": 3, "ConversationRefusal": 1, "composed": None, "clause": 0}
# A clause of a notice's lines (host_notice.clause) is checked like a composed part: a mark or a slot holding a
# sentence as written may stand alone, an unresolved computed fragment may not.
PART_CARRIERS = {"clause"}
NOTICE_MODULE = "ouroboros.host_notice"
REFUSAL_MODULE = "supervisor.worker_chat_lane"
# (path, qualified function, unresolved fragment): (number of template sites, source of fixed words)
TEMPLATE_FRAGMENTS = {
    ("ouroboros/agent_dispatch.py", "_context_capacity_terminal", "named_limit"): (
        1, "Fixed input-limit or context-window clause; the measured limit is a slot."),
    ("ouroboros/agent_dispatch.py", "_context_capacity_terminal", "subject"): (
        1, "Closed opening for a start with or without the handbook or an input reference."),
    ("ouroboros/consciousness_view.py", "describe_consciousness_state", "counted"): (1, "Two fixed clauses of the spent allowance; its amounts are slots."),
    ("ouroboros/consciousness_view.py", "describe_consciousness_state", "limit"): (1, "Closed: its or a spending limit."),
    ("ouroboros/consciousness_view.py", "describe_consciousness_state", "outcome"): (1, "Closed: paused or pausing, the branch's own condition."),
    ("ouroboros/consciousness_view.py", "describe_consciousness_state", "then"): (1, "Closed: due or next check."),
    ("ouroboros/context_view_facts.py", "_low_start_notice", "book"): (1, "Fixed required-book suffix or empty."),
    ("ouroboros/context_view_facts.py", "_low_start_notice", "why"): (1, "Closed _LOW_START_WHY causes; model is a slot."),
    ("ouroboros/context_view_facts.py", "_low_start_notice", "why.replace('{model}', 'this route')"): (
        1, "Static fallback for the same closed causes when the model slot has no value."),
    ("ouroboros/gateway/owner_settings.py", "settings_change_notice", "actor"): (
        1, "The fixed _ROW_ACTORS entry or the outside-the-app fallback, never the declared actor itself."),
    ("ouroboros/owner_stop_receipt.py", "_facts", "words"): (
        1, "A closed fact of a stopped run; its count, task, path or amount is a slot."),
    ("ouroboros/owner_stop_receipt.py", "_owner_run", "prefix"): (1, "The fixed lead of the task's own or a subtask's run."),
    ("ouroboros/owner_stop_receipt.py", "_owner_run", "_RUN_WORDS.get(run.get('state'), 'ended')"): (
        1, "Closed run endings; an unlisted state only ended."),
    ("ouroboros/pause_notices.py", "authority_interruption_notice", "failed"): (
        1, "Fixed Safety and authority clauses; an unfamiliar subject is a slot."),
    ("ouroboros/pause_notices.py", "_pause_notice", "head"): (1, "Fixed Pause actor and head variants; the actor's words remain a slot."),
    ("ouroboros/pause_notices.py", "_pause_notice", "gap"): (1, "_gap_phrase selects fixed wording and returns gap data separately."),
    ("ouroboros/pause_notices.py", "_pause_notice", "words"): (1, "authority_wait_text selects a phrase from a closed cause table."),
    ("ouroboros/server_maintenance.py", "_environment_pool_message",
     "'\\n'.join([head, body, f'{where} Adjust in Settings → Agents or in the environment.'])"): (
        1, "Closed review-pool states and snapshot wording; errors, rows and paths are slots."),
    ("ouroboros/server_owner_routing.py", "_owner_evolution_stop", "template"): (1, "Closed stop/persistence wording; the reason remains a slot."),
    ("ouroboros/server_process.py", "restart_notice", "template"): (1, "The fixed restart template supplied by the restart producers."),
    ("ouroboros/server_process.py", "restart_notice", "gate"): (1, "landed_line_words selects fixed review wording and returns commit facts separately."),
    ("ouroboros/skill_lifecycle_queue.py", "_notify_duplicate_pointer", "existing.kind"): (1, "The original job's lifecycle operation."),
    ("ouroboros/skill_lifecycle_queue.py", "_notify_duplicate_pointer", "existing.status"): (1, "The original job's lifecycle state."),
    ("supervisor/events_project_routing.py", "routing_refusal_notice", "cause"): (1, "Shared routing refusal wording; the unknown reason becomes a slot."),
    ("supervisor/events_runtime_controls.py", "_handle_toggle_evolution", "persisted"): (1, "Fixed persistence suffixes; the mode remains a slot."),
    ("supervisor/events_schedule_task.py", "_reject_schedule_task", "template"): (
        1, "The producer's fixed fallback or a closed _UNRECORDED_ADMISSION cause, before the custody suffix."),
    ("supervisor/events_schedule_task.py", "_reject_schedule_task", "unrecorded.format('')"): (
        1, "The fixed refusal suffix without the machine code, which this unrecorded refusal carries in Details."),
    ("supervisor/events_task_done.py", "_finish_task_done_dispatch", "verb"): (1, "Closed terminal verbs; an unrecognized status uses the status slot."),
    ("supervisor/task_reaper.py", "request_finalization_grace", "cause"): (1, "TASK_CAUSE_PHRASES or fixed fallback; the raw reason is Details."),
    ("supervisor/task_reaper.py", "reap_timed_out_task", "cause"): (1, "TASK_CAUSE_PHRASES or fixed fallback; timeout and raw reason stay out of the key."),
}
# The turn's own progress channel (TaskProgress: model narration or host card row).
PROGRESS_CHANNEL = frozenset({"emit_progress", "emit_progress_fn", "_emit_progress"})

# Stamped System rows whose words are not host prose: the signer's, the owner's action, or a
# str-only shared receipt. (path, function, shape): (sites, reason)
AUTHORED_HOST_TEXT = {
    ("supervisor/schedule_notes.py", "deliver", "call"): (1, "reminder: the note author's signed words; its provenance rides in progress_meta (SIGNED_HOST_TYPES)."),
    ("ouroboros/safety_records.py", "tell_owner_over_flag", "envelope"): (1, "safety_notice: the Safety Supervisor's own signed row."),
    ("ouroboros/gateway/host_notify.py", "_show_notice", "call"): (1, "skill_notice: the skill's signed notice, forwarded."),
    ("ouroboros/gateway/host_project_notice.py", "_deliver", "call"): (1, "project_notice: the program's signed project notice words."),
    ("server.py", "_handle_bridge_update_batch.reply", "call"): (1, "command_reply: forwards the bridge command's own reply string (str-only shared receipt)."),
    ("ouroboros/server_control.py", "dispatch_accepted_restart.reply", "call"): (1, "command_reply: forwards the accepted restart command's reply string."),
    ("supervisor/panic_choice.py", "_run_launcher_start", "call"): (1, "command_reply: the launcher-start command's str-only result string."),
    ("supervisor/events_runtime_controls.py", "_handle_free_storage.notify", "call"): (1, "storage_free_notice: the str-only aggregate receipt built by storage_free_receipts.request_sentence."),
    ("supervisor/events_runtime_controls.py", "_handle_toggle_consciousness", "call"): (1, "consciousness_notice: the str-only start/stop result over compound shared state."),
    ("ouroboros/gateway/control.py", "api_command", "envelope"): (1, "skill_repair receipt: visible_text arrives in the request body with the owner's Repair press, not host prose."),
}

# Stamped rows whose progress_meta the scan cannot tie to a notice here: forwarders. The
# caller or the stored event owns the notice; each entry names that owner. New forwarders
# are red until placed with their reason.
DYNAMIC_META_CARRIERS = {
    ("ouroboros/llm_substitution.py", "_enqueue_owner_route_notice", "envelope"): (1, "the durable-outbox envelope merges the caller's notice_fields into progress_meta when provided; its callers build them with host_notice.phrase/fields."),
    ("supervisor/worker_chat_lane.py", "conversation_exception_terminal", "envelope"): (1, "mixed: the deployment HOLD branch sends hold_text(), a str-only structured policy receipt (deployment_extensions, outside this migration's scope); the other branches are typed."),
    ("supervisor/worker_chat_lane.py", "_report_direct_chat_error", "call"): (1, "the callee projects its own classified exception or pre-start notice; callers supply an exception, not display prose."),
    ("supervisor/task_reaper.py", "request_finalization_grace", "envelope"): (1, "projects the notice from the caller's checked toast pair or builds a default from the terminal reason."),
    ("supervisor/terminal_delivery.py", "project_terminal_result_event", "envelope"): (1, "provider incident fields or the fixed salvage template are stamped in progress_meta after projecting the row; legacy free-form provider text stays literal. test_child_terminal_incident_placement exercises the fixed receipt."),
    ("supervisor/events_schedule_task.py", "_admit_scheduled_payload", "call"): (1, "forwards the schedule event's own progress_meta."),
    ("supervisor/events_task_done.py", "_finish_task_done_dispatch.notice", "call"): (1, "forwards the enclosing dispatch's progress_meta after its subagent_finished phrase was added."),
    ("supervisor/events_project_routing.py", "_notify_host_initiated_refusal", "call"): (1, "forwards the refusal event's own progress_meta."),
    ("ouroboros/delegate_feed.py", "publisher.emit", "envelope"): (1, "the delegated-run feed frame carries the counted callback's meta (host_progress card feed); no new text."),
    ("ouroboros/pause_notices.py", "reconcile_pause_notices", "call"): (1, "re-broadcasts the stored pause event's own fields; the pause producer owns the notice."),
    ("supervisor/events_subagent_admission.py", "_send_subagent_rejection", "call"): (1, "mixed: the known fallback sentence is typed via said; the wide child diagnostic-only branch uses a dedicated typed subagent_event projection, never composed detail."),
    ("supervisor/events_runtime_controls.py", "_handle_toggle_evolution._notify", "call"): (1, "the toggle's notice wrapper send: forwards said as progress_meta when provided; its callers are census-checked as wrapper sites."),
    ("ouroboros/server_owner_routing.py", "_owner_evolution_stop", "call"): (1, "forwards each (line, meta) pair from evolution_stop_notices."),
    ("ouroboros/server_maintenance.py", "_startup_review_pool_notice", "call"): (1, "template on failure or environment override; success carries a literal before/after inventory and rollback recipe."),
    ("ouroboros/merge_receipts.py", "_publish", "envelope"): (1, "merge receipt card row carries the publication facts and evidence lines."),
    ("ouroboros/body_adoption.py", "_publish_on_task", "envelope"): (1, "body adoption receipt carries the task's exact Git and adoption facts."),
    ("supervisor/evolution_cleanup.py", "_owe_card_row", "envelope"): (1, "cleanup receipt lists actual removed files and derives its delivery identity from the text."),
    ("ouroboros/remote_engines.py", "before_next_generation", "call"): (1, "downgrade report includes per-engine Stop, lease and closure outcomes."),
    ("ouroboros/historical_retirement.py", "deliver_receipt", "call"): (1, "one historical retirement report includes raw refusal buckets and counts."),
    ("ouroboros/delegate_result_taken.py", "deliver_receipt", "call"): (1, "engine acknowledgement receipt includes unknown and refusal breakdowns."),
    ("ouroboros/project_handoff.py", "_receipt_state", "envelope"): (1, "specialized project_handoff projection, rendered by the work portal."),
    ("ouroboros/project_dialogue.py", "project_completion_delivery_outcome", "envelope"): (1, "completion mirror preserves the outcome and original answer/reason; the work portal owns its wording."),
    ("ouroboros/project_dialogue.py", "announce_project_started", "envelope"): (1, "specialized project_started row; the work portal renders its project link and name."),
}

# Dict carriers a chat-type scan misses (no ``type`` key): echo metadata, read-side
# projections of stored rows, hold/pause checkpoint payloads. Each is counted with its
# reason; a new one is red until placed here or given a notice.
TYPED_ROW_CARRIERS = {
    ("supervisor/message_ingress.py", "handle_web_message", "typed_row"): (1, "call_open echo: the accepted host call opening's own metadata (the row itself is the excepted echo envelope)."),
    ("ouroboros/gateway/host_project_notice.py", "_deliver", "typed_row"): (1, "project_notice typed projection: the program's signed words (SIGNED_HOST_TYPES)."),
    ("ouroboros/gateway/task_model_wait.py", "history_wait_row", "typed_row"): (1, "read-side wait projection with empty text; no new words."),
    ("ouroboros/gateway/history.py", "_origin_fallback_rows", "typed_row"): (1, "read-side omission pointer with no prose; the phrase-built origin rows carry the notice."),
    ("ouroboros/gateway/history.py", "_annotate_terminal_task_truth", "typed_row"): (1, "read-side annotation of stored terminal facts; no new words."),
    ("ouroboros/gateway/history.py", "_active_lifecycle_row", "typed_row"): (1, "read-side projection forwarding the stored skill-lifecycle row's own text."),
    ("ouroboros/gateway/history_lineage.py", "_row", "typed_row"): (1, "read-side evidence row of a helper, without text: its ending is stored typed facts, its last line the helper's own words."),
    ("supervisor/events_chat_delivery.py", "bundled_rows._row", "typed_row"): (1, "bundled custody rows carry the bundler's text and row facts; the answer's notice stays with the answer row."),
    ("ouroboros/project_dialogue.py", "project_question_pointer", "typed_row"): (1, "pointer to the model's question; its wording stays authored."),
    ("ouroboros/owner_pause.py", "wait_member_fence.publish", "typed_row"): (1, "control-store wait checkpoint; the checkpoint's kind and phase drive the card."),
    ("ouroboros/_usage_wait.py", "_hold", "typed_row"): (1, "Admission wait checkpoint. Its kind and phase drive the card."),
    ("ouroboros/safety_records.py", "safety_check_wait.say", "typed_row"): (1, "Safety wait checkpoint; its kind and phase drive the card."),
    ("ouroboros/tools/service_stop.py", "publish_stop", "typed_row"): (1, "service stop checkpoint; the card displays its custody payload."),
}

# Direct progress-channel call sites per file: the turn's narration and host progress lines
# (card rows, not room prose). A new direct call is red until placed here with its reason, so
# it is a placement decision, not an accident.
PROGRESS_SITES = {
    "ouroboros/agent.py": (2, "the live progress wrapper and the deep self-review start line; TaskProgress selects the voice"),
    "ouroboros/deep_self_review.py": (2, "host narration lines with dynamic counts"),
    "ouroboros/delegate_hold.py": (2, "hold round-top host notes"),
    "ouroboros/delegate_plan.py": (1, "plan implementation authorization on the initiating task's timeline"),
    "ouroboros/delegate_progress.py": (1, "forwards the observed engine activity with structured progress facts"),
    "ouroboros/density_probe.py": (5, "raw probe outcome lines"),
    "ouroboros/failure_classification.py": (1, "the fallback announcer's typed attempt line"),
    "ouroboros/live_context_view.py": (1, "the work-room shortfall evidence line"),
    "ouroboros/loop.py": (1, "host reason for closing a helper's retry at admission after its work finished"),
    "ouroboros/loop_budget.py": (1, "the host's lost-answer count and cost notice on a no-call ending"),
    "ouroboros/loop_delivery.py": (1, "an owner follow-up reopened the sealed task, frozen str"),
    "ouroboros/loop_forced_finalization.py": (1, "the plan-review gate line, frozen str"),
    "ouroboros/loop_messages.py": (2, "the model's own round narration and reasoning display (narration=True)"),
    "ouroboros/loop_model_call.py": (2, "fallback adoption and refusal when no route is asked"),
    "ouroboros/loop_output_exhaustion.py": (1, "the output-exhaustion notice"),
    "ouroboros/loop_round_limits.py": (4, "context-view-kept notes, frozen str"),
    "ouroboros/loop_transport.py": (8, "connection/redial/wait and lost-answer notes, frozen str with dynamic times and counts; those the asking chat may hear go through reply_wait.say"),
    "ouroboros/peer_letters.py": (2, "a warning without the Safety audit and a refusal when the place holds delivery"),
    "ouroboros/place_projection.py": (1, "thread card's delivery and custody facts; line for text-only readers"),
    "ouroboros/preflight_runner.py": (2, "preflight admission wait for the task that asked, with caller-specific observations; the repeats of red tests, why the gate takes longer, frozen str"),
    "ouroboros/primary_route_observation.py": (6, "fallback holds, unsent routes, refusals and the last attempt, with the reported cause"),
    "ouroboros/reply_wait.py": (2, "what an awaited reply waits for, a typed notice for the chat that asked, and say, which carries the outage notes that chat may hear"),
    "ouroboros/review_custody.py": (1, "seat execution phase projected onto the review's work card"),
    "ouroboros/review_seat_outcome.py": (1, "the seat produced bytes; the verdict is not inferred"),
    "ouroboros/transcript_prefix.py": (1, "per-task history retirement counts, stable card row identity"),
    "ouroboros/vision_routing.py": (1, "image retry outcome with model name, raw refusal or retry diagnosis"),
    "ouroboros/tools/commit_gate.py": (8, "review/preflight progress lines"),
    "ouroboros/tools/git.py": (2, "git tool progress lines"),
    "ouroboros/tools/plan_ask.py": (1, "plan ask progress line"),
    "ouroboros/tools/review_admission.py": (1, "review admission probe lines"),
    "ouroboros/tools/review_collection.py": (1, "review collection progress line"),
    "ouroboros/tools/search.py": (1, "_search_progress, which carries every start, attempt, fallback and outcome line"),
    "ouroboros/tools/services.py": (1, "service advice progress line"),
    "ouroboros/tools/shell_outputs.py": (1, "output baseline warning line"),
    "ouroboros/tools/skill_publish.py": (2, "skill publish progress lines"),
}

# Count the callers as well as the forwarding send; both can break the carrier.
# (defining path, callee): (sites across supported call forms, metadata parameter, position)
# For request_finalization_grace only custom toasts carry caller-owned words.
WRAPPER_SENDERS = {
    ("server.py", "reply"): (13, "said", 2),
    ("ouroboros/server_restart.py", "reply"): (1, "said", 2),
    ("supervisor/events_runtime_controls.py", "_notify"): (7, "said", 1),
    ("ouroboros/llm_substitution.py", "_enqueue_owner_route_notice"): (2, "notice_fields", None),
    ("ouroboros/gateway/ws.py", "_initialization_notice"): (5, "said", None),  # includes a malformed letter Reply
    ("supervisor/events_subagent_admission.py", "_send_subagent_rejection"): (1, "said", None),
    ("supervisor/task_reaper.py", "request_finalization_grace"): (2, "toast", None),
}
WRAPPER_NAMES = {name for _path, name in WRAPPER_SENDERS}
WRAPPER_MODULES = {path.removesuffix(".py").replace("/", ".") for path, _name in WRAPPER_SENDERS}
# A missing metadata argument is expected only on these literal branches.
# (path, enclosing function, callee): (sites, reason)
BARE_WRAPPER_CALLS = {
    ("server.py", "_handle_bridge_update_batch", "reply"): (3, "/bg start or stop, /bg status, and /status return shared str-only reports."),
    ("ouroboros/llm_substitution.py", "announce_capability_refusal", "_enqueue_owner_route_notice"): (1, "literal provider diagnostic; API connection refusals carry a phrase through the other caller."),
}

UPGRADE_PRODUCERS = {
    "optional_bounds_notice", "command_timeout_notice", "review_enforcement_notice",
    "processing_preference_retired_notice", "model_cap_notice", "subagent_cap_notice", "wake_max_notice",
    "fileless_coverage_notice", "legacy_memory_notice", "light_local_notice", "subscription_roles_notice",
}
UPGRADE_PATH = "ouroboros/upgrade_notices.py"


def _literal_values(node, constants):
    if isinstance(node, ast.Constant):
        return {node.value} if isinstance(node.value, str) else set()
    if isinstance(node, ast.Name):
        return constants.get(node.id, set())
    if isinstance(node, ast.IfExp):
        return _literal_values(node.body, constants) | _literal_values(node.orelse, constants)
    return set()


def _call_name(node):
    return getattr(node.func, "attr", None) or getattr(node.func, "id", None) or ""


def _resolved_send_name(func):
    """A send name even when resolved through ``getattr(x, "send_with_budget", fallback)`` (budget_resume)."""
    name = getattr(func, "attr", None) or getattr(func, "id", None)
    if name:
        return name
    if (isinstance(func, ast.Call) and _call_name(func) == "getattr" and len(func.args) >= 2):
        second = func.args[1]  # getattr(object, name, default): the name is the second argument
        if isinstance(second, ast.Constant) and isinstance(second.value, str):
            return second.value
    return ""


_SLOT = re.compile(r"\{[^{}]*\}")


def _slot_only(template):
    """A template with no host words outside its slots gives a translator nothing to translate."""
    return not any(char.isalnum() for char in _SLOT.sub("", template))


def _template_values(node, constants, unresolved):
    """Finite inline string choices; collect each unresolved fragment of eager composition."""
    if isinstance(node, ast.IfExp):
        return (_template_values(node.body, constants, unresolved)
                | _template_values(node.orelse, constants, unresolved))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        parts = (node.left, node.right)
    elif isinstance(node, ast.JoinedStr):
        parts = node.values
    elif isinstance(node, ast.FormattedValue) and node.conversion == -1 and node.format_spec is None:
        return _template_values(node.value, constants, unresolved)
    else:
        if values := _literal_values(node, constants):
            return values
        unresolved.add(ast.unparse(node))
        return set()
    choices = {""}
    for part in parts:
        suffixes = _template_values(part, constants, unresolved)
        if len(choices) * len(suffixes) > 64:
            unresolved.add(ast.unparse(node))
            return set()
        choices = {left + right for left in choices for right in suffixes}
    return choices


def _template_issues(template, constants, *, fixed=False, part=False):
    if isinstance(template, ast.IfExp):
        yield from _template_issues(template.body, constants, fixed=fixed, part=part)
        yield from _template_issues(template.orelse, constants, fixed=fixed, part=part)
        return
    if isinstance(template, ast.BoolOp):
        for branch in template.values:
            yield from _template_issues(branch, constants, fixed=fixed, part=part)
        return
    # Leave named catalog lookups and wrapper arguments to the producer audit.
    # Here the caller assembles a key before the notice API can separate values.
    if (isinstance(template, (ast.BinOp, ast.JoinedStr)) or
            isinstance(template, ast.Call) and _call_name(template) in {"format", "format_map", "join", "str", "repr"}):
        unresolved = set()
        words = _template_values(template, constants, unresolved)
        for expression in sorted(unresolved):
            yield "computed", expression
    else:
        words = _literal_values(template, constants)
        if fixed and not words:
            yield "computed", ast.unparse(template)
    for phrase in sorted(words):
        if not part and _slot_only(phrase):
            yield "slot-only", phrase


def _local_choices(value):
    """Only fully literal choices can substitute as fragments of another template."""
    if isinstance(value, ast.IfExp):
        left, right = _local_choices(value.body), _local_choices(value.orelse)
        return left | right if left and right else set()
    return _literal_values(value, {})


def _part_templates(parts):
    """Inline composed clauses, including optional spreads; opaque collections remain producer review."""
    if isinstance(parts, ast.IfExp):
        yield from _part_templates(parts.body)
        yield from _part_templates(parts.orelse)
    elif isinstance(parts, ast.BinOp) and isinstance(parts.op, ast.Add):
        yield from _part_templates(parts.left)
        yield from _part_templates(parts.right)
    elif isinstance(parts, (ast.List, ast.Tuple)):
        for clause in parts.elts:
            if isinstance(clause, ast.Starred):
                yield from _part_templates(clause.value)
            elif isinstance(clause, ast.Dict) and (template := _dict_fields(clause).get("template")) is not None:
                yield template


def _keywords(node):
    return {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}


def _dict_fields(node):
    return {key.value: value for key, value in zip(node.keys, node.values)
            if isinstance(key, ast.Constant) and isinstance(key.value, str)}


def _notice_value(value, names):
    if isinstance(value, ast.Dict):
        fields = _dict_fields(value)
        return ("code" in fields and not (isinstance(fields["code"], ast.Constant) and not fields["code"].value)
                or any(key is None and _notice_value(item, names) for key, item in zip(value.keys, value.values)))
    return (isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name) and value.value.id in names
            and isinstance(value.slice, ast.Constant) and value.slice.value == "notice"
            or isinstance(value, ast.Call) and _call_name(value) == "notice")


def _has_notice(value, names):
    if isinstance(value, ast.Name):
        return value.id in names
    if isinstance(value, ast.Call):
        name = _call_name(value)
        return (name in META_CALLS | KWARG_CALLS
                or (name == "carried" and len(value.args) == 2 and _has_notice(value.args[1], names)))
    if isinstance(value, ast.Dict):
        mapping = _dict_fields(value)
        if "progress_meta" in mapping and _has_notice(mapping["progress_meta"], names):
            return True
        return (_notice_value(mapping.get("notice"), names)
                or any(key is None and _has_notice(item, names) for key, item in zip(value.keys, value.values)))
    if isinstance(value, ast.IfExp):
        return _has_notice(value.body, names) and _has_notice(value.orelse, names)
    return False


def _returns_pair(value):
    if isinstance(value, ast.IfExp):
        # A false branch, e.g. an absent scheduled-refusal message, emits no row.
        return _returns_pair(value.body) and (
            _returns_pair(value.orelse) or
            (isinstance(value.orelse, ast.Tuple) and len(value.orelse.elts) == 2
             and isinstance(value.orelse.elts[0], ast.Constant) and value.orelse.elts[0].value == ""
             and isinstance(value.orelse.elts[1], ast.Dict) and not value.orelse.elts[1].keys))
    return isinstance(value, ast.Call) and _call_name(value) in NOTICE_PAIRS


def _progress_source(value, aliases):
    if isinstance(value, ast.IfExp):
        return _progress_source(value.body, aliases) or _progress_source(value.orelse, aliases)
    if isinstance(value, ast.BoolOp) and isinstance(value.op, ast.Or):
        return any(_progress_source(item, aliases) for item in value.values)
    name = _resolved_send_name(value)
    return name in PROGRESS_CHANNEL or name in aliases


def scan_file(source):
    """One AST pass per file: (sites, constants, emits, template_issues, notice_names).

    sites: (function, shape, line, fields) — "call" sends, "envelope" chat/send_message
    dicts and literal updates to a setdefault chat envelope, "typed_row" dicts
    with role/system_type but no chat type. emits: direct and local progress
    aliases. template_issues: (function, line, kind, expression) for a template
    with no host words or with an unproven inline fragment. notice_names: scope -> names bound there to a host_notice
    construct (``text, said = phrase(...)`` binds the last element, as fields does).
    Fails on invalid syntax, never skips.
    """
    tree = parse(source)
    constants = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    constants[target.id] = _literal_values(node.value, {})
    sites, emits, template_issues, notice_names = [], [], [], {}

    class Visitor(ast.NodeVisitor):
        scope = ()
        upgrade_pair_name = ""
        branch = 0

        def __init__(self):
            self.progress_aliases = set()
            self.chat_defaults = set()
            self.imports = {}
            self.local_choices = {}

        @property
        def name(self):
            return ".".join(self.scope)

        def bind(self, name):
            notice_names.setdefault(self.name, set()).add(name)

        def visit_scope(self, node):
            previous = self.scope
            prior = self.progress_aliases, self.chat_defaults, self.imports, self.local_choices, self.branch
            self.scope = (*previous, node.name)
            self.progress_aliases, self.chat_defaults, self.imports = set(), set(), self.imports.copy()
            self.local_choices, self.branch = {}, 0
            self.generic_visit(node)
            self.progress_aliases, self.chat_defaults, self.imports, self.local_choices, self.branch = prior
            self.scope = previous

        visit_FunctionDef = visit_scope
        visit_AsyncFunctionDef = visit_scope
        visit_ClassDef = visit_scope

        def visit_Assign(self, node):
            for target in node.targets:
                self.assignment(target, node.value)
            self.generic_visit(node)

        def visit_AnnAssign(self, node):
            self.assignment(node.target, node.value)
            self.generic_visit(node)

        visit_NamedExpr = visit_AnnAssign

        def visit_If(self, node):
            self.visit(node.test)
            self.branch += 1
            for statement in (*node.body, *node.orelse):
                self.visit(statement)
            self.branch -= 1

        def visit_AugAssign(self, node):
            if isinstance(node.target, ast.Name):
                previous = self.local_choices.get(node.target.id) or node.target
                self.assignment(node.target, ast.BinOp(left=previous, op=node.op, right=node.value))
            self.generic_visit(node)

        def assignment(self, target, value):
            if isinstance(target, ast.Name):
                if self.branch and (previous := self.local_choices.get(target.id)) is not None and value is not None:
                    # Keep both syntactic alternatives; this is a tripwire, not a control-flow proof.
                    value_choice = ast.IfExp(test=ast.Constant(value=True), body=previous, orelse=value)
                else:
                    value_choice = value
                self.local_choices[target.id] = value_choice
                if _progress_source(value, self.progress_aliases):
                    self.progress_aliases.add(target.id)
                else:
                    self.progress_aliases.discard(target.id)
                self.chat_defaults.discard(target.id)
                if isinstance(value, ast.Dict):
                    value.row_binding = target.id
                if _has_notice(value, notice_names.get(self.name, ())):
                    self.bind(target.id)
                if self.name == "startup_upgrade_notices" and target.id == "text" and not (
                        isinstance(value, ast.Constant) and value.value == ""):
                    self.upgrade_pair_name = self.upgrade_pair(value)
            elif isinstance(target, ast.Tuple):
                for item in target.elts:
                    if isinstance(item, ast.Name):
                        self.local_choices[item.id] = None
                if len(target.elts) == 2 and isinstance(target.elts[1], ast.Name) and _returns_pair(value):
                    self.bind(target.elts[1].id)

        def visit_ImportFrom(self, node):
            if node.module and not node.level:
                for item in node.names:
                    qualified = f"{node.module}.{item.name}"
                    if (qualified in WRAPPER_MODULES or qualified == NOTICE_MODULE
                            or node.module in WRAPPER_MODULES and item.name in WRAPPER_NAMES
                            or node.module == NOTICE_MODULE and item.name in TEMPLATE_CARRIERS
                            or qualified == f"{REFUSAL_MODULE}.ConversationRefusal"):
                        self.imports[item.asname or item.name] = qualified

        def visit_Import(self, node):
            for item in node.names:
                if item.name in WRAPPER_MODULES or item.name == NOTICE_MODULE:
                    self.imports[item.asname or item.name] = item.name

        def wrapper(self, func):
            if isinstance(func, ast.Name):
                qualified = self.imports.get(func.id, func.id)
            elif isinstance(func, ast.Attribute) and func.attr in WRAPPER_NAMES:
                receiver = ast.unparse(func.value)
                qualified = f"{self.imports.get(receiver, receiver)}.{func.attr}"
            else:
                return None
            module, _, name = qualified.rpartition(".")
            if name in WRAPPER_NAMES:
                return (module.replace(".", "/") + ".py" if module in WRAPPER_MODULES else "", name)
            return None

        @staticmethod
        def upgrade_pair(value):
            if not isinstance(value, ast.Call) or _call_name(value) not in UPGRADE_PRODUCERS:
                return ""
            flag = _keywords(value).get("said")
            return _call_name(value) if isinstance(flag, ast.Constant) and flag.value is True else ""

        def visit_Call(self, node):
            name = _resolved_send_name(node.func)
            qual = self.name
            if name in ("send_message", "send_with_budget", "_send_progress"):
                fields = _keywords(node)
                fields["_spreads"] = [kw.value for kw in node.keywords if kw.arg is None]
                words = fields.get("text", node.args[1] if len(node.args) > 1 else None)
                fields["_sent_words"] = self.local_choices.get(words.id, words) if isinstance(words, ast.Name) else words
                sites.append((qual, "call", node.lineno, fields))
            if wrapper := self.wrapper(node.func):
                sites.append((qual, "wrapper", node.lineno, {"_call": node, "_wrapper": wrapper}))
            receiver = getattr(node.func, "value", None)
            if isinstance(receiver, ast.Name):
                # The settings producer appends each clause separately. Keep the same
                # list expression that _part_templates already inspects for +=.
                if (name == "append" and len(node.args) == 1 and isinstance(node.args[0], ast.Dict)
                        and "template" in _dict_fields(node.args[0])
                        and (parts := self.local_choices.get(receiver.id)) is not None):
                    self.local_choices[receiver.id] = ast.BinOp(
                        left=parts, op=ast.Add(), right=ast.List(elts=node.args, ctx=ast.Load()))
                if name == "setdefault" and len(node.args) == 2 and _literal_values(node.args[0], constants) == {"type"}:
                    if _literal_values(node.args[1], constants) & {"chat", "send_message"}:
                        self.chat_defaults.add(receiver.id)
                if name == "update" and len(node.args) == 1:
                    if isinstance(node.args[0], ast.Dict) and receiver.id in self.chat_defaults:
                        node.args[0].chat_update = True
                    if _has_notice(node.args[0], notice_names.get(qual, ())):
                        self.bind(receiver.id)
            if name == "low_start_episode" and len(node.args) == 5 and isinstance(cb := node.args[4], ast.Lambda):
                if len(cb.args.args) == 2:
                    self.bind(cb.args.args[1].arg)  # callback(text, notice_meta) is the episode contract
            if (qual == "startup_upgrade_notices" and name == "append"
                    and isinstance(getattr(node.func, "value", None), ast.Name) and node.func.value.id == "owed"):
                row = node.args[0] if len(node.args) == 1 else None
                parts = row.elts if isinstance(row, ast.Tuple) else ()
                pair = parts[1] if len(parts) == 3 else None
                producer = (self.upgrade_pair_name if isinstance(pair, ast.Name) and pair.id == "text"
                            else self.upgrade_pair(pair))
                fields = {"_producer": producer}
                sites.append((qual, "upgrade", node.lineno, fields))
            if name in PROGRESS_CHANNEL or (isinstance(node.func, ast.Name) and name in self.progress_aliases):
                emits.append((qual, node.lineno))
            qualified = self.imports.get(name, "") if isinstance(node.func, ast.Name) else ""
            module, _, imported = qualified.rpartition(".")
            carrier = imported if module in (NOTICE_MODULE, REFUSAL_MODULE) else name
            if carrier in TEMPLATE_CARRIERS:
                kwargs = _keywords(node)
                template = kwargs.get("template")
                pos = TEMPLATE_CARRIERS[carrier]
                if template is None and pos is not None and len(node.args) > pos:
                    template = node.args[pos]
                parts = kwargs.get("parts")
                if parts is None and carrier == "composed" and len(node.args) > 1:
                    parts = node.args[1]
                if self.scope and isinstance(parts, ast.Name):
                    parts = self.local_choices.get(parts.id)
                clauses = [(item, True) for item in _part_templates(parts)]
                if template is not None:
                    clauses.append((template, carrier in PART_CARRIERS))
                if clauses:
                    locals_ = self.local_choices if self.scope else {}
                    choices = {**constants, **{key: _local_choices(value) for key, value in locals_.items()}}
                    issues = set()
                    for clause, part in clauses:
                        if isinstance(clause, ast.Name):
                            assigned = locals_.get(clause.id)
                            if isinstance(assigned, (ast.BinOp, ast.JoinedStr, ast.Call, ast.IfExp, ast.BoolOp)):
                                clause = assigned
                        issues.update(_template_issues(clause, choices, fixed=carrier == "ConversationRefusal", part=part))
                    template_issues.extend((qual, node.lineno, kind, expression)
                                           for kind, expression in sorted(issues))
            self.generic_visit(node)

        def visit_Dict(self, node):
            keys = [key.value for key in node.keys
                    if isinstance(key, ast.Constant) and isinstance(key.value, str)]
            chat_update = getattr(node, "chat_update", False)
            if "type" in keys or "role" in keys or chat_update:
                fields = _dict_fields(node)
                fields["_spreads"] = [item for key, item in zip(node.keys, node.values) if key is None]
                fields["_bound"] = getattr(node, "row_binding", None)
                words = fields.get("text", fields.get("content"))
                fields["_sent_words"] = self.local_choices.get(words.id, words) if isinstance(words, ast.Name) else words
                if chat_update:
                    # Only a literal conditional spread onto the existing envelope; a generic dict update is not a send.
                    for spread in fields["_spreads"]:
                        if isinstance(spread, ast.IfExp) and isinstance(spread.body, ast.Dict) and (
                                isinstance(spread.orelse, ast.Dict) and not spread.orelse.keys):
                            if "system_type" in (stamp := _dict_fields(spread.body)):
                                fields.setdefault("system_type", stamp["system_type"])
                update = chat_update and ("system_type" in fields or "role" in fields)
                if update or _literal_values(fields.get("type"), constants) & {"chat", "send_message"}:
                    sites.append((self.name, "envelope", node.lineno, fields))
                elif (_literal_values(fields.get("role"), constants) == {"system"}
                        and _literal_values(fields.get("system_type"), constants) - {""}):
                    sites.append((self.name, "typed_row", node.lineno, fields))
            self.generic_visit(node)

    collecting = gc.isenabled()
    gc.disable()  # the pass holds one tree at a time; the collector is the scan's real cost
    try:
        Visitor().visit(tree)
    finally:
        if collecting:
            gc.enable()
    return sites, constants, emits, template_issues, notice_names


def voice_sites(source):
    """Yield (function, shape, line, fields); fail on invalid syntax, never skip."""
    sites, constants, _emits, _slot_only, _names = scan_file(source)
    return [site for site in sites if site[1] in ("call", "envelope")], constants


def unstamped_records(facts, exceptions):
    """The stamp tripwire over scanned facts (call/envelope shapes only)."""
    violations, observed = [], Counter()
    for path, (sites, constants, _emits, _slot_only, _names) in facts.items():
        for function, shape, line, fields in sites:
            if shape not in ("call", "envelope"):
                continue
            key = (path, function, shape)
            # Count EVERY occurrence, including stamped ones: adding a sibling
            # inside a transport cannot inherit an existing exception.
            if key in exceptions:
                observed[key] += 1
                continue
            role = _literal_values(fields.get("role"), constants)
            kind = _literal_values(fields.get("system_type"), constants)
            if role == {"user"}:
                continue  # owner ingress/echo, not agent or host speech
            if role != {"system"} or not kind or "" in kind:
                violations.append(f"{path}:{line} {function} ({shape})")
    for key, (count, reason) in exceptions.items():
        if observed[key] != count or not reason.strip():
            violations.append(f"exception {key}: expected {count}, observed {observed[key]}")
    return violations


def unstamped_sites(sources, exceptions):
    return unstamped_records({path: scan_file(source) for path, source in sources.items()},
                             exceptions)


def _runtime_paths():
    return [REPO / "server.py", *(REPO / "ouroboros").rglob("*.py"), *(REPO / "supervisor").rglob("*.py")]


@functools.lru_cache(maxsize=1)
def _live_facts():
    """One disk read and one AST pass shared by every live census here.

    Scan even sources with no stamp or send name: an untyped chat frame can consist
    solely of a type and content. Cache the site facts, not entire modules.
    """
    return {path.relative_to(REPO).as_posix(): scan_file(path.read_text(encoding="utf-8"))
            for path in _runtime_paths()}


def test_all_runtime_chat_producers_declare_authorship():
    assert not (missing := unstamped_records(_live_facts(), EXCEPTIONS)), (
        f"Chat sites need role='system' AND a nonempty system_type, or an exact "
        f"reasoned model/transport exception: {missing}")


@pytest.mark.parametrize("call", [
    'send_with_budget(1, "host")',
    'bridge.send_message(1, "host", system_type="notice")',
    'frame = {"type":"chat", "role":"assistant", "content":"host"}',
    '_send_progress(1, "host", is_progress=True)',
])
def test_a_new_unstamped_site_is_red(call):
    assert unstamped_sites({"new.py": "def emit():\n    " + call}, {})


def test_a_new_file_with_only_an_unstamped_chat_frame_reaches_the_live_scan(tmp_path, monkeypatch):
    module = tmp_path / "first.py"
    module.write_text('frame = {"type": "chat", "content": "Saved"}\n', encoding="utf-8")
    monkeypatch.setitem(globals(), "REPO", tmp_path)
    monkeypatch.setitem(globals(), "_runtime_paths", lambda: [module])
    assert unstamped_records(_live_facts.__wrapped__(), {}) == ["first.py:1  (envelope)"]


def test_stamps_constants_and_owner_echo_are_positive_paths():
    source = '''KIND = "notice"
def emit():
    ctx.send_with_budget(1, "host", role="system", system_type=KIND)
    q.put({"type":"send_message", "role":"system", "system_type":"notice"})
    frame = {"type":"photo" if image else "chat", "role":"user"}
'''
    assert not unstamped_sites({"new.py": source}, {})


def test_exceptions_are_counted_and_stale_rows_fail():
    exceptions = {("new.py", "relay", "call"): (1, "Forwards model text")}
    source = 'def relay():\n    bridge.send_message(1, text)\n'
    assert not unstamped_sites({"new.py": source}, exceptions)
    assert unstamped_sites({"new.py": source + '    bridge.send_message(1, "host")\n'}, exceptions)
    assert unstamped_sites({"new.py": ""}, exceptions)


# --- the translatable-host-row tripwire (#5639) --------------------------------------------------

def _site_has_notice(fields, names):
    return (fields.get("_bound") in names
            or _notice_value(fields.get("notice"), names)
            or _has_notice(fields.get("progress_meta"), names)
            or any(_has_notice(value, names) for value in fields.get("_spreads", ())))


def _command_triple(value, names):
    if isinstance(value, ast.IfExp):
        return _command_triple(value.body, names) and _command_triple(value.orelse, names)
    if isinstance(value, ast.Call):
        name = _call_name(value)
        if name == "command_line":
            return len(value.args) >= 4
        if name == "_owner_evolution_stop":
            flag = _keywords(value).get("said")
            return isinstance(flag, ast.Constant) and flag.value is True
    if isinstance(value, ast.Tuple) and len(value.elts) == 3:
        return _has_notice(value.elts[2], names)
    return False


def _wrapper_has_notice(call, parameter, pos, names, *, name):
    kwargs = _keywords(call)
    if name == "_initialization_notice" and "reason" not in kwargs and not any(kw.arg is None for kw in call.keywords):
        return True  # the fixed template comes from WS_NOTICE_TEMPLATES, not from the caller
    if parameter == "toast":
        # With no toast, the callee owns the fixed fallback and control_text only reaches the mailbox.
        toast = kwargs.get("toast")
        return isinstance(toast, ast.Tuple) and len(toast.elts) == 2 and _has_notice(toast.elts[1], names)
    if parameter in kwargs:
        return _has_notice(kwargs[parameter], names)
    if pos is not None and len(call.args) > pos:
        return _has_notice(call.args[pos], names)
    return pos == 2 and len(call.args) == 1 and isinstance(call.args[0], ast.Starred) and (
        _command_triple(call.args[0].value, names))


def _count_errors(label, observed, expected):
    return [f"{label} {key}: expected {count}, observed {observed[key]}"
            for key, (count, reason) in expected.items() if count != observed[key] or not reason.strip()]


def notice_violations(facts, *, authored=AUTHORED_HOST_TEXT, dynamic=DYNAMIC_META_CARRIERS,
                      typed=TYPED_ROW_CARRIERS, wrappers=WRAPPER_SENDERS, bare_wrappers=BARE_WRAPPER_CALLS,
                      exceptions=EXCEPTIONS):
    violations, observed, observed_wrappers, bare_calls = [], Counter(), Counter(), Counter()
    for path, (sites, constants, _emits, _slot_only, notice_names) in facts.items():
        upgrades = Counter()
        for function, shape, line, fields in sites:
            names = notice_names.get(function, ())
            where = f"{path}:{line} {function}"
            if shape == "upgrade":
                if producer := fields.get("_producer"):
                    upgrades[producer] += 1
                else:
                    violations.append(f"{where}: upgrade entry needs a notice pair (said=True)")
                continue
            if shape == "wrapper":
                module, name = fields["_wrapper"]
                owner = (module or path, name)
                if owner in wrappers:
                    _count, parameter, pos = wrappers[owner]
                    call = fields["_call"]
                    if parameter == "toast" and "toast" not in _keywords(call) and all(kw.arg for kw in call.keywords):
                        continue
                    observed_wrappers[owner] += 1
                    if not _wrapper_has_notice(call, parameter, pos, names, name=name):
                        key = (path, function, name)
                        if key in bare_wrappers:
                            bare_calls[key] += 1
                        else:
                            violations.append(f"{where} calls {name}() without {parameter}: pass the notice")
                continue
            role = _literal_values(fields.get("role"), constants)
            kind = _literal_values(fields.get("system_type"), constants) - {""}
            key = (path, function, shape)
            if key in exceptions or role == {"user"}:
                continue  # model/transport rows and owner echo: not host prose
            if role != {"system"} or not kind:
                continue  # the stamp tripwire above reports these
            if key in authored or key in dynamic or key in typed:
                observed[key] += 1
                continue
            if _site_has_notice(fields, names):
                continue
            problem = "bare typed carrier" if shape == "typed_row" else "bare host prose"
            violations.append(f"{where} ({shape}) {sorted(kind)}: {problem} without a notice")
        if path == UPGRADE_PATH:
            for name in sorted(UPGRADE_PRODUCERS):
                if upgrades[name] != 1:
                    violations.append(f"{path}: upgrade producer {name}: expected 1, observed {upgrades[name]}")
    for table in (authored, dynamic, typed):
        violations += _count_errors("notice exception", observed, table)
    violations += _count_errors("literal wrapper branch", bare_calls, bare_wrappers)
    for key, (count, _parameter, _pos) in wrappers.items():
        if observed_wrappers[key] != count:
            violations.append(f"wrapper sender {key}: expected {count}, observed {observed_wrappers[key]}")
    return violations


def test_every_stamped_host_row_carries_a_notice_or_an_exact_exception():
    assert not (missing := notice_violations(_live_facts())), (
        "A stamped System row carries host_notice.phrase/fields (constant template + values), or its "
        "words are someone else's in an exact counted exception; a literal progress_meta without a "
        f"notice is bare: {missing}")


def _explicit_code_only(node):
    """Shapes that visibly stamp just a code, step and diagnostic fields at this send."""
    if isinstance(node, ast.Dict):
        fields = _dict_fields(node)
        if {"template", "parts", "values"} & fields.keys():
            return None
        return _explicit_code_only(fields["notice"]) if "notice" in fields else fields.get("code")
    if isinstance(node, ast.Call):
        pos = {"notice": 0, "fields": 0, "with_notice": 1, "notice_meta": 1}.get(_call_name(node))
        if pos is not None and all(kw.arg in {"code", "step", "details", "instruction"} for kw in node.keywords):
            return node.args[pos] if len(node.args) > pos else _keywords(node).get("code")
    return None


def _code_only_send_errors(facts, fixed):
    errors = []
    for path, (sites, constants, _emits, _issues, _names) in facts.items():
        for function, shape, line, fields in sites:
            if shape not in ("call", "envelope") or _literal_values(fields.get("role"), constants) != {"system"}:
                continue
            code = set().union(*(_literal_values(_explicit_code_only(node), constants) for node in (
                fields.get("notice"), fields.get("progress_meta"), *fields.get("_spreads", ()))))
            if len(code) != 1:
                continue  # computed or forwarded metadata is still the producer's audit
            [name] = code
            words = fields.get("_sent_words")
            wrong = _literal_values(words, constants) - {""} - set(fixed.get(name, ()))
            if (isinstance(words, ast.Call) and _call_name(words) == "fixed_source" and words.args
                    and (_literal_values(words.args[0], constants) - {name} or name not in fixed)):
                wrong = {ast.unparse(words)}
            if wrong:
                errors.append(f"{path}:{line} {function}: code-only notice {name!r} lacks fixed source(s) {sorted(wrong)}")
    return errors


def test_explicit_code_only_host_sends_use_the_fixed_catalog():
    from ouroboros.host_notice import _fixed_phrases

    assert not (errors := _code_only_send_errors(_live_facts(), _fixed_phrases())), errors


@pytest.mark.parametrize("call", [
    'send_with_budget(1, WORDS, role="system", system_type="update", **with_notice(args, "c", details=raw))',
    'bridge.send_message(1, WORDS, role="system", system_type="update", progress_meta={"notice": notice("c")})',
    'emit({"type": "send_message", "role": "system", "system_type": "update", "text": WORDS, "notice": {"code": "c"}})',
])
def test_code_only_notice_guard_catches_phrase_and_code_drift(call):
    def errors(words):
        source = f"def work(raw):\n    WORDS = {words}\n    {call}\n"
        return _code_only_send_errors({"new.py": scan_file(source)}, {"c": ("Saved.",), "another": ("Saved.",)})

    assert not errors('"Saved."') and not errors('fixed_source("c")')
    assert errors('"Edited."') and errors('fixed_source("another")')
    assert not errors('raw')  # The guard doesn't classify arbitrary/diagnostic text into the catalog.


def _fixture_notices(source, *, path="new.py", **places):
    tables = dict(authored={}, dynamic={}, typed={}, wrappers={}, bare_wrappers={}, exceptions={})
    tables.update(places)
    return notice_violations({path: scan_file(source)}, **tables)


@pytest.mark.parametrize("source, red", [
    ('def emit():\n    send_with_budget(1, "x", role="system", system_type="restart_notice")\n', True),
    ('def emit():\n    send_with_budget(1, "x", role="system", system_type="restart_notice", progress_meta={})\n', True),
    ('def emit():\n    send_with_budget(1, "x", role="system", system_type="restart_notice", progress_meta={"card_row": True})\n', True),
    ('def emit():\n    text, said = phrase("c", "Saved {n} rows", n=3)\n'
     '    send_with_budget(1, text, role="system", system_type="restart_notice", progress_meta=said)\n', False),
    ('def emit():\n    send_with_budget(1, "x", role="system", system_type="restart_notice", progress_meta=fields("c"))\n', False),
    ('def emit():\n    send_with_budget(1, "x", role="system", system_type="restart_notice", '
     'progress_meta={"notice": {"code": "c"}})\n', False),
    ('def emit(candidate):\n    meta = {"notice": candidate}\n'
     '    send_with_budget(1, "x", role="system", system_type="restart_notice", progress_meta=meta)\n', True),
    ('def emit(candidate):\n    row = {"type": "chat", "role": "system", "system_type": "restart_notice", '
     '"notice": candidate["notice"]}\n', True),
    ('def emit():\n    _, said = phrase("c", "Saved")\n    row = {"type": "chat", "role": "system", '
     '"system_type": "restart_notice", "notice": said["notice"]}\n', False),
    ('def emit():\n    row = {"type": "chat", "role": "system", "system_type": "task_checkpoint", "text": "Waiting"}\n', True),
    ('def emit():\n    getattr(q, "send_with_budget", fallback)(1, "x", role="system", system_type="restart_notice")\n', True),
    ('def emit():\n    getattr(q, "send_with_budget", fallback)(1, "x", role="system", system_type="restart_notice", '
     'progress_meta=fields("c"))\n', False),
    ('def emit():\n    send_with_budget(1, "x", role="system", system_type="new_host_kind")\n', True),
    ('def emit():\n    send_with_budget(1, "x", role="system", system_type="reminder")\n', True),
    ('def emit():\n    send_with_budget(1, "x", **with_notice(answers, "c"), role="system", system_type="restart_notice")\n', False),
    ('def emit():\n    send_with_budget(1, "x", **carried(answers, None), role="system", system_type="restart_notice")\n', True),
])
def test_the_notice_contract_on_tiny_rows(source, red):
    violations = _fixture_notices(source)
    assert len(violations) == int(red)
    if red:
        assert "bare host prose without a notice" in violations[0]


def test_a_signed_type_passes_without_a_notice_but_only_as_long_as_its_counted_class_holds():
    source = 'def emit():\n    send_with_budget(1, "note", role="system", system_type="reminder")\n'
    key = ("new.py", "emit", "call")
    placed = {key: (1, "reminder author's own text")}
    assert _fixture_notices(source, authored=placed) == []
    assert _fixture_notices(source + source.splitlines(keepends=True)[1], authored=placed) == [
        f"notice exception {key}: expected 1, observed 2"]


def test_forwarded_meta_is_red_until_placed_with_its_reason():
    source = 'def forward():\n    send_with_budget(1, "x", role="system", system_type="restart_notice", progress_meta=meta)\n'
    key = ("new.py", "forward", "call")
    placed = {key: (1, "forwards the stored event's own meta")}
    assert _fixture_notices(source) == ["new.py:2 forward (call) ['restart_notice']: bare host prose without a notice"]
    assert _fixture_notices(source, dynamic=placed) == []
    assert _fixture_notices(source + source.splitlines(keepends=True)[1], dynamic=placed) == [
        f"notice exception {key}: expected 1, observed 2"]


def test_wrapper_callers_without_said_are_red_and_with_said_pass():
    table = {("new.py", "reply"): (1, "said", 2)}
    prefix = "def caller():\n    "
    for call in ('reply("done")', 'reply("done", "", None)', 'reply("done", "", {})',
                 'reply(*(command_line("", "", "c", "Done") if choice else ("done", "", None)))'):
        assert _fixture_notices(prefix + call, wrappers=table) == [
            "new.py:2 caller calls reply() without said: pass the notice"]
    for call in ('reply("done", "", fields("c"))', 'reply(*command_line("", "", "c", "Done"))'):
        assert _fixture_notices(prefix + call, wrappers=table) == []


@pytest.mark.parametrize("module, callee, arg, imported, call, carried", [
    ("ouroboros/llm_substitution.py", "_enqueue_owner_route_notice", "notice_fields",
     "from ouroboros.llm_substitution import _enqueue_owner_route_notice as send",
     'send(root=root, delivery_id="id", text="Ready"', ', notice_fields=fields("c")'),
    ("ouroboros/gateway/ws.py", "_initialization_notice", "said",
     "from ouroboros.gateway import ws",
     'ws._initialization_notice(reason="Busy"', ', said=fields("c")'),
    ("supervisor/events_subagent_admission.py", "_send_subagent_rejection", "said",
     "from supervisor.events_subagent_admission import _send_subagent_rejection",
     '_send_subagent_rejection(ctx, chat_id, detail="Busy"', ', said=fields("c")'),
    ("supervisor/task_reaper.py", "request_finalization_grace", "toast",
     "import supervisor.task_reaper as reaper",
     'reaper.request_finalization_grace(root, tid, reason, chat_id=1, stamp=0, toast=("Stop", ',
     'fields("c")'),
])
def test_explicit_imported_wrapper_checks_its_caller(module, callee, arg, imported, call, carried):
    prefix = f"{imported}\ndef caller():\n    {call}"
    suffix = ")\n"
    bare = ""
    if arg == "toast":
        bare, suffix = "{}", "))\n"
    wrappers = {(module, callee): (1, arg, None)}
    assert _fixture_notices(prefix + bare + suffix, wrappers=wrappers) == [
        f"new.py:3 caller calls {callee}() without {arg}: pass the notice"]
    assert _fixture_notices(prefix + carried + suffix, wrappers=wrappers) == []


def test_default_finalization_toast_and_exception_report_are_callee_owned():
    source = ('from supervisor.task_reaper import request_finalization_grace\n'
              'from supervisor.worker_chat_lane import _report_direct_chat_error\n'
              'def caller():\n'
              '    request_finalization_grace(root, tid, reason, chat_id=1, stamp=0, control_text="For the model")\n'
              '    _report_direct_chat_error(admitted, failure)\n')
    assert _fixture_notices(source) == []


def test_the_stop_receipt_carries_its_lines_and_is_bare_without_them():
    """The cancel_receipt producer is no counted exception: its envelope carries the receipt's lines
    (``lines_fields``), and the same live source without them, or with a literal ``progress_meta``, is red."""
    path, function = "supervisor/terminal_delivery.py", "build_unreviewed_salvage_event"
    assert not any((path, function, "envelope") in table for table in (
        EXCEPTIONS, AUTHORED_HOST_TEXT, DYNAMIC_META_CARRIERS, TYPED_ROW_CARRIERS))
    source = (REPO / path).read_text(encoding="utf-8")
    carrier = '"progress_meta": lines_fields("cancel_receipt", lines)'
    assert source.count(carrier) == 1
    own = {name: {key: value for key, value in table.items() if key[0] == path} for name, table in (
        ("authored", AUTHORED_HOST_TEXT), ("dynamic", DYNAMIC_META_CARRIERS), ("typed", TYPED_ROW_CARRIERS),
        ("exceptions", EXCEPTIONS))}
    assert _fixture_notices(source, path=path, **own) == []
    for bare in ('"progress_meta": {}', '"progress_meta": {"initiator": "owner"}', ""):
        found = _fixture_notices(source.replace(carrier, bare), path=path, **own)
        assert len(found) == 1 and f" {function} (envelope) ['cancel_receipt']: bare host prose" in found[0], found


def test_a_direct_frame_loses_its_notice_if_the_row_update_is_removed():
    source = ('def emit():\n    text, said = phrase("init", "Waiting")\n'
              '    row: dict = {"type": "chat", "role": "system", "system_type": "initialization_notice"}\n')
    assert _fixture_notices(source + "    row.update(said)\n") == []
    assert _fixture_notices(source) == ["new.py:3 emit (envelope) ['initialization_notice']: bare host prose without a notice"]


# --- only fixed host words belong in a translation template -------------------------------------

def _template_errors(facts, classified):
    errors, observed = [], Counter()
    for path, (_sites, _constants, _emits, issues, _names) in facts.items():
        for function, line, kind, expression in issues:
            key = (path, function, expression)
            if kind == "computed" and key in classified:
                observed[key] += 1
            else:
                errors.append(f"{path}:{line} {function}: {kind} template fragment {expression!r}; "
                              "use fixed host words with literal values/details outside the key")
    return errors + _count_errors("computed template fragment", observed, classified)


def test_no_live_template_uses_unclassified_computation_or_only_slots():
    assert not (errors := _template_errors(_live_facts(), TEMPLATE_FRAGMENTS)), errors


@pytest.mark.parametrize("call, red", [
    ('phrase("c", "{text}", text=sentence)', True),
    ('phrase("c", "{a} → {b}", a=1, b=2)', True),
    ('phrase("c", "{a}" + ": {b}", a=1, b=2)', True),
    ('phrase("c", "Saved" if ok else "{text}", text=sentence)', True),
    ('phrase("c", f"Failed: {exc}")', True),
    ('phrase("c", "Failed: " + str(exc))', True),
    ('phrase("c", template=f"Failed: {exc}")', True),
    ('phrase("c", str(exc))', True),
    ('fields("c", template="Failed: {}".format(exc))', True),
    ('with_notice(kwargs, "c", template="Failed: %s" % exc)', True),
    ('command_line("", "", "c", f"Failed: {exc}")', True),
    ('phrase("c", "Saved {n} rows", n=3)', False),
    ('phrase("c", template="Failed: {error}", error=str(exc))', False),
    ('phrase("c", "Saved " + ("{n} rows" if rows else "a file"), n=3)', False),
    ('phrase("c", f"Saved {{n}} row{\'s\' if many else \'\'}.", n=3)', False),
    ('notice("c", template="{n} saved", n=3)', False),
    ('host_notice.phrase("c", "Done.", )', False),
    # A clause of a notice's lines: fixed words with literal values; a mark or a sentence-holding slot may stand alone.
    ('clause(f"Task {tid} was stopped.")', True),
    ('clause("Stopped: " + str(exc))', True),
    ('clause("Task {task} was stopped.", task=tid)', False),
    ('clause("⚠️")', False),
    ('clause("{lead}", lead=sentence)', False),
])
def test_only_fixed_host_words_with_values_outside_the_key(call, red):
    assert bool(scan_file("def emit():\n    x = " + call + "\n")[3]) is red


def test_aliased_carrier_and_local_phrase_choices():
    imported = "from ouroboros.host_notice import phrase as say\n"
    body = ('def emit():\n    tail = "done" if ok else "saved"\n'
            '    return say("c", "Work " + tail)\n')
    assert not scan_file(imported + body)[3]
    assert scan_file(imported + body.replace('"done" if ok else "saved"', 'str(exc)'))[3] == [
        ("emit", 4, "computed", "tail")]


@pytest.mark.parametrize("rhs, fragment", [
    ('"Work " + str(exc)', "str(exc)"),
    ('f"Work {exc}"', "exc"),
    ('"Work {detail}"', None),
])
@pytest.mark.parametrize("call", ['phrase("stopped", key, detail=detail)', 'Refusal("stopped", key, detail=detail)'])
def test_local_notice_templates_and_refusals_keep_data_out_of_the_key(rhs, fragment, call):
    source = ('from supervisor.worker_chat_lane import ConversationRefusal as Refusal\n'
              f'def emit(exc):\n    key = {rhs}\n    detail = f"Raw: {{exc}}"\n    return {call}\n')
    assert scan_file(source)[3] == ([("emit", 5, "computed", fragment)] if fragment else [])


@pytest.mark.parametrize("lines", [
    '    return composed("c", [{"template": f"Error: {raw}"}])\n',
    '    return fields("c", parts=[*([{"template": "Error: " + raw}] if failed else [])])\n',
    '    parts = [{"template": "Effect happened."}]\n    parts += [{"template": f"Error: {raw}"}]\n'
    '    return composed("c", parts)\n',
    '    parts = []\n    if failed:\n        parts.append({"template": f"Error: {raw}"})\n'
    '    parts.append({"template": "Saved."})\n    return composed("c", parts)\n',
    '    key = "Error: "\n    key += raw\n    return phrase("c", key)\n',
    '    if failed:\n        key = "Error: " + raw\n    else:\n        key = "Ready"\n    return say("c", key)\n',
])
def test_local_template_construction_and_composed_parts_catch_dynamic_keys(lines):
    source = 'from ouroboros.host_notice import phrase as say\ndef send(raw, failed):\n' + lines
    assert [(kind, expression) for _func, _line, kind, expression in scan_file(source)[3]] == [("computed", "raw")]


def test_composed_parts_keep_constant_choices_and_slot_only_authored_fragments():
    source = '''def emit(raw, failed):
    if failed:
        key = "Error: {detail}."
    else:
        key = "Saved."
    parts = [{"template": key, "values": {"detail": raw}}]
    parts.append({"template": "Reason: {detail}.", "values": {"detail": f"Raw {raw}"}})
    parts.append({"template": "{author}", "values": {"author": raw}})
    return composed("c", parts)
'''
    assert not scan_file(source)[3]


def test_refusal_requires_fixed_words_at_its_producer():
    source = ('from supervisor import worker_chat_lane\n'
              'def emit(owner_text):\n    raise worker_chat_lane.ConversationRefusal("setup", owner_text)\n')
    assert scan_file(source)[3] == [("emit", 3, "computed", "owner_text")]


def test_computed_template_classification_is_exact_and_counted():
    call = '    phrase("c", f"Saved {verb}.")\n'
    source = "def emit():\n" + call
    key = ("new.py", "emit", "verb")
    placed = {key: (1, "a closed vocabulary")}
    assert _template_errors({"new.py": scan_file(source)}, placed) == []
    assert _template_errors({"new.py": scan_file(source + call)}, placed) == [
        f"computed template fragment {key}: expected 1, observed 2"]
    assert _template_errors({"new.py": scan_file(source.replace("verb", "exc"))}, placed)


# --- the progress channel is placed per file -----------------------------------------------------

def _progress_errors(facts, placed):
    observed = Counter({path: len(rest[2]) for path, rest in facts.items() if rest[2]})
    return [f"{path}: {observed[path]} direct progress call(s), none placed"
            for path in sorted(observed.keys() - placed.keys())] + _count_errors("progress sites", observed, placed)


def test_direct_progress_calls_are_placed_per_file():
    assert not (errors := _progress_errors(_live_facts(), PROGRESS_SITES)), (
        "A new direct emit_progress/emit_progress_fn/_emit_progress call is a placement decision: "
        f"place it here with its reason, or route the line through an existing counted channel: {errors}")


@pytest.mark.parametrize("lines", [
    '    ctx.emit_progress_fn("line")\n',
    '    emit = getattr(ctx, "emit_progress", None)\n    emit("line")\n',
    '    if callable(emit := getattr(ctx, "emit_progress_fn", None)):\n        emit("line")\n',
    '    tell = ctx.emit_progress_fn or ignore\n    tell("line")\n',
])
def test_a_new_progress_call_is_red_until_placed(lines):
    source = 'def work():\n' + lines
    placed = {"new.py": (1, "one narration line")}
    assert _progress_errors({"new.py": scan_file(source)}, {}) == ["new.py: 1 direct progress call(s), none placed"]
    assert _progress_errors({"new.py": scan_file(source)}, placed) == []
    assert _progress_errors({"new.py": scan_file(source + '    ctx.emit_progress("extra")\n')}, placed) == [
        "progress sites new.py: expected 1, observed 2"]


def test_a_progress_alias_does_not_apply_to_another_function_or_local_binding():
    source = ('def real():\n    emit = getattr(ctx, "emit_progress_fn", None)\n    emit("one")\n'
              '    emit = logger.info\n    emit("other")\n'
              'def unrelated(emit):\n    emit("other")\n')
    assert scan_file(source)[2] == [("real", 3)]


def test_literal_update_to_a_chat_envelope_counts_the_conditional_terminal_stamp():
    source = ('def project(base, salvage):\n    event = dict(base)\n    event.setdefault("type", "send_message")\n'
              '    event.update({"role": "system", "text": "Saved", '
              '**({"system_type": "terminal_incident"} if salvage else {})})\n')
    assert host_row_census({"new.py": source}) == {"terminal_incident": 1}
    assert _fixture_notices(source) == [
        "new.py:4 project (envelope) ['terminal_incident']: bare host prose without a notice"]
    assert _fixture_notices(source.replace('"text": "Saved",', '"text": "Saved", "progress_meta": fields("c"),')) == []
    assert unstamped_sites({"new.py": source.replace('"role": "system", ', '')}, {})


def test_a_new_typed_row_carrier_is_red_until_placed():
    source = 'def hold():\n    publish({"text": "Waiting", "role": "system", "system_type": "task_checkpoint"})\n'
    assert _fixture_notices(source) == ["new.py:2 hold (typed_row) ['task_checkpoint']: bare typed carrier without a notice"]
    assert _fixture_notices(source, typed={("new.py", "hold", "typed_row"): (1, "hold checkpoint role")}) == []


# --- the counted classes of standalone host rows (unchanged contract) -----------------------------

# A host fact names its carrier: a task's fact is a row of its card, an owner message's fact the
# typed annotation on it, and a landed act publishes no row. A standalone System row exists only
# where nothing else can carry the fact. Each literal host type: (class, number of producer sites).
# Two types are mixed and disclosed: `deep_self_review_queued` also echoes the model's own request,
# `skill_repair` also the host's automatic repair after a marketplace install. Nothing produces an
# `acceptance_late_settlement` row since the review fold; the old rows still render as card rows.
HOST_ROW_CLASSES = {
    "body_adoption": ("card_row", 1),  # the authorizing task's settled adoption; a task-unbound one stays restart_notice
    "budget_notice": ("runtime_state", 1),
    "cancel_receipt": ("owner_act_receipt", 2),
    "command_reply": ("owner_act_receipt", 3),  # bridge slash commands, startup /restart, post-Panic start (panic_choice._run_launcher_start)
    "consciousness_notice": ("runtime_state", 1),
    "context_mode_changed": ("owner_act_receipt", 1),  # a room's context mode switched: old → new in that room
    "deep_self_review_queued": ("owner_act_receipt", 1),
    "deep_self_review_unavailable": ("not_started", 2),
    "engine_floor_notice": ("no_mind", 1),  # Main runs on this engine and its own start was refused on newer data (#28)
    "evolution_cleanup": ("card_row", 1),  # what a cycle's cleanup moved; alone only on a page without its card
    "evolution_cycle_outcome": ("runtime_state", 1),
    "evolution_notice": ("runtime_state", 7),  # lifecycle x4, toggle, light-mode queue drop, /evolve off report; the failure, repeat and reserve stops are gone (owner, 2026-11-02)
    "finalization_notice": ("card_row", 2),
    "historical_retirement_notice": ("runtime_state", 1),  # old reviewer sessions and minted registrations, once
    "host_progress": ("card_row", 2),  # a task's own host progress: merge receipts + the body's delegated-run feed (delegate_feed.publisher)
    "initialization_notice": ("not_started", 1),
    "low_start_notice": ("runtime_state", 2),  # once per Low episode of memory-lowered starts (owner A, 07.11; was 1B); once per window's Nano (owner, 23.12)
    "managed_update_notice": ("runtime_state", 2),  # boot stash and repo-writer hold; a refused Resume answers its own door
    "model_capability_notice": ("runtime_state", 1),
    "owner_pause_notice": ("card_row", 1),
    "project_completion_summary": ("main_lifecycle", 1),
    "project_closure": ("runtime_state", 1),  # the mind's reversible project decision, in its room
    "project_handoff": ("main_lifecycle", 1),
    "project_started": ("main_lifecycle", 1),
    "promotion_notice": ("runtime_state", 4),  # deployment refusal, stale claim, failure (including a moved branch), success
    "reminder": ("signed_words", 1),
    "remote_downgrade": ("runtime_state", 1),  # before the next body: remote choices it does not read, and what was asked to stop
    "restart_notice": ("runtime_state", 9),  # includes the saved-for-Restart and queued Apply acknowledgements
    "rollback_notice": ("runtime_state", 1),
    "retired_settings_notice": ("runtime_state", 2),
    "review_pool_migration_notice": ("runtime_state", 1),
    "runtime_liveness_notice": ("runtime_state", 1),
    "settings_changed": ("runtime_state", 1),  # a saved change the app did not declare (owner, 2026-11-03)
    "skill_lifecycle": ("card_row", 2),
    "skill_lifecycle_pointer": ("owner_act_receipt", 1),
    "sign_in_connected": ("owner_act_receipt", 1),  # a sign-in the owner finished, said once where it was offered
    "schedule_watch_notice": ("runtime_state", 1),  # a watch not checked when it came due, or without its access; once per outage
    "safety_notice": ("signed_words", 1),  # the Supervisor's own row when a re-issue goes ahead over a DANGEROUS or owner-marked flag
    "skill_notice": ("signed_words", 1),
    "project_notice": ("signed_words", 1),
    "skill_repair": ("owner_act_receipt", 1),  # the owner's Repair; marketplace auto-repair is retired
    "startup_notice": ("runtime_state", 4),  # the boot notice, the storage switch, a fault boot's no-turn row, a saved queue the boot waits for (#5136)
    "steer_not_delivered": ("not_started", 1),
    "storage_switch_notice": ("runtime_state", 2),  # a refused switch's outcome; an expected bindings return missing
    "storage_free_notice": ("runtime_state", 1),  # the mind's Free receipt is a Main System row
    "subagent_admission_notice": ("card_row", 1),
    "subagent_started": ("card_row", 1),
    "subagent_terminal_notice": ("card_row", 1),
    "supervisor_failure": ("no_mind", 1),
    "task_admission_notice": ("not_started", 1),  # the one-shot Swarm admission's two sites are gone
    "task_error": ("no_mind", 2),  # + the carrier's exception terminal frame (worker_chat_lane.conversation_exception_terminal)
    "task_not_started": ("not_started", 7),  # includes an Apply queue refusal and the carrier's typed terminal frame
    "task_pause_notice": ("card_row", 1),
    "task_reaper_notice": ("card_row", 2),  # wedged hold and stop; the two idle-retry notices are gone
    "task_scheduled": ("card_row", 1),
    "task_start_unconfirmed": ("not_started", 4),  # includes an unconfirmed Apply save or return
    "taken_walk_notice": ("runtime_state", 1),  # what the engine was told of earlier delegated results, once
    "terminal_incident": ("no_mind", 3),  # includes the typed update of the host-salvage envelope
    "ui_hold": ("runtime_state", 1),
    "worker_failure": ("no_mind", 2),  # the exhausted crash retry + the degraded executor's disclosure (inline_carrier._disclose); the crash-storm toast is gone
    "worker_readiness_notice": ("runtime_state", 2),
}
# The closed classes; none is "the success of a landed act" (its receipt or card already says it).
HOST_ROW_CLASS_NAMES = {"no_mind", "not_started", "owner_act_receipt", "runtime_state", "main_lifecycle",
                        "card_row", "signed_words"}


def host_row_census(sources):
    """The stamped literal host types and their producer sites (transports and owner echo excluded)."""
    return host_row_census_of_facts({path: scan_file(source) for path, source in sources.items()})


def host_row_census_of_facts(facts):
    observed = Counter()
    for path, (sites, constants, _emits, _slot_only, _names) in facts.items():
        for function, shape, _line, fields in sites:
            if shape not in ("call", "envelope"):
                continue  # typed-row carriers and wrapper callers have their own counted tables
            if (path, function, shape) in EXCEPTIONS or _literal_values(fields.get("role"), constants) == {"user"}:
                continue
            observed.update(_literal_values(fields.get("system_type"), constants) - {""})
    return observed


def census_errors(observed, classes=HOST_ROW_CLASSES):
    errors = [f"{kind}: {count} site(s), none classified" for kind, count in sorted(observed.items())
              if kind not in classes]
    errors += [f"{kind}: classified with {want} site(s), {observed.get(kind, 0)} found"
               for kind, (_name, want) in sorted(classes.items()) if observed.get(kind, 0) != want]
    return errors + [f"{kind}: unknown class {name!r}" for kind, (name, _want) in sorted(classes.items())
                     if name not in HOST_ROW_CLASS_NAMES]


@functools.lru_cache(maxsize=1)
def _live_census():
    return host_row_census_of_facts(_live_facts())


def test_every_host_row_type_sits_in_one_closed_class_with_its_counted_sites():
    assert not (errors := census_errors(_live_census())), (
        "Place each host row in DESIGN 'Chat authorship and System rows' (a landed act publishes no row; "
        f"a task's fact is a row of its card) and record its class and site count here: {errors}")


@pytest.mark.parametrize("call, reason", [
    ('ctx.send_with_budget(1, "success report", role="system", system_type="task_scheduled")',
     "task_scheduled: classified with 1 site(s), 2 found"),
    ('ctx.send_with_budget(1, "Repair task accepted", role="system", system_type="repair_accepted")',
     "repair_accepted: 1 site(s), none classified"),
    ('q.put({"type": "send_message", "text": "started", "role": "system", "system_type": "reminder"})',
     "reminder: classified with 1 site(s), 2 found"),
])
def test_a_new_site_of_a_known_type_or_a_new_type_is_red(call, reason):
    """Borrowing an approved type (a card type sent unplaced) is a new site, so it is red too."""
    assert census_errors(_live_census()) == []
    assert census_errors(_live_census() + host_row_census({"new.py": "def emit():\n    " + call})) == [reason]
