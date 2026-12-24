"""The agent's two tools over the EXISTING supervisor schedule table.

One table (``state/scheduled_tasks.json``), reached only through
``supervisor/queue_schedules.py``, which owns its locking, lifecycle and audit:
``schedule_followup`` WRITES a future row, and ``manage_schedules`` sees and
governs the rows that are already there — listing and getting are reads any task may do,
while changing one (including restoring a disabled or withdrawn row) stays with
the owner/root turn and is audited with a reason.  Observe visibility does not
change that original schedule authority.

``schedule_followup`` is the W=A wait affordance: when waiting for an
external instant (a subscription window reset, an embargo, a slow dependency) beats
burning rounds, the agent registers a one-shot follow-up in the supervisor's
scheduled-task table (``state/scheduled_tasks.json``). A task may also register a
recurring 5-field cron follow-up through that same table, or a watch: a read my human
asked to follow, repeated by the host without a model until its answer changes
(``followup_trigger.py``). The supervisor's ordinary scheduler tick enqueues any form as
an ordinary ROOT task (normal admission, normal budget). No second scheduler exists:
this module only reaches the table the supervisor already consumes.

``notify=true`` leaves a NOTE instead of a wake-up: a ``kind: "notify"`` row holding
the agent's own words and when they were written, which the tick shows to the owner
verbatim at the trigger as a System row, with no model call
(``supervisor/schedule_notes.py``). Whether the words will still be true by then is
the agent's choice at scheduling time; the host never classifies the text. A note
reaches the owner directly, so Presence, agent-to-agent and delegated callers are
refused (``control_runtime.owner_contact_refusal``).

New independent work from a Presence carrier names its ``destination``, as every
``start_task`` from one does (``_destination_error``): ``place`` is the promise this
tool writes; ``owner`` writes nothing, since only a live start can cite the owner's
answer: that private root schedules for itself (owner's decision, 5 November 2026).

Authority is narrower than the parent's, not wider: a delegated subagent may not
mint future root tasks (typed refusal) and the objective is the agent's own plain
text (no host template). How many follow-ups a task registers is the agent's
judgment, not a host count: every registration reports this task's pending total,
and the owner sees and controls each record on the Schedules surface.
"""

from __future__ import annotations

from ouroboros.tools.tool_result import ToolResult, _publish_tool_result, publish_no_effect

import functools
import json
import uuid
from typing import Any, Dict, List

from ouroboros.consciousness_authority import (
    consciousness_origin_metadata, declared_own_origin, schedule_requires_own_time, work_kind,
)
from ouroboros.tools.control_routing import OWN_TIME_WAIT_NOTE
from ouroboros.deadline_utils import naive_instant
from ouroboros.dialogue_provenance import presence_caller_binding, presence_root_carrier, presence_root_relation
from ouroboros.project_facts import placed_project_id
from ouroboros.schedule_contract import CARRIED_PLACE_CAPTURE_SHA, NO_END, PLACE_CAPTURE_SHA, inherited_place_capture_sha
from ouroboros.settings_scales import EFFORT_SCALE, requested_effort
from ouroboros.tools.arg_feedback import ignored_argument_note
from ouroboros.tools.followup_trigger import (
    NO_OWNER_CHOICE, WATCH_SCHEMA, WINDOW_CADENCE_NOTE, _is_delegated_subagent, _root_schedule_mutation_authorized,
    awake_words, bind_read, creation_trigger, end_argument, receipt_words, schedule_owner_basis, watch_patch,
)
from ouroboros.tools.registry import ToolContext, ToolEntry

FOLLOWUP_SOURCE = "task_followup"
_KEEP_AWAKE_PARAM = (
    "true keeps the computer awake until due, on mains only. false allows sleep and one catch-up on waking "
    "unless until has come. Defaults: true for run_at (use false for a distant note), false for cron (true prevents idle sleep).")
_MAX_OBJECTIVE_CHARS = 4_000
_MAX_CONTEXT_CHARS = 8_000


def _manage_schedules(
    ctx: ToolContext, action: str = "list", schedule_id: str = "", reason: str = "",
    offset: int = 0, limit: int = 20, expected_hold_id: str = "", relation: str = "",
    name: str = "", objective: str = "", context: str = "", run_at: str = "",
    cron: str = "", timezone: str = "", reasoning_effort: str = "", owner_words: str = "",
    mine: Any = None, watch: Any = None, owner_choice: Any = NO_OWNER_CHOICE, keep_awake: Any = None, until: str = "",
) -> str:
    """See, or apply one narrow audited change to, the rows already in the table.

    The authority is argument-aware rather than name-wide: READING is allowed to any
    member of the tree, while CHANGING the owner's schedules stays with
    the root turn. A Presence conversation sees only the follow-ups its own binding
    scheduled, from any of its conversations, and may withdraw one (``delete``):
    an admitted guest room never reads or rewrites the rest of this mind's table
    (``queue_schedules.presence_promise``, rechecked on the stored row under the
    write's transaction). Work a linked Ouroboros's letter began changes only the
    schedules that letter's work wrote (``peer_letters.letter_schedule``), the same way.
    """
    from supervisor.queue import (
        SCHEDULE_ACTIONS, ScheduleRefused, ScheduleStoreUnreadable, load_schedule_store,
        mutate_scheduled_task, schedule_tool_projection,
    )
    from supervisor.queue_schedules import presence_promise, presence_promise_store

    operation = str(action or "list").strip().lower()
    binding = presence_caller_binding(ctx)  # a speaker, or work acting for its binding
    if binding is not None and (not binding or operation not in {"list", "get", "delete"}):
        return publish_no_effect(ctx, ToolResult(
            status="blocked", code="RESOURCE_CONSTRAINT_BLOCKED",
            text=("⚠️ RESOURCE_CONSTRAINT_BLOCKED: a Presence conversation lists, reads and withdraws (delete) "
                  "only the follow-ups related to its place: its own and those of the owner's work begun by answering "
                  "one of its questions; the owner's other schedules and other changes stay out of reach."),
        ))
    owned_by = functools.partial(presence_promise, binding) if binding is not None else None
    from ouroboros.peer_letters import letter_origin, letter_schedule

    letter_meta = getattr(ctx, "task_metadata", None)  # work a letter began changes only that letter's own schedules
    if owned_by is None and operation not in {"list", "get"} and letter_origin(letter_meta) is not None:
        owned_by = functools.partial(letter_schedule, letter_meta)  # rechecked under the write's transaction too
        try:
            rows = load_schedule_store(getattr(ctx, "budget_drive_root", None) or getattr(ctx, "drive_root", None))["tasks"]
        except Exception:  # noqa: BLE001 - an unreadable table proves no row this letter's
            rows = []
        row = next((row for row in rows if str(row.get("id") or "") == str(schedule_id or "").strip()), None)
        if row is None or not owned_by(row):
            return publish_no_effect(ctx, ToolResult(status="blocked", code="ACCESS_BLOCKED", text=(
                "⚠️ LETTER_WORK_CHANGES_ONLY_ITS_SCHEDULES: this work began with a letter, and that schedule is not "
                "one this letter's work wrote; my human's other schedules stay theirs to change. Nothing changed.")))
    if operation not in {"list", "get"} and not _root_schedule_mutation_authorized(ctx):
        return publish_no_effect(ctx, ToolResult(
            status="blocked", code="RESOURCE_CONSTRAINT_BLOCKED",
            text=(
                "⚠️ RESOURCE_CONSTRAINT_BLOCKED: a delegated task may only read schedules "
                "(action='list' or 'get'); changing one is the root turn's authority. Report the "
                f"schedule you would change instead of {operation!r}."
            ),
        ))
    root = getattr(ctx, "budget_drive_root", None) or getattr(ctx, "drive_root", None)
    if owner_choice is not NO_OWNER_CHOICE and operation != "update":
        return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
            "⚠️ TOOL_ARG_ERROR (manage_schedules): owner_choice applies only when updating watch.")))
    if str(until or "").strip() and operation in SCHEDULE_ACTIONS:  # taken in silence, it would end nothing
        return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
            f"⚠️ TOOL_ARG_ERROR (manage_schedules): until is set by update; {operation} keeps the schedule's own end, "
            "none if it has none. To end a paused series and turn it on: update with until, then restore. "
            "Nothing changed.")))
    if error := _mine_error("manage_schedules", mine, owner_words, other=operation != "update" or not (
            str(objective or "").strip() or str(context or "").strip()), other_words=(
            "an update that replaces objective or context declares a new assignment; other changes keep the recorded "
            "author")):
        return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=error + " Nothing changed."))
    try:
        from ouroboros.tool_capabilities import tool_result_limit
        result_limit = tool_result_limit("manage_schedules")
        if operation == "list":
            from supervisor.followup_policy import observed_store
            store = load_schedule_store(root)
            return json.dumps(schedule_tool_projection(observed_store(root, store if binding is None else
                                                                      presence_promise_store(store, binding)),
                                                       offset=offset, limit=limit,
                                                       result_limit=result_limit),
                              ensure_ascii=False, sort_keys=True,
                              separators=(",", ":"))
        # Read the watch before preparing its edit; the writer checks the basis and replay under lock.
        row = None
        if operation == "get" or (operation == "update" and watch is not None):
            row = next((row for row in load_schedule_store(root)["tasks"]
                        if str(row.get("id") or "") == str(schedule_id or "").strip()), None)
            if row is None or (owned_by is not None and not owned_by(row)):
                return publish_no_effect(ctx, json.dumps({"ok": False, "status": "not_found",
                                         "schedule_id": schedule_id}), tool_name="manage_schedules")
        if operation == "get":
            from supervisor.followup_policy import observed_store

            row = observed_store(root, {"tasks": [row]})["tasks"][0]
            return _schedule_definition_reply(ctx, row, ok=True)
        if operation == "update":
            owner_basis, cite_error = schedule_owner_basis(ctx, owner_words, owner_choice, watch=watch is not None)
            if cite_error:
                return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR",
                                                         text=f"⚠️ OWNER_WORDS_UNVERIFIED (manage_schedules): {cite_error} Uncited, work from a place turn or wake is your own."))
            return _update_schedule(ctx, root, schedule_id, reason, {
                "name": name, "objective": objective, "context": context, "run_at": run_at,
                "cron": cron, "timezone": timezone, "until": until, "reasoning_effort": reasoning_effort}, owner_basis=owner_basis,
                mine=mine is True, owned_by=owned_by, watch=watch, watch_row=row, keep_awake=keep_awake)
        if operation not in SCHEDULE_ACTIONS:
            return publish_no_effect(ctx, json.dumps({"ok": False, "status": "invalid_action",
                               "allowed": ["list", "get", "update", *sorted(SCHEDULE_ACTIONS)]}, sort_keys=True), tool_name="manage_schedules")
        # Preserve selectors verbatim. Refuse an identity that cannot fit in a
        # truthful receipt before changing anything, rather than cutting it.
        if len(json.dumps(str(schedule_id or ""), ensure_ascii=False)) > result_limit - 2_000:
            return publish_no_effect(ctx, json.dumps({"ok": False, "changed": False, "status": "identity_too_large",
                               "audit": "not_written", "detail": "Schedule identity exceeds the tool result limit; nothing changed."}), tool_name="manage_schedules")
        writer_kind, writer_metadata = _schedule_writer(ctx)
        outcome = mutate_scheduled_task(
            operation, schedule_id, reason=reason, actor="agent",
            task_id=str(getattr(ctx, "task_id", "") or ""), drive_root=root,
            expected_hold_id=expected_hold_id, relation=relation,
            writer_kind=writer_kind, writer_metadata=writer_metadata,
            owned_by=owned_by, agent=True)  # who the row belongs to is decided on the held row
        outcome.pop("declared_own", None)
        outcome.pop("own_work", None)
        requires_own_time = outcome.pop("requires_own_time", False)
    except ScheduleRefused as exc:
        # Same typed marker the sibling refusals carry: the text channel is the
        # registered ABI, so a refusal must be legible there and not only in the
        # published sidecar.
        return _publish_tool_result(ctx, ToolResult(
            status="unavailable", code="CAPABILITY_UNAVAILABLE",
            text=f"⚠️ CAPABILITY_UNAVAILABLE: {exc.status}: {exc}"))
    except ScheduleStoreUnreadable as exc:
        return _publish_tool_result(ctx, ToolResult(
            status="unavailable", code="CAPABILITY_UNAVAILABLE",
            text=f"⚠️ CAPABILITY_UNAVAILABLE: the schedule table could not be read: {exc}",
        ))
    # The HTTP/audit seam retains the lifecycle row. The model gets the same
    # lifecycle fact through a bounded projection, never an arbitrary task
    # template or an unbounded owner-authored label.
    try:
        schedule = outcome.get("schedule")
        if isinstance(schedule, dict):
            from supervisor.schedule_view import apply_own_time_observation

            # A receipt describes the locked result, not a later edit to the same ID.
            row = {**schedule, "requires_consciousness": requires_own_time}
            own_time = _own_time_status(root, row, requires_own_time)
            apply_own_time_observation(row, own_time)
            if outcome.get("status") in {"updated", "hold_released", "changed_audit_incomplete"}:
                if note := _own_time_sentence(own_time):
                    outcome["note"] = note.strip()
            outcome["schedule"] = schedule_tool_projection(
                {"tasks": [row]}, limit=1, result_limit=result_limit)["tasks"][0]
            if "last_outcome" not in schedule:
                outcome["schedule"].pop("outcome", None)  # no matching cached result on the written row
            if "author" in schedule:  # the audit row does not carry the assignment template
                outcome["schedule"]["author"] = schedule["author"]
            for key in ("kind", "destination", "objective_preview", "objective_truncated", "objective_preview_truncated"):
                outcome["schedule"].pop(key, None)  # no template to infer or preview here
            outcome["schedule"].update({key: schedule[key] for key in ("kind", "destination") if key in schedule})
    except ScheduleRefused as exc:
        # The mutation is ALREADY durable and audited by the time the row is
        # rendered. A row this process cannot fit is a missing receipt detail,
        # never an action that did not run: reporting CAPABILITY_UNAVAILABLE
        # here would describe a change the owner's table already holds as
        # nothing having happened. Drop the row, keep the lifecycle receipt.
        outcome.pop("schedule", None)
        outcome["schedule_omitted"] = True
        outcome["schedule_omitted_reason"] = f"{exc.status}: {exc}"
    if "detail" in outcome:
        detail = str(outcome["detail"])
        outcome["detail"] = detail[:500]
        if len(detail) > 500:
            outcome["detail_truncated"] = True
    encoded = json.dumps(outcome, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if len(encoded) <= result_limit:
        return encoded
    # A manually edited row can still carry an unusually large identity or
    # metadata value. Keep the action receipt valid and explicit rather than
    # letting the outer transport cut JSON mid-string; selectors are retained.
    compact = {key: outcome[key] for key in (
        "ok", "changed", "status", "schedule_id", "operation_id", "running_or_queued", "audit",
        "note", "detail", "detail_truncated", "schedule_omitted_reason",
    ) if key in outcome}
    # ``detail`` is already bounded above and often names the actual blocker;
    # keep it rather than replacing the one explanation
    # the receipt carries with a generic note about its own size.
    compact.setdefault(
        "detail", "schedule action completed; full row omitted to fit the tool result limit")
    compact["schedule_omitted"] = True
    return json.dumps(compact, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _schedule_writer(ctx: ToolContext) -> tuple[str, dict]:
    """``(writer_kind, writer_metadata)`` of an agent's write. Who the row then belongs to (a ``mine``
    declaration included) is the one author rule's decision, on the row the write holds
    (``consciousness_authority.stamp_schedule_writer``)."""
    metadata = {**(getattr(ctx, "task_metadata", None) or {}), "task_id": str(getattr(ctx, "task_id", "") or "")}
    return work_kind(getattr(ctx, "task_metadata", None)), metadata


def _own_time_status(root: Any, row: Any, requires_own_time: bool | None = None) -> str | None:
    """Observe the switch for a live row subject to its gate; None means the gate does not apply.

    Write receipts based on an audit row take the dispatch predicate from the locked full row.
    """
    from supervisor.consciousness_carriers import observe_own_time
    from supervisor.schedule_view import finished

    if not isinstance(row, dict) or not row:
        return None
    if not row.get("enabled", True) or row.get("delete_requested_at") or finished(row):
        return None
    required = schedule_requires_own_time(row) if requires_own_time is None else requires_own_time
    return observe_own_time(root) if required else None


def _own_time_sentence(status: str | None) -> str:
    if status is None:
        return ""
    if status == "off":
        return OWN_TIME_WAIT_NOTE
    future = " Future firings wait while Consciousness is off."
    if status == "panic":
        return " This schedule waits while Panic holds." + future
    if status == "unknown":
        return " The state of Consciousness could not be confirmed." + future
    if status == "saved_on":
        return " Consciousness is saved as on; its live state could not be confirmed." + future
    return future


def _hour_notes(root: Any, row: Any) -> str:
    """What the hour waits for besides its coming, then what this computer is asked until it comes."""
    status = _own_time_status(root, row)
    return _own_time_sentence(status) + awake_words(row, off=status == "off")


def _mine_error(tool: str, mine: Any, owner_words: Any, *, other: bool = False, other_words: str = "") -> str:
    """The typed refusal of a ``mine`` argument, read before any effect; ``""`` when it may proceed."""
    if mine is None or mine is False:
        return ""
    if mine is not True:
        return f"⚠️ TOOL_ARG_ERROR ({tool}): mine must be true or omitted."
    if str(owner_words or "").strip():
        return f"⚠️ TOOL_ARG_ERROR ({tool}): mine declares the work your own; owner_words makes it your human's. Choose one."
    return f"⚠️ TOOL_ARG_ERROR ({tool}): mine: {other_words}." if other else ""


def _schedule_room(ctx: ToolContext) -> dict:
    metadata = getattr(ctx, "task_metadata", None)
    metadata = metadata if isinstance(metadata, dict) else {}
    chat = getattr(ctx, "current_chat_id", None)
    project = getattr(ctx, "project_id", "") or metadata.get("project_id") or ""
    return {"chat_id": metadata.get("chat_id") if chat in (None, "") else chat, "project_id": str(project).strip()}


def _schedule_definition_reply(ctx: ToolContext, row: dict, **facts) -> str:
    """Keep the definition in the reading task's audience before retaining any reply bytes."""
    from ouroboros.install_identity import recorded_id
    from ouroboros.schedule_contract import schedule_recipient
    from ouroboros.tool_access import canonical_data_root
    from supervisor.queue import schedule_activity_projection
    from supervisor.schedule_view import told_end

    root = canonical_data_root(ctx)
    recipient = schedule_recipient(_schedule_room(ctx), drive_root=root)
    view = schedule_activity_projection({"tasks": [row]}, agent_audience=(recipient, recorded_id(root)))
    return json.dumps({**facts, "schedule": {**view["tasks"][0], **told_end(row)}}, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def _update_schedule(ctx: ToolContext, root: Any, schedule_id: str, reason: str, fields: dict,
                     owner_basis: dict | None = None, mine: bool = False, owned_by: Any = None, watch: Any = None,
                     watch_row: dict | None = None, keep_awake: Any = None) -> str:
    from supervisor.queue import patch_scheduled_task
    from supervisor.schedule_view import apply_own_time_observation

    patch = {key: str(value).strip() for key, value in fields.items() if value is not None and str(value).strip()}
    if isinstance(keep_awake, bool):
        patch["keep_awake"] = keep_awake
    if sum(("run_at" in patch, "cron" in patch, watch is not None)) > 1:
        return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
            "ERROR: FOLLOWUP_TRIGGER_REQUIRED: supply only one of run_at, cron or watch. Nothing changed.")))
    for key in ("objective", "context"):
        if error := _text_size_error(key, patch.get(key, "")):
            return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=error))
    notes = ""
    if "reasoning_effort" in patch:
        try:
            effort, notes = _starting_effort(patch.pop("reasoning_effort"))
        except ValueError as exc:
            return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
                f"ERROR: FOLLOWUP_EFFORT_INVALID: {exc}. Nothing changed.")))
        if effort:
            patch["reasoning_effort"] = effort
    if "until" in patch:
        try:
            patch["until"] = end_argument(patch["until"])
        except ValueError as exc:
            return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
                f"ERROR: FOLLOWUP_UNTIL_INVALID: {exc}; {NO_END!r} removes the end. Nothing changed.")))
        if patch["until"] and ("run_at" in patch or watch is not None):
            return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
                "ERROR: FOLLOWUP_UNTIL_NOT_RECURRING: until ends a cron series; run_at starts once, and a watch ends "
                "at watch.max_runs. Nothing changed.")))
    if patch.get("timezone") and naive_instant(patch.get("run_at", "")):
        return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
            f"ERROR: FOLLOWUP_TIMEZONE_WITH_RUN_AT: run_at={patch['run_at']!r} carries no UTC offset and "
            "timezone applies only to recurring cron schedules. Put the offset into run_at "
            "(example: 2026-08-19T12:20:00+03:00) and omit timezone. Nothing changed.")))
    if "run_at" in patch:
        patch["trigger"] = {"type": "once", "run_at": patch.pop("run_at")}
    elif "cron" in patch:
        patch["trigger"] = {"type": "cron", "expr": patch.pop("cron")}
    elif watch is not None:
        wanted, refusal = watch_patch(ctx, watch_row, schedule_id, watch, owner_basis)
        if refusal:
            return refusal
        patch.update(wanted)
    assignment = bool(patch.keys() & {"objective", "context"}) and not mine  # declared work carries no owner words
    if assignment:
        from ouroboros.owner_words import SCHEDULE_TEXT, carried_owner_corpus
        from supervisor.schedule_lifecycle import schedule_source_facts

        # The locked writer knows whether text really changed; a verified cite for a move is not an assignment.
        *words, owner_basis = schedule_source_facts(ctx, [
            *(row for row in carried_owner_corpus(ctx) if row.get("source") != SCHEDULE_TEXT), owner_basis])
        patch["owner_corpus"] = words
    writer_kind, writer_metadata = _schedule_writer(ctx)
    writer_metadata.pop("owner_basis", None)  # only this edit's own verified basis can reclassify it
    outcome = patch_scheduled_task(schedule_id, patch, reason=reason, actor="agent",
                                   task_id=str(getattr(ctx, "task_id", "") or ""), drive_root=root,
                                   writer_kind=writer_kind, agent=True, declare=mine, owned_by=owned_by,
                                   writer_metadata={**writer_metadata,
                                                    **({"owner_basis": owner_basis} if owner_basis else {})})
    if outcome.get("ok") is False:
        return publish_no_effect(ctx, json.dumps(outcome, ensure_ascii=False), tool_name="manage_schedules")
    facts = {key: outcome[key] for key in ("status", "changed_fields", "audit", "reconsidered_claim")}
    author_changed = outcome.pop("author_changed", False)
    row = {key: value for key, value in outcome.items() if key not in facts}
    row["requires_consciousness"] = schedule_requires_own_time(row)
    own_time = _own_time_status(root, row, row["requires_consciousness"])
    apply_own_time_observation(row, own_time)
    if outcome["status"] == "updated":
        notes += _own_time_sentence(own_time)
    if author_changed:
        from ouroboros.consciousness_authority import schedule_author

        facts["author_changed"] = {
            "owner": "future runs are your human's work and no longer depend on the Consciousness switch",
            "own": "future runs are your own work and wait while the Consciousness switch is off",
            "peer": "future runs follow a linked Ouroboros's letter",
        }.get(schedule_author(row), "the replacement no longer has a confirmed assignment author")
    if patch.keys() & {"keep_awake", "trigger"}:
        notes += awake_words(row, off=own_time == "off")
    if notes:
        facts["argument_note"] = notes.strip()
    if watch is not None and row["trigger"]["mode"] == "windows":
        facts["watch_cadence_note"] = WINDOW_CADENCE_NOTE
    return _schedule_definition_reply(ctx, row, ok=outcome["audit"] == "recorded",
                                      changed=outcome["status"] == "updated", **facts)


def _text_size_error(field: str, text: str) -> str:
    limit = _MAX_OBJECTIVE_CHARS if field == "objective" else _MAX_CONTEXT_CHARS
    return (f"ERROR: FOLLOWUP_TEXT_TOO_LONG: {field} is {len(text)} chars; the limit is {limit}. "
            "Shorten it — nothing was truncated and nothing changed.") if len(text) > limit else ""


def _starting_effort(value: Any) -> tuple[str, str]:
    from ouroboros.runtime_mode_policy import effort_range_binds
    from ouroboros.settings_scales import effort_range

    effort = requested_effort(value)
    if effort_range_binds():
        return "", " " + ignored_argument_note(
            "reasoning_effort", effort,
            "outside Cyber Pro a future task I schedule starts at my human's recommended level "
            f"({effort_range()['recommended']})") + "."
    return effort, ""


def get_tools() -> List[ToolEntry]:
    from ouroboros.tools.control import _OWNER_WORDS_PARAM

    owner_choice = {"type": "string", "description": (
        "With watch and owner_words: exact held press, quiz:<quiz_id> or submission:<key>.")}
    return [
        ToolEntry(
            name="schedule_followup",
            schema={
                "name": "schedule_followup",
                "description": (
                    "Schedule a named task or note: one-shot run_at, recurring cron, or watch for changes to a read "
                    "my human asked to follow. Receipt: next due and this task's pending count. Fires only while "
                    "Ouroboros runs; after downtime a missed occurrence catches up once, not per missed cron tick, "
                    "unless its until has come. Tasks use ordinary root "
                    "admission; objective becomes their text and can name the skill or knowledge with the procedure. "
                    "With notify=true nothing wakes: objective appears verbatim as a System row in the owner's chat, "
                    "with written/due times. Related tasks keep verified money/deadline and Stop controls. Either task "
                    "relation can read named paths in this task's task_drive/artifact_store, read-only and one hop. "
                    "Root tasks only; Presence cannot leave notes. From a Presence conversation or work acting for "
                    "a place, independent work needs destination; elsewhere omit it. Use manage_schedules to manage it."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Optional label for this promise, in your own words."},
                        "relation": {"type": "string", "enum": ["related", "independent"],
                                     "description": "Explicit relationship to this work. Related preserves its original money and hard deadline; independent is separate work. Author/cron/text do not decide this. A note is always independent."},
                        "destination": {"type": "string", "enum": ["place", "owner"], "description": (
                            "Presence callers' independent work only. 'place': this place's promise. 'owner' schedules "
                            "nothing: start the owner's private work with start_task(destination='owner', owner_quote=...) "
                            "and let that new root schedule its follow-up.")},
                        "run_at": {
                            "type": "string",
                            "description": "One-shot ISO 8601 instant to fire at/after (naive = UTC); omit with cron or watch.",
                        },
                        "cron": {
                            "type": "string",
                            "description": "Recurring 5-field cron expression; omit with run_at or watch.",
                        },
                        "watch": WATCH_SCHEMA,
                        "timezone": {
                            "type": "string",
                            "description": "Optional IANA timezone for cron (blank = system local timezone). Not for run_at: put the UTC offset into run_at itself (a zone beside an offset-carrying run_at is ignored).",
                        },
                        "until": {"type": "string", "description": (
                            "Exclusive end of a cron series: ISO 8601 with UTC offset (e.g. 2026-08-19T18:00:00+03:00). "
                            "No new firings at or after it; admitted work may finish. Omit only for indefinite series.")},
                        "keep_awake": {"type": "boolean", "description": _KEEP_AWAKE_PARAM},
                        "objective": {
                            "type": "string",
                            "description": (
                                "Plain-language objective for the future task (or the note's exact text), in your own words "
                                f"(max {_MAX_OBJECTIVE_CHARS} chars; longer is a typed refusal, never truncated)."
                            ),
                        },
                        "notify": {
                            "type": "boolean",
                            "description": "true = an owner note at the trigger (objective only, no model call or context); false (default) = a wake-up task.",
                        },
                        "context": {
                            "type": "string",
                            "description": (
                                "Optional context the future task should start from (facts, ids, paths; "
                                f"max {_MAX_CONTEXT_CHARS} chars; longer is a typed refusal, never truncated)."
                            ),
                        },
                        "reasoning_effort": {
                            "type": "string", "enum": list(EFFORT_SCALE),
                            "description": "Optional: the reasoning effort each future task starts on; applied in "
                                           "Cyber Pro only — otherwise the task starts at my human's recommended "
                                           "level and the result says so. Omit for that level.",
                        },
                        "owner_words": {"type": "string", "description": (
                            "Cite only a real request for this assignment. Your human's independent work does not wait "
                            "for Consciousness to be on. " + _OWNER_WORDS_PARAM)},
                        "owner_choice": owner_choice,
                        "workspace": {"type": "string", "default": "", "description": (
                            "'none' starts the future task without this Project's folder, as start_task does, so it "
                            "never waits for another work writing there; empty keeps the folder. A note starts no task "
                            "and work for a place keeps its binding's choice: neither changes.")},
                        "mine": {"type": "boolean", "description": (
                            "true: your own work waits while Consciousness is off. An uncited assignment you start "
                            "from a wake or place waits too, even without mine.")},
                    },
                    "required": ["objective", "relation"],
                },
            },
            handler=_handle_schedule_followup,
            timeout_sec=30,
        ),
        ToolEntry("manage_schedules", {
            "name": "manage_schedules",
            "description": (
                "Manage existing schedules. list: bounded previews by offset/limit, with total/next_offset. get: one full "
                "authored definition and current lifecycle/outcome; oversized results have a persisted source. "
                "update edits supplied fields in place; blank strings keep values. Task objective can name a skill or "
                "knowledge procedure; notes show it verbatim without a model call. Changes require an audited reason. "
                "Update keeps holds and pause; its receipt reports reconsidered unstarted claims. Timing and lifecycle "
                "edits keep the author; taking over future firings is separate, in the owner's Schedules UI. "
                "To re-arm: consumed one-shot needs new run_at, cron or watch; ended cron needs a later until or 'never'; "
                "finished watch needs owner_words for more (checks in watch_status). disable/delete stop future dispatch; "
                "admitted work may finish. delete withdraws the row, temporarily restorable and retained until work "
                "settles and retention expires. Restore enables pauses and live withdrawals. Ended rows stay history. "
                "Held restore needs hold_id and a resolved relation; exact hold release preserves "
                "enabled/deleted state, pending task ID, money/deadline and other holds. Root changes only; delegates "
                "list/get only; Observe cannot update. Presence conversations list/get/delete only this place's follow-ups "
                "and those from owner work begun by answering its questions."
            ),
            "parameters": {"type": "object", "properties": {
                "action": {"type": "string", "enum": ["list", "get", "update", "disable", "delete", "restore"]},
                "schedule_id": {"type": "string", "description": "Schedule id for get or a change."},
                "reason": {"type": "string", "description": "Why this change is needed."},
                "name": {"type": "string", "description": "Update: your schedule label."},
                "objective": {"type": "string", "description": f"Update: task objective or exact note text (max {_MAX_OBJECTIVE_CHARS} chars)."},
                "context": {"type": "string", "description": f"Update: task context (max {_MAX_CONTEXT_CHARS} chars); cannot clear it."},
                "run_at": {"type": "string", "description": "Update: one-shot ISO 8601 instant (naive = UTC); omit with cron or watch."},
                "cron": {"type": "string", "description": "Update: recurring 5-field cron; omit with run_at or watch."},
                "watch": WATCH_SCHEMA,
                "timezone": {"type": "string", "description": "Update: IANA timezone."},
                "until": {"type": "string", "description": "Update only: exclusive cron end, ISO 8601 with UTC offset. 'never' removes it; omit or leave blank to keep the end."},
                "keep_awake": {"type": "boolean", "description": "Update: the keep_awake of schedule_followup; omit it to keep the choice."},
                "reasoning_effort": {"type": "string", "enum": [*EFFORT_SCALE], "description": "Update: starting effort for future tasks, applied in Cyber Pro only. Otherwise ignored with a disclosure. Omit it to leave the effort unchanged."},
                "expected_hold_id": {"type": "string", "description": "Exact hold_id from list, required to restore a held row. A stale identity refuses."},
                "relation": {"type": "string", "enum": ["related", "independent"], "description": "Resolve a legacy unknown relationship on restore. Related must bind the existing origin; no fresh budget is inferred."},
                "offset": {"type": "integer", "minimum": 0, "description": "Zero-based list offset."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 20, "description": "Rows per list page (max 20; responses stay bounded)."},
                "owner_words": {"type": "string", "description": (
                    "Update: read the whole message; cite verbatim words, the complete pressed label or its row address for a new "
                    "assignment or watch change. A message can give two requests. A spent press cannot authorize "
                    "a new assignment. Ordinary edits keep the author; independent owner work does not wait for Consciousness.")},
                "owner_choice": owner_choice,
                "mine": {"type": "boolean", "description": (
                    "Update: the new objective or context is your own. Your own assignments, including an uncited "
                    "one from a wake, wait while Consciousness is off.")},
            }, "required": ["action"], "additionalProperties": False},
        }, _manage_schedules, timeout_sec=30),
    ]


def _pending_followups(records: List[Dict[str, Any]], task_id: str) -> List[Dict[str, Any]]:
    from supervisor.followup_policy import origin_of

    out = []
    for record in records:
        if not isinstance(record, dict) or not record.get("enabled", True):
            continue
        if str(record.get("source") or "") != FOLLOWUP_SOURCE:
            continue
        if origin_of(record).get("task_id") == task_id:
            out.append(record)
    return out


def _destination_error(ctx: ToolContext, destination: Any, *, new_work: bool) -> str:
    """The refusal of a call's ``destination``, else ``""``; read before any schedule or audit write.

    ``new_work`` is an independent task, the one kind of follow-up that begins separate work. From a
    Presence carrier it names where it belongs (owner's choice A, 4 November 2026); anything else
    has no such choice, and one named there refuses rather than being ignored.
    """
    from ouroboros.presence_owner_contact import DESTINATION_OWNER, DESTINATION_PLACE

    carrier = presence_root_carrier(getattr(ctx, "task_metadata", None), task_contract=getattr(ctx, "task_contract", None))
    if not (carrier and new_work):
        return "" if destination in (None, "") else (
            "ERROR: FOLLOWUP_DESTINATION_NOT_APPLICABLE: destination applies only to an independent task from a "
            "Presence conversation or work acting for a place; omit it here. Nothing was scheduled.")
    if destination == DESTINATION_PLACE:
        return ""
    if destination == DESTINATION_OWNER:
        return ("⚠️ FOLLOWUP_DESTINATION_OWNER: the owner's private work is not scheduled from here. Start it now with "
                "start_task(destination='owner', owner_quote=<their held answer to a private question>); that new root "
                "then calls schedule_followup itself. Nothing was scheduled.")
    return (f"⚠️ FOLLOWUP_DESTINATION_REQUIRED: destination must be {DESTINATION_PLACE!r} (this place's promise) or "
            f"{DESTINATION_OWNER!r} (the owner's private work). Nothing was scheduled.")


def _handle_schedule_followup(ctx: ToolContext, **params) -> str:
    if _is_delegated_subagent(ctx):
        return publish_no_effect(ctx, ToolResult(status="blocked", code="ACCESS_BLOCKED", text=(
            "ERROR: FOLLOWUP_SUBAGENT_REFUSED: a delegated subagent holds narrower-than-parent authority and may not "
            "mint future root tasks. Report the wait instant to your parent instead; the parent (or the owner) decides "
            "whether to schedule a follow-up.")))
    task_id = str(getattr(ctx, "task_id", "") or "").strip()
    if not task_id:
        return publish_no_effect(ctx, ToolResult(status="unavailable", code="CAPABILITY_UNAVAILABLE", text=("ERROR: FOLLOWUP_TASK_ID_REQUIRED: a durable follow-up must belong to a real task.")))
    if params.get("notify") is True or str(params.get("relation") or "") != "related":  # a note is independent too
        from ouroboros.peer_letters import separate_work_refusal

        if refusal := separate_work_refusal(getattr(ctx, "task_metadata", None), "an independent follow-up or a note"):
            return publish_no_effect(ctx, ToolResult(status="blocked", code="ACCESS_BLOCKED", text=refusal))
    notify = False if params.get("notify") is None else params.get("notify")  # models may send null
    if not isinstance(notify, bool):
        return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
            "ERROR: FOLLOWUP_NOTIFY_INVALID: notify must be true (a note) or false (a wake-up task). Nothing was scheduled.")))
    if notify:
        from ouroboros.tools.control_runtime import owner_contact_refusal

        if refusal := owner_contact_refusal(ctx, getattr(ctx, "current_chat_id", None)):
            return publish_no_effect(ctx, ToolResult(status="blocked", code="ACCESS_BLOCKED", text=(
                f"ERROR: FOLLOWUP_NOTIFY_REFUSED: {refusal}. No note was scheduled.")))
    timing, refusal = creation_trigger(ctx, params, notify=notify)
    if refusal:
        return refusal
    trigger, timezone, timezone_note = timing["trigger"], timing["timezone"], timing["note"]
    keep_awake = params.get("keep_awake") if isinstance(params.get("keep_awake"), bool) else None
    objective = str(params.get("objective") or "").strip()
    if not objective:
        return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=("ERROR: FOLLOWUP_OBJECTIVE_REQUIRED: write the future task's objective in plain language.")))
    # Typed refusal, never a silent cut: the text rides VERBATIM into the future
    # task, so truncating it here would silently change what that task is.
    if error := _text_size_error("objective", objective):
        return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=error))
    context = str(params.get("context") or "").strip()
    if notify and context:
        return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
            "ERROR: FOLLOWUP_NOTIFY_CONTEXT: a note is shown exactly as its objective; put what the owner "
            "should read there and omit context. Nothing was scheduled.")))
    if error := _text_size_error("context", context):
        return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=error))
    effort = ""
    if params.get("reasoning_effort") is not None and notify:
        timezone_note += " " + ignored_argument_note(
            "reasoning_effort", params["reasoning_effort"], "a note wakes no model") + "."
    elif params.get("reasoning_effort") is not None:
        try:
            effort, effort_note = _starting_effort(params["reasoning_effort"])
            timezone_note += effort_note
        except ValueError as exc:
            return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
                f"ERROR: FOLLOWUP_EFFORT_INVALID: {exc}. Nothing was scheduled.")))
    from ouroboros.tool_access import canonical_data_root
    from supervisor.queue import schedule_table_transaction

    try:
        drive_root = canonical_data_root(ctx)
    except Exception as exc:
        return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ERROR", text=(f"ERROR: FOLLOWUP_DATA_ROOT_UNRESOLVED: {exc}")))
    from supervisor.followup_policy import resolve_relation
    mine = params.get("mine")
    if error := _mine_error("schedule_followup", mine, params.get("owner_words"),
                            other=not notify and params.get("relation") == "related", other_words=(
                                "relation='related' continues this work on its money and deadline; your own task is "
                                "independent")):
        return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=error + " Nothing was scheduled."))
    owner_basis, cite_error = schedule_owner_basis(ctx, params.get("owner_words"),
                                                  params.get("owner_choice", NO_OWNER_CHOICE), watch=timing["watch"] is not None)
    if cite_error:
        return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR",
                                                 text=f"⚠️ OWNER_WORDS_UNVERIFIED (schedule_followup): {cite_error} Uncited, work from a place turn or wake is your own."))
    origin = {"task_id": task_id, "root_task_id": str(getattr(ctx, "root_task_id", "") or
              (getattr(ctx, "task_metadata", None) or {}).get("root_task_id") or task_id)}
    if notify and str(params.get("relation") or "") == "related":
        timezone_note += " " + ignored_argument_note(
            "relation", "related", "a note carries no money or deadline, so it is recorded as independent") + "."
    workspace = str(params.get("workspace") or "").strip()
    if notify and workspace:
        timezone_note += " " + ignored_argument_note("workspace", workspace, "a note starts no task") + "."
    try:
        relation = resolve_relation(drive_root, origin, "independent" if notify else params.get("relation"),
                                    declared_by=task_id)
    except ValueError as exc:
        return publish_no_effect(ctx, ToolResult(status="unavailable", code="CAPABILITY_UNAVAILABLE",
                                    text=f"FOLLOWUP_REFUSED: {exc}"))
    if error := _destination_error(ctx, params.get("destination"), new_work=not notify and relation["kind"] == "independent"):
        return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=error))
    host_watch = None
    if timing["watch"]:  # bound last, outside every lock: a refused call binds nothing
        host_watch, refusal = bind_read(ctx, timing["watch"], owner_basis, nothing="Nothing was scheduled.")
        if refusal:
            return refusal
    # The pending count is read from the table this call is about to write, so the
    # reported total and the write share ONE transaction.
    from supervisor.queue import ScheduleStoreUnreadable

    try:
        with schedule_table_transaction(drive_root):
            if notify:
                return _register_note(ctx, task_id, drive_root, objective, trigger, str(params.get("cron") or ""), timezone,
                                      timezone_note, origin, relation, name=str(params.get("name") or "").strip(),
                                      owner_basis=owner_basis, mine=mine is True, keep_awake=keep_awake, until=timing["until"])
            return _register_followup(ctx, task_id, drive_root, objective, context,
                                      trigger, str(params.get("cron") or ""), timezone, timezone_note, origin, relation,
                                      reasoning_effort=effort, name=str(params.get("name") or "").strip(),
                                      owner_basis=owner_basis, mine=mine is True, workspace=workspace, host_watch=host_watch,
                                      keep_awake=keep_awake, until=timing["until"])
    except ScheduleStoreUnreadable as exc:
        # A missed table lock (ScheduleLockTimeout) or an unparseable table: the
        # follow-up was NOT registered, and the refusal says so in the text ABI
        # instead of surfacing as a generic tool error.
        return _publish_tool_result(ctx, ToolResult(
            status="unavailable", code="CAPABILITY_UNAVAILABLE",
            text=f"⚠️ CAPABILITY_UNAVAILABLE: FOLLOWUP_STORE_UNAVAILABLE: {exc}"))


def followup_resource_intent(ctx: Any, metadata: Any, project_id: str) -> Dict[str, Any]:
    """The resource intent a follow-up carries, recorded when it is written from its author's own placement:
    the author's stamped intent of a known kind; none for work acting for a place (its own focus turn included),
    whose binding decides at fire time; a direct turn's without a folder of its own (its room's current folder, else
    Main's system repo: ``owner_door_intent``); any other author's own positive facts (``recorded_resource_intent`` over its metadata,
    folder and contract: the reading the scheduler applies to a stored origin), else its room's, as a direct
    turn's. A follow-up is a later root that follows its room, as ``start_task`` does; a child's folderless
    scratch (``explicit_none``, ``control_scheduling._schedule_resource_intent``) is not its author's."""
    from ouroboros.schedule_contract import RESOURCE_INTENT_KINDS, owner_door_intent, recorded_resource_intent

    metadata = metadata if isinstance(metadata, dict) else {}
    stamped = metadata.get("resource_intent")
    if isinstance(stamped, dict) and stamped.get("kind") in RESOURCE_INTENT_KINDS:
        return dict(stamped)
    if presence_caller_binding(ctx) is not None:  # its own focus turn too: a direct turn of the place
        return {}
    workspace_root = getattr(ctx, "workspace_root", None)
    if bool(getattr(ctx, "is_direct_chat", False)) and not workspace_root:
        return owner_door_intent(project_id)
    living = {"metadata": metadata, "workspace_root": workspace_root or "",
              "task_contract": getattr(ctx, "task_contract", None)}
    return recorded_resource_intent(living) or owner_door_intent(project_id)


def _pending_for_task(task_id: str, drive_root: Any) -> list:
    """Read this task's enabled follow-ups (notes included) before writing the new one."""
    from supervisor.queue import load_schedule_store

    return _pending_followups(load_schedule_store(drive_root)["tasks"], task_id)


def _pending_count(previous: list, stored: dict) -> int:
    """Count the known rows at receipt time; expiry need not have been swept to storage."""
    from supervisor.schedule_view import finished

    return sum(not finished(row) for row in (*previous, stored))


def _audit_note(stored: dict) -> str:
    """The schedule is saved; the audit receipt is a separate observation."""
    audit = str(stored.get("audit") or "")
    return "" if audit == "recorded" else (
        f" AUDIT_INCOMPLETE: the schedule was saved; its outcome in logs/events.jsonl was not confirmed "
        f"(audit={audit or 'unknown'}). Read the saved schedule before submitting another registration.")


def _register_note(ctx: ToolContext, task_id: str, drive_root: Any, objective: str,
                   trigger: Dict[str, Any], cron: str, timezone: str, notes: str,
                   origin: dict, relation: dict, *, name: str = "", owner_basis: dict | None = None,
                   mine: bool = False, keep_awake: bool | None = None, until: str = "") -> str:
    """A note: the same table and lifecycle as a follow-up, but no task template.

    The row keeps the words and when they were written; the scheduler tick shows
    them at the trigger (``supervisor/schedule_notes.py``)."""
    from ouroboros.owner_words import OWNER_PRESS, OWNER_WORD_SOURCES, carried_owner_corpus
    from ouroboros.schedule_contract import NOTE_DESTINATION, schedule_recipient
    from ouroboros.utils import utc_now_iso
    from supervisor.queue import ScheduleRefused, ScheduleStoreUnreadable, upsert_scheduled_task
    from supervisor.schedule_lifecycle import schedule_source_facts

    pending = _pending_for_task(task_id, drive_root)
    destination = schedule_recipient(_schedule_room(ctx), drive_root=drive_root)
    corpus = []
    if not mine and (owner_basis or destination):
        # Keep the verified cite even if the writer's room is unknown. Only a recorded room carries other words.
        words = [owner_basis] if owner_basis else [row for row in carried_owner_corpus(ctx)
                 if row.get("source") in OWNER_WORD_SOURCES | {OWNER_PRESS}]
        if words:
            corpus = schedule_source_facts(ctx, words)
    record = {
        "id": f"followup-{task_id}-{uuid.uuid4().hex[:6]}", "name": name or f"Reminder of task {task_id}",
        "kind": "notify", "source": FOLLOWUP_SOURCE, "enabled": True,
        "timezone": timezone, "trigger": trigger, **({} if keep_awake is None else {"keep_awake": keep_awake}),
        **({"until": until} if until else {}),
        "notification": {"text": objective, "set_at": utc_now_iso()},
        **({NOTE_DESTINATION: destination} if destination else {}),
        **({"task": {"metadata": {"owner_corpus": corpus}}} if corpus else {}),  # never the delivered note
    }
    writer_kind, writer_metadata = _schedule_writer(ctx)
    try:
        stored = upsert_scheduled_task(
            record, drive_root=drive_root, actor="agent:schedule_followup", task_id=task_id,
            writer_kind=writer_kind, declare=mine,
            writer_metadata={**writer_metadata, **({"owner_basis": owner_basis} if owner_basis else {})},
            reason=f"note registered by task {task_id}",
            host_followup={"followup_origin": origin, "followup_relation": relation})
    except ScheduleRefused as exc:
        return _publish_tool_result(ctx, ToolResult(
            status="unavailable", code="CAPABILITY_UNAVAILABLE",
            text=f"⚠️ CAPABILITY_UNAVAILABLE: FOLLOWUP_REFUSED: {exc.status}: {exc}"))
    except ScheduleStoreUnreadable:
        raise  # the caller's typed FOLLOWUP_STORE_UNAVAILABLE refusal owns this
    except Exception as exc:
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ERROR", text=(
            f"ERROR: FOLLOWUP_PERSIST_FAILED: {type(exc).__name__}: {exc}; inspect schedule {record['id']} before retrying")))
    timing, due, _ = receipt_words(stored, trigger, timezone)
    return (
        f"FOLLOWUP_SCHEDULED: note {stored.get('id')} registered {timing}. "
        f"Next due: {due}. Nothing wakes then: the host shows "
        "your objective verbatim in the owner's chat as a System row signed with when you wrote it and when "
        "it was due (after downtime, at the next start with both times"
        f"{', unless its end has come' if stored.get('until') else ''}). Pending follow-ups for this task: "
        f"{_pending_count(pending, stored)}; the owner can disable or delete it from the Schedules "
        f"surface.{_audit_note(stored)}{notes}{_hour_notes(drive_root, stored)}"
    )


def _register_followup(ctx: ToolContext, task_id: str, drive_root: Any,
                       objective: str, context: str, trigger: Dict[str, Any], cron: str,
                       timezone: str, timezone_note: str, origin: dict, relation: dict,
                       *, reasoning_effort: str = "", name: str = "", owner_basis: dict | None = None,
                       mine: bool = False, workspace: str = "", host_watch: dict | None = None,
                       keep_awake: bool | None = None, until: str = "") -> str:
    """Register the follow-up, then describe its saved definition and pending count."""
    from supervisor.queue import upsert_scheduled_task

    pending = _pending_for_task(task_id, drive_root)
    metadata_src = getattr(ctx, "task_metadata", None)
    root_task_id = metadata_src.get("root_task_id") if isinstance(metadata_src, dict) else None
    room = _schedule_room(ctx)
    source_chat_id, project_id = room["chat_id"], room["project_id"]
    record = {
        "id": f"followup-{task_id}-{uuid.uuid4().hex[:6]}",
        "name": name or f"Follow-up of task {task_id}",
        "source": FOLLOWUP_SOURCE,
        "enabled": True,
        "timezone": timezone,
        "trigger": trigger,
        **({} if keep_awake is None else {"keep_awake": keep_awake}),
        **({"until": until} if until else {}),
        "task": {
            "type": "task",
            "text": objective,
            **({"context": context} if context else {}),
            **({"reasoning_effort": reasoning_effort} if reasoning_effort else {}),
            **({"project_id": project_id} if project_id else {}),
            "metadata": {
                "source": FOLLOWUP_SOURCE,
                "origin_task_id": task_id,
                # `or ""` before str(): an absent/None root_task_id must fall back
                # to task_id, never become the literal string "None".
                "origin_root_task_id": str(root_task_id or "") or task_id,
                # TZ-2 B3: the same author stamp a promote carries — the successor's
                # first turn is this task's note, framed as such, never an owner directive.
                "objective_author": {"kind": "task", "task_id": task_id},
                **({"context_author": {"kind": "task", "task_id": task_id}} if context else {}),
            },
            **({"chat_id": source_chat_id} if source_chat_id not in (None, "") else {}),
        },
    }
    # The host writer persists this origin separately; the template is not its
    # authority. Only independent work uses the root-start exception and cause.
    writer_kind, writer_metadata = _schedule_writer(ctx)
    record["task"]["metadata"].update(declared_own_origin(writer_metadata) if mine else consciousness_origin_metadata(
        metadata_src, started_root=relation["kind"] == "independent",
        owner_basis=owner_basis if relation["kind"] == "independent" else None))
    from ouroboros.peer_letters import related_money

    # A letter's related step keeps that letter's producer cap beside the billing group its relation binds.
    record["task"]["metadata"].update(related_money(metadata_src, relation["kind"]))
    from ouroboros.owner_words import carried_owner_corpus
    from supervisor.schedule_lifecycle import schedule_source_facts

    # My human's words ride by value, as a drafted start's, the cited ones among them; none: no claim.
    # Declared own work carries none of my human's words (``mine`` and a cite are refused together).
    if not mine:
        words = [*carried_owner_corpus(ctx), *([owner_basis] if owner_basis else [])]
        if corpus := schedule_source_facts(ctx, words):
            record["task"]["metadata"]["owner_corpus"] = corpus
    contract = getattr(ctx, "task_contract", None)
    carrier = presence_root_carrier(metadata_src, task_contract=contract)
    carrier.pop(CARRIED_PLACE_CAPTURE_SHA, None)  # a schedule writes proof on its definition, not in the template
    # The resource choice rides BY VALUE (#1315); start_task's opt-out names the Project the author is in now (moved too).
    placed = str(placed_project_id(ctx) or "") if workspace.lower() == "none" and not carrier else ""
    if workspace:
        timezone_note += " " + ("Folder: none, so it never waits for a writer of this room's folder" if placed else
                                ignored_argument_note("workspace", workspace, "it takes 'none', for a Project's own work")) + "."
    if intent := {"kind": "explicit_none", "project_id": placed} if placed else followup_resource_intent(
            ctx, metadata_src, project_id):
        record["task"]["metadata"]["resource_intent"] = intent
    # The same Presence carrier a promote keeps: a speaker's metadata, or the binding a
    # promoted descendant root acts for; the ceiling rides by value and no Project is chosen,
    # so no room's default rides either (an older record's is ignored: ``task_project_membership``).
    # A new root authors its own assignment; it reads only its direct origin (``tool_access.scheduled_origin``, #1488).
    if carrier and isinstance(contract, dict):
        record["task"]["metadata"].update(carrier)
        record["task"]["task_contract"] = {
            key: value for key, value in contract.items()
            if key not in {"objective", "context", "expected_output", "acceptance_claims", "success_criteria",
                           "predecessor_authority", "context_requires_development"}}
        record["task"].pop("project_id", None)
        if intent.get("kind") == "room_default":  # its origin room's default would contradict the place's scope
            record["task"]["metadata"].pop("resource_intent", None)
    elif not carrier:
        # The owner's own work related to a place: an ordinary follow-up keeping only the relation.
        record["task"]["metadata"].update(presence_root_relation(metadata_src))
    from supervisor.queue import ScheduleRefused, ScheduleStoreUnreadable

    try:
        stored = upsert_scheduled_task(
            record, drive_root=drive_root, actor="agent:schedule_followup", task_id=task_id,
            writer_kind=writer_kind, declare=mine,
            writer_metadata={**writer_metadata, **({"owner_basis": owner_basis} if owner_basis else {})},
            reason=f"follow-up registered by task {task_id}",
            host_followup={"followup_origin": origin, "followup_relation": relation, **({PLACE_CAPTURE_SHA: capture}
                            if carrier.get("presence") and (capture := inherited_place_capture_sha(metadata_src)) else {})},
            # Host-authored provenance of a NAMED continuation (never payload/prose):
            # it keeps a consciousness follow-up out of the spontaneous-start cap.
            continuation_of=None if mine else {"task_id": task_id, "root_task_id": str(root_task_id or "") or task_id},
            host_watch=host_watch)
    except ScheduleRefused as exc:
        return _publish_tool_result(ctx, ToolResult(
            status="unavailable", code="CAPABILITY_UNAVAILABLE",
            text=f"⚠️ CAPABILITY_UNAVAILABLE: FOLLOWUP_REFUSED: {exc.status}: {exc}"))
    except ScheduleStoreUnreadable:
        raise  # the caller's typed FOLLOWUP_STORE_UNAVAILABLE refusal owns this
    except Exception as exc:
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ERROR", text=(f"ERROR: FOLLOWUP_PERSIST_FAILED: {type(exc).__name__}: {exc}")))
    timing, due, lifecycle = receipt_words(stored, trigger, timezone)
    return (
        f"FOLLOWUP_SCHEDULED: follow-up {stored.get('id')} registered as {timing}. "
        f"Next due: {due}. Future enqueue "
        "requires eligible relationship/controls and ordinary supervisor admission; "
        f"pending follow-ups for this task: {_pending_count(pending, stored)}. The "
        f"record is durable in state/scheduled_tasks.json and {lifecycle}; the owner can "
        f"disable or delete it from the Schedules surface. Relationship: {relation['kind']}; "
        f"hold: {stored.get('followup_hold') or 'none'}; wait: {stored.get('followup_wait') or 'none'}."
        f"{_audit_note(stored)}{timezone_note}{_hour_notes(drive_root, stored)}"
    )
