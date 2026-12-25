"""What starts a scheduled task: the triggers ``tools/followup.py`` accepts, and the only maker of a watch's read.

``run_at`` and ``cron`` are times; ``until`` ends a cron series, and the receipt says when it has no end. ``watch``
repeats one ordinary read my human asked me to follow and starts the work when its answer changes
(``supervisor/schedule_watch.py``). Later reads run with no model and no task around them, so
their right is fixed here, by the root task that holds it: the host verifies the cited owner words
(``owner_words.cited_owner_basis``) and ``ouroboros.watch_reader.bind_watch`` binds that exact tool and those arguments
to the access this task has. A delegated task, a Presence conversation, work acting for a place and work a linked
Ouroboros's letter began set or change no watch. A watch adds no right and no money, and an edit of one leaves the
schedule's author, destination, words and run history as they are.
"""

from __future__ import annotations

import copy
import json
from functools import partial
from typing import Any, Dict, Optional, Tuple

from ouroboros.deadline_utils import naive_instant, parse_deadline_ts
from ouroboros.dialogue_provenance import presence_caller_binding
from ouroboros.tools.arg_feedback import ignored_argument_note
from ouroboros.tools.tool_result import ToolResult, publish_no_effect
from ouroboros.utils import utc_now_iso

_STATUS = {"ACCESS_BLOCKED": "blocked", "TOOL_ARG_ERROR": "error", "CAPABILITY_UNAVAILABLE": "unavailable"}
NO_OWNER_CHOICE = object()
WINDOW_CADENCE_NOTE = "Window watches may make extra checks around an opening or expiry, at least 30 seconds apart."

WATCH_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "description": (
        "A read repeated without a model between checks, on my human's request cited in owner_words; a change in its "
        "answer starts the task. Every check costs what that tool costs, day and night; the host knows no price and asks "
        "nobody again, so my human hears the price and the interval only from me. It takes only a tool that declares "
        "itself a read. The first answer is the baseline; an already due window fires. The task sees counts/times or "
        "window keys in schedule_occurrence.watch, never the value or the arguments: its text needs a private pointer to "
        "them. An update gives the changed fields only. A different read, faster checks, more runs or reopening needs a "
        "request covering the change; a spent press cannot authorize it again."),
    "properties": {
        "tool": {"type": "string", "description": (
            "Exact name, as list_available_tools shows it, of a read published by an installed skill or of an MCP "
            "server's read that answers in JSON; built-in tools cannot be watched.")},
        "arguments": {"type": "object", "description": "That tool's real arguments, complete (max 8 KiB)."},
        "label": {"type": "string", "description": "What is watched, so my human recognises it: 'PR 12 checks', not 'status'."},
        "interval_minutes": {"type": "integer", "minimum": 1,
                             "description": "Regular interval between reads, in minutes. " + WINDOW_CADENCE_NOTE},
        "max_runs": {"type": "integer", "minimum": 0, "description": (
            "Task cap (default 1). 0 for ongoing watches. Mode windows ends after 1024 distinct windows at most.")},
        "mode": {"type": "string", "enum": ["change", "equals", "key", "windows"], "description": (
            "change: the selected value differs from the last answer. equals: it reaches `equals`. key: the selected "
            "list has new items. windows: the read itself returns upcoming time windows, and the work starts when one "
            "comes due.")},
        "path": {"type": "array", "items": {"type": ["string", "integer"]}, "description": (
            "Keys and list indexes from the answer's root to the watched field, as ['checks', 0, 'state']; omit for the "
            "whole answer.")},
        "equals": {"type": ["string", "number", "boolean", "null"], "description": "Mode equals: the exact JSON value to reach."},
    },
    "additionalProperties": False,
}


def _refused(ctx: Any, code: str, text: str) -> str:
    return publish_no_effect(ctx, ToolResult(status=_STATUS[code], code=code, text=text))


def schedule_owner_basis(ctx: Any, words: Any, choice: Any, *, watch: bool) -> tuple[dict | None, str]:
    """Ordinary citations keep their resolver; a watch selects a press within its held answers."""
    from ouroboros.owner_words import cited_owner_basis

    if choice is NO_OWNER_CHOICE:
        return cited_owner_basis(ctx, words, select_press=_select_watch_press if watch else None)
    if not watch:
        return None, "owner_choice applies only when setting or updating watch."
    if not isinstance(words, str) or not words.strip():
        return None, "With owner_choice, give the complete pressed label in owner_words, or that press's row address."
    kind, _, key = choice.partition(":") if isinstance(choice, str) else ("", "", "")
    if kind not in {"quiz", "submission"} or not key.strip():
        return None, "Use owner_choice='quiz:<quiz_id>' or 'submission:<key>' from a held answer."
    return cited_owner_basis(ctx, words, press_only=True, select_press=partial(_select_watch_press, choice=choice))


def _select_watch_press(presses, *, choice: str = ""):
    """Count distinct accepted presses, not mail copies; spent status cannot identify a question."""
    from ouroboros.owner_words import row_ref
    from ouroboros.schedule_contract import recorded_press

    matches = {}
    for item, label in presses:
        identity = recorded_press(item)
        selector = f"{identity[0]}:{identity[-1]}" if identity else ""
        if choice and choice != selector:
            continue
        key = tuple(identity) if identity else len(matches)
        reply = item.get("reply_to") or {}
        if prior := matches.get(key):
            before = prior[0].get("reply_to") or {}
            if any(before.get(k) and reply.get(k) and before[k] != reply[k] for k in ("address", "text")):
                return None, "The held copies disagree on the choice's question. Cite a direct request instead."
            if before.get("text") or not reply.get("text"):
                continue
        matches[key] = item, label, selector
    if len(matches) <= 1:
        match = next(iter(matches.values()), None)
        return (match[:2] if match else None), ""
    examples = list(matches.values())[:8]
    hints = ", ".join(f"{selector or 'no verified ID'} ({row_ref(item) or 'no delivery address'})"
                      for item, _, selector in examples)
    remaining = len(matches) - len(examples)
    more = f" and {remaining} more" if remaining else ""
    return None, f"Several held choices match owner_words. Specify one with owner_choice: {hints}{more}."


def _is_delegated_subagent(ctx: Any) -> bool:
    """Fail closed for delegated profiles, even when lineage metadata is stale."""
    try:
        from ouroboros.tool_access import active_tool_profile

        profile = str(active_tool_profile(ctx) or "").strip()
    except Exception:
        return True
    return profile in {"acting_subagent", "local_readonly_subagent"} or any(
        isinstance(data := getattr(ctx, attr, None), dict) and str(data.get("delegation_role") or "").strip() == "subagent"
        for attr in ("task_metadata", "task_contract")
    )


def _root_schedule_mutation_authorized(ctx: Any) -> bool:
    """Only a resolved top-level principal, never delegated metadata alone, may change schedules."""
    try:
        from ouroboros.tool_access import _TOP_LEVEL_PRINCIPAL_PROFILES, active_tool_profile

        profile = str(active_tool_profile(ctx) or "").strip()
    except Exception:
        return False
    return profile in _TOP_LEVEL_PRINCIPAL_PROFILES and not _is_delegated_subagent(ctx)


def _door(ctx: Any) -> str:
    """Why this caller may not set or change a watch, else ""."""
    from ouroboros.peer_letters import letter_origin

    if presence_caller_binding(ctx) is not None:
        return ("a Presence conversation and work acting for a place set no watch. My human's private work can: start it "
                "with start_task(destination='owner', owner_quote=<their held answer to a private question>)")
    if letter_origin(getattr(ctx, "task_metadata", None)) is not None:
        return "work that began with a linked Ouroboros's letter sets no watch"
    if not _root_schedule_mutation_authorized(ctx):
        return "only a root task sets a watch. Report the read and the change to wait for to your parent"
    return ""


def end_argument(value: Any) -> str:
    """A schedule tool's ``until`` as the row stores it; blank and ``NO_END`` are no end. ValueError says what to fix."""
    from ouroboros.schedule_contract import NO_END, normalize_until

    return "" if isinstance(value, str) and value.strip().lower() == NO_END else normalize_until(value)


def creation_trigger(ctx: Any, params: Dict[str, Any], *, notify: bool) -> Tuple[Dict[str, Any], str]:
    """``({"trigger", "timezone", "until", "note", "watch"}, "")`` from exactly one of run_at, cron or watch, else
    ``({}, refusal)``. ``watch``: the checked definition whose read ``bind_read`` still has to bind, or None."""
    run_at_raw = str(params.get("run_at") or "").strip()
    cron, watch = str(params.get("cron") or "").strip(), params.get("watch")
    if sum((bool(run_at_raw), bool(cron), watch is not None)) != 1:
        return {}, _refused(ctx, "TOOL_ARG_ERROR", (
            "ERROR: FOLLOWUP_TRIGGER_REQUIRED: supply exactly one of run_at (one-shot), cron (recurring) or watch "
            "(when a read's answer changes). Nothing was scheduled."))
    timezone = str(params.get("timezone") or "").strip()
    note = ""
    try:
        until = end_argument(params.get("until"))
    except ValueError as exc:
        return {}, _refused(ctx, "TOOL_ARG_ERROR", f"ERROR: FOLLOWUP_UNTIL_INVALID: {exc}. Nothing was scheduled.")
    if until and not cron:
        return {}, _refused(ctx, "TOOL_ARG_ERROR", (
            "ERROR: FOLLOWUP_UNTIL_NOT_RECURRING: until ends a recurring cron series; run_at starts once, and a watch "
            "ends at watch.max_runs. Omit until. Nothing was scheduled."))
    if watch is not None:
        from ouroboros.schedule_contract import normalize_watch

        if notify:
            return {}, _refused(ctx, "TOOL_ARG_ERROR", (
                "ERROR: FOLLOWUP_NOTIFY_WATCH: a note is shown at a time; a watch starts a task. Give the note run_at or "
                "cron, or omit notify. Nothing was scheduled."))
        if refusal := _door(ctx):
            return {}, _refused(ctx, "ACCESS_BLOCKED", f"ERROR: FOLLOWUP_WATCH_REFUSED: {refusal}. Nothing was scheduled.")
        try:
            wanted = normalize_watch(watch)
        except ValueError as exc:
            return {}, _refused(ctx, "TOOL_ARG_ERROR", f"ERROR: FOLLOWUP_WATCH_INVALID: {exc}. Nothing was scheduled.")
        if timezone:
            note = " " + ignored_argument_note("timezone", timezone, "a watch fires on a change, not at a local time") + "."
        return {"trigger": wanted["trigger"], "timezone": "", "until": "", "note": note, "watch": wanted}, ""
    if cron:
        from ouroboros.schedule_contract import cron_error, timezone_error

        if error := cron_error(cron):
            return {}, _refused(ctx, "TOOL_ARG_ERROR", f"ERROR: FOLLOWUP_CRON_INVALID: {error}. Nothing was scheduled.")
        if error := timezone_error(timezone):
            return {}, _refused(ctx, "TOOL_ARG_ERROR", f"ERROR: FOLLOWUP_TIMEZONE_INVALID: {error}. Nothing was scheduled.")
        trigger = {"type": "cron", "expr": cron}
        if until:
            from supervisor.queue_schedules import ScheduleRefused
            from supervisor.schedule_time import edited_next_run

            try:  # the writer's own rule, asked before anything is prepared
                edited_next_run({}, {"trigger": trigger, "timezone": timezone, "until": until})
            except ScheduleRefused as exc:
                return {}, _refused(ctx, "TOOL_ARG_ERROR", f"ERROR: FOLLOWUP_UNTIL_INVALID: {exc}. Nothing was scheduled.")
        return {"trigger": trigger, "timezone": timezone, "until": until, "note": "", "watch": None}, ""
    instant = parse_deadline_ts(run_at_raw)
    if timezone and instant is not None:
        if naive_instant(run_at_raw):
            # A zone beside a run_at WITHOUT an offset asks for something: ignoring it would
            # schedule the naive time as UTC, hours away from what was meant.
            return {}, _refused(ctx, "TOOL_ARG_ERROR", (
                f"ERROR: FOLLOWUP_TIMEZONE_WITH_RUN_AT: run_at={run_at_raw!r} carries no UTC offset and "
                f"timezone={timezone!r} applies only to recurring cron follow-ups. Put the offset into run_at "
                "(example: 2026-08-19T12:20:00+03:00) and omit timezone. Nothing was scheduled."))
        # run_at with its own offset is an absolute instant: a zone beside it asks for nothing.
        note = " " + ignored_argument_note(
            "timezone", timezone, "it applies only to recurring cron follow-ups; run_at carries its own offset") + "."
        timezone = ""
    if instant is None:
        return {}, _refused(ctx, "TOOL_ARG_ERROR", (
            f"ERROR: FOLLOWUP_RUN_AT_INVALID: {run_at_raw!r} is not a parseable ISO 8601 instant. "
            "Example: 2026-08-19T12:20:00+03:00 (naive times read as UTC). Nothing was scheduled."))
    return {"trigger": {"type": "once", "run_at": instant.isoformat()}, "timezone": timezone, "until": "", "note": note,
            "watch": None}, ""


def bind_read(ctx: Any, wanted: Dict[str, Any], owner_basis: Any, *, nothing: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """``(private, "")``: the stored half of a watch (``schedule_watch``), or ``(None, refusal)``.

    The one place a read is bound: on my human's verified words, for exactly this tool and these arguments, with the
    rights of the calling task. ``nothing`` says what did not happen. A refusal's text reaches this reply only."""
    from ouroboros.owner_words import CITED
    from supervisor.schedule_watch import LOST_ACCESS

    if not isinstance(owner_basis, dict) or owner_basis.get("basis") != CITED:
        return None, _refused(ctx, "TOOL_ARG_ERROR", (
            "ERROR: FOLLOWUP_WATCH_OWNER_WORDS: a watch repeats its read without asking again, so cite in owner_words "
            f"the request of my human that this read follows. {nothing}"))
    request = _request(ctx, owner_basis)
    if request is None:
        return None, _refused(ctx, "TOOL_ARG_ERROR", (
            "ERROR: FOLLOWUP_WATCH_OWNER_WORDS: the identity of this recorded choice could not be verified. "
            f"Cite a direct request or an identifiable choice. {nothing}"))
    tool, arguments = wanted["trigger"]["tool"], wanted["arguments"]
    try:
        from ouroboros.watch_reader import bind_watch

        binding = bind_watch(ctx, tool, copy.deepcopy(arguments))
        plain = isinstance(binding, dict) and bool(binding) and json.loads(json.dumps(binding, allow_nan=False)) == binding
    except ValueError as exc:
        code = "ACCESS_BLOCKED" if getattr(exc, "code", "") in LOST_ACCESS else "TOOL_ARG_ERROR"
        return None, _refused(ctx, code, f"ERROR: FOLLOWUP_WATCH_REFUSED: {tool}: {exc}. {nothing}")
    except ImportError:
        return None, _refused(ctx, "CAPABILITY_UNAVAILABLE", (
            f"⚠️ CAPABILITY_UNAVAILABLE: this installation has no watch reader. {nothing}"))
    except Exception as exc:  # noqa: BLE001 - an unexpected failure binds nothing, and says so
        return None, _refused(ctx, "CAPABILITY_UNAVAILABLE", (
            f"⚠️ CAPABILITY_UNAVAILABLE: {tool} could not be bound ({type(exc).__name__}). {nothing}"))
    if not plain:
        return None, _refused(ctx, "CAPABILITY_UNAVAILABLE", (
            f"⚠️ CAPABILITY_UNAVAILABLE: {tool} has no usable binding. {nothing}"))
    return {"arguments": copy.deepcopy(arguments), "binding": binding,
            **({"equals": wanted["equals"]} if "equals" in wanted else {}), **request}, ""


def _request(ctx: Any, owner_basis: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Retain the owner's one press across transport copies, independent of when or where we bind."""
    from ouroboros.answer_facts import OWNER_PRESS
    from ouroboros.schedule_contract import recorded_press

    by = {"task_id": str(getattr(ctx, "task_id", "") or ""), **{
        key: owner_basis[key] for key in ("source", "msg_id", "cited") if owner_basis.get(key)}}
    if by.get("source") == OWNER_PRESS:
        if (press := recorded_press(owner_basis)) is None:
            return None
        by["press"] = press
    return {"bound_at": utc_now_iso(), "bound_by": by}


def watch_patch(ctx: Any, row: Optional[dict], schedule_id: str, watch: Any, owner_basis: Any) -> Tuple[Dict[str, Any], str]:
    """``({"trigger", "watch"}, "")``: an update's watch half, computed from the row as it stands and refused under
    the write lock if it changed since (``schedule_watch.settle``); or ``({}, refusal)``. Nothing is written here."""
    from ouroboros.owner_words import CITED
    from ouroboros.schedule_contract import normalize_watch, watch_json_key
    from supervisor.schedule_watch import _asks_more, edit_basis, exhausted, is_watch

    if refusal := _door(ctx):
        return {}, _refused(ctx, "ACCESS_BLOCKED", f"ERROR: FOLLOWUP_WATCH_REFUSED: {refusal}. Nothing changed.")
    wanted_id = str(schedule_id or "").strip()
    if row is None or row.get("id") != wanted_id:
        return {}, publish_no_effect(ctx, json.dumps({"ok": False, "status": "not_found", "schedule_id": schedule_id}),
                                     tool_name="manage_schedules")
    stored = row.get("watch") if is_watch(row) and isinstance(row.get("watch"), dict) else None
    try:
        wanted = normalize_watch(watch, row.get("trigger"), stored)
    except ValueError as exc:
        return {}, _refused(ctx, "TOOL_ARG_ERROR", f"ERROR: FOLLOWUP_WATCH_INVALID: {exc}. Nothing changed.")
    cited = isinstance(owner_basis, dict) and owner_basis.get("basis") == CITED
    private = {key: value for key, value in (stored or {}).items() if key != "equals"}
    if "equals" in wanted:
        private["equals"] = wanted["equals"]
    candidate = {**row, "trigger": wanted["trigger"], "watch": private}
    widens = is_watch(row) and _asks_more(row, candidate)
    revives = bool(row.get("completed_at")) and not exhausted(candidate)
    if wanted["rebind"] or (cited and ("tool" in watch or widens or revives)):
        checked, refusal = bind_read(ctx, wanted, owner_basis, nothing="Nothing changed.")
        if refusal:
            return {}, refusal
        same_binding = watch_json_key(checked["binding"]) == watch_json_key(private.get("binding"))
        if "tool" not in watch and not same_binding:
            return {}, _refused(ctx, "ACCESS_BLOCKED", (
                "ERROR: FOLLOWUP_WATCH_REFUSED: the retained read no longer resolves to the same access. "
                "To bind it again, verify the source and supply both watch.tool and watch.arguments. Nothing changed."))
        if wanted["rebind"] or widens or revives or not same_binding:
            private = checked if "tool" in watch else {
                **private, "bound_at": checked["bound_at"], "bound_by": checked["bound_by"]}
    return {"trigger": wanted["trigger"], "watch": {"basis": edit_basis(row), "private": private}}, ""


def awake_words(stored: Dict[str, Any], *, off: bool = False) -> str:
    """What a receipt says of this computer sleeping at the schedule's hour; where it cannot be asked, only that the
    choice changes nothing. ``off``: the mind's own schedule waits for Consciousness, and so does this request."""
    from ouroboros.stay_awake import UNTIL_THEN, supported
    from supervisor.schedule_time import keeps_awake

    if not supported():
        return " Nothing here asks this computer to stay awake, so keep_awake changes nothing." if stored.get("keep_awake") else ""
    kind = (stored.get("trigger") or {}).get("type")
    if kind == "watch":
        return " A watch has no hour of its own: this computer is not kept awake for it." if stored.get("keep_awake") else ""
    if keeps_awake(stored):  # a recurring hour is always ahead, so its human always hears of it (owner, 23.12.2026)
        return (" Once it is on:" if off else "") + (UNTIL_THEN if kind == "once" else
            " While this schedule is on, this computer on mains power is asked never to fall asleep by itself: tell your "
            "human so. A closed lid still puts it to sleep; keep_awake=false lets it sleep.")
    return (" If this computer has fallen asleep by then, the run starts when it wakes"
            + (", unless its end has come" if stored.get("until") else "")
            + "; keep_awake=true keeps it awake for this hour on mains power.")


def receipt_words(stored: Dict[str, Any], trigger: Dict[str, Any], timezone: str) -> Tuple[str, str, str]:
    """``(timing, next due, lifecycle)`` of a registered follow-up, for its receipt."""
    if trigger["type"] == "watch":
        runs = trigger["max_runs"]
        window = trigger["mode"] == "windows"
        timing = f"a watch of {trigger['label']!r} ({trigger['tool']} every {trigger['interval_minutes']} min"
        timing += (" normally" if window else "") + f", mode {trigger['mode']})"
        next_due = ("when a window is due; the first read runs shortly and lists its windows. "
                    + WINDOW_CADENCE_NOTE.removesuffix(".")
                    if window else "when that changes; the first read runs shortly and is only the baseline")
        return (timing, next_due,
                "starts this work each time until stopped" if not runs else f"starts this work at most {runs} time(s)")
    if trigger["type"] == "once":
        return (f"once at/after {trigger['run_at']}", str(stored.get("next_run_at") or trigger["run_at"]),
                "fires exactly once")
    from supervisor.schedule_view import told_end

    end = told_end(stored)["until"] if stored.get("until") else ""
    return (f"recurring cron {trigger['expr']} ({timezone or 'system local time'})"
            + (f" until {end}; nothing new starts then or later" if end else " with no end (until sets one)"),
            str(stored.get("next_run_at") or "not determined"),
            "remains active after each run until its end, then finishes" if end else
            "remains active after each run until someone stops it")
