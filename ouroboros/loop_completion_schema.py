"""Materialize the permitted completion schema when finalization needs the front door.

An older schedule's runs keep the frozen Presence ceiling and speaker carrier their template copied by value:
``finish_task`` is outside that ceiling and new registries publish no ``presence_finish``, so a held report could
never be selected (#3687). Exactly such a run, confirmed by its own canonical admission receipt, gets the old name
back as a narrow adapter of the ordinary completion request: the report its author selects becomes the run's quiet
record. It grants no other tool, sends nothing and leaves every other task, chat or Presence turn as it was.
"""
from __future__ import annotations
import hashlib
import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ouroboros.loop_delivery import DeliveryCandidate

SCHEDULE_DOOR = "presence_finish"
_SELECTION_ARGUMENTS = frozenset({"message", "answer_sha256"})  # what the author selects; the rest of the call is the host's
# Ordinary refusals a repeated call cannot pass (an explicit prohibition, a Safety return, a withheld or fixed
# argument), each with the host's own short words: the only explanation a refused run's notice carries. A Safety
# outage, an owner control, a busy store and a correctable argument are not final.
_FINAL_REFUSALS = {
    "RESOURCE_CONSTRAINT_BLOCKED": "this run's constraints do not allow its completion",
    "SAFETY_RETURNED": "the Safety check returned its completion",
    "ACCESS_BLOCKED": "this run's access does not allow its completion",
    "LEGACY_BLOCKED": "its confirmation attempt was blocked",
    "WORKSPACE_BLOCKED": "its workspace does not allow its completion",
}
_SCHEMA = {"name": SCHEDULE_DOOR, "description": (
    "Finish or stop this scheduled run, the completion its older schedule keeps. Select its complete report: message "
    "with the exact bytes, or answer_sha256 of the retained or whole held answer the host offered. The report stays "
    "this run's record in its task result: nothing is posted or sent, whatever outcome says, and an earlier confirmed "
    "send is never repeated. action=stop with a rationale records unfinished work. Review, Safety and your human's "
    "controls apply as to any finish."), "parameters": {"type": "object", "properties": {
        "outcome": {"type": "string", "enum": ["message", "silent", "tool_delivered", "deferred"],
                    "description": "The older call's word; every outcome is recorded the same way."},
        "message": {"type": "string", "description": "The complete report."},
        "answer_sha256": {"type": "string", "description": "Exact offered retained or whole held answer hash."},
        "action": {"type": "string", "enum": ["finish", "stop"], "default": "finish"},
        "rationale": {"type": "string", "description": "For stop, what remains unfinished and why you end now; for "
                                                       "a finish with pending_review=finish, why you accept it now."},
        "pending_review": {"type": "string", "enum": ["wait", "finish"]},
        "acceptance_subject": {"type": "object", "properties": {"owner_source_sha256": {"type": "string"},
            "effective_criteria": {"type": "string"}, "material_tool_indices": {"type": "array", "items": {"type": "integer"}},
        }, "required": ["owner_source_sha256"]}}}}


def completion_schema(tools: Any, schemas: list | None = None) -> str:
    """Materialize the current permitted front door, including cold/Nano holds."""
    from ouroboros.tools.tool_discovery import mark_text_schemas

    ctx = tools._ctx
    name = "finish_task"
    if getattr(ctx, "_late_report_ref", ""):
        from ouroboros.tool_policy import initial_tool_schemas

        projected = mark_text_schemas(tools, initial_tool_schemas(tools))
        if schemas is not None and schemas != projected:
            schemas[:] = projected
            _completion_schema_changed(ctx, name if projected else "")
        return name if projected else "no currently permitted completion tool"
    getter = getattr(tools, "get_schema_by_name", None)
    if not callable(getter):
        return name
    # An already-running pre-upgrade registry can still own its frozen completion
    # tool, and a confirmed run of an older schedule its adapter; new focuses have no ceiling.
    if (getattr(ctx, "task_contract", {}) or {}).get("capability_ceiling") and getter(SCHEDULE_DOOR) is None:
        entry = schedule_door_entry(ctx)  # a busy first read is not a lifetime unbind: the next entry reads again
        if entry is not None and SCHEDULE_DOOR not in getattr(tools, "_entries", {}):
            tools.register(entry, origin="ouroboros.loop_completion_schema.schedule_door_entry")
    if (getattr(ctx, "task_contract", {}) or {}).get("capability_ceiling") and getter(SCHEDULE_DOOR) is not None:
        name = SCHEDULE_DOOR
    schema = getter(name)
    if schema is None:
        return "no currently permitted completion tool"
    if schemas is not None and not any(row.get("function", {}).get("name") == name for row in schemas):
        schemas.extend(mark_text_schemas(tools, [schema]))
        _completion_schema_changed(ctx, name)
    return name


def _completion_schema_changed(ctx: Any, name: str) -> None:
    from ouroboros.usage_accounting import invalidate_task_cache_splits

    invalidate_task_cache_splits(getattr(ctx, "task_id", ""))
    notice = f"Current permitted completion schema loaded: {name}." if name else "No completion tool is permitted here."
    getattr(ctx, "messages", []).append({"role": "user", "content":
        f"[SYSTEM NOTICE] {notice} The schema prefix changed."})


def _occurrence(ctx: Any) -> dict | None:
    """The work, schedule and occurrence a Presence-carrying run names for itself, or ``None``; reads nothing."""
    metadata = getattr(ctx, "task_metadata", None)
    occurrence = metadata.get("schedule_occurrence") if isinstance(metadata, dict) else None
    if not isinstance(occurrence, dict) or not isinstance(metadata.get("presence"), dict):
        return None
    door = {"task_id": str(getattr(ctx, "task_id", "") or ""), "schedule_id": str(occurrence.get("schedule_id") or ""),
            "token": str(occurrence.get("token") or "")}
    return door if all(value.strip() for value in door.values()) else None


def schedule_door(ctx: Any) -> dict | None:
    """The run this door serves, confirmed by one canonical receipt, else ``None``.

    A root (or its hard-timeout retry: ``resolve_task_lineage``) whose frozen Presence ceiling still decodes and whose
    root record holds the accepted admission receipt of exactly this occurrence (``schedule_admission``: its frozen
    task that root, its schedule and token those of ``metadata.schedule_occurrence``). The receipt is read with the
    store's ordinary waiting read; an unreadable or busy read that never completes is unknown, never a confirmation,
    and the run's next binding reads again.
    """
    from ouroboros.presence_authority import presence_ceiling_from_context
    from ouroboros.schedule_continuation import admission_basis
    from ouroboros.task_results import load_task_result, resolve_ctx_lineage
    from ouroboros.tool_access import canonical_data_root

    door = _occurrence(ctx)
    lineage = resolve_ctx_lineage(ctx) if door else {}
    if door is None or not lineage["is_root_task"]:
        return None
    root_id = lineage["root_task_id"]
    try:
        if presence_ceiling_from_context(ctx) is None:
            return None
        result = load_task_result(canonical_data_root(ctx), root_id, strict=True)
    except Exception:
        return None
    result = result if isinstance(result, dict) else {}
    if lineage.get("is_retry_root_attempt") and not _retry_chain_reaches(
            ctx, root_id, str(getattr(ctx, "task_id", "") or ""), lineage["timeout_retry_from"]):
        return None  # metadata alone is not admission: the stored chain must reciprocate back to the root
    receipt = result.get("schedule_admission") if isinstance(result.get("schedule_admission"), dict) else {}
    basis = admission_basis(result, root_id)
    if (receipt.get("status") != "accepted" or basis is None or basis["schedule_id"] != door["schedule_id"]
            or basis["occurrence_token"] != door["token"] or str(result.get("root_task_id") or "") != root_id):
        return None
    return {**door, "root_task_id": root_id}


def _retry_chain_reaches(ctx: Any, root_id: str, attempt_id: str, claimed: str) -> bool:
    """Walk stored timeout-retry rows back from this attempt to its root, as the queue's lineage walk does.

    Each attempt names its IMMEDIATE predecessor in all three links, that predecessor names this exact attempt in both
    ``superseded_by`` and ``retry_task_id``, and every intermediate predecessor carries the same logical root; the
    attempt's stored predecessor is the one its own lineage (``claimed``) names. An unreadable row, a one-sided link,
    a cycle or an overlong chain is unconfirmed, never admission."""
    from ouroboros.task_results import load_task_result
    from ouroboros.tool_access import canonical_data_root

    data_root, current_id, seen = canonical_data_root(ctx), attempt_id, {attempt_id}
    try:
        for _ in range(64):
            current = load_task_result(data_root, current_id, strict=True) or {}
            predecessor_id = str(current.get("timeout_retry_from") or "")
            if (not predecessor_id or predecessor_id in seen or (current_id == attempt_id and predecessor_id != claimed)
                    or any(str(current.get(key) or "") != predecessor_id
                           for key in ("supersedes_task_id", "original_task_id"))):
                return False
            predecessor = load_task_result(data_root, predecessor_id, strict=True) or {}
            if (str(predecessor.get("superseded_by") or "") != current_id
                    or str(predecessor.get("retry_task_id") or "") != current_id):
                return False  # the reciprocal pair, never one of its two halves
            if predecessor_id == root_id:
                return True
            if str(predecessor.get("root_task_id") or "") != root_id:
                return False
            seen.add(predecessor_id)
            current_id = predecessor_id
    except Exception:
        return False
    return False


def schedule_door_entry(ctx: Any) -> Any:
    """The adapter's entry for a confirmed run, which ``ctx`` records beside the run it serves; else ``None``.
    Any other context is left as it was, a door it held before excepted (cleared)."""
    from ouroboros.tools.registry import ToolEntry

    door = schedule_door(ctx)
    if door is not None or getattr(ctx, "_schedule_door", None) is not None:
        ctx._schedule_door = door
    return None if door is None else ToolEntry("presence_finish", _SCHEMA, schedule_finish, safety_policy="check")


def legacy_selection_error(ctx: Any, request: dict, text: str | None, calls: list) -> str:
    """Prove that an executed legacy door selected these exact bytes, including after a cold restore."""
    from ouroboros.task_finalization import schedule_report_ctx

    if not schedule_report_ctx(ctx) or request.get("source") != SCHEDULE_DOOR:
        return ""
    if fixed_arguments(ctx):
        return "SCHEDULE_REPORT_FIXED_ARGUMENT: a frozen binding cannot restore the author's selection"
    receipt = next((call for call in reversed(calls) if call.get("tool") == SCHEDULE_DOOR and not call.get("is_error")), None)
    if receipt is None:
        return "selection_unproven: no successful presence_finish receipt for the restored selection"
    args = (receipt or {}).get("args") or {}
    for row in reversed(getattr(ctx, "messages", [])):
        for call in row.get("tool_calls") or []:
            if call.get("id") == receipt.get("tool_call_id"):
                raw = (call.get("function") or {}).get("arguments")
                try:
                    args = json.loads(raw or "{}")
                except (TypeError, ValueError, json.JSONDecodeError):
                    pass
                break
        else:
            continue
        break
    if not isinstance(args, dict):
        return "selection_unproven: the saved presence_finish arguments are unavailable"
    if "answer" in request and args.get("message") != text:
        return "selection_mismatch: the restored literal differs from the executed presence_finish message"
    if "answer_sha256" in request and args.get("answer_sha256") != request.get("answer_sha256"):
        return "selection_mismatch: the restored hash differs from the executed presence_finish selector"
    return ""


def _restored_schedule_selection_error(ctx: Any, request: dict, trace: dict) -> str:
    """Check the executed choice against the frozen candidate without taking a new evidence reading."""
    candidate = getattr(ctx, "_delivery_candidate", None)
    if candidate is None:
        return "selection_unavailable: no restored candidate for presence_finish"
    if (request.get("answer") != candidate.full_text if "answer" in request
            else request.get("answer_sha256") != candidate.content_sha256):
        return "selection_mismatch: the restored candidate differs from the selected report"
    observation = request.get("observation") or {}
    calls = (trace.get("tool_calls") or [])[int(observation.get("tool_count") or 0):]
    return legacy_selection_error(ctx, request, candidate.full_text, calls)


def validate_restored_schedule_selection(tools: Any, limit_ctx: Any, request: dict) -> bool:
    """Keep an accepted, proven selection byte-exact; on a gap hold it through the existing control path."""
    from ouroboros.loop_delivery import _arm_delivery_control, observe_completion_hold

    ctx, trace = tools._ctx, limit_ctx.llm_trace
    if not (error := _restored_schedule_selection_error(ctx, request, trace)):
        return True
    ctx._completion_request = ctx._completion_selected = ctx._presence_completion = None
    ctx._presence_completion_accepted = False
    _arm_delivery_control(tools, limit_ctx, trace)
    limit_ctx.messages.append({"role": "user", "content": "[SYSTEM NOTICE] Completion held: " + error})
    observe_completion_hold(tools, limit_ctx, "resume", "selection_refused", error.split(":", 1)[0])
    return False


def resolve_completion_selection(tools: Any, limit_ctx: Any, content: Any, *, emit_progress=None) -> bool | None:
    """Select via the common delivery path; None means a restored scheduled report must wait."""
    from ouroboros.loop_delivery import consume_completion_request
    from ouroboros.task_finalization import schedule_report_ctx

    ctx = tools._ctx
    selected = getattr(ctx, "_completion_selected", None)
    if isinstance(selected, dict) and selected.get("source") == SCHEDULE_DOOR:
        if schedule_report_ctx(ctx):
            if not validate_restored_schedule_selection(tools, limit_ctx, selected):
                return None
        else:  # keep the existing cold selection path of interactive turns
            ctx._completion_request, selected = selected, None
    return bool(selected) or consume_completion_request(tools, limit_ctx, limit_ctx.llm_trace, content,
                                                        emit_progress=emit_progress)


def _draft_hold_cause(ctx: Any, request: dict, error: str, *, source_moved: bool, subject_refused: bool) -> str:
    """A hold for dialogue, not just the loss or movement of a completion fence."""
    from ouroboros.loop_messages import ACK_OWNER_INPUT_UNREAD, ACK_OWNER_SOURCE_CHANGED
    from ouroboros.owner_mailbox import KIND_OWNER_TEXT, KIND_TASK_MESSAGE
    from ouroboros.owner_words import OWNER_WORD_SOURCES
    from ouroboros.safety_evidence import stamp_voice

    observation = request.get("observation") or {}
    if source_moved:
        cause = "owner_input_changed"
    elif subject_refused:
        ack = getattr(ctx, "_acceptance_source_ack", None)
        if ack is None or not error.startswith(ack.cause + " "):
            return ""
        if ack.cause == ACK_OWNER_INPUT_UNREAD:
            dialogue = {"direct_incoming", KIND_OWNER_TEXT, f"{KIND_TASK_MESSAGE}:ancestor_task"}
            if dialogue.intersection(ack.facts.get("pending_kinds") or ()):
                return ack.cause
            # A quiz answer's kind alone cannot tell a comment from a bare press: the typed snapshot does.
            return ack.cause if ack.facts.get("pending_quiz_comment") else ""
        if ack.cause != ACK_OWNER_SOURCE_CHANGED:
            return ""
        observation, cause = observation.get("subject") or {}, ack.cause
    else:
        return ""
    # A corpus comparison can also differ after a press, read receipt, or generation-only change.
    # Look only at addressed words actually added since the observation; old snapshots offer nothing new.
    count = observation.get("owner_row_count")
    if type(count) is not int or count < 0:
        return ""
    rows = (getattr(ctx, "_owner_directives", None) or [])[count:]
    return cause if any(isinstance(row, dict) and not row.get("carried") and (
        row.get("source") == "principal_task_message"
        or row.get("source") in OWNER_WORD_SOURCES and stamp_voice(row) == "owner"
    ) for row in rows) else ""


def acceptance_subject_error(subject: Any, count: int, default_indices: Any) -> str:
    """Validate a subject's arguments without recording any acknowledgement."""
    if not isinstance(subject, dict) or getattr(subject, "duplicate_keys", set()) or set(subject) - {
        "owner_source_sha256", "effective_criteria", "material_tool_indices",
    }:
        return "acceptance_subject requires an exact owner source and optional criteria/tool indices"
    if "effective_criteria" in subject and (not isinstance(subject["effective_criteria"], str)
                                            or not subject["effective_criteria"].strip()):
        return "effective_criteria must state the complete current requirements"
    indices = subject.get("material_tool_indices", default_indices)
    if not isinstance(indices, (list, tuple)) or any(type(i) is not int or not 0 <= i < count for i in indices):
        return "material_tool_indices must address tool results available to this Main turn"
    if not isinstance(subject.get("owner_source_sha256"), str):
        return "acceptance_subject.owner_source_sha256 must be the observed selector's sha256 string"
    return ""


def offer_refused_answer(ctx: Any, request: dict, text: str | None, error: str, conflict: Any, *,
                         source_moved: bool, subject_refused: bool) -> str:
    """Keep the whole answer a ``finish_task`` call offered when new owner-authority input held it (#4469), and name it.

    The fence stays: these bytes are not selected, retained, published or shown, and an earlier candidate keeps its
    bytes, revision, control and silence. After reading the input the author's next explicit selection may name them
    by ``answer_sha256`` (``offered_selection``) and passes every check a selection passes; a later refusal of this
    kind offers its own call's bytes instead, and an accepted selection ends the offer. Returns the sentence the hold
    notice adds, or "" where the call offered no whole answer of its own (a hash selection, silence without words,
    contradictory or unknown sibling requests) or another cause held it, leaving an earlier offer as it was."""
    if (conflict is not False or request.get("source") != "finish_task" or request.get("action") != "finish"
            or "answer" not in request or not isinstance(text, str) or not text.strip()):
        return ""
    # A corpus move is checked before the ordinary acknowledgement. It cannot turn an independently
    # invalid subject into an eligible literal draft.
    observed = (request.get("observation") or {}).get("subject") or {}
    subject = request.get("acceptance_subject")
    if subject is not None and (acceptance_subject_error(
            subject, int(observed.get("tool_count") or 0), getattr(ctx, "_delivery_material_tool_indices", ()))
            or subject["owner_source_sha256"] != observed.get("owner_source_sha256")):
        return ""
    if not (code := _draft_hold_cause(ctx, request, error, source_moved=source_moved, subject_refused=subject_refused)):
        return ""
    sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
    # ``author``: the send that wrote it, alone able to repair it once chosen (``mermaid_repair.authoring_route``);
    # ``attempt``: the attempt whose call wrote these bytes, when known (``delivery_facts.note_author``)
    ctx._completion_offered = {"answer_sha256": sha256, "answer": text, "refusal": code,
                               "author": request.get("_answer_route", {}),
                               **({"attempt": staged} if (staged := written_by(ctx, request, "answer")) is not None
                                  else {})}
    return ("; the whole answer this call offered is kept unselected as answer_sha256=" + sha256
            + ": after reading the new input, select it by that hash with the fresh owner-source selector, "
              "or supply complete bytes")


def offered_selection(offered: Any, selector: Any) -> tuple[str, str] | None:
    """``(bytes, "")`` when ``selector`` names the unselected answer a held call offered (``offer_refused_answer``)."""
    text = offered.get("answer") if isinstance(offered, dict) else None
    if (selector and isinstance(text, str) and offered.get("answer_sha256") == selector
            and hashlib.sha256(text.encode("utf-8")).hexdigest() == selector):
        return text, ""
    return None


def completion_offer_selection(ctx: Any, request: dict) -> tuple[str | None, str] | None:
    """Resolve the offered bytes, not their authority. Both rails must still validate the subject."""
    if request.get("source", "finish_task") != "finish_task" or request.get("action") != "finish":
        return None
    if offered := offered_selection(getattr(ctx, "_completion_offered", None), request.get("answer_sha256")):
        return offered if request.get("acceptance_subject") is not None else (
            None, "selection_requires_source: use the fresh acceptance_subject.owner_source_sha256 with this draft")
    return None


def apply_forced_completion_subject(live: Any, ctx: Any, trace: dict | None, parsed: Any, candidate: Any) -> bool:
    """An offered hash requires fresh ingress acknowledgement even on a hard rail.

    An acknowledgement alone leaves a retained hash bound to its earlier material; the final sample checks it.
    A refused subject still degrades a literal or retained selection's binding."""
    from ouroboros.loop_delivery import DeliveryCandidate, _forced_unaccepted_binding, apply_delivery_subject_decision
    from ouroboros.outcomes import REASON_DELIVERY_CONTROL_DEGRADED

    if not isinstance(parsed, dict) or (subject := parsed.get("acceptance_subject")) is None:
        return True
    applied, error = (apply_delivery_subject_decision(ctx.tools, ctx, trace, subject)
                      if ctx is not None and trace is not None else
                      (False, "forced subject has no current source observation context"))
    if trace is not None:
        trace["forced_acceptance_subject"] = {"applied": applied, "reason": error}
    if not applied:
        verdict = getattr(live, "_forced_completion", None) or {}
        if (verdict.get("request") or {}).get("_requires_offered_source"):
            live._forced_completion = {"request": None, "error": error}
        elif ctx is not None and trace is not None and isinstance(candidate, DeliveryCandidate):
            candidate.acceptance_binding = _forced_unaccepted_binding(ctx.tools, candidate, REASON_DELIVERY_CONTROL_DEGRADED)
    return applied


def selected_completion_text(request: dict, candidate: Any, messages: list,
                             held_sha256: str = "") -> tuple[str | None, str]:
    """Resolve exact literal, retained, or whole held prose bytes on the ordinary and forced paths."""
    if "answer" in request:
        text = request["answer"]
        return (text, "") if isinstance(text, str) and (text.strip() or request.get("allow_empty")) else (None, "answer_unavailable")
    selector = request.get("answer_sha256")
    if candidate is not None and selector == candidate.content_sha256:
        return candidate.full_text, ""
    if selector and selector == held_sha256:
        for row in reversed(messages):
            text = row.get("content")
            if row.get("role") == "assistant" and isinstance(text, str) and hashlib.sha256(text.encode("utf-8")).hexdigest() == selector:
                return text, ""
    return None, "selection_unavailable: select the current retained/whole held answer or supply complete bytes"


def record_stopped_completion(trace: dict, request: dict, candidate: DeliveryCandidate) -> None:
    """A stop is the author's own act, truthful for every task; it grants no approval and buys no review."""
    trace["task_completion"] = {"action": "stop", "rationale": request["rationale"],
        "answer_sha256": candidate.content_sha256, "source": request.get("source", "finish_task")}


def hold_selection_for_context(tools: Any, ctx: Any, *, origin: str, control: str = "awaiting_control") -> None:
    """A ready selection meets context a drain just showed (an agent's note, my human's files decided now): one model
    round reads it before any final and selects again, as the closing drain's ``agent_note`` hold asks."""
    from ouroboros.loop_delivery import _arm_delivery_control, _void_presence_completion, observe_completion_hold
    from ouroboros.loop_messages import _append_or_merge_user_message

    live = tools._ctx
    live._completion_request = live._completion_selected = None
    live._completion_conflict = live._presence_completion_accepted = False
    _void_presence_completion(live, ctx.messages)
    _append_or_merge_user_message(ctx.messages, "[SYSTEM NOTICE] Completion held: context arrived after this answer "
                                  "was selected (shown above). Read it before selecting an answer again.", slot=live)
    _arm_delivery_control(tools, ctx, ctx.llm_trace, control=control)
    observe_completion_hold(tools, ctx, origin, "agent_note")


def drain_before_completion(tools: Any, ctx: Any, *, pending_candidate: bool, drain=None) -> dict:
    """Round-top mail comes before either a retained prose answer or its saved tool tail."""
    from ouroboros.delivery_seal import _release_for_owner_followup
    from ouroboros.loop_delivery import _arm_delivery_control, _void_presence_completion, observe_completion_hold
    from ouroboros.loop_messages import _append_or_merge_user_message
    from ouroboros.loop_round_limits import _drain_incoming_messages

    live = tools._ctx
    staged = getattr(live, "_completion_request", None)
    selected = getattr(live, "_completion_selected", None)
    controls = (drain or _drain_incoming_messages)(ctx.messages, ctx.incoming_messages, ctx.drive_root, ctx.task_id,
        ctx.event_queue, ctx.owner_msg_seen, owner_ctx=live, defer_content_ack=True, place_live_runs=True)
    if getattr(live, "_presence_returned", False):  # a restart cut this conversation (``presence_carrier``): what came
        live._presence_returned = False  # since is read before anything it had ready ends it, its own stop included
        controls["agent_note"] = controls["files_decided"] = True
    candidate = getattr(live, "_delivery_candidate", None)
    if pending_candidate and controls.get("owner_carried_addressed") and candidate is not None:
        candidate.finalization_control = "owner_revision_required"
    ready = selected or (staged if isinstance(staged, dict) and not staged.get("reply_later") else None)
    # Read before the loop's tail closes the selection: the one-shot control is spent, no later drain repeats it. A
    # stop waits for my human's files alone; an owner revision keeps its own branch below.
    if (ready and controls.get("agent_note") and not controls.get("restored_owner_input_changed")
            and (controls.get("files_decided") or ready.get("action") != "stop")):
        hold_selection_for_context(tools, ctx, origin="resume" if pending_candidate else "selection",
            control="owner_revision_required" if controls.get("owner_carried_addressed") else "awaiting_control")
        return controls
    if not controls.get("restored_owner_input_changed") or not (
            pending_candidate or selected or isinstance(staged, dict) and not staged.get("reply_later")):
        if controls.get("restored_owner_input_changed") and candidate is None:
            live._restored_owner_revision = None  # nothing prepared waits to be revised (``ends_before_revision``)
        return controls

    offer = ""
    if isinstance(staged, dict) and not selected:
        from ouroboros.tool_capabilities import completion_observation_calls

        observation = staged.get("observation") or {}
        calls = (ctx.llm_trace.get("tool_calls") or [])[int(observation.get("tool_count") or 0):]
        if observation.get("owner_source_sha256") and not completion_observation_calls(calls):
            offer = offer_refused_answer(live, staged, staged.get("answer"), "owner_input_changed",
                                        getattr(live, "_completion_conflict", None),
                                        source_moved=True, subject_refused=False)
    live._completion_request = live._completion_selected = None
    live._completion_conflict = live._presence_completion_accepted = False
    _void_presence_completion(live, ctx.messages)
    if offer:
        _append_or_merge_user_message(ctx.messages, "[SYSTEM NOTICE] Completion held: My human wrote after this "
                                      "answer was prepared. Consider their update before selecting an answer again."
                                      + offer, slot=live)
    if candidate is not None:
        candidate.finalization_control = "owner_revision_required"
    if not pending_candidate or controls.get("agent_note"):  # neither reaches the restored candidate's hold in the loop
        _release_for_owner_followup(live, ctx.llm_trace)
        if selected or getattr(candidate, "control_episode_seen", False):
            _arm_delivery_control(tools, ctx, ctx.llm_trace, control="owner_revision_required")
        elif not offer:
            _append_or_merge_user_message(ctx.messages, "[SYSTEM NOTICE] Completion held: My human wrote after this "
                "answer was prepared. Consider their update before selecting an answer again.", slot=live)
        observe_completion_hold(tools, ctx, "resume" if pending_candidate else "selection", "owner_input_changed")
    return controls


RECOVERED_REVISION_NOTICE = "⚠️ The task stopped before it could revise its answer using your recovered clarification."


def append_ordinary_tool_reply(tool_ctx: Any, messages: list, reply: dict) -> None:
    """Keep the last visible tool-round draft (including a batch that did not start), never as a selected answer."""
    from ouroboros.llm_messages import shown_content
    from ouroboros.loop_messages import _visible_round_text

    row = dict(reply, role=reply.get("role", "assistant"))
    messages.append(row)
    if getattr(tool_ctx, "_restored_owner_revision", None) is not None:
        draft = _visible_round_text(shown_content(row), strip=False)
        if draft.strip():
            tool_ctx._recovered_tool_draft = draft


def ends_before_revision(tool_ctx: Any, candidate: Any, reason_code: str, deadline_ts: Any = None) -> bool:
    """Whether a rail ends at the deadline while recovered owner input still waits for the answer prepared before it to
    be revised: the live candidate predates that input, or none is left beside a selection it voided. Then the deadline
    buys no further call and the host's notice stands for the older words; an answer prepared since ends the wait."""
    from ouroboros.deadline_utils import owner_deadline_exhausted

    revision = getattr(tool_ctx, "_restored_owner_revision", None)
    return revision is not None and (candidate is None or candidate.evidence_revision < revision) and (
        reason_code in {"deadline_local", "finalization_grace"} or owner_deadline_exhausted(deadline_ts=deadline_ts))


def fixed_arguments(ctx: Any, tool: str = SCHEDULE_DOOR, names: Any = _SELECTION_ARGUMENTS) -> list[str]:
    """The ``names`` among ``tool``'s arguments the frozen ceiling fixes (by default the selection arguments of this
    schedule's door): a fixed value is never the author's act, so the door refuses it and no writer is named for it
    (``written_by``, ``owner_delivery.own_words``). Any other frozen binding (the older call's ``outcome``) is
    applied at dispatch like a Presence call's."""
    from ouroboros.contracts.task_contract import canonical_tool_name
    from ouroboros.presence_authority import presence_ceiling_from_context

    ceiling = presence_ceiling_from_context(ctx)
    return sorted({str(binding.argument_path[0]) for grant in (ceiling.tool_grants if ceiling else ())
                   if canonical_tool_name(grant.name) == tool for binding in grant.bindings
                   if binding.argument_path and binding.argument_path[0] in names})


def staged_selection(ctx: Any, checked: dict, *, source: str, reply_later: bool) -> dict:
    """Freeze the selection and its writer before the batch can park. Only an authored literal can carry this
    send: a hash chooses another offer; a fixed answer belongs to the host. The private send stays in continuation
    state, not in the refusal trace (``loop_delivery.consume_completion_request``)."""
    from copy import deepcopy

    from ouroboros import mermaid_check, mermaid_repair

    staged = {**checked, "source": source, "reply_later": reply_later,
              **({"_staged_by": by} if type(by := getattr(ctx, "authoring_attempt", None)) is int else {}),
              "observation": deepcopy(getattr(ctx, "_completion_observation", {}))}
    if (source == "finish_task" and mermaid_check.names_mermaid(checked.get("answer"))
            and not fixed_arguments(ctx, source, {"answer"}) and (route := mermaid_repair.authoring_route(ctx))):
        staged["_answer_route"] = route
    return staged


def written_by(ctx: Any, request: Any, argument: str) -> int | None:
    """The attempt that staged ``request`` (``_staged_by``) as the writer of its ``argument`` (``answer``, ``summary``),
    unless the frozen ceiling fixed that argument of the staging tool: the host's words name no writer."""
    staged = request.get("_staged_by") if isinstance(request, dict) else None
    if type(staged) is not int or fixed_arguments(ctx, str(request.get("source") or "finish_task"), {argument}):
        return None
    return staged


def fixed_refusal(ctx: Any) -> Any:
    """The typed refusal of a door whose report the ceiling fixes, else ``None``; before Safety and staging."""
    from ouroboros.tools.tool_result import ToolResult

    fixed = fixed_arguments(ctx)
    return ToolResult(status="blocked", code="ACCESS_BLOCKED", text=(
        "⚠️ SCHEDULE_REPORT_FIXED_ARGUMENT: this run's frozen ceiling fixes " + ", ".join(fixed)
        + " of presence_finish; a fixed value cannot be the author's selection of the report.")) if fixed else None


def schedule_finish(ctx: Any, outcome: str = "", message: str = "", action: str = "finish", rationale: str = "",
                    answer_sha256: str = "", pending_review: str | None = None,
                    acceptance_subject: dict | None = None) -> str:
    """Stage the ordinary completion request of the bound run: the selected report, as its quiet record.

    The author's own literal or offered hash is the selection: an argument the frozen ceiling fixes refuses instead
    of choosing or changing it. Outcome words are the older call's and change no audience. The staged ``wake_silent``
    is this door's own host-set quiet (a planned report is a record), never the model's explicit silence, so the
    explicit-silence fact does not follow from it. Without a reply carrier the quiet Presence completion is staged
    here too, so no ending makes the record speech."""
    from ouroboros.place_reply import reply_carrier
    from ouroboros.tools.control_runtime import stage_completion_request
    from ouroboros.tools.presence import PRESENCE_OUTCOMES
    from ouroboros.tools.tool_result import ToolResult, _publish_tool_result

    door = getattr(ctx, "_schedule_door", None)
    if not isinstance(door, dict) or {key: door.get(key) for key in ("task_id", "schedule_id", "token")} != _occurrence(ctx):
        return _publish_tool_result(ctx, ToolResult(status="unavailable", code="CAPABILITY_UNAVAILABLE", text=(
            "ERROR: SCHEDULE_REPORT_DOOR_UNAVAILABLE: this door serves only the scheduled run it was bound for.")))
    if outcome not in ("", *PRESENCE_OUTCOMES):
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
            "ERROR: COMPLETION_ARGUMENT: outcome is message, silent, tool_delivered or deferred; each is recorded alike.")))
    if (refusal := fixed_refusal(ctx)) is not None:
        return _publish_tool_result(ctx, refusal)
    staged = stage_completion_request(ctx, {
        "action": action, "answer": message or None, "answer_sha256": answer_sha256 or None, "rationale": rationale,
        "pending_review": pending_review, "acceptance_subject": acceptance_subject, "wake_silent": True,
    }, source=SCHEDULE_DOOR)
    request = getattr(ctx, "_completion_request", None)
    if (isinstance(request, dict) and request.get("source") == SCHEDULE_DOOR and not getattr(ctx, "_completion_conflict", False)
            and not reply_carrier(getattr(ctx, "task_metadata", None) or {})):
        ctx._presence_completion, ctx._presence_completion_accepted = {"outcome": "silent", "message": "", "quiet": True}, False
    return staged


def refused_door_end(tools: Any, limit_ctx: Any, *, after_tools: bool = False) -> tuple | None:
    """End a bound run whose held report no permitted door can select; else ``None``.

    Called only where Stop, Pause, time and money have already decided, and before another model call. After a batch
    (``after_tools``) the door was tried and a final ordinary refusal answered every attempt of it. At a held prose
    answer that still needs its selection, the effective prohibition (``registry_guards._disabled_tools``) leaves no
    completion tool to select it with: the same ending, without a call that could only be refused. Owner input
    awaiting a reply and other results of that batch are read first, as for any finish; a round of exempt tools alone
    never ends it. The retained report stays the run's failed, unsent result with no Presence declaration (so no
    ending makes it speech); a host notice names the refusal. No second request, no other door and no send follow."""
    from ouroboros.loop_messages import owner_reply_owed
    from ouroboros.task_finalization import TERMINAL_ORIGIN_MODEL_FINAL, set_terminal_host_notice
    from ouroboros.tool_capabilities import completion_observation_calls
    from ouroboros.tools.registry_guards import _disabled_tools

    ctx, trace = tools._ctx, limit_ctx.llm_trace
    candidate = getattr(ctx, "_delivery_candidate", None)
    if (not getattr(ctx, "_schedule_door", None) or candidate is None or getattr(ctx, "_completion_request", None)
            or getattr(ctx, "_completion_selected", None)):
        return None
    batch = (trace.get("tool_calls") or [])[int((getattr(ctx, "_completion_observation", None) or {}).get("tool_count") or 0):]
    calls = [call for call in batch if isinstance(call, dict) and call.get("tool") == SCHEDULE_DOOR]
    if after_tools:
        final_refusal = bool(calls) and all(call.get("is_error") and call.get("tool_result_code") in _FINAL_REFUSALS
                                            for call in calls)
    else:
        final_refusal = (bool(getattr(ctx, "_delivery_control_required", False)) and not candidate.owes_no_selection
                         and SCHEDULE_DOOR in _disabled_tools(ctx) and tools.get_schema_by_name("finish_task") is None)
    if (not final_refusal
            or any(call.get("tool") != SCHEDULE_DOOR for call in completion_observation_calls(batch))
            or (owner_reply_owed(ctx) and tools.get_schema_by_name("send_user_message") is not None)):
        return None
    from ouroboros.loop_forced_finalization import _close_forced_intake, _finalize_forced_services

    _close_forced_intake(limit_ctx)  # a no-call ending, as every such rail: no new mail, its services finalized
    _finalize_forced_services(limit_ctx, trace)
    code = str(calls[-1]["tool_result_code"]) if after_tools else "RESOURCE_CONSTRAINT_BLOCKED"
    refusal = " ".join(str(calls[-1].get("result") or "").split())[:300] if after_tools else ""
    usage = limit_ctx.accumulated_usage
    usage.update(execution_status="failed", reason_code="tool_failure", terminal_origin=TERMINAL_ORIGIN_MODEL_FINAL,
                 wake_silent=True)
    # The visible line is the host's own: the verified refusal type and where the report is. The refusal's dynamic
    # words stay in this call's history (and the trace below); none of them, its arguments or the report ride here.
    set_terminal_host_notice(usage, str(usage.get("terminal_host_notice") or ""), (
        f"This scheduled run's report was not confirmed: {_FINAL_REFUSALS.get(code, 'its completion was refused')} "
        f"({code}). The report stays in this task's result; this completion sent nothing."))
    ctx._presence_completion, ctx._presence_completion_accepted = None, False
    ctx._presence_forced_declaration = {"status": "missing", "reason": "the scheduled run's report was not confirmed"}
    trace["schedule_report_refused"] = {"code": code, "refusal": refusal, "answer_sha256": candidate.content_sha256}
    return candidate.full_text, usage, trace
