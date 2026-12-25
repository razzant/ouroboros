"""Tell another work: a note of my own and, quoted, messages of my human's this work holds or may read."""
from __future__ import annotations

import logging
import uuid

log = logging.getLogger(__name__)

# A work of another conversation, or one of this conversation that is queued, paused or at its last close.
_TAKES_A_QUOTE = ("arrival_target_not_listed", "arrival_target_not_reading")


def _teller_room(ctx) -> int:
    """Where a note without owner quotes returns: the teller's room by the room rule now (a running task
    turned into a Project after it started keeps its admitted chat until readmission), else its chat;
    a teller carrying no chat returns to Main."""
    from ouroboros.projects_registry import project_chat_for_task_tree
    from ouroboros.tool_access import canonical_data_root

    meta = getattr(ctx, "task_metadata", None) or {}
    room = project_chat_for_task_tree(canonical_data_root(ctx), str(getattr(ctx, "task_id", "") or ""),  # read now
                                      meta.get("parent_task_id", ""), meta.get("root_task_id", ""), strict=True)
    own = getattr(ctx, "current_chat_id", None)
    return int(room or (1 if own is None else own))


def _hand_arrival(ctx, target: str, selector) -> str:
    """One captured message this place focus received, to one work of its conversation: ``""``, or the refusal's reason."""
    from ouroboros.place_intake import hand_own_arrival
    from ouroboros.tool_access import canonical_data_root

    return hand_own_arrival(canonical_data_root(ctx), getattr(ctx, "task_metadata", None), target, selector,
                            str(getattr(ctx, "task_id", "") or ""))


def _door_check(ctx, event: dict) -> tuple[str, str]:
    """``(how the answer names the target, why it can take no note or "")``, from the target's own record read once.

    A settled record or a helper's refuses on the spot; where either work began refuses nothing. An absent, unreadable
    or open record is no refusal here: the supervisor judges the live work when the note arrives."""
    from ouroboros.promotion_intent import named_work
    from ouroboros.task_results import load_task_result
    from ouroboros.task_status import SETTLED_STATUSES
    from ouroboros.tool_access import canonical_data_root

    root, target = canonical_data_root(ctx), event["target_task_id"]
    named = target
    try:
        record = load_task_result(root, target) or {}
        named = named_work(target, record)
        if record.get("status") in SETTLED_STATUSES:
            never = (record.get("promotion_admission") or {}).get("status") in {"rejected", "not_started"}
            return named, "target_not_started" if never else "target_finished"
        if record.get("delegation_role") == "subagent":
            return named, "subagent_target"
    except Exception:
        log.debug("tell_task: the record of %s was not read at the door", target, exc_info=True)
    return named, ""


def _tell_task(ctx, task_id: str, note: str = "", quote: list | None = None, summary: str = "", arrival: bool | str = False) -> str:
    from ouroboros.owner_citation import heard_address, quotable_at
    from ouroboros.owner_relay import quote_rows
    from ouroboros.dialogue_provenance import presence_caller_binding
    from ouroboros.note_signature import note_sender
    from ouroboros.project_dialogue import AGENT_RECEIPT_ID_PREFIX
    from ouroboros.tools.control_routing import (
        ISSUER_OWNER_TURN, RETURN_PROMISE, _attach_client_surface, _routing_issuer, send_act,
    )
    from ouroboros.store import StoreError
    from ouroboros.tools.core_task_mail import ended_work_facts
    from ouroboros.tools.tool_result import ToolResult, _publish_tool_result, publish_no_effect
    from ouroboros.utils import utc_now_iso

    target, handed, crossed = str(task_id or "").strip(), "", ""
    if arrival is not False:
        selector = arrival if arrival is True else arrival.strip() if isinstance(arrival, str) else ""
        if not selector or quote or not target:
            return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", meta={"reason_code": "argument_invalid"},
                text="TOOL_ARG_ERROR: tell_task with arrival names one task_id, takes no quote, and arrival is true "
                     "or the source_event_id of a later message delivered to this focus."))
        try:
            refusal = _hand_arrival(ctx, target, selector)
        except OSError as exc:  # failure may precede the claim; never invent an exclusive holder
            return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_REPORTED_FAILURE",
                meta={"reason_code": "arrival_effect_unknown"},
                text=f"TELL_UNCONFIRMED: {target}: handing this message over may or may not have landed ({exc}); "
                     "any recorded recipient remains binding. Retry the same arrival to resolve it. The note was not sent."))
        if refusal in _TAKES_A_QUOTE and (address := heard_address(ctx, selector)):
            quote, crossed = [address], refusal  # my human's own message still goes there, as a quote of it
        elif refusal:
            holder = refusal.partition(":")[2]  # this call wrote nothing; what an earlier one did stays with that holder
            return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_REPORTED_FAILURE", meta={"reason_code": refusal},
                text=f"TELL_REJECTED: {target}: {refusal}. "
                     + (f"This call wrote nothing; the message stays with {holder}. Your human's own words can still go to a second work "
                        "with quote." if holder else "Nothing was delivered.")))
        else:
            handed = f"The message was handed to {target} exactly as captured; a durable write, not proof it was read."
            if not isinstance(note, str) or not note.strip():
                return handed
    quotes, error = quote_rows(ctx, [] if quote is None else quote, opened=quotable_at)
    if error or not target or not isinstance(note, str) or (not note.strip() and not quotes):
        return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", meta={"reason_code": "QUOTE_NOT_HELD" if error else "argument_invalid"},
            text=(f"TELL_REJECTED: {target}: {crossed}. That work takes no message handed over now, only my human's own words; tell it "
                  f"the rest in your note. Nothing was delivered. {error}{ended_work_facts(ctx, target)}" if crossed else error)
                 or "TOOL_ARG_ERROR: tell_task needs a task_id and a note or an owner message to quote."))
    relay_id = uuid.uuid4().hex
    # The receipt names ONE quoted message by its own room and id (the first that has an id, else the first's room);
    # every other quoted message gets its own pair's receipt (``steering._steer_receipt``).
    primary = next((q["source"] for q in quotes if q["source"]["client_message_id"]), quotes[0]["source"] if quotes else {})
    try:  # a teller whose room cannot be read now sends nothing rather than return a note to a guessed room
        room = int(primary["chat_id"]) if primary else _teller_room(ctx)
    except (StoreError, ValueError) as exc:
        refused = f"TELL_REJECTED: {target}: this work's room cannot be read now ({type(exc).__name__})"
        if handed:  # two outcomes: the handover above is a durable write and stands, only the note was not sent
            return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_REPORTED_FAILURE",
                text=f"{handed} Its separate note was not sent: {refused}. Retry the note alone shortly.",
                meta={"reason_code": "teller_room_unreadable", "arrival_handed": True}))
        return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_REPORTED_FAILURE", meta={"reason_code": "teller_room_unreadable"},
            text=f"{refused}; nothing was sent. Retry shortly."))
    event = {"type": "steer_task", "routing_token": relay_id, "relay_id": relay_id,
             "target_task_id": target, "message": note, "quotes": quotes,
             "summary": summary.strip() if isinstance(summary, str) else "",
             "chat_id": room,
             "client_message_id": primary.get("client_message_id") or f"{AGENT_RECEIPT_ID_PREFIX}{relay_id}",
             "issuer": {**_routing_issuer(ctx), "task_id": str(getattr(ctx, "task_id", "") or "")},
             "ts": utc_now_iso(), "sender_origin": note_sender(ctx)}
    _attach_client_surface(ctx, event)
    replyable = event["issuer"]["kind"] == ISSUER_OWNER_TURN and presence_caller_binding(ctx) is None
    work, reason = _door_check(ctx, event)
    detail = ""
    if not reason:
        sent = send_act(ctx, event, **({"about_work": target} if replyable else {}))
        reason, detail = str(sent.get("reason") or ""), str(sent.get("detail") or "")
    if reason:
        said = f"TELL_REJECTED: {target}: {reason}." + (f" {detail}." if detail else "")
        facts = ended_work_facts(ctx, target)
        if not handed:
            return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_REPORTED_FAILURE",
                text=f"{said} Nothing was delivered.{facts}", meta={"reason_code": reason}))
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_REPORTED_FAILURE",  # the handover stands
            text=f"{handed} Its separate note was not delivered: {said}{facts}",
            meta={"reason_code": reason, "arrival_handed": True}))
    result = ((f"{handed} Its separate note: " if handed else "")
              + ("That work takes no message handed over now: this one goes there quoted, as your human's own words. " if crossed else "")
              + f"Queued for delivery to {work}; relay_id={relay_id}. {RETURN_PROMISE} "
                "Nothing to check or send again.")
    if replyable:
        result += f"\nFor a reply confirming this handoff, use finish_task(about_work={task_id!r}, …) so Replies address it."
    return result
