"""Steering delivery into a running task's mailbox, and what a sent act owes its sender.

The public tell_task tool uses the retained steer_task event and receipt rail.
The issuer remains capability provenance. The atomic relay entry carries exact
owner quotes and the teller's own contextual note, independently of its lane.

A note, a start or a skill's message was answered "queued", so its refusal comes back
to whoever sent it: one letter, kept on a row of ``obligations.SENT_NOTES`` until
somebody has it (``owe_start``, ``return_letters``). What landed wakes nobody.
"""

from __future__ import annotations

import logging
import pathlib
import threading
import uuid
from typing import Any, Dict, Optional, Tuple

from ouroboros.utils import one_line, utc_now_iso

log = logging.getLogger(__name__)


def _issuer(evt: Dict[str, Any]) -> Dict[str, Any]:
    """The event's issuer fact; an event from a producer that predates it is an
    owner turn (every such producer was a chat turn or the owner's picker click)."""
    issuer = evt.get("issuer")
    return dict(issuer) if isinstance(issuer, dict) and issuer.get("kind") else {"kind": "owner_turn"}


def _task_issued(evt: Dict[str, Any]) -> bool:
    return str(_issuer(evt).get("kind") or "") == "task"


def _mind_note(evt: Dict[str, Any]) -> bool:
    """An act whose words are the teller's own: no owner quote and a synthetic receipt id (``tell_task`` with a note
    only). Whatever turn speaks it, the note is not my human's words (without a verified source the words are the
    teller's), so its refusal goes to the teller alone (``_letter``); the owner's chat shows no ACK for it, and a row
    only where that letter may open no turn (``_refusal_line``).
    An act that carries an owner quote or wears an owner message id (the routing card's click) keeps its owner notice."""
    from ouroboros.project_dialogue import AGENT_RECEIPT_ID_PREFIX

    return not evt.get("quotes") and str(evt.get("client_message_id") or "").startswith(AGENT_RECEIPT_ID_PREFIX)


def _notice_row_owed(evt: Dict[str, Any], carrier: str) -> bool:
    """Whether an owner act's refusal publishes its System row (``_refusal_row``): exactly when its receipt
    selected that row as the carrier, early or late alike. Nothing else then tells my human: no ACK carrying the
    cause was handed over, or the ACK answers no chat row (a quote whose row has no client id rides a synthetic
    receipt id), which is never a carrier (``events_project_routing._routing_notice_ack_fields``). A task that
    spoke for itself and a note without owner words (``_mind_note``) have no owner notice: their sender has a letter
    (and a row says it where that letter may open no turn, ``_refusal_line``)."""
    return carrier == "system" and not _task_issued(evt)


def _refuse_steering_while_cancelling(
    ctx: Any,
    evt: Dict[str, Any],
    target: str,
    *,
    target_label: str = "",
    notify: bool = True,
) -> Optional[str]:
    """Whether a cancellation owns this task — refuse the steering write if so. Checked TWICE on purpose: up front
    (cheap, off the lock) and inside the transaction that admits the message, since a cancel ingress lands exactly
    while the queue lock is taken and the durable liveness re-checked. ``None`` when no cancellation owns it;
    otherwise the carrier the refusal's receipt selected for its owner notice."""
    try:
        from ouroboros.cancel_intents import cancel_pending

        if not cancel_pending(ctx.DRIVE_ROOT, target):
            return None
    except Exception:
        log.debug("steer_task cancel-pending check failed", exc_info=True)
        return None
    carrier = str(_steer_receipt(
        ctx, evt, target, target_label=target_label, status="rejected", reason="cancel_pending",
    ).get("routing_notice_carrier") or "")
    # A live notice to the OWNER who asked, by the same rule as the other refusals.
    if notify and _notice_row_owed(evt, carrier):
        _refusal_row(ctx, evt, target, target_label, "rejected", "cancel_pending")
    return carrier


def _refusal_row(ctx: Any, evt: Dict[str, Any], target: str, target_label: str, status: str, reason: str,
                 transport: Optional[Dict[str, Any]] = None, *, owed: bool = False) -> None:
    """Publish an owner act's host cause as the System row its receipt selected as the notice's
    carrier (``_notice_row_owed``): every client shows it, the phone included.

    It replies to the act's own owner message, never to the target task's origin. ``transport``: where it goes, for an
    act that answers no such message (the send seam would lend it the target's address). ``owed``: a row left
    unwritten raises, and the caller tries again.
    """
    from supervisor.events_project_routing import _routing_notice_reply, routing_refusal_notice
    from supervisor.message_bus import MessageTransportError, notification_chat_route

    chat = notification_chat_route(evt.get("chat_id"))
    if chat is None:
        return
    try:
        first, quotes = _steer_quote_sources(ctx, evt)
        if first:
            reply = _routing_notice_reply(ctx, {**evt, "quotes": [quotes[first]]}, chat) if first[2] else {}
            if reply.get("address") != first[2]:
                reply = {}
        else:
            reply = _routing_notice_reply(ctx, evt, chat)
        text, said = routing_refusal_notice("steer_task", status, reason, target_label or "Task")
        progress_meta = {"routing_notice_carrier": "system", "reply_to": reply, "notice": said["notice"]}
        if transport is not None:
            progress_meta["transport"] = transport
        ctx.send_with_budget(
            chat, text,
            role="system", system_type="steer_not_delivered", task_id=target, progress_meta=progress_meta,
            **({"require_write": True} if owed else {}),
        )
    except Exception as exc:
        if owed and not isinstance(exc, MessageTransportError):  # that one failed after its row was written
            raise
        log.warning("steer refusal row failed for %s", target, exc_info=True)


def _steer_quote_sources(ctx, evt):
    from ouroboros.owner_relay import quoted_receipt_sources
    from supervisor.events_project_routing import _receipt_room

    primary = (_receipt_room(evt), str(evt.get("client_message_id") or ""))
    quotes = quoted_receipt_sources(ctx.DRIVE_ROOT, {"quotes": evt.get("quotes")})
    return next((key for key in quotes if key[:2] == primary), None), quotes


def _steer_receipt(
    ctx: Any, evt: Dict[str, Any], target: str, *, target_label: str, status: str,
    reason: str = "", detail: str = "", attachment_manifest: Any = None,
) -> Dict[str, Any]:
    """The durable token-bound receipt every outcome writes; a task-authored act
    additionally gets its Logs row and a chat acknowledgement only when tied to
    a real owner message; synthetic task receipts stay silent."""
    from supervisor.events import _emit_routing_receipt
    from supervisor.events_project_routing import _owner_message_receipt

    task_issued = _task_issued(evt)
    first, quotes = _steer_quote_sources(ctx, evt)
    quoted_event = {key: value for key, value in evt.items() if key not in {"owner_source", "source_ref"}}
    unplaced = first is not None and not first[2]
    primary_event = {**quoted_event, "chat_id": first[0]} if unplaced else evt
    if first:
        primary_event = {**primary_event, "quotes": [quotes.pop(first)]}
    publish = (not task_issued and not _mind_note(evt)) or bool(_owner_message_receipt(evt.get("client_message_id")))
    receipt = _emit_routing_receipt(
        ctx, primary_event, action="steer_task", target=target, target_label=target_label,
        status=status, reason=reason, detail=detail,
        source_row_address=first[2] if first else "",
        attachment_manifest=attachment_manifest,
        # The owner hears of an act that carries their words or their click. A task's act and the mind's own note
        # (``_mind_note``) keep their durable receipt alone, except on the owner message a task's relay keys it on.
        publish=publish and not unplaced,
    )
    if unplaced and publish and receipt["fields"].get("cause"):
        receipt["routing_notice_carrier"] = "system"
    for (room, message, address, _store), quote in quotes.items():
        if room is None:
            continue
        _emit_routing_receipt(ctx, {**quoted_event, "client_message_id": message, "chat_id": room, "quotes": [quote]},
                              source_row_address=address, action="steer_task", target=target, target_label=target_label,
                              status=status, reason=reason, detail=detail, publish=bool(address))
    if task_issued:
        # One typed Logs row per task-authored act, in the SENDER's timeline (true author, target, outcome): the
        # receiver's own ``task_message_injected`` comes when it drains the row, and never for a refusal.
        read = receipt.get("status") == "read"
        try:
            ctx.append_jsonl(ctx.DRIVE_ROOT / "logs" / "events.jsonl", {
                "ts": utc_now_iso(),
                "type": "task_message_routed",
                "task_id": str(_issuer(evt).get("task_id") or ""),
                "target_task_id": target,
                "status": "read" if read else {"delivered": "written", "unconfirmed": "unconfirmed"}.get(status, "refused"),
                "reason": "" if read else reason,
                **({"mailbox_write_status": "unconfirmed"} if read and status == "unconfirmed" else {}),
                "routing_token": str(evt.get("routing_token") or ""),
            })
        except Exception:
            log.debug("task_message_routed row failed", exc_info=True)
    return receipt


def _presence_author(ctx: Any, target: str):
    """``(agent, lock, row)`` of this process's live inline Presence author ``target``, moved or not; else the
    narrow reason a live inline turn takes nothing here; else None (no such live turn: ``target_unknown``).

    A live author resolves even while its intake is closed: the delivery transaction then refuses it under
    the same lock (``presence_author_closed`` while its turn still runs). A live turn whose author is not in
    its loop here, a starting one included, is ``presence_author_closed`` too, one in another process has no
    endpoint here (``presence_author_elsewhere``), and one whose facts cannot be read is never called ended
    (``presence_author_unreadable``).
    """
    try:
        from ouroboros.conversation_lease import presence_author_agent, resolved_presence_turns
        from ouroboros.task_results import load_task_result
        from supervisor.cancel_publication import live_presence_row

        observed = resolved_presence_turns(ctx.DRIVE_ROOT)
        fact = next((fact for fact in observed["roots"] if fact["task_id"] == target), None)
        if fact is None:
            if observed["complete"] or not live_presence_row(load_task_result(ctx.DRIVE_ROOT, target, strict=True) or {}):
                return None
            return "presence_author_unreadable"
        if fact["state"] == "unreadable":
            return "presence_author_unreadable"
        if not fact["local"]:
            return "presence_author_elsewhere"
        agent = presence_author_agent(ctx.DRIVE_ROOT, target)
        lock = getattr(agent, "_owner_message_admission_lock", None)
        if lock is not None and fact["state"] == "running":
            with lock:
                if getattr(agent, "_busy", False) and getattr(agent, "_current_task_id", None) == target:
                    return agent, lock, {**fact["row"], "id": target, "_inline_presence_author": True}
        return "presence_author_closed"
    except Exception:
        log.debug("steer_task: inline Presence author %s unreadable", target, exc_info=True)
        return "presence_author_unreadable"


def _deliver_steer(evt: Dict[str, Any], ctx: Any) -> Tuple[str, str]:
    """Deliver a steering message to an addressable independent root: ``(outcome, reason)``.

    Any turn may address an independent root. Quotes keep owner authority and the note is always contextual,
    independently of the issuer lane. This only enforces transport invariants and writes the active task drive;
    stale targets are reported, never silently respawned.

    ``landed``: the mailbox holds it, and nothing that fails after the append takes that back. ``refused``: it holds
    nothing. ``unknown``: its write could not be verified.
    """
    target = str(evt.get("target_task_id") or "").strip()
    message = str(evt.get("message") or "")
    try:
        chat_id = int(evt.get("chat_id") or 0)
    except (TypeError, ValueError):
        chat_id = 0
    if not target or (not message.strip() and not evt.get("quotes")):
        return "refused", "empty_objective" if target else "target_unspecified"
    issuer_task_id = str(_issuer(evt).get("task_id") or "")
    direct_agent = None
    direct_lock = None
    direct_active = False
    try:
        from supervisor.workers import get_direct_chat_agent, direct_chat_turn

        direct_agent = get_direct_chat_agent(target)
        direct_lock = getattr(direct_agent, "_owner_message_admission_lock", None)
        if direct_lock is not None:
            with direct_lock:
                task = direct_chat_turn(target)
                direct_active = task is not None
    except Exception:
        direct_active = False
    presence_refusal = ""
    if not direct_active:
        presence = _presence_author(ctx, target)
        if isinstance(presence, tuple):
            direct_agent, direct_lock, task = presence
            direct_active = True
        elif presence:
            presence_refusal = presence  # used only if no queue row holds the target either
    if not direct_active:
        running = getattr(ctx, "RUNNING", None)
        meta = running.get(target) if isinstance(running, dict) else None
        task = meta.get("task") if isinstance(meta, dict) and isinstance(meta.get("task"), dict) else (
            meta if isinstance(meta, dict) else None
        )
    if not isinstance(task, dict):
        pending = getattr(ctx, "PENDING", [])
        task = next(
            (row for row in list(pending or []) if isinstance(row, dict) and str(row.get("id") or "") == target),
            None,
        )

    target_label = ""
    evt = {**evt, "relay_target": task}
    if isinstance(task, dict):
        from ouroboros.project_dialogue import routing_target_label

        target_label = routing_target_label(ctx.DRIVE_ROOT, "steer_task", target, task=task,
                                            project_id=str(task.get("project_id") or ""))

    # Refuse before staging, but only after the active task identity has been
    # resolved so the durable receipt and owner notice use the same event-time
    # human label as a successful delivery.
    if _refuse_steering_while_cancelling(ctx, evt, target, target_label=target_label) is not None:
        return "refused", "cancel_pending"

    # Which refusal fired is what its reader needs: a task running in its own project room for another half hour is
    # not one that "may have finished". A direct turn is steerable exactly when it is a live in-process actor OR a
    # queue row (parked under its exact budget pause, or resumed on a pooled worker under the SAME id, #1196): the
    # follow-up reaches that actor's mailbox, never a second direct turn. One that is neither is simply unknown here.
    if not isinstance(task, dict):
        refusal = presence_refusal or "target_unknown"
    elif str(task.get("delegation_role") or "") == "subagent":
        refusal = "subagent_target"
    else:
        refusal = ""
    if refusal:
        # Fail visibly: the receipt carries the cause, and an owner act nothing else in its chat can show it for also
        # gets the chat sentence (``_notice_row_owed``).
        carrier = str(_steer_receipt(
            ctx, evt, target, target_label=target_label, status="needs_manual_target", reason=refusal,
        ).get("routing_notice_carrier") or "")
        if _notice_row_owed(evt, carrier):
            _refusal_row(ctx, evt, target, target_label, "needs_manual_target", refusal)
        log.info("steer_task: %s target %s for chat %s", refusal, target, chat_id)
        return "refused", refusal
    # Idempotent delivery: a stable msg_id from client_message_id+target dedups retries; without a client id use a
    # unique id. The routing token completes the key: one owner message can produce SEVERAL distinct steers (a turn
    # relaying successive instructions under one origin id), and without it the drain deduplicated every one after
    # the first into silence (#896). Both producers mint it once per steer (the picker derives it from the click), so
    # a retried emit of the SAME steer still collides. The project-chat delivery
    # (server_owner_routing._route_project_chat_to_running_task) keys `{client_message_id}:{target}`; the two sit on
    # mutually exclusive ingress branches, so the two key forms never dedupe against each other.
    client_message_id = str(evt.get("client_message_id") or "").strip()
    routing_token = str(evt.get("routing_token") or "").strip()
    base_id = client_message_id or uuid.uuid4().hex
    msg_id = f"{base_id}:{target}:{routing_token}" if routing_token else f"{base_id}:{target}"
    direct_lock_held = False
    queue_lock_held = False
    fence_generation_changed = False
    status, reason = "delivered", ""
    # A refusal found inside the admission transaction: (status, reason, the carrier its receipt selected). Nothing was
    # written or staged. None returns early: its owner notice runs AFTER the global queue lock is released.
    refused = None
    active_fence = None
    relay_entry, drive = {}, None
    relay_id = str(evt.get("relay_id") or routing_token or msg_id)

    def refuse(reason: str):
        carrier = _steer_receipt(ctx, evt, target, target_label=target_label,
                                 status="needs_manual_target", reason=reason).get("routing_notice_carrier")
        return "needs_manual_target", reason, str(carrier or "")

    try:
        from supervisor.queue import ACCEPTANCE_FENCES, _queue_lock, _task_drive_for_task
        if direct_active and direct_lock is not None:
            direct_lock.acquire()
            direct_lock_held = True
            if not (
                getattr(direct_agent, "_busy", False)
                and getattr(direct_agent, "_accepting_owner_messages", False)
                and str(getattr(direct_agent, "_current_task_id", "") or "") == target
            ):
                from ouroboros.presence_runner import presence_turn_is_live

                # A closed inline author whose turn still runs has not finished.
                refused = refuse("presence_author_closed" if task.get("_inline_presence_author")
                                 and presence_turn_is_live(target, drive_root=ctx.DRIVE_ROOT) else "target_closed")
        drive = pathlib.Path(ctx.DRIVE_ROOT) if direct_active else _task_drive_for_task(task, target)
        if not direct_active:
            _queue_lock.acquire()
            queue_lock_held = True
            live_meta = ctx.RUNNING.get(target) if isinstance(ctx.RUNNING, dict) else None
            still_pending = any(
                isinstance(row, dict) and str(row.get("id") or "") == target
                for row in list(getattr(ctx, "PENDING", []) or [])
            )
            # The worker can remain RUNNING solely for post-task work after
            # its solve loop and last mailbox drain. Never promise a delivery
            # to an actor whose own result is already terminal.
            from ouroboros.task_results import load_task_result
            from ouroboros.task_status import SETTLED_STATUSES

            if live_meta is None and not still_pending:
                refused = refuse("target_finished")
            elif (load_task_result(drive, target) or {}).get("status") in SETTLED_STATUSES:
                refused = refuse("target_finished")
            else:
                active_fence = ACCEPTANCE_FENCES.get(str(task.get("root_task_id") or target))
                if isinstance(active_fence, dict) and str(active_fence.get("status") or "") == "sealed":
                    refused = refuse("acceptance_fence_sealed")
        # Re-check INSIDE the admission transaction: the up-front check runs
        # before the queue lock is taken, and a cancel ingress lands in exactly
        # that window. Held under the same lock as the write, so the refusal and
        # the admission cannot both win.
        cancelling = None if refused else _refuse_steering_while_cancelling(
            ctx, evt, target, target_label=target_label, notify=False,
        )
        if cancelling is not None:
            refused = ("rejected", "cancel_pending", cancelling)
        elif refused is None:
            from ouroboros.owner_relay import RelayWriteUnconfirmed, write_relay

            try:
                relay_entry, may_hold_new_mail = write_relay(
                    drive, target, relay_id=relay_id,
                    note=message, quotes=list(evt.get("quotes") or []), chat_id=chat_id, summary=str(evt.get("summary") or ""),
                    teller_task_id=issuer_task_id, canonical_root=ctx.DRIVE_ROOT, sender_origin=evt.get("sender_origin"),
                    client_surface=evt.get("client_surface"), sent_at=_sent_at(evt) if evt.get("late") else "")
            except RelayWriteUnconfirmed as exc:
                log.warning("steer_task mailbox delivery unconfirmed for task %s", target, exc_info=True)
                may_hold_new_mail = exc.row_visible is not False  # a read gap can still hide a deliverable quote
                if may_hold_new_mail:
                    status, reason = "unconfirmed", "mailbox_write_unconfirmed"
                else:
                    # Read back under the mail lock: no whole row, the only form a drain delivers. The torn bytes
                    # stay their own skipped line, so the same choice can be made again.
                    refused = refuse("mailbox_write_failed")
            if may_hold_new_mail and evt.get("quotes"):
                if direct_active:
                    direct_agent._owner_message_generation = int(getattr(direct_agent, "_owner_message_generation", 0) or 0) + 1
                elif isinstance(active_fence, dict) and str(active_fence.get("status") or "") == "active":
                    active_fence["owner_message_generation"] = int(
                        active_fence.get("owner_message_generation") or 0
                    ) + 1
                    fence_generation_changed = True
    except Exception:
        log.warning("steer_task delivery failed for task %s", target, exc_info=True)
        refused = refuse("mailbox_write_failed")
    finally:
        if queue_lock_held:
            _queue_lock.release()
        if direct_lock_held:
            direct_lock.release()
    if refused is not None:
        # A refusal found inside the transaction is told like an early one: by the
        # System row whenever its receipt selected it (``_notice_row_owed``).
        status, reason, carrier = refused
        if _notice_row_owed(evt, carrier):
            _refusal_row(ctx, evt, target, target_label, status, reason)
        return "refused", reason
    try:  # what follows the append publishes it: a failure here is no refusal
        if fence_generation_changed:
            ctx.persist_queue_snapshot(reason="acceptance_fence_owner_message")
        if status == "delivered":
            log.info("steer_task: delivered to task %s (chat %s) on drive %s", target, chat_id, drive)
            # The one visible forward is separate from the silent source receipt.
            from ouroboros.owner_relay import publish_relay
            publish_relay(ctx.DRIVE_ROOT, target, relay_entry, getattr(ctx, "bridge", None), task)
    except Exception:
        log.warning("steer_task: the note to %s landed, but it was not fully published", target, exc_info=True)
    try:
        receipt = _steer_receipt(ctx, evt, target, target_label=target_label, status=status, reason=reason)
    except Exception:
        log.warning("steer_task: no receipt was written for the note to %s (%s)", target, status, exc_info=True)
        receipt = {}
    if status == "delivered" or receipt.get("status") == "read":  # read: the target had it before this receipt
        return "landed", ""
    if _notice_row_owed(evt, receipt.get("routing_notice_carrier")):
        _refusal_row(ctx, evt, target, target_label, status, reason)
    return "unknown", reason


def _handle_steer_task(evt: Dict[str, Any], ctx: Any) -> None:
    """Deliver one steer; then, every lock released, settle what a note's sender is owed. The routing card's click
    (no ``relay_id``) saved no row: its card reads the receipt."""
    try:
        outcome, reason = _deliver_steer(evt, ctx)
    except Exception:
        if not evt.get("relay_id"):
            raise
        log.warning("steer_task: the note to %s failed before its delivery", evt.get("target_task_id"), exc_info=True)
        outcome, reason = "refused", "mailbox_write_failed"
    if not evt.get("relay_id"):
        return
    if outcome == "landed":
        _drop_row(ctx, str(evt["relay_id"]))
    else:
        _owe(ctx, evt, outcome, reason)
        _pay(ctx, str(evt["relay_id"]))


def _handle_message_undelivered(evt: Dict[str, Any], ctx: Any) -> None:
    """A skill's message did not arrive, or nobody can tell: its letter, saved before this event, finds who sent it. The
    last process's row is first read by this one's scan, which asks for a Panic (``_read_rows``). A repeated report finds
    a settled row gone, or its removal still owed (``_drop_row``)."""
    from ouroboros import custody_owed

    if (ctx.__dict__.get("_act_rows_read") or evt["debt"]["ts"] >= _BORN) and evt["token"] not in custody_owed.labels():
        _owed(ctx).setdefault(evt["token"], evt["debt"])
        _pay(ctx, evt["token"])


# --- letters: a refused or unknown act comes back to whoever sent it ----------------------------------------------

_ROOM_HEADING = "[From the program that runs me, not from my human]"  # the first line of a turn a letter opens
_BORN = utc_now_iso()  # an act sent before this process began is the last one's (``_read_rows``)


def _owed(ctx: Any) -> Dict[str, Dict[str, Any]]:
    """The letters this generation still owes, by act token. Memory beside their rows, so a quiet tick reads no store."""
    return ctx.__dict__.setdefault("_owed_act_letters", {})


def _owe(ctx: Any, evt: Dict[str, Any], outcome: str, reason: str, detail: str = "", **facts: Any) -> str:
    """This note or start was refused, or nobody can tell: its sender is owed a letter. The act's token. Any thread may
    ask: this only fills memory."""
    from ouroboros.promotion_intent import start_sender

    start, token = evt.get("type") == "promote_chat_to_task", str(evt.get("routing_token") or evt.get("relay_id"))
    _owed(ctx).setdefault(token, {
        "event": evt, "start": start, "teller": start_sender(evt) if start else str(_issuer(evt).get("task_id") or ""),
        "target": str(evt.get("task_id" if start else "target_task_id") or ""),
        "ts": str(evt.get("ts") or ""), "outcome": outcome, "reason": reason, "detail": detail, **facts})
    return token


def _sent_at(evt: Dict[str, Any]) -> str:
    """When the act was sent, on the UTC clock, with its date once that day is over."""
    stamp = str(evt.get("ts") or "")
    return stamp[11:16] if stamp[:10] == utc_now_iso()[:10] else stamp[:16].replace("T", " ")


def _drop_row(ctx: Any, token: str) -> None:
    """The act's row leaves: its note landed, or its letter has somebody. A busy store gets it later, off this loop."""
    from ouroboros import custody_owed, obligations
    from ouroboros.store import acquisition_budget

    root = ctx.DRIVE_ROOT
    drop = lambda: obligations.remove(root, obligations.SENT_NOTES, token)  # noqa: E731
    try:
        with acquisition_budget(0):
            drop()
    except Exception:
        custody_owed.owe(("sent_note", str(root), token), drop, label=token)


def _letter(ctx: Any, debt: Dict[str, Any]) -> str:
    """What the act's sender reads, in the words of the one cause table (a start's: ``promotion_intent.start_letter``)."""
    from ouroboros.owner_relay import quote_receipt_address
    from ouroboros.project_dialogue import ROUTING_REFUSAL_CAUSES
    from ouroboros.promotion_intent import named_work, sender_name, start_letter
    from ouroboros.task_results import load_task_result

    root, evt, target, reason = ctx.DRIVE_ROOT, debt["event"], debt["target"], debt["reason"]
    unknown = debt["outcome"] == "unknown"
    if debt["start"]:
        return start_letter(root, evt, reason, debt["detail"], unknown="its admission could not be confirmed" if unknown else "")
    record = load_task_result(root, target) or {}
    about = (f"from {sender_name(root, debt['teller'])} to {named_work(target, record)}, "
             f"sent {_sent_at(evt)} UTC,")
    quoted = [address for quote in evt.get("quotes") or []
              if (address := quote_receipt_address(quote.get("source") or {}, quote.get("owner_row") or {}))]
    said = ((f' It said: "{evt["message"]}"' if str(evt.get("message") or "").strip() else "")
            + (f" It quoted my human: {', '.join(quoted)}." if quoted else ""))
    if unknown:
        return (f"The program cannot tell whether the note {about} arrived: its mailbox write could not be verified. "
                f"Read that work before repeating it.{said}")
    if reason == "target_unknown":  # the table's "no longer running" is untrue of a work that never ran
        admission = (record.get("promotion_admission") or {}).get("status")
        reason = debt["reason"] = (  # kept: a row about it later says the same (``_refusal_line``)
            "no work with this id is recorded" if not record else
            "its start is not confirmed yet" if record.get("status") == "requested" else
            "that task did not start" if admission in {"rejected", "not_started"} else reason)
    return (f"Note {about} was not delivered: {ROUTING_REFUSAL_CAUSES.get(reason, reason)}.{said}"
            + (f" get_task_result({target!r}) shows what became of it." if record else ""))


def _my_humans(work: Dict[str, Any]) -> bool:
    """My human's own work: not a place's, my own, a linked Ouroboros's letter or a live call."""
    from ouroboros.consciousness_authority import is_consciousness_origin
    from ouroboros.dialogue_provenance import presence_task_binding
    from ouroboros.task_carrier import is_live_call

    metadata = work.get("metadata") if isinstance(work.get("metadata"), dict) else {}
    return (presence_task_binding(work) is None and not is_consciousness_origin(metadata)
            and not metadata.get("peer_letter") and not is_live_call(work))


def place_name(source: Dict[str, Any]) -> str:
    """The conversation of a place's work (its metadata), or of a start it sent (its event), as my human reads it: the
    place and the person of a direct chat; elsewhere another person may have asked, so the chat's own name and who opened
    that turn. Names are their owners' words: one line each, and none twice."""
    def named(facts: Any, *keys: str) -> str:
        return next(filter(None, (one_line((facts or {}).get(key)) for key in keys)), "")

    presence = source.get("presence") or {}
    event = presence.get("event") or {}
    actor, place = event.get("actor"), named(presence.get("place"), "label") or named(event, "provider") or "A place"
    who = (named(actor, "display_name", "username")
           or f'{named(actor, "first_name")} {named(actor, "last_name")}'.strip() or named(actor, "platform_actor_id", "id"))
    if "direct_message" not in (event.get("facts") or ()):
        chat = named(event.get("conversation"), "title", "name")
        said = f" · {place} · {place.rpartition(' (')[0]} · "  # the parts of its label, and its title before " (id)"
        who = ", ".join(filter(None, ("" if f" · {chat} · " in said else chat, who and f"turn opened by {who}")))
    return place if not who or f" · {place}".endswith(f" · {who}") else f"{place} · {who}"


def _senders_room(root: Any, teller: str, logical: str) -> Optional[Dict[str, Any]]:
    """Where an ended work of my human's is answered now: its room (chat, project) and, when its root's turn answered a
    Telegram chat, that address without its anchor. ``no_turn``: none opens there, since a letter had opened that work
    too, or since it was a place's, which Main hears of under its ``place``'s name (``direct``: its chat, when that is
    with one person). ``{}`` while its end or a hold over it is not settled. None when it was stopped or failed, was
    neither (``_my_humans``), or its room is closed, deleted or hidden."""
    from ouroboros.chat_references import reply_transport_from_metadata
    from ouroboros.dialogue_provenance import presence_task_binding
    from ouroboros.dialogue_store import OWNER_ROOMS
    from ouroboros.extension_late_result import letter_source_state
    from ouroboros.project_admission import reserved_project_for_chat
    from ouroboros.projects_registry import PROJECT_ACTIVE, RoomResolver
    from ouroboros.promotion_intent import ACT_REFUSED
    from ouroboros.task_results import load_task_result
    from ouroboros.task_status import SETTLED_STATUSES

    work, head = (load_task_result(root, tid, strict=True) or {} for tid in (teller, logical))
    state = letter_source_state(root, task_id=teller) if work else "gone"
    if state == "held" or not state and not {work.get("status"), head.get("status")} <= SETTLED_STATUSES:
        return {}
    metadata = head.get("metadata") or {}
    if not state and presence_task_binding(head) is not None:
        facts = ((metadata.get("presence") or {}).get("event") or {}).get("facts") or ()
        return {"chat": 1, "project_id": "", "no_turn": True, "address": {}, "place": place_name(metadata),  # 1: Main
                "direct": head.get("chat_id") if "direct_message" in facts else None}
    if state or not (_my_humans(work) and _my_humans(head)):
        return None
    chat = RoomResolver(root, strict=True)(teller) or head.get("chat_id")
    project = reserved_project_for_chat(root, chat) if type(chat) is int else {}
    if (type(chat) is not int or not OWNER_ROOMS[0] <= chat <= OWNER_ROOMS[1]
            or project and (project.get("lifecycle") != PROJECT_ACTIVE or "closed" in project)):
        return None
    return {"chat": chat, "project_id": str(project.get("id") or ""), "no_turn": bool(metadata.get(ACT_REFUSED)),
            "address": reply_transport_from_metadata(root, metadata, anchor=False)}


def _live_turns(ctx: Any, room: Dict[str, Any]) -> list:
    """My human's conversation turns running in this room now, or returned to its lane by a restart: not a wake, a
    place's turn, a live call, or a turn an agent's note opened, whose words stay in the app."""
    from supervisor.conversation_lane import conversation_row, resumes_on_lane

    rows = [(tid, meta["task"]) for tid, meta in list(getattr(ctx, "RUNNING", {}).items())
            if conversation_row(meta) and isinstance(meta.get("task"), dict)]
    rows += [(str(task.get("id")), task) for task in list(getattr(ctx, "PENDING", ())) if resumes_on_lane(task)]
    return [tid for tid, task in rows if task.get("chat_id") == room["chat"]
            and str(task.get("project_id") or "") == room["project_id"]
            and not task.get("admission_author") and _my_humans(task)]


def _refusal_line(ctx: Any, room: Dict[str, Any], token: str, debt: Dict[str, Any]) -> None:
    """The one System row of a refusal that opens no turn (``_senders_room``), by the writers of my human's own refused
    acts, so nobody waits for what did not start, and the next turn there reads it too. It goes where my human's turn
    answered, never where the act's target was asked; a place's goes to Main and is of a start, which a person may have been
    promised (my human's own private work, started there from their answer, is named alone), or of a skill's message, never
    of a note. A start's receipt has told their phone already, so the row says so and is no second notice there. A start is
    told from its own record, the rest from its owed row, past a restart too; a quote of my human's words has its own receipt
    under them, and gets no row. A row left unwritten raises: the debt stays, and the next tick writes it."""
    from ouroboros.chat_references import TURN_ADDRESS
    from ouroboros.project_dialogue import chat_annotation_receipt, routing_target_label
    from ouroboros.task_results import load_task_result
    from supervisor.events_project_routing import _notify_host_initiated_refusal, _owner_message_receipt

    root, target, evt, reason = ctx.DRIVE_ROOT, debt["target"], debt.get("event"), debt.get("reason")
    if line := debt.get("line"):  # a skill's message; a group's is led by the chat, its opener would seem to speak
        whose = (room["place"] if line["chat"] == room.get("direct") else line["whom"]) + line["said"]
        return _refusal_row(ctx, {"chat_id": room["chat"]}, target, whose, line["status"], line["reason"], owed=True,
                            transport=room["address"] or ctx.bridge.chat_transport(room["chat"]))
    start, unknown = debt.get("start"), debt.get("outcome") == "unknown"
    record = load_task_result(root, target) or {}
    admission = record.get("promotion_admission") or {}
    if admission.get("routing_token") == token:
        evt, start, reason = record["promotion_intent"], True, admission.get("reason") or reason
        unknown = admission.get("status") not in {"not_started", "rejected"}
    message = _owner_message_receipt((evt or {}).get("client_message_id"))
    if not evt or not start and (room.get("place") or message):
        return
    evt = {**evt, "chat_id": room["chat"], **({TURN_ADDRESS: room["address"]} if room["address"] else {})}
    if room.get("place") and evt.get("destination") != "owner":
        evt["title"] = f'{room["place"]}: {evt.get("title") or "Task"}'
    status = "unconfirmed" if unknown else "needs_manual_target"
    if start:
        told = message and chat_annotation_receipt(root, message, token)
        _notify_host_initiated_refusal(ctx, {**evt, "host_initiated": True}, {
            "status": status, "reason": reason, "task_id": target}, "routing_ack" if told else "", owed=True)
    else:
        whose = f'Ouroboros → {routing_target_label(root, "steer_task", target)}'  # its own note, not my human's words
        _refusal_row(ctx, evt, target, whose, status, reason, owed=True,
                     transport=room["address"] or ctx.bridge.chat_transport(room["chat"]))


def _hand_over(ctx: Any, token: str, debt: Dict[str, Any]) -> bool:
    """Whether somebody has the letter: its sender while it reads or is paused, then a helper's root; once its last words
    are surely out, the room it lived in, through my human's live turn there or one ordinary turn with the letter as its
    opening, never my human's words (as after a lost core, ``server_process.core_loss_recovery_turn``); else nobody is
    woken and it stays as unread mail in the sender's result, with a row for who may wait (``_refusal_line``). False: the
    next tick asks again."""
    from ouroboros.chat_references import TURN_ADDRESS
    from ouroboros.owner_mailbox import write_task_message
    from ouroboros.promotion_intent import ACT_REFUSED
    from ouroboros.store import acquisition_budget
    from ouroboros.unanswered_owner_mail import producer_may_send
    from ouroboros.work_reply import letter_readers, mail_letter
    from supervisor.worker_chat_lane import wake_gate_refusal

    root, teller, letter, about = pathlib.Path(ctx.DRIVE_ROOT), debt["teller"], debt["letter"], debt["target"]
    # typed: a final answer waits for it one round, a sleep on that very work ends (loop_round_limits, model_sleep)
    facts = {"source_task_id": about, "provenance": "system", "msg_id": f"act-refused:{token}", "work_attention": {
        "kind": "act_refused", "task_id": about, "waiting_for_task_id": about, "episode_id": token}}
    with acquisition_budget(0):
        for tid, logical in letter_readers(ctx, teller):
            if (heard := mail_letter(ctx, tid, logical, letter, **facts)) != "not_reading":
                return heard == "taken"
            if producer_may_send(tid) is not False:
                return False  # it reads no more, but its own last words may still be on their way
        room = None if debt.get("quiet") else _senders_room(root, teller, logical)
        if room == {}:
            return False
        for tid in _live_turns(ctx, room) if room and not room.get("place") else ():
            if (heard := mail_letter(ctx, tid, tid, letter, states=("reading",), **facts)) != "not_reading":
                return heard == "taken"
        if (room is None or room["no_turn"]) and not write_task_message(root, letter, teller, **facts):
            return False
    if room is None:
        return True
    if room["no_turn"]:
        with acquisition_budget(0):
            _refusal_line(ctx, room, token, debt)
        return True
    if wake_gate_refusal():
        return False  # asked first, so nobody reads a refusal of a message they never sent
    if ctx.handle_chat_direct(room["chat"], f"{_ROOM_HEADING}\n{letter}", None, task_metadata={
            "work_kind": "owner", ACT_REFUSED: token, **({"project_id": room["project_id"]} if room["project_id"] else {}),
            **({TURN_ADDRESS: room["address"]} if room["address"] else {})}):
        return True
    if not wake_gate_refusal():  # past the open gates that room was told so itself: the letter stays mail
        debt.update(quiet=True, kept=False)
    return False


def start_receipt_owed(root: Any, tid: str, token: str) -> bool:
    """The queue took this start, even if the work has ended ahead of its receipt. The coalesced batch keeps every owed
    token by name, so the duplicate guard stands for each start, not only for a whole root's batch."""
    with _BATCH_LOCK:
        return _COALESCED.get(str(root), {}).get(token) == tid


class PromotionWitness:
    """One put, shared by its queue copies. The barrier and the publisher meet in either order.
    Only the first publication carrying this exact put can turn uncertainty into an owed receipt."""

    def __init__(self, tid: str, token: str):
        self.key = tid, token
        self._lock = threading.Lock()
        self.saved = False
        self._late = None

    def __deepcopy__(self, memo):
        return self  # rollback of a queue edit must not fork the witness

    def after_barrier(self, root, row, observed=None) -> bool:
        from supervisor.worker_promotion import receipt_row

        with self._lock:
            if not self.saved:
                if observed:  # only a late first publication still owes this exact reopen
                    row["_promotion_receipt"]["observed_close"] = list(observed)
                self._late = root, receipt_row(row)
            return self.saved

    def published(self, tid, token):
        """Prove this put. Returns (root, row) when its barrier already left the record to be owed, else None."""
        with self._lock:
            if self.saved or self.key != (tid, token):
                return None
            self.saved, late, self._late = True, self._late, None
        return late


# Only when even the receipt file failed. _UNWRITTEN temporarily retains the compact receipt row (its start text and
# contract included) until the receipt file or the task store takes it; custody retries by address, never a context.
_UNWRITTEN: dict[tuple, dict] = {}
_BATCH_LOCK = threading.Lock()
_COALESCED: dict[str, dict] = {}  # root -> {token: tid} still owed: one batch per root, not one callback per token


def defer_receipts(root, owed, *, unkept=None) -> None:
    """Keep a boot batch or live receipts until the delivery duty settles them, coalesced per root: N delayed starts
    cost one receipt-file read and one settlement write, not a full decode each. Any thread may add; a start that
    arrives while a drain runs stays owed to the next pass (its own fresh callback keeps the fact alive)."""
    from ouroboros import custody_owed
    from supervisor.worker_promotion import restore_start_receipts

    key = ("start_receipts", str(root))
    with _BATCH_LOCK:
        _COALESCED.setdefault(str(root), {}).update(owed)
        if unkept:
            _UNWRITTEN.setdefault(key, {}).update(unkept)

    def pay():
        with _BATCH_LOCK:
            batch = dict(_COALESCED.get(str(root), {}))
            rows = _UNWRITTEN.get(key)
            saved = list(rows.values()) if rows else None
        if not batch:
            return
        before = set(batch)
        try:
            restore_start_receipts(root, saved, owed=batch)
        finally:  # restore removes settled tokens even on partial failure. New arrivals have a fresh callback.
            with _BATCH_LOCK:
                live = _COALESCED[str(root)]
                for token in before - batch.keys():
                    live.pop(token, None)
                    if rows:
                        rows.pop(token, None)
                if not live:
                    _COALESCED.pop(str(root))
                    _UNWRITTEN.pop(key, None)

    custody_owed.owe(key, pay, label=f"start_receipts:{root}")


def publish_witnesses(promotions) -> None:
    """Prove every put one publication carried. Its late starts of a root share one receipt-file write."""
    late: dict = {}  # root -> {token: receipt row}
    for proof, tid, token in promotions:
        if found := proof.published(tid, token):
            late.setdefault(found[0], {})[token] = found[1]
    for root, rows in late.items():
        _owe_starts(root, rows)


def _owe_starts(root, rows):
    """Keep admitted openings before Stop can publish their removal, without waiting for a busy file lock."""
    from ouroboros.promotion_intent import keep_receipts
    from ouroboros.store import acquisition_budget

    with acquisition_budget(0):
        unkept = None if keep_receipts(root, rows) else rows
    defer_receipts(root, {token: row["id"] for token, row in rows.items()}, unkept=unkept)


def owe_start_receipt(ctx: Any, event: dict, facts: dict) -> None:
    """Only the record of a start already in the saved queue waits."""
    from supervisor.worker_promotion import receipt_row

    row = receipt_row(facts["_admitted_row"])
    # This live start already offered its announcement. Leave the published queue row intact for transfer.
    row["_promotion_receipt"] = {k: v for k, v in row.get("_promotion_receipt", {}).items() if k != "opened_project"}
    _owe_starts(ctx.DRIVE_ROOT, {event["routing_token"]: row})


def _free_start(ctx: Any, token: str, debt: Dict[str, Any]) -> None:
    """Its record is settled, or is not its own: its id is free, and what was kept of it beside the store goes."""
    from ouroboros.promotion_intent import keep_receipts
    from supervisor.queue import release_task_admission

    release_task_admission(debt["target"], token)
    if debt.pop("beside", False):
        keep_receipts(ctx.DRIVE_ROOT, settled=(token,))


def _save_refusal(ctx: Any, token: str, debt: Dict[str, Any]) -> None:
    """Retry this refusal and its letter together. A busy store raises for the next tick; other failures leave a
    sender's start to general settlement and the kept decision to the next boot."""
    from ouroboros.store import StoreBusy
    from supervisor.events_project_routing import _persist_promote_rejection
    from supervisor.queue import release_task_admission

    try:
        _persist_promote_rejection(ctx, debt["event"], debt["refusal"])
        _free_start(ctx, token, debt)
    except StoreBusy:
        raise
    except Exception:
        log.warning("start %s: the record of its refusal could not be saved", debt["target"], exc_info=True)
        if not debt["teller"]:
            release_task_admission(debt["target"], token)  # my human may press the same option again
    del debt["refusal"]


def _may_create_letter(txn, token: str, debt: dict) -> bool:
    """Recheck under the write lock: a late admission may have withdrawn the letter since reconciliation."""
    if not debt.get("start"):
        return False
    if debt["outcome"] != "unknown":
        return True
    admission = (txn.load(debt["target"]) or {}).get("promotion_admission") or {}
    return admission.get("routing_token") != token or not (
        admission.get("letter") or admission.get("queue_snapshot_persisted") or admission.get("status") == "scheduled")


def _pay(ctx: Any, token: str) -> None:
    """One attempt at one debt, on the supervisor loop: its letter onto its row (a note's row that is gone was settled
    before), then to somebody, unless a late receipt has proved the start since and taken that row away. What meets a
    busy store or mailbox is tried again at the next tick."""
    from ouroboros import store
    from ouroboros.obligations import SENT_NOTES
    from ouroboros.promotion_intent import reconcile_promotion_intents

    debt, settled = _owed(ctx)[token], {}
    try:
        with store.acquisition_budget(0):
            if debt.get("refusal"):
                _save_refusal(ctx, token, debt)
            if debt.get("kept"):
                with store.open_store(ctx.DRIVE_ROOT, write=False) as txn:
                    if txn.get_row(SENT_NOTES, token) is None:
                        del _owed(ctx)[token]
                        return
            elif debt["teller"]:
                if debt.get("start") and not debt.get("failed"):  # its handler may have left it as it was: then it never began
                    settled = reconcile_promotion_intents(ctx.DRIVE_ROOT, protected=set(), room=debt["room"], given_up=(
                        debt["target"], token, debt["outcome"], debt["reason"], debt["detail"]))
                    if debt["outcome"] == "refused" or settled["not_started"] or settled.get("answered"):
                        _free_start(ctx, token, debt)
                    if settled.get("answered"):
                        del _owed(ctx)[token]
                        return
                debt["letter"] = debt.get("letter") or _letter(ctx, debt)
                with store.open_store(ctx.DRIVE_ROOT, write=True) as txn:
                    row = txn.get_row(SENT_NOTES, token)
                    if row is None and (settled.get("told") or not _may_create_letter(txn, token, debt)):
                        del _owed(ctx)[token]
                        return
                    debt["letter"] = (row or {}).get("letter") or debt["letter"]  # the one written with that verdict
                    told_from = () if debt.get("start") else ("event", "outcome", "reason", "line")  # a start has its own record
                    txn.put_row(SENT_NOTES, token, {key: debt[key] for key in (
                        "teller", "target", "letter", "ts", "quiet", *told_from) if key in debt})
                debt["kept"] = True
        if not debt["teller"] or _hand_over(ctx, token, debt):  # an act without a sender has nobody to tell
            del _owed(ctx)[token]
            _drop_row(ctx, token)
    except store.StoreBusy:
        log.debug("act %s: its letter waits for a busy store", token)
    except Exception:
        log.log(logging.DEBUG if debt.get("failed") else logging.WARNING, "act %s: its letter is still owed", token,
                exc_info=True)
        debt["failed"] = True


def owe_start(ctx: Any, evt: Dict[str, Any], outcome: Any, *, now: bool = False) -> None:
    """A start left its handler: when it did not land, its sender is told, ``now`` or at the next tick (any thread may
    ask then). Nothing is owed when it is queued, whatever its receipt line did, is still being prepared or was answered
    before, or when the host sent it and tells my human itself. A refusal the store was too busy to record is owed its
    record too, whoever sent it (``_save_refusal``)."""
    from ouroboros.promotion_intent import refusal_detail, start_sender

    outcome = outcome if isinstance(outcome, dict) else {"status": "unconfirmed"}  # the handler raised
    status = str(outcome.get("status") or "")
    unsaved = outcome.pop("_refusal_unsaved", {})
    outcome.pop("_admission_cleanup_manifest", None)  # its files are the record's to clean, never the caller's
    if (not (unsaved or start_sender(evt)) or outcome.get("replayed") or outcome.get("queued")
            or status in {"scheduled", "preparing"}):
        return
    detail = refusal_detail(outcome)
    token = _owe(ctx, evt, "unknown" if status == "unconfirmed" else "refused", str(outcome.get("reason") or ""), detail,
                 room=str(outcome.get("project_id") or ""), **unsaved)
    if now:
        _pay(ctx, token)


def _read_rows(ctx: Any) -> None:
    """The first tick of a process: what the last one left owed. A letter is handed over. A note without one says by its
    own receipt whether it landed or was refused; without a receipt it goes on the new bus, its sending time shown, and
    a mailbox that already holds it keeps one copy. After a Panic nothing is sent again and no turn opens: its sender
    keeps the letter as mail, also past a later start. This process's own acts are not looked at: the bus or a debt in
    memory answers for them."""
    from ouroboros import obligations
    from ouroboros.installation_stop import held_input
    from ouroboros.routing_wait import recorded_act_receipt, relay_receipt_scope
    from ouroboros.store import StoreBusy, acquisition_budget
    from supervisor.workers import get_event_q

    root, resend = ctx.DRIVE_ROOT, []
    quiet = {"quiet": True} if held_input(root) else {}
    with acquisition_budget(0):
        for token, row in obligations.members(root, obligations.SENT_NOTES).items():
            try:
                evt = row.get("event") or {}
                if str((evt or row).get("ts") or "") >= _BORN:
                    continue
                if row.get("letter"):
                    _owed(ctx).setdefault(token, {**row, **quiet, "kept": not quiet})
                    continue
                receipt = recorded_act_receipt(root, {**evt, **relay_receipt_scope(evt)})
                status = str(receipt.get("status") or "")
                if status in {"delivered", "read"}:
                    _drop_row(ctx, token)
                elif status or quiet:
                    _owe(ctx, evt, "unknown" if status == "unconfirmed" else "refused", str(receipt.get("reason") or "") or (
                        "delivery was refused" if status else "a Panic stopped the program before it was delivered"), **quiet)
                else:
                    resend.append({**evt, "late": True})
            except StoreBusy:
                raise
            except Exception:
                log.warning("act %s: its row could not be settled; it stays for the next start", token, exc_info=True)
    for evt in resend:
        get_event_q().put(evt)


def return_letters(ctx: Any) -> None:
    """The supervisor's tick: every debt still owed is tried again; a quiet tick reads nothing."""
    from ouroboros.store import StoreBusy

    if not ctx.__dict__.get("_act_rows_read"):
        try:
            _read_rows(ctx)
            ctx._act_rows_read = True
        except StoreBusy:
            log.debug("the rows of the last generation's acts wait for a busy store")
    for token in list(_owed(ctx)):
        _pay(ctx, token)
