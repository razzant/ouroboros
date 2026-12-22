"""Steering delivery into a running task's mailbox, and what a sent act owes its sender.

The public tell_task tool uses the retained steer_task event and receipt rail.
The issuer remains capability provenance. The atomic relay entry carries exact
owner quotes and the teller's own contextual note, independently of its lane.

A note or a start was answered "queued", so its refusal comes back to whoever sent
it: one letter, kept on a row of ``obligations.SENT_NOTES`` until somebody has it
(``settle_start``, ``return_letters``). What landed wakes nobody.
"""

from __future__ import annotations

import logging
import pathlib
import uuid
from typing import Any, Dict, Optional, Tuple

from ouroboros.utils import utc_now_iso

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
    only, ``control_relay._tell_task``). Whatever turn speaks it, the note is not my human's words (D7: without a
    verified source the words are the teller's), so its refusal is the teller's to narrate from its typed tool
    result, as a task-issued act's is; the owner's chat shows no row and no ACK for it. An act that carries an owner
    quote or wears an owner message id (a relayed message, the routing card's click) keeps its owner notice."""
    from ouroboros.project_dialogue import AGENT_RECEIPT_ID_PREFIX

    return not evt.get("quotes") and str(evt.get("client_message_id") or "").startswith(AGENT_RECEIPT_ID_PREFIX)


def _notice_row_owed(evt: Dict[str, Any], carrier: str) -> bool:
    """Whether an owner act's refusal publishes its System row (``_refusal_row``): exactly when its receipt
    selected that row as the carrier, early or late alike. Nothing else then tells it: no ACK carrying the cause
    was handed over (its durable row was refused, or no live ACK went out), or the ACK answers no chat row (an
    unlabelled act of my human's words: a quote whose row has no client id rides a synthetic receipt id), which
    is never a carrier (``events_project_routing._routing_notice_ack_fields``). A task that spoke for itself reads
    its typed refusal in its tool result and Logs row; a turn's note without owner words (``_mind_note``) has no
    owner notice, so its receipt selects no carrier.
    """
    return carrier == "system" and not _task_issued(evt)


def _presence_target_refused(ctx: Any, evt: Dict[str, Any], task: Dict[str, Any]) -> bool:
    """A Presence sender's live target must be independent work of its own binding.

    The sender is Presence by the host's stamp on the event or, failing that, by
    its own live queue row (a delegated descendant's inherited binding authority),
    so the fence never rests on one producer remembering to stamp the event; a
    malformed stamp or carrier narrows to nothing. Whose work the target is follows
    the read/cancel precedence: its canonical record decides, and the live row
    stands in only for a record without Presence provenance.
    """
    from ouroboros.dialogue_provenance import (
        presence_record_binding, presence_related_work, presence_target_record, presence_task_binding,
    )

    if "presence_binding_id" in evt:
        stamp = evt.get("presence_binding_id")
        binding = stamp.strip() if isinstance(stamp, str) else ""
    else:
        running = getattr(ctx, "RUNNING", None)
        meta = running.get(str(_issuer(evt).get("task_id") or "")) if isinstance(running, dict) else None
        row = meta.get("task") if isinstance(meta, dict) else None
        binding = presence_task_binding(row) if isinstance(row, dict) else None
    if binding is None:
        return False
    target = str(evt.get("target_task_id") or task.get("id") or "").strip()
    record = presence_target_record(ctx.DRIVE_ROOT, target, queue_row=task)
    if binding and task.get("_inline_presence_author") and presence_record_binding(record) == binding:
        return False  # the live author of this place's own conversation: place_guard names it to its callers
    if binding and _delivered_in_conversation(ctx, target, evt.get("sender_origin")):
        return False  # the work that leads this thread (it has a delivery here): a lineage-scoped note (owner 06.11, 4=A)
    return not presence_related_work(binding, record)


def _delivered_in_conversation(ctx: Any, task_id: str, sender_origin: Any) -> bool:
    """Whether ``task_id`` has a delivery receipt in the sender's own conversation (its run origin's provider, account,
    conversation and thread): the host's record that this work wrote there, a thread it rooted or answered, read from
    the dialogue store and never from the target's say-so."""
    from ouroboros.presence_bindings import conversation_key
    from ouroboros.presence_runner import _live_task_rows

    origin = sender_origin if isinstance(sender_origin, dict) else {}
    if not task_id or not (origin.get("provider") and origin.get("conversation_id")):
        return False
    key = conversation_key(str(origin["provider"]), str(origin.get("account_id") or ""), str(origin["conversation_id"]),
                           str(origin.get("thread_id") or ""))
    try:
        return any(row.get("type") == "presence_delivery" for row in _live_task_rows(ctx.DRIVE_ROOT, task_id, key))
    except Exception:
        return False  # an unreadable store proves no relation


def _refuse_steering_while_cancelling(
    ctx: Any,
    evt: Dict[str, Any],
    target: str,
    *,
    target_label: str = "",
    notify: bool = True,
) -> Optional[str]:
    """Whether a cancellation owns this task — refuse the steering write if so.

    Checked TWICE on purpose: once up front (cheap, off the lock) and once inside
    the transaction that admits the message to the mailbox. Between those two
    points the queue lock is taken and the durable liveness re-checked, which is
    exactly the window a cancel ingress lands in; a single up-front check would
    let a message reach a task the supervisor is already tearing down.
    ``None`` when no cancellation owns it; otherwise the carrier the refusal's
    receipt selected for its owner notice.
    """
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
    # A cancel-pending refusal is a live notice to the OWNER who asked; a task
    # that spoke for itself reads its typed refusal in the tool result instead.
    # An act that wears an owner message shows its cause on that message's
    # receipt line once its ACK is handed over; otherwise its receipt selects the
    # standalone sentence — the same rule as the other refusals (``_notice_row_owed``).
    if notify and _notice_row_owed(evt, carrier):
        _refusal_row(ctx, evt, target, target_label, "rejected", "cancel_pending")
    return carrier


def _refusal_row(ctx: Any, evt: Dict[str, Any], target: str, target_label: str, status: str, reason: str) -> None:
    """Publish an owner act's host cause as the System row its receipt selected as the notice's
    carrier (``_notice_row_owed``): every client shows it, the phone included.

    It replies to the act's own owner message, never to the target task's origin.
    """
    from supervisor.events_project_routing import _routing_notice_reply, routing_refusal_notice
    from supervisor.message_bus import notification_chat_route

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
        ctx.send_with_budget(
            chat, text,
            role="system", system_type="steer_not_delivered", task_id=target,
            progress_meta={"routing_notice_carrier": "system", "reply_to": reply, "notice": said["notice"]},
        )
    except Exception:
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
        # The owner hears of an act that carries their words or their click; a task's act and the mind's own note
        # (``_mind_note``) keep their durable receipt and tell their refusal to the teller alone, except on the
        # owner message a task's relay keys its receipt on (that passes on no owner authority).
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
        # One typed Logs row per task-authored act: true author, target, outcome
        # (7A). The receiving task's own timeline gets ``task_message_injected``
        # when it drains the row; this row lands in the SENDER's timeline (keyed
        # on its id), so a refusal a target never saw is still visible somewhere.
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

    Any turn may address an independent root. Quotes keep owner authority and
    the note is always contextual, independently of the issuer lane. In every case this only enforces
    transport invariants and writes the active task drive; stale targets are
    reported, never silently respawned.

    ``landed``: the mailbox holds it, and nothing that fails after the append takes that back. ``refused``: it holds
    nothing. ``unknown``: its write could not be verified. ``waiting``: the target is a start whose source is still being
    prepared, and only its admission chooses the drive its mail is read from (``settle_start`` sends the note then).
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

    if not isinstance(task, dict) and evt.get("relay_id") and target in _waiting(ctx):
        return "waiting", ""

    target_label = ""
    evt = {**evt, "relay_target": task}
    if isinstance(task, dict):
        from ouroboros.project_dialogue import routing_target_label

        target_label = routing_target_label(
            ctx.DRIVE_ROOT,
            "steer_task",
            target,
            task=task,
            project_id=str(task.get("project_id") or ""),
        )

    # Refuse before staging, but only after the active task identity has been
    # resolved so the durable receipt and owner notice use the same event-time
    # human label as a successful delivery.
    if _refuse_steering_while_cancelling(
        ctx, evt, target, target_label=target_label,
    ) is not None:
        return "refused", "cancel_pending"

    # Three different refusals in the same order the boolean used to fold them
    # into one. Which one fired is what the owner needs: a task running in its
    # own project room for another half hour is not a task that "may have
    # finished", and a receipt that says only `target_not_steerable` cannot tell
    # the two apart afterwards either. A direct turn is steerable exactly when it
    # is a live in-process actor OR a queue row — parked under its exact budget
    # pause, or resumed on a pooled worker under the SAME id (#1196): the owner's
    # follow-up reaches that actor's mailbox, never a second direct turn. A
    # direct turn that is neither is simply unknown here.
    if not isinstance(task, dict):
        refusal = presence_refusal or "target_unknown"
    elif str(task.get("delegation_role") or "") == "subagent":
        refusal = "subagent_target"
    elif _presence_target_refused(ctx, evt, task):
        refusal = "presence_work_not_related"
    else:
        refusal = ""
    if refusal:
        # Fail visibly: the chosen task is not a steerable running task here.
        # The receipt carries the cause; an owner act of my human's words that
        # wears no owner message (a quote without a client id), or whose ACK was
        # not handed over, also gets the chat sentence, because nothing else in
        # its chat can show the refusal. A task that spoke for itself, and a note
        # of the mind (``_mind_note``), read the typed refusal in the tool result.
        carrier = str(_steer_receipt(
            ctx, evt, target, target_label=target_label, status="needs_manual_target", reason=refusal,
        ).get("routing_notice_carrier") or "")
        if _notice_row_owed(evt, carrier):
            _refusal_row(ctx, evt, target, target_label, "needs_manual_target", refusal)
        log.info("steer_task: %s target %s for chat %s", refusal, target, chat_id)
        return "refused", refusal
    # Idempotent delivery: a stable msg_id from client_message_id+target dedups
    # retries; without a client id use a unique id (avoid false dedup/collision).
    # The routing token completes the key: one owner message can produce SEVERAL
    # distinct steers (a turn relaying successive instructions under one origin
    # id), and without the token the drain deduplicated every one after the
    # first into silence (#896). The token rides the event by value and both
    # producers mint it once per steer — the picker derives it deterministically
    # from the click — so a retried emit of the SAME steer still collides. The
    # project-chat delivery (server_owner_routing._route_project_chat_to_running_task)
    # keys `{client_message_id}:{target}`; the two producers sit on mutually exclusive
    # ingress branches, so the two key forms never dedupe against each other.
    client_message_id = str(evt.get("client_message_id") or "").strip()
    routing_token = str(evt.get("routing_token") or "").strip()
    base_id = client_message_id or uuid.uuid4().hex
    msg_id = f"{base_id}:{target}:{routing_token}" if routing_token else f"{base_id}:{target}"
    direct_lock_held = False
    queue_lock_held = False
    fence_generation_changed = False
    status, reason = "delivered", ""
    # A refusal found inside the admission transaction: (status, reason, the carrier its
    # receipt selected). Nothing was written or staged. No refusal returns early (GR2-9):
    # each falls through so its owner notice runs AFTER the locks are released (a chat
    # send is not something to hold the global queue lock for — and an early `return`
    # skipped the notice entirely).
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
        if drive is not None and (relay_entry := _held_relay(drive, target, relay_id)):
            status, reason = "delivered", ""  # the append landed: what failed came after it
        else:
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
    receipt = _steer_receipt(ctx, evt, target, target_label=target_label, status=status, reason=reason)
    if status == "delivered" or receipt.get("status") == "read":  # read: the target had it before this receipt
        return "landed", ""
    if _notice_row_owed(evt, receipt.get("routing_notice_carrier")):
        _refusal_row(ctx, evt, target, target_label, status, reason)
    return "unknown", reason


def _held_relay(drive: pathlib.Path, target: str, relay_id: str) -> Dict[str, Any]:
    """The whole relay row TARGET's mailbox holds under this relay id; ``{}`` for none, or an unreadable mailbox."""
    from ouroboros.owner_mailbox import _mailbox_path, iter_mail_records

    try:
        return next((row for row in iter_mail_records(_mailbox_path(drive, target))
                     if row.get("msg_id") == f"relay:{relay_id}:{target}"), {})
    except (OSError, ValueError):
        return {}


def _handle_steer_task(evt: Dict[str, Any], ctx: Any) -> None:
    """Deliver one steer; then, every lock released, settle what a note's sender is owed. The routing card's click
    (no ``relay_id``) saved no row: its card reads the receipt."""
    try:
        outcome, reason = _deliver_steer(evt, ctx)
    except Exception:
        if not evt.get("relay_id"):
            raise
        log.warning("steer_task: the note to %s failed before its delivery", evt.get("target_task_id"), exc_info=True)
        outcome, reason = ("landed", "") if _note_landed(ctx, evt) else ("refused", "mailbox_write_failed")
    if not evt.get("relay_id"):
        return
    token = str(evt["relay_id"])
    if outcome == "waiting":
        _waiting(ctx)[str(evt["target_task_id"])].append(evt)
    elif outcome == "landed":
        _drop_row(ctx, token)
    else:
        _owed(ctx)[token] = _note_debt(evt, outcome, reason)
        _pay(ctx, token)


# --- letters: a refused or unknown act comes back to whoever sent it ----------------------------------------------

_ROOM_HEADING = "[From the program that runs me, not from my human]"  # the first line of a turn a letter opens


def _owed(ctx: Any) -> Dict[str, Dict[str, Any]]:
    """The letters this generation still owes, by act token. Memory beside their rows, so a quiet tick reads no store."""
    return ctx.__dict__.setdefault("_owed_act_letters", {})


def _waiting(ctx: Any) -> Dict[str, list]:
    """Notes to starts still being prepared, in the order they were sent; their rows stay owed. A start is a key here only
    while its source thread runs (``hold_notes``), never by what its record says: a note parked on a start that nobody
    will settle would wait for ever."""
    return ctx.__dict__.setdefault("_waiting_notes", {})


def _sent_at(evt: Dict[str, Any]) -> str:
    """When the act was sent, on the UTC clock, with its date once that day is over."""
    stamp = str(evt.get("ts") or "")
    return stamp[11:16] if stamp[:10] == utc_now_iso()[:10] else stamp[:16].replace("T", " ")


def _drop_row(ctx: Any, token: str) -> None:
    """The act's row leaves: its note landed, or its letter has somebody. A busy store gets it later, off this loop."""
    from ouroboros import custody_owed, obligations
    from ouroboros.store import acquisition_budget

    root = ctx.DRIVE_ROOT

    def drop() -> None:
        obligations.remove(root, obligations.SENT_NOTES, token)

    try:
        with acquisition_budget(0):
            drop()
    except Exception:
        custody_owed.owe(("sent_note", str(root), token), drop, label=token)


def _note_debt(evt: Dict[str, Any], outcome: str, reason: str, **facts: Any) -> Dict[str, Any]:
    return {"event": evt, "teller": str(_issuer(evt).get("task_id") or ""), "target": str(evt["target_task_id"]),
            "outcome": outcome, "reason": reason, **facts}


def _note_letter(ctx: Any, debt: Dict[str, Any]) -> str:
    """The letter of a note that was refused, or whose write nobody could verify, in the words of the one cause table."""
    from types import SimpleNamespace

    from ouroboros.owner_relay import quote_receipt_address
    from ouroboros.project_dialogue import ROUTING_REFUSAL_CAUSES
    from ouroboros.projects_registry import task_presentation_name
    from ouroboros.task_results import load_task_result
    from ouroboros.tools.core_task_mail import ended_work_facts

    root, evt, target = ctx.DRIVE_ROOT, debt["event"], debt["target"]
    record = load_task_result(root, target) or {}
    title = task_presentation_name(record, fallback="")
    work = f'"{title}" ({target})' if title else target
    if debt["outcome"] == "unknown":
        return (f"The program cannot tell whether the note to {work}, sent {_sent_at(evt)} UTC, arrived: its mailbox write "
                "could not be verified. Read that work before repeating it.")
    admission = str((record.get("promotion_admission") or {}).get("status") or "scheduled")
    if admission != "scheduled" and debt["reason"] == "target_unknown":  # it never ran, so "no longer" would be untrue
        cause, facts = "its start is not confirmed" if admission in {"emitted", "unconfirmed"} else "that task did not start", ""
    else:  # the facts its own turn would read beside a refusal at the door
        teller = load_task_result(root, debt["teller"]) or {}
        cause = ROUTING_REFUSAL_CAUSES.get(debt["reason"], debt["reason"])
        facts = ended_work_facts(SimpleNamespace(
            drive_root=root, budget_drive_root=root, task_id=debt["teller"], is_direct_chat=True,
            task_metadata=teller.get("metadata") or {}, task_contract=teller.get("task_contract") or {}), target)
    note = str(evt.get("message") or "")
    quoted = [address for quote in evt.get("quotes") or []
              if (address := quote_receipt_address(quote.get("source") or {}, quote.get("owner_row") or {}))]
    return (f"Note to {work}, sent {_sent_at(evt)} UTC, was not delivered: {cause}.{facts}"
            + (f' It said: "{note}"' if note.strip() else "")
            + (f" It quoted my human: {', '.join(quoted)}." if quoted else ""))


def _keep_letter(ctx: Any, token: str, debt: Dict[str, Any]) -> bool:
    """Put the letter on the act's row. False when none is owed: a note's row is gone, so it was settled before; or an
    unconfirmed start's record says it IS queued, and only its receipt line failed."""
    from ouroboros import store
    from ouroboros.obligations import SENT_NOTES
    from ouroboros.task_results import load_task_result

    if "letter" not in debt:
        debt["letter"] = _note_letter(ctx, debt)
    if debt.get("unconfirmed"):
        admission = (load_task_result(ctx.DRIVE_ROOT, debt["target"]) or {}).get("promotion_admission") or {}
        if admission.get("queue_snapshot_persisted") is True:
            return False
    with store.open_store(ctx.DRIVE_ROOT, write=True) as txn:
        if "event" in debt and txn.get_row(SENT_NOTES, token) is None:
            return False
        txn.put_row(SENT_NOTES, token, {key: debt[key] for key in ("teller", "target", "letter")})
    debt["kept"] = True
    return True


def _mail_letter(ctx: Any, token: str, debt: Dict[str, Any], tid: str, logical: str, *, states=("reading", "paused")) -> str:
    """``taken`` once TID's mailbox holds the letter, for its next boundary; ``not_reading`` when TID is in none of
    ``states``; ``later`` when neither is proved now (a busy lock or store, an append without its receipt): the same id
    is written once."""
    from ouroboros.owner_mailbox import write_task_message
    from ouroboros.work_reply import letter_reader

    drive, state = letter_reader(ctx, tid, logical)
    if drive is None:
        return "not_reading"  # no live row: nothing is written into the drive of an ended work
    seen = ""

    def admit() -> bool:
        nonlocal seen
        try:
            seen = state()
        except Exception:
            log.debug("act %s: whether %s still reads is unknown now", token, tid, exc_info=True)
        return seen in states

    if write_task_message(drive, debt["letter"], tid, admit=admit, **_letter_facts(token, debt)):
        return "taken"
    return "not_reading" if seen and seen not in states else "later"


def _letter_facts(token: str, debt: Dict[str, Any]) -> Dict[str, Any]:
    """How a letter is written into any mailbox: a host message about its target, once per mailbox, typed so that a
    final answer waits for it one round and a sleep on that very work ends (``loop_round_limits``, ``model_sleep``)."""
    return {"source_task_id": debt["target"], "provenance": "system", "msg_id": f"act-refused:{token}", "once": True,
            "work_attention": {"kind": "act_refused", "task_id": debt["target"], "waiting_for_task_id": debt["target"],
                               "episode_id": token}}


def _senders_room(root: Any, teller: str, logical: str) -> Tuple[str, Dict[str, Any]]:
    """Where an ended work of my human's is answered now: ``("open", {chat, project_id, address})``, the room it lived in
    and, when its own turn answered a Telegram chat, that address without its anchor. ``later``: its end or a hold over it
    is not settled. ``none``: it was stopped or failed, it was a place's, my own or a call, or its room is closed, deleted
    or hidden."""
    from ouroboros.chat_references import reply_transport_from_metadata
    from ouroboros.dialogue_store import OWNER_ROOMS
    from ouroboros.extension_late_result import letter_source_state
    from ouroboros.project_admission import reserved_project_for_chat
    from ouroboros.projects_registry import PROJECT_ACTIVE, RoomResolver
    from ouroboros.promotion_intent import told_in_its_room
    from ouroboros.task_results import load_task_result
    from ouroboros.task_status import SETTLED_STATUSES

    work = load_task_result(root, teller, strict=True) or {}
    state = letter_source_state(root, task_id=teller) if work else "gone"
    if state == "held" or work and state == "" and work.get("status") not in SETTLED_STATUSES:
        return "later", {}
    metadata = work.get("metadata") if isinstance(work.get("metadata"), dict) else {}
    if state or not told_in_its_room(metadata, work.get("task_contract")):
        return "none", {}
    head = work if logical == teller else load_task_result(root, logical, strict=True) or {}
    if head.get("status") not in SETTLED_STATUSES:
        return "later", {}
    chat = RoomResolver(root, strict=True)(teller) or head.get("chat_id")
    if type(chat) is not int or not OWNER_ROOMS[0] <= chat <= OWNER_ROOMS[1]:
        return "none", {}
    project = reserved_project_for_chat(root, chat)
    if project and (project.get("lifecycle") != PROJECT_ACTIVE or "closed" in project):
        return "none", {}
    return "open", {"chat": chat, "project_id": str(project.get("id") or ""),
                    "address": reply_transport_from_metadata(root, metadata, anchor=False)}


def _live_turns(ctx: Any, room: Dict[str, Any]) -> list:
    """My human's conversation turns running in this room now: not a wake, a place's turn or a live call."""
    from ouroboros.promotion_intent import told_in_its_room
    from supervisor.conversation_lane import conversation_row

    found = []
    for tid, meta in list(getattr(ctx, "RUNNING", {}).items()):
        task = meta.get("task") if conversation_row(meta) else None
        if (isinstance(task, dict) and task.get("chat_id") == room["chat"]
                and str(task.get("project_id") or "") == room["project_id"]
                and told_in_its_room(task.get("metadata"), task.get("task_contract"))):
            found.append(tid)
    return found


def _open_turn(ctx: Any, token: str, debt: Dict[str, Any], room: Dict[str, Any]) -> bool:
    """One ordinary turn in that room with the letter as its opening, never my human's words, as after a lost core
    (``server_process.core_loss_recovery_turn``). A closed gate or a restart on its way is asked about first and waits for
    a later tick, so nobody reads a refusal of a message they never sent."""
    from ouroboros.chat_references import TURN_ADDRESS
    from ouroboros.promotion_intent import ACT_REFUSED
    from supervisor.worker_chat_lane import wake_gate_refusal

    if wake_gate_refusal():
        return False
    if ctx.handle_chat_direct(room["chat"], f"{_ROOM_HEADING}\n{debt['letter']}", None, task_metadata={
            "work_kind": "owner", ACT_REFUSED: token, **({"project_id": room["project_id"]} if room["project_id"] else {}),
            **({TURN_ADDRESS: room["address"]} if room["address"] else {})}):
        return True
    # A refused admission past the open gates has already said so in that room: the letter stays as mail, never once a tick.
    debt["quiet"] = True
    return False


def _hand_over(ctx: Any, token: str, debt: Dict[str, Any]) -> bool:
    """Whether somebody has the letter: its sender while it reads or is paused, then a helper's root; once its last words
    are surely out, the room it lived in, through my human's live turn there or one of its own; else nobody is woken and
    it stays as unread mail in the sender's result. False: the next tick asks again."""
    from ouroboros.owner_mailbox import write_task_message
    from ouroboros.store import acquisition_budget
    from ouroboros.unanswered_owner_mail import producer_may_send
    from ouroboros.work_reply import letter_readers

    teller = debt["teller"]
    with acquisition_budget(0):
        for tid, logical in letter_readers(ctx, teller):
            if (heard := _mail_letter(ctx, token, debt, tid, logical)) != "not_reading":
                return heard == "taken"
            if producer_may_send(tid) is not False:
                return False  # it reads no more, but its own last words may still be on their way
        state, room = ("none", {}) if debt.get("quiet") else _senders_room(ctx.DRIVE_ROOT, teller, logical)
        if state == "later":
            return False
        for tid in _live_turns(ctx, room) if state == "open" else ():
            if (heard := _mail_letter(ctx, token, debt, tid, tid, states=("reading",))) != "not_reading":
                return heard == "taken"
    if state == "open":
        return _open_turn(ctx, token, debt, room)
    with acquisition_budget(0):
        return write_task_message(pathlib.Path(ctx.DRIVE_ROOT), debt["letter"], teller, **_letter_facts(token, debt))


def _pay(ctx: Any, token: str) -> None:
    """One attempt at one debt, on the supervisor loop: keep its letter on its row, then hand it over. No store read or
    write here waits: what meets a busy one is tried again at the next tick."""
    from ouroboros.store import StoreBusy, acquisition_budget

    if (debt := _owed(ctx).get(token)) is None:
        return
    if "event" not in debt:
        _send_waiting(ctx, debt["target"])  # a start that failed off this loop: its notes come back too
    try:
        if not debt["teller"]:
            paid = True  # an act without a sender has nobody to tell
        else:
            with acquisition_budget(0):
                kept = debt.get("kept") or _keep_letter(ctx, token, debt)
            if not kept:
                _owed(ctx).pop(token, None)
                return
            paid = _hand_over(ctx, token, debt)
        if paid:
            _owed(ctx).pop(token, None)
            _drop_row(ctx, token)
    except StoreBusy:
        log.debug("act %s: its letter waits for a busy store", token)
    except Exception:
        log.log(logging.DEBUG if debt.get("failed") else logging.WARNING, "act %s: its letter is still owed", token,
                exc_info=True)
        debt["failed"] = True


def owe_start(ctx: Any, evt: Dict[str, Any], outcome: Dict[str, Any]) -> str:
    """The letter a start owes its sender when it did not land, for the next tick: its token, or ``""`` when it owes none.
    It landed, is still being prepared or was answered before (``replayed``), or the host sent it and tells my human
    itself. Any thread may ask: this only fills memory."""
    from ouroboros.promotion_intent import start_letter, start_sender

    sender, target, status = start_sender(evt), str(evt.get("task_id") or ""), str(outcome.get("status") or "")
    if not sender or outcome.get("replayed") or status in {"scheduled", "preparing"}:
        return ""
    detail = ": ".join(part for key in ("worker_pool_disabled_reason", "detail") if (part := str(outcome.get(key) or "")))
    token, unconfirmed = str(evt.get("routing_token") or target), status == "unconfirmed"
    _owed(ctx)[token] = {"teller": sender, "target": target, "unconfirmed": unconfirmed,
                         "letter": start_letter(evt, outcome.get("reason"), detail, unknown=unconfirmed)}
    return token


def hold_notes(ctx: Any, target: str) -> None:
    """This start's source is prepared on its own thread from now on: notes to it wait until it settles."""
    _waiting(ctx).setdefault(target, [])


def _send_waiting(ctx: Any, target: str) -> None:
    """The notes that waited for this start go out in the order they were sent, before anything is dispatched to it. Its
    list leaves first, so none waits twice."""
    for note in _waiting(ctx).pop(target, ()):
        _handle_steer_task({**note, "late": True}, ctx)


def settle_start(ctx: Any, evt: Dict[str, Any], outcome: Any) -> None:
    """A start left the supervisor's handler with any outcome but ``preparing``: the notes that waited for it go out, and
    when it did not land its sender is told."""
    outcome = outcome if isinstance(outcome, dict) else {"status": "unconfirmed"}
    if outcome.get("status") == "preparing":
        return
    try:
        _send_waiting(ctx, str(evt.get("task_id") or ""))
        if token := owe_start(ctx, evt, outcome):
            _pay(ctx, token)
    except Exception:
        log.warning("start %s: its sender was not told", evt.get("task_id"), exc_info=True)


def _note_landed(ctx: Any, evt: Dict[str, Any]) -> bool:
    """Whether the target's own mailbox holds this note."""
    from supervisor.queue_timeouts import _task_drive_for_task

    target = str(evt.get("target_task_id") or "")
    row = (getattr(ctx, "RUNNING", {}).get(target) or {}).get("task") or next(
        (row for row in getattr(ctx, "PENDING", ()) if row.get("id") == target), {})
    return bool(_held_relay(_task_drive_for_task(row, target, canonical=ctx.DRIVE_ROOT), target, str(evt["relay_id"])))


def _read_rows(ctx: Any) -> None:
    """A generation's first tick: what the last one left owed. A letter is handed over. A note without one says by its own
    receipt and its target's mailbox whether it landed or was refused; with neither it goes on the new bus, its sending
    time shown. After a Panic nothing is sent again and no turn opens: its sender keeps the letter as mail."""
    from ouroboros import obligations
    from ouroboros.installation_stop import held_input
    from ouroboros.routing_wait import recorded_act_receipt, relay_receipt_scope
    from ouroboros.store import acquisition_budget
    from supervisor.workers import get_event_q

    root, resend = ctx.DRIVE_ROOT, []
    stopped = {"quiet": True} if held_input(root) else {}
    with acquisition_budget(0):
        for token, row in obligations.members(root, obligations.SENT_NOTES).items():
            evt = row.get("event")
            if row.get("letter"):
                _owed(ctx).setdefault(token, {**row, "kept": True, **stopped})
                continue
            if not isinstance(evt, dict):
                continue
            receipt = recorded_act_receipt(root, {**evt, **relay_receipt_scope(evt)})
            status = str(receipt.get("status") or "")
            if status in {"delivered", "read"} or _note_landed(ctx, evt):
                _drop_row(ctx, token)
            elif status or stopped:
                _owed(ctx).setdefault(token, _note_debt(
                    evt, "unknown" if status == "unconfirmed" else "refused",
                    str(receipt.get("reason") or "") or "a Panic stopped the program before it was delivered", **stopped))
            else:
                resend.append({**evt, "late": True})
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
