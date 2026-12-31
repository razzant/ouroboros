"""Owner-facing delivery of worker chat events: text, media, and typing.

One owner for what reaches the owner's chat and for the bound chat id every
other handler routes onto. Final answers are deduplicated twice - an in-memory
deque for the fast path and the durable delivery registry that survives a
restart - because the worker deliberately sends the terminal answer over both
the live queue and the buffered return.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import logging
import pathlib
from collections import deque
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Dict
from ouroboros.utils import error_fields, sanitize_tool_result_for_log, utc_now_iso
from ouroboros.observability import emit_finalization_timing, timed_phase
from ouroboros.store import StoreBusy, StoreError, acquisition_budget, open_store
from ouroboros._usage_wait import ACQUISITION_SLICE_SEC
from ouroboros.owner_stop_receipt import EVENT_FIELD as RETAINED_WORK_FIELD
from ouroboros.terminal_outbox import TERMINAL_MESSAGE_ID, stop_withdrawn
from supervisor import progress_delivery
from supervisor.event_observation import (
    HOST_NARRATION as HOST_NARRATION,  # historical import address for host producers
    activity_room_available,
    carried_activity,
    event_lane,
    main_pass_owns_retry,
    outstanding_answers_task,
    requeue_room_event,
    room_retry_count,
    room_retry_expired,
    withdraw_activity,
)
from supervisor.event_taxonomy import PROGRESS_LANE

log = logging.getLogger(__name__)


from supervisor.log_addressing import bound_project_chat_id as _bound_project_chat_id
from supervisor.message_bus import (
    MessageTransportError, direct_activity_follows_placement, notification_chat_route,
    send_with_budget as _native_send, terminal_project_room,
)
from ouroboros.subagent_messages import delegated_activity_meta, executor_observation_meta, show_requested_executor_route, subagent_message_meta


RETRY_PROGRESS = object()  # consumed by the main drain; not a delivery receipt
_UNNAMED_ROOM_RETRY_LIMIT = 50  # legacy unnamed, non-progress delivery only


def _said(evt: Dict[str, Any]) -> Dict[str, int]:
    """The attempt that wrote a frame's words, as its producer stamped it where it composed them
    (``owner_delivery.stamp_lineage``, ``task_finalization.prepare_terminal_send_event``); a carrier's attempt
    (``task_attempt``, an endpoint, a replay) names none, and a frame without the fact adds none."""
    return {"reply_attempt": evt["reply_attempt"]} if type(evt.get("reply_attempt")) is int else {}


def _answered(evt: Dict[str, Any]) -> Dict[str, int]:
    """The attempt whose answer a frame carries, as its producer stamped it (``agent_task_pipeline``:
    ``source_task_attempt``, a first direct turn's 0 too; its replay keeps it): its row and the owner's frame
    name it (``ChatOutbound.task_attempt``), so another attempt's ending never revises it."""
    attempt = evt.get("task_attempt")
    return {"task_attempt": attempt} if type(attempt) is int and attempt >= 0 else {}


def _beneath_lineage(meta: Any, child: Dict[str, Any]) -> Any:
    """A frame's metadata over its child's lineage (the event's own facts win); unchanged without child lineage."""
    if not child:
        return meta
    merged = dict(child)
    merged.update(meta or {})
    return merged


def _on_consumer(handler):
    """A consumer handler writes under the acquisition slice; the shared writers keep callers' waits."""
    @functools.wraps(handler)
    def run(evt: Dict[str, Any], ctx: Any) -> Any:
        with acquisition_budget(ACQUISITION_SLICE_SEC):
            return handler(evt, ctx)
    return run


def _handle_typing_start(evt: Dict[str, Any], ctx: Any) -> None:
    try:
        task_id = str(evt.get("task_id") or "")
        phase = str(evt.get("phase") or "thinking")
        client_msg_id = ""
        kind = ""
        task_row: Dict[str, Any] = {}
        if task_id:
            # One read of the RUNNING row: it carries both the lineage the
            # project binding is resolved by and the root check the kind stamp
            # needs.
            try:
                running = getattr(ctx, "RUNNING", None)
                meta = running.get(task_id) if isinstance(running, dict) else None
                row = meta.get("task") if isinstance(meta, dict) else None
                if isinstance(row, dict):
                    task_row = row
            except Exception:
                log.debug("RUNNING row read failed for %s", task_id, exc_info=True)
        # Membership, not truthiness: absence skips the indicator, an explicit
        # id — the hidden partition included — is a destination. The binding is
        # resolved AT EMISSION and OUTRANKS the origin chat, because a task
        # bound to a project after admission keeps the chat it was born in on
        # its row (same order as _handle_task_heartbeat and task_done).
        chat_id = notification_chat_route(
            _bound_project_chat_id(
                ctx, task_id, task_row.get("parent_task_id"), task_row.get("root_task_id")
            )
            or None,
            evt.get("chat_id"),
        )
        if task_id:
            try:
                from supervisor.active_activity import get_direct_activity_registry
                # A registry hit identifies a direct/ephemeral turn; queued
                # managed tasks also emit typing_start but are not tracked here,
                # so their frames go out without a kind stamp. The stamp is
                # kept for wire compatibility only: no in-repo client reads a
                # typing frame's kind, and it carries no authority over any
                # client-side set.
                entry = get_direct_activity_registry().get(task_id)
                if entry:
                    client_msg_id = entry.client_message_id
                    kind = entry.kind
            except Exception:
                pass
        if not kind and task_row:
            # A RUNNING queue ROOT is stamped "managed_task" like the /api/state
            # activity census names it (that census lists queue roots). The stamp
            # is kept for wire compatibility only: no in-repo client reads it, and
            # the web header never admits a typing frame into its live-activity
            # set, so an empty kind is not an exemption from anything. The census still
            # does not enumerate children by design — their own task cards do.
            try:
                from ouroboros.task_results import resolve_task_lineage

                lineage = resolve_task_lineage(
                    task_id,
                    metadata=task_row.get("metadata"),
                    root_task_id=task_row.get("root_task_id"),
                    parent_task_id=task_row.get("parent_task_id"),
                    delegation_role=task_row.get("delegation_role"),
                    original_task_id=task_row.get("original_task_id"),
                    timeout_retry_from=task_row.get("timeout_retry_from"),
                )
                if lineage["is_root_task"]:
                    kind = "managed_task"
            except Exception:
                log.debug("managed typing kind resolution failed for %s", task_id, exc_info=True)
        if chat_id is not None:
            ctx.bridge.send_chat_action(
                chat_id,
                "typing",
                activity_id=task_id,
                client_message_id=client_msg_id,
                phase=phase,
                kind=kind,
            )
    except Exception:
        log.debug("Failed to send typing action to chat", exc_info=True)


_DELIVERED_MESSAGE_IDS: deque = deque(maxlen=256)  # (id/token, actual destination facts); text stays in the outbox
# What an emitted answer's record keeps for its recovery (``terminal_outbox.registered_answer``): a Presence root's own
# delivery and its attempt's decided end (``task_finalization.ended_by_event``). This cache keeps the end alone, so a
# remembered duplicate attests its first send's end or none, never its own frame's.
_RECOVERY_FACTS = ("presence_delivery", "ended_by")
_DELIVERY_LOCK = progress_delivery.LOCK
_ACTIVE_DELIVERIES: set = set()  # physical handler ownership, released only after send/receipt returns
_DEFERRED_DELIVERIES: set = set()  # wake hints only; payload authority remains terminal_deliveries.json
_delivery_key = progress_delivery.delivery_key
request_deferred_delivery_replay = progress_delivery.wake_ready
unsaved_deferred_delivery_count = progress_delivery.unsaved_count
retain_taken_terminal_tail = progress_delivery.retain_taken_tail


def _remembered_delivery(event: dict) -> Any:
    did, token = str(event.get("delivery_id") or ""), str(event.get("terminal_projection_token") or "")
    identity = f"{did}:{token}" if token else did
    return next((facts for key, facts in tuple(_DELIVERED_MESSAGE_IDS) if key == identity), None)


def _defer_delivery(ctx: Any, event: dict, *, may_send=None) -> None:
    from ouroboros.dialogue_retry import request_drain
    from supervisor.terminal_delivery import register_pending_delivery

    if event.get("delivery_id") and getattr(ctx, "DRIVE_ROOT", None):
        key = _delivery_key(ctx.DRIVE_ROOT, event)
        with _DELIVERY_LOCK:
            _DEFERRED_DELIVERIES.add(key)
        register_pending_delivery(ctx.DRIVE_ROOT, {**event, "delivery_deferred": True},
                                  **({"may_send": may_send} if may_send is not None else {}))
        request_drain()


def handoff_volatile(root: Any, *, deadline=None, saving=None, wait_sec: float = 0.0) -> int:
    """Normal shutdown only: attempt an outbox handoff without transport; return the unsaved count."""
    return progress_delivery.handoff_volatile(root, _ACTIVE_DELIVERIES, deadline=deadline, saving=saving, wait_sec=wait_sec)


def save_closed_child_endings(root: Any, *, saving) -> None:
    progress_delivery.finish_child_endings(root, _ACTIVE_DELIVERIES, saving=saving)


def _replay_context(root: Any, event_queue: Any = None, *, needs_bus=True) -> SimpleNamespace | None:
    from supervisor import message_bus, queue, workers
    from ouroboros.utils import append_jsonl

    if event_queue is None and needs_bus:
        try:
            event_queue = workers.get_event_q(create=False)
        except RuntimeError:  # a lost, unattached or closing bus gives no membership witness
            return None  # all exact debt stays in place
    return SimpleNamespace(DRIVE_ROOT=pathlib.Path(root), RUNNING=queue.RUNNING, EVENT_Q=event_queue,
                           send_with_budget=message_bus.send_with_budget, append_jsonl=append_jsonl)


def replay_deferred_deliveries(root: Any, rows: list, *, event_queue: Any = None, may_send=None) -> list:
    """The existing duty continues the same send handler, never a control-lane wait."""
    ctx = _replay_context(root, event_queue, needs_bus=bool(rows) or progress_delivery.has_held())
    if ctx is None:
        return []
    return progress_delivery.replay(
        ctx, rows, hints=_DEFERRED_DELIVERIES, active=_ACTIVE_DELIVERIES, remembered=_remembered_delivery, may_send=may_send,
        send=lambda row: _handle_send_message({**row, "type": "send_message", "_delivery_replay": True}, ctx, may_send=may_send),
        resume=lambda fence: _handle_send_message(fence.probe, ctx, _fence=fence, may_send=may_send),
        settle=lambda event: _handoff_delivered_review(ctx, str(event.get("task_id") or ""), event["delivery_id"]))


def held_delivery_pass(root: Any, *, may_send=None):
    """Resume newly ready fences between writes; the ordinary sweep still owns retry and receipts."""
    considered = set()

    def run() -> None:
        # Each fence gets one look; an ancestor's answer held behind a child ending published here gets its look next.
        while progress_delivery.has_held() and (ready := progress_delivery.take_ready_fences(root, considered)):
            if (ctx := _replay_context(root)) is None:
                return
            for fence in ready:
                _handle_send_message(fence.probe, ctx, _fence=fence, may_send=may_send)
            if not any(fence.closed and fence.child is not None for fence in ready):
                return
            progress_delivery.finish_child_endings(root, _ACTIVE_DELIVERIES, may_send=may_send)

    return run


def _register_delivered(ctx: Any, delivery_id: str, emitted: "Dict[str, Any] | None" = None, *, task_id: str = '',
                        companions=(), may_send=None) -> bool:
    """Atomically mark one id delivered and clear its pending-outbox row.

    ``emitted`` is what THIS handler just sent (exact text, routed chat, task):
    a terminal answer's receipt of its bytes, never inferred elsewhere.
    """
    if not getattr(ctx, "DRIVE_ROOT", None):
        return True  # rootless transports retain their historical send-only contract
    try:
        from supervisor.terminal_delivery import register_delivery, record_cancel_receipt_delivery, register_pending_delivery

        guard = {"may_send": may_send} if may_send is not None else {}
        for row in companions:  # the parent was sent; don't drop the only durable copy of its bundled facts
            if row.get("delivery_id") and not register_pending_delivery(ctx.DRIVE_ROOT, row, **guard):
                return False
        _relay_room_result(ctx.DRIVE_ROOT, delivery_id, emitted)
        if emitted and emitted.get("system_type") == "cancel_receipt":
            record_cancel_receipt_delivery(ctx.DRIVE_ROOT, str(emitted.get("task_id") or ""),
                                           delivery_id, emitted["chat_id"], strict=True)
        register_delivery(ctx.DRIVE_ROOT, delivery_id, emitted=emitted, strict=True, **guard)
        key = _delivery_key(ctx.DRIVE_ROOT, {"delivery_id": delivery_id})
        with _DELIVERY_LOCK:
            _DEFERRED_DELIVERIES.discard(key)
        progress_delivery.forget(key, emitted or {})
        if may_send is None or may_send():
            _handoff_delivered_review(ctx, task_id or str((emitted or {}).get('task_id') or ''), delivery_id)
        return True
    except Exception:
        log.debug("durable delivery registration failed", exc_info=True)
        return False


def _relay_room_result(root: Any, delivery_id: str, emitted: "Dict[str, Any] | None") -> None:
    """A delivered terminal answer is context for the room's other live direct turns.

    Run before acknowledging delivery: a refused mailbox write keeps the sent
    outbox row owed, so replay retries this handoff without sending chat twice.
    """
    from ouroboros.owner_mailbox import mailbox_drain_ended, mailbox_holds, write_task_message
    from supervisor.active_activity import get_direct_activity_registry
    from supervisor.workers import direct_chat_turn

    match = TERMINAL_MESSAGE_ID.fullmatch(delivery_id)
    if not emitted or emitted.get("is_progress") or match is None:
        return
    source = str(emitted.get("task_id") or "")
    if match.group("task") != source or not emitted.get("text"):
        return
    chat_id, root = int(emitted["chat_id"]), pathlib.Path(root)
    for activity in get_direct_activity_registry().actors():
        recipient = activity.activity_id
        if activity.chat_id != chat_id or recipient == source:
            continue
        # The actor closes message admission under this same lock. Recheck its
        # identity and room there so a completed/reused actor receives nothing.
        lock = getattr(activity.actor, "_owner_message_admission_lock", None)
        with lock if lock is not None else contextlib.nullcontext():
            turn = direct_chat_turn(recipient)
            if turn is None or turn["chat_id"] != chat_id or mailbox_drain_ended(root, recipient):
                continue
            msg_id = f"room-result:{delivery_id}:{recipient}"
            if mailbox_holds(root, recipient, msg_id):
                continue
            # Every terminal family rides (final, cancel, cascade): a turn waiting on a stopped task
            # must learn that too, so the label names the ending, not a "final result".
            if not write_task_message(root, f"Task {source} in this room has ended; its terminal message:\n{emitted['text']}",
                                      recipient, source_task_id=source, provenance="system", msg_id=msg_id):
                raise RuntimeError(f"Result mailbox delivery deferred for {recipient}")


def _handoff_delivered_review(ctx: Any, task_id: str, delivery_id: str) -> None:
    """After a delivery is registered (a real send, or a copy suppressed as already delivered):
    settle-on-ack — the Done card held behind this very debt follows the answer now (owner
    Fork 2). ``prepare=False``: readiness is task_done's to mint, so an ack that lands before
    the row is terminal settles nothing and task_done settles it."""
    if not task_id:
        return
    try:
        from ouroboros.terminal_projection import settle_terminal_projection

        settle_terminal_projection(ctx.DRIVE_ROOT, task_id, event_queue=getattr(ctx, "EVENT_Q", None), prepare=False)
    except Exception:
        log.debug("terminal projection settlement after delivery deferred", exc_info=True)


def _handle_send_message(evt: Dict[str, Any], ctx: Any, *, progress_writer=None, first_put=None,
                         progress_lineage=progress_delivery.UNSTAMPED, _fence=None, may_send=None) -> Any:
    """Own this physical send until it returns; contention leaves the exact outbox debt."""
    key = _delivery_key(getattr(ctx, "DRIVE_ROOT", None), evt) if evt.get("delivery_id") else ("", "")
    claimed = bool(key[1] and key[0])
    if may_send is not None and not may_send() and not (evt.get("emitted") or _remembered_delivery(evt)
                                                        or (_fence and (_fence.envelope or {}).get("emitted"))):
        return False
    if claimed:
        with _DELIVERY_LOCK:
            if key in _ACTIVE_DELIVERIES:
                return False
            _ACTIVE_DELIVERIES.add(key)
    try:
        first_fence = None
        buffered = _fence is None
        if buffered and claimed and progress_delivery.has_held():
            _fence = progress_delivery.buffered_offer(key, evt)
        if _fence is not None:
            if not buffered:
                from supervisor.event_observation import delivery_outstanding

                if delivery_outstanding(ctx.EVENT_Q, key[1]) is not False:
                    return False
            with acquisition_budget(ACQUISITION_SLICE_SEC):
                prepared = progress_delivery.prepare(key, _fence, _remembered_delivery, may_send=may_send)
            if prepared is None:
                return False
            ready, first = prepared
            if buffered and (not first or any(ready.get(name) != evt.get(name)
                                for name in ("task_id", "task_attempt", "chat_id", "text"))):
                return False  # the queued copy offers the same original, not the outbox's replay or another attempt
            if buffered and "_finalization_timing" in evt:  # the outbox row keeps no live clock; this copy does
                ready = {**ready, "_finalization_timing": evt["_finalization_timing"]}
            evt = ready
            if first:
                first_fence = _fence
                evt.pop("_delivery_replay", None)
        carried = bool(not key[1] and carried_activity(evt))
        meta = evt.get("progress_meta") if isinstance(evt.get("progress_meta"), dict) else {}
        best_effort = evt.get("is_progress") is True and not (key[1] or evt.get("require_write"))
        # The slot comes only from the foreground bus. A direct carrier is an address fact, not a write requirement.
        if not best_effort or outstanding_answers_task(evt) or any(
            evt.get(key) for key in ("delivery_deferred", "_delivery_replay", "terminal_projection_token", "terminal_origin",
                                     "terminal_host_notice", "terminal_record", "terminal_custody_notice", RETAINED_WORK_FIELD)
        ) or meta.get("terminal_receipt") or meta.get("delivery_id"):
            progress_writer = None
        room_available = not best_effort or activity_room_available(ctx, evt, carried=carried)
        with acquisition_budget(0 if best_effort else ACQUISITION_SLICE_SEC):
            outcome = _send_message(evt, ctx, carried=carried, room_available=room_available,
                                    progress_writer=progress_writer, first_put=first_put, delivery_key=key,
                                    progress_lineage=progress_lineage, fenced=_fence is not None,
                                    first_fence=first_fence, may_send=may_send)
            return RETRY_PROGRESS if outcome is RETRY_PROGRESS else outcome is not False
    finally:
        if claimed:
            with _DELIVERY_LOCK:
                _ACTIVE_DELIVERIES.discard(key)


def bundled_rows(evt: Dict[str, Any]) -> tuple:
    """The answer without the facts it carries, and those facts as their own typed card rows.

    Issue #1006: open delegated execution is a typed row OF the task's card, so it is split off
    before the host notice and never carries the answer's phase: a custody row concludes or
    relabels nothing. Wrap up's receipt (#1564) is a second such row under the Stop's own identity,
    so whichever terminal message carries it, it lands once. The outbox owes these same rows for a
    notice a Stop receipt replaced before any handler split it (``supervisor.terminal_supersession``).
    """
    answer = dict(evt)
    custody = str(answer.pop("terminal_custody_notice", "") or "")
    retained = answer.pop(RETAINED_WORK_FIELD, None)
    retained = retained if isinstance(retained, dict) and retained.get("text") else {}
    meta = evt.get("progress_meta") if isinstance(evt.get("progress_meta"), dict) else {}
    # Derived from the ANSWER's id, so a re-split never grows a suffix. An
    # answer that reaches this seam unregistered gets the same canonical
    # identity its owed registration would mint; with no task to key it,
    # the custody text stays on the joined host notice rather than
    # minting a task-independent id the delivered registry would then
    # suppress for every later task.
    base_id = str(evt.get("delivery_id") or "")
    if not base_id and str(evt.get("task_id") or ""):
        from supervisor.terminal_delivery import delivery_id_for

        base_id = delivery_id_for(str(evt.get("task_id")), str(evt.get("text") or ""))

    def _row(text: str, row_id: str, **marks: Any) -> Dict[str, Any]:
        row = {**answer, "text": text, "log_text": text, "role": "system", "system_type": "custody_notice"}
        if row_id:
            row.update(delivery_id=row_id, progress_meta={
                # The file receipt, phase and host notice belong to the answer.
                **{key: value for key, value in meta.items()
                   if key not in ("attachment_access", "task_phase", "task_terminal_status", "notice")},
                "card_row": "timeline", "card_row_id": row_id, **marks})
            row["progress_meta"].pop("answers_owner_rows", None)  # these System words are not the parent's answer
        elif isinstance(row.get("progress_meta"), dict) and "attachment_access" in row["progress_meta"]:
            # A keyless row keeps its other metadata, without the answer's file receipt.
            row["progress_meta"] = {key: value for key, value in meta.items() if key != "attachment_access"}
        for key in ("terminal_host_notice", "terminal_origin", "_finalization_timing", "child_completion",
                    "terminal_projection_token", "_delivery_replay", "emitted", "registered_at", "replay_attempts",
                    "dispatch_attempts", "last_replay_at", "delivery_deferred", "transport_failed", "notice_owed_at"):
            row.pop(key, None)
        return row

    if not base_id:
        # Nothing to key the custody row by: the fact still reaches the
        # chat as its OWN typed row instead of riding a host-notice
        # field no consumer reads, and it mints no task-independent
        # delivery id the delivered registry would suppress for every
        # later task.
        answer.pop("terminal_host_notice", None)
    rows = [_row(custody, base_id and base_id + ":custody_notice")] if custody else []
    if retained:
        # Typed as a terminal receipt: a transport that leaves card rows to
        # its progress toggle still sends this one (Telegram).
        words = str(retained["text"])
        row_id = str(retained.get("id") or "") or (base_id and base_id + ":retained_work")
        notice = retained.get("notice")
        rows.append(_row(words, row_id, terminal_receipt="retained_work", notice=notice) if isinstance(notice, dict)
                    else _row(words, row_id, terminal_receipt="retained_work"))
    return answer, rows


def _companions(evt: dict) -> list:
    return bundled_rows(evt)[1] if evt.get("terminal_custody_notice") or evt.get(RETAINED_WORK_FIELD) else []


def _retry_busy_progress(evt: Dict[str, Any], ctx: Any) -> Any:
    """Only a proven pre-send refusal of ordinary progress may keep its original sequence."""
    meta = evt.get("progress_meta")
    if (event_lane(evt) != PROGRESS_LANE or outstanding_answers_task(evt)
            or (isinstance(meta, dict) and "delegated_activity" in meta)):
        return None  # existing receipt/coverage paths own these frames
    if not room_retry_expired(evt):
        if main_pass_owns_retry.get():
            return RETRY_PROGRESS
        requeue_room_event(ctx, evt, progress=True)
    else:
        _log_error(ctx, "progress_room_retry_exhausted", task_id=str(evt.get("task_id") or ""),
                   retries=room_retry_count(evt))
    return False


def _terminal_send_allowed(ctx, key, event, pending, *, fenced, first_fence, lineage, may_send,
                           routed_chat=None) -> bool:
    """After routing, before an effect: completion withdraws a provisional Stop; a delivered Stop replaces its notice."""
    try:
        if stop_withdrawn(key[0], event):
            progress_delivery.forget(key, event)
            return False
        if fenced or event.get("terminal_origin") == "host_notice":
            from supervisor.terminal_supersession import live_notice_superseded

            born = pending.get("notice_owed_at") or (first_fence.probe["ts"] if first_fence else
                                                     pending.get("registered_at") or event.get("ts"))
            if live_notice_superseded(key[0], event, born_at=born, routed_chat=routed_chat):
                if not fenced and not pending:  # preserve an unregistered bundle for its locked disposition
                    progress_delivery.hold(key, event, pending, lineage, root=ctx.DRIVE_ROOT, force=True)
                return False
    except (StoreError, ValueError, OSError):  # OSError: the registry of deliveries was not read
        if not fenced:
            # A fresh, even insured Stop has not entered the sender. Don't age it as a lost replay.
            if progress_delivery.is_first_original(event, pending):
                progress_delivery.hold(key, event, pending, lineage, root=ctx.DRIVE_ROOT, force=True)
            else:
                _defer_delivery(ctx, event, may_send=may_send)
        return False
    return True


def _failed_named_send(ctx, key, evt, pending, first, *, exc, sending, send_returned, lineage, may_send) -> bool:
    """True only for a registered transport refusal after required history: its split companions may now follow."""
    if not key[0]:
        return False
    unsent = not send_returned and progress_delivery.refused_before_effect(
        exc, sending=sending, is_progress=bool(evt.get("is_progress")))
    transport_failed = not send_returned and isinstance(exc, MessageTransportError)
    insured = bool(pending) and (pending.get("terminal_projection_token") or "") == (evt.get("terminal_projection_token") or "")
    original = first is not None or progress_delivery.is_first_original(evt, pending if insured else {})
    if original:
        if unsent:
            if first is not None:
                progress_delivery.restore_first(first)
            else:
                progress_delivery.hold(key, evt, pending, lineage, root=ctx.DRIVE_ROOT, force=True)
        elif insured and transport_failed:
            progress_delivery.note_transport_failure(key, evt, pending, lineage, may_send=may_send)
            return True
        elif _remembered_delivery(evt) is None:
            progress_delivery.close_unconfirmed(key, evt)
            _log_error(ctx, "terminal_delivery_volatile_unconfirmed", delivery_id=key[1], error_type=type(exc).__name__)
            if may_send is None or may_send():
                _handoff_delivered_review(ctx, str(evt.get("task_id") or ""), key[1])
        return False
    _defer_delivery(ctx, {**evt, **({"transport_failed": True} if transport_failed else {})}, may_send=may_send)
    return insured and transport_failed


def _send_message(evt: Dict[str, Any], ctx: Any, *, carried: bool = False, room_available: bool = True,
                  progress_writer=None, first_put=None, delivery_key=("", ""), fenced=False, first_fence=None,
                  progress_lineage=progress_delivery.UNSTAMPED, may_send=None) -> Any:
    sending = send_returned = False  # an activity failure past the send seam's entry is unconfirmed
    pending: Dict[str, Any] = {}
    companions = _companions(evt)
    guard = {"may_send": may_send} if may_send is not None else {}
    receipt_options = {**guard, **({"companions": companions} if companions else {})}

    def publish_companions():
        for row in companions:
            _handle_send_message(row, ctx, progress_lineage=progress_lineage, **guard)

    try:
        if companions and not delivery_key[1]:  # legacy unnamed sends have no outbox claim to hold
            from supervisor.terminal_delivery import register_pending_delivery

            answer, rows = bundled_rows(evt)
            # Owe the rows before the answer send clears its bundled outbox row.
            for row in rows:
                if row.get("delivery_id"):
                    register_pending_delivery(ctx.DRIVE_ROOT, row)
            _handle_send_message(answer, ctx, progress_lineage=progress_lineage, **guard)
            publish_companions()
            return
        delivery_id = str(evt.get("delivery_id") or "")
        if delivery_id and getattr(ctx, "DRIVE_ROOT", None):
            from supervisor.terminal_delivery import pending_deliveries

            pending = next((row for row in pending_deliveries(ctx.DRIVE_ROOT)
                            if row["delivery_id"] == delivery_id), {})
            if not evt.get("ts"):
                evt["ts"] = pending.get("ts") or utc_now_iso()
            emitted = evt.get("emitted") or pending.get("emitted")
            if (isinstance(emitted, dict)
                    and emitted.get("terminal_projection_token", "") == str(evt.get("terminal_projection_token") or "")):
                if not pending.get("emitted"):
                    emitted = progress_delivery.preserve_receipt(delivery_key, evt, emitted, may_send=may_send)
                if not _register_delivered(ctx, delivery_id, emitted=emitted, **receipt_options):
                    return False
                publish_companions()
                return True
            # A direct call names no claim key; its spent first send is still read under this drive root.
            known = delivery_key if delivery_key[0] else _delivery_key(ctx.DRIVE_ROOT, evt)
            if progress_delivery.first_send_unconfirmed(known, evt, durable=not pending):
                return False
            if evt.get("_delivery_replay") and not pending and not evt.get("terminal_projection_token"):
                return False if fenced else None  # a withdrawn/exhausted stale copy cannot recreate debt
            if first_fence is not None and pending and (not progress_delivery.is_first_original(evt, pending)
                    or str(pending.get("terminal_projection_token") or "") != str(evt.get("terminal_projection_token") or "")):
                return False  # insurance for the same first send is fine; a newer publication or attempt is not
        match = TERMINAL_MESSAGE_ID.fullmatch(delivery_id) if delivery_id and not evt.get("is_progress") else None
        terminal = match is not None and match["task"] == str(evt.get("task_id") or "")
        if terminal:
            # The task's own answer (or Stop/cascade receipt) is handed off BEFORE this send
            # and before the worker's slow result store: post-answer work stays alive but no
            # longer prepares a reply (DESIGN §9, Telegram typing). A copy suppressed below
            # was handed off by its first copy.
            from supervisor.active_activity import mark_reply_handed_off

            mark_reply_handed_off(match["task"], getattr(ctx, "RUNNING", None))
        publication_token = str(evt.get("terminal_projection_token") or "")
        if publication_token:
            from ouroboros.terminal_projection import main_delivery_current
            if not main_delivery_current(ctx.DRIVE_ROOT, str(evt.get("task_id") or ""), publication_token):
                return
        remembered = _remembered_delivery(evt)
        if delivery_id and remembered is not None:
            log.debug("send_message suppressed as duplicate (delivery_id=%s)", delivery_id)
            # This copy is suppressed because the FIRST one was sent, so record
            # that durably: it also clears any pending-outbox row, which would
            # otherwise be replayed (and suppressed again) until it gave up.
            emitted = {**{key: value for key, value in evt.items() if key != "ended_by"}, **remembered,
                       "resolved_chat_id": remembered.get("resolved_chat_id")}
            sent_hash = emitted.pop("text_sha256", None)
            if sent_hash is None:
                emitted.pop("task_attempt", None)  # a cache entry without byte evidence proves no attempt
            elif hashlib.sha256(str(emitted.get("text") or "").encode("utf-8")).hexdigest() != sent_hash:
                original = pending.get("text")
                if not isinstance(original, str) or hashlib.sha256(original.encode("utf-8")).hexdigest() != sent_hash:
                    _defer_delivery(ctx, evt)  # do not resend or attest different bytes
                    return False
                emitted["text"] = original
            if not _register_delivered(ctx, delivery_id, emitted=emitted, task_id=str(evt.get('task_id') or ''), **receipt_options):
                progress_delivery.preserve_receipt(delivery_key, evt, emitted, may_send=may_send)
                return False
            publish_companions()
            return
        if delivery_id:
            try:
                from supervisor.terminal_delivery import already_delivered
                from supervisor.terminal_supersession import superseded_by

                if already_delivered(ctx.DRIVE_ROOT, delivery_id, task_id=str(evt.get("task_id") or ""),
                                     publication_token=publication_token or None):
                    log.debug(
                        "send_message suppressed as durably delivered (delivery_id=%s)",
                        delivery_id,
                    )
                    _register_delivered(ctx, delivery_id, task_id=str(evt.get('task_id') or ''), **guard)
                    return
                # A buffered original of a host notice a delivered Stop receipt replaced (no longer owed)
                # keeps its outbox bytes and is not sent; this process's own send of it was recorded above.
                if not pending and not publication_token and superseded_by(ctx.DRIVE_ROOT, delivery_id):
                    log.debug("send_message suppressed as superseded (delivery_id=%s)", delivery_id)
                    return
            except Exception:
                # Fail open toward delivery — never lose an answer to a dedupe read.
                log.debug("durable delivery dedupe read failed", exc_info=True)
        if delivery_key[0] and not fenced and progress_delivery.hold(
                delivery_key, evt, pending, progress_lineage, root=ctx.DRIVE_ROOT):
            return False
        if pending.get("transport_failed") and not (evt.get("_delivery_replay") or publication_token):
            return False  # an original's buffered duplicate cannot bypass the ordinary retry clock
        log_text = evt.get("log_text")
        fmt = str(evt.get("format") or "")
        is_progress = bool(evt.get("is_progress"))
        raw_ts = evt.get("ts")
        if not raw_ts and progress_writer is not None and first_put is not None:
            raw_ts = datetime.fromtimestamp(first_put, tz=timezone.utc).isoformat()
        task_id = str(evt.get("task_id") or "")
        from supervisor.events_worker_reports import message_sender_facts

        task_row, progress_meta = message_sender_facts(evt, getattr(ctx, "RUNNING", None))
        if not room_available:
            if progress_writer is not None:
                progress_writer.withheld_room()
            return False  # No send; any span claim was withdrawn. The emitter's silence clock still advances.
        result = {}
        if task_id and not is_progress and not task_row and not subagent_message_meta(progress_meta, task_id=task_id):
            try:
                from ouroboros.task_status import load_effective_task_result

                result = load_effective_task_result(ctx.DRIVE_ROOT, task_id, materialize_artifacts=False)
                progress_meta = _beneath_lineage(progress_meta, subagent_message_meta(result, task_id=task_id))
            except Exception:
                log.debug("final lineage recovery failed for %s", task_id, exc_info=True)
        if (evt.get("system_type") == "project_completion_summary"
                and not isinstance((progress_meta or {}).get("completion_notice"), dict)):
            from ouroboros.terminal_projection import completion_event_view

            if not result:
                from ouroboros.task_results import load_task_result

                try:
                    result = load_task_result(ctx.DRIVE_ROOT, task_id, strict=True) or {}
                except Exception:
                    log.debug("legacy completion metadata unavailable for %s; keeping retained text", task_id, exc_info=True)
                    result = {}
            progress_meta = completion_event_view(ctx.DRIVE_ROOT, {**evt, "progress_meta": progress_meta or {}}, result).get("progress_meta")
        if evt.get("system_type") == "project_completion_summary" and progress_meta and not progress_meta.get("project_row_address"):
            # A copy that did not name its answer's row (queued before, or unknown when published) names it as a history
            # read does (``copied_answer_row``), so its door opens that answer at once; the event's own bytes stay.
            from ouroboros.project_completion_facts import copied_answer_row

            if named := copied_answer_row(ctx.DRIVE_ROOT, {**progress_meta, "system_type": "project_completion_summary", "task_id": task_id}):
                progress_meta = dict(progress_meta)
                progress_meta["project_row_address"] = named["project_row_address"]
        if progress_meta and "executor_observation" in progress_meta:
            progress_meta = dict(progress_meta)
            observation = executor_observation_meta(
                progress_meta.pop("executor_observation"), task_id=task_id,
                task_attempt=task_row.get("_attempt"),
            )
            if observation:
                progress_meta["executor_observation"] = observation
        if progress_meta and "delegated_activity" in progress_meta:
            progress_meta = dict(progress_meta)
            activity = delegated_activity_meta(progress_meta.pop("delegated_activity"), task_id=task_id)
            if activity:
                progress_meta["delegated_activity"] = activity
        if progress_meta and "requested_executor_route" in progress_meta:
            progress_meta = dict(progress_meta)
            show_requested_executor_route(progress_meta)
        meta = progress_meta or {}
        sender_routes = carried or direct_activity_follows_placement(evt.get("chat_id"), meta, is_progress)
        system_type = str(evt.get("system_type") or "")
        from ouroboros.agent_task_pipeline import LOCAL_FINAL_ADDRESS
        from ouroboros.project_dialogue import ROOM_FIXED_ROW_TYPES

        bound_chat = None if terminal else 0
        if not terminal and not sender_routes:
            lineage = (task_id, meta.get("parent_task_id") or evt.get("parent_task_id"),
                       meta.get("root_task_id") or evt.get("root_task_id"))
            if (progress_writer is not None and task_id and meta.get("_is_direct_chat") is True
                    and system_type not in ROOM_FIXED_ROW_TYPES):
                # The direct sender trusts this room. Freeze the same tree route, but never commit a fallback
                # merely because its binding could not be read. Activity that routes at the sender still does so.
                from ouroboros.projects_registry import project_chat_for_task_tree

                try:
                    bound_chat = project_chat_for_task_tree(ctx.DRIVE_ROOT, *lineage, strict=True)
                except (StoreError, ValueError) as exc:
                    if isinstance(exc, StoreBusy):
                        return _retry_busy_progress(evt, ctx)
                    progress_writer.withheld_room()
                    return False
            else:
                bound_chat = _bound_project_chat_id(ctx, *lineage)
        fixed = system_type in ROOM_FIXED_ROW_TYPES
        movable = terminal and not fixed and bool(getattr(ctx, "DRIVE_ROOT", None))
        chat_id = evt.get("chat_id") if movable else (None if fixed else bound_chat) or int(evt["chat_id"])
        local_only = evt.get("local_only") is True or (
            not is_progress and (evt.get("address") or pending.get("address")) == LOCAL_FINAL_ADDRESS)
        if delivery_id:
            progress_meta = dict(progress_meta or {})
            progress_meta["delivery_id"] = delivery_id
            if evt.get("terminal_origin") == "model_final" and progress_meta.get("delegation_role") == "subagent":
                progress_meta["terminal_origin"] = "model_final"  # a child's own report: its ending's notice names this row
        if may_send is not None and not may_send():
            return False
        if movable or delivery_key[0]:
            def resolve_terminal() -> tuple[int, dict] | None:
                nonlocal chat_id, bound_chat
                card = {}
                if movable:
                    bound, card = terminal_project_room(ctx.DRIVE_ROOT, evt, meta)
                    bound_chat = bound or None  # no Project is distinct from a send to hidden chat 0
                    chat_id = bound or int(evt["chat_id"])
                if not delivery_key[0] or _terminal_send_allowed(
                        ctx, delivery_key, evt, pending, fenced=fenced, first_fence=first_fence,
                        lineage=progress_lineage, may_send=may_send, routed_chat=chat_id):
                    return chat_id, card
                chat_id = None  # a legacy adapter returning None cannot acknowledge this refusal
                return None

            # A legacy adapter sends to its argument. If it delegates to the bus, the bus chooses afresh.
            if (not movable or ctx.send_with_budget is not _native_send) and resolve_terminal() is None:
                return False
        with timed_phase("sender", timing=evt.get("_finalization_timing") or {}):
            if may_send is not None and not may_send():
                return False
            if first_fence is not None:
                progress_delivery.enter_first(first_fence)
            sending = True
            send_facts = ctx.send_with_budget(
                chat_id,
                str(evt.get("text") or ""),
                log_text=(str(log_text) if isinstance(log_text, str) else None),
                fmt=fmt,
                is_progress=is_progress,
                task_id=task_id,
                progress_meta=progress_meta,
                ts=(str(raw_ts) if raw_ts else None),
                # S3 (Q4): a typed system receipt keeps its role/type end to end.
                role=str(evt.get("role") or ""),
                system_type=system_type,
                **({"local_only": True} if local_only else {}),
                **({} if is_progress else {**_said(evt), **_answered(evt)}),
                **({"require_write": True} if delivery_id or evt.get("require_write") else {}),
                **({"offer_progress": progress_writer.offer,
                    "withdraw_progress": lambda: withdraw_activity(ctx, evt),
                    "progress_lineage": _offered_lineage(evt, progress_lineage)} if progress_writer is not None else {}),
                **({"replay_delivery_id": delivery_id}
                   if delivery_id and evt.get("_delivery_replay") and not publication_token else {}),
                **({"resolve_terminal": resolve_terminal} if movable else {}), **guard,
            )
            send_returned = True
            if send_facts is False or chat_id is None:
                if first_fence is not None and (may_send is not None or chat_id is None):
                    progress_delivery.restore_first(first_fence)  # generation or Stop check proved no transport
                return False  # replay was no longer owed/allowed; no send or receipt
            if isinstance(send_facts, dict) and send_facts.get("withheld") == "task_room_unreadable":
                if first_fence is not None:
                    progress_delivery.restore_first(first_fence)  # the sender reports refusal before storing or sending
                if carried:
                    withdraw_activity(ctx, evt)
                elif send_facts.get("room_busy") is True:
                    return _retry_busy_progress(evt, ctx)
                if progress_writer is not None:
                    progress_writer.withheld_room()
                return False
        if delivery_id and not _acknowledge_send(ctx, evt, chat_id, bound_chat, send_facts, delivery_key, **receipt_options):
            return False
        emit_finalization_timing(evt, getattr(ctx, "DRIVE_ROOT", None))
        publish_companions()  # only after the answer has returned or its receipt was repaired
    except Exception as e:
        if carried and room_available and (not sending or progress_writer is not None) and not isinstance(e, MessageTransportError):
            withdraw_activity(ctx, evt)
        elif (isinstance(e, StoreBusy) and getattr(e, "before_room_send", False) is True
              and not (evt.get("is_progress") or evt.get("delivery_id"))
              and room_retry_count(evt) < _UNNAMED_ROOM_RETRY_LIMIT and requeue_room_event(ctx, evt)):
            return False  # unnamed chat rows retain their legacy put; arbitrary StoreBusy proves no outcome
        if _failed_named_send(ctx, delivery_key, evt, pending, first_fence, exc=e, sending=sending,
                             send_returned=send_returned, lineage=progress_lineage, may_send=may_send) and companions:
            # Required history preceded the transport refusal; independent custody may still speak.
            from supervisor.terminal_delivery import register_pending_delivery

            for row in companions:
                if row.get("delivery_id"):
                    register_pending_delivery(ctx.DRIVE_ROOT, row, **guard)
            publish_companions()
        ctx.append_jsonl(
            ctx.DRIVE_ROOT / "logs" / "supervisor.jsonl",
            {
                "ts": utc_now_iso(),
                "type": "send_message_event_error", **error_fields(e),
            },
        )
        return False

def _acknowledge_send(ctx, evt, chat_id, bound_chat, send_facts, key, *, companions=(), may_send=None) -> bool:
    """Retain the physical-send fact before slower capture or acknowledgement."""
    # The send seam owns the final address. Never read a binding again after transport.
    # A legacy adapter returns None and keeps the passed address.
    resolved_chat = None
    if isinstance(send_facts, dict):
        if type(send_facts.get("chat_id")) is int:
            resolved_chat = send_facts.get("resolved_chat_id")
        chat_id = int(send_facts["chat_id"])
    did = str(evt["delivery_id"])
    token = str(evt.get("terminal_projection_token") or "")
    intended = chat_id if evt.get("chat_id") in (None, "") else int(evt["chat_id"])
    emitted = {
        "text": str(evt.get("text") or ""), "chat_id": chat_id, "task_id": str(evt.get("task_id") or ""),
        "format": str(evt.get("format") or ""), "is_progress": bool(evt.get("is_progress")),
        "sent_at": utc_now_iso(), "role": str(evt.get("role") or ""), "system_type": str(evt.get("system_type") or ""),
        "terminal_origin": str(evt.get("terminal_origin") or ""),
        "task_attempt": evt.get("task_attempt"),  # its producer's attempt, never a current RUNNING row
        "resolved_chat_id": resolved_chat, "terminal_projection_token": token,
        "routing": {"basis": "terminal_sender_bound_project", "intended_chat_id": intended,
                    "routed_chat_id": chat_id} if bound_chat == chat_id or chat_id != intended else None,
    }
    emitted.update({key: evt[key] for key in _RECOVERY_FACTS if isinstance(evt.get(key), dict)})
    if isinstance(evt.get("terminal_record"), str):  # the host notice's recovery record
        emitted["terminal_record"] = evt["terminal_record"]
    cached = {k: v for k, v in emitted.items() if k not in ("text", "terminal_record", "presence_delivery")}
    if emitted["terminal_origin"] == "model_final" or "ended_by" in emitted:
        cached["text_sha256"] = hashlib.sha256(emitted["text"].encode("utf-8")).hexdigest()
    _DELIVERED_MESSAGE_IDS.append((f"{did}:{token}" if token else did, cached))
    emitted = progress_delivery.preserve_receipt(key, evt, emitted, may_send=may_send)
    return _register_delivered(ctx, did, emitted=emitted, companions=companions, may_send=may_send)


def _offered_lineage(evt, stamped):
    if stamped is progress_delivery.UNSTAMPED:
        from supervisor.event_observation import progress_lineage

        return progress_lineage(evt)
    return stamped


def _delivery_chat_id(evt: Dict[str, Any], ctx: Any) -> "int | None":
    """The bound delivery chat for a media/links/quiz frame (upstream unification):
    post-hoc bound media stays in the project panel even when the task retained
    its original chat id; chat 0 is a real hidden session (same contract across
    photo/video/file/links)."""
    bound_chat = _bound_project_chat_id(
        ctx, evt.get("task_id"), evt.get("parent_task_id"), evt.get("root_task_id")
    )
    raw_chat_id = evt.get("chat_id")
    if not bound_chat and (raw_chat_id is None or raw_chat_id == ""):
        return None
    return bound_chat or int(raw_chat_id)


def _log_error(ctx: Any, event_type: str, **fields: Any) -> None:
    if fields.get("error"):  # raised here or answered by a transport, its text may quote a key
        fields["error"] = sanitize_tool_result_for_log(str(fields["error"]))
    ctx.append_jsonl(
        ctx.DRIVE_ROOT / "logs" / "supervisor.jsonl",
        {"ts": utc_now_iso(), "type": event_type, **fields},
    )


@_on_consumer
def _handle_send_photo(evt: Dict[str, Any], ctx: Any) -> None:
    """Send a photo to the owner's chat."""
    import base64 as b64mod
    try:
        # Binding precedence matches text delivery: post-hoc bound media stays
        # in the project panel even when the task retained its original chat id.
        # chat 0 is a real hidden session (same contract as video/file/links).
        chat_id = _delivery_chat_id(evt, ctx)
        image_b64 = str(evt.get("image_base64") or "")
        caption = str(evt.get("caption") or "")
        mime = str(evt.get("mime") or "image/png")
        if chat_id is None or not image_b64:
            return
        photo_bytes = b64mod.b64decode(image_b64)
        ok, err = ctx.bridge.send_photo(
            chat_id, photo_bytes, caption=caption, mime=mime,
            task_id=str(evt.get("task_id") or ""), **_said(evt),
        )
        if not ok:
            _log_error(ctx, "send_photo_error", chat_id=chat_id, error=err)
    except Exception as e:
        _log_error(ctx, "send_photo_event_error", error=repr(e))


@_on_consumer
def _handle_send_video(evt: Dict[str, Any], ctx: Any) -> None:
    """Send a video to the owner's chat."""
    import base64 as b64mod
    try:
        chat_id = _delivery_chat_id(evt, ctx)
        video_b64 = str(evt.get("video_base64") or "")
        caption = str(evt.get("caption") or "")
        mime = str(evt.get("mime") or "video/mp4")
        if chat_id is None or not video_b64:
            return
        video_bytes = b64mod.b64decode(video_b64)
        ok, err = ctx.bridge.send_video(
            chat_id, video_bytes, caption=caption, mime=mime,
            task_id=str(evt.get("task_id") or ""), **_said(evt),
        )
        if not ok:
            _log_error(ctx, "send_video_error", chat_id=chat_id, error=err)
    except Exception as e:
        _log_error(ctx, "send_video_event_error", error=repr(e))


@_on_consumer
def _handle_send_document(evt: Dict[str, Any], ctx: Any) -> None:
    """Send an arbitrary document/file to the owner's chat."""
    import base64 as b64mod
    try:
        chat_id = _delivery_chat_id(evt, ctx)
        file_b64 = str(evt.get("file_base64") or "")
        file_ref = evt.get("file_ref") if isinstance(evt.get("file_ref"), dict) else None
        if chat_id is None or not (file_b64 or file_ref):
            return
        ok, err = ctx.bridge.send_document(
            chat_id,
            b64mod.b64decode(file_b64),
            filename=str(evt.get("filename") or "file"),
            caption=str(evt.get("caption") or ""),
            mime=str(evt.get("mime") or "application/octet-stream"),
            download_url=str(evt.get("download_url") or ""),
            task_id=str(evt.get("task_id") or ""),
            file_ref=file_ref,
            download_url_compat=str(evt.get("download_url_compat") or ""), **_said(evt),
        )
        if not ok:
            _log_error(ctx, "send_document_error", chat_id=chat_id, error=err)
    except Exception as e:
        _log_error(ctx, "send_document_event_error", error=repr(e))


@_on_consumer
def _handle_send_links(evt: Dict[str, Any], ctx: Any) -> None:
    """Send structured HTTP(S) actions to the owner's chat."""
    try:
        chat_id = _delivery_chat_id(evt, ctx)
        actions = evt.get("actions")
        if chat_id is None or not isinstance(actions, list) or not actions:
            return
        ok, err = ctx.bridge.send_links(
            chat_id,
            actions,
            title=str(evt.get("title") or ""),
            task_id=str(evt.get("task_id") or ""), **_said(evt),
        )
        if not ok:
            _log_error(ctx, "send_links_error", chat_id=chat_id, error=err)
    except Exception as e:
        _log_error(ctx, "send_links_event_error", error=repr(e))


@_on_consumer
def _handle_send_card(evt: Dict[str, Any], ctx: Any) -> None:
    """Publish a stored card: its chat row, or a ``card_state`` update for a replaced body."""
    from ouroboros.card_store import load_card
    from supervisor.card_delivery import send_card, send_card_state

    try:
        chat_id = _delivery_chat_id(evt, ctx)
        record = load_card(ctx.DRIVE_ROOT, evt.get("card_id"))
        if chat_id is None or record is None:
            return
        if evt.get("replace") is True:
            send_card_state(ctx.bridge, record)
            return
        ok, err = send_card(ctx.bridge, record, chat_id, task_id=str(evt.get("task_id") or ""),
                            interactive=evt.get("interactive") is True)
        if not ok:
            _log_error(ctx, "send_card_error", chat_id=chat_id, error=err)
    except Exception as e:
        _log_error(ctx, "send_card_event_error", error=repr(e))


@_on_consumer
def _handle_send_quiz(evt: Dict[str, Any], ctx: Any) -> None:
    """Attempt the canonical publication debt with its persisted retry clock."""
    from ouroboros.owner_quiz import claim_quiz_delivery, quiz_states, record_quiz_delivery_failure
    from supervisor.log_addressing import resolve_quiz_publication

    tid, qid = str(evt.get("task_id") or ""), str(evt.get("quiz_id") or "")
    try:
        block = quiz_states(ctx.DRIVE_ROOT, tid).get(qid) or {}
        if (block.get("delivery") or {}).get("kind") != "publication":
            return  # A stale ask must not consume the answer/closure retry clock.
        if not claim_quiz_delivery(ctx.DRIVE_ROOT, tid, qid):
            return
        try:
            chat_id = resolve_quiz_publication(ctx.DRIVE_ROOT, tid, block, evt.get("chat_id"),
                str(evt.get("parent_task_id") or ""), str(evt.get("root_task_id") or ""))
        except (OSError, ValueError) as exc:
            reason = str(exc) if str(exc) in {"chat_unresolved", "publication_address_unknown"} else "project_source_unknown"
            record_quiz_delivery_failure(ctx.DRIVE_ROOT, tid, qid, reason)
            return
        options = evt.get("options")
        if chat_id is None or not isinstance(options, list):
            record_quiz_delivery_failure(ctx.DRIVE_ROOT, tid, qid,
                                         "chat_unresolved" if chat_id is None else "publication_payload_invalid")
            return
        from ouroboros.contracts.chat_id_policy import is_a2a_chat_id
        if is_a2a_chat_id(chat_id):
            record_quiz_delivery_failure(ctx.DRIVE_ROOT, tid, qid, "a2a_chat")
            return
        ok, err = ctx.bridge.send_quiz(
            chat_id,
            quiz_id=str(evt.get("quiz_id") or ""),
            question=str(evt.get("question") or ""),
            options=options,
            stake=str(evt.get("stake") or ""),
            assumption=str(evt.get("assumption") or ""),
            state=str(evt.get("state") or "open"),
            task_id=str(evt.get("task_id") or ""),
            host_facts=str(evt.get("host_facts") or ""),
            **({"wait_for_answer": True} if evt.get("wait_for_answer") is True else {}),
        )
        if not ok:
            record_quiz_delivery_failure(ctx.DRIVE_ROOT, tid, qid, "publication_send_failed")
            _log_error(ctx, "send_quiz_error", task_id=tid, quiz_id=qid, chat_id=chat_id, error=err)
    except Exception as exc:
        record_quiz_delivery_failure(ctx.DRIVE_ROOT, tid, qid, "publication_write_failed")
        _log_error(ctx, "send_quiz_event_error", task_id=tid, quiz_id=qid, error=repr(exc))


@_on_consumer
def _handle_send_quiz_state(evt: Dict[str, Any], ctx: Any) -> None:
    """An explicit closure discharges only after its reason reaches durable history."""
    from ouroboros.gateway.task_decision import _late_answer_destination
    from ouroboros.owner_quiz import (
        claim_quiz_delivery, mark_discharged, mark_quiz_history_written,
        question_delivery_projection, quiz_states, record_quiz_delivery_failure,
    )
    from supervisor.message_bus import log_chat

    tid, qid = str(evt.get("task_id") or ""), str(evt.get("quiz_id") or "")
    if evt.get("state") == "open" and evt.get("wait_ends"):
        from ouroboros.owner_wait_store import broadcast_wait_ends

        return broadcast_wait_ends(ctx.DRIVE_ROOT, tid, evt.get("chat_id"), evt["wait_ends"])
    block = quiz_states(ctx.DRIVE_ROOT, tid).get(qid) or {}
    if not block or block.get("state") != "closed":
        return
    if not (block := claim_quiz_delivery(ctx.DRIVE_ROOT, tid, qid, force=evt.get("owner_retry") is True)):
        return
    try:
        if (block.get("delivery") or {}).get("publication_pending") and "publication_chat_id" not in block:
            from ouroboros.contracts.chat_id_policy import is_a2a_chat_id
            from ouroboros.owner_quiz import record_publication
            from ouroboros.task_results import load_task_result
            from supervisor.log_addressing import resolve_quiz_publication

            task = load_task_result(ctx.DRIVE_ROOT, tid, strict=True) or {}
            chat_id = resolve_quiz_publication(ctx.DRIVE_ROOT, tid, block, block.get("chat_id"),
                str(task.get("parent_task_id") or ""), str(task.get("root_task_id") or ""))
            if is_a2a_chat_id(chat_id):
                record_quiz_delivery_failure(ctx.DRIVE_ROOT, tid, qid, "a2a_chat")
                return
            block = record_publication(ctx.DRIVE_ROOT, tid, qid, chat_id)
        chat_id, reason = _late_answer_destination(ctx.DRIVE_ROOT, tid, block)
        if chat_id is None:  # only the history row waits on the address; a live author still learns
            record_quiz_delivery_failure(ctx.DRIVE_ROOT, tid, qid, reason)
        elif not (block.get("delivery") or {}).get("history_at"):
            log_chat("system", chat_id, 0, str(block.get("closed_reason") or ""),
                     task_id=tid, record_type="quiz_closed", quiz=block, ts=block.get("closed_at"),
                     source="owner_question_close" if block.get("closed_actor") == "owner" else "model_question_close",
                     client_message_id=f"quiz_closed:{tid}:{qid}", drive_root=ctx.DRIVE_ROOT,
                     require_write=True)
            mark_quiz_history_written(ctx.DRIVE_ROOT, tid, qid)
        delivery = block.get("delivery") or {}
        if block.get("closed_actor") == "owner" and not delivery.get("mailbox_at"):
            from ouroboros.gateway.task_decision import _mail_holder
            from ouroboros.owner_mailbox import KIND_QUIZ_CLOSED, mailbox_reader_live, write_owner_message
            from supervisor.queue import _task_drive_for_task

            drive, ended = None, []
            pin = [str(delivery.get(key) or "") for key in ("recipient_task_id", "recipient_drive", "logical_id")]
            if all(pin):
                # The winning close pinned its reader: that task and store, whatever a retry finds, and no one else.
                # Under its mail lock a whole row or acknowledgement there settles a repeat; otherwise it is written
                # only while its canonical and own rows both read live, and a proven end writes it nowhere.
                reader, drive, msg_id = pin[0], pathlib.Path(pin[1]), pin[2]

                def admit() -> bool:
                    live = mailbox_reader_live(ctx.DRIVE_ROOT, drive, reader)
                    ended.append(live is False)
                    return live is True
                repeat = {"once": True, "admit": admit}
            elif (task := _mail_holder(tid)[0]) is not None:  # a paused author learns it when it continues
                reader, drive, msg_id = tid, _task_drive_for_task(task, tid), f"quiz_closed:{qid}"
                repeat = {"once": True}  # a lost close acknowledgment settles on the row (or ack) that landed
            if drive is not None:
                frame = (f"[Owner question closed without answer] quiz {qid} — "
                         f"closed {block['closed_at']}. Reason: {block['closed_reason']}\n"
                         "This closes the question; no option was chosen and no approval was given.")
                secret = {}
                if (block.get("secret_outcome") or {}).get("event") == "secret_cancelled":
                    from ouroboros.secret_requests import cancelled_frame

                    frame = cancelled_frame(block)  # the distinct secret_cancelled message
                    # The existing typed snapshot: readers keep the host frame apart from the owner's act.
                    secret = {"quiz_delivery": {"task_id": tid, "quiz_id": qid, "canonical_root": str(ctx.DRIVE_ROOT),
                                                "answer_snapshot": dict(block)}}
                if write_owner_message(drive, frame, reader, msg_id=msg_id, kind=KIND_QUIZ_CLOSED, **repeat, **secret):
                    mark_quiz_history_written(ctx.DRIVE_ROOT, tid, qid, receipt="mailbox_at")
                elif not any(ended):  # busy, unconfirmed or not known: owed, and retried only at this same address
                    record_quiz_delivery_failure(ctx.DRIVE_ROOT, tid, qid, "mailbox_write_failed")
                    return
        if chat_id is None:
            if reason == "publication_address_unknown":  # re-prove an absent card after the letter stage
                from ouroboros.startup_migrations import recheck_question_gaps

                key = f"question:{tid}:{qid}"
                with open_store(ctx.DRIVE_ROOT, write=False) as txn:
                    verdict = txn.get_row("unknowns", key)
                if verdict:
                    recheck_question_gaps(ctx.DRIVE_ROOT, {key: verdict}, closures_only=True)
            return
        block = mark_discharged(ctx.DRIVE_ROOT, tid, qid) or block
        ctx.bridge.send_quiz_state(quiz_id=qid, task_id=tid, state="closed", chat_id=chat_id,
                                  closed_reason=str(block.get("closed_reason") or ""),
                                  closed_at=block.get("closed_at"), closed_actor=block.get("closed_actor"),
                                  closed_request_id=block.get("closed_request_id"),
                                  closed_by_task_id=block.get("closed_by_task_id"),
                                  question_delivery=question_delivery_projection(block),
                                  **({"secret_outcome": block["secret_outcome"]} if block.get("secret_outcome") else {}))
    except Exception:
        record_quiz_delivery_failure(ctx.DRIVE_ROOT, tid, qid, "closure_write_failed")
        raise


# Merged into supervisor.events.EVENT_HANDLERS (the `**_CEH` pattern): the
# structured chat-delivery event registry this leaf owns.
EVENT_HANDLERS = {
    "send_photo": _handle_send_photo,
    "send_video": _handle_send_video,
    "send_document": _handle_send_document,
    "send_links": _handle_send_links,
    "send_card": _handle_send_card,
    "send_quiz": _handle_send_quiz,
    "send_quiz_state": _handle_send_quiz_state,
}
