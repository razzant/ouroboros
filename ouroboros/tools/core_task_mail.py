"""A task's message forwarded to another task's mailbox: the ``forward_to_worker`` handler.

``tools/core.py`` registers it in its catalog and keeps the name importable.
"""

from __future__ import annotations

import json
import logging
import pathlib
import uuid

from ouroboros.delegate_reply import validate_reply_target
from ouroboros.tools.registry import ToolContext
from ouroboros.tools.tool_result import ToolResult, _publish_tool_result

log = logging.getLogger(__name__)


def _forward_to_worker(
    ctx: ToolContext, task_id: str, message: str, relayed_from_task_id: str = "", reply_to: dict | None = None,
) -> str:
    """Write task context to the recipient's mailbox, never owner text.
    Descendants receive ancestor/relayed context; contributions inside one tree
    (parent, sibling, any task sharing the root) retain their relation. Listed
    roots and inline Presence receive independent task context. Receipts prove
    persistence, not a read, in the recipient's drive, and say when its own sleep will not wake on it (``letter_waits``)."""
    from ouroboros.owner_mailbox import (
        PEER_RELATION_LABELS, PROVENANCE_INDEPENDENT_TASK, PROVENANCE_PEER_TASK, TASK_MESSAGE_MAX_CHARS,
        write_task_message,
    )
    from ouroboros.peer_roster import (
        durable_descendant_of, independent_message_target, peer_contribution_admission,
    )
    from ouroboros.task_results import STATUS_REQUESTED, STATUS_RUNNING, STATUS_SCHEDULED, validate_task_id
    from ouroboros.task_status import FINAL_STATUSES, load_effective_task_result

    try:
        tid = validate_task_id(task_id)
        reply_to = validate_reply_target(ctx, reply_to, recipient=tid)
    except ValueError as exc:
        return f"⚠️ TOOL_ARG_ERROR (forward_to_worker): {exc}"
    if len(str(message or "")) > TASK_MESSAGE_MAX_CHARS:
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
            f"⚠️ TOOL_ARG_ERROR (forward_to_worker): message is {len(str(message))} chars; the "
            f"limit is {TASK_MESSAGE_MAX_CHARS} chars. Nothing was written — shorten the "
            "message (it is never truncated or spilled to an artifact).")))
    metadata = getattr(ctx, "task_metadata", {}) if isinstance(getattr(ctx, "task_metadata", {}), dict) else {}
    status_drive_root = pathlib.Path(str(metadata.get("budget_drive_root") or getattr(ctx, "budget_drive_root", "") or ctx.drive_root))
    data = load_effective_task_result(status_drive_root, tid)
    status = str(data.get("status") or "").lower()
    if not data:
        return _publish_tool_result(ctx, ToolResult(status="unavailable", code="LEGACY_UNAVAILABLE", text=(f"⚠️ TASK_NOT_FOUND: task {tid} is not registered.")))
    if status in FINAL_STATUSES:
        # The record is on the caller's status root, so get_task_result reads it where the caller may call it
        # (a not-started promotion answers with its own notice instead, so no read is named for it).
        from ouroboros.promotion_intent import promotion_intent_notice
        from ouroboros.tools.arg_feedback import repair_call_available

        read = (f" get_task_result(task_id={tid!r}) reads its result."
                if repair_call_available(ctx, "get_task_result") and not promotion_intent_notice(tid, data) else "")
        return _publish_tool_result(ctx, ToolResult(status="blocked", code="LEGACY_BLOCKED", text=(
            f"⚠️ TASK_NOT_ACTIVE: task {tid} is already {status}; the message was not delivered.{read}")))
    # A requested child's mailbox exists in its recorded drive from the request on: its words are
    # read when it starts, or stay in its result as unread mail, the same receipt a queued one gives.
    if status not in (STATUS_RUNNING, STATUS_SCHEDULED, STATUS_REQUESTED):
        return _publish_tool_result(ctx, ToolResult(status="blocked", code="LEGACY_BLOCKED", text=(f"⚠️ TASK_NOT_ACTIVE: task {tid} is {status or 'unknown'}, neither running nor queued.")))
    # Cancellation may still report running; consult intent and legacy latch
    # before accepting new steering, just as steer_task/mailbox do.
    try:
        from ouroboros.cancel_intents import cancel_pending

        if cancel_pending(status_drive_root, tid):
            return (
                _publish_tool_result(ctx, ToolResult(status="blocked", code="LEGACY_BLOCKED", text=(f"⚠️ TASK_CANCEL_PENDING: task {tid} has a pending cancellation — the "
                "supervisor is tearing it down; the message was NOT delivered. Wait for "
                "the settled outcome or start a new task.")))
            )
    except Exception:
        log.debug("forward_to_worker cancel-pending check failed for %s", tid, exc_info=True)
    current_task_id = str(getattr(ctx, "task_id", "") or "").strip()
    if not current_task_id:
        return "⚠️ TASK_FORBIDDEN: forward_to_worker requires an active task context."
    relayed_from = str(relayed_from_task_id or "").strip()
    provenance = "ancestor_task"
    relation = ""
    listed_root = None
    if not durable_descendant_of(status_drive_root, tid, data, current_task_id):
        # Same-tree peer admission precedes the independent roster; it refuses
        # relay and reads cancellation strictly.
        relation, refusal = peer_contribution_admission(
            status_drive_root, current_task_id, metadata, tid, data, relayed_from=relayed_from)
        if refusal is not None:
            return _publish_tool_result(ctx, refusal)
        if relation:
            provenance = PROVENANCE_PEER_TASK
        else:
            listed_root = independent_message_target(status_drive_root, tid, data)
            if listed_root is None:
                return (f"⚠️ TASK_FORBIDDEN: task {tid} is neither a descendant of the current task, nor a task "
                        "in its tree (the parent nor a sibling nor any task sharing its root), nor an active "
                        "independent root the host lists or an inline Presence mailbox.")
            if relayed_from:
                return f"⚠️ TASK_FORBIDDEN: a relayed message reaches only your own descendants; task {tid} is an independent recipient."
            provenance = PROVENANCE_INDEPENDENT_TASK
    if relayed_from:
        try:
            relayed_from = validate_task_id(relayed_from)
        except ValueError as exc:
            return f"⚠️ TOOL_ARG_ERROR (forward_to_worker): {exc}"
        source = load_effective_task_result(status_drive_root, relayed_from)
        if not source or not durable_descendant_of(
            status_drive_root, relayed_from, source, current_task_id,
        ):
            return (
                f"⚠️ TASK_FORBIDDEN: relay source {relayed_from} is not a child or "
                "descendant of the current task."
            )
        provenance = "peer_via_ancestor"
    child_drive = str(data.get("child_drive_root") or data.get("headless_child_drive_root") or data.get("drive_root") or "").strip()
    if not child_drive and listed_root is not None:
        child_drive = str(listed_root.get("drive_root") or "").strip()
    # The recipient drains ITS recorded drive, else the canonical status root — never
    # the sender's ``ctx.drive_root`` (a forked sender's private execution drive).
    mailbox_drive = pathlib.Path(child_drive) if child_drive else status_drive_root
    from ouroboros.install_identity import StoreForeign

    try:
        written = write_task_message(
            mailbox_drive,
            message,
            task_id=tid,
            source_task_id=current_task_id,
            provenance=provenance,
            relayed_from_task_id=relayed_from,
            msg_id=uuid.uuid4().hex,
            relation=relation,
            **({"reply_to": reply_to} if reply_to else {}),
        )
    except StoreForeign as exc:
        return _publish_tool_result(ctx, ToolResult(status="blocked", code="ACCESS_BLOCKED", text=(
            f"⚠️ TASK_FOREIGN_INSTALL: task {tid}'s mailbox {exc}; the message was NOT delivered."),
            meta={"reason": exc.reason, "path": str(exc.path)}))
    if not written:
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ERROR", text=(f"⚠️ TASK_MESSAGE_UNWRITTEN: message to task {tid} was not persisted.")))
    from ouroboros.owner_mailbox import MAIL_QUEUED, MAIL_RETAINED_UNREAD, mail_write_receipt, mailbox_drain_ended

    try:
        drain_ended = mailbox_drain_ended(mailbox_drive, tid)
    except Exception:
        drain_ended = False
    receipt = mail_write_receipt(status, drain_ended=drain_ended)["receipt"]
    from ouroboros.model_sleep import letter_waits  # the recipient record this call read: no further read
    waits = "" if receipt == MAIL_RETAINED_UNREAD else letter_waits(data, current_task_id)
    if receipt == MAIL_RETAINED_UNREAD:
        return (f"Message forwarded to task {tid}: written to its mailbox ({MAIL_RETAINED_UNREAD}); task {tid}'s "
                "own drain has already ended, so no checkpoint will read it: its result keeps it as unread mail. "
                "Files cannot be attached to messages between tasks.")
    if listed_root is not None and listed_root.get("target_kind") == "inline_presence":
        observation = json.dumps(listed_root["execution_observation"], ensure_ascii=False, sort_keys=True)
        return (f"Message forwarded to task {tid}: written to its mailbox as a message from this task "
                "(independent_task, never owner text). This proves persistence, not that its model read it; "
                "if the turn continues, its checkpoint can read it. "
                f"execution_observation={observation}. Files cannot be attached to messages between tasks.")
    # A Presence root reached from inside its own tree keeps the shared execution
    # observation on the receipt (persistence proof, not a read), as the roster path gives it.
    presence = data.get("execution_observation") if provenance == PROVENANCE_PEER_TASK else None
    observed = (f" execution_observation={json.dumps(presence, ensure_ascii=False, sort_keys=True)}."
                if isinstance(presence, dict) and presence.get("kind") == "presence" else "")
    as_peer = PEER_RELATION_LABELS.get(relation, {}).get("receipt") or relation
    if receipt == MAIL_QUEUED:
        as_from = (f" as a message from a peer task ({as_peer}; never owner text or an ancestor's steering)"
                   if provenance == PROVENANCE_PEER_TASK else " as a message from this task (never owner text)"
                   if listed_root is not None else "")
        return (f"Message forwarded to task {tid}: written to its mailbox{as_from} ({MAIL_QUEUED}). "
                "Read status is unconfirmed. If the task ends before reading the message, its result keeps it "
                f"as unread mail.{observed}{waits} Files cannot be attached to messages between tasks.")
    if provenance == PROVENANCE_PEER_TASK:
        # A Presence turn may already be over: persistence is proven, a read is not.
        read_note = ("This proves persistence, not that its model read it; if the turn continues, "
                     "its checkpoint can read it." if observed else "it reads it at its next checkpoint.")
        return (f"Message forwarded to task {tid}: written to its mailbox as a message from a peer task "
                f"({as_peer}; never owner text or an ancestor's steering){'.' if observed else ';'} "
                f"{read_note}{observed}{waits} Files cannot be attached to messages between tasks.")
    if listed_root is not None:
        return (f"Message forwarded to task {tid}: written to its mailbox as a message from this task "
                f"(never owner text); it reads it at its next checkpoint.{waits} Files cannot be attached to messages between tasks.")
    return f"Message forwarded to task {tid}" + (f".{waits}" if waits else "")
