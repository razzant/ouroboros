"""Durable handlers for rare, typed telemetry-only worker events.

The supervisor drops an event whose type is not in EVENT_HANDLERS (it decays
into a content-free ``unknown_worker_event`` row in supervisor.jsonl), so every
literal-typed emitter needs a registered sink. The ordinary passthrough appends
rows to events.jsonl for typed consumers (budget audits, advisory forensics);
other carriers declare their path with their handler. They are all LOW-RATE
by contract: every dispatch attempts a durable append, so
high-rate narration (live progress, chat frames) must never join this
registry — it rides the addressed ``send_message``/``log_event`` paths.

Split out of ``supervisor/events.py`` (which sits at the 200,000-byte module
ratchet ceiling) the same way ``cognitive_operations`` contributes ``_CEH``.
"""

from __future__ import annotations

import logging
import pathlib
from typing import Any, Dict

from ouroboros.dialogue_provenance import declared_author
from ouroboros.owner_mailbox import PEER_RELATION_LABELS, PROVENANCE_AGENT_NOTE
from ouroboros.utils import append_jsonl, utc_now_iso

log = logging.getLogger(__name__)


def _handle_typed_telemetry(evt: Dict[str, Any], ctx: Any) -> None:
    """Persist one typed telemetry event durably (v6.69.0 lineage).

    Type-agnostic ({ts, **evt}): the registry decides which types route
    here. Without it the worker event would land in supervisor.jsonl as an
    unknown_worker_event repr instead of a typed events.jsonl row.
    """
    try:
        append_jsonl(
            ctx.DRIVE_ROOT / "logs" / "events.jsonl",
            {"ts": evt.get("ts", utc_now_iso()), **{k: v for k, v in evt.items() if k != "ts"}},
        )
    except Exception:
        log.debug("Failed to log telemetry event %s", evt.get("type"), exc_info=True)


def write_safety_audit_fallback(logs: pathlib.Path, evt: Dict[str, Any]) -> None:
    """Retain an audit whose canonical events write is unconfirmed, with neither replay nor live publication."""
    try:
        if append_jsonl(logs / "supervisor.jsonl", evt, ensure_record_boundary=True, require_lock=True,
                        lock_timeout_sec=0, live=False):
            return
    except OSError:
        pass  # e.g. the log directory could not be opened; same unconfirmed outcome
    log.error("Safety audit fallback write unconfirmed (task %s)", evt.get("task_id", ""))


def _handle_safety_audit_fallback(evt: Dict[str, Any], ctx: Any) -> None:
    write_safety_audit_fallback(ctx.DRIVE_ROOT / "logs", evt)


def _handle_task_message_injected(evt: Dict[str, Any], ctx: Any) -> None:
    """Record A2A task-message injections (the task channel's sibling of
    owner_message_injected) and push the same row live so the receiving
    task's chat block shows the message as a timeline row (owner 5=A:
    visible where it lands)."""
    payload = {
        "ts": evt.get("ts", utc_now_iso()),
        "type": "task_message_injected",
        "task_id": evt.get("task_id", ""),
        "source_task_id": evt.get("source_task_id", ""),
        "provenance": evt.get("provenance", ""),
        **({"relation": evt["relation"]} if evt.get("relation") in PEER_RELATION_LABELS else {}),
        "relayed_from_task_id": evt.get("relayed_from_task_id", ""),
        "text_preview": str(evt.get("text_preview") or "")[:200],
    }
    if payload["provenance"] == PROVENANCE_AGENT_NOTE:
        note = evt.get("agent_note")
        if author := declared_author(note, "author"):
            signature = {"author": author}
            if isinstance(address := note.get("row_address"), str) and address:
                signature["row_address"] = address
            payload["agent_note"] = signature  # the recorded signature, never the program's private return address
    try:
        # #1578: address BEFORE the durable append, so the row and its live copy
        # carry the same lineage and audience (read-only over RUNNING).
        from supervisor.log_addressing import address_ctx_event

        payload = address_ctx_event(ctx, payload)
    except Exception:
        log.debug("Failed to address task_message_injected", exc_info=True)
    try:
        ctx.append_jsonl(ctx.DRIVE_ROOT / "logs" / "events.jsonl", payload)
    except Exception:
        log.warning("Failed to log task_message_injected event", exc_info=True)
    try:
        ctx.bridge.push_log(dict(payload))
    except Exception:
        log.debug("Failed to forward task_message_injected to live logs", exc_info=True)


def _handle_presence_result(evt: Dict[str, Any], ctx: Any) -> None:
    """A pooled Presence-bound root's result frame: its fact, never its words.

    The words stay on the task result (a connector reads them by a known reference through
    ``/presence/work``); this frame neither confirms that write nor sends anything. Inline
    turns read their own copy in process, so only pooled drains arrive here. Not the shared
    passthrough above: that would copy the final text into the ledger.
    """
    try:
        ctx.append_jsonl(ctx.DRIVE_ROOT / "logs" / "events.jsonl", {
            "ts": evt.get("ts", utc_now_iso()), "type": "presence_result",
            "task_id": str(evt.get("task_id") or ""), "outcome": str(evt.get("outcome") or ""),
            "work_ref": str(evt.get("work_ref") or ""), "output_ref": str(evt.get("output_ref") or ""),
            "text_chars": len(str(evt.get("text") or "")),
        })
    except Exception:
        log.debug("Failed to record presence_result for %s", evt.get("task_id"), exc_info=True)


# Merged into supervisor.events.EVENT_HANDLERS (the `**_CEH` pattern). The
# review_wave_budget_partial_unknown twin was the v6.69.0-class omission: the
# fix registered one branch of review_helpers' if/else and missed the other.
TELEMETRY_EVENT_HANDLERS = {
    "review_density_probe": _handle_typed_telemetry,
    "review_wave_admission_unavailable": _handle_typed_telemetry,
    "review_wave_budget_insufficient": _handle_typed_telemetry,
    "review_wave_billing_authority_unavailable": _handle_typed_telemetry,
    "review_wave_budget_partial_unknown": _handle_typed_telemetry,
    "plan_task_deadline_skip": _handle_typed_telemetry,
    "safety_audit_fallback": _handle_safety_audit_fallback,
    "task_message_injected": _handle_task_message_injected,
    # #Q-2b: the owner's quiz answer landed in a worker round — a typed
    # telemetry row in events.jsonl, as its task-message sibling writes one.
    "quiz_answer_injected": _handle_typed_telemetry,
    "presence_result": _handle_presence_result,
}
