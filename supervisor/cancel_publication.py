"""Cancellation settlement PUBLICATION: typed outcomes, result fields, delivery.

Split from ``supervisor.task_lifecycle`` by the module-size gate — a code
boundary only, exactly like ``supervisor.queue_transitions``: the caller passes
its publication context (``q``). ``supervisor.queue`` remains the single state
authority for the pool and every mutation still runs under its
existing process lock. ``task_lifecycle`` re-imports every name here, so
callers, tests, and ``supervisor.queue``'s public re-exports keep ONE import
surface.

Owns the pieces of a cancel that happen AFTER custody decided the outcome:
the typed outcome vocabulary, the artifact-honest cancelled result fields,
the cost reconstruction adapter, the salvage adapter, the owed-before-settle
outbox registration (GR2-4), the publication of the stored terminal truth,
and the miss-lane terminalization/delivery adapter.
"""

from __future__ import annotations

import logging
import pathlib
import uuid
from collections import OrderedDict
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple

from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)

# Typed per-id cancellation outcome (v6.82.0). A boolean cannot distinguish
# "cancelled", "it had already finished on its own" and "refused/failed" — and a
# cascade that OR-aggregates booleans reports success while a child is still live.
CANCEL_CANCELLED = "cancelled"
CANCEL_ALREADY_SETTLED = "already_settled"
CANCEL_NOT_FOUND = "not_found"
CANCEL_FAILED = "failed"
_CANCEL_TERMINALIZED = frozenset({CANCEL_CANCELLED, CANCEL_ALREADY_SETTLED, CANCEL_NOT_FOUND})

# The one spelling of a linked Ouroboros's cancel of its own letter (``gateway/peer_letters_api``), for its
# producer and every reader of the source; never my human's Stop.
PEER_CANCEL_SOURCE = "peer_letter_cancel"

# Transport is recorded fact, never proof that an HTTP caller was the owner.
# The browser twin is ``web/modules/cancel_presentation.js``; both
# tables must name the same sources, because one stored ``cancel_origin`` is
# rendered by the task card AND by this host's durable terminal rows.
CANCEL_SOURCE_PHRASES = {
    "server_shutdown": "Server shutdown",
    "http_single": "Stopped from the app (Stop now)",
    "http_cascade": "Stopped from the app (Stop now)",
    "http_graceful": "Stopped from the app (Wrap up)",
    # ``_cancel_subtree_sweep`` mints this for every captured descendant.
    "cascade_descendant": "Stopped with the task tree it belongs to",
    # ``server_restart._stop_owned_work``: the /restart command (chat or app button).
    "owner_restart": "Stopped by the Restart command",
    # ``queue_snapshot._fence_snapshot_running_rows``: a row still RUNNING when the
    # previous server stopped (``shutdown_cancel_text`` states it on the result).
    "snapshot_restore": "The server stopped while this task was still running",
    # ``join_ledger`` cancel_task, Ouroboros's own tool; the asking run is below.
    "agent_tool": "Stopped by Ouroboros",
    # ``peer_letters_api`` cancel: the linked Ouroboros that wrote the letter (its link in ``request_origin``).
    PEER_CANCEL_SOURCE: "Stopped by the Ouroboros that sent this letter",
    # Historical rows of the retired silence diagnostic (#1376, removed 09.11.2026):
    # a silence check whose observed work moved on, settled or stopped.
    "silence_resolved": "Silence check withdrawn: the observed work no longer needed it",
    # ``ended_work_helpers``: a helper still paused when the work it helped truly ended.
    "work_finished": "Closed with the work it helped",
    "deadline_close": "Closed after deadline expired",
}
# The fixed label a producer writes as ``reason`` restates its phrase, so that
# exact label is not repeated beside it; any other reason text still shows.
CANCEL_SOURCE_LABELS = {
    "http_graceful": "owner requested finalize-then-stop",
    "owner_restart": "Owner restart",
    "snapshot_restore": "server_shutdown",
    "work_finished": "the work it helped has ended",
    "deadline_close": "the deadline expired",
}
# A recorded cause is producer free text; bound it before it joins an owner line.
# The bound is a PREVIEW of a reason the record keeps whole, and says so.
CANCEL_REASON_MAX_CHARS = 160
CANCEL_REASON_PREVIEW_NOTE = " (preview; the full reason is kept with the task)"

def agent_cancel_origin(drive_root: Any, caller_id: str, reason_text: str) -> Dict[str, Any]:
    """Typed ``request_origin`` for an agent ``cancel_task`` call, carrying its event-time human label (never raw id
    as label) and explicit ``reason_omitted`` when called with no reason."""
    cid, label = str(caller_id or ""), ""
    if cid:
        try:
            from ouroboros.projects_registry import task_presentation_snapshot
            label = str(task_presentation_snapshot(drive_root, cid, fallback="").get("target_label") or "").strip()
        except Exception:
            label = ""
    return {"kind": "agent_task", "task_id": cid, **({"label": label} if label else {}),
            **({"reason_omitted": True} if not str(reason_text or "").strip() else {})}


def cancel_cause_clauses(
    origin: Dict[str, Any], result: Dict[str, Any], event: Dict[str, Any],
) -> List[str]:
    """The clauses a recorded ``cancel_origin`` PROVES, for one owner line.

    Written here, beside ``_intent_outcome_fields`` which records the origin, so
    the producer and the sentence share a home. The caller joins them with its
    own separator; the browser twin is the cancelled branch of
    ``log_events.js::taskReasonDetail`` and must stay word for word identical.

    ``requested_by`` says which run ASKED — a cascade stamps the SWEPT ROOT
    there — so reading it as the initiator named a task that somebody else had
    stopped (#1061). When this record's OWN lineage proves that asker is its
    parent or ancestor, the line states that relation. Only a typed
    ``request_origin`` proves an actor; ``requested_by`` alone never does.
    Ouroboros's own cancel_task stamps the run that asked, not a swept root,
    so there the relation is the asker's, and it names that same actor. A
    deadline Close is never "with" its parent: only its typed actor, the
    record's own parent, proves "Requested by its parent task"; otherwise it
    states no relation.
    """
    from ouroboros.utils import strip_markdown

    request_origin = origin.get("request_origin")
    is_agent = isinstance(request_origin, dict) and request_origin.get("kind") == "agent_task"
    actor = str(request_origin.get("task_id") or "") if is_agent else ""
    raw_label = " ".join(strip_markdown(str(request_origin.get("label") or "")).split()) if is_agent else ""
    actor_label = (raw_label[:179].rstrip() + "\u2026") if len(raw_label) > 180 else raw_label
    reason_omitted = bool(request_origin.get("reason_omitted")) if is_agent else False
    source = str(origin.get("source") or "")
    asked = str(origin.get("requested_by") or "")
    closed = source == "deadline_close"
    record = {**event, **result}
    self_id = str(record.get("task_id") or record.get("id") or record.get("subagent_task_id") or "")
    parent = str(record.get("parent_task_id") or "")
    root = str(record.get("root_task_id") or "")
    asker = source == "agent_tool" or closed and bool(actor) and actor == asked == parent  # Close: direct parent only
    relation = ""
    if asked and asked != self_id:
        if asked == parent:
            relation = "Requested by its parent task" if asker else "" if closed else "Stopped with its parent task"
        elif parent and asked == root:
            relation = "Requested by an ancestor task" if asker else "" if closed else "Stopped with an ancestor task"
    stated = str(origin.get("reason") or "")
    reason = ("" if " ".join(stated.split()) == CANCEL_SOURCE_LABELS.get(source)
              else " ".join(strip_markdown(stated).split()))
    if len(reason) > CANCEL_REASON_MAX_CHARS:
        reason = reason[:CANCEL_REASON_MAX_CHARS - 1].rstrip() + "\u2026" + CANCEL_REASON_PREVIEW_NOTE
    if not reason and source == "agent_tool" and reason_omitted:
        reason = "no reason supplied"
    # Hardening a Wrap up keeps its original source but changes the effective button.
    phrase_source = ({"immediate": "http_single", "finalize_then_cancel": "http_graceful"}
                     .get(str(origin.get("stop_policy") or ""), source)
                     if source in {"http_single", "http_cascade", "http_graceful"} else source)
    requester = (f"Requested by {actor_label}" if actor_label else "Requested by a task")
    return [
        CANCEL_SOURCE_PHRASES.get(phrase_source, source),
        reason,
        "this task and its sub-tasks" if origin.get("scope") == "cascade" else "",
        relation,
        requester if actor and not (asker and relation and actor == asked) else "",
    ]

def _load_result_row(q: Any, task_id: str) -> Dict[str, Any]:
    """The durable result row, or ``{}`` — fail-soft."""
    try:
        from ouroboros.task_results import load_task_result

        return load_task_result(q.DRIVE_ROOT, task_id) or {}
    except Exception:
        log.debug("durable result read failed for %s", task_id, exc_info=True)
        return {}

def _is_workspace_task_record(record: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(record, dict):
        return False
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    return bool(str(record.get("workspace_root") or "").strip() or str(metadata.get("workspace_root") or "").strip())

def queued_address(task: Any, existing: Any) -> Dict[str, Any]:
    """A never-started task's queue address for its first result row; a recorded one stays. My human's direct
    turn its worker never placed keeps beside it its admitting row's ref, for the wake alone
    (``task_carrier.admitted_opening``): every cancel and drop before a start writes through here."""
    from ouroboros.task_carrier import admitted_opening

    chat = task.get("chat_id") if isinstance(task, dict) else None
    address = {"chat_id": chat} if chat is not None and (existing or {}).get("chat_id") is None else {}
    return admitted_opening(task if isinstance(task, dict) else {}, existing or {}, address)

def with_terminal_parent(task: Dict[str, Any], stored: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Backfill only a missing queue parent from the result already held by custody."""
    parent = (stored or {}).get("parent_task_id")
    return {**task, "parent_task_id": parent} if parent and not task.get("parent_task_id") else task


def _cancel_result_fields(
    task: Optional[Dict[str, Any]],
    *,
    existing: Optional[Dict[str, Any]] = None,
    result: str,
    artifact_capture: str,
    **fields: Any,
) -> Dict[str, Any]:
    """Terminal-cancel result fields, artifact-honest per A4 (owner batch-1 9=A).

    Workspace artifact truth on a cancel comes from the REAL tree: every writer
    looks at the folder of a task that may have run before it calls here
    (``ended_work_helpers.save_before_stop``) and says what the look came to in
    ``artifact_capture``, which has no default: a silent writer once lost the edits.
    Any terminal artifact status the look recorded is PRESERVED here. Without one,
    a task that never started honestly has ``missing`` artifacts, while an attempted
    capture that left nothing terminal is a capture FAILURE. Cancel-path captures of a
    shared workspace tree carry ``artifact_attribution: "shared_unproven"`` —
    the tree was not quiesced through the normal patch-capture seam, so the diff
    cannot prove which actor authored it (until the phase-C run isolation).

    A task cancelled before it ever ran has no result row yet, so its queue address
    is kept: the first terminal publication may run before ``task_done`` and would
    otherwise read no room at all (an existing address, hidden 0 included, stays).
    """
    payload: Dict[str, Any] = {**fields, "result": result, **queued_address(task, existing)}
    if not (_is_workspace_task_record(task) or _is_workspace_task_record(existing)):
        return payload
    if (existing or {}).get("native_capture_pending"):
        payload["native_capture_pending"] = {}  # a cancelled task's owed capture is never made: it only holds the copy
    try:
        from ouroboros.headless import ARTIFACT_STATUS_FAILED, ARTIFACT_STATUS_MISSING
        from ouroboros.headless_status import CAPTURE_GAP_NOT_SAVED_AT_STOP
        from ouroboros.outcomes import artifact_bundle_from_result, normalize_outcome_axes
        from ouroboros.task_status import ARTIFACT_TERMINAL_STATUSES

        existing_artifact_status = str(
            (existing or {}).get("artifact_status") or ""
        ).strip().lower()
        if existing_artifact_status in ARTIFACT_TERMINAL_STATUSES:
            # A4: a real capture already recorded its terminal truth (patch,
            # no-changes, or failed) — keep it; only annotate attribution.
            payload["artifact_attribution"] = "shared_unproven"
            if existing_artifact_status == ARTIFACT_STATUS_FAILED:
                payload["workspace_capture_gap"] = CAPTURE_GAP_NOT_SAVED_AT_STOP
            return payload
        if artifact_capture != "never_started":
            payload["workspace_capture_gap"] = CAPTURE_GAP_NOT_SAVED_AT_STOP
        if artifact_capture in {"attempted", "owed_no_result"}:
            # A4: also when the kill caught a RUNNING workspace task before its durable row existed and
            # nothing could be captured safely: a FAILURE (the tree may hold uncaptured work), never ``missing``.
            capture_status = ARTIFACT_STATUS_FAILED
            capture_error = "The changes in the task's folder could not be saved when it was stopped."
        else:
            capture_status = ARTIFACT_STATUS_MISSING
            capture_error = "Task cancelled before workspace patch finalization."
            if artifact_capture == "session_at_work":
                capture_error = ("The task was stopped while a session could still be writing in its folder, so the changes "
                                 "are not in the result. They are still in the folder.")
        base: Dict[str, Any] = {}
        if isinstance(existing, dict):
            base.update(existing)
        if isinstance(task, dict):
            base.update(task)
        payload["artifact_status"] = capture_status
        payload.setdefault("artifact_error", capture_error)
        payload["artifact_attribution"] = "shared_unproven"
        base.update(payload)
        base["status"] = "cancelled"
        base["artifact_status"] = capture_status
        base.pop("artifact_bundle", None)
        bundle = artifact_bundle_from_result(base)
        payload["artifact_bundle"] = bundle
        axes = normalize_outcome_axes(base)
        artifact_axis = dict(axes.get("artifacts") or {})
        artifact_axis["status"] = capture_status
        axes["artifacts"] = artifact_axis
        payload["outcome_axes"] = axes
    except Exception:
        log.debug("Failed to build cancelled artifact fields for task %s", (task or existing or {}).get("id") or (task or existing or {}).get("task_id"), exc_info=True)
    return payload

def shutdown_cancel_text(intent: Dict[str, Any]) -> str:
    """The owner sentence for a fence the snapshot restore minted, else "".

    ONE producer for every lane that settles such a fence. The cause is a
    property of the INTENT, not of the lane that happened to reach it: the task
    was running when the previous server stopped. At an ordinary boot the pool is
    empty when restore runs, so the fence settles through the miss lane below; a
    worker that outlived SIGTERM is claimed and killed instead, and the owner has
    to read the same cause either way. Every other intent returns the empty
    string, so each lane keeps its own default sentence.
    """
    row = intent if isinstance(intent, dict) else {}
    if (
        str(row.get("reason") or "") == "server_shutdown"
        and str(row.get("source") or "") == "snapshot_restore"
    ):
        return "Task cancelled: the server stopped while this task was still running."
    return ""


def stop_notice_outcome(origin: Any) -> str:
    """The cancel receipt's outcome words: a restore fence names its cause.

    The owner did not ask for this stop, so "was stopped" alone reads like one.
    The sentence is the card's own phrase for the same stored ``cancel_origin``.
    """
    return f"stopped. {CANCEL_SOURCE_PHRASES['snapshot_restore']}" if shutdown_cancel_text(origin) else "stopped"


def _miss_lane_cancel_text(intent: Dict[str, Any]) -> str:
    """The owner sentence for a cancel settled with nothing queued or running.

    That is the ordinary shape of this lane and its default says so. A restore
    fence is the one case where the same emptiness has a KNOWN cause, and saying
    "was neither queued nor running" there would contradict the boot line and
    strand the lost quiz without the cause its expiry carries.
    """
    return shutdown_cancel_text(intent) or (
        "Task cancelled (was neither queued nor running at supervisor teardown)."
    )


def _intent_outcome_fields(intent: Dict[str, Any]) -> Dict[str, Any]:
    """``parent_decision`` written only at OUTCOME (phase A): a parent-requested
    cancel stamps its decision on the SETTLED cancelled result, never at intent
    time — so a child that finished first keeps a decision-free completed record."""
    if not isinstance(intent, dict):
        return {}
    origin_snapshot = intent.get("cascade_origin")
    cause = origin_snapshot if isinstance(origin_snapshot, dict) else intent  # not custody or parent authority
    fields = {"cancel_observation": dict(cause["observation"])} if isinstance(cause.get("observation"), dict) else {}
    # Preserve the recorded cause after the active intent is removed. Actor
    # evidence is independent of requested_by, which also drives parent decisions.
    origin = {key: str(cause[key]) for key in (
        "source", "requested_by", "scope", "reason", "requested_at", "request_id", "stop_policy",
    ) if cause.get(key)}
    request_origin = (fields.get("cancel_observation") or {}).get("request_origin")
    if isinstance(request_origin, dict):
        origin["request_origin"] = dict(request_origin)
    if origin:
        fields["cancel_origin"] = origin
    if not intent.get("requested_by"):
        return fields
    fields["parent_decision"] = "cancelled"
    if intent.get("reason"):
        fields["parent_decision_reason"] = str(intent.get("reason") or "")
    return fields


def _cascade_result_guard(q, task_id, intent, *, covering_retry_stop=None):
    """Keep the cascade's cause separate from the exact claim that may settle or stamp a parent decision."""
    intent = intent or {}
    if not (intent.get("cascade_latch") or covering_retry_stop):
        return {}
    from ouroboros import cancel_intents
    from ouroboros.store import acquisition_budget

    def commit(write, *args, wait=False, **kwargs):
        # Keep the shared lock only across the final store write, not file recovery or custody.
        with cancel_intents.cancellation_projection_lock(q.DRIVE_ROOT, wait=False), acquisition_budget(0):
            return write(*args, **kwargs)

    def origin(txn, _before, after):
        covering = (cancel_intents.claimed_cascade(q.DRIVE_ROOT, txn, task_id, intent) if intent.get("cascade_latch")
                    else cancel_intents.covering_retry_stop(q.DRIVE_ROOT, txn, task_id, covering_retry_stop))
        return {**after, **_intent_outcome_fields({**intent, "cascade_origin": covering}),
                # The physical result reports the cause; the logical root still owns the schedule Stop.
                "cancel_origin_copy": {"task_id": covering["task_id"], "request_id": covering["request_id"]}}

    return {"_publication": commit, "_last_word": origin}


def _reconstructed_cost_fields(q: Any, task_id: str, task: Dict[str, Any]) -> Dict[str, Any]:
    """Cost authority for a supervisor-settled cancel: the physical-attempt
    ledger (a never-dispatched task reconstructs to a CONFIRMED zero), degrading
    to an honest nullable unknown — never a fabricated final $0 (owner 10=B)."""
    try:
        return q.reconstruct_task_cost(
            str(task_id), fields=True,
            drive_root=pathlib.Path((task or {}).get("budget_drive_root") or q.DRIVE_ROOT),
        )
    except Exception:
        log.warning("Cost reconstruction failed for cancelled %s", task_id, exc_info=True)
        return {"cost_accounting_status": "unavailable", "cost_final": False,
                "cost_accounting_error": "ledger_unavailable",
                # ABI-3: honest name only — the retired alias is read-only.
                "accounted_upper_bound_usd": None}


def _salvage_cancelled_output(
    q: Any, task: Dict[str, Any], task_id: str,
) -> tuple[str, str, str]:
    """(result-suffix note, full salvaged text, preserved-copy path) — fail-soft.

    Thin adapter over the shared delivery-seam salvage (terminal_delivery owns
    the mechanics; the reaper shares the same underlying helpers)."""
    from supervisor.terminal_delivery import salvage_cancelled_output

    return salvage_cancelled_output(
        pathlib.Path(q.DRIVE_ROOT), q._task_drive_for_task(task, str(task_id)), str(task_id),
    )


def _register_owed_terminal_delivery(
    q: Any, task: Dict[str, Any], task_id: str, stored: Dict[str, Any],
    *, deliver: bool, salvage_text: str = "", salvage_path: str = "",
    unreconciled_runs: Optional[List[str]] = None,
) -> bool:
    """GR2-4: durably register the terminal answer as OWED before the settle.

    Builds the event under the publish step's own ``delivery_id`` (a Stop
    built again there is sent as this row, ``terminal_outbox.stop_as_owed``) and
    registers it in the durable outbox. When a delivery is expected but cannot
    be routed (no lineage chat), a typed handoff row records that decision —
    the crash-order evidence must show the answer was consciously not owed,
    not silently dropped. Cascade-suppressed (``deliver=False``) and subagent
    outcomes are owed elsewhere (the root summary / the parent handoff).

    Returns whether the answer is DURABLY accounted for (GR3-4): owed in the
    outbox, already delivered/owed, legitimately not deliverable here
    (suppressed / subagent / non-delivering status), or consciously handed
    off. ``False`` means a real durability gap — the registration or the
    handoff record could not be written — and the caller must leave the
    cancel intent OPEN instead of settling over an unowed answer. Never
    raises and never gates the teardown itself.
    """
    try:
        from supervisor.terminal_delivery import (
            build_completed_result_event,
            build_unreviewed_salvage_event,
            register_pending_delivery,
        )

        from ouroboros.task_results import STATUS_CANCELLED, STATUS_COMPLETED

        if not deliver or str((task or {}).get("delegation_role") or "") == "subagent":
            return True
        stored_status = str((stored or {}).get("status") or "")
        if stored_status and stored_status != STATUS_CANCELLED:
            # The worker's own terminal row won over the Stop: the provisional
            # salvage owed before the terminal write is not this task's answer.
            from supervisor.terminal_delivery import withdraw_stop_episode

            withdraw_stop_episode(pathlib.Path(q.DRIVE_ROOT), task_id)
        event: Optional[Dict[str, Any]] = None
        if stored_status == STATUS_CANCELLED:
            event = build_unreviewed_salvage_event(
                pathlib.Path(q.DRIVE_ROOT), task, task_id,
                outcome=stop_notice_outcome((stored or {}).get("cancel_origin")),
                salvaged_text=salvage_text, preserved_path=salvage_path,
                unreconciled_runs=list(unreconciled_runs or []),
                settled_status=stored_status,
            )
        elif stored_status == STATUS_COMPLETED:
            # The disclosure rides the completed answer's custody row, and the
            # owed registration and the publish half must build the SAME rows
            # (one delivery id each) — both pass the identical list.
            event = build_completed_result_event(
                pathlib.Path(q.DRIVE_ROOT), task, task_id, stored,
                unreconciled_runs=list(unreconciled_runs or []),
            )
        else:
            # failed/rejected outcomes keep their own paths' delivery.
            return True
        if event is not None:
            return register_pending_delivery(pathlib.Path(q.DRIVE_ROOT), event)
        return bool(q.append_jsonl(
            pathlib.Path(q.DRIVE_ROOT) / "logs" / "supervisor.jsonl",
            {"ts": utc_now_iso(), "type": "terminal_delivery_handoff",
             "task_id": task_id, "settled_status": stored_status,
             "reason": "no_ordinary_final_owed" if stored_status == STATUS_COMPLETED else "no_lineage_chat"},
        ))
    except Exception:
        log.warning("owed terminal-delivery registration failed for %s", task_id, exc_info=True)
        return False


def _settle_or_reopen_intent(
    q: Any, task_id: str, *, owed_ok: bool,
    intent: Optional[Dict[str, Any]], outcome: str, detail: str,
) -> None:
    """GR4-1, the ONE registration-failure rule for every settle site: an
    answer that could not be durably owed leaves the intent OPEN — the fenced
    claim is released for the watchdog, whose re-feed re-attempts the
    registration (loud via the typed ``terminal_delivery_unregistered`` event
    each tick) — instead of settling over an unowed answer. The teardown and
    publication themselves are never gated."""
    from supervisor.task_lifecycle import _release_intent_claim, _settle_intent

    if not owed_ok and intent and intent.get("request_id"):
        _release_intent_claim(
            q, task_id,
            error="owed terminal-delivery registration failed", intent=intent,
        )
    else:
        _settle_intent(q, task_id, outcome=outcome, detail=detail, intent=intent or None)


def _publish_cancelled_task(
    q: Any, task_id: str, task: Dict[str, Any], worker: Any,
    stored: Dict[str, Any], cost_fields: Dict[str, Any],
    *, deliver: bool = True, salvage_text: str = "", salvage_path: str = "",
    unreconciled_runs: Optional[List[str]] = None,
) -> str:
    """Publish the STORED terminal truth and reconcile the worker slot.

    The event carries whatever actually settled: if the worker wrote its own
    natural result before we killed it, the monotonic guard refused our
    cancellation — publishing nothing would leave that card unresolved until a
    reload, so the stored status is emitted instead.
    """
    from supervisor import workers
    from ouroboros.model_wait import record_execution_close
    from ouroboros.task_results import STATUS_CANCELLED
    from ouroboros.headless import terminal_task_files_ready

    if not terminal_task_files_ready(q.DRIVE_ROOT, {**stored, **task, "id": task_id}, stored):
        return CANCEL_FAILED  # Publication/cleanup cannot outrun terminal source custody.

    settled_status = str((stored or {}).get("status") or STATUS_CANCELLED)
    # The row leaves RUNNING only NOW (death confirmed, result durable; its #939 clock closes first), custody's own
    # only (its reaping slot's): a raced task_done consumed it and owns the emit; a newer row is another attempt's.
    row = q.RUNNING.get(task_id) if (q.RUNNING.get(task_id) or {}).get("worker_id", worker.wid) == worker.wid else None
    record_execution_close(q.DRIVE_ROOT, task_id, task, row)
    with q._queue_lock:
        row_owned = row is not None and q.RUNNING.get(task_id) is row and q.RUNNING.pop(task_id) is row
    try:
        from ouroboros.tools.services import archive_task_service_logs
        archive_task_service_logs(pathlib.Path(q.DRIVE_ROOT), str(task_id), task)
    except Exception:
        log.debug("Failed to archive service logs for cancelled task %s", task_id, exc_info=True)
    # A2 delivery: the salvaged answer reaches chat through the shared durable
    # outbox seam (loud UNREVIEWED banner) — the incident's finished report sat
    # on disk 30 seconds from the owner. Non-subagent tasks only (a child's
    # result flows to its parent through the ordinary handoff); a completed
    # natural result is delivered as itself. Fail-soft, idempotent (the owed
    # row was registered BEFORE the intent settled — GR2-4 — and is what the
    # enqueue here sends, once per delivery_id).
    if deliver and str(task.get("delegation_role") or "") != "subagent":
        try:
            from supervisor.terminal_delivery import deliver_unreviewed_salvage

            if settled_status == STATUS_CANCELLED:
                deliver_unreviewed_salvage(
                    pathlib.Path(q.DRIVE_ROOT), task, task_id,
                    outcome=stop_notice_outcome((stored or {}).get("cancel_origin")),
                    salvaged_text=salvage_text, preserved_path=salvage_path,
                    unreconciled_runs=list(unreconciled_runs or []),
                    settled_status=settled_status,
                )
            elif settled_status == "completed":
                # Completion-wins: the worker died before its own final delivery
                # could be confirmed; ship the completed result through the same
                # deduped seam (a copy the worker already delivered is suppressed
                # by the shared delivery id).
                from supervisor.terminal_delivery import deliver_completed_result

                deliver_completed_result(
                    pathlib.Path(q.DRIVE_ROOT), task, task_id, stored,
                    unreconciled_runs=list(unreconciled_runs or []),
                )
        except Exception:
            log.debug("Terminal salvage delivery failed for %s", task_id, exc_info=True)
    if row_owned:
        try:
            q._emit_cancel_task_done(with_terminal_parent(task, stored), task_id,
                                     cost_fields=cost_fields, status=settled_status)
        except Exception:
            log.warning("Failed to publish terminal event for %s", task_id, exc_info=True)
    # Respawn recovery is the REAPER'S canonical step 5, not a private variant.
    # The helper serializes against shutdown with the lifecycle lock and starts
    # the child outside the queue lock; on failure the marker is cleared under
    # the lock so the crash detector can recover the slot on a later tick.
    from supervisor.task_reaper import _respawn_after_reap
    _respawn_after_reap(q, workers, worker.wid, expected_worker=worker)
    # A cancelled subagent's drive is NOT settled here: settlement copies and hashes the
    # child store, which the cancel path must not carry. The off-loop reconcile pass
    # settles it without waiting out retention (``headless.prune_headless_task_drives``).
    try:
        q.persist_queue_snapshot(reason="cancel_running")
    except Exception:
        log.debug("Snapshot after cancelling %s failed", task_id, exc_info=True)
    return CANCEL_ALREADY_SETTLED if settled_status != STATUS_CANCELLED else CANCEL_CANCELLED


def _deliver_on_miss(
    q: Any, task_id: str, row: Dict[str, Any], status: str,
    *, unreconciled_runs: Optional[List[str]] = None,
) -> bool:
    """Supply the drive and custody audit to the shared delivery seam.
    False leaves the Stop open because registration failed."""
    row = row if isinstance(row, dict) else {}
    try:
        from supervisor.terminal_delivery import deliver_miss_lane_outcome

        return deliver_miss_lane_outcome(
            pathlib.Path(q.DRIVE_ROOT), q._task_drive_for_task(row, str(task_id)),
            row, task_id, status,
            unreconciled_runs=list(unreconciled_runs or []),
        ) is not False
    except Exception:
        log.warning("Miss-lane terminal delivery failed for %s", task_id, exc_info=True)
        return False


def _custody_disclosure_fields(
    audit: Optional[Dict[str, Any]], unreconciled: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Both halves of the kill-path custody disclosure for ONE terminal write.

    The flat ``delegated_runs_unreconciled`` list (audited — a clean ``[]``
    clears a stale stored list) rides together with the full audit envelope
    (``delegate_terminal_reconciliation``, stamped with the killing caller's
    own trigger), so a reader and the boot backfill's no-churn gate see one
    coherent disclosure from one write (R2). ``audit=None`` with an explicit
    list keeps the flat-only shape for a caller that ran no envelope-bearing
    audit; both absent yields ``{}`` — no audit ran, and an unaudited clean
    claim must never be minted.
    """
    if isinstance(audit, dict):
        flat = [str(item) for item in (audit.get("unreconciled") or []) if str(item)]
        return {
            "delegated_runs_unreconciled": flat,
            "delegate_terminal_reconciliation": dict(audit),
        }
    if unreconciled is None:
        return {}
    return {"delegated_runs_unreconciled": [str(item) for item in unreconciled if str(item)]}


def _audit_delegated_runs_on_kill(
    q: Any, task_id: str, *, trigger: str = "cancel_publication",
    deliberate_terminal: str = "",
) -> Dict[str, Any]:
    """Settle this task's open DELEGATED runs after its worker is dead; disclose
    what stayed open. Returns the FULL audit mapping (R2) — ``unreconciled``
    holds the still-open ids for the delivery notes, and the whole mapping is
    the ``delegate_terminal_reconciliation`` envelope the killing caller
    persists in its own single terminal write.

    Task-scoped reconciliation (A1.9): the graceful ``release_task_runs`` lived
    inside the worker that is now dead (cancel kill, timeout reap, or an
    already-settled task whose custody is being audited — GR5-3), so its open
    Claudexor runs would keep mutating until the next 10-minute orphan sweep.
    Durable custody rows are the complete view; cheap when the task never
    delegated.

    The DISCLOSURE is unconditional on the audit, never on the outcome list
    (GR2-7): ``reconcile_task_runs`` returning rows proves an ATTEMPT was made
    per run, not that any run settled — ``unreadable``/``requested``/failed
    outcomes and transport exceptions all leave runs open. So after the
    reconcile (successful, empty, or raising) the durable custody rows are
    ALWAYS re-read, and every run still open — plus any invocation still
    pending for this task — is disclosed (typed forensic row + a field on the
    cancelled result + a delivery note), not silently logged at debug.

    An AUDIT FAILURE is typed UNKNOWN, never clean (GR3-7): when the custody
    re-read itself raises, this returns a ``delegated_run_state_unknown``
    marker instead of ``[]`` — the marker rides the same
    ``delegated_runs_unreconciled`` surface (result field, typed event,
    delivery note, ``audit_failed`` flavor), and periodic reconciliation
    remains the eventual closer. A pending-invocation audit failure surfaces
    the same way.

    ``deliberate_terminal`` is the terminal status this caller is about to write
    when the kill IS the task's own deliberate end (an owner cancellation). The
    A4 ordering audits custody before that write, so the durable result the
    inverted cancel floor reads does not exist yet; without this the owner's
    cancel would leave the paid run live until the next periodic sweep. A host
    bound (deadline, reap) passes nothing and keeps sparing the run.

    GR6-4 closes the quiet corner of the same class: a custody
    log that EXISTS but cannot be OPENED used to replay as empty (audits as
    "cleanly reconciled") because ``_iter_rows`` swallows its own ``OSError``
    — the audit now probes readability first and reports the typed
    ``delegated_run_state_unknown:custody_log_unreadable`` marker; an ABSENT
    log stays a positively-established clean state.
    """
    from supervisor.terminal_delivery import RUN_STATE_UNKNOWN_PREFIX

    try:
        from ouroboros.delegate_custody_reconcile import attach_only_gateway
        from ouroboros.delegate_terminal import terminal_reconcile_task

        # A kill boundary attaches and settles; it never starts a daemon or
        # replays a pending invocation (the admitted sweep recovers those).
        audit = terminal_reconcile_task(
            pathlib.Path(q.DRIVE_ROOT), task_id, trigger=trigger,
            deliberate_terminal=deliberate_terminal, gateway_factory=attach_only_gateway,
        )
    except Exception:
        log.warning(
            "Delegated-run open-run audit failed for cancelled %s; run state is UNKNOWN",
            task_id, exc_info=True,
        )
        audit = {
            "task_id": str(task_id or ""), "trigger": str(trigger or ""),
            "outcomes": [],
            "unreconciled": [f"{RUN_STATE_UNKNOWN_PREFIX}:audit_failed"],
            "audit_status": "failed",
        }
    still_open = [str(item) for item in (audit.get("unreconciled") or []) if str(item)]
    audit["unreconciled"] = still_open
    audit_failed = str(audit.get("audit_status") or "") != "ok"
    if not still_open:
        return audit
    log.warning(
        "Cancelled task %s left %d delegated run(s) unreconciled: %s",
        task_id, len(still_open), still_open,
    )
    try:
        q.append_jsonl(
            pathlib.Path(q.DRIVE_ROOT) / "logs" / "events.jsonl",
            {
                "ts": utc_now_iso(),
                "type": "delegated_runs_unreconciled",
                "task_id": task_id,
                "run_ids": still_open,
                **({"flavor": "audit_failed"} if audit_failed else {}),
                "detail": (
                    "the teardown audit itself failed; whether this task holds live "
                    "delegated runs is UNKNOWN until periodic reconciliation settles them"
                    if audit_failed else
                    "cancellation custody left these open: a run may keep working until the custody sweep settles it; an "
                    "`invocation:` item is a start no run answered (outcome unknown), a `patch:` item a patch awaiting its decision"
                ),
            },
        )
    except Exception:
        log.debug("Unreconciled-run disclosure append failed for %s", task_id, exc_info=True)
    return audit


def _reconcile_delegated_runs_on_kill(q: Any, task_id: str) -> List[str]:
    """Back-compat list view of ``_audit_delegated_runs_on_kill``: the still-open
    ids for callers that only thread the delivery-note disclosure."""
    return list(_audit_delegated_runs_on_kill(q, task_id).get("unreconciled") or [])


def _recover_cascade_retry_leaf(q, task_id, intent, outcomes) -> bool:
    """A verified physical retry can outlive the live maps, even with no legacy latch."""
    from ouroboros.cancel_intents import _LATCH_SOURCE, request_cancel
    from supervisor.queue_transitions import settled_status_of
    from supervisor.task_ownership import cascade_retry_leaf

    root = q.DRIVE_ROOT
    try:
        leaf = cascade_retry_leaf(root, task_id)
        if leaf is None:
            return True
        physical = leaf["task_id"]
        if settled_status_of(leaf):
            return _settled_retry_files_ready(q, physical)
        if physical in outcomes:
            return False  # do not add a fifth retry to the ordinary custody sweep
        exact = request_cancel(root, physical, source=_LATCH_SOURCE,
                               reason="physical retry of a stopped tree", latch_cascade_request=intent["request_id"])
        if not exact.get("already_settled"):
            if exact.get("cascade_latch") != intent["request_id"]:
                return False  # Close, an independent Stop or changed authority owns its own replay
            outcomes[physical] = state = q.cancel_task_custody(physical, deliver=False)
            if state not in _CANCEL_TERMINALIZED:
                return False
        return _settled_retry_files_ready(q, physical)
    except Exception:
        log.warning("Cascade retry recovery could not be confirmed for %s", task_id, exc_info=True)
        return False


def _stop_open_tree_runs(q: Any, task_id: str, intent: Optional[Dict[str, Any]]) -> Optional[List[Dict[str, Any]]]:
    """The cascade's verdict over its tree's open delegated runs, before its postcondition.

    A member killed by the sweep cancels its own runs behind the owner's verdict, but a member that
    had already settled spared every run its own end was no verdict for (a provider death, a crash),
    so a settled tree whose only live writer is such a run stays live. The owner's Stop of the tree
    is that verdict: ``stop_tree_runs`` cancels them attach-only, and the settled owners' stored
    custody disclosures are refreshed, as the kill path's fast lane does. A failure is logged and
    judged by the postcondition. The observations go to Logs and to the parked members' own Stops, which
    wait for a session that is ending; None: no order was given, and each of those members gives its own.
    """
    root = pathlib.Path(q.DRIVE_ROOT)
    outcomes = None
    try:
        from ouroboros.delegate_custody_reconcile import stop_tree_runs
        from ouroboros.delegate_terminal import refresh_terminal_reconciliation

        action = (intent or {}).get("followup_stop") or {}
        outcomes = stop_tree_runs(root, task_id, owner_stop=action if action.get("source") in
                                 {"http_cascade", "http_single", "owner", "owner_stop"} else None)
        # A local handshake failure is a new observation here, not new reconciliation work.
        for owner in sorted({str(row.get("task_id") or "") for row in outcomes
                             if not row.get("transport_unavailable") or "stop_intent" in row} - {""}):
            refresh_terminal_reconciliation(root, owner, trigger="kill_path_clear")
    except Exception:
        log.warning("Cascade could not stop the open delegated runs of %s", task_id, exc_info=True)
    return outcomes


# The same observation feeds the ledger and the HTTP incident decision. It belongs to this drive of Stop,
# never to a later pass or a control decision. A hand-back is recorded by its custody branch, not inferred from prose.
class CascadeObservation:
    def __init__(self) -> None:
        self.member_waits: Dict[str, str] = {}
        self.carriers: Dict[str, Tuple[dict, tuple]] = {}
        self.descendants: frozenset[str] = frozenset()
        self.sessions: Optional[List[Dict[str, Any]]] = None  # the engine's answer to this sweep's order to the tree
        self.episode: Optional[Dict[str, Any]] = None

    def witnessed_carrier(self, task_id: str, running: Any) -> str:
        captured = self.carriers.get(task_id)
        return (self.member_waits[task_id] if captured and running is captured[0]
                and _carrier_stamp(running) == captured[1] else "")

    def accounts_for(self, intent: Dict[str, Any]) -> bool:
        """This pass is explained under its own press; a newer press of the same open request changes no fact of it."""
        return self.episode is not None and bool(intent.get("request_id")) and self.episode["request_id"] == intent["request_id"]

    def snapshot_subtree(self, q: Any, task_id: str, intent: dict, cancel_order: List[str], resweep: bool) -> None:
        """A membership change in this drive, in the captured press's Stop timeline. No empty initial snapshot."""
        from ouroboros.cancel_intents import _episode

        descendants = [tid for tid in cancel_order if tid != task_id]
        members = frozenset(descendants)
        if members == self.descendants:
            return
        try:
            q.append_jsonl(pathlib.Path(q.DRIVE_ROOT) / "logs" / "supervisor.jsonl", {
                "ts": utc_now_iso(), "type": "task_cancel_subtree_snapshot", "root_task_id": task_id,
                "cancel_record_id": uuid.uuid4().hex, **_episode(intent),
                "descendant_task_ids": descendants, "descendant_count": len(descendants),
                "resweep": resweep,
            })
            self.descendants = members
        except Exception:
            log.warning("Failed to log the cascade snapshot for %s", task_id, exc_info=True)


def _carrier_stamp(meta: dict) -> tuple:
    return meta.get("phase_generation"), meta.get("attempt"), meta.get("worker_id")


_PRODUCER_WAITS = frozenset({"post_task_synthesis", "review_operation", "review_controller_unverified",
                             "delegated_run", "inline_presence", "inline_executor", "helpers_still_stopping"})
# Best-effort suppression of unchanged diagnostics, not durable state or input to Stop. No I/O under this lock.
_cascade_wait_lock = Lock()
_cascade_waits: OrderedDict = OrderedDict()


def _delegated_wait(outcomes: List[Dict[str, Any]]) -> Tuple[str, str]:
    from ouroboros.delegate_custody import CANCEL_CONFIRMED, CANCEL_REQUESTED

    observed = [row for row in outcomes if row.get("run_id") and row.get("action") != "absent"
                and row.get("outcome") != CANCEL_CONFIRMED and row.get("settled") is not True]
    for label, matches in (
        ("delegated_cancel_refused", lambda row: row.get("control_refused") is True),
        ("delegated_engine_unavailable", lambda row: row.get("transport_unavailable")),
        ("delegated_run_unreadable", lambda row: row.get("action") == "unreadable"),
    ):
        if row := next((row for row in observed if matches(row)), None):
            return label, str(row.get("reason") or "")
    if observed and all(row.get("outcome") == CANCEL_REQUESTED for row in observed):
        return "delegated_run", ""
    return "delegated_stop_unconfirmed", ""


def report_unsettled_cascade(
    q: Any, task_id: str, intent: Optional[Dict[str, Any]], failed: List[str], waiting: str,
    *, run_observations: Optional[List[Dict[str, Any]]] = None,
    observation: Optional[CascadeObservation] = None,
) -> None:
    """A typed diagnostic of the existing postcondition and observations; never an input to settlement."""
    from ouroboros.cancel_intents import _episode, record_cascade_wait

    episode = _episode(intent or {})
    key = (str(q.DRIVE_ROOT), task_id, episode["request_id"])
    cooperative = observation.member_waits if observation else {}
    # A Presence runner outside the queue has no postcondition row; custody witnessed its own stop check.
    if observation is not None and not waiting and failed and all(cooperative.get(tid) == "inline_presence"
                                      and tid not in observation.carriers for tid in failed):
        waiting = "inline_presence"
    if any(tid not in cooperative for tid in failed) or waiting not in _PRODUCER_WAITS or not episode["request_id"]:
        if observation is not None:
            observation.episode = None
        with _cascade_wait_lock:
            _cascade_waits.pop(key, None)  # a later return to the old wait is a transition, not a duplicate
        log.error("Subtree cancellation for %s did not settle (failed=%s, live=%s)", task_id, failed, waiting or "-")
        return
    code, reason = waiting, ""
    if waiting == "delegated_run" or run_observations:
        run_code, run_reason = _delegated_wait(run_observations or [])
        if waiting == "delegated_run" or run_code in {
            "delegated_cancel_refused", "delegated_engine_unavailable", "delegated_run_unreadable",
        }:
            code, reason = run_code, run_reason
    if observation is not None:
        observation.episode = episode
    reading = (episode.get("control_id"), code, reason)
    with _cascade_wait_lock:
        previous = _cascade_waits.pop(key, None)
        _cascade_waits[key] = reading
        if len(_cascade_waits) > 1024:
            _cascade_waits.popitem(last=False)
    if previous != reading:
        record_cascade_wait(q.DRIVE_ROOT, task_id, intent, code, reason=reason)


def _cascade_delivery_row_locked(q: Any, task_id: str) -> Dict[str, Any]:
    """A routing row for a cascade whose ROOT has already left the live maps.

    Caller holds the queue lock. Returns the first live descendant's row (they
    carry the lineage ``chat_id``), or ``{}`` when the subtree is empty too.
    (Moved verbatim from ``task_lifecycle.py`` at its module-size boundary.)
    """
    for task in q.PENDING:
        if isinstance(task, dict) and q._is_descendant_of(task, task_id) and task.get("chat_id") is not None:
            return dict(task)
    for meta in q.RUNNING.values():
        task = meta.get("task") if isinstance(meta, dict) else None
        if isinstance(task, dict) and q._is_descendant_of(task, task_id) and task.get("chat_id") is not None:
            return dict(task)
    return {}


def _finish_captured_chat_turn(
    q: Any, task_id: str, turn: Dict[str, Any], *, intent: Optional[Dict[str, Any]] = None,
    deliver: bool = True, observation: Optional[CascadeObservation] = None,
) -> str:
    """Custody's half of stopping the in-process direct-chat turn: the lane
    arms the cooperative stop and waits its short bound
    (``worker_chat_lane.stop_direct_chat_turn``); custody settles the intent
    against what the turn published, or releases the claim so the sweep
    retries — the HTTP caller then sees 202 pending, never a fabricated
    ``cancelled`` row over a turn that is still running. A turn that ENDED
    without publishing a terminal (the lane's error path writes none) takes
    the same miss finalizer a pooled task does — ``cancelled`` with the
    reconstructed cost — so a "successful" stop can never leave a ``running``
    row that no control can reach again. A turn that was already gone before
    the stop could be armed is the pooled lane's ``already_settled`` — unless
    its paid post-task synthesis is still billing on the in-process worker
    (``turn`` is then None): the claim is released with the typed "still
    live" error so the durable immediate intent stays open for the
    pipeline's per-stage gate, and the sweep settles ``already_settled``
    once the worker drops its in-flight key."""
    from supervisor.task_lifecycle import (
        CANCEL_FAILED, SETTLED_ALREADY, _release_intent_claim, _settle_intent,
    )
    from supervisor.worker_chat_lane import (
        DIRECT_TURN_STOP_GONE, DIRECT_TURN_STOP_LIVE, stop_direct_chat_turn,
    )
    from ouroboros.post_task_checkpoint import post_task_synthesis_in_flight
    from ouroboros.task_results import load_task_result
    from ouroboros.task_status import SETTLED_STATUSES

    outcome = (
        DIRECT_TURN_STOP_GONE if turn is None
        else stop_direct_chat_turn(task_id, turn, deliver=deliver)
    )
    if outcome == DIRECT_TURN_STOP_LIVE:
        _release_intent_claim(
            q, task_id, error="direct chat turn has not reached its next step yet",
            intent=intent, waiting_for="direct_turn",
        )
        return CANCEL_FAILED
    if post_task_synthesis_in_flight(q.DRIVE_ROOT, task_id):
        if observation is not None:
            observation.member_waits[task_id] = "post_task_synthesis"
        _release_intent_claim(
            q, task_id, error="post-task synthesis of the direct chat turn is still running",
            intent=intent, waiting_for="post_task_synthesis",
        )
        return CANCEL_FAILED
    from supervisor.active_activity import get_direct_activity_registry

    if get_direct_activity_registry().get(task_id) is not None:
        # Closed admission is not completion: preparation/teardown keeps the actor
        # until its runner exits, observing the durable Stop through task control.
        _release_intent_claim(q, task_id, error="direct activity still owns work", intent=intent)
        return CANCEL_FAILED
    stored = load_task_result(q.DRIVE_ROOT, task_id) or {}
    if str(stored.get("status") or "") not in SETTLED_STATUSES:
        return _finalize_cancel_intent_on_miss(q, task_id, intent=intent, deliver=deliver)
    _settle_intent(q, task_id, outcome=SETTLED_ALREADY,
                   detail=str(stored.get("status") or ""), intent=intent)
    return CANCEL_ALREADY_SETTLED if outcome == DIRECT_TURN_STOP_GONE else CANCEL_CANCELLED


def finish_in_process_turn(q: Any, task_id: str, turn: Optional[Dict[str, Any]], row: Dict[str, Any], *,
                           intent: Optional[Dict[str, Any]] = None, deliver: bool = True,
                           runner_owned: bool = False, observation: Optional[CascadeObservation] = None) -> Optional[str]:
    """Custody of a task no queue map holds but this process runs, else ``None``: a direct chat turn or its
    billing synthesis takes ``_finish_captured_chat_turn``. An inline Presence turn the census witnesses or
    cannot rule out (``presence_execution_witness``) reads this open intent and its runner writes the terminal
    (#2012); custody never writes that row: it releases the claim (an unreadable census recorded as unknown)
    and settles the intent once the row settles (``cancelled`` only for this request); an absent turn: None.
    A pooled author whose Stop custody left to its runner (``runner_owned``, ``runner_takes_stop``) is held the
    same way, and while its row is unsettled it never reaches the miss lane, whose cancelled write would land
    beside a worker that may still run: the next pass reads it again (#2566)."""
    from ouroboros.post_task_checkpoint import post_task_synthesis_in_flight
    from ouroboros.presence_runner import presence_execution_witness
    from supervisor.queue_transitions import settled_status_of
    from supervisor.task_lifecycle import SETTLED_ALREADY, _release_intent_claim, _settle_intent
    from supervisor import workers
    if turn is not None or workers.get_direct_chat_agent(task_id) is not None or post_task_synthesis_in_flight(q.DRIVE_ROOT, task_id):
        return _finish_captured_chat_turn(q, task_id, turn, intent=intent, deliver=deliver, observation=observation)
    carried = isinstance(owner := (row or {}).get("execution_owner"), dict) and owner.get("kind") == "presence"
    if not (carried or runner_owned):
        return None
    # Capture the pooled carrier before asking for its witness. A handoff before the postcondition
    # must not let the previous carrier's observation excuse a different active worker.
    carrier = q.RUNNING.get(task_id) if runner_owned and observation is not None else None
    stamp = _carrier_stamp(carrier) if isinstance(carrier, dict) else None
    live = presence_execution_witness(task_id, drive_root=pathlib.Path(q.DRIVE_ROOT))
    current = _load_result_row(q, task_id) or row  # read after the witness: an end in between is settled
    if not (settled := settled_status_of(current)):
        if live is False and carried:
            return None
        # The Stop stays pending, recorded as what it is.
        if live is None:
            error = "Presence liveness unknown: its author census is unreadable"
        elif live:
            error = "Presence turn has not reached its next stop check"
        else:  # the pooled author left its census before its terminal: the next pass reads its worker again
            error = "Presence author no longer witnessed before its terminal"
        waiting_for = "inline_presence" if live is True else ""
        if waiting_for and observation is not None:
            observation.member_waits[task_id] = waiting_for
            if stamp is not None:
                observation.carriers[task_id] = (carrier, stamp)
        _release_intent_claim(q, task_id, intent=intent, error=error, waiting_for=waiting_for)
        return CANCEL_FAILED
    stopped = (settled == "cancelled" and bool(intent) and isinstance(origin := current.get("cancel_origin"), dict)
               and origin.get("request_id") == intent.get("request_id"))
    _settle_intent(q, task_id, outcome="cancelled" if stopped else SETTLED_ALREADY, detail=settled, intent=intent)
    return CANCEL_CANCELLED if stopped else CANCEL_ALREADY_SETTLED


def runner_takes_stop(q: Any, task_id: str, row: Any) -> bool:
    """A live Presence turn's Stop is its runner's wherever it runs (#2012), the conversation lane's carrier
    included, and so is a moved text turn's author a pool worker continues (#2566: a Resume or a restart's return
    stamps its row ``pooled``; it reads its own Stop, ``owner_stop.runner_reads_stop``): custody never captures or
    kills a carrier whose author the census positively witnesses, and ``finish_in_process_turn`` keeps the Stop
    pending until the runner's next stop check writes the terminal. Read before Q; an author that cannot be
    witnessed takes the ordinary capture and kill, and saved work the queue holds takes the queue's cancel."""
    from ouroboros.presence_carrier import moved_text_turn
    from ouroboros.presence_runner import presence_execution_witness
    from supervisor.queue_transitions import settled_status_of

    owner = row.get("execution_owner") if isinstance(row, dict) else None
    carried_saved = (isinstance(owner, dict) and owner.get("kind") == "pooled" and not settled_status_of(row)
                     and moved_text_turn(q.DRIVE_ROOT, task_id, row.get("metadata")))
    return ((live_presence_row(row) or carried_saved)
            and presence_execution_witness(task_id, drive_root=pathlib.Path(q.DRIVE_ROOT)) is True)


def live_presence_row(row: Any) -> bool:
    """An unsettled row a live Presence turn owns: its runner settles it, not cancel custody. A moved turn's
    saved work the queue keeps (``presence_recovery.queue_kept``) is the queue's, as any queued row."""
    from ouroboros.presence_recovery import queue_kept
    from supervisor.queue_transitions import settled_status_of

    owner = row.get("execution_owner") if isinstance(row, dict) else None
    return (isinstance(owner, dict) and owner.get("kind") == "presence" and not settled_status_of(row)
            and not queue_kept(row))


def _open_ordinary_runs(root: pathlib.Path, task_id: str) -> set[str]:
    """The gone author's own runs that custody still holds open. Finishing normally also closes one; an unread author
    verdict is not enough to speak for a review panel or a lookup-only recovered start."""
    from ouroboros.delegate_custody_current import task_snapshot

    return {run.run_id for run in task_snapshot(root, task_id)["runs"].values()
            if not run.settled and not run.review_owned and run.resume_start_state is None}


def _stop_bound_runs_after_copyback_failure(q: Any, task_id: str, intent: Optional[Dict[str, Any]]) -> None:
    """A claimed Stop can reach the gone author's own runs without deciding its result."""
    from ouroboros import cancel_intents as ci
    from ouroboros.delegate_custody_reconcile import reconcile_task_runs
    from ouroboros.task_results import STATUS_CANCELLED

    try:
        root = pathlib.Path(q.DRIVE_ROOT)
        # Recheck after copy-back's wait; an obsolete claim or any live/unknown owner grants nothing here.
        current = ci.active_intent(root, task_id, strict=True) if intent else None
        if (not current or current["state"] != ci.INTENT_CLAIMED
                or any(current.get(key) != intent.get(key) for key in ("request_id", "generation"))
                or q.task_has_live_ownership(task_id)):
            return
        run_ids = _open_ordinary_runs(root, task_id)
        if run_ids:
            reconcile_task_runs(root, task_id, deliberate_terminal=STATUS_CANCELLED, run_ids=run_ids)
    except Exception:
        log.warning("Could not reconcile bound runs while copy-back for %s is pending", task_id, exc_info=True)


_OUTBOX_WAITS: Dict[str, dict] = {}  # task id -> since when its outbox could not be read (``outbox_read``)


class MissCopybackPending(RuntimeError):
    """An addressed file recovery whose proof is still owed (messages contain no paths)."""


class PriorExitPending(MissCopybackPending):
    def __init__(self, pool):
        super().__init__("prior execution ownership unconfirmed")
        self.pool = pool


def _require_split_exit(root, task_id):
    from ouroboros.queue_observation import prior_workers_ended
    from supervisor import queue

    # A providerless host can prove exit before it has any queue to dispatch from.
    # Once initialized, the new queue must also prove absence on a miss.
    if not queue.INITIALIZED:
        pool = queue.prior_pool(root)
        if pool is not None and pool.owned_here() and not pool.ended.is_set():
            raise PriorExitPending(pool)
    ended = prior_workers_ended(root)
    if ended is False or (ended and queue.INITIALIZED and queue.task_settlement_liveness(task_id) is not False):
        raise MissCopybackPending("prior execution ownership unconfirmed")


def resume_split_stops(q, prior_exit, holding):
    """Publish the handoff before reading active Stops. A later release sees it and retries itself."""
    from ouroboros.cancel_intents import SPLIT_EXIT_WAIT, active_intents

    with q._queue_lock:
        pool = q.prior_pool()
        if q.INITIALIZED or pool is None or pool.ended is not prior_exit or not prior_exit.is_set():
            return
        pool.providerless_hold = holding
    for task_id, row in active_intents(pool.root, disclose_corruption=True).items():
        if not holding():
            break
        if SPLIT_EXIT_WAIT in row:
            _retry_split_stop(q, pool, task_id, row)


def _single_split_stop(row):
    from ouroboros.cancel_intents import SCOPE_SINGLE, STOP_POLICY_IMMEDIATE, conditional_park_close, stop_policy
    from supervisor.ended_work_helpers import closes_only_parked_row

    return (row.get("scope") == SCOPE_SINGLE and stop_policy(row) == STOP_POLICY_IMMEDIATE
            and not (conditional_park_close(row) or closes_only_parked_row(row) or row.get("cascade_latch")))


def _retry_split_stop(q, pool, task_id, intent):
    """Only one driver can take the handoff. claim_intent checks its mark and any live owner under lock."""
    with q._queue_lock:
        if q.INITIALIZED or pool is None or pool is not q.prior_pool():
            return CANCEL_FAILED
        holding = pool.providerless_hold
    request_id, generation = intent.get("request_id"), intent.get("generation")
    if (holding is None or not isinstance(request_id, str) or not request_id
            or type(generation) is not int or generation < 1):
        return CANCEL_FAILED

    def still_owed(row):
        return (row.get("task_id") == task_id and row.get("request_id") == request_id
                and type(row.get("generation")) is int and row["generation"] == generation
                and _single_split_stop(row)
                and not q.INITIALIZED and q.prior_pool() is pool and pool.ended.is_set()
                and pool.providerless_hold is holding and holding())

    try:
        if not holding() or q.prior_worker_exit(q.DRIVE_ROOT) is not pool.ended:
            return CANCEL_FAILED
        return q.cancel_task_custody(task_id, split_retry=still_owed)
    except Exception:
        log.warning("Could not retry early Stop for %s", task_id, exc_info=True)
        return CANCEL_FAILED


def _copy_back_on_miss(q, task_id, current, intent, stamp, *, verify_only=False):
    """Recover the stopped attempt's files, or verify that another custodian already recovered them."""
    from ouroboros.cancel_intents import claimed_cascade
    from ouroboros.cancel_retry_lineage import retry_root_shape, validated_retry_root
    from ouroboros.confined_files import physical_path
    from ouroboros.headless import (
        _startup_child_drive, adopt_child_drive, prepare_terminal_task_files, terminal_task_files_ready,
    )
    from ouroboros.obligations import capture_gap_owes_debt
    from ouroboros.task_custody import child_layout_owner
    from ouroboros.task_results import (
        STATUS_RUNNING, STATUS_SCHEDULED, cancellation_blocks_child_result, load_task_result, task_result_ended,
    )
    from ouroboros.terminal_time import execution_owner_attempt, same_drive

    root = pathlib.Path(q.DRIVE_ROOT)
    if cancellation_blocks_child_result(current):
        return current  # do not re-open a confirmed cancellation to read or capture a producer
    child = str(current.get("child_drive_root") or "").strip()
    ended = task_result_ended(current)
    retry = retry_root_shape(task_id, current)["is_retry_root_attempt"]
    unmirrored_retry = not child and retry and (ended or current["status"] in {STATUS_SCHEDULED, STATUS_RUNNING})
    # With a same-id retry the last start can still say "interrupted". Stop
    # suppresses the saved successor, leaving only the pool's handoff and card.
    unmirrored = not child and not retry and not ended
    file_debt = ended and not terminal_task_files_ready(root, current, current)
    if not (unmirrored or unmirrored_retry or file_debt):
        if not child or ended:
            return current if ended else None
        if verify_only:
            raise MissCopybackPending("terminal source or file receipt still unconfirmed")
        if same_drive(child, root) is not True:
            # A mirrored start locates the worker. It can still publish an ending.
            _require_split_exit(root, task_id)
        adopted = adopt_child_drive(root, pathlib.Path(child), task_id, strict_source=True)
        # Adoption returns the canonical row observed or committed under custody. A ready
        # ending from the addressed drive needs no second, independently contended read.
        if adopted and terminal_task_files_ready(root, {**adopted, "id": task_id, "drive_root": child}, adopted):
            return adopted
        adopted, adopted_stamp = load_task_result(root, task_id, strict=True, signed=True)
        if not adopted:
            raise MissCopybackPending("result disappeared during adoption")
        if task_result_ended(adopted) and not terminal_task_files_ready(root, adopted, adopted):
            return _copy_back_on_miss(q, task_id, adopted, intent, adopted_stamp)
        return adopted

    from ouroboros.store import open_store
    from ouroboros.task_store import signature
    from ouroboros.workspace_capture_result import restored_store_spellings

    with open_store(root, write=False) as txn:
        if signature(root, task_id, txn=txn) != stamp:
            raise MissCopybackPending("result changed before file recovery")
        debt = txn.get_row("pending_drives", task_id)
        predecessor = ""
        if retry and (debt is not None or child):
            predecessor = (claimed_cascade(root, txn, task_id, intent)["task_id"] if intent.get("cascade_latch")
                           else validated_retry_root(root, task_id, txn=txn, legacy_pair=True)[0])
            if not predecessor:
                raise MissCopybackPending("retry lineage unproven")
    if unmirrored_retry:
        if debt is None:
            if not file_debt:
                return current if ended else None  # no recorded handoff
            unmirrored_retry = False  # the canonical workspace may still owe its own capture
        elif (not isinstance(debt, dict) or debt.get("task_id") != task_id or debt.get("discovery_only") or debt.get("capture_only")
                or not (debt.get("execution_drive_root") if debt.get("handoff") else debt.get("drive_root"))
                or bool(debt.get("handoff")) != bool(debt.get("execution_drive_root"))):
            if not (isinstance(debt, dict) and ended and debt.get("capture_only")
                    and not (debt.get("drive_root") or debt.get("execution_drive_root"))):
                raise MissCopybackPending("retry execution placement unproven")
            unmirrored_retry = False  # a capture-only row locates no separate producer
    if unmirrored:
        if debt is not None and (debt.get("task_id") != task_id
                or bool(debt.get("handoff")) != bool(debt.get("execution_drive_root"))):
            raise MissCopybackPending("incomplete execution handoff")
        if not (debt or current.get("drive_root") or current.get("headless_child_drive_root")):
            return None
    spellings = restored_store_spellings(root)
    selected = _startup_child_drive(root, current, debt)
    if unmirrored and selected is not None:
        local = same_drive(selected, root)
        if local is None:
            raise MissCopybackPending("execution drive identity unconfirmed")
        if local:
            return None
    if unmirrored_retry and selected != _startup_child_drive(root, {}, debt):
        raise MissCopybackPending("retry result and recorded handoff disagree on placement")
    split = selected is not None and selected != spellings[0]
    if (split and (not selected.is_relative_to(spellings[0])
                   or child_layout_owner(selected.relative_to(spellings[0]).parts) not in {task_id, predecessor} - {""})
            or child and selected != physical_path(spellings, child)):
        raise MissCopybackPending("execution drive does not match the stopped attempt")
    task = {**current, "id": task_id, **({"drive_root": str(selected)} if selected is not None else {})}
    if not split and not ended:
        return None  # no separate producer; the canonical result is checked again before settlement
    if ended and terminal_task_files_ready(root, task, current) and not capture_gap_owes_debt(current, debt):
        return current
    if verify_only:
        raise MissCopybackPending("terminal source or file receipt still unconfirmed")
    if not ended:
        _require_split_exit(root, task_id)
    if unmirrored:
        from supervisor.ended_work_helpers import recover_split_ending

        return recover_split_ending(root, task, observed=(current, debt))
    source_recovery = "terminal"
    if unmirrored_retry and split:
        attempt = current.get("task_attempt")
        mark = current.get("admitted_dispatch_attempt", attempt)
        owner = current.get("execution_owner")
        if (current["status"] == STATUS_SCHEDULED and attempt is None and owner is None
                and not debt.get("handoff") and not debt.get("capture_started")
                and ("admitted_dispatch_attempt" not in current or type(mark) is int and mark >= 1)):
            # The old RUNNING mirror could fail after recording placement. An admission mark
            # is not the missing attempt witness: only an empty, readable source can settle Stop.
            source_recovery = "absent_only"
        elif (type(attempt) is not int or attempt < 0 or type(mark) is not int or mark != attempt
                or current["status"] == STATUS_RUNNING and (not isinstance(owner, dict) or owner.get("kind") != "pooled")
                or owner is not None and execution_owner_attempt(task_id, owner) != attempt):
            raise MissCopybackPending("retry handoff locates the drive but proves no physical attempt")
        elif not ended:
            source_recovery = "terminal_or_absent"
    if q.task_has_live_ownership(task_id):
        raise MissCopybackPending("terminal file producer still owns work")
    prepared = prepare_terminal_task_files(root, task, startup_result=current, startup_debt=debt,
                                           source_recovery=source_recovery)
    if prepared.get("terminal_source_absent") is True:
        return None  # the producer is gone and its exact source has no current terminal
    if source_recovery == "absent_only":
        raise MissCopybackPending("retry handoff proves no physical attempt and source absence is unconfirmed")
    if ended and prepared["terminal_source_present"] is False:
        # The read found no terminal ending and the producer is gone: nothing to copy, and the drive keeps its own debt.
        # An ordinary run the gone author left holds the Stop; a claimed pass refused here then tries to stop it.
        if _open_ordinary_runs(root, task_id):
            raise MissCopybackPending("an ordinary delegated run is still open")
        return current
    if prepared["error"] or not terminal_task_files_ready(root, task, prepared["result"]):
        raise MissCopybackPending("terminal source or file receipt still unconfirmed")
    return prepared["result"]


def _settled_retry_files_ready(q, physical) -> bool:
    from ouroboros.task_results import load_task_result, task_result_ended

    current, stamp = load_task_result(q.DRIVE_ROOT, physical, strict=True, signed=True)
    if not task_result_ended(current):
        return False
    # Raises unless the files are ready, or none are owed and the gone author left no ordinary run open.
    _copy_back_on_miss(q, physical, current, {}, stamp)
    return True


def failed_cancel_is_resolved(q, task_id):
    """A concurrent teardown may close a refusal, but a terminal checkpoint alone cannot."""
    from ouroboros.cancel_retry_lineage import retry_root_shape
    from ouroboros.headless import terminal_task_files_ready
    from supervisor.queue_transitions import task_has_live_ownership
    from supervisor.task_ownership import TaskOwnershipRead

    reads = TaskOwnershipRead(q.DRIVE_ROOT)
    try:
        row = reads.load(task_id)
        if not terminal_task_files_ready(reads.root, row, row) or task_has_live_ownership(task_id, ownership=reads):
            return False
        if retry_root_shape(task_id, row)["is_retry_root_attempt"]:
            # An early terminal may omit its inherited producer. Confirm the same proof as custody without adopting.
            _copy_back_on_miss(q, task_id, row, {}, reads.stamps[task_id], verify_only=True)
        return True
    except Exception:
        log.warning("Could not confirm teardown of %s", task_id, exc_info=True)
        return False


def _deliver_settled_stop(q, task_id, status, unreconciled, *, deliver):
    """Refresh even for a quiet Stop. Only the current row can owe the answer and its custody notice."""
    from ouroboros.task_results import load_task_result

    confirmed: List[str] = []
    try:
        from ouroboros.delegate_terminal import refresh_terminal_reconciliation

        root = pathlib.Path(q.DRIVE_ROOT)
        # The refresh reads this task's own custody after the result and cost it compares with; a snapshot taken
        # here would be older and could overwrite a disclosure a sweep published in between.
        refresh_terminal_reconciliation(root, task_id, trigger="kill_path_clear", confirmed=confirmed,
                                        addressed_snapshot=True)
    except Exception:
        log.debug("Custody-disclosure refresh failed for %s", task_id, exc_info=True)
    if not deliver:
        return True
    # The caller releases its claim on a read failure. An empty row would retire an unseen answer.
    current = load_task_result(q.DRIVE_ROOT, task_id, strict=True)
    if not current or current.get("status") != status:
        raise MissCopybackPending("settled result changed before delivery")
    # A concurrent sweep may change the disclosure between refresh and delivery. Use the row that owns the
    # answer after a confirmed audit; a failed audit cannot withdraw the earlier warning.
    owed = list(current.get("delegated_runs_unreconciled") or []) if confirmed else list(unreconciled)
    return _deliver_on_miss(q, task_id, current, status, unreconciled_runs=owed)


def _finalize_cancel_intent_on_miss(
    q: Any, task_id: str, *, intent: Optional[Dict[str, Any]] = None, deliver: bool = True,
) -> str:
    """Neither queued nor running: settle an open cancel intent (or a legacy
    ``cancel_requested`` latch file) as cancelled with reconstructed cost.

    Three things this lane must NOT do. It must not invent a task: an intent for
    an id with no result may still be in a saved queue. Once absence is proved,
    settle ``not_found`` instead of fabricating a ``cancelled`` row. It must not take a row whose
    execution owner is a live Presence turn (no supervisor map knows it): that
    settles ``not_found`` too, the row untouched. And it must not bury a child
    that finished: reconcile its verified drive and file debt before the cancelled write.
    Nor does a direct restore fence bury an answer the host already owes or delivered under cancel text and a
    "no salvageable output" notice: that attempt is finalized from the answer.
    """
    from ouroboros.cancel_intents import SCOPE_CASCADE, SETTLED_NOT_FOUND, SPLIT_EXIT_WAIT
    from supervisor.queue_publication import saved_queue_blocks_absence
    from supervisor.queue_transitions import settled_status_of, single_stop_miss_queue_blocked
    from supervisor.task_lifecycle import (
        SETTLED_ALREADY,
        _active_intent,
        _recover_stranded_reaping_slot,
        _release_intent_claim,
        _settle_intent,
    )

    from ouroboros.task_results import (
        STATUS_CANCEL_REQUESTED, STATUS_CANCELLED, load_task_result,
        task_result_ended, write_task_result,
    )

    try:
        active = dict(intent or {})
        if not active:
            active = _active_intent(q, task_id)
        existing, stamp = load_task_result(q.DRIVE_ROOT, task_id, strict=True, signed=True)
        existing = existing or {}
        legacy_latch = str(existing.get("status") or "") == STATUS_CANCEL_REQUESTED
        if not active and not legacy_latch:
            return CANCEL_NOT_FOUND
        if not existing:
            # The tree owns its root miss and the summary. The scope CAS also
            # returns a matching member claim if a single Stop widened meanwhile.
            cascade = active.get("scope") == SCOPE_CASCADE
            if not cascade and single_stop_miss_queue_blocked(task_id):
                _release_intent_claim(q, task_id, error="queue custody unresolved after Stop miss", intent=intent)
                return CANCEL_FAILED
            settled = _settle_intent(q, task_id, outcome=SETTLED_NOT_FOUND,
                                     detail="no durable task result for this id", intent=intent)
            return CANCEL_NOT_FOUND if cascade or settled else CANCEL_FAILED
        kept = (q.RUNNING.get(task_id) or {}).get("retained_for_boot")  # its author is dead, and the next start returns it
        if live_presence_row(existing) and not kept:
            if saved_queue_blocks_absence():  # this start still owes its restore: a turn that comes back may stand there
                _release_intent_claim(q, task_id, error="queue custody unresolved after Stop miss", intent=intent)
                return CANCEL_FAILED
            # A live Presence turn runs on its own thread outside every supervisor
            # map: nothing here can capture it, and a cancelled write would only
            # strand a turn that keeps spending. The row stays its runner's and
            # the Stop answers "not active", as it did before intent-first minting.
            _settle_intent(q, task_id, outcome="not_found",
                           detail="execution owned by a live Presence turn", intent=intent)
            return CANCEL_NOT_FOUND
        # A concurrent custody attempt may have captured this task between our
        # own capture miss and here (the pending double-settle probe). If the
        # live claim is no longer ours, it owns the settle — refuse and let it,
        # or the watchdog, finish.
        current = _active_intent(q, task_id)
        if (
            intent
            and current
            and str(current.get("request_id") or "") == str(intent.get("request_id") or "")
            and int(current.get("generation") or 0) != int(intent.get("generation") or 0)
        ):
            log.warning(
                "Cancel finalize-on-miss for %s yielded to a newer custody claim", task_id,
            )
            return CANCEL_FAILED
        # Completion wins on the split-drive lane, including verified boot file debt.
        try:
            saved = _copy_back_on_miss(q, task_id, existing, active, stamp)
            if saved is None:
                # As on the healthy miss path, re-read canonical truth before deciding what the Stop still owns.
                saved, now = load_task_result(q.DRIVE_ROOT, task_id, strict=True, signed=True)
                if not saved:
                    raise MissCopybackPending("result disappeared before custody audit")
                if now != stamp:
                    from ouroboros.task_results import task_result_ended

                    if task_result_ended(saved):
                        saved = _copy_back_on_miss(q, task_id, saved, active, now)
            existing = saved
        except Exception:
            # Unknown is not a verdict for panel-owned or lookup-only runs.
            _stop_bound_runs_after_copyback_failure(q, task_id, intent)
            raise
        # GR5-3: neither queued nor running — the worker is gone, but its
        # delegated runs may still be live; audit custody like the kill path
        # and thread the disclosure into every miss-lane delivery below.
        # Read after child copyback: only an unsettled task will receive our
        # cancelled write. An existing terminal keeps its own custody verdict.
        settled = settled_status_of(existing)
        audit = _audit_delegated_runs_on_kill(
            q, task_id, **({} if settled else {"deliberate_terminal": STATUS_CANCELLED}),
        )
        unreconciled = list(audit.get("unreconciled") or [])
        if settled:
            _recover_stranded_reaping_slot(q, task_id, active)
            owed_ok = _deliver_settled_stop(q, task_id, settled, unreconciled, deliver=deliver)
            _settle_or_reopen_intent(q, task_id, owed_ok=owed_ok, intent=intent,
                                     outcome=SETTLED_ALREADY, detail=settled)
            return CANCEL_ALREADY_SETTLED
        from supervisor.ended_work_helpers import save_before_stop, sessions_ending

        note, text, path, captured = save_before_stop(q, existing, task_id, told=sessions_ending(audit))
        if captured != "never_started":  # that look wrote what it found on the row the cancelled write keeps it from
            existing = load_task_result(q.DRIVE_ROOT, task_id, strict=True) or existing
        cost_fields = _reconstructed_cost_fields(q, task_id, existing)
        from ouroboros.store import StoreBusy, acquisition_budget
        from ouroboros.working_checkpoint import adopt_registered_answer, registered_answer
        from supervisor.task_reaper import _deferred_reap_jobs
        from supervisor.worker_health import outbox_read
        registry_root = pathlib.Path(existing.get("budget_drive_root") or q.DRIVE_ROOT)
        # A direct restore fence keeps a positively held answer, like dead-worker recovery and by the same one read: a
        # refused one returns the claim. Other cancel paths (including pooled restore) keep their existing outcome.
        owner, registry = existing.get("execution_owner"), None
        adopt = isinstance(owner, dict) and owner.get("kind") == "direct" and bool(shutdown_cancel_text(active))
        if adopt:
            registry = outbox_read(_OUTBOX_WAITS.setdefault(task_id, {}), registry_root)
            _OUTBOX_WAITS.pop(task_id, None)
            adopt = registered_answer(registry_root, task_id, registry=registry).get("basis") in {
                "owed", "exhausted", "delivered"}
        if not deliver and not adopt and text and not path:  # the cascade owes the message
            _release_intent_claim(q, task_id, error="cascade salvage not preserved", intent=intent)
            return CANCEL_FAILED
        adopted: Optional[Dict[str, Any]] = None
        fresh_child = False

        def observe_transition(current: Dict[str, Any], fields: Dict[str, Any]) -> Dict[str, Any]:
            nonlocal fresh_child
            # An identical status can be enriched; the transaction's preimage distinguishes that from settling.
            fresh_child = bool(current.get("parent_task_id")) and not task_result_ended(current)
            return fields

        # Under Q the health tick hands a retained reap back to its reaper wholly before or after
        # this write: an idle one replays over it; one out for its replay keeps the slot and the write.
        try:
            with acquisition_budget(0), q._queue_lock:
                retained = [job for job in _deferred_reap_jobs if str(job.get("task_id") or "") == task_id]
                replaying = any(job.get("_replaying") for job in retained)
                if not replaying and adopt:
                    adopted = adopt_registered_answer(q.DRIVE_ROOT, existing, task_id, cause="app_stop",
                                                      attempt=int(existing.get("task_attempt") or 0),
                                                      registry_root=registry_root, registry=registry)
                if not replaying and not adopted:
                    stored = write_task_result(
                        q.DRIVE_ROOT, task_id, STATUS_CANCELLED, _field_projector=observe_transition,
                        **_cascade_result_guard(q, task_id, intent),
                        **_cancel_result_fields(
                            existing, existing=existing, **cost_fields,
                            **_intent_outcome_fields(active),
                            # R2/R4: the audited list AND its envelope ride this single
                            # cancelled write — a clean audit clears a stale stored list.
                            **_custody_disclosure_fields(audit),
                            result=_miss_lane_cancel_text(active) + note, artifact_capture=captured,
                        ),
                    )
        except StoreBusy:  # Q never waits on the store: the open intent returns to the watchdog
            _release_intent_claim(q, task_id, error="result store contended under the queue lock", intent=intent)
            return CANCEL_FAILED
        if replaying:  # the open intent returns to the watchdog, as for any reaper-owned slot
            _release_intent_claim(q, task_id, error="slot owned by the reaper's replay", intent=intent)
            return CANCEL_FAILED
        if adopted:  # published like dead-worker recovery's adoption: no cancel text, no "no output" notice
            if not retained:
                from supervisor import workers
                from supervisor.task_reaper import _finish_self_finalized_task
                from supervisor.worker_health import terminal_task_metadata

                _finish_self_finalized_task(q, workers, existing, task_id, str(existing.get("type") or "task"),
                                            str(adopted.get("status") or ""), adopted,
                                            terminal_task_metadata(existing.get("metadata")), unreconciled)
            _settle_intent(q, task_id, outcome=SETTLED_ALREADY, detail="registered_answer_finalized", intent=intent)
            q.persist_queue_snapshot(reason="cancel_finalize")
            return CANCEL_ALREADY_SETTLED
        stored_status = str((stored or {}).get("status") or "")
        if stored_status != STATUS_CANCELLED:
            # The monotonic guard refused: something settled it while we worked.
            from ouroboros.headless import terminal_task_files_ready

            if not terminal_task_files_ready(q.DRIVE_ROOT, stored or existing, stored):
                raise MissCopybackPending("concurrent completion still owes terminal files")
            owed_ok = not deliver or _deliver_on_miss(q, task_id, stored or existing, stored_status,
                                       unreconciled_runs=unreconciled)
            _settle_or_reopen_intent(q, task_id, owed_ok=owed_ok, intent=intent,
                                     outcome=SETTLED_ALREADY, detail=stored_status)
            return CANCEL_ALREADY_SETTLED
        # GR2-4 ordering: the delivery seam registers the answer as OWED before
        # the intent settles — a crash between the two replays instead of losing
        # both the watchdog trigger and the answer. GR4-1: an unowed answer
        # reopens the intent; the publication below still proceeds — the
        # terminal truth is on disk.
        owed_ok = not deliver or _deliver_on_miss(q, task_id, stored or existing, STATUS_CANCELLED,
                                   unreconciled_runs=unreconciled)
        _settle_or_reopen_intent(q, task_id, owed_ok=owed_ok, intent=intent,
                                 outcome="cancelled", detail="finalized on miss")
        # A reap the reaper retains (its slot, its replay) publishes this terminal once, on that replay.
        if not retained:
            # This is the first publication of a new child result, not evidence of when its work ended.
            q._emit_cancel_task_done(with_terminal_parent(existing, stored), task_id, cost_fields=cost_fields,
                                     published_at=utc_now_iso() if fresh_child else None)
        q.persist_queue_snapshot(reason="cancel_finalize")
        return CANCEL_CANCELLED
    except Exception as exc:
        log.debug("Cancel finalize-on-miss failed for %s", task_id, exc_info=True)
        cause = str(exc) if isinstance(exc, MissCopybackPending) else type(exc).__name__
        wait = isinstance(exc, PriorExitPending) and deliver and _single_split_stop(intent or {})
        _release_intent_claim(q, task_id, error=f"finalize-on-miss failed: {cause}", intent=intent,
                              waiting_for=SPLIT_EXIT_WAIT if wait else "")
        if wait:
            return _retry_split_stop(q, exc.pool, task_id, intent)
        return CANCEL_FAILED
