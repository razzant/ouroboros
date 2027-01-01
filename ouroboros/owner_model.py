"""The task document owns primary and tier even between acknowledgement and checkpoint; the queue mirrors it under Q. Mail only triggers a reread,
so a late one cannot undo a newer act. A tier act (``owner_processing``, ``metadata.processing``) keeps route, fallback and wait; a model act, the tier."""
from __future__ import annotations

import copy
import time
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, Mapping, NamedTuple

from ouroboros import route_choice, task_results
from ouroboros.lead_fact import (CITING, PROCESSING_WORDS as PROCESSING_WORDS, current_processing_target,
                                 processing_fact_words, processing_fields, project_lead, requested_return, work_processing_target)
from ouroboros.model_slots import ACCELERATED_TIERS, local_lane_label
from ouroboros.route_choice import PROCESSING_KEY
from ouroboros.route_rules import APPROVAL_KEY, INTENT_KEY, LOCAL_KEY, SOURCE as RULES_SOURCE, keeps_local, owner_chose
from ouroboros.settings_tier_boot import defer_new_work_choice, defer_work_model
from ouroboros.task_carrier import is_live_call, owner_wait_surface
from ouroboros.terminal_time import captured_task_attempt, execution_owner_attempt, first_launch_continued, source_task_attempt
from ouroboros.utils import utc_now_iso


class ModelActRefused(ValueError):
    def __init__(self, code: str, status: int = 409, message: str = "", *, successor: str = ""):
        words = {"model_control_busy": "This work is busy. Try again in a moment.",
                 "model_choice_changed": "A newer choice may have been made. Check both choices before retrying."}
        super().__init__(message or words.get(code) or code.replace("_", " "))
        self.code, self.status, self.successor = code, status, successor


_PRIMARY_CHOICES = {"set", "follow", "keep"}
_FALLBACK_ACTIONS = {"keep", "return", "wait"}
_WORK_SOURCES = ("owner", *route_choice.CITED_LEAD_SOURCES)


def matches_fallback(fact: Mapping, body: Mapping) -> bool:
    """Check the card before showing a recipient and again at the write. Older cards bind only the preview."""
    shown = body.get("if_fallback")
    return (fact.get("basis") == "fallback" and bool(fact.get("model"))
            and (shown is None or all(shown.get(k) == fact.get(k) for k in ("model", "use_local", "role")))
            and ("_expected_keep" not in body or body["_expected_keep"] == (fact["model"], bool(fact.get("use_local")))))


def _passive(body: Mapping) -> bool:
    return "restore_source" in body or body.get("bind_existing") is True


def _conditional(body: Mapping) -> dict:
    """Save only the client's decision, never a recipient confirmation or host-side validation data."""
    if "if_fallback" in body:  # A card press still wakes the work. Only _conditional marks quiet bulk mail.
        return {"_fallback": {"action": body["action"], "if_fallback": body["if_fallback"]}}
    if "if_current" not in body and "if_target" not in body:
        return {}
    keys = ("if_current", "action", "model", "use_local", "processing", "restore_source", "bind_existing", "if_target")
    return {"_conditional": {key: body[key] for key in keys if key in body}}


def work_choice(lead: Mapping | None) -> bool:
    """Only my human can replace their work-specific pick or Follow. An inherited model is no such choice."""
    return bool(lead) and (lead.get("source") in _WORK_SOURCES or lead.get("chosen") is True)


def primary_choice_id(control: Mapping) -> str:
    """Only a choice with owner authority protects the work and takes precedence over routing rules."""
    return "" if control.get("own") is True else _primary_request_id(control)


def _primary_request_id(control: Mapping) -> str:
    """The primary to bind, including one I chose myself. Return and Wait carry the same receipt."""
    action = control.get("action")
    if action not in _PRIMARY_CHOICES and action not in ("return", "wait"):
        return ""
    request_id = control.get("request_id" if action in _PRIMARY_CHOICES else "primary_request_id")
    receipts = control.get("receipts")
    return request_id if isinstance(request_id, str) and isinstance(receipts, Mapping) and request_id in receipts else ""


def replaces_primary(control: Mapping, applied: str | None) -> bool:
    """Return or Wait may overtake Set. Compare primary receipts even after a restart or an earlier retry."""
    if control.get("request_id") == applied:
        return False
    if control.get("action") in _PRIMARY_CHOICES:
        return True
    choice = _primary_request_id(control)
    if not choice or choice == applied:
        return False
    prior = control["receipts"].get(applied) or {}
    return prior.get("_primary_request_id") != choice


def _mirror_route_metadata(task: dict, stored: Mapping, *, tier: bool) -> None:
    """Only the keys this writer owns. Preserve identity fields omitted on a sparse row."""
    keys = (PROCESSING_KEY,) if tier else ("lead", "started_recipient", APPROVAL_KEY, INTENT_KEY)
    additive = () if tier else ("model_role", "model", "use_local_model")
    held = dict(task.get("metadata") or {})
    decided = stored.get("metadata") or {}
    for key in (*keys, *additive):
        if key in decided:
            held[key] = copy.deepcopy(decided[key])
        elif key in keys:
            held.pop(key, None)
    task["metadata"] = held
    if not tier and LOCAL_KEY not in stored:
        task.pop(LOCAL_KEY, None)


def eligibility(task: Mapping) -> str:
    row = dict(task)
    if is_live_call(row):
        return "live_call_model_unsupported"
    lineage = task_results.resolve_task_lineage(str(row.get("id") or row.get("task_id") or ""), **{
        key: row.get(key) for key in ("metadata", "root_task_id", "parent_task_id", "delegation_role",
                                      "original_task_id", "timeout_retry_from")})
    return "" if lineage["is_root_task"] else "not_a_root_task"


def recorded_primary(row: Mapping) -> dict:
    """Use the work's own lead, a legacy captured model or the followed role from one Settings view."""
    metadata = row.get("metadata") or {}
    carrier = route_choice.lead_snapshot(metadata.get("lead"))
    if carrier and carrier["source"] != "main":
        return {"model": carrier["model"], "use_local": carrier["use_local"], "role": "lead"}
    role = route_choice.opening_role(SimpleNamespace(task_metadata=metadata))
    if not carrier and (model := str(metadata.get("model") or "").strip()):
        return {"model": model, "use_local": bool(metadata.get("use_local_model")), "role": role}
    model, local = route_choice.following_route(role, read=route_choice.live_reader())
    return {"model": model, "use_local": local, "role": role}


class _Target(NamedTuple):
    meta: dict
    task: dict | None
    running: bool
    drive: Any
    attempt: int | None
    saved: dict | None


def _target(task_id: str, *, restore: bool = False) -> _Target:
    """Under Q, capture only the addressed queue identity, attempt and live projection. No store reads."""
    from supervisor import conversation_lane, queue as q, worker_assignment

    meta = q.RUNNING.get(task_id) or {}
    task = meta.get("task")
    if running := isinstance(task, dict):
        saved = conversation_lane.awaiting_retry_source(task_id, meta) if restore else None
    else:
        task = next((row for row in q.PENDING if row.get("id") == task_id), None)
        saved = worker_assignment.pending_return_source(task) if task else None
    root = (task or {}).get("budget_drive_root") or (task or {}).get("drive_root") or q.DRIVE_ROOT
    attempt = captured_task_attempt(task or {}, meta.get("attempt"))
    return _Target(dict(meta), task, running, root, attempt, saved)


def _record(value) -> dict:
    if not isinstance(value, dict):
        raise ModelActRefused("model_control_unavailable")
    return value


def _replayed(row: Mapping, name: str, body: Mapping) -> bool:
    """Card ids are local to each control. A bulk id binds both controls and Continue."""
    request_id, intent = body["request_id"], _conditional(body)
    matched = False
    for key in ("owner_model", "owner_processing"):
        control = _record(row.get(key, {}))
        receipts = _record(control.get("receipts", {}))
        if request_id not in receipts and request_id != control.get("request_id"):
            continue
        receipt = _record(receipts.get(request_id))
        if receipt.get("ok") is not True or receipt.get("task_id") != row.get("task_id"):
            raise ModelActRefused("model_control_unavailable")
        saved = {field: _record(receipt[field]) for field in ("_conditional", "_fallback") if field in receipt}
        if saved.get("_conditional") != intent.get("_conditional") or (key == name == "owner_model" and (
                saved.get("_fallback") != intent.get("_fallback")
                or bool(receipt.get("_media_only")) != bool(body.get("_media_on_existing_model")))):
            raise ModelActRefused("model_request_conflict")
        if key == name:
            matched = True
    return matched


def has_saved_receipt(task_id: str, body: Mapping, *, root: Any = None) -> bool:
    """A replay owes no fresh recipient preview, even if the work has since ended."""
    from supervisor import queue as q

    with q._queue_lock:
        target = _target(task_id)
    existing = task_results.load_task_result(target.drive if target.task else root or target.drive, task_id, strict=True) or {}
    return _replayed(existing, "owner_model", body)


def _check_choice(row: dict, expected: Mapping, *, txn) -> None:
    """Compare both choices at their writer. Equal tier or route values do not identify an act."""
    from ouroboros.delegate_resume import verified_successor

    metadata = _record(row.get("metadata", {}))
    stored = metadata.get(PROCESSING_KEY, route_choice.DEFAULT_PROCESSING)
    carrier = route_choice.logical_processing(stored)
    if not carrier or ("lead" in metadata and not route_choice.lead_snapshot(metadata["lead"])):
        raise ModelActRefused("model_control_unavailable")
    if "lead" not in metadata and ((metadata.get("model_role") or "main") not in route_choice.MODEL_ROLE_SETTINGS
                                  or not isinstance(metadata.get("use_local_model", False), bool)):
        raise ModelActRefused("model_control_unavailable")
    primary = recorded_primary(row)
    # A legacy condition names an unbound record. Omission cannot match a later binding, including [].
    if ((primary["model"], primary["use_local"], carrier["source"], carrier["tier"], stored.get("chosen_on"))
            != (expected["model"], expected["use_local"], expected["source"], expected["tier"], expected.get("chosen_on"))):
        raise ModelActRefused("model_choice_changed")
    for field, key in (("owner_model", "model_request_id"), ("owner_processing", "processing_request_id")):
        current = _record(row.get(field, {}))
        if (request_id := current.get("request_id")) != expected[key]:
            raise ModelActRefused("model_choice_changed")
        if field in row:
            receipts = _record(current.get("receipts"))
            if field == "owner_model" and current.keys() == {"receipts"} and receipts and all(
                    isinstance(r, dict) and r.get("_media_only") is True and r.get("ok") is True
                    and r.get("task_id") == row["task_id"] for r in receipts.values()):
                continue  # Changing file sharing on an inherited lead never creates a primary choice.
            receipt = _record(receipts.get(request_id))
            if (not request_id or receipt.get("ok") is not True or receipt.get("_media_only")
                    or receipt.get("task_id") != row["task_id"]):
                raise ModelActRefused("model_control_unavailable")
    if carrier["source"] == "owner" and expected["processing_request_id"] is None:
        # Continue carries the choice, never the old task's control ids. Only its admission proves this origin.
        admission = _record(row.get("continuation_admission"))
        predecessor = _record(admission.get("binding")).get("predecessor_task_id")
        if not isinstance(predecessor, str) or not predecessor or not verified_successor(
                txn.load(predecessor), row, predecessor, row["task_id"]):
            raise ModelActRefused("model_control_unavailable")


def _held(row: dict) -> bool:
    """Only a recorded release or completed return clears a durable hold. A malformed state cannot."""
    from ouroboros import budget_pause, owner_pause, room_reader, work_stop

    # A retained wait belongs to its live pause. Later Resumes can replace the pause's wait id.
    for key, cleared in (("owner_pause", (owner_pause.FENCE_RELEASED,)),
                         ("budget_pause", (budget_pause.STATE_RESUMED, budget_pause.STATE_ABANDONED)),
                         ("owner_wait", ("resumed", "retained"))):
        fact = row.get(key)
        if fact is not None and (not isinstance(fact, dict) or fact and fact.get("state") not in cleared):
            return True
    markers = (*room_reader.DISPATCH_HOLDS, "_budget_pause", "_budget_pause_hold", "_park_confirmation",
               "_terminalization_retry", "owner_wait_park_pending", "sleep_parked_at")
    return bool(any(row.get(key) is not None for key in markers) or (row.get("owner_pause") or {}).get("awaiting_selection")
                or work_stop.continuation_refusal(row) or work_stop.archive_source_state(row))


def _check_queue(row: dict, observed: _Target, body: Mapping, root_id: str) -> None:
    """The in-memory half of the decision. Never wait for Q with the write transaction open."""
    from ouroboros.budget_pause import budget_fence_selected
    from supervisor import conversation_lane, pool_admission, queue as q, queue_snapshot
    from supervisor import task_lifecycle, task_model_wait, worker_assignment, workers

    if not q._queue_lock.acquire(False):
        raise ModelActRefused("model_control_busy", 503)
    try:
        task_id = row["task_id"]
        meta, task, running, drive, attempt, saved = _target(task_id, restore=observed.saved is not None)
        if (task is not observed.task or (running, drive, attempt, saved)
                != (observed.running, observed.drive, observed.attempt, observed.saved)):
            raise ModelActRefused("model_choice_changed", message="The work changed while saving. Check its current attempt.")
        if not task:
            return
        if refusal := eligibility(task):
            raise ModelActRefused(refusal)
        fallback = body["action"] in _FALLBACK_ACTIONS
        if (fallback or ("if_target" in body and "if_current" not in body)) and any(
                meta.get(key) != observed.meta.get(key) for key in ("lead", "_lead_request_id")):
            raise ModelActRefused("model_action_state" if fallback else "model_choice_changed")
        if "if_current" not in body:
            return
        if (task_id in workers.STOP_OWED or task_lifecycle.root_cancellation_fenced(task, root_id)
                or task.get("_terminalization_retry") or task.get("_cancel_intent_authority_hold")):
            raise ModelActRefused("cancel_pending")
        # Enqueue spends the reservation. Hurry can seed a card before the API publishes its receipt.
        author = (task.get("metadata") or {}).get("objective_author")
        if task_id == root_id and isinstance(author, dict) and author.get("kind") == "task_api":
            token = task.get("_admission_owner_token")
            if not token or row.get("api_admission") != {"token": token, "status": "accepted"}:
                raise ModelActRefused("model_control_unavailable")
        if (task.get("id") != task_id or (task.get("root_task_id") or task_id) != root_id
                or queue_snapshot.saved_queue_undecided() or task_id in q.ADMISSION_RESERVATIONS or meta.get("_unpublished")
                or conversation_lane.conversation_row(meta) and meta.get("worker_id") is None and not (running and saved)
                or task.get(q.ADMISSION_RECEIPT_HOLD) or task.get("_launch_claim")
                or task.get("_continuation_prepared") or task.get("_admission_blocked")
                or running and task.get("_attempt") is not None and task.get("_attempt") != meta.get("attempt", task["_attempt"])):
            raise ModelActRefused("model_control_unavailable")
        slot = workers.WORKERS.get(meta.get("worker_id")) if running else None
        if "_terminal_file_recovery" in meta or getattr(slot, "reaping", False) and slot.busy_task_id == task_id:
            raise ModelActRefused("task_held")
        if _passive(body) and not (running and saved):
            return
        ordinal = meta.get("attempt") or task.get("_attempt") or 1
        waits = [_record(wait) for state in (row, task) for wait in _record(state.get("model_waits", {})).values()]
        if (_held(meta) or _held(task) or pool_admission.waits_on_its_process(meta) or task_model_wait.connection_wait(meta)
                or root_id in q.BUDGET_ROOT_FENCES and not budget_fence_selected(task, q.BUDGET_ROOT_FENCES[root_id])
                or meta.get("finalization_requested_at")
                or (q.ACCEPTANCE_FENCES.get(root_id) or {}).get("status") == "sealed"  # an author stop leaves only this
                or any(wait.get("state") == "waiting" and wait.get("task_attempt") == ordinal
                       and not wait.get("review_operation") for wait in waits)
                or not running and (task.get("_owner_wait_resume") or task.get("_budget_pause_resume")
                                    or worker_assignment.restart_holds_root(task))):
            raise ModelActRefused("task_held")
    finally:
        q._queue_lock.release()


def _saved_attempt(row: dict, saved: dict, source: dict, physical: int | None) -> bool:
    """A return may advance the queue ordinal or reuse it. Admission's proofs expire at the next launch."""
    from supervisor import task_admission as admission
    from supervisor.restart_retention import exact_pause_row

    marked = "admitted_dispatch_attempt" in row or "admitted_dispatch_mark" in row
    unissued = (not marked and row.get("status") == "scheduled" and not row.get("started_at")
                and not row.get("execution_owner") and row.get("admitted_dispatch", "none") == "none")
    if saved.get("unstarted"):
        # A control seed can already name attempt 1 before the app stops.
        return unissued and saved.get("_attempt") == 1 and (physical is None or physical == 1 and "admitted_dispatch" in row)
    grant, wait = saved.get("_budget_pause_resume"), saved.get("_owner_wait_resume")
    if not (grant or wait or exact_pause_row(saved) or "_working_recovery" in saved):
        return bool(admission.prestart_returned_unsent(saved, row))
    owner = row.get("execution_owner")
    ordinal = source.get("task_attempt") if "_working_recovery" in saved else saved.get("_attempt")
    if physical == 0 and (marked or not first_launch_continued(row["task_id"], owner, ordinal)):
        return False
    if "_working_recovery" not in saved:
        if physical != 0 or "_execution_owner" in saved:
            return captured_task_attempt(saved) == physical
        pause = _record(row.get("owner_wait" if wait else "budget_pause"))
        point = _record(wait or grant or saved["_budget_pause"].get("checkpoint"))
        if (any(type(p.get("task_attempt")) is not int or p["task_attempt"] != ordinal for p in (pause, point))
                or not _record(pause.get("source_ref")) or pause["source_ref"] != point.get("source_ref")):
            return False
        if wait:
            return admission._owner_wait_current(saved, row)
        return (all(pause.get(k) and pause[k] == point.get(k) for k in ("pause_id", "pause_generation"))
                and (admission._exact_resume_granted(saved, None, existing=row) if grant
                     else pause.get("state") in {"pausing", "paused"}))
    if type(ordinal) is not int or not admission._working_attempt_unstarted(saved, row, source):
        return False
    if physical is None:  # A legacy timeout could give the retry a new id. _check_current verifies both links.
        return (unissued and row.get("root_task_id") != row["task_id"]
                and source["task_id"] == row.get("timeout_retry_from") == row.get("root_task_id"))
    handoff = saved["_working_recovery"]
    if "continued_from_attempt" in handoff:
        # Dispatch precedes the RUNNING mirror. The frozen source can survive several lost receivers.
        return (handoff.get("continued_from_task_id") == row["task_id"]
                and handoff["continued_from_attempt"] == row.get("admitted_dispatch_attempt")
                and (owner is None or execution_owner_attempt(row["task_id"], owner) == physical)
                and ordinal <= physical <= handoff["continued_from_attempt"])
    return source.get("task_id") == row["task_id"] and ordinal == (physical or 1)


def _check_current(txn, row: dict, observed: _Target, body: Mapping, *, ended: bool, source: dict) -> None:
    """The transaction owns the task and its tree's Pause. Stop has its own interlock."""
    from ouroboros.cancel_intents import active_intents, cancellation_projection_lock
    from ouroboros.cancel_retry_lineage import retry_root_shape, validated_retry_chain
    from ouroboros.deployment_extensions import queue_held
    from supervisor import queue as q

    task_id = row["task_id"]
    _, task, running, drive, attempt, saved = observed
    root_id = retry_root_shape(task_id, row)["root_task_id"]
    if "if_target" in body and body["if_target"] != current_processing_target(row, observed.meta, not running, body.get("if_current")):
        raise ModelActRefused("model_choice_changed")  # Settings can replace a payer without touching Q.
    if "if_current" in body:
        recorded, expected = source_task_attempt(row, recovered=True), body["if_current"]
        if (any(key in row and (type(row[key]) is not int or row[key] < 0) for key in ("task_attempt", "_attempt"))
                or recorded is None and row.get("execution_owner") is not None
                or task and attempt is None):
            raise ModelActRefused("model_control_unavailable")
        if saved and _passive(body):
            if not _saved_attempt(row, saved, source, recorded) or running and (
                    row.get("status") not in {"interrupted", "running"}
                    or execution_owner_attempt(task_id, owner := row.get("execution_owner")) != recorded
                    or owner.get("kind") != "direct"):
                raise ModelActRefused("model_control_unavailable")
            attempt = recorded
        elif not running and attempt == 1 and recorded is None and not row.get("started_at"):
            attempt = None  # The queue can number a first attempt before it has a physical stamp.
        if recorded != expected["task_attempt"] or task and attempt != recorded:
            raise ModelActRefused("model_choice_changed", message="This work's attempt changed. Check its current choices.")
        if (not q.owns_live_queue(drive) or row.get("superseded_by") or row.get("retry_task_id") not in (None, "", task_id)
                or root_id != task_id and validated_retry_chain(drive, root_id, txn=txn)[0] != task_id):
            raise ModelActRefused("model_control_unavailable")
        _check_choice(row, expected, txn=txn)
        if not ended:
            # A dead worker's row stays `interrupted` until its retry launches. Only saved work proven above may be bound or restored.
            retry = _passive(body) and row.get("status") == "interrupted" and "_working_recovery" in (saved or {})
            if (row.get("status") not in {"scheduled", "running"} and not retry or row.get("continued_by")
                    or row.get("host_admission") and row["host_admission"].get("status") != "accepted"):
                raise ModelActRefused("model_control_unavailable")
            # Required extensions can compare real paths. Ask before taking Q.
            if (not _passive(body) or running and saved) and (
                    _held(row) or root_id != task_id and _held(txn.load(root_id)) or not running and queue_held()):
                raise ModelActRefused("task_held")
    try:
        with cancellation_projection_lock(drive, wait=False):
            intents = active_intents(drive, strict=True, include_close=True)
            if (row.get("status") == "cancel_requested" or task_id in intents or root_id in intents):
                raise ModelActRefused("cancel_pending")
            _check_queue(row, observed, body, root_id)
    except TimeoutError as exc:
        if getattr(exc, "reason", "") != "contention":
            raise
        raise ModelActRefused("model_control_busy", 503) from exc


def _commit(task_id: str, body: Mapping, observed: _Target, change) -> tuple[dict, dict, dict, bool]:
    """One decision on the stored row. The queue is a mirror and can fall behind a later commit."""
    from ouroboros.owner_keep import claim_lock
    from ouroboros.task_store import patch_document
    from supervisor import queue as q
    from supervisor.task_admission import _working_source

    task, drive = observed.task, observed.drive
    tier = body["action"] == "processing"
    name, request_id = ("owner_processing" if tier else "owner_model"), body["request_id"]
    passive = _passive(body)
    condition = body.get("if_current")
    if passive and not condition:
        raise ModelActRefused("task_model_invalid", 400)
    # Verify the frozen bytes off Q and before opening the write. Recheck the locator and dispatch in last_word.
    saved = observed.saved
    source = _working_source(saved, drive) if passive and saved and "_working_recovery" in saved else {}
    duplicate = False
    successor = None

    def decide(row):
        nonlocal duplicate
        if not row or row.get("task_id") != task_id:
            raise ModelActRefused("model_control_unavailable" if task else "task_not_live", 409 if task else 404)
        task_results.require_writable_task_result_schema(row)
        if condition:
            _record(row.get("metadata", {}))
        if refusal := eligibility(row):
            raise ModelActRefused(refusal)
        duplicate = _replayed(row, name, body)
        if duplicate:
            return None
        if not (passive if task_results.task_result_ended(row) else task):
            raise ModelActRefused("task_not_live", 404)
        return change(row)

    def check(txn, row, updated):
        nonlocal successor
        ended = task_results.task_result_ended(row)
        _check_current(txn, row, observed, body, ended=ended, source=source)
        if ended:
            try:
                successor = admission.processing_successor(txn, task_id, row, updated["metadata"]["processing"], unqueued)
            except admission.ContinueRefusal as exc:
                reason = getattr(exc, "reason", "continuation_identity_conflict")
                raise ModelActRefused(reason, 503 if reason == "continuation_unconfirmed" else 409) from exc
        return None if successor else updated

    # A claim can be bound before there is a successor row. Its receipt writer takes this same short lock.
    with claim_lock(drive, task_id) if passive else nullcontext(True) as locked:
        if not locked:
            raise ModelActRefused("model_control_busy", 503)
        if passive:
            from supervisor import continuation_admission as admission
            unqueued = admission.unqueued_successor(q, task_id) if not task else None
        try:
            stored = patch_document(drive, task_id, decide, last_word=check)
        except ModelActRefused as exc:
            if condition or exc.code != "model_control_busy":
                raise
            # One explicit press can outlast a busy queue or Stop lock. Retry only a rolled-back decision.
            time.sleep(0.01)
            stored = patch_document(drive, task_id, decide, last_word=check)
    if successor:
        next_id = successor["task_id"]
        # The mark can lag the final publication. Only in that window consult the saved queue, off Q and SQLite.
        if stored["continued_by"]["state"] == "bound" and admission._publication_unconfirmed(
                drive, {task_id: stored, next_id: successor}) is not False:
            raise ModelActRefused("continuation_unconfirmed", 503)
        raise ModelActRefused("already_continued", successor=next_id)
    control = copy.deepcopy(stored[name])
    result = copy.deepcopy(control["receipts"][request_id])
    if task_results.task_result_ended(stored):
        return stored, {}, result, duplicate
    with q._queue_lock:
        current = _target(task_id).task
        if current is None:
            return stored, {}, result, duplicate
        # Never put an older commit back over a newer mirror, including a media-only consent on the same model.
        if len((current.get(name) or {}).get("receipts") or {}) <= len(control["receipts"]):
            _mirror_route_metadata(current, stored, tier=tier)
            current[name] = control
        return stored, dict(current), result, duplicate


def _work_processing(body: Mapping, row: Mapping, lead: Mapping) -> dict:
    from ouroboros.provider_models import payment_source

    tier, expected = body["processing"], body.get("if_current")
    if body.get("bind_existing"):
        if payment_source(expected["model"], expected["use_local"])[:2] != ("claudexor", ""):
            raise ModelActRefused("task_model_invalid", 400)
        source = expected["source"]
        if (tier != "fast" or expected.get("chosen_on", []) is not None
                or (row.get("metadata") or {}).get(PROCESSING_KEY) != {"source": source, "tier": "fast"}):
            raise ModelActRefused("model_choice_changed")
        return route_choice.processing_carrier(source, tier, [expected["model"], expected["use_local"]])
    if tier not in ACCELERATED_TIERS:
        return route_choice.processing_carrier(body.get("restore_source", "owner"), tier)
    if not expected and "if_target" not in body:  # Older cards did not say which lead they showed.
        return route_choice.processing_carrier("owner", tier, [])
    target = work_processing_target(expected or lead)
    # Only a concrete local primary identifies its payer without the token from the read.
    implicit = target.token if target and not (target.fast_connection or target.recipient) else None
    if (not target or body.get("if_target", implicit) != target.token
            or (target.fast_connection and not target.account_for(tier))):
        raise ModelActRefused("model_choice_changed")
    return route_choice.processing_carrier("owner", tier, target.route, connection=target.account_for(tier), recipient=target.recipient)


def admit_processing(task_id: str, body: Mapping) -> tuple[dict, dict]:
    """Conditional corrections on a finished work change only the next Continue."""
    from supervisor import queue as q

    tier, request_id = body["processing"], body["request_id"]
    with q._queue_lock:
        observed = _target(task_id, restore=_passive(body))
    running = observed.running and not observed.saved  # a lane retry still awaits its carrier

    @route_choice.live_route_scope()
    def change(row):
        prior = row.get("metadata") or {}
        task_view = {**row, "_lead_request_id": observed.meta.get("_lead_request_id")}
        ended = task_results.task_result_ended(row)
        projected = {} if ended else project_lead(observed.meta.get("lead"), task_view, queued=not running)
        choice = _work_processing(body, row, projected)
        receipt = {"ok": True, "task_id": task_id, **_conditional(body)}
        metadata = {**prior, PROCESSING_KEY: choice}
        control = dict(row.get("owner_processing") or {})
        if ended:
            receipt.update(applied="on_continue", processing={"choice": tier, **({"source": choice["source"]} if tier else {})})
            # Only metadata.processing is inherited. Freeze the ending once, including the id of its original act.
            control.setdefault("ending", {"processing": prior.get(PROCESSING_KEY), "request_id": control.get("request_id")})
        else:
            task_view["metadata"] = metadata
            receipt.update(applied="next_step" if running else "at_start", **processing_fields(task_view, projected))
        control.update(request_id=request_id, receipts={**control.get("receipts", {}), request_id: receipt})
        return {**row, "metadata": metadata, "owner_processing": control}

    _, current, result, _ = _commit(task_id, body, observed, defer_new_work_choice(observed.drive, tier, change))
    if current and q.persist_queue_snapshot(reason="owner_processing") is False:
        raise ModelActRefused("model_queue_publish_failed", 503)
    return result, current


def admit(task_id: str, body: dict, *, source: str = "owner", notify: bool = False) -> tuple[dict, dict, bool]:
    """Commit a primary and its original receipt before publishing the queue or the model suggestion."""
    mine = source == "mind"
    if source not in _WORK_SOURCES and not mine:
        raise ValueError("A work model act requires an owner source or my own choice")
    from ouroboros.task_store import patch_document
    from supervisor import queue as q

    with q._queue_lock:
        observed = _target(task_id)
        observed.meta["lead"] = copy.deepcopy(observed.meta.get("lead"))
    meta, task, running, root = observed.meta, observed.task, observed.running, observed.drive
    fact = meta.get("lead") or {}
    action, request_id = body["action"], body["request_id"]
    recipient = body.get("recipient")
    media_only = (body.get("_media_on_existing_model") and isinstance(recipient, dict)
                  and recipient.get("media_only") is True)

    def change(row):
        control = row.get("owner_model") or {}
        receipts = control.get("receipts") or {}
        from ouroboros import remote_recipients as recipients
        raw_lead = (row.get("metadata") or {}).get("lead")
        carrier = route_choice.lead_snapshot(raw_lead)
        if mine and (refusal := _own_act_refusal(row, carrier, body)):
            raise ModelActRefused(refusal)
        category = str(row.get("usage_category") or (row.get("metadata") or {}).get("usage_category") or "")

        def check_recipient(model, local, **scope):
            if refusal := recipients.work_choice_refusal(root, task_id, model, local, category, task=row, durable=True, **scope):
                if source != "owner" and action in {"set", "keep"}:
                    raise ModelActRefused("remote_recipient_unconfirmed")
                raise recipients.RecipientsUnconfirmed({"needed": True, "recipients": [], "fingerprint": ""}, refusal)

        kept = False  # set or keep: the start stamp names the very recipient the new lead reaches
        if action == "wait" and not owner_wait_surface(task, row):
            raise ModelActRefused("wait_model_unsupported", message="This turn cannot wait for a model.")
        if action in _FALLBACK_ACTIONS and (not running or not matches_fallback(fact, body)):
            raise ModelActRefused("model_action_state")
        if body.get("_media_on_existing_model") and not media_only:
            raise ModelActRefused("model_action_state")
        if media_only:
            if (action != "set" or not carrier or (carrier.get("model"), carrier.get("use_local")) != (
                    body["model"], bool(body.get("use_local")))):
                raise ModelActRefused("model_action_state", message="This work's model choice changed. Review media sharing again.")
            if not recipients.verify_work_recipient(recipient, carrier["model"], use_local=carrier["use_local"]):
                raise ModelActRefused("model_action_state")
            carrier = recipients.change_work_media(raw_lead, recipient)
            kept = True  # the owner did not change the lead or its start authority
        elif action == "follow":
            check_recipient(*route_choice.following_route("main"), role="main", own=False, owner_facing=True)
            carrier = {"source": "main", "chosen": True}  # their own Follow, told apart from Main inherited
        elif action in {"set", "keep"}:
            chosen = body if action == "set" else fact
            carrier = {"source": source, "model": chosen["model"], "use_local": chosen.get("use_local", False)}
            if source in route_choice.CITED_LEAD_SOURCES:
                carrier["cited"] = body["cited"]
            if source == "owner" and isinstance(recipient, dict):
                verified = recipients.verify_work_recipient(recipient, carrier["model"], use_local=carrier["use_local"])
                if verified is None:
                    raise ModelActRefused("model_action_state")
                carrier["recipient"] = verified
            else:  # Citing my human grants no new permission.
                check_recipient(carrier["model"], carrier["use_local"], role="lead", own=True)
            # What spoke for the very recipient the new lead reaches stays with it; a confirmation made now wins.
            card, kept = recipients.kept_consents(raw_lead, (row.get("metadata") or {}).get(recipients.STARTED_KEY), carrier)
            carrier = {**card, **carrier}
        metadata = {**(row.get("metadata") or {}), **({"lead": carrier} if carrier else {})}
        if action == "follow" or (action in {"set", "keep"} and not kept):
            metadata.pop(recipients.STARTED_KEY, None)
        if media_only:
            act = control  # the same lead stands, beside the rules' approval and intent when they chose it
        else:
            act = {"request_id": request_id, "action": action, **({"own": True} if mine else {}),
                   "recent_recorded": mine or action not in {"set", "keep"}}  # only their choices in their picker
            if action in _PRIMARY_CHOICES:
                metadata.pop(APPROVAL_KEY, None)
                if not mine:  # my own choice lifts nothing of their rules
                    owner_chose(metadata)
                    row = {key: value for key, value in row.items() if key != LOCAL_KEY}
            elif prior_choice := _primary_request_id(control):
                act["primary_request_id"] = prior_choice
                if control.get("own") is True:
                    act["own"] = True  # Retrying my choice does not make it my human's.
                # Older receipts kept this link only on the current act.
                prior_id = control.get("request_id")
                if prior_id != prior_choice and prior_id in receipts and "_primary_request_id" not in receipts[prior_id]:
                    receipts = {**receipts, prior_id: {**receipts[prior_id], "_primary_request_id": prior_choice}}
        view = {"metadata": metadata, "owner_model": {**act, "receipts": receipts},
                "_lead_request_id": meta.get("_lead_request_id")}
        retry = action in {"return", "wait"}
        with route_choice.live_route_scope() if retry else nullcontext():
            projected = project_lead(fact, view, queued=not running) or project_lead(task={"metadata": metadata}, queued=True)
            if retry:
                primary = recorded_primary(row)
                # The projection omits retry_target when the route and its basis still match the departure.
                target = projected.get("retry_target") or {**primary, "basis": (projected.get("primary") or {}).get("basis")}
                if "if_fallback" in body and not body["if_fallback"]["primary"].items() <= target.items():
                    raise ModelActRefused("model_action_state")
                # Only the worker holds a switch's consent. The projection never grants it.
                if carrier:
                    carrier.update(recipients.kept_consents(raw_lead, None, carrier)[0])
                check_recipient(primary["model"], primary["use_local"], role=primary["role"], own=True, use_rules=True)
        receipt = {"ok": True, "task_id": task_id, "applied": "next_step" if running else "at_start",
                   "decided_at": utc_now_iso(),  # the decision's own time: a later handover is dated by it
                   "lead": projected, **({"_media_only": True} if media_only else {}), **_conditional(body)}
        if not media_only and act.get("primary_request_id"):
            receipt["_primary_request_id"] = act["primary_request_id"]
        return {**row, "metadata": metadata, "owner_model": {**act, "receipts": {**receipts, request_id: receipt}}}

    stored, current, result, duplicate = _commit(task_id, body, observed, defer_work_model(root, action, media_only, recorded_primary, change))
    result.pop("_fallback", None)
    result.pop("_primary_request_id", None)
    if not current:
        return result, current, duplicate
    if q.persist_queue_snapshot(reason="owner_model") is False:
        raise ModelActRefused("model_queue_publish_failed", 503)
    if notify and not result.get("_media_only"):
        _notify(task_id, current, result, "owner_model", request_id)
    if not result.get("_media_only") and not stored["owner_model"].get("recent_recorded", True):
        from ouroboros.gateway.ui_preferences import record_model_recent

        chosen = stored["metadata"]["lead"]
        try:
            record_model_recent(q.DRIVE_ROOT, chosen["model"], chosen["use_local"])
        except Exception as exc:
            raise ModelActRefused("model_recents_pending", 503) from exc
        # A newer decision may commit while this suggestion is written. Only the
        # decision whose suggestion completed is acknowledged; a retry repairs the rest.
        acknowledged = patch_document(root, task_id, lambda row: {
            **row, "owner_model": {**row["owner_model"], "recent_recorded": True}}
            if (row.get("owner_model") or {}).get("request_id") == stored["owner_model"]["request_id"] else None)
        with q._queue_lock:  # mirror only; both disk writes above are outside Q
            if ((current.get("owner_model") or {}).get("request_id") == acknowledged["owner_model"]["request_id"]
                    == stored["owner_model"]["request_id"]):
                current["owner_model"]["recent_recorded"] = True
    return result, current, duplicate


def _own_act_refusal(row: Mapping, carrier: Any, body: Mapping) -> str:
    """Recheck Cyber Pro, intervening owner choices and local-only rules on the durable row."""
    from ouroboros.tools.control_models import cyber_pro

    work = SimpleNamespace(task_metadata=row.get("metadata") or {})
    if not cyber_pro(work):
        return "own_model_choice_needs_cyber_pro"
    if work_choice(carrier) or primary_choice_id(row.get("owner_model") or {}):  # a Follow from before the lead kept it
        return "owner_choice_binds"
    return "routing_rules_keep_local" if keeps_local(work, body["model"], bool(body.get("use_local")), row=row) else ""


def _notify(task_id: str, task: dict, result: dict, name: str, request_id: str) -> None:
    """Replay only an owed notification for this decision. Never wake for a newer choice on an old retry."""
    from ouroboros.owner_mailbox import KIND_OWNER_MODEL, write_owner_message
    from ouroboros.store import acquisition_budget
    from supervisor import queue as q

    if result["applied"] != "next_step" or (task.get(name) or {}).get("request_id") != request_id:
        return
    obsolete = False

    def owed():
        # Under the mail lock. A late retry must not recreate the mailbox of an ended task.
        nonlocal obsolete
        root = task.get("budget_drive_root") or task.get("drive_root") or q.DRIVE_ROOT
        with acquisition_budget(0):
            row = task_results.load_task_result(root, task_id, strict=True)
        # Settlement can take the mail lock under Q. A busy queue leaves delivery owed to this same request.
        if not row or not q._queue_lock.acquire(False):
            return False
        try:
            live = _target(task_id)
        finally:
            q._queue_lock.release()
        obsolete = (task_results.task_result_ended(row) or (row.get(name) or {}).get("request_id") != request_id
                    or not live.running or live.attempt != result["_conditional"]["if_current"]["task_attempt"])
        return not obsolete

    conditional = "if_current" in result.get("_conditional", {})
    prefix = "bulk_model" if name == "owner_model" and conditional else name
    quiet = {"once": True, "admit": owed, "host_carried": {"context_only": True}} if conditional else {}
    delivered = write_owner_message(q._task_drive_for_task(task, task_id), "owner_model", task_id,
                                    msg_id=f"{prefix}:{request_id}", kind=KIND_OWNER_MODEL, **quiet)
    if not delivered and not obsolete:
        raise ModelActRefused("model_wake_failed", 503)


def request(task_id: str, body: Mapping, *, source: str = "owner") -> dict:
    """Both the card and a cited tool ask the supervisor to save, then deliver the same decision."""
    if body.get("action") == "processing":
        result, task = admit_processing(task_id, body)
        _notify(task_id, task, result, "owner_processing", body["request_id"])
    else:
        result, _, _ = admit(task_id, body, source=source, notify=True)
        result.pop("_media_only", None)
    result.pop("_conditional", None)
    return result


def preserve_carrier(existing: Mapping, fields: dict) -> dict:
    """A worker's older task copy cannot replace a host-owned primary or tier decision. The approval a lead the routing
    rules chose runs on (``route_rules.APPROVAL_KEY``) goes with the document's lead. When creating the document, use
    the incoming pair (a Continue carries it from its predecessor); later writes cannot replace or restore the proof."""
    held = existing.get("metadata") or {}
    fields = dict(fields)
    # A late replica can predate the Continue.
    for key in ("continued_by", "continuation_admission"):
        if key in existing and key in fields:
            fields[key] = existing[key]
    for key in ("owner_model", "owner_processing"):
        if existing.get(key):
            fields[key] = copy.deepcopy(existing[key])
    control = existing.get("owner_model")
    chosen = control and primary_choice_id(control)
    if chosen:
        fields.pop(LOCAL_KEY, None)
    if ("lead" in held or PROCESSING_KEY in held) and "metadata" in fields and not isinstance(fields["metadata"], dict):
        fields["metadata"] = held
    if not isinstance(fields.get("metadata"), dict):
        return fields
    authoritative = held if existing else fields["metadata"]
    proof, lead = authoritative.get(APPROVAL_KEY), route_choice.lead_snapshot(authoritative.get("lead"))
    metadata = fields["metadata"] = dict(fields["metadata"])
    metadata.pop(APPROVAL_KEY, None)
    if lead and lead["source"] == RULES_SOURCE and isinstance(proof, str) and proof:
        metadata[APPROVAL_KEY] = proof
    if held.get("lead") is not None:
        metadata["lead"] = copy.deepcopy(held["lead"])
    for key, act in (("started_recipient", "owner_model"), (PROCESSING_KEY, "owner_processing")):
        if key in held:
            metadata[key] = copy.deepcopy(held[key])
        elif existing.get(act):  # the owner's Default must survive a stale copy
            metadata.pop(key, None)
    if control and held.get("model_role"):
        metadata["model_role"] = held["model_role"]
    if chosen:
        owner_chose(metadata)
    return fields


def current_primary(ctx: Any, settings: Mapping | None = None) -> dict:
    """Read the primary as at round entry, before any wait-card override, without settling exclusions on the work."""
    from ouroboros.compatible_profiles import isolate_preview_exclusions

    primary = dict(ctx.primary_route)
    if isinstance(getattr(ctx, "route_choice", None), dict) and (role := route_choice.follows(route_choice.opening_choice(ctx))):
        preview = SimpleNamespace(task_metadata=getattr(ctx, "task_metadata", {}), model_wait_context=SimpleNamespace())
        with route_choice.live_route_scope(read_only_settings=settings):
            isolate_preview_exclusions(preview, ctx, {})
            route_choice.refresh_primary(preview, primary, role)
    return primary


def primary_target(ctx: Any) -> tuple[str, bool, str]:
    """Exact ``(model, use_local, role)`` that ``primary_action`` binds, honoring ``waiter.overrides[role]``."""
    route = current_primary(ctx)
    waiter = getattr(ctx, "model_wait_context", None)
    chosen = ((getattr(waiter, "overrides", None) or {}).get(route["role"]) or {})
    return str(chosen.get("model") or route["model"]), bool(chosen.get("use_local", route["use_local"])), route["role"]


def primary_action(ctx: Any, action: str, *, target: tuple[str, bool, str] | None = None) -> str:
    """The same symbolic return/wait for the mind's tool and the owner's card."""
    requested_return(ctx)
    route = ctx.primary_route
    waiter = getattr(ctx, "model_wait_context", None)
    chosen = ((getattr(waiter, "overrides", None) or {}).get(route["role"]) or {})
    ctx.active_model_override, ctx.active_use_local_override, ctx.active_role_override = target or primary_target(ctx)
    ctx.route_wait_on_primary = action == "wait"
    ctx.route_choice = route_choice.explicit("wait_card") if chosen else route_choice.opening_choice(ctx)
    return (f"primary route {local_lane_label(ctx.active_model_override, ctx.active_use_local_override)}"
            f" (role {route['role']}; if it refuses: "
            f"{'wait for it; once its content filter stops a request, nothing is there to wait for, so this run ends as interrupted, without configured routes' if action == 'wait' else 'configured routes again'})")


def read_current(ctx: Any) -> dict:
    root = getattr(ctx, "budget_drive_root", None) or getattr(ctx, "drive_root", None)
    task_id = str(getattr(ctx, "task_id", "") or "")
    return (task_results.load_task_result(root, task_id, strict=True) or {}) if root and task_id else {}


def waiting_wake(waiter: Any) -> str | None:
    """A refused call yields to a mailed, durable owner act on this work; Settings moves are passive (``route_choice``)."""
    from pathlib import Path
    from ouroboros.owner_mailbox import KIND_OWNER_MODEL, OwnerMailboxPeek, drain_owner_entries
    from ouroboros.store import StoreBusy, acquisition_budget

    ctx = waiter.tool_context
    if ctx is None:
        return None
    seen = set(getattr(ctx, "_loop_mailbox_seen_ids", ()) or ())
    root = Path(waiter.drive_root)
    applied = getattr(ctx, "_owner_model_applied_id", None)
    try:
        stamp = (OwnerMailboxPeek._fingerprint(root, waiter.task_id, waiter.attempt, seen), applied)
        if stamp == getattr(waiter, "_owner_model_mail_stamp", None):
            return None
        status = {}
        entries = drain_owner_entries(root, waiter.task_id, seen, waiter.attempt,
                                      kinds={KIND_OWNER_MODEL}, _read_status=status)
        with acquisition_budget(0):
            control = read_current(ctx).get("owner_model") or {} if entries else {}
    except (OSError, StoreBusy):
        return None  # leave the read owed; contention is not a task control
    if (request_id := control.get("request_id")) and request_id != applied and any(
            entry["msg_id"] == f"owner_model:{request_id}" for entry in entries):
        return "owner_model"
    if status.get("framed_read"):
        waiter._owner_model_mail_stamp = stamp
    return None


def apply_current(ctx: Any) -> bool:
    """Prepare the latest durable act. Only a successful rebind acknowledges the handover."""
    row = read_current(ctx)
    tier_words = _apply_processing(ctx, row)
    control = row.get("owner_model") or {}
    request_id = control.get("request_id")
    applied = getattr(ctx, "_owner_model_applied_id", None)
    if tier_words and (not request_id or request_id == applied):
        ctx._route_facts_pending = " ".join(filter(None, [getattr(ctx, "_route_facts_pending", ""), tier_words]))
    if not request_id:
        return False
    replacing = replaces_primary(control, applied)
    if request_id != applied and getattr(ctx, "primary_route", None):
        # The tool batch can checkpoint before this act binds. A later Wait still needs the original departure.
        requested_return(ctx, replacing=replacing)
    row_meta = row.get("metadata") or {}
    raw_lead = row_meta.get("lead")
    carrier = route_choice.lead_snapshot(raw_lead)
    held = ("recipient" if carrier["source"] == "owner" else "owner_recipient"
            if carrier["source"] in route_choice.CITED_LEAD_SOURCES else "") if carrier else ""
    if held and isinstance(raw_lead, Mapping) and isinstance(raw_lead.get(held), Mapping):
        carrier = {**carrier, held: copy.deepcopy(dict(raw_lead[held]))}  # the owner's card, as the document keeps it
    primary = recorded_primary(row)
    model, local, role = primary["model"], primary["use_local"], primary["role"]
    legacy_model = not carrier and bool(str(row_meta.get("model") or "").strip())
    following = role != "lead" and not legacy_model
    ctx.task_metadata = {**(getattr(ctx, "task_metadata", None) or {})}
    ctx.task_metadata.pop("model_role", None)
    if slot := row_meta.get("model_role"):
        ctx.task_metadata["model_role"] = slot
    if carrier:
        ctx.task_metadata["lead"] = carrier
    else:
        ctx.task_metadata.pop("lead", None)
    ctx.task_metadata.pop(APPROVAL_KEY, None)
    if carrier and carrier["source"] == RULES_SOURCE and APPROVAL_KEY in row_meta:
        ctx.task_metadata[APPROVAL_KEY] = row_meta[APPROVAL_KEY]
    mine = control.get("own") is True and control.get("action") in _PRIMARY_CHOICES
    if primary_choice_id(control):
        owner_chose(ctx.task_metadata)  # Return/Wait still keep the owner's preceding choice over the rules
    if "started_recipient" in row_meta:
        ctx.task_metadata["started_recipient"] = copy.deepcopy(row_meta["started_recipient"])
    else:
        ctx.task_metadata.pop("started_recipient", None)
    ctx.task_model_override = None if following else model
    ctx.task_use_local_override = None if following else local
    ctx.task_route_source = (carrier["source"] if carrier else "presence") if not following else None
    ctx.primary_route = primary
    ctx._route_binding = None
    if request_id == applied:
        ctx._owner_model_request_id, ctx._owner_model_primary_changed = None, False
        return False
    action = control["action"]
    if replacing:
        ctx._primary_view = None
        waiter = getattr(ctx, "model_wait_context", None)
        # A switch and its consent belong to the primary they replaced.
        for entries in (getattr(waiter, "overrides", None), getattr(waiter, "recipients", None)):
            if isinstance(entries, dict):
                entries.pop("lead", None)
                entries.pop(role, None)
    changed_primary = action in _PRIMARY_CHOICES
    if changed_primary:
        ctx.route_choice = route_choice.opening_choice(ctx)
        ctx.active_model_override, ctx.active_use_local_override, ctx.active_role_override = model, local, role
        ctx.route_wait_on_primary = False
    else:
        primary_action(ctx, action)
        model, local = ctx.active_model_override, ctx.active_use_local_override
    if ctx.active_model_override != getattr(ctx, "active_model", None):
        # The same durable writer serves the card and the mind's work switch, with a stamped cite or its own.
        by_tool = action == "set" and carrier and carrier["source"] in ("mind", *route_choice.CITED_LEAD_SOURCES)
        ctx._pending_handover_reason = "mind_switch" if by_tool else "owner_model"
    ctx._owner_model_primary_changed = changed_primary
    ctx._owner_model_decided_at = (control.get("receipts") or {}).get(request_id, {}).get("decided_at")
    ctx._owner_model_request_id = request_id
    words = {"follow": "set this work to follow Main", "return": "requested a return to this work's primary",
             "wait": "requested waiting for this work's primary"}.get(action, "set this work's primary")
    told = getattr(ctx, "_owner_processing_notice", "") or ""
    pending = getattr(ctx, "_route_facts_pending", "") or ""
    tier_said = tier_words or (told if told and told in pending else "")  # a tier act told in an earlier drain
    # My ``switch_model`` on my human's word is my act; Follow, Return, Wait and Keep stay theirs over a cited primary.
    citing = CITING.get(carrier["source"]) if action == "set" and carrier else None
    who = "I" if mine or citing else "My human"
    ctx._route_facts_pending = " ".join(filter(None, [
        f"[ROUTE FACTS] {who} {words}{', ' + citing if citing else ''}: {local_lane_label(model, local)}.", tier_said]))
    return True


def primary_bound(ctx: Any, model: str, use_local: bool, usage: dict | None) -> None:
    """Record a durable choice once, after its ordinary or final request has rebound."""
    from ouroboros.loop_routes import note_owner_choice
    request_id = getattr(ctx, "_owner_model_request_id", None)
    if not request_id or request_id == getattr(ctx, "_owner_model_applied_id", None):
        return
    if usage is not None:
        note_owner_choice(usage, model, use_local, ts=getattr(ctx, "_owner_model_decided_at", None), new_request=True)
    if getattr(ctx, "_owner_model_primary_changed", False):
        ctx._lead_return_from = ctx._lead_episode = ctx._lead_role = None
    ctx._owner_model_applied_id = request_id
    ctx._owner_model_request_id, ctx._owner_model_primary_changed, ctx._owner_model_decided_at = None, False, None


def _apply_processing(ctx: Any, row: Mapping) -> str:
    """Mirror the carrier in place and report a new choice once, without moving the work."""
    carrier = route_choice.processing_snapshot((row.get("metadata") or {}).get(PROCESSING_KEY))
    metadata = getattr(ctx, "task_metadata", None)
    if carrier:
        if not isinstance(metadata, dict):
            metadata = ctx.task_metadata = dict(metadata or {})
        metadata[PROCESSING_KEY] = carrier
    elif row and isinstance(metadata, dict):
        metadata.pop(PROCESSING_KEY, None)
    request_id = (row.get("owner_processing") or {}).get("request_id")
    if not request_id or request_id == getattr(ctx, "_owner_processing_applied_id", None):
        return ""
    ctx._owner_processing_applied_id = request_id
    ctx._owner_processing_notice = processing_fact_words(carrier)
    return ctx._owner_processing_notice


def restore_current(ctx: Any, messages: list | None = None) -> bool:
    """Restore a newer durable primary; report whether it replaced the saved acting route."""
    if apply_current(ctx):
        from ouroboros.loop_routes import working_messages_on_model_switch

        if messages is not None:
            messages[:] = working_messages_on_model_switch(
                messages, ctx.active_model, ctx.active_model_override,
                source_target=(getattr(ctx, "drive_root", None), getattr(ctx, "task_id", "")))
        ctx.active_model, ctx.active_use_local = ctx.active_model_override, ctx.active_use_local_override
        return True
    return False
