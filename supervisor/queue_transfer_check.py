"""Check queue publications, admission identities and the returns a target cannot settle.

An older two-format reader can revoke an unused grant without putting back
the stop it lifted. It can also rediscover pauses independently of the queue.
An unrepresentable or unproved return therefore refuses this switch. Moving
the queue alone would not prove custody. Freeze also checks the sources
that an incompatible reader consults without the snapshot. Warm Resume
rollback alone does not settle Update waits or returned holds.
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
import stat
import sys
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path

from ouroboros import queue_observation as observation
from ouroboros.contracts.schema_versions import SCHEMA_VERSION_KEY
from ouroboros.installation_stop import confirm_absent
from ouroboros.task_result_schema import task_result_schema_refusal
from ouroboros.terminal_time import execution_owner_attempt, first_launch_continued, named_attempt, same_drive
from ouroboros.usage_origin import payer_root
from ouroboros.utils import machine_json
from ouroboros.work_stop import continuation_refusal, hold_fact, record_policy, verified_release
from supervisor.queue_transfer_codec import _DISPATCH, _digest, _encoded, _object, _read, _require, _text
from supervisor.queue_transfer_codec import expand_snapshot as expand_snapshot
from supervisor.work_stop_migration import FORMAT_KEY

ACTIVE_CARD_STATES = ("requested", "scheduled", "running", "interrupted")


def _schema_one_members(doc, members, published):
    """7.7–7.9 projected live keys, before padding pending envelopes with nulls."""
    legacy = FORMAT_KEY not in doc
    fields = {"_budget_pause", "_continuation_prepared", "_budget_pause_hold", "_budget_pause_resume"}
    if not legacy:
        fields.update(("_owner_wait_resume", "_working_recovery", "_resume_selection"))
    for lane in ("pending", "running"):
        for row in doc[lane]:
            task, tid = row["task"], row["id"]
            if tid not in members:
                continue
            member = members[tid]
            if legacy:
                for key in ("_owner_wait_resume", "_working_recovery", "_resume_selection"):
                    member.pop(key, None)
                if (hold := task.get("_budget_pause_hold")) is not None:
                    member["_budget_pause_hold"] = {k: hold[k] for k in ("selected", "fence_id") if k in hold}
                if "_budget_pause_consumed" in task:  # 7.7.0 only
                    member["_budget_pause_consumed"] = task["_budget_pause_consumed"]
            for key in fields & task.keys():
                if task[key] is None and (lane == "running" or key in published.get(tid, {})):
                    member[key] = None


def check_certificates(doc, running, alive, dispatch):
    beats, waits = alive.get("heartbeats"), alive.get("row_waits", {})
    _require(alive.get("generation") == doc["generation"] and isinstance(beats, dict) and beats.keys() == running
             and all(v is None or type(v) in (int, float) for v in beats.values())
             and observation._sound_waits(waits) and waits.keys() <= running and isinstance(alive.get("pool", {}), dict),
             "wrong queue certificate")
    expected = observation.dispatch_projection(doc)
    generation = dispatch.get("generation")
    if doc[SCHEMA_VERSION_KEY] == 1:
        # 7.7 had no stop stamp. 7.8 and 7.9 embedded rows under format 1.
        _require(doc.get(FORMAT_KEY, 1) == 1 and generation == doc["generation"]
                 and {"pending_count", "running_count", "acceptance_fences"} <= doc.keys()
                 and alive.keys() <= {"generation", "ts", "heartbeats"} and "project_demand" not in doc
                 and dispatch.get("reason") == doc.get("reason"), "invalid schema 1 publication")
        _schema_one_members(doc, expected["members"], dispatch["members"])
    else:
        _require(FORMAT_KEY in doc, "uncertified queue publication")
        # 7.10 and 7.11 certified a different dispatch generation explicitly.
        if "project_demand" in doc or "documents" in alive:
            others = {} if generation == doc["generation"] else {_DISPATCH: generation}
            _require(alive.get("documents", {}) == others, "wrong queue dispatch generation")
        if "project_demand" in doc:
            _require(doc["project_demand"].get("scope") == "last_assignment_pass"
                     and not {"memory_admission", "park_activity"} & doc.keys()
                     and alive.keys() <= {"generation", "ts", "heartbeats", "documents"}, "invalid 7.10 publication")
    facts = {k: v for k, v in dispatch.items() if k not in {"ts", "generation", "reason"}}
    _require(_text(generation) and _encoded(facts) == _encoded(expected),
             "dispatch facts disagree with the saved queue")


def check_unsettled_returns(document):
    """Checked targets lack at least one settlement step. Inspect the expanded publication alone."""
    if "queue_return" in (document or {}):
        raise ValueError("settle the returned queue before switching versions")
    for lane in ("pending", "running"):
        for row in (document or {}).get(lane, ()):
            task = row["task"]
            released = (task.get("_budget_pause_resume") or {}).get("released_hold")
            if ("queue_return_door" in row or "queue_return" in (task.get("_budget_pause_hold") or {})
                    or isinstance(released, dict) and "queue_return" in released):
                raise ValueError(f"settle the returned queue hold for {row['id']} before switching versions")
            if "awaits_update" in (task.get("_owner_wait_resume") or {}):
                raise ValueError(f"settle the Update wait for {row['id']} before switching versions")


def check_publication(root, saved, kind, *, preflight=False, cold_intent=None):
    """Only strict Resume rollback needs pause records. Keep the two proofs distinct even for an empty queue."""
    if kind == "isolate":
        transferable(root, saved.snapshot)
        if preflight:
            check_return(root, saved.snapshot, decode=_object, cold_intent=cold_intent)
        return None
    if kind == "current":
        return None
    check_unsettled_returns(saved.snapshot)
    if kind == "update":
        return _digest(_encoded({"no_update_waits": saved.inventory}))
    # Even a certified 7.7 queue can admit extra rows during legacy conversion.
    if saved.snapshot is not None and FORMAT_KEY not in saved.snapshot:
        raise ValueError("unconfirmed queue for partial reader")
    try:
        return _digest(_encoded(pause_evidence(root, saved.snapshot, decode=_object, cold_intent=cold_intent)))
    except (AttributeError, LookupError, TypeError, RecursionError, OverflowError):
        raise ValueError("unreadable queue pause evidence") from None


def _saved_source(ref, tid):
    return (isinstance(ref, dict) and ref.get("task_id", tid) == tid
            and isinstance(ref.get("path"), str) and bool(ref["path"])
            and type(ref.get("size")) is int and ref["size"] >= 0
            and isinstance(ref.get("sha256"), str) and len(ref["sha256"]) == 64)


def local_payer(root, record):
    return same_drive(payer_root(record, root), root) is True


def project_basis(record, tid):
    """The API card may keep the folder census. Validate it before comparing only the admitted route."""
    from ouroboros.project_admission import frozen_admission, validate_project_admission

    try:
        return frozen_admission(validate_project_admission(record.get("_project_admission")))
    except (ValueError, TypeError, RuntimeError) as exc:
        raise ValueError(f"unverified Project basis for {tid}") from exc


def working_predecessor(row):
    """Identify the previous attempt of this id. The original bytes can belong to a retry ancestor."""
    task, tid = row["task"], row["id"]
    recovery = task.get("_working_recovery")
    if recovery is None:
        return None
    from ouroboros.working_checkpoint import SOURCE_WORKING, recovery_predecessor

    source = recovery.get("source_task_id")
    error = f"unidentified working source for {tid}"
    rolling = recovery.keys() & {"pending_rolling_sha256", "unavailable_rolling_sha256"}
    if rolling:
        # freeze_pending_checkpoints can also retain the frozen ref beside the digest while
        # the dispatch verdict is unreadable. Only that duty can resolve the obligation.
        digest, previous = recovery[next(iter(rolling))], recovery.get("from_attempt")
        _require(len(rolling) == 1 and source == tid and type(previous) is int and previous > 0
                 and previous + 1 == _attempt(row)
                 and recovery.get("source_kind", SOURCE_WORKING) == SOURCE_WORKING
                 and isinstance(digest, str) and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
                 and not recovery.keys() & {"target_attempt", "target_task_id", "continued_from_attempt",
                                            "continued_from_task_id"}, error)
        if "unavailable_rolling_sha256" in rolling:
            refusal = recovery.get("refusal")
            _require("source_ref" not in recovery and isinstance(refusal, dict)
                     and refusal.get("reason") == "dispatch_outcome_unknown"
                     and refusal.get("refusal_basis") == "saved_work_unverified", error)
        if "source_ref" not in recovery:
            return previous
    prior = recovery_predecessor({**task, "_attempt": _attempt(row)})
    _require(prior and _text(source) and _saved_source(recovery["source_ref"], source)
             and (prior[0] == tid or prior[0] == source), error)
    return prior[1] if prior[0] == tid else None


def _attempt(row):
    return row["task"].get("_attempt") or row.get("attempt")


def _stop_door(hold):
    policy = record_policy(hold)
    if policy["cause"] == "panic":
        return "panic"
    if policy["cause"] == "app_stop":
        return "owner_restart" if (policy.get("door") or hold.get("door")) == "owner_restart" else "app_stop"
    return ""


def _stronger(a, b, tid):
    """An existing stop keeps its own release and attribution. Never break a tie by age."""
    if not a or not b:
        return a or b
    # A crash can leave the membership mark on just one copy of the same stop.
    if _encoded({**a, "queue_return": True}) == _encoded({**b, "queue_return": True}):
        return a if a.get("queue_return") else b
    for hold, other in ((a, b), (b, a)):
        policy, previous = record_policy(hold), record_policy(other)
        if (policy["cause"] == "panic" and previous["cause"] != "panic"
                or _stop_door(hold) == "owner_restart" and _stop_door(other) == "app_stop"
                or previous.get("door_replaceable") and not policy.get("door_replaceable")):
            return hold
    raise ValueError(f"conflicting queue stops for {tid}")


def _card_attempt(card):
    """The API preserves caller metadata. Only legacy writers can identify an attempt there."""
    fields = card if card.get("api_admission") is None else {key: card.get(key) for key in ("task_attempt", "_attempt")}
    observed = named_attempt(fields)
    if (owner := card.get("execution_owner")) is None:
        return observed
    tid = card.get("task_id")
    physical = execution_owner_attempt(tid, owner)
    _require(physical is not None and observed in (None, physical), f"conflicting queue executor for {tid}")
    return physical


def _check_attempt(lane, row, card, *, retiring):
    from supervisor.queue_timeouts import REASON_DEADLINE, retry_assignment, retry_deadline

    tid, task, expected = row["id"], row["task"], _attempt(row)
    observed, owner = _card_attempt(card), card.get("execution_owner")
    if card.get("budget_pause") and retiring:
        point = card["budget_pause"]
        saved = (task.get("_budget_pause") or {}).get("checkpoint") or {}
        if saved and point.get("pause_id") == saved.get("pause_id"):
            for key in ("source_ref", "task_attempt", "pause_generation"):
                if point.get(key) is not None:
                    _require(_encoded(point[key]) == _encoded(saved[key]), f"conflicting queue pause sources for {tid}")
    if "admitted_dispatch_attempt" in card:
        mark = card["admitted_dispatch_attempt"]
        _require(type(mark) is int and expected and 0 < mark <= expected, f"conflicting queue dispatch for {tid}")
    retry = task.get("_terminalization_retry")
    cancel_event = isinstance(retry, dict) and retry.get("trigger") == "pending_cancel_event"
    if observed is None:
        # A scheduled receipt and a Stop before dispatch need not have an executor stamp.
        unstarted = (expected == 1 and task.get("admitted_dispatch") == "none"
                     and card.get("status") in ("requested", "scheduled", "cancelled", "cancel_requested", "failed")
                     and not card.get("started_at") and not card.get("admitted_dispatch_mark")
                     and "admitted_dispatch_attempt" not in card and card.get("admitted_dispatch", "none") == "none")
        _require(not (retiring or cancel_event) or expected is None or unstarted, f"unverified queue attempt for {tid}")
        return
    prior = retry_assignment(task) if lane == "pending" else None
    prior_assignment = (observed == prior and _encoded(task["_execution_owner"]) == _encoded(owner)
                        and card.get("admitted_dispatch") == "possible" and card.get("admitted_dispatch_attempt") == prior
                        and _text(card.get("admitted_dispatch_mark")))
    if cancel_event and (observed != expected or prior is not None):
        origin = card.get("cancel_origin")
        source = task.get("_working_recovery")
        _require(prior_assignment and card.get("status") == "cancelled" and isinstance(origin, dict)
                 and _text(origin.get("request_id")) and origin["request_id"] == retry.get("claim_request_id")
                 and (source is None or source.get("cause") == "worker_crash" and working_predecessor(row) == observed),
                 f"unverified cancellation event for queue attempt {tid}")
        return
    debt = (lane == "pending" and retry_deadline(task) and (
        card.get("status") == "failed" and card.get("reason_code") == REASON_DEADLINE
        or card.get("status") in ACTIVE_CARD_STATES and "unsubmitted_launch" in retry))
    previous = working_predecessor(row) if not retiring or debt else None
    interrupted = card.get("status") == "interrupted" or (
        card.get("status") == "scheduled" and continuation_refusal(task).get("dispatch_unknown"))
    if not retiring and task.get("_seed_return") and expected == 2:
        previous = 1  # the seed is checked against this card before publication
    elif prior_assignment and not task.get("_working_recovery") and (debt or not retiring and interrupted):
        previous = observed  # death before the first save. No source means no replay.
    _require(type(observed) is int and expected and (
        observed == expected or observed == previous
        or observed == 0 and (task.get("_is_direct_chat") or task.get("_presence_turn"))
        and "admitted_dispatch_attempt" not in card
        and first_launch_continued(tid, owner, previous or expected)),
        f"queue result belongs to a different attempt for {tid}")


def _legacy_promotion(task, card, receipt):
    """The pending writer before admission tokens preserved the assignment, never proof of nonlaunch."""
    expected = card.get("expected_output") or ""
    return (not task.keys() & {"_admission_owner_token", "_continuation_prepared", "_project_admission_restore_hold",
                               "admitted_dispatch", "_project_scope_none"}
            and isinstance(receipt, dict) and _text(receipt.get("routing_token"))
            and receipt.get("status") in ("scheduled", "unconfirmed")
            and receipt.get("queue_snapshot_persisted") is True
            and task.get("root_task_id") == card.get("root_task_id") == task["id"]
            and task.get("delegation_role") == card.get("delegation_role") == "root"
            and task.get("type") == "task" and not task.get("parent_task_id") and not task.get("_is_direct_chat")
            and task.get("objective") == task.get("description") == card.get("description")
            and isinstance(task.get("objective"), str) and task["objective"].strip()
            and isinstance(task.get("text"), str) and task["text"].startswith(task["objective"])
            and isinstance(expected, str) and (task.get("expected_output") or "") == expected.strip()
            and _encoded(task.get("task_contract")) == _encoded(card.get("task_contract")))


def _check_receipts(task, card, *, legacy_pending):
    """Each writer names its admission differently. The host's private hold token never goes on the wire."""
    tid, token = task["id"], task.get("_admission_owner_token")
    metadata = task.get("metadata") or {}
    for field, key in (("api_admission", "token"), ("promotion_admission", "routing_token"),
                       ("workspace_preparation", "token")):
        if card.get(field) is not None:
            receipt = card[field]
            if field == "promotion_admission" and legacy_pending and _legacy_promotion(task, card, receipt):
                continue
            _require(isinstance(receipt, dict) and _text(token) and receipt.get(key) == token
                     and (field != "api_admission" or receipt.get("status") == "accepted"),
                     f"queue admission receipt changed for {tid}")
    if "schedule_admission" in card:
        receipt, occurrence = card["schedule_admission"], metadata.get("schedule_occurrence")
        frozen = receipt.get("task") if isinstance(receipt, dict) else None
        _require(isinstance(frozen, dict) and frozen.get("id") == tid, f"invalid queue schedule for {tid}")
        if occurrence:
            _require(all(occurrence.get(k) and receipt.get(k) == occurrence[k] for k in ("schedule_id", "token"))
                     and str(frozen.get("chat_id")) == str(task["chat_id"]),
                     f"conflicting queue schedule for {tid}")
        else:
            _require(_encoded(frozen) == _encoded(task), f"unverified queue schedule for {tid}")
    if "continuation_admission" in card:
        from supervisor.continuation_admission import _linked_hint, _verified_receipt

        receipt = card["continuation_admission"]
        binding = receipt.get("binding") if isinstance(receipt, dict) else None
        _require(isinstance(binding, dict) and binding.get("successor_task_id") == tid
                 and _text(token) and binding.get("admission_token") == token,
                 f"unverified queue Continue for {tid}")
        _verified_receipt(receipt, binding)
        _linked_hint(task, binding)


def _check_address(root, row, card, *, retiring, legacy_pending):
    from ouroboros.cancel_retry_lineage import retry_root_shape

    task, tid = row["task"], row["id"]
    tree, recorded = retry_root_shape(tid, task), retry_root_shape(tid, card)
    executor = card.get("execution_owner") or {}
    _require(local_payer(root, card) and same_drive(executor.get("data_root", root), root) is True,
             f"queue result belongs to a different payer for {tid}")
    for field in ("root_task_id", "parent_task_id"):
        if retiring or card.get(field) or (card.get("metadata") or {}).get(field):
            _require(recorded[field] == tree[field], f"conflicting queue {field} for {tid}")
    for field in ("delegation_role", "original_task_id", "timeout_retry_from"):
        if tree[field] and recorded[field]:
            _require(recorded[field] == tree[field], f"conflicting queue {field} for {tid}")
    if retiring and tree["is_root_task"]:
        _require(recorded["is_root_task"], f"conflicting queue root for {tid}")
    if card.get("_project_admission") is not None:
        _require(_encoded(project_basis(card, tid)) == _encoded(project_basis(task, tid)),
                 f"queue result disagrees on _project_admission for {tid}")
    for field in ("project_id", "_admission_owner_token", "workspace_root", "child_drive_root",
                  "admission_author"):
        if card.get(field) not in (None, "", {}):
            value = task.get(field)
            if field == "child_drive_root" and not value:
                value = task.get("drive_root")  # the terminal writer's fallback
            _require(_encoded(card[field]) == _encoded(value), f"queue result disagrees on {field} for {tid}")
    chat = card.get("chat_id")
    if chat is not None:
        _require(str(chat) == str(task["chat_id"]), f"queue result disagrees on chat_id for {tid}")
    opening = task.get("origin_message_ref") or (task.get("metadata") or {}).get("origin_message_ref")
    origin = card.get("origin_message_ref") or (card.get("metadata") or {}).get("origin_message_ref")
    for ref in (origin, card.get("admitted_opening_ref")):
        if ref:
            _require(_encoded(ref) == _encoded(opening), f"conflicting queue opening for {tid}")
    _check_receipts(task, card, legacy_pending=legacy_pending)
    if retiring:
        _require(chat is not None or card.get("_admission_owner_token") or card.get("api_admission")
                 or card.get("promotion_admission") or origin or card.get("admitted_opening_ref"),
                 f"unverified queue address for {tid}")


def check_result(root, lane, row, card, *, intent=None, legacy_pending=False):
    """Validate the binding before any outcome can retire the row, including a task-wide Stop."""
    from ouroboros.cancel_intents import INTENT_CLAIMED, INTENT_REQUESTED
    from ouroboros.cancel_retry_lineage import discharged_retry_latch
    from ouroboros.task_results import STATUS_CANCEL_REQUESTED, task_result_ended
    from supervisor.ended_work_helpers import closes_only_parked_row

    task, tid = row["task"], row["id"]
    if intent is not None:
        _require(intent.get("task_id") == tid and _text(intent.get("request_id"))
                 and intent.get("state") in (INTENT_REQUESTED, INTENT_CLAIMED), f"unverified queue Stop for {tid}")
    retiring = (task_result_ended(card) or card.get("status") == STATUS_CANCEL_REQUESTED
                or discharged_retry_latch(card) or intent is not None and not closes_only_parked_row(intent))
    _check_attempt(lane, row, card, retiring=retiring)
    if lane == "running" and (task.get("_is_direct_chat") or task.get("_presence_turn")):
        from ouroboros.project_admission import returned_basis

        # The first direct frame may still have been in flight when the body saved its binding.
        if basis := returned_basis(task, card, _attempt(row)):
            room = project_basis(card, tid).get("project")
            _require(room and str(room["chat_id"]) == str(task["chat_id"]),
                     f"conflicting returned Project room for {tid}")
            task.update(basis)
    _check_address(root, row, card, retiring=retiring, legacy_pending=legacy_pending)
    if retiring:
        return True
    root_id = task.get("root_task_id") or tid
    if card.get("_owner_hold"):
        task["_owner_hold"] = card["_owner_hold"]
    limit = card.get("resource_limit") or {}
    if limit.get("status") == "budget_hold" and task.get("_continuation_prepared") is None:
        stop = {k: v for k, v in limit.items()
                if k not in ("status", "auto_resume", "resume_policy", "exact_continuation")}
        _require(stop.get("root_task_id") in (None, "", root_id), f"queue stop changed roots for {tid}")
        if "stop_cause" in stop:
            stop.setdefault("door", stop.pop("stop_cause"))
        policy = record_policy({"reason": stop.get("reason"), "door": stop.get("door")})
        if policy["cause"] == "refusal":
            _require(continuation_refusal(task).get("reason") == stop.get("reason"),
                     f"unverified queue refusal for {tid}")
        else:
            stop["release"] = verified_release(stop)
            if "selected" in stop or "by" not in stop and (hold_fact(task) or {}).get("by"):
                # A returned locator can meet its legacy card again before the
                # first ordinary restore. Compare the same spelling on both.
                from supervisor.work_stop_migration import _normalize_task

                _require(stop.get("selected", False) is False, f"unsettled legacy queue grant for {tid}")
                projection = {"id": tid, "_budget_pause_hold": stop}
                _normalize_task(projection, {}, [])
                stop = hold_fact(projection)
                _require(stop, f"unverified legacy stop for {tid}")
            task["_budget_pause_hold"] = _stronger(hold_fact(task), stop, tid)
    if lane == "pending":
        _pending_point(row, card)
    return False


def _pending_point(row, card):
    """A pause can reach the result before the queue. Only its own attempt can inherit it."""
    from ouroboros.budget_pause import LIVE_PAUSE_STATES, STATE_RESUME_GRANTED, exact_pause_marker

    task, tid = row["task"], row["id"]
    saved = task.get("_budget_pause") or {}
    current = card.get("budget_pause") or {}
    if current.get("state") not in LIVE_PAUSE_STATES:
        _require(not saved.get("exact_continuation"), f"queue pause is no longer current for {tid}")
        return
    root_id = task.get("root_task_id") or tid
    if saved.keys() & {"settling", "settled"}:
        _check_archive_pause(row, current, root_id)
        return
    if current.get("state") == STATE_RESUME_GRANTED:
        if task.get("_budget_pause_resume"):
            return  # _retire_resume verifies the grant and its exact locator together on incoming rows
        # The explicit grant can reach its card before the handoff is published.
        # Only the same blocked locator survives for Resume's orphan-grant CAS.
        grant = current.get("grant") or {}
        _require(isinstance(grant, dict) and grant.get("single_use") is True and _text(grant.get("grant_id"))
                 and grant.get("authority") in ("explicit_resume", "sleep_readiness", "authority_readable")
                 and not grant.get("consumed_at") and not grant.get("revoked_at")
                 and type(grant.get("generation")) is int and grant["generation"] > 0
                 and _encoded(grant["generation"]) == _encoded(current.get("resume_generation"))
                 and grant.get("pause_id") == current.get("pause_id") == (saved.get("checkpoint") or {}).get("pause_id")
                 and _encoded(grant.get("pause_generation")) == _encoded(current.get("pause_generation"))
                 and saved.get("exact_continuation") is True
                 and ("released_hold" not in grant or grant["released_hold"] == hold_fact(task)),
                 f"unsettled queue Resume for {tid}")
    _require(current.get("exact_continuation") is True
             and current.get("root_task_id") in (None, "", root_id)
             and type(current.get("task_attempt")) is int and current["task_attempt"] == _attempt(row)
             and type(current.get("pause_generation")) is int and current["pause_generation"] > 0
             and isinstance(current.get("pause_id"), str) and current["pause_id"]
             and _saved_source(current.get("source_ref"), tid),
             f"unsettled queue pause or Resume for {tid}")
    marker = exact_pause_marker(current, default_root=root_id)
    old, new = saved.get("checkpoint") or {}, marker["checkpoint"]
    if saved.get("exact_continuation") and old.get("pause_id") == new["pause_id"]:
        _require(all(_encoded(old.get(k)) == _encoded(new[k]) for k in ("source_ref", "task_attempt", "pause_generation"))
                 and all(saved.get(k) == marker.get(k) for k in ("reason", "scope", "rail")),
                 f"conflicting queue pause sources for {tid}")
        return
    _require(not old or new["pause_generation"] > old["pause_generation"], f"conflicting queue pauses for {tid}")
    _require(not task.get("_park_confirmation") and not task.get("_working_recovery"),
             f"queue still owes the previous pause for {tid}")
    task["_budget_pause"] = marker


def _check_archive_pause(row, current, root_id):
    """A request can lack both a generation and bytes. Its archive duty owns the clock and the verdict."""
    from ouroboros.budget_pause import (
        RESTORE_REFUSAL_SOURCE_MISSING, RESTORE_REFUSAL_SOURCE_UNREADABLE, STATE_PAUSED, STATE_PAUSING,
        exact_pause_marker,
    )
    from supervisor.restart_retention import PAUSE_SOURCE_SETTLING

    task, tid = row["task"], row["id"]
    saved = task["_budget_pause"]
    marker = exact_pause_marker(current, default_root=root_id)
    point = saved.get("checkpoint")
    record = saved.get("settling", saved.get("settled"))
    error = f"unverified archive pause for {tid}"
    generation = current.get("pause_generation")
    _require(isinstance(point, dict) and isinstance(record, dict) and bool(_attempt(row))
             and (generation is None or type(generation) is int and generation > 0)
             and current.get("exact_continuation", True) is True and not current.get("grant")
             and marker["root_task_id"] == root_id and _text(current.get("pause_id"))
             and type(current.get("task_attempt")) is int and current["task_attempt"] == _attempt(row)
             and point.get("source_ref") is None
             and all(saved.get(k) == marker[k] for k in ("reason", "scope", "rail"))
             and record.get("pause_id") == current["pause_id"] and type(record.get("task_attempt")) is int
             and record["task_attempt"] == _attempt(row), error)
    if "settling" in saved:
        _require("settled" not in saved and record.get("reason") == PAUSE_SOURCE_SETTLING
                 and type(record.get("observed_at")) in (int, float) and record["observed_at"] > 0
                 and _text(record.get("pause_source")), error)
    else:
        _require(record.get("outcome") in (RESTORE_REFUSAL_SOURCE_MISSING, RESTORE_REFUSAL_SOURCE_UNREADABLE), error)
    if current.get("source_ref") is None:
        _require(current.get("state") == STATE_PAUSING and _encoded(point) == _encoded(marker["checkpoint"]), error)
    else:
        # The duty can finish saving the source and then lose its queue publication.
        _require("settling" in saved and current.get("state") in (STATE_PAUSING, STATE_PAUSED)
                 and _saved_source(current["source_ref"], tid) and current.get("paused_at") == record["observed_at"]
                 and all(_encoded(point.get(k)) == _encoded(current.get(k))
                         for k in ("pause_id", "pause_generation", "task_attempt")), error)


def transferable(root: Path, document: dict | None, *, incoming: bool = False) -> None:
    """The return reader's wire contract, checked before export and again before the first move.

    After handoff only the files are available. In particular, moving a live
    one-use grant would split its revocation between two different readers.
    On return, the import owner can compare the other writer's handoffs
    and recovery links with the imported cards before imposing holds.
    """
    if document is None:
        return
    from ouroboros.task_results import validate_task_id

    blocked = () if incoming else ("_budget_pause_resume", "_owner_wait_resume", "_seed_return")
    for lane in ("pending", "running"):
        returning = incoming and lane == "pending"
        restricted = blocked if returning else (*blocked, "_continuation_prepared", "_terminalization_retry")
        for row in document[lane]:
            task, tid = row["task"], validate_task_id(row["id"])
            attempt = task.get("_attempt") or row.get("attempt")
            if not local_payer(root, task):
                raise ValueError(f"queue return needs a different payer for {tid}")
            if task.get("metadata") is not None and not isinstance(task["metadata"], dict):
                raise ValueError(f"invalid saved task metadata for {tid}")
            if "_project_admission" in task:
                basis = project_basis(task, tid)
                if basis["project_id"] != task.get("project_id") or task.get("_project_scope_none"):
                    raise ValueError(f"conflicting Project basis for {tid}")
            for key in restricted:
                if task.get(key) is not None:
                    raise ValueError(f"settle {key} for {tid} before switching versions")
            pause = task.get("_budget_pause") or {}
            archive = pause.keys() & {"settling", "settled"}
            if pause.keys() & {"provisional_hold_id", "provisional_grant"} or archive and (
                    not returning or pause.get("exact_continuation") is not True):
                raise ValueError(f"settle the saved pause for {tid} before switching versions")
            if pause.get("exact_continuation") and not archive:
                point = pause.get("checkpoint")
                if (pause["exact_continuation"] is not True or not isinstance(point, dict)
                        or type(point.get("task_attempt")) is not int or point["task_attempt"] != attempt
                        or not isinstance(point.get("pause_id"), str) or not point["pause_id"]
                        or type(point.get("pause_generation")) is not int or point["pause_generation"] < 1
                        or not _saved_source(point.get("source_ref"), tid)):
                    raise ValueError(f"unidentified pause source for {tid}")
            recovery = task.get("_working_recovery")
            if recovery is not None:
                if recovery.keys() & {"pending_rolling_sha256", "unavailable_rolling_sha256"} and not returning:
                    raise ValueError(f"settle the pending working source for {tid} before switching versions")
                if recovery.get("source_task_id") != tid:
                    # Only the return can consult both imported cards before restoring missing links.
                    _require(incoming and _text(recovery.get("source_task_id")), f"unidentified working source for {tid}")
                else:
                    working_predecessor(row)
    if not isinstance(document.get("park_activity", []), list):
        raise ValueError("unreadable queue activity receipts")
    for receipt in document.get("park_activity", []):
        event = receipt.get("event") if isinstance(receipt, dict) else None
        if not isinstance(event, dict) or not all(isinstance(event.get(k), str) and event[k]
                                                 for k in ("type", "event_id", "task_id", "pause_id")):
            raise ValueError("unidentified queue activity receipt")


def check_incoming_wait(row, card):
    """7.14 Update copies the waiting checkpoint and adds the restart id, keeping the attempt.

    Compare the whole checkpoint (including the question or review binding). The
    source reader at Resume still has to prove its bytes and launch evidence.
    """
    from ouroboros.budget_pause import LIVE_PAUSE_STATES

    task, tid = row["task"], row["id"]
    handoff = task["_owner_wait_resume"]
    current = card.get("owner_wait")
    error = f"unverified queue wait for {tid}"
    _require(isinstance(handoff, dict), error)
    if "refusal" in handoff:
        # A 7.14 boot could fail to read the wait or its later result. Only
        # the queue carries that restriction. No restart choice travels with it.
        handoff = handoff.copy()
        refusal = handoff.pop("refusal")
        _require(isinstance(refusal, dict) and refusal.keys() <= {
                    "reason", "root_task_id", "pause_id", "by", "held_at", "detail"}
                 and refusal.get("root_task_id") in (None, "", task.get("root_task_id") or tid)
                 and not refusal.get("pause_id") and refusal.get("reason") in (
                     "restore_refused:owner_wait_source_unavailable", "restore_refused:pause_record_unreadable"), error)

    def checkpoint(wait):
        # A wait can have crossed an earlier Update. Neither receipt identifies its source.
        return _encoded({k: v for k, v in wait.items() if k not in ("restart_transaction_id", "without_delegates")})

    _require(isinstance(current, dict)
             and _text(handoff.get("restart_transaction_id"))
             and not handoff.keys() & {"awaits_update", "resume_only_from", "resume_receiver", "restart_choice"}
             and current.get("state") == "waiting" and current.get("reason") in ("owner", "review", "sleep")
             and _text(current.get("wait_id")) and _saved_source(current.get("source_ref"), tid)
             and type(current.get("task_attempt")) is int and current["task_attempt"] == _attempt(row)
             and not task.get("_budget_pause") and (card.get("budget_pause") or {}).get("state") not in LIVE_PAUSE_STATES
             and checkpoint(handoff) == checkpoint(current), error)


def _check_clock(record, tid, due, *, live):
    """Older clocks mint fresh ids. Only the visible queue excludes overlapping runs."""
    from supervisor.schedule_time import parse_schedule_time, timezone_for_schedule

    # Even a missing clock can return under the same id (manifest sync or upsert).
    if live:
        raise ValueError(f"schedule could overlap {tid} under a new id. Finish the open run before switching")
    trigger = record.get("trigger") or {}
    kind = str(trigger.get("type") or "cron").strip().lower()
    if not record or kind not in ("once", "cron") or kind == "once" and record.get("completed_at"):
        return
    at = trigger.get("run_at") if kind == "once" else record.get("next_run_at")
    tz = timezone_for_schedule(record)
    point, accepted = parse_schedule_time(at, tz), parse_schedule_time(due, tz)
    if point and accepted and point.timestamp() != accepted.timestamp():
        return
    raise ValueError(f"schedule could repeat {tid} under a new id. Let this version settle the firing point first")


def _check_occurrence(record, tid, card, queued):
    """From 7.6 the table can also republish the SAME task, even on a disabled schedule."""
    from ouroboros.task_results import task_result_ended

    occ = record["occurrence"]
    receipt = card.get("schedule_admission") or {}
    if not queued and not card and occ.get("phase") == "claimed" and occ.get("dispatch") != "possible":
        return  # never admitted
    if occ.get("dispatch") != "possible":
        if (not occ.get("token") or receipt.get("token") != occ["token"]
                or receipt.get("schedule_id") != record.get("id") or (receipt.get("task") or {}).get("id") != tid
                or card.get("status") == "scheduled" and receipt.get("dispatch") != "possible"):
            raise ValueError(f"schedule admission for {tid} is unsettled. Let this version reconcile it before switching")
    _check_clock(record, tid, receipt.get("due_at") or occ.get("due_at"),
                 live=queued and not task_result_ended(card))


def _check_direct(tid, card, listed):
    from ouroboros.task_carrier import execution_kind
    from ouroboros.task_results import task_result_ended
    from supervisor.direct_roots import stopped_direct_wait_hold

    if not card or task_result_ended(card) or card.get("status") == "cancel_requested":
        return
    pause = card.get("budget_pause") or {}
    # The envelope moved from the pause to the task body. Both readers shipped.
    if pause.get("state") == "pausing" and pause.get("source_ref") and any(
            task and task.get("id") == tid and task.get("_is_direct_chat")
            for task in (card.get("park_task"), pause.get("park_task"))):
        raise ValueError(f"direct pause for {tid} can be restored separately. Finish parking it before switching")
    stamped = (card.get("execution_owner") or {}).get("process")
    running = card.get("status") == "running" and execution_kind(card) == "direct"
    if listed or stamped and (running or stopped_direct_wait_hold(card)):
        raise ValueError(f"direct turn {tid} can be recovered separately. Reconcile it on this version first")


def _occupied(txn):
    from ouroboros.store_import import OCCUPIED

    refused = txn.meta(OCCUPIED)
    if refused is not None and not isinstance(refused, dict):
        raise ValueError("unreadable import refusals")
    return refused or {}


def _body(txn, tid, occupied):
    # A refused old file reserves its id even when import retained the prior SQLite body.
    if tid in occupied:
        raise ValueError(f"refused saved result for {tid}")
    return txn.body_text(tid)


def _card(txn, tid, occupied, decode):
    if txn is None:
        return {}
    body = _body(txn, tid, occupied)
    if body is None:
        if txn.row(tid, "task_id"):
            raise ValueError(f"missing saved result for {tid}")
        return {}  # a queue-only admission
    card = decode(body.encode("utf-8"))
    if (task_result_schema_refusal(card) or card.get("task_id") != tid
            or not isinstance(card.get("status"), str) or not card["status"].strip()
            or card["status"] != txn.row(tid, "status")):
        raise ValueError(f"unverified saved result for {tid}")
    return card


def check_return(root, document, *, decode, cold_intent=None):
    """One pre-export observation, including claims and direct turns ahead of the first publication."""
    from ouroboros.cancel_intents import active_intents
    from ouroboros.task_results import task_result_ended, validate_task_id
    from supervisor.direct_roots import FRAGMENT_NAME
    from supervisor.schedule_time import decode_schedule_table

    store = sys.modules.get("ouroboros.store")
    if store is None:
        raise ValueError("queue result reader unavailable before transfer")
    from supervisor.task_admission import own_unput_receipt

    queued = {r["id"]: (lane, r) for lane in ("pending", "running") for r in (document or {}).get(lane, [])}
    with ExitStack() as held:
        def source(path):
            try:
                raw, _ = _read(path, batch=held)
                return {} if raw is None else decode(raw)
            except ValueError as exc:
                raise ValueError(f"cannot verify {path.name} before queue transfer") from exc

        def rows(path, field):
            items = source(path).get(field, [])
            if not isinstance(items, list) or not all(isinstance(r, dict) for r in items):
                raise ValueError(f"cannot verify {path.name} before queue transfer")
            return items

        direct = {str(row["task_id"]) for row in rows(root / FRAGMENT_NAME, "roots") if row.get("task_id")}
        campaign = (source(root / "state/evolution_campaign.json")
                    if any(row["task"].get("type") == "evolution" for _, row in queued.values()) else {})
        schedules, claims = {}, {}
        table = {"tasks": rows(root / "state/scheduled_tasks.json", "tasks")}
        for record in decode_schedule_table(table)["tasks"]:
            sid = str(record.get("id") or "").strip()
            if sid in schedules:
                raise ValueError("conflicting schedule ids before queue transfer")
            schedules[sid] = record
            if (occ := record.get("occurrence")) is not None:
                if not isinstance(occ, dict) or not sid or not isinstance(occ.get("task_id"), str):
                    raise ValueError("unidentified schedule occurrence before queue transfer")
                tid = validate_task_id(occ["task_id"])
                if tid != occ["task_id"] or tid in claims:
                    raise ValueError("conflicting schedule occurrences before queue transfer")
                claims[tid] = record

        ids = queued.keys() | claims.keys() | direct
        txn, occupied = None, {}
        if _file(store.store_path(root)) is not None:
            txn = held.enter_context(_pause_store(root, cold_intent=cold_intent))
            occupied = _occupied(txn)
            # The same indexed candidates as direct_roots and pausing_envelopes. No task history.
            ids.update(tid for tid, in txn.conn.execute(
                "SELECT task_id FROM tasks WHERE status='running' UNION ALL "
                "SELECT task_id FROM tasks WHERE status='scheduled' AND owner_wait_reason IN ('sleep','owner_pause') "
                "AND owner_wait_state IN ('waiting','retained') UNION ALL "
                "SELECT task_id FROM tasks INDEXED BY tasks_budget_pause "
                "WHERE budget_pause_state<>'' AND budget_pause_state='pausing'"))
        elif store.generation_stamped(root) or store.retired_sibling(root) or store.holds_facts(root):
            raise ValueError("queue results need import or recovery on this version before switching")

        stops = active_intents(root, strict=True) if queued else {}
        for tid in ids:
            try:
                card = _card(txn, tid, occupied, decode)
                _check_direct(tid, card, tid in direct)
                if tid in claims:
                    _check_occurrence(claims[tid], tid, card, tid in queued)
                if tid not in queued:
                    continue
                lane, row = queued[tid]
                task = row["task"]
                ended = check_result(root, lane, {**row, "task": dict(task)}, card, intent=stops.get(tid))
                if own_unput_receipt(card, task.get("_admission_owner_token")):
                    raise ValueError(f"settle workspace preparation for {tid} before hiding its queue admission")
                if not ended and (card.get("budget_pause") or {}).get("state") == "resume_granted":
                    raise ValueError(f"settle the queue Resume for {tid} before switching versions")
                if card.get("status") in ("running", "interrupted"):
                    raise ValueError(f"older versions can close {tid} as orphaned. Let this version settle it first")
                if (card.get("status") == "requested"
                        and (card.get("promotion_admission") or {}).get("status") == "emitted"):
                    raise ValueError(f"reconcile the pending promotion for {tid} on this version before switching")
                # With the queue hidden, an idle Evolution tick can archive its
                # own admitted transaction as dispatch_not_persisted and replace it.
                active = campaign.get("active_transaction") or {}
                if (campaign.get("status") == "active" and active.get("task_id") == tid
                        and not task_result_ended(card) and not active.get("commit_sha")
                        and active.get("dispatch_status") != "reaping"):
                    raise ValueError(f"finish the active Evolution cycle {tid} before switching versions")
                meta = task.get("metadata") or {}
                timing = meta.get("schedule_occurrence") or {}
                receipt = card.get("schedule_admission") or {}
                stored = card.get("metadata") or {}
                names = {name for name in (timing.get("schedule_id"), meta.get("schedule_id"),
                         receipt.get("schedule_id"), card.get("schedule_id"), stored.get("schedule_id"),
                         (stored.get("schedule_occurrence") or {}).get("schedule_id"),
                         claims.get(tid, {}).get("id")) if name}
                _require(len(names) <= 1, f"conflicting schedules for {tid}")
                sid = next(iter(names), None)
                if sid and tid not in claims:
                    _check_clock(schedules.get(sid, {}), tid, timing.get("due_at") or receipt.get("due_at")
                                 or (meta.get("schedule_trigger") or {}).get("run_at"),
                                 live=not task_result_ended(card))
            except (TypeError, AttributeError, KeyError, OverflowError) as exc:
                raise ValueError(f"unreadable saved result for {tid}") from exc


def _file(path: Path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        confirm_absent(path)
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or getattr(info, "st_reparse_tag", 0):
        raise ValueError("invalid pause store file")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def check_export_owner(txn, intent) -> bool:
    """An unbound legacy mark can be withdrawn, never used to continue a switch.

    The switch rewrites both receipts before freeze. Only the mark committed
    with EXPORTING still identifies the switch. Read it in the caller's transaction.
    """

    row = txn.conn.execute("SELECT value FROM meta WHERE key='export'").fetchone()
    if row is None or not isinstance(row[0], str):
        raise ValueError("missing queue export mark")
    try:
        mark = _object(row[0].encode("utf-8"))
    except ValueError as exc:
        raise ValueError("invalid queue export mark") from exc
    if "queue_intent" not in mark:
        return False
    if (not isinstance(intent, dict) or not intent or mark.get("status") not in ("exporting", "completed")
            or _encoded(mark["queue_intent"]) != _encoded(intent)):
        raise ValueError("unconfirmed pause store authority: queue export does not match this switch")
    return True


def _confirmed_phase(store, txn, cold_intent):
    phase = txn.meta("phase")
    return phase == store.PUBLISHED or (phase == store.EXPORTING and cold_intent is not None
                                        and check_export_owner(txn, cold_intent))


@contextmanager
def _pause_store(root, *, cold_intent=None):
    """Read under the store's lock protocol. Even a read via open_store uses
    mode=rw and can recover a journal or prepare a handoff during boot."""
    lock = getattr(sys.modules.get("supervisor.queue"), "_queue_lock", None)
    if lock is not None and lock._is_owned():
        raise ValueError("queue transfer called under Q")
    store = sys.modules.get("ouroboros.store")
    if store is None:
        raise ValueError("pause store reader unavailable before transfer")
    path = store.store_path(root)
    wal, shm, journal = (path.with_name(path.name + suffix) for suffix in ("-wal", "-shm", "-journal"))
    try:
        identity = _file(path)
        tier = store.header_tier(path, store._APPLICATION_ID) if identity is not None else None
        if tier not in (store.TIER_ENFORCED, store.TIER_NAME):
            raise ValueError("pause store unavailable for a read-only check")
        with ExitStack() as held:
            uri = path.as_uri() + "?mode=ro"
            files = (path, wal, journal)
            if tier == store.TIER_NAME:
                from ouroboros.install_identity import check_store_root

                check_store_root(root, write=False)
                name = path.with_name(store.LOCK_NAME)
                _file(name)  # refuse links before a stale-owner probe
                held.enter_context(store.name_lock(root, store.LOCK_NAME, timeout_sec=0))
                files += (name,)
                uri += "&vfs=" + ("win32-none" if os.name == "nt" else "unix-none")
            before = tuple(map(_file, files))
            if before[0] != identity or tier == store.TIER_NAME and before[-1] is None:
                raise ValueError("pause store changed before transfer check")
            if store.wal_file(path):
                if tier == store.TIER_NAME:
                    raise ValueError("unexpected WAL on a name-locked pause store")
                index = _file(shm)
                if before[1] is None and index is None and before[2] is None:
                    uri += "&immutable=1"  # standalone, quiescent file, rechecked below
                elif before[1] is None or index is None or before[2] is not None:
                    raise ValueError("incomplete pause store journal")
                else:
                    uri += "&readonly_shm=1"
            elif before[1] is not None or _file(shm) is not None:
                raise ValueError("unexpected pause store journal")
            with (closing(store.counted_connect(uri, path, uri=True, timeout=0)) as conn,
                  store.transaction(conn, write=False)):
                conn.row_factory = sqlite3.Row
                txn = store.Txn(conn, root)
                if (conn.execute("PRAGMA application_id").fetchone()[0] != store._APPLICATION_ID[tier]
                        or txn.meta("generation") != store.GENERATION or txn.meta("schema_version") != store.SCHEMA_VERSION
                        or not _confirmed_phase(store, txn, cold_intent)):
                    raise ValueError("unconfirmed pause store authority")
                yield txn
            if before != tuple(map(_file, files)):
                raise ValueError("pause store changed during transfer check")
    except (sqlite3.Error, store.StoreError) as exc:
        raise ValueError("could not read the pause store") from exc


def _point(pause, point, tid, attempt, root_id):
    """Only a stable, identified non-warm point has the same rollback policy in both readers."""
    reason = pause.get("reason")
    sleep = pause.get("sleep")
    if (not isinstance(point, dict) or pause.get("exact_continuation") is not True
            or pause.get("root_task_id") not in (None, "", root_id)
            or {"provisional_hold_id", "provisional_grant", "released_hold"} & pause.keys()
            or type(point.get("task_attempt")) is not int or point["task_attempt"] != attempt
            or type(point.get("pause_generation")) is not int or point["pause_generation"] <= 0
            or not isinstance(point.get("pause_id"), str) or not point["pause_id"].strip()
            or not isinstance(point.get("source_ref"), dict) or not point["source_ref"]
            or point["source_ref"].get("task_id", tid) != tid
            or reason not in ("authority", "budget", "owner", "sleep")
            or (reason == "sleep" and not (isinstance(sleep, dict) and sleep.get("mode") == "cold"
                                           and sleep.get("sleep_id")))
            or (reason != "sleep" and sleep is not None)):
        raise ValueError("target cannot verify this saved pause")
    return machine_json([reason, pause.get("rail"), pause.get("scope"), pause.get("auto_resume"),
                         point["pause_id"], point["pause_generation"], point["source_ref"], sleep])


def _check_task(root, row, record, *, running):
    task, tid = row["task"], row["id"]
    attempt = task.get("_attempt") or row.get("attempt") or 1
    root_id = task.get("root_task_id") or tid
    if (task_result_schema_refusal(record) or record.get("task_id") != tid
            or record.get("status") not in ("requested", "scheduled", "running", "interrupted")
            or not local_payer(root, record)
            or record.get("root_task_id") not in (None, "", root_id)
            or record.get("task_attempt") is not None and (
                type(record["task_attempt"]) is not int or record["task_attempt"] != attempt)):
        raise ValueError("unverified queue task, payer or attempt")
    pause = record.get("budget_pause", {})
    if not isinstance(pause, dict):
        raise ValueError("unreadable pause")
    grant = pause.get("grant", {})
    handoff = task.get("_budget_pause_resume")
    marker = task.get("_budget_pause")
    if (not isinstance(grant, dict) or "released_hold" in grant or handoff is not None
            or marker is not None and {"provisional_hold_id", "provisional_grant"} & marker.keys()):
        raise ValueError("target cannot roll back this Resume")
    wait = record.get("owner_wait")
    if wait is not None and (not isinstance(wait, dict) or (
            wait.get("reason") == "sleep" and wait.get("state") in ("waiting", "retained"))):
        raise ValueError("unconfirmed warm wait")
    if pause or marker is not None and (marker.get("exact_continuation") or marker.get("reason") == "sleep"):
        if (not marker or pause.get("state") != "paused" or "grant" in pause
                or pause.get("resume_generation") or task.get("_owner_wait_resume") is not None
                or _point(marker, marker.get("checkpoint"), tid, attempt, root_id)
                != _point(pause, pause, tid, attempt, root_id)):
            raise ValueError("queue and saved pause disagree")
        return
    if running:
        if record.get("task_attempt") != attempt or record["status"] != "running":
            raise ValueError("unverified running attempt")
    elif (attempt != 1 or task.get("admitted_dispatch") != "none" or record["status"] != "scheduled"
          or record.get("admitted_dispatch", "none") != "none" or record.get("started_at")
          or record.get("task_attempt") is not None or "admitted_dispatch_attempt" in record or record.get("admitted_dispatch_mark")
          or any(task.get(k) is not None for k in ("_owner_wait_resume", "_working_recovery", "_seed_return",
                                                  "_terminalization_retry", "_continuation_prepared"))):
        raise ValueError("cannot prove the queued attempt never started")


def pause_evidence(root: Path, document: dict | None, *, decode, cold_intent=None) -> list:
    """One transaction, addressed by the actual expanded rows. No history scan or queue import.

    The result binds the queue check to the records reviewed, never to a global
    database revision (the switch itself still has to write its receipts).
    """
    if document is None or not (document["pending"] or document["running"]):
        return []
    evidence = []
    with _pause_store(root, cold_intent=cold_intent) as txn:
        occupied = _occupied(txn)
        for lane in ("pending", "running"):
            for row in document[lane]:
                tid = row["id"]
                # Revocation reads the payer, including a metadata-only payer.
                # Never look up the same id here on behalf of another drive.
                if not local_payer(root, row["task"]):
                    raise ValueError("queue pause belongs to another drive")
                facts = txn.row(tid, "status", "root_task_id", "control_valid", "budget_pause_facts", "write_seq")
                body = _body(txn, tid, occupied)
                if not facts or facts[2] != 1 or not isinstance(facts[3], str) or not isinstance(body, str):
                    raise ValueError("incomplete pause evidence for queued task")
                raw = body.encode("utf-8")
                record = decode(raw)
                if (facts[0] != record.get("status") or facts[1] != (row["task"].get("root_task_id") or tid)
                        or machine_json(record.get("budget_pause", {})) != machine_json(decode(facts[3].encode("utf-8")))):
                    raise ValueError("conflicting pause store evidence")
                _check_task(root, row, record, running=lane == "running")
                evidence.append((tid, facts[4], hashlib.sha256(raw).hexdigest()))
    return evidence
