"""One successor per unfinished root. Its nonce identifies the retry (HTTP and mind, Batch4 1A/3A).

Replay checks the full binding even after the work ends. Before effects, owner_continue checks
eligibility, sources and limits and freezes the Project room. A new claim alone takes the deletion
interlock without waiting and rechecks the predecessor in its transaction. One publisher owns both
queue writes and rollback. A stop before the receipt can preserve the first attempt for a retry.
The mind task that claimed it reuses its nonce. Other presses learn the claimed id.

Running or dispatchable members and unsettled or unreadable delegated runs hold this successor
without a timeout. Unlinked records count only as membership_gaps. Resume restores the wait for
running writers. The owner can accept a read-only unknown start, leaving it lookup-only (§6.8).
"""

from __future__ import annotations

import logging
import pathlib
from contextlib import contextmanager
from functools import partial
from typing import Any, Callable, Dict, List, Optional

from ouroboros.owner_continue import WORK_CHAIN_MAX_HOPS as _WORK_CHAIN_MAX_HOPS
from ouroboros.project_naming import CONTINUE_TITLE_PREFIX, work_shown_name as _work_name
from ouroboros.store import StoreBusy, StoreError
from ouroboros.task_store import patch_document
from ouroboros.utils import append_jsonl, utc_now_iso
from ouroboros.work_stop import current_stop, hold_fact, writer_wait
from supervisor.events_budget import HOLD_CONTINUATION_WRITER, hold_result_fields
from supervisor.queue_publication import CONTINUE_PUBLICATIONS as _PUBLISHING, mark_dirty_locked
from supervisor.restart_returns import prepared_stop_policy
from supervisor.tree_census import (  # noqa: F401 -- the census's public names, read through this module too
    CONTINUE_PURPOSE, conflicting_writers, model_handoffs, only_running_writers,
    trees_model_handoffs, writer_facts, writers_unsettled_refusal,
)

log = logging.getLogger(__name__)


def _unconfirmed(successor, error="continuation_unconfirmed"):
    return {"ok": False, "error": error, "successor_task_id": successor, "unconfirmed": True}


def _claimed_binding(row, predecessor, nonce=None, successor=None):
    """One proof for preparation, publication and the processing control that follows the link."""
    from ouroboros.owner_continue import VERB, continued_by_binding

    claim = row.get("continued_by") or {}
    binding = continued_by_binding(row)
    if (binding.get("verb") != VERB or binding.get("predecessor_task_id") != predecessor
            or binding.get("action_nonce") != claim.get("action_nonce")
            or claim.get("state") not in {"bound", "admitted"}
            or nonce is not None and binding.get("action_nonce") != nonce
            or successor is not None and binding.get("successor_task_id") != successor):
        raise ContinueRefusal("continuation_identity_conflict")
    return binding


def _verified_receipt(admission, binding):
    from ouroboros.owner_continue import binding_sha

    if (not isinstance(admission, dict) or not binding or admission.get("binding") != binding
            or admission.get("binding_sha256") != binding_sha(admission["binding"])):
        raise ContinueRefusal(detail="unverified Continue admission")
    return admission


_DISPATCH_EVIDENCE = {"started_at", "execution_owner", "_execution_owner", "admitted_dispatch_attempt",
                      "admitted_dispatch_mark"}
_OTHER_ADMISSION = {"api_admission", "host_admission", "promotion_admission", "schedule_admission",
                    "delegation_admission", "admission_outcome", "_admission_refusal_token"}
PREPARED_STOP_FIELDS = ("reason", "held_at", "release")


def stopped_seed(row, hold):
    """Keep the queue's billing group and route. Older readers take 'admission' as a receipt."""
    from ouroboros.route_rules import APPROVAL_KEY
    from supervisor.restart_retention import never_started

    metadata = row.get("metadata")
    link = metadata.get("continuation") if isinstance(metadata, dict) else None
    hint = link.get("admission") if isinstance(link, dict) else None
    marker = row.get("_continuation_prepared")
    digest = marker.get("binding_sha256") if isinstance(marker, dict) else marker
    if (not digest or not isinstance(hint, dict) or hint.get("binding_sha256") != digest
            or not never_started(row) or row.get("parent_task_id") or row.keys() & _DISPATCH_EVIDENCE
            or row.keys() & _OTHER_ADMISSION or row.keys() & {"continuation_admission", "continued_by"}):
        return {}
    # Without the group, task_billing_fields would read the shortened continuation below as its binding.
    keys = ("lead", APPROVAL_KEY, "model_role", "processing", "billing_group")
    kept = {key: metadata[key] for key in keys if key in metadata}
    proof = {"binding": hint.get("binding"), "binding_sha256": digest, **{k: hold[k] for k in PREPARED_STOP_FIELDS}}
    kept["continuation"] = {"predecessor_task_id": link.get("predecessor_task_id"), "prepared_stop": proof}
    return {"metadata": kept, "root_task_id": row.get("root_task_id"), "task_attempt": row.get("_attempt"),
            "_admission_owner_token": row.get("_admission_owner_token"), "admitted_dispatch": row["admitted_dispatch"]}


def _hint(row, binding, *, seed=False):
    """The queue and each first card independently prove the same unissued first attempt."""
    from supervisor.restart_retention import never_started

    metadata = row.get("metadata")
    link = metadata.get("continuation") if isinstance(metadata, dict) else None
    # Resume and the writer census address the outer link.
    if (not isinstance(link, dict) or row.keys() & _OTHER_ADMISSION
            or link.get("predecessor_task_id") != binding["predecessor_task_id"]):
        raise ContinueRefusal("continuation_identity_conflict")
    stopped = seed and "prepared_stop" in link
    hint = _verified_receipt(link.get("prepared_stop" if stopped else "admission"), binding)
    if stopped:
        stop = row.get("resource_limit")  # card_stop checks the whole record
        if ("admission" in link or not isinstance(stop, dict)
                or any(not hint.get(k) or hint[k] != stop.get(k) for k in PREPARED_STOP_FIELDS)):
            raise ContinueRefusal("continuation_identity_conflict")
    marker = row.get("_continuation_prepared")
    if not marker and not seed:
        return hint  # an already admitted work recovering its missing receipt
    task_id = row.get("task_id" if seed else "id")
    attempt = row.get("task_attempt" if seed else "_attempt")
    digest = marker.get("binding_sha256") if isinstance(marker, dict) else marker
    fresh = row.get("status") == "scheduled" if seed else never_started(row) and digest == hint["binding_sha256"]
    if (task_id != binding["successor_task_id"] or row.get("root_task_id") != task_id or row.get("parent_task_id")
            or type(attempt) is not int or attempt != 1 or row.keys() & _DISPATCH_EVIDENCE
            or not binding.get("admission_token") or row.get("_admission_owner_token") != binding["admission_token"]
            or not fresh or row.get("admitted_dispatch") != "none"
            or row.keys() & {"continuation_admission", "continued_by"}):
        raise ContinueRefusal("continuation_identity_conflict")
    return hint


def card_stop(child, successor, *, prepared=None):
    """Before moving a stop between the card and queue, verify both copies of the unissued attempt."""
    if prepared is not None:
        hint = _hint(prepared, prepared["metadata"]["continuation"]["admission"]["binding"])
        _hint(child, hint["binding"], seed=True)
    hold = child.get("resource_limit")
    policy = prepared_stop_policy(hold, successor, projected=True)
    if (not policy or child.get("reason_code") != policy["ui_code"] or child.get("task_id") != successor
            or child.get("status") != "scheduled" or hold.get("status") != "budget_hold"
            or hold.get("auto_resume") is not False or hold.get("exact_continuation") is not False
            or hold.get("resume_policy") != "explicit_selection_same_seam"):
        raise ContinueRefusal("continuation_identity_conflict")
    return {k: v for k, v in hold.items() if k not in {"status", "auto_resume", "exact_continuation", "resume_policy"}}


def _prepared_card(child, binding, snapshot=None, latch=None) -> bool:
    """Only a verified first card from a control or stop can stand alone and returns True."""
    from ouroboros.owner_pause import fence_closed
    from ouroboros.task_results import _INITIAL_CARD_FIELDS

    if not child:
        return False
    successor = binding["successor_task_id"]
    # Opening and dispatch require their own proof. Notices and refused Resumes carry no such identity.
    seed = bool((child.keys() - {"metadata"}) & {
        *_INITIAL_CARD_FIELDS, *_DISPATCH_EVIDENCE, "root_task_id", "description", "task_attempt", "_attempt",
        "admitted_dispatch", "_admission_owner_token", *_OTHER_ADMISSION, "continuation_admission", "continued_by"})
    if seed:
        _hint(child, binding, seed=True)
    _check_choices(child, successor, seed)
    owner = child.get("owner_pause")
    if "owner_pause" in child and (not isinstance(owner, dict) or not fence_closed(owner)
                                  or owner.get("root_task_id") != successor or not owner.get("fence_id")):
        raise ContinueRefusal("continuation_identity_conflict")
    if owner and latch and (latch.get("cause") != "owner_pause" or latch.get("status") != "paused"
                            or latch.get("root_task_id") != successor or latch.get("fence_id") != owner["fence_id"]):
        raise ContinueRefusal("continuation_identity_conflict")
    stop = card_stop(child, successor) if not seed or "resource_limit" in child else None
    if stop and snapshot is not None:
        # Pause can replace an ordinary hold. A verified queue Panic can outlive a failed card write.
        held = snapshot.get("_budget_pause_hold")
        replaced = stop["release"] == "resume" and (
            (owner and latch and not held) or (seed and prepared_stop_policy(held, successor).get("cause") == "panic"))
        if not snapshot.get("_continuation_prepared") or not (held == stop or replaced):
            raise ContinueRefusal("continuation_identity_conflict")
    return seed


def _check_choices(child, successor, seed):
    # Only a seed can already carry a lead with a media-only change and no model choice id.
    metadata = child.get("metadata", {})
    choices = set()
    for key, field in (("owner_processing", "processing"), ("owner_model", "lead")):
        if key in child and not (seed and key == "owner_model"):
            control = child[key]
            if not isinstance(control, dict) or not isinstance(control.get("receipts"), dict):
                raise ContinueRefusal("continuation_identity_conflict")
            request = control.get("request_id")
            receipt = control["receipts"].get(request) if isinstance(request, str) and request else None
            if (not isinstance(receipt, dict) or receipt.get("ok") is not True
                    or receipt.get("task_id") != successor or receipt.get("applied") != "at_start"):
                raise ContinueRefusal("continuation_identity_conflict")
            choices.add(field)
    if not seed and (not isinstance(metadata, dict) or metadata.keys() != choices
                     or not all(isinstance(value, dict) and value for value in metadata.values())):
        raise ContinueRefusal("continuation_identity_conflict")


def unqueued_successor(q, predecessor):
    """Under the predecessor's claim lock, before the write. Older retries can use a prepared
    queue row without ever reading the predecessor's tier. Check both copies, even after withdrawal."""
    from supervisor.queue_snapshot import saved_queue_undecided

    claim = _stored_result(q.DRIVE_ROOT, predecessor).get("continued_by")
    if not isinstance(claim, dict) or claim.get("state") != "bound":
        return None
    successor = claim.get("successor_task_id")
    if not isinstance(successor, str):
        return None
    with q._queue_lock:
        if saved_queue_undecided() or _PUBLISHING.get(successor) or _live_row(q, successor) is not None:
            return None
    return successor if _publication_unconfirmed(q.DRIVE_ROOT, {successor: {}}, require_absent=True) is False else None


def processing_successor(txn, predecessor: str, row: dict, choice: dict, unqueued: str | None) -> dict | None:
    """Inside the predecessor's write and claim lock. Correct a surviving seed in the same transaction."""
    from ouroboros.obligations import pending_drive_rule
    from ouroboros.owner_continue import continuation_eligibility
    from ouroboros.task_results import require_writable_task_result_schema

    if "continued_by" not in row:
        verdict = continuation_eligibility(row, predecessor)
        if not verdict["eligible"]:
            raise ContinueRefusal(verdict["refusal"])
        return None
    claim = row["continued_by"]
    binding = _claimed_binding(row, predecessor)
    successor = binding["successor_task_id"]
    child = txn.load(successor) or {}
    if _durable_admission(row, child, predecessor):
        return _checked_root(child, successor)
    # A legacy stop alone identifies no seed. Conflicting evidence refuses just as in replay.
    if (child and not _prepared_card(child, binding)) or claim["state"] != "bound" or successor != unqueued:
        raise ContinueRefusal("continuation_unconfirmed")
    if child and "owner_processing" not in child:
        require_writable_task_result_schema(child)
        updated = {**child, "metadata": {**child["metadata"], "processing": choice}}
        txn.store_task(updated, current=child, pending_drive=pending_drive_rule(txn, child, updated))
    return None


@contextmanager
def _receipt_source(q, predecessor):
    """Refresh after preparation, outside Q. A restore either lands here or sees the successor's receipt."""
    from ouroboros.owner_keep import claim_lock

    with claim_lock(q.DRIVE_ROOT, predecessor) as locked:
        try:
            prior = _stored_result(q.DRIVE_ROOT, predecessor) if locked else None
        except (OSError, ValueError, StoreError):
            prior = None
        yield prior


def _inherited_tier(prior):
    """A legacy root without a tier passes Default. Never ask the room again."""
    from ouroboros.route_choice import DEFAULT_PROCESSING, PROCESSING_KEY, processing_snapshot

    return processing_snapshot((prior.get("metadata") or {}).get(PROCESSING_KEY)) or dict(DEFAULT_PROCESSING)


def _inherit_processing(q, prior, admission, row, snapshot):
    """Last word at the successor's first write, including over a control's older pre-start seed."""
    choice = _inherited_tier(prior)

    def apply(txn, current, document):
        # preserve_carrier can keep a different primary, even when the caller supplied the right one.
        if document.get("continuation_admission") != admission or document.keys() & _OTHER_ADMISSION:
            raise ContinueRefusal("continuation_identity_conflict")
        if row is not None and (document["status"] == "scheduled" or snapshot.get("_continuation_prepared")):
            if not q._queue_lock.acquire(False):  # never wait on Q inside a store transaction
                raise _ReceiptQueueBusy("continuation_unconfirmed")
            try:
                if (not any(item is row for item in q.PENDING)
                        or row.get("_continuation_prepared") != snapshot.get("_continuation_prepared")
                        or (held := hold_fact(row)) != hold_fact(snapshot)):
                    raise ContinueRefusal("continuation_unconfirmed")
                live = dict(row)
                latch = q.BUDGET_ROOT_FENCES.get(row["id"])
            finally:
                q._queue_lock.release()
            if live.get("_continuation_prepared"):
                _hint(live, admission["binding"])
            _prepared_card(current, admission["binding"], live, latch)
            if live.get("_continuation_prepared") and (policy := prepared_stop_policy(held, live["id"])):
                document.update(hold_result_fields(held, policy["ui_code"]))
        if "owner_processing" not in current and document["status"] == "scheduled":
            document["metadata"] = {**document["metadata"], "processing": choice}
        return document
    return apply


def _stage_release(row, stored):
    """Under Q, all captures now show the release. Live readers keep the marker until publication succeeds."""
    # A crash can leave an older snapshot. A successor control may have committed since the off-Q receipt.
    live, saved = row.get("owner_processing") or {}, stored.get("owner_processing") or {}
    if len(live.get("receipts") or {}) <= len(saved.get("receipts") or {}):
        if saved:
            row["owner_processing"] = saved
        if "processing" in (stored.get("metadata") or {}):
            row["metadata"] = {**row["metadata"], "processing": stored["metadata"]["processing"]}
    _PUBLISHING[row["id"]] = row


def _admission_with_closure(admission: dict, prepared: Any) -> dict:
    """Carry the enqueue observation in the exact receipt before releasing the queue marker."""
    if isinstance(prepared, dict) and prepared.get("binding_sha256") == admission["binding_sha256"]:
        closure = prepared.get("closure")
        if (isinstance(closure, (list, tuple)) and len(closure) == 2
                and closure[0] == admission["binding"].get("project_id") and isinstance(closure[1], (list, tuple))):
            return {**admission, "project_closure": [closure[0], list(closure[1])]}
    return admission


def _publish(q, reason):
    try:
        return q.publish_queue_snapshot(reason=reason) is True
    except (OSError, ValueError, RuntimeError, StoreError):
        log.warning("Continue queue publication failed (%s)", reason, exc_info=True)
        return False


def _publish_prepared(q: Any, row: dict, prepared: Any, stored: dict, admission: dict, *, reason: str) -> bool:
    """Never re-arm a markerless replay. Its earlier publication may already have allowed a launch."""
    if not _publish(q, reason):
        return False
    if prepared:
        with q._queue_lock:
            if not any(item is row for item in q.PENDING) or row.get("_continuation_prepared") is not prepared:
                raise ContinueRefusal("continuation_unconfirmed")
            del row["_continuation_prepared"]
            mark_dirty_locked(reason)
    if stored.get("status") == "scheduled" and stored.get("continuation_admission") == admission:
        from ouroboros.task_results import reopen_admitted_project

        # A saved marker may predate receipt carriage; a digest alone supplies no closure.
        binding = admission["binding"]
        closure = _admission_with_closure(admission, prepared).get("project_closure")
        if (isinstance(closure, (list, tuple)) and len(closure) == 2
                and closure[0] == binding.get("project_id") == stored.get("project_id")
                and isinstance(closure[1], (list, tuple))):
            reopen_admitted_project(q.DRIVE_ROOT, closure[0], binding["successor_task_id"],
                                    ((closure[0], tuple(closure[1])),))
    return True


def _live_row(q, successor):
    """With Q held."""
    return next((row for row in q.PENDING if row.get("id") == successor),
                (q.RUNNING.get(successor) or {}).get("task"))


def _replay(q: Any, predecessor: str, nonce: str, successor: str, *, enqueued=None) -> Optional[Dict[str, Any]]:
    """None permits preparation. The publisher hands over its exact row after the first barrier.
    Recovery requires an owned queue. The claim lock orders corrections against the receipt.
    Q guards only the row and marker."""
    from ouroboros.owner_continue import carried_execution_fields, mark_claim_admitted
    from ouroboros.owner_pause import fence_closed
    from ouroboros.task_results import write_task_result
    from supervisor.owner_pause_control import complete_owner_pause_latch
    from supervisor.queue_snapshot import saved_queue_undecided, saved_queue_unowned

    try:
        # An empty replay for another nonce must leave the publisher's claim lock free.
        # On the first write, the transaction itself checks any card a control just seeded.
        stored = {} if enqueued is not None else _stored_result(q.DRIVE_ROOT, successor)
        with q._queue_lock:
            row = _live_row(q, successor)
            snapshot = dict(row or {})
            latch = q.BUDGET_ROOT_FENCES.get(successor)
        marker = snapshot.get("_continuation_prepared")
        if enqueued is not None and (row is not enqueued or not marker):
            return _unconfirmed(successor)  # Stop took the row
        if not stored and row is None:
            return None
        with _receipt_source(q, predecessor) as prior:
            if prior is None:
                return _unconfirmed(successor, "continuation_custody_busy")
            binding = _claimed_binding(prior, predecessor, nonce, successor)
            admission = _durable_admission(prior, _checked_root(stored, successor), predecessor)
            hint = _hint(snapshot, binding) if marker else None
            recovered = admission is None
            bound = prior["continued_by"]["state"] == "bound"
            awaiting_release = bound and stored.get("status") == "scheduled"
            if awaiting_release and row is None:
                if recovered and _prepared_card(stored, binding):
                    if not saved_queue_undecided() and not saved_queue_unowned(receipts=True):
                        return None
                return _unconfirmed(successor)
            if bound and row is not None and (saved_queue_undecided() or recovered and not marker):
                return _unconfirmed(successor)
            if marker and admission and (stored.get("status") != "scheduled" or stored.keys() & _DISPATCH_EVIDENCE
                                         or stored.get("admitted_dispatch", "none") != "none"):
                return _unconfirmed(successor)  # a stale preparation cannot authorize a second dispatch
            if recovered:
                admission = _admission_with_closure(hint or _hint(snapshot or stored, binding), marker)
                # Pause can own the row even if neither its snapshot nor our first barrier landed.
                # A retry must first secure the prepared row before writing a receipt for it.
                if marker and enqueued is None:
                    _prepared_card(stored, binding, snapshot, latch)
                    if not _publish(q, "owner_continue_admitted"):
                        return _unconfirmed(successor, "queue_snapshot_persist_failed")
                fields = {k: v for k, v in snapshot.items() if k in _SUCCESSOR_ROW_KEYS and v}
                if marker:
                    fields.update({k: snapshot[k] for k in ("title", "suggested_name") if k in snapshot and k not in stored})
                    if "result" not in stored:
                        fields["result"] = ("Continue accepted; held until the previous attempt's own work is settled."
                                            if writer_wait(snapshot) else "Continue accepted and durably scheduled.")
                    if writer_wait(snapshot):
                        fields.update(hold_result_fields(snapshot["_budget_pause_hold"], HOLD_CONTINUATION_WRITER))
                receipt = dict(_admitted_closure=(), continuation_admission=admission,
                               _last_word=_inherit_processing(q, prior, admission, row, snapshot),
                               metadata=(snapshot or stored).get("metadata"),
                               root_task_id=successor, chat_id=binding.get("chat_id"),
                               project_id=binding.get("project_id") or "", **fields, **carried_execution_fields(binding))
                try:
                    stored = write_task_result(q.DRIVE_ROOT, successor, stored.get("status") or "scheduled", **receipt)
                except _ReceiptQueueBusy:
                    # No write reached the store. Let the holder finish outside the transaction,
                    # then recheck the card, marker and stop in a fresh transaction once.
                    with q._queue_lock:
                        if _live_row(q, successor) is not row:
                            return _unconfirmed(successor)
                    stored = write_task_result(q.DRIVE_ROOT, successor, stored.get("status") or "scheduled", **receipt)
                if stored.get("continuation_admission") != admission:
                    return _unconfirmed(successor)
            releasing = row is not None and (bool(marker) or awaiting_release)
            if releasing:
                with q._queue_lock:
                    if _live_row(q, successor) is not row or row.get("_continuation_prepared") is not marker:
                        return _unconfirmed(successor)
                    # Only the card may have survived. Resume needs its exact Pause in the queue too.
                    if marker and fence_closed(owner := stored.get("owner_pause")):
                        if owner.get("root_task_id") != successor or not owner.get("fence_id"):
                            return _unconfirmed(successor)
                        complete_owner_pause_latch(successor, owner)
                    if marker:
                        _stage_release(row, stored)
        reason = "owner_continue_committed" if enqueued is not None else "owner_continue_binding_recovered"
        if releasing and not _publish_prepared(q, row, marker, stored, admission, reason=reason):
            return _unconfirmed(successor, "queue_snapshot_persist_failed")
        if bound:
            try:
                mark_claim_admitted(q.DRIVE_ROOT, predecessor, nonce)
            except (OSError, StoreError):
                # A failed acknowledgement can follow the commit. Only that exact transition counts.
                now = _stored_result(q.DRIVE_ROOT, predecessor)
                if (_claimed_binding(now, predecessor, nonce, successor) != binding
                        or now["continued_by"]["state"] != "admitted"):
                    raise
        status = str(stored.get("status") or "scheduled")
        with q._queue_lock:  # A receipt remembers the original wait. Only the queue knows what holds it now.
            row = None if saved_queue_undecided() else _live_row(q, successor)
            hold = (current_stop(row, {"owner": stored.get("owner_pause"), "budget": q.BUDGET_ROOT_FENCES})
                    or hold_fact(row)) if row is not None else None
        observed = {"held": bool(hold)} if row is not None or status != "scheduled" else {}
        blockers = list(hold.get("blockers") or []) if hold else []
        if bound:  # announce the transition, including a recovered publication, never a settled replay
            append_jsonl(q.DRIVE_ROOT / "logs" / "events.jsonl",
                         {"ts": utc_now_iso(), "type": "owner_continue_admitted", "task_id": successor,
                          "predecessor_task_id": predecessor, "cause": binding.get("cause"), **observed,
                          "blockers": blockers, "owner_visible": True, "toast_once": f"{successor}:continue-admitted"})
        return {"ok": True, "replay": enqueued is None, "task_id": successor,
                **({"recovered": recovered} if enqueued is None else {}),
                "successor_task_id": successor, "predecessor_task_id": predecessor,
                "status": status, **observed,
                **({"blockers": blockers} if hold and "blockers" in hold else {}),
                **({"membership_gaps": admission["membership_gaps"]} if admission.get("membership_gaps") else {})}
    except ContinueRefusal as exc:
        if getattr(exc, "reason", "") == "continuation_unconfirmed":
            return _unconfirmed(successor)
        return {"ok": False, "error": "continuation_identity_conflict", "successor_task_id": successor}
    except Exception as exc:
        return {**_unconfirmed(successor, "continuation_publication_unconfirmed"), "detail": str(exc)[:200]}


def action_writers(q: Any, predecessor: str, *, drive_root: Any = None, owner_pause_fence_id: str = "",
                   purpose: str = "", gaps: Optional[List[Dict[str, str]]] = None) -> List[Dict[str, Any]]:
    """For this tree only, retire proven ended owners and apply named choices over unknown calls
    before the passive census shared with GET (#1554). Only Continue and its held selection
    use CONTINUE_PURPOSE. Pause and Resume keep the default census and all readers report gaps."""
    from ouroboros.control_actor import accepted_unknown
    from ouroboros.local_custody_repair import repair_ended_local_custody

    root = pathlib.Path(drive_root or q.DRIVE_ROOT)
    events = pathlib.Path(q.DRIVE_ROOT) / "logs" / "events.jsonl"
    members = None
    try:
        facts = writer_facts(root, predecessor)
        if facts.census_error:
            raise ValueError(facts.census_error)
        members = set(facts.rows) | {predecessor}
        repaired = repair_ended_local_custody(root, members, root_task_id=predecessor)
        if repaired:
            q.append_jsonl(events, {"type": "local_custody_retired", "root_task_id": predecessor, "retired": repaired})
    except Exception:
        log.warning("Ended local custody of %s was not repaired; it stays held", predecessor, exc_info=True)
    # A Resume applies the decision at its grant edge, after checking the selected member.
    from ouroboros.delegate_resume import deciding_resume
    decision = accepted_unknown() if purpose == CONTINUE_PURPOSE or not deciding_resume() else {}
    local_ids = [key for key in decision.get("ids", ()) if not key.startswith("delegate_start:")]
    if local_ids and members:
        accept_local_choice(q, root, predecessor, members, local_ids, decision)
    return conflicting_writers(q, predecessor, drive_root=drive_root, owner_pause_fence_id=owner_pause_fence_id,
                               purpose=purpose, gaps=gaps)


def accept_local_choice(q, root, tree, members, ids, decision):
    from ouroboros.control_actor import control_actor
    from ouroboros.local_custody_repair import accept_unknown_custody
    from ouroboros.utils import utc_now_iso

    by = {"actor": "owner", "text": decision.get("text", ""), "at": utc_now_iso(), **control_actor()}
    try:
        outcome = accept_unknown_custody(root, members, ids, root_task_id=tree, by=by)
    except Exception:
        log.warning("The named decision on %s was not recorded", tree, exc_info=True)
        return []
    if outcome["accepted"] or outcome["refused"]:
        q.append_jsonl(pathlib.Path(q.DRIVE_ROOT) / "logs" / "events.jsonl", {
            "type": "local_custody_unknown_accepted", "root_task_id": tree, "by": by, **outcome})
    return outcome["accepted"]


class ContinueRefusal(ValueError):
    """A Continue family cannot name or join a room; a public reason is optional.

    ``revision_covered`` is True for a decision from task records, False for a readable pending queue publication
    (its disk certificate can move without an in-memory queue revision), and None when the snapshot read failed.
    """

    def __init__(self, reason: str = "", *, detail: str = "", revision_covered: bool | None = True):
        super().__init__(detail or reason)
        if reason:
            self.reason = reason
        self.revision_covered = revision_covered


class _ReceiptQueueBusy(ContinueRefusal):
    """Only the nonblocking queue probe refused the receipt before its first write."""


def _live_predecessor_hint(task_id: str) -> str:
    """The predecessor ``task_id``'s live queue row names, "" when none; Q's memory only, for a row with no result yet."""
    try:
        import supervisor.queue as queue_mod

        with queue_mod._queue_lock:
            for row in [*queue_mod.PENDING, (queue_mod.RUNNING.get(task_id) or {}).get("task")]:
                if isinstance(row, dict) and str(row.get("id") or "") == task_id:
                    meta = (row.get("metadata") or {}).get("continuation")
                    return str((meta or {}).get("predecessor_task_id") or "") if isinstance(meta, dict) else ""
    except Exception:
        log.debug("Live Continue facts unavailable for %s", task_id, exc_info=True)
    return ""


def _publication_unconfirmed(drive_root: Any, members: dict, *, require_absent=False) -> bool | None:
    """One snapshot read off Q; None means the read failed, not that a readable publication is pending."""
    from ouroboros.queue_observation import load_queue_document, queue_stamp
    from supervisor import queue as q

    document = load_queue_document(drive_root)
    if document.get("_snapshot_invalid"):
        return None
    for lane in ("pending", "running"):
        for member in document.get(lane) or ():
            if not isinstance(member, dict) or not isinstance(task := member.get("task"), dict):
                continue
            tid = str(task.get("id") or member.get("id") or "")
            if tid not in members:
                continue
            if require_absent or task.get("_continuation_prepared"):
                return True
            admission = members[tid].get("continuation_admission") or {}
            if not admission:
                continue
            predecessor = admission["binding"]["predecessor_task_id"]
            if (members.get(predecessor, {}).get("continued_by") or {}).get("state") != "bound":
                continue
            if not queue_stamp(document):
                return True
            # A simultaneous save (e.g. Pause) can already show the proposed release.
            if q.owns_live_queue(drive_root):
                with q._queue_lock:
                    if (_live_row(q, tid) or {}).get("_continuation_prepared"):
                        return True
    return False


def _stored_result(drive_root: Any, task_id: str) -> Dict[str, Any]:
    from ouroboros.task_results import load_task_result

    return load_task_result(drive_root, task_id, strict=True) or {}


def _checked_root(row: Dict[str, Any], task_id: str) -> Dict[str, Any]:
    """A root episode's stored result, ``{}`` when it has none; a row of another task or of a child proves no lineage."""
    if row and (row.get("task_id") != task_id or row.get("parent_task_id")):
        raise ContinueRefusal(detail="unverified Continue root")
    return row


def _root_result(drive_root: Any, task_id: str, *, classify_invalid_id: bool = False) -> Dict[str, Any]:
    if classify_invalid_id:
        from ouroboros.task_results import validate_task_id

        try:
            validate_task_id(task_id)
        except ValueError as exc:  # Syntax alone is a settled refusal, independent of the store's readiness.
            raise ContinueRefusal(detail="unsupported Continue task id") from exc
    return _checked_root(_stored_result(drive_root, task_id), task_id)


def _delegated_child_episode(row: Dict[str, Any], task_id: str) -> bool:
    """This task's own row is a delegated child's: it continues no root, so its account is itself alone. A child row
    that names a continuation is not this case and still has to prove itself as a root."""
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    return (bool(row.get("parent_task_id")) and row.get("task_id") == task_id
            and not row.get("continuation_admission") and not metadata.get("continuation"))


def _durable_admission(parent: Dict[str, Any], child: Dict[str, Any], predecessor: str) -> Optional[Dict[str, Any]]:
    """The child's recorded admission when it matches the parent's claim; None while it records none."""
    from ouroboros.owner_continue import continued_by_binding

    if "continuation_admission" not in child:
        return None
    binding = continued_by_binding(parent)
    if binding.get("predecessor_task_id") != predecessor or child.keys() & _OTHER_ADMISSION:
        raise ContinueRefusal(detail="unverified Continue admission")
    return _verified_receipt(child["continuation_admission"], binding)


def continuation_ancestry(drive_root: Any, task_id: str, gaps: Optional[list] = None, *, on_read_error=None) -> tuple[str, ...]:
    """``task_id`` and the roots it continues, nearest first: what an account that follows a Continue chain reads.

    Backward only, to the origin: one stored result an episode, never a look at any other root, no family bound
    (a cycle ends it). An episode's admission receipt (its own, else the one kept under its ``metadata``) names the
    predecessor and must match that predecessor's hash-bound ``continued_by`` claim (``_durable_admission``, the
    proof ``verified_work_episodes`` rests on); an older episode with no receipt is joined only by a claim that
    names it and is marked admitted, never by one merely prepared. A hop that cannot be proved (an unreadable
    result, a claim naming another task, a mismatched receipt) ends the walk at the last proved episode; ``gaps``,
    when given, receives that episode when a read or check failed there (the lineage behind it is then unproven,
    not absent). The walk's answer is the same either way. A delegated child's own row ends the walk at the child
    with no gap: it continues nothing, which is the true answer, not an unread lineage.
    """
    from ouroboros.owner_continue import continued_by_binding

    chain = [str(task_id or "")]
    try:
        row = _stored_result(drive_root, chain[0])
        if _delegated_child_episode(row, chain[0]):
            return tuple(chain)
        row = _checked_root(row, chain[0])
        while True:
            hint = (row.get("metadata") or {}).get("continuation") if isinstance(row.get("metadata"), dict) else None
            hint = hint if isinstance(hint, dict) else {}
            receipt = row.get("continuation_admission") or hint.get("admission")
            named = receipt.get("binding") if isinstance(receipt, dict) else hint
            predecessor = named.get("predecessor_task_id") if isinstance(named, dict) else None
            if not isinstance(predecessor, str) or not predecessor or predecessor in chain:
                break
            parent = _root_result(drive_root, predecessor)
            claim = continued_by_binding(parent)
            if claim.get("successor_task_id") != chain[-1] or claim.get("predecessor_task_id", predecessor) != predecessor:
                break
            if (_durable_admission(parent, {"continuation_admission": receipt}, predecessor) is None if receipt
                    else (parent.get("continued_by") or {}).get("state") != "admitted"):
                break
            chain.append(predecessor)
            row = parent
    except Exception as exc:
        if on_read_error is not None:
            on_read_error(exc)
        log.debug("Continue ancestry of %s ends at %s", task_id, chain[-1], exc_info=True)
        if gaps is not None:
            gaps.append(chain[-1])
    return tuple(chain)


def verified_work_episodes(
    drive_root: Any, task_id: str, *, strict: bool = False, observed_origin: str = "",
    recover_tapped: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
) -> tuple[str, ...]:
    """This episode and its verified Continue family, first root first, for placement (not a display guess).

    A member is proved by its own durable ``continuation_admission`` matching its predecessor's hash-bound claim,
    confirmed by the published queue snapshot (``_publication_unconfirmed``); a bound claim alone may lag the
    publication. ``ContinueRefusal`` distinguishes unproven lineage, a family past the integrity bound and
    pending admission from failed reads. Strict display reads propagate failures at valid addresses (even hints);
    the conversion command keeps its existing treatment of that hint. A caller's
    ``metadata`` only says where to look; the claim decides: an API root names a predecessor only by its caller's words,
    so it stays an origin unless that predecessor's own claim names it. Still unproven, and left an origin: an API
    Continue whose receipt and whose predecessor's claim are both unreadable.

    On a duplicate read's I/O failure, strict display may recover the tapped root's already observed canonical
    document at its snapshot revision. The other records, publication and the claimed origin still need proof.
    """
    from ouroboros.owner_continue import continued_by_binding

    read, durable = partial(_root_result, drive_root, classify_invalid_id=strict), _durable_admission
    recovered = False
    try:
        tapped = read(task_id)
    except (OSError, StoreBusy):
        if not (strict and observed_origin and recover_tapped and (tapped := recover_tapped(task_id))):
            raise
        tapped = _checked_root(tapped, task_id)
        recovered = True
    rows = {task_id: tapped}
    first, last = task_id, task_id
    while "continuation_admission" in rows[first]:
        admission = rows[first]["continuation_admission"]
        binding = admission.get("binding") if isinstance(admission, dict) else None
        predecessor = binding.get("predecessor_task_id") if isinstance(binding, dict) else None
        if not isinstance(predecessor, str) or not predecessor or predecessor in rows:
            raise ContinueRefusal(detail="unverified Continue ancestry")
        if len(rows) >= _WORK_CHAIN_MAX_HOPS:
            raise ContinueRefusal("continuation_family_too_long")
        rows[predecessor] = read(predecessor)
        if durable(rows[predecessor], rows[first], predecessor) is None:
            raise ContinueRefusal(detail="unverified Continue admission")
        first = predecessor
    metadata = rows[first].get("metadata") if isinstance(rows[first].get("metadata"), dict) else {}
    annotation = metadata.get("continuation")
    hint = (str(annotation.get("predecessor_task_id") or "") if isinstance(annotation, dict) else "") or (
        "" if rows[first] else _live_predecessor_hint(first))
    if hint and hint != first and hint not in rows:
        try:
            named = continued_by_binding(read(hint)).get("successor_task_id") == first
        except (ValueError, OSError, StoreError) as exc:
            if strict and not isinstance(exc, ContinueRefusal):
                raise
            named = False  # an unreadable record names nothing
        if named:  # its trusted claim names this episode, whose own receipt is not recorded (yet)
            raise ContinueRefusal("continuation_pending")
    if (annotation and not rows[first].get("api_admission")) or (hint and not rows[first]):
        raise ContinueRefusal(detail="legacy Continue ancestry has no admission proof")
    if recovered and first != observed_origin:
        raise ContinueRefusal(detail="the observed work origin does not match the proven family", revision_covered=None)
    while successor := continued_by_binding(rows[last]).get("successor_task_id"):
        if successor in rows:
            raise ContinueRefusal(detail="unverified Continue successor")
        child = read(successor)
        if durable(rows[last], child, last) is None:
            if (rows[last].get("continued_by") or {}).get("state") == "admitted":
                raise ContinueRefusal(detail="unverified Continue admission")
            break  # claimed, not yet admitted: no member of this work
        if len(rows) >= _WORK_CHAIN_MAX_HOPS:  # only a durable member counts toward the bound
            raise ContinueRefusal("continuation_family_too_long")
        rows[successor], last = child, successor
    if len(rows) > 1 and (unconfirmed := _publication_unconfirmed(drive_root, rows)) is not False:
        raise ContinueRefusal("continuation_pending", revision_covered=False if unconfirmed is True else None)
    # Dict insertion is [clicked, nearest predecessor, ..., first, nearest successor, ...].
    return (first, *(tid for tid in rows if tid != first))


def _work_identity(q: Any, predecessor: str, result: Dict[str, Any]) -> tuple[str, str, Dict[str, Any]]:
    """``(work_id, work_name, first root's record or {})`` of the work a Continue of ``predecessor`` belongs to.

    A stamped episode names its work: the first root's current name, else the
    stamped copy. An older one is walked back over its
    recorded ``predecessor_task_id`` edges to the first root, whose id and card
    name are the work's. As in the work projection's walk over the same edges,
    an edge to a record that cannot be read ends at the last episode read, and a
    cycle (or the integrity bound) at the predecessor itself, so a stamped
    successor and its unstamped episodes resolve to one work. Reads only stored
    results, outside the queue lock.
    """
    from ouroboros.task_results import load_task_result

    current, record, seen = predecessor, result, {predecessor}
    for _hop in range(_WORK_CHAIN_MAX_HOPS):
        metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
        continuation = metadata.get("continuation") if isinstance(metadata.get("continuation"), dict) else {}
        if continuation.get("work_id"):
            work_id = str(continuation["work_id"])
            try:
                origin = (load_task_result(q.DRIVE_ROOT, work_id) if q is not None else None) or {}
            except Exception:
                origin = {}
            return work_id, _work_name(origin) or str(continuation.get("work_name") or "") or _work_name(record), origin
        earlier = str(continuation.get("predecessor_task_id") or "")
        if not earlier:
            return current, _work_name(record), record
        if earlier in seen:
            break
        try:
            earlier_record = load_task_result(q.DRIVE_ROOT, earlier) if q is not None else None
        except Exception:
            earlier_record = None
        if not isinstance(earlier_record, dict) or not earlier_record:
            return current, _work_name(record), {}
        current, record = earlier, earlier_record
        seen.add(earlier)
    return predecessor, _work_name(result), {}


def _recorded_work_limits(result: Dict[str, Any], metadata: Dict[str, Any], contract: Dict[str, Any]) -> Dict[str, Any]:
    """The same work's own limits, grants and acceptance conditions, as its record carries them.

    Each field is read the way the predecessor's registry and acceptance readers bound it: withheld tools from every
    carrier (``task_disabled_tools``), resources with the contract winning per key over the row's own map, the policy,
    the ingress claims, the answer protocol and answer-review requirement, the delegation rights and the budget profile (its cost stop) an API caller
    declared from the contract (canonical over stored) else the row, as ``build_task_contract`` reads them, and its own
    direct handbook answer, false too, from the contract alone. The successor holds them on its stored contract carrier,
    which its admission builds into its own contract (``enqueue_task``) and its scheduled result keeps for a successor
    that never starts; its workspace executor rides where the API door stores it. Nothing is added or widened, and only
    these fields move: the whole contract would also hand on the predecessor's identity (lineage, objective, source).
    """
    from ouroboros.consciousness_authority import task_disabled_tools
    from ouroboros.contracts.task_contract import (
        build_task_contract, normalize_allowed_resources, normalize_answer_protocol, normalize_disabled_tools,
    )

    resources: Dict[str, Any] = {}
    for source in (result, metadata, contract):
        resources.update(normalize_allowed_resources(source.get("allowed_resources")))
    built = build_task_contract(result)  # merges ``contract`` the same way: its policy and claims, read once
    limits = {
        "allowed_resources": resources,
        "resource_policy": built["resource_policy"],
        "disabled_tools": normalize_disabled_tools(sorted(task_disabled_tools({**result, "task_contract": contract}))),
        "acceptance_claims": built["acceptance_claims"],
        "answer_protocol": normalize_answer_protocol(contract.get("answer_protocol") or metadata.get("answer_protocol")
                                                     or result.get("answer_protocol")),
        **{key: value for key, value in built.items()
           if key in {"delegation_budget", "budget_profile", "context_requires_development", "review_answer"}},
    }
    fields = {key: value for key, value in limits.items() if value or value is False}  # a direct handbook "no" moves too
    carried: Dict[str, Any] = {"task_contract": fields} if fields else {}
    executor = metadata.get("executor_ref") or result.get("executor_ref")
    if isinstance(executor, dict) and executor:
        carried["executor_ref"] = dict(executor)
    teardown = str(metadata.get("service_teardown") or "").strip().lower()
    if teardown in {"keep", "stop"}:  # the services' fate at the task's end (``tools/services.task_service_teardown``)
        carried["service_teardown"] = teardown
    return carried


# The successor row's own copy of what its Continue, restore and place read/stop read back (the queue row too).
_SUCCESSOR_ROW_KEYS = ("deadline_at", "reasoning_effort", "workspace_root", "workspace_mode", "delegation_role",
                       "memory_mode", "drive_root", "child_drive_root", "budget_drive_root", "depth")
_GROUP_FIELDS = ("billing_group_id", "billing_group_limit_usd", "billing_group_limit_source",
                 "billing_group_limit_revision")  # the whole-work group a chain keeps (``_billing_group``)
# A recorded root drive mode -> the mode its successor's own drive is prepared with: every root drive
# producer forks unless it recorded "empty"; the API door's project-scoped "shared" runs forked.
_DRIVE_MODES = {"empty": "empty", "forked": "forked", "shared": "forked"}


def _successor_drive_mode(q: Any, predecessor: str, result: Dict[str, Any]) -> str:
    """The mode of the drive the predecessor's own producer prepared; "" when it ran on the canonical drive. Evidence
    is a producer's fact only: the row's recorded child drive at ``prepare_task_drive``'s path for this task (API door,
    promotion, schedule occurrence, this admission), or that producer's record naming this task; a ``task_drives/<id>``
    scratch folder or any other path proves nothing. The mode is the recorded one (``_DRIVE_MODES``), else the record's;
    an unsupported value, or one the record contradicts, refuses as unknown: never invented, never silently canonical."""
    from ouroboros.confined_files import root_spellings
    from ouroboros.headless import prepared_drive_mode, task_state_dir
    from ouroboros.task_custody import recorded_execution_drive

    drive = task_state_dir(q.DRIVE_ROOT, predecessor) / "data"
    state = prepared_drive_mode(drive, predecessor) or ""
    if not (recorded_execution_drive(result, drive, root_spellings(q.DRIVE_ROOT)) or state):
        return ""
    raw = str(result.get("memory_mode") or "").strip().lower()
    mode = _DRIVE_MODES.get(raw, "") if raw else state
    if not mode or (state and state != mode):
        raise ValueError("continuation_drive_mode_unknown")
    return mode


def _successor_drive_fields(q: Any, binding: Dict[str, Any]) -> Dict[str, Any]:
    """The successor's own drive fields, at the one producer's path for its id ({} on the canonical drive)."""
    if not binding.get("memory_mode"):
        return {}
    from ouroboros.headless import task_state_dir

    path = str(task_state_dir(q.DRIVE_ROOT, binding["successor_task_id"]) / "data")
    return {"memory_mode": binding["memory_mode"], "drive_root": path, "child_drive_root": path,
            "budget_drive_root": str(q.DRIVE_ROOT)}


def _prepare_successor_drive(q: Any, successor: str, mode: str, project_id: str) -> None:
    """The successor's OWN drive, prepared once by ``headless.prepare_task_drive`` from the current canonical root,
    never from the predecessor's. A drive its producer's record (written last) names for this successor and mode is
    complete and reused untouched; one naming anything else is a conflict; one without a record never finished and is
    prepared again. A failed preparation admitted nothing, so its partial drive is freed."""
    from ouroboros.headless import prepare_task_drive, prepared_drive_mode, task_state_dir

    state = prepared_drive_mode(task_state_dir(q.DRIVE_ROOT, successor) / "data", successor)
    if state == mode:
        return
    if state is not None:
        raise ValueError("continuation_drive_conflict")
    try:
        prepare_task_drive(q.DRIVE_ROOT, successor, mode, project_id=project_id)
    except Exception as exc:
        _release_unadmitted_drive(q, successor)
        raise ValueError("continuation_drive_unavailable") from exc


@contextmanager
def _reserve_files(q, successor, token):
    """Exclude other ingress during off-Q staging or removal. Enqueue consumes this reservation."""
    with q._queue_lock:
        reserved = (successor not in q.ADMISSION_RESERVATIONS and successor not in q.RUNNING
                    and _live_row(q, successor) is None)
        if reserved:
            q.ADMISSION_RESERVATIONS[successor] = token
    try:
        yield reserved
    finally:
        if reserved:
            q.release_task_admission(successor, token)


def _release_unadmitted_drive(q: Any, successor: str) -> None:
    """Free this successor's drive only after proven refusal or withdrawal."""
    from ouroboros.headless import remove_subagent_task_drive

    try:
        remove_subagent_task_drive(q.DRIVE_ROOT, successor, live=q.task_settlement_liveness,
                                   guard=q.task_settlement_interlock, admission_rollback=True)
    except Exception:
        log.warning("Continue %s: its unadmitted drive stays for the drive prune", successor, exc_info=True)


def _with_document_receipts(q: Any, predecessor: str, inputs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Carry observed document imports (``engine_imports``) from the predecessor's canonical custody marks.

    The successor preserves ready, uncertain and terminal states with their exact key and request; it cannot mint
    over a gap. Release stays with the originating task, whose whole work includes this successor. Unreadable
    marks refuse ``continuation_inputs_unavailable`` before a copy can lose that identity.
    """
    from ouroboros.delegate_documents import DocumentSelectionError, carry_owner_receipts

    try:
        carry_owner_receipts(q.DRIVE_ROOT, predecessor, inputs)
    except DocumentSelectionError as exc:
        raise ValueError("continuation_inputs_unavailable") from exc
    return inputs


def _carry_inputs(q: Any, task: Dict[str, Any], predecessor: str, inputs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Copy the work's declared inputs into the successor's OWN store and declare them on its row as the API door does
    (manifest, ``attachments``, images, a read line each); returns the copy. A failed copy keeps none of its files and,
    having admitted nothing, frees the successor's own drive too (``continuation_inputs_unavailable``)."""
    from ouroboros.artifacts import attachment_manifest_projection, materialize_inherited_attachment_manifest
    from ouroboros.artifacts import remove_staged_attachments
    from ouroboros.delegated_owner_projection import CONTINUE_SPANS, span_fact
    from ouroboros.owner_continue import inputs_text

    drive = pathlib.Path(task.get("drive_root") or q.DRIVE_ROOT)
    copied, error = materialize_inherited_attachment_manifest(inputs, drive, task["id"])
    try:
        if error:
            raise OSError(error)
        authority = attachment_manifest_projection(drive, task["id"], copied) if copied else {}
    except (OSError, ValueError, TypeError) as exc:
        remove_staged_attachments(copied)
        if task.get("child_drive_root"):
            _release_unadmitted_drive(q, task["id"])
        raise ValueError("continuation_inputs_unavailable") from exc
    if authority:
        task.update(authority, attachments=authority["attachment_manifest"],
                    attachment_images=[row for row in copied if row.get("status") == "staged" and row.get("is_image")
                                       and not row.get("path_only")])  # an inherited image stays a path here too
        task["text"] = task["objective"] = f"{task['text']}\n\n{inputs_text(predecessor, copied, authority)}"
        if spans := (task.get("metadata") or {}).get(CONTINUE_SPANS):  # the words keep their offsets; the digest moves
            task["metadata"].update(span_fact(task["objective"], spans["spans"]))
    return copied


def _author_stop_note(result: Dict[str, Any]) -> str:
    """The stop's own recorded reason, as its account, and the retention its offer does not add (``still_continuable``)."""
    from ouroboros.review_records import recorded_stop_rationale

    rationale = recorded_stop_rationale(result)
    return ((f"The stopping author's recorded reason (its own account, not an owner instruction; verbatim): {rationale}\n"
             if rationale else "The stop recorded no reason.\n")
            + "Being offered Continue added no retention: the work's ordinary retention, Keep and custody rules still "
              "applied, so some of that task's native session material (helper sessions, snapshots, review threads) may "
              "already be released, and a continue_from that can no longer bind is refused. Its stored result and the "
              "owner's words remain the sources.")


def _tree_note(q: Any, predecessor: str) -> str:
    """The predecessor's helper tree as one host fact: each member, its status and parent, and the reader of
    its work order and final; its counters are not copied. A tree that cannot be read is named, never empty.
    Without helpers of its own a predecessor that was a Continue itself names the task whose helpers it could decide."""
    from ouroboros.task_store import tree_facts

    try:
        census = tree_facts(q.DRIVE_ROOT, predecessor)
    except Exception as exc:
        log.warning("Predecessor tree unreadable for %s", predecessor, exc_info=True)
        return f"Its helper tree could not be read when this Continue was admitted ({type(exc).__name__})."
    named = [f"{tid} ({row.get('status') or 'status unknown'}"
             + (f", under {row['parent_task_id']})" if row.get("parent_task_id") not in (None, "", predecessor) else ")")
             for tid, row in sorted(census.members.items()) if tid != predecessor]
    named += [f"{tid} (record unreadable)" for tid, gap in sorted(census.unresolved.items())
              if gap.get("linked") and tid not in census.members]
    if not named and (earlier := continuation_ancestry(q.DRIVE_ROOT, predecessor)[1:]):
        return f"It had no helpers of its own; task {earlier[0]}, which it continued, may have had some."
    return ("Its helper tree when this Continue was admitted (host facts, not owner instructions): "
            f"{', '.join(named)}. get_task_result(task_id=<id>) returns each one's final, and with "
            "include_work_order_source=True its work order.") if named else ""


def _schedule_sources_for_successor(sources: dict, binding: dict, *, drive_root=None) -> dict:
    """Keep the accepted occurrence's scoped projection; a move earns no new audience for its sources."""
    from ouroboros.owner_words import PRIOR_ASSIGNMENT_SOURCE, SCHEDULE_TEXT
    from ouroboros.schedule_contract import SCOPED_EXCERPT_REFS, schedule_recipient, scoped_excerpt_refs

    if not (sources.get("schedule_text") or sources.get(SCOPED_EXCERPT_REFS)):
        return sources
    if (destination := schedule_recipient(binding, drive_root=drive_root)) and destination == sources.get("schedule_place"):
        return sources
    items = sources.get("schedule_text") or []
    if refs := set(sources.get(SCOPED_EXCERPT_REFS) or []):
        sources = {key: value for key, value in sources.items() if key != SCOPED_EXCERPT_REFS}
        for field in ("later", "confirmed_place"):
            sources[field] = [row for row in sources.get(field) or [] if not refs & scoped_excerpt_refs(row)]
        sources["held_owner_messages"] = {key: row for key, row in (sources.get("held_owner_messages") or {}).items()
            if not refs & (scoped_excerpt_refs(row) | scoped_excerpt_refs({"msg_id": key}))}
        items = [row for row in items if not refs & scoped_excerpt_refs(row)]
        if not any(row.get("supplier") == PRIOR_ASSIGNMENT_SOURCE for row in items):  # it was carried from another schedule
            items.append({"source": SCHEDULE_TEXT, "schedule_id": (sources.get("schedule") or {}).get("schedule_id"),
                          "field": f"{PRIOR_ASSIGNMENT_SOURCE}:carried", "supplier": PRIOR_ASSIGNMENT_SOURCE})
    retained = "An earlier schedule source is outside this view. Its applicable limits still stand; do not assume permission."
    items = [{**{key: row[key] for key in ("source", "schedule_id", "field", "supplier") if key in row},
              "content": retained} if row.get("supplier") == PRIOR_ASSIGNMENT_SOURCE else row for row in items]
    return {**sources, "schedule_text": items}


def _successor_task(q: Any, predecessor: str, result: Dict[str, Any], binding: Dict[str, Any],
                    verdict: Dict[str, Any], sources: Dict[str, Any], admission: Dict[str, Any]) -> Dict[str, Any]:
    from ouroboros.consciousness_authority import consciousness_origin_metadata
    from ouroboros.dialogue_provenance import presence_binding_authority_metadata, presence_relation_metadata
    from ouroboros.delegated_owner_projection import span_fact
    from ouroboros.owner_continue import AUTHOR_STOP_CAUSE, owner_corpus_rows, recorded_system_checkout, work_order_text
    from ouroboros.owner_held_state import transferred_reply_rows
    from ouroboros.project_naming import work_name_open
    from ouroboros.schedule_contract import SCOPED_EXCERPT_REFS
    from ouroboros.task_pacing import recorded_producer_ceiling

    authority_source: Dict[str, Any] = {}
    try:
        from ouroboros.agent_startup_checks import valid_task_result_authority_source
        from ouroboros.server_routing_context import _task_result_ground_truth

        source = _task_result_ground_truth({**result, "task_id": predecessor}).get("authority_source")
        if valid_task_result_authority_source(source, predecessor):
            authority_source = dict(source)
    except Exception:
        log.debug("Predecessor authority pointer unavailable for %s", predecessor, exc_info=True)
    sources = _schedule_sources_for_successor(sources, binding, drive_root=q.DRIVE_ROOT)
    deadline_at = str(binding.get("deadline_at") or "")
    drive = _successor_drive_fields(q, binding)
    # Every episode carries its work: the first root's id and name. The title is
    # that name under ONE prefix, however long the chain.
    work_id, work_name, origin = _work_identity(q, predecessor, result)
    owner_word_spans = []
    text = work_order_text(predecessor, verdict["cause"], sources, deadline_at=deadline_at,
                           authority_source=authority_source, checkout=recorded_system_checkout(result),
                           successor_task_id=str(binding.get("successor_task_id") or ""),
                           drive_mode=drive.get("memory_mode", ""),
                           stop_note=_author_stop_note(result) if verdict["cause"] == AUTHOR_STOP_CAUSE else "",
                           tree_note=_tree_note(q, predecessor), work_name_open=bool(origin) and work_name_open(origin),
                           owner_word_spans=owner_word_spans)
    work_name = (work_name or _work_name(result)
                 or (_work_name({"title": result.get("objective")}) or predecessor)[:80])
    title = work_name[:80]
    original = sources.get("original") or {}
    origin_ref = original.get("origin_message_ref")
    from ouroboros.settings_scales import EFFORT_SCALE

    # The same work keeps the effort and the model ROLE it was explicitly started on. A
    # root's stored values are only those explicit choices (dispatch stamps children alone;
    # a switch_model is not stored; ``metadata.model_role`` names a slot such as a
    # consciousness wake's, never the route it resolved to), read from the result row its
    # admission wrote even if no worker ever ran. A task on the install default stores
    # neither and so follows the current default.
    effort = str(result.get("reasoning_effort") or "")
    # Admission/replay persist under metadata until a worker publishes the canonical
    # contract. Merge stored carriers per field, canonical winning; don't normalize
    # an absent handbook choice into false before deciding whether to copy it.
    metadata = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
    origin_metadata = {key: dict(metadata[key]) for key in ("origin_message_snapshot", "client_surface")
                       if isinstance(metadata.get(key), dict) and metadata[key]}
    if "origin_message_snapshot" not in origin_metadata and original and original.get("placeholder_text"):
        # The source reader verified the legacy file-only opening. This is display, not owner words.
        origin_metadata["origin_message_snapshot"] = {key: original[key] for key in ("placeholder_text", "attachments")
                                                      if original.get(key)}
    model_role = str(metadata.get("model_role") or "").strip()
    # The same work keeps its primary, a recorded follow included (route_choice),
    # never the room's newer choice.
    from ouroboros.route_choice import LEAD_KEY, MODEL_ROLE_SETTINGS, PROCESSING_KEY, lead_snapshot
    from ouroboros.route_rules import carried as routing_carried

    model_role = model_role if model_role in MODEL_ROLE_SETTINGS else ""
    lead = lead_snapshot(metadata.get(LEAD_KEY))
    stored = metadata.get("task_contract") if isinstance(metadata.get("task_contract"), dict) else {}
    canonical = result.get("task_contract") if isinstance(result.get("task_contract"), dict) else {}
    contract = {**stored, **canonical}
    self_body_docs = contract.get("context_requires_self_body_docs")
    # The recorded resource choice rides with the folder (#1315), so placement keeps an explicit
    # folder or opt-out instead of the destination room's default (``project_placement``).
    intent = metadata.get("resource_intent")
    held = sources.get("held_owner_messages") or {}
    held = {**held, **transferred_reply_rows(held, predecessor, binding["successor_task_id"], q.DRIVE_ROOT)}
    task: Dict[str, Any] = {
        **({"reasoning_effort": effort} if effort in EFFORT_SCALE else {}),
        **({"context_requires_self_body_docs": self_body_docs} if isinstance(self_body_docs, bool) else {}),
        "id": binding["successor_task_id"], "type": "task", "chat_id": binding.get("chat_id"),
        "project_id": str(binding.get("project_id") or ""), "text": text, "objective": text,
        "title": f"{CONTINUE_TITLE_PREFIX}{title}", "suggested_name": f"{CONTINUE_TITLE_PREFIX}{title}",
        "root_task_id": binding["successor_task_id"], "depth": result.get("depth", 0), "delegation_role": "root",
        **({"deadline_at": deadline_at} if deadline_at else {}),
        **{key: binding[key] for key in ("workspace_root", "workspace_mode") if binding.get(key)},
        # The work's explicit execution budget (#939): the same total, and the closed execution
        # handed on once (``settle_execution_carry`` at assignment), never a fresh allowance.
        **({"execution_timeout_sec": binding["execution_timeout_sec"],
            "_execution_handoff_sec": binding["execution_consumed_sec"]} if "execution_timeout_sec" in binding else {}),
        # The work's recorded isolation: its OWN drive of the same mode, prepared at admission (``drive``).
        **drive,
        "metadata": {
            # Legacy results may keep their verified owner reference only on
            # the source row. Explicit kind/origin stamps still take priority;
            # a wake's own row names itself as the successor's origin wake.
            **consciousness_origin_metadata({**metadata, "task_id": predecessor, **(
                {"origin_message_ref": origin_ref} if isinstance(origin_ref, dict) and origin_ref else {})}),
            # A place-bound predecessor's binding, or related owner work's relation; never its speaker, turn or lease.
            **presence_binding_authority_metadata(metadata, task_contract=contract), **presence_relation_metadata(metadata),
            **({"project_id": binding["project_id"]} if binding.get("project_id") else {}),
            **({"model_role": model_role} if model_role else {}),
            **({LEAD_KEY: lead} if lead else {}),
            # Retain the router's revision and the chosen lead's recipient approval. Never route a successor
            # again, even after an ask whose outcome is unknown (``route_rules.carried``).
            **routing_carried(result),
            PROCESSING_KEY: _inherited_tier(result),
            **({"resource_intent": dict(intent)} if isinstance(intent, dict) and intent.get("kind") else {}),
            # The same work's withheld tools, protected artifacts, resources, criteria, executor and teardown.
            **_recorded_work_limits(result, metadata, contract),
            # A producer's money TOTAL for the whole work (a wake's allowance), unchanged: its group spend meets it.
            **({"root_cost_ceiling_usd": total} if (total := recorded_producer_ceiling(result)) else {}),
            **{key: drive[key] for key in ("child_drive_root", "budget_drive_root") if key in drive},
            # Keep verified owner-door provenance on its canonical carrier;
            # the new objective below is still the host's continuation text.
            **({"origin_message_ref": dict(origin_ref), "origin_message_text": original["content"]}
               if isinstance(origin_ref, dict) and origin_ref else {}),
            **origin_metadata,
            # The objective is host-composed facts; the owner corpus is seeded
            # with the owner's exact words only (loop_messages seeding).
            "objective_author": {"kind": "continuation", "predecessor_task_id": predecessor},
            **span_fact(text, owner_word_spans),
            "owner_corpus": owner_corpus_rows(sources),
            "continuation": {
                "predecessor_task_id": predecessor, "work_id": work_id, "work_name": work_name,
                "cause": verdict["cause"],
                "owner_sources": {"original": sources.get("original"), "schedule": sources.get("schedule"),
                                  **{key: sources[key] for key in ("schedule_place", SCOPED_EXCERPT_REFS) if sources.get(key)},
                                  **({"start": sources["start"]} if sources.get("start") else {}),
                                  **({"wake": sources["wake"]} if sources.get("wake") else {}),
                                  **({"api": sources["api"]} if sources.get("api") else {}),
                                  **({"note": sources["note"]} if sources.get("note") else {}),
                                  "later": sources.get("later") or [],
                                  **({"confirmed_place": sources["confirmed_place"]} if sources.get("confirmed_place") else {}),
                                  "held_owner_messages": held,
                                  "open_relays": sources.get("open_relays") or {}},
                "peer_context": sources.get("peer_context") or [],
                **{key: binding.get(key) for key in _GROUP_FIELDS},
                "admission": admission,
            },
        },
    }
    if (task.get("project_id") and not presence_binding_authority_metadata(metadata, task_contract=contract)
            and consciousness_origin_metadata({**metadata, "task_id": predecessor,
                                                "origin_message_ref": origin_ref}).get("work_kind") == "owner"):
        from ouroboros.chat_references import TURN_ADDRESS, reply_transport_from_metadata

        if surface := reply_transport_from_metadata(q.DRIVE_ROOT, metadata, anchor=False):
            task["metadata"][TURN_ADDRESS] = surface
    if authority_source:
        task["predecessor_task_id"] = predecessor
        task["predecessor_authority_source"] = authority_source
    # A follow-up accepted before the relation existed: what already ran keeps what it ran with, and this NEW work
    # reads the origin its receipt names (carried by value across Continues), as a new occurrence does.
    from supervisor.schedule_occurrence import _adopt_relation, _origin_relation

    _adopt_relation(task, _origin_relation({"metadata": metadata, "task_contract": contract},
                                           {"followup_origin": (sources.get("schedule") or {}).get("origin")}))
    return task


def _billing_group(q: Any, predecessor: str, result: Dict[str, Any]) -> Dict[str, Any]:
    """The whole-work group the successor spends from, and the cap it started under.

    A chain keeps the FIRST root's group and cap; otherwise the predecessor's
    own earliest live ledger row names the group it spent in and the cap it
    started under (an older block's own literal included, ``legacy_live``).
    With neither a durable initial binding nor a ledger cap, the predecessor
    stays its own group, its spend preserved, under the configured cap — the
    choice is pinned on the predecessor's result (``legacy_default``) so its
    own later work and every successor share one ceiling.
    """
    metadata = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
    carried = result.get("billing_group") or metadata.get("billing_group") or metadata.get("continuation") or {}
    if carried.get("billing_group_id") and "billing_group_limit_usd" in carried:
        return {key: carried.get(key) for key in _GROUP_FIELDS}
    from ouroboros.usage_admission import ledger_billing_binding, original_group_limit

    group = str(result.get("root_task_id") or predecessor)
    recorded = ledger_billing_binding(q.DRIVE_ROOT, group)  # the root's own first row: its group, not only itself
    if recorded:
        return {key: recorded.get(key) for key in ("billing_group_id", "billing_group_limit_usd", "billing_group_limit_source")}
    found = original_group_limit(q.DRIVE_ROOT, group)
    if found["source"] != "no_attempt_recorded":
        return {"billing_group_id": group, "billing_group_limit_usd": found["limit_usd"],
                "billing_group_limit_source": found["source"]}
    from ouroboros.config import runtime_setting
    from ouroboros.task_results import stamp_task_result_schema

    limit = float(runtime_setting("OUROBOROS_PER_TASK_COST_USD", "0") or 0)
    binding = {"billing_group_id": group, "billing_group_limit_usd": limit if limit > 0 else None,
               "billing_group_limit_source": "legacy_default", "billing_group_limit_revision": utc_now_iso()}

    def pin(current):
        nonlocal binding
        if current.get("billing_group"):  # already chosen (by an earlier Continue or admission): share it
            binding = current["billing_group"]
            return None
        return stamp_task_result_schema({**current, "billing_group": binding})

    if result.get("status"):  # a recorded predecessor: the choice becomes its durable binding, or nothing is admitted
        try:
            patch_document(q.DRIVE_ROOT, group, pin)
        except (OSError, ValueError, TimeoutError, StoreError) as exc:
            # An unpinned choice would let the predecessor's own later work follow a changed
            # setting instead of the successor's ceiling: refuse now; the same nonce retries.
            log.warning("Could not pin the default billing group on %s", group, exc_info=True)
            raise ValueError("billing_authority_unavailable") from exc
    return {key: binding.get(key) for key in ("billing_group_id", "billing_group_limit_usd", "billing_group_limit_source")}


def _group_money_spent(q: Any, billing: Dict[str, Any]) -> bool:
    """Whether the whole work's known spend reached its cap. An author's stop is ended by no money rail, so its row
    cannot say; the offer stays a row read, and an unreadable ledger raises into the caller's billing refusal."""
    from ouroboros.usage_admission import group_money_spent

    return group_money_spent(q.DRIVE_ROOT, billing)


def _prepare_project_room(q: Any, predecessor: str, task: Dict[str, Any]) -> Dict[str, Any]:
    """The successor's prepared Project basis; bound work also binds its successor.

    A fresh admission carries the basis (the producer seam schedule_task uses); a
    basis-less row would be held as legacy forever. When the predecessor is bound
    to the claim's room, the successor joins it through the same writer a timeout
    retry uses, so late frames, helpers and history resolve the room by lineage,
    with the original owner message as its origin. The successor id belongs to
    this claim alone: the bind is idempotent, fenced by the basis and made before
    the row exists. It cannot reopen the room before admission. Refusals raise;
    the queue lock is not held here.
    """
    from ouroboros.projects_registry import bind_task_to_project, project_admission_view, project_binding_for_task

    bound = project_binding_for_task(q.DRIVE_ROOT, predecessor, strict=True) or {}
    basis = project_admission_view(q.DRIVE_ROOT, task["project_id"], frozen=True,
                                   allow_unregistered=bound.get("project_id") != task["project_id"])
    if (bound.get("project_id"), bound.get("project_chat_id")) == (task["project_id"], task["chat_id"]):
        ref = bound.get("source_ref")
        origin = ({"ref": ref, **({"text": bound["source_text"]} if "source_text" in bound else {})}
                  if isinstance(ref, dict) else {"absent": bound.get("origin_absent") or "post_hoc_unresolved"})
        if "source_projectable" in bound:
            origin["snapshot"] = {"projectable": bound["source_projectable"], "input": bound.get("source_input"),
                                  "attachments": bound.get("source_attachments"), "source": bound.get("source_channel"),
                                  "placeholder_text": bound.get("source_text") if bound.get("source_text_placeholder") else ""}
        bind_task_to_project(q.DRIVE_ROOT, task["id"], task["project_id"], task["chat_id"],
                             origin=origin, admission_basis=basis, reopen_closed="after_admission")
    return basis


def admit_continuation(predecessor_task_id: str, *, action_nonce: str, declared_by: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Admit (or replay) Continue of one eligible root (module docstring). ``declared_by`` is an HTTP caller's own
    statement of who pressed, recorded as ``admission.by`` and never a permission; a mind's door binds ``control_actor``."""
    from ouroboros.control_actor import control_actor
    from ouroboros.owner_continue import successor_id, valid_nonce
    from ouroboros.task_results import validate_task_id
    from supervisor import queue as q

    predecessor = validate_task_id(predecessor_task_id)
    nonce = valid_nonce(action_nonce)
    # control_mind derives a fresh nonce per tool call. Only the original mind task can
    # rejoin its unfinished request this way. HTTP declarations never choose a nonce.
    actor = control_actor()
    if declared_by is None and actor.get("task_id") and actor.get("actor") == "ouroboros":
        try:
            prior = _stored_result(q.DRIVE_ROOT, predecessor)
        except (OSError, ValueError, StoreError):
            return {"ok": False, "error": "predecessor_record_unreadable"}
        claim = prior.get("continued_by")
        by = claim.get("by") if isinstance(claim, dict) and claim.get("state") == "bound" else None
        if (isinstance(by, dict) and not by.get("declared") and by.get("actor") == "ouroboros"
                and by.get("task_id") == actor["task_id"]):
            try:
                nonce = valid_nonce(claim.get("action_nonce"))
                _claimed_binding(prior, predecessor, nonce, successor_id(predecessor, nonce))
            except ValueError:
                return {"ok": False, "error": "continuation_identity_conflict"}
    successor = successor_id(predecessor, nonce)
    with q._queue_lock:
        if successor in _PUBLISHING:
            return _unconfirmed(successor)
        _PUBLISHING[successor] = False
    try:
        replay = _replay(q, predecessor, nonce, successor)
        if replay is not None:
            return replay
        return _admit(q, predecessor, nonce, successor, declared_by)
    finally:
        with q._queue_lock:
            staged = _PUBLISHING.pop(successor, None)
            if isinstance(staged, dict) and staged.get("_continuation_prepared"):
                mark_dirty_locked("owner_continue_held")  # a concurrent capture may have seen the proposed release


def _withdraw_unstopped(q, admitted):
    """Withdraw only a preparation with no card. Pause seeds it under Q before writing its fence.
    Freeze that absence through removal. Any card keeps the row and files for a verified retry."""
    from ouroboros.store import open_store

    root = admitted.get("budget_drive_root") or q.DRIVE_ROOT
    try:
        with open_store(root, write=True, wait_sec=0, barrier=True, published_only=True) as txn:
            if txn.row(admitted["id"], "task_id") is not None or not q._queue_lock.acquire(False):
                return False
            try:
                if (not any(row is admitted for row in q.PENDING)
                        or current_stop(admitted, {"budget": q.BUDGET_ROOT_FENCES})):
                    return False
                q.PENDING[:] = [row for row in q.PENDING if row is not admitted]
                return True
            finally:
                q._queue_lock.release()
    except (OSError, ValueError, StoreError):
        return False


def _admit(q, predecessor, nonce, successor, declared_by):
    from ouroboros.owner_continue import (
        AUTHOR_STOP_CAUSE, VERB, BINDING_VERSION, binding_sha, claim_on_predecessor, continuation_eligibility,
        continuation_room, declared_inputs, execution_carry, owner_sources, recorded_task_type,
    )
    from ouroboros.task_finalization import moved_presence_quota_project, promoted_project_work_id
    from ouroboros.extension_late_result import restricted_return
    from supervisor.queue_snapshot import saved_queue_undecided, saved_queue_unowned

    # The custody reader keeps unreadable snapshots too. No parse error belongs to the caller's nonce.
    if saved_queue_undecided() or saved_queue_unowned(receipts=True):
        return {"ok": False, "error": "queue_not_restored"}
    try:
        result = _stored_result(q.DRIVE_ROOT, predecessor)
    except Exception:
        return {"ok": False, "error": "predecessor_record_unreadable"}
    claim = result.get("continued_by") if isinstance(result.get("continued_by"), dict) else {}
    if "continued_by" in result and not claim:
        return {"ok": False, "error": "continuation_identity_conflict"}
    if claim and str(claim.get("action_nonce") or "") != nonce:
        return {"ok": False, "error": "already_continued",
                "successor_task_id": str(claim.get("successor_task_id") or ""),
                **({"state": "bound", "action_nonce": claim.get("action_nonce")}
                   if claim.get("state") == "bound" else {})}
    if claim:
        try:
            _claimed_binding(result, predecessor, nonce, successor)
        except ContinueRefusal:
            return {"ok": False, "error": "continuation_identity_conflict"}
        if claim.get("state") != "bound":
            return _unconfirmed(successor)
    if claim and recorded_task_type(result) == "deep_self_review":  # an older bound claim never creates one now
        return {"ok": False, "error": "deep_review_restart_required", "cause": "deep_self_review"}
    verdict = continuation_eligibility(result, predecessor) if not claim or restricted_return(result) else {
        "eligible": True, "cause": str((claim.get("binding") or {}).get("cause") or ""), "refusal": ""}
    if not verdict["eligible"]:
        return {"ok": False, "error": verdict["refusal"], "cause": verdict["cause"]}
    sources = owner_sources(q.DRIVE_ROOT, result, predecessor)
    if sources["gaps"]:
        return {"ok": False, "error": "owner_source_missing", "gaps": list(sources["gaps"])}
    try:  # before anything is written: an unknown mode or input set leaves the predecessor untouched
        drive_mode = "" if claim else _successor_drive_mode(q, predecessor, result)
        inputs = _with_document_receipts(q, predecessor, declared_inputs(predecessor, result, sources))
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    try:
        billing = {} if claim else _billing_group(q, predecessor, result)
        if billing and verdict["cause"] in {AUTHOR_STOP_CAUSE, "subscription_window_exhausted"} and _group_money_spent(q, billing):
            return {"ok": False, "error": "hard_limit_reached", "cause": "budget_exhausted"}
    except Exception:
        return {"ok": False, "error": "billing_authority_unavailable"}
    try:
        # A recorded claim keeps the room it froze, even if the work was converted since.
        room = {} if claim else continuation_room(q.DRIVE_ROOT, predecessor, result)
    except (OSError, ValueError, StoreError):  # bindings the store cannot read now name no room either
        return {"ok": False, "error": "project_routing_fence_lookup_failed"}
    binding = dict(claim.get("binding") or {}) if claim else {
        "verb": VERB, "binding_version": BINDING_VERSION, "predecessor_task_id": predecessor,
        "action_nonce": nonce, "successor_task_id": successor, "cause": verdict["cause"], **room,
        "workspace_root": str(result.get("workspace_root") or ""),
        "workspace_mode": str(result.get("workspace_mode") or ""),
        "deadline_at": str(result.get("deadline_at") or (result.get("metadata") or {}).get("deadline_at")
                           or (result.get("task_contract") or {}).get("deadline_at") or ""), **billing,
        # Eligibility refused an unknown or spent budget: this is the known total and closed execution.
        **(execution_carry(result) or {}),
        **({"memory_mode": drive_mode} if drive_mode else {}),  # its own drive's mode; none on the canonical drive
        **({"promoted_project_work_id": origin} if (room.get("project_id") == result.get("project_id")
                                                   or (room and room == moved_presence_quota_project(result)))
           and (origin := promoted_project_work_id(result)) else {}),
    }
    if not claim:
        binding["admission_token"] = f"continue:{binding_sha(binding)[:40]}"
        try:
            claim, _created = claim_on_predecessor(q.DRIVE_ROOT, predecessor, nonce, binding, declared_by=declared_by)
        except ValueError as exc:
            text = str(exc)
            if text == "continuation_custody_busy":
                return _unconfirmed(successor, text)
            if text.startswith("already_continued:"):
                try:
                    other = _stored_result(q.DRIVE_ROOT, predecessor).get("continued_by") or {}
                    return {"ok": False, "error": "already_continued", "successor_task_id": other["successor_task_id"],
                            **({"state": "bound", "action_nonce": other["action_nonce"]}
                               if other.get("state") == "bound" else {})}
                except Exception:
                    return {"ok": False, "error": "continuation_unconfirmed"}
            return {"ok": False, "error": text or "continuation_refused"}
        except Exception as exc:
            return {"ok": False, "error": "continuation_claim_unwritable", "detail": str(exc)[:200]}
        binding = dict(claim["binding"])
    from ouroboros.pause_notices import gap_fact

    gaps: List[Dict[str, str]] = []
    blockers = action_writers(q, predecessor, purpose=CONTINUE_PURPOSE, gaps=gaps)
    admission = {"by": claim.get("by") or {},
                 "binding": binding, "binding_sha256": binding_sha(binding), "admitted_at": utc_now_iso(),
                 "held": bool(blockers), **({"membership_gaps": gap_fact(gaps)} if gaps else {})}
    task = _successor_task(q, predecessor, result, binding, verdict, sources, admission)
    if blockers:
        from supervisor.events_budget import hold_continuation_writers

        hold_continuation_writers(task, predecessor, blockers)
    project_basis = None
    if task.get("project_id"):
        try:
            project_basis = _prepare_project_room(q, predecessor, task)
        except (OSError, ValueError, RuntimeError) as exc:
            # The claim stays: the same nonce retries once the authority is readable.
            from ouroboros.projects_registry import ProjectAdmissionError  # only its reason is a refusal code

            return {"ok": False, "error": exc.reason if isinstance(exc, ProjectAdmissionError)
                    else "project_routing_fence_lookup_failed", "successor_task_id": successor}
    token = binding.get("admission_token")
    if not isinstance(token, str) or not token.strip():
        return {"ok": False, "error": "continuation_identity_conflict"}
    # The generic ingress reservation rejects every existing card. Continue can instead
    # rejoin its own control seed. Reserve first, then prove absence or ownership off Q.
    with _reserve_files(q, successor, token) as reserved:
        if not reserved:
            return _unconfirmed(successor)
        try:
            seed = _stored_result(q.DRIVE_ROOT, successor)
        except Exception:
            return _unconfirmed(successor, "task_id_lookup_failed")
        if seed:
            from ouroboros.owner_model import preserve_carrier

            try:
                _hint(seed, binding, seed=True)
                if "resource_limit" in seed:
                    task["_budget_pause_hold"] = card_stop(seed, successor)
            except ContinueRefusal:
                return {"ok": False, "error": "continuation_identity_conflict", "successor_task_id": successor}
            task = preserve_carrier(seed, task)
        task["_admission_token"] = token
        task["_continuation_prepared"] = admission["binding_sha256"]
        try:
            if binding.get("memory_mode"):
                _prepare_successor_drive(q, successor, binding["memory_mode"], str(task.get("project_id") or ""))
            staged = _carry_inputs(q, task, predecessor, inputs)
        except ValueError as exc:
            return {"ok": False, "error": str(exc), "successor_task_id": successor}
        # Files can take a long time. Refresh under the same short lock as a restore before ANY
        # publisher (or a control seeding a card) can observe the new queue row.
        with q.capture_admitted_closure(task) as admitted_closure, q.prepared_root_billing(task), \
                _receipt_source(q, predecessor) as prior:
            if prior is None:
                return _unconfirmed(successor, "continuation_custody_busy")
            if (prior.get("continued_by") or {}).get("binding") != binding:
                return _unconfirmed(successor)
            if "owner_processing" not in task:
                task["metadata"]["processing"] = _inherited_tier(prior)
            with q._queue_lock:
                if q.ADMISSION_RESERVATIONS.get(successor) != token:
                    return _unconfirmed(successor)
                admitted = q.enqueue_task(task, project_admission=project_basis, continuation=True, defer_barrier=True)
                _PUBLISHING[successor] = True
                if not admitted.get("_admission_blocked") and admitted_closure:
                    admitted["_continuation_prepared"] = {"binding_sha256": admission["binding_sha256"],
                                                           "closure": admitted_closure[0]}
    if admitted.get("_admission_blocked"):
        error = str(admitted["_admission_blocked"])
    elif not _publish(q, "owner_continue_admitted"):
        error = "queue_snapshot_persist_failed"
        if not _withdraw_unstopped(q, admitted):
            _publish(q, "owner_continue_held")
            return _unconfirmed(successor, error)
        if not _publish(q, "owner_continue_rollback"):
            return _unconfirmed(successor, error)
    else:
        return _replay(q, predecessor, nonce, successor, enqueued=admitted)
    if binding.get("memory_mode"):
        _release_unadmitted_drive(q, successor)
    elif staged:
        from ouroboros.artifacts import remove_staged_attachments

        with _reserve_files(q, successor, token) as reserved:
            if reserved and q.task_settlement_liveness(successor) is False:
                remove_staged_attachments(staged)
    return {"ok": False, "error": error, "successor_task_id": successor}


def release_settled_continuations(tree_root: str) -> List[str]:
    """On member exit and periodic checks, select only a Continue still in its own writer wait.

    Ordinary selection rechecks writers and respects newer stops. Publish changed blockers for
    the card. Once they settle, a refusal becomes its dated Resume answer until a later release,
    with the wait and rechecks still in force. Even during a predecessor's Resume, host_control
    keeps that other task's requester, allowance lift and accepted unknowns out of this selection.
    """
    from ouroboros.control_actor import host_control
    from ouroboros.work_stop import resume_asked, resume_outcome
    from supervisor.events_budget import (
        BUDGET_HOLD_KEY, budget_hold_fact, observe_held_budget_selection, select_held_budget_row,
    )

    from supervisor import queue as q
    released: List[str] = []
    with q._queue_lock:
        task_ids = [str(task.get("id") or "") for task in q.PENDING
                    if held_continuation_predecessors([task]) == [tree_root]]
    with host_control():
        for task_id in task_ids:
            observation = observe_held_budget_selection(q, task_id)
            settled = not observation.get("error") and not observation.get("blockers")
            answered = resume_asked(q, task_id, selected_by="reconciliation") if settled else None
            with q._queue_lock:
                task = next((row for row in q.PENDING if str(row.get("id") or "") == task_id), None)
                hold = budget_hold_fact(task)
                if (task is None or not hold or not writer_wait(task)
                        or held_continuation_predecessors([task]) != [tree_root]):
                    continue
                outcome = select_held_budget_row(q, task, hold, selected_by="reconciliation", observation=observation)
                blockers = outcome.get("blockers")
                # Only this refusal follows selection's successful same-row, same-hold and control checks.
                if (outcome.get("error") == "predecessor_writers_unsettled" and blockers
                        and hold.get("root_task_id") == task_id and hold.get("predecessor_task_id") == tree_root
                        and blockers != hold.get("blockers")):
                    task[BUDGET_HOLD_KEY] = {**hold, "blockers": blockers}
                    if q.publish_queue_snapshot(reason="continuation_writer_evidence_changed") is not True:
                        task[BUDGET_HOLD_KEY] = hold
                        q.publish_queue_snapshot(reason="continuation_writer_evidence_withdrawn")
            if outcome.get("ok"):
                released.append(task_id)
            if answered is not None:  # its writers settled: why it starts, or why it does not
                answered(resume_outcome(outcome))
    return released


def held_continuation_predecessors(pending: Any) -> List[str]:
    """Each predecessor whose Continue still waits under its own writer hold, once."""
    return sorted({str(((task.get("metadata") or {}).get("continuation") or {}).get("predecessor_task_id") or "")
                   for task in list(pending or ()) if isinstance(task, dict)
                   and writer_wait(task)} - {""})


def recheck_held_continuations(*, stop_requested: Any = None) -> List[str]:
    """Runs, handoffs, processes and late phases can settle without a member exit. The waiting
    rows have no root fence and schedule one check per predecessor in server_maintenance,
    off the loop and outside custody, store transactions and repairs to avoid census reentry."""
    from supervisor import queue as q

    with q._queue_lock:
        predecessors = held_continuation_predecessors(q.PENDING)
    released: List[str] = []
    for predecessor in predecessors:
        if stop_requested is not None and stop_requested():
            break
        released.extend(release_settled_continuations(predecessor))
    return released
