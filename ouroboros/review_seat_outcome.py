"""Contract-aware producer outcomes shared by review gates, records and cards.

The response CAS remains the durable owner. This module finalizes its interpretation
once, before publication; legacy collection uses the same saved request and parser.
A seat with no producer outcome to read takes its typed row actor here too (``row_gap_actor``,
``unread_outcome_actor``).
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
from dataclasses import asdict
from typing import Any, List, Mapping, Optional

from ouroboros.triad_review import (
    default_output_contract, parse_review_findings, parse_seat_answer, request_output_shape,
)

log = logging.getLogger(__name__)


def contract_parts(request: Any, slot: Any) -> list[str]:
    """Declared questions win; older requests retain their surface and delivery contract."""
    from ouroboros.review_ledger import seat_parts

    policy = request.policy or {}
    if policy.get("parts"):
        return list(policy["parts"])
    if request.surface == "multi_model_review":
        return list(seat_parts(slot))
    return {"scope_review": ["coupling"], "skill_review": ["skill"], "result_review": ["result"],
            "advisory_review": ["change"]}.get(request.surface, [])


def finalize_seat_outcome(request: Any, slot: Any, actor: Any) -> dict:
    """Finalize one declared contract, and supply every historical actor projection field."""
    if actor.outcome:
        return actor.outcome
    from ouroboros.review_projection import _review_actor_projection
    from ouroboros.helper_receipt import service_gap_fact

    parts = contract_parts(request, slot)
    policy, usage = request.policy or {}, actor.usage or {}
    shape = policy.get("output_shape") or ("two_part" if set(parts) == {"change", "coupling"}
                                           else "array" if parts else request_output_shape(request))
    contract = {"parts": parts, "shape": shape,
                "output_contract": policy.get("output_contract") or default_output_contract(shape),
                "severity_policy": policy.get("severity_policy") or {}}
    contract_id = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    actor.model = str(usage.get("resolved_model", actor.model) or "")
    actor.actor_role = str(slot.role_hint or f"{request.surface} reviewer")
    actor.review_wave_id = str(actor.review_wave_id or request.resolved_wave_id or "")
    answers, items, findings, manifest, read_coverage = {}, [], [], {}, ""
    if parts:
        from ouroboros.review_ledger import row_verdict

        row = {**asdict(actor), "text": actor.raw_text,
               "verdict": "ERROR" if actor.status in {"error", "not_dispatched"} else "",
               "native_read_coverage": usage.get("native_read_coverage"),
               "read_provenance": usage.get("read_provenance") or usage.get("host_file_read_attestation")}
        record = parse_seat_answer(row, parts, severity_policy=policy.get("severity_policy"))
        status, answers, items = record.status, record.answers, record.parsed_items
        if usage.get("verdict_method") == "paired_final_blocker":
            for answer in answers.values():
                if answer["verdict"] == "FAIL":
                    answer["findings_incomplete"] = True
                    answer["error"] = "The final answer proves a blocker; the combined list of findings could not be established."
        read_coverage, manifest = record.coverage, record.context_manifest
        findings = [finding for answer in answers.values() for finding in answer.get("findings", [])]
        usable = [answer for answer in answers.values() if answer.get("status") == "responded"]
        verdict = row_verdict(record.to_dict())
        actor.signal = verdict if verdict in {"PASS", "FAIL"} else "DEGRADED"
        actor.parsed = {"verdict": actor.signal, "findings": findings, "answers": answers} if usable else None
        actor.reason = next((str(item.get("reason") or "") for item in items if item.get("reason")), actor.reason)
        actor.parse_status = "valid" if usable else "awaiting" if status == "pending" else "malformed"
    else:
        # Plan's own parser reads the retained text. The verdict parser would copy decoded
        # Plan fields into the producer receipt (an escaped lone surrogate can break that write).
        if shape != "plan_reply":
            actor.parsed, findings, actor.signal = parse_review_findings(actor.raw_text)
        status = "responded" if actor.signal in {"PASS", "FAIL"} else "parse_failure"
        if shape in {"report", "plan_reply"} and actor.raw_text.strip():
            actor.parse_status, status = "valid", "responded"
        if actor.status in {"error", "not_dispatched"} and actor.signal not in {"PASS", "FAIL"}:
            status = actor.status
        if actor.late_result_pending and actor.operation_state != "custody_lost" and not actor.raw_text.strip():
            status = "pending"
        findings = [{**item, "slot_id": actor.slot_id, "model": actor.model} for item in findings]
    truth = _review_actor_projection(actor, request.surface)
    for key in ("model", "transport_status", "parse_status", "semantic_verdict", "provider", "coverage", "reason"):
        setattr(actor, key, truth[key])
    if parts and usable:
        actor.semantic_verdict = verdict
    if status == "pending":
        actor.transport_status = actor.parse_status = "awaiting"
        actor.semantic_verdict = ""
    if actor.transport_status == "interrupted":
        status, actor.parse_status, actor.semantic_verdict = "interrupted", "unavailable", ""
    participates = bool(usable) if parts else actor.signal in {"PASS", "FAIL"}
    actor.quorum_contribution = status == "responded" and participates and not policy.get("additional")
    actor.enforcement_impact = ({"FAIL": "veto", "PASS": "supports_pass"}.get(actor.signal, "abstains")
                                if actor.quorum_contribution else "abstains")
    suffix = "error" if actor.status == "error" else "response"
    actor.outcome = {
        "outcome_id": f"{actor.operation_id}:{actor.slot_id}", "operation_id": actor.operation_id,
        "slot_id": actor.slot_id, "contract_id": contract_id, "parts": parts,
        "transport": actor.transport_status, "parse": actor.parse_status, "status": status,
        "verdict": actor.semantic_verdict,
        "answers": answers, "findings": findings, "parsed_items": items,
        "read_coverage": read_coverage, "context_manifest": manifest,
        "additional": bool(policy.get("additional")),
        "source_ref": {"task_id": request.task_id or "review", "call_id": f"{actor.operation_id}_{suffix}"},
        "usage_ref": {"ledger_attempt_ids": list(usage.get("ledger_attempt_ids") or []),
                      "delegated_run_id": str(usage.get("delegated_run_id") or ""),
                      **({"continuity": usage["review_continuity"]} if usage.get("review_continuity") else {})},
        # The bare code of the seat's failed scratch/service preparation (``review_checking.session_checking``), said
        # where the author reads the seat's row; a seat whose preparation held, or none was due, carries no field.
        **service_gap_fact(usage.get("review_source_delivery")),
    }
    return actor.outcome


UNREAD_OUTCOME = "review_outcome_unread"  # saved review bytes that exist but did not read now: a gap, never a loss


def read_review_producer_receipt(root: Any, task_id: str, operation_id: str) -> tuple[str, tuple] | None:
    """A response or error takes precedence over absence; an unreadable source is not absence."""
    from ouroboros.observability import read_call_payload

    for suffix in ("response", "error"):
        try:
            return suffix, read_call_payload(root, task_id=task_id, call_id=f"{operation_id}_{suffix}")
        except FileNotFoundError as exc:
            if getattr(exc, "call_manifest_present", False):
                gap = OSError("The addressed review producer receipt has no readable body")
                gap._evidence_read_contended = getattr(exc, "_evidence_read_contended", False)
                raise gap from exc
            continue
    return None


def raise_review_read_contention(exc: BaseException, *, enabled: bool = True) -> None:
    """Give an opted-in caller this read's retryable fact, before any seat projection."""
    from ouroboros.evidence_packs import evidence_read_contended

    if enabled and evidence_read_contended(exc):
        from ouroboros.store import StoreBusy

        raise StoreBusy("Retained review call temporarily unreadable", reason="contention") from exc


def read_gap(exc: BaseException, *, corrupt: bool = False) -> bool:
    """Saved bytes that exist but did not read now: an ``OSError`` other than a missing file and, for an opted-in
    reader (``corrupt``), a typed ``EvidenceCorrupt`` verification failure. Never an identity conflict or absence."""
    from ouroboros.evidence_packs import EvidenceCorrupt

    return (isinstance(exc, OSError) and not isinstance(exc, FileNotFoundError)) or (corrupt and isinstance(exc, EvidenceCorrupt))


def unread_outcome_actor(slot: Any, operation_id: str, row: Optional[dict], exc: BaseException) -> Any:
    """A seat whose saved assignment or producer outcome could not be read now: typed
    ``UNREAD_OUTCOME``, its answer neither lost nor re-sent, read again at $0 by the next
    collection (``review_pause._settle_left_record`` leaves its record seat open, a final close too, until it reads)."""
    actor = row_gap_actor(slot, operation_id, row, state="custody_lost", reason=(
        f"Its saved review outcome could not be read now ({type(exc).__name__}: {exc}); a later read retries at $0."))
    actor.failure_code = UNREAD_OUTCOME
    return actor


def row_gap_actor(slot: Any, operation_id: str, row: Optional[dict], *, state: str, reason: str) -> Any:
    """A seat without a producer outcome: an open or lost read, or a proven zero-send."""
    from ouroboros.review_dispatch import keep_append_facts
    from ouroboros.review_records import ReviewActorRecord

    row = row or {}
    pending = state in {"in_flight", "custody_lost"}
    usage = copy.deepcopy(dict(row.get("usage") or {}))
    if pending and row.get("pending_invocation_id"):
        usage.setdefault("pending_invocation_id", row["pending_invocation_id"])
    actor = ReviewActorRecord(
        slot_id=slot.slot_id, model=slot.model, status="not_dispatched" if state == "not_dispatched" else "error", error=reason,
        failure_code="review_custody_lost" if state == "custody_lost" else "", operation_id=operation_id,
        operation_state=state, late_result_pending=pending, usage=usage,
        prompt_ref=dict(row.get("prompt_ref") or {}), response_ref=dict(row.get("response_ref") or {}),
        recovery_binding=dict(row.get("recovery_binding") or {}))
    return keep_append_facts(actor, row)


def answer_received(usage_ctx: Any, request: Any, slot: Any) -> None:
    """The transport has returned bytes; interpretation has not completed yet."""
    from ouroboros.review_execution_projection import review_actor_progress_text

    emit = getattr(usage_ctx, "emit_progress_fn", None)
    if callable(emit):
        try:
            emit(review_actor_progress_text(request.reporting_surface, "answer_received", slot))
        except Exception:
            log.debug("review answer progress failed", exc_info=True)


def publish_seat_execution(request: Any, slot: Any, actor: Any, usage_ctx: Any, *, fallback_root: Any = None,
                           last_execution: bool = True, record_id: str = "") -> None:
    """A seat publishes its actual execution when it settles, even after its drain left. ``last_execution`` False (an
    unattended collection of an old wave): Settings' last execution of the catalog seat is not overwritten by it."""
    from ouroboros.reviewer_slot_config import record_reviewer_slot_executions

    from ouroboros.subagent_metric_events import review_execution
    try:
        review_execution(request, slot, actor, usage_ctx, fallback_root=fallback_root)
    except Exception:
        log.debug("review measurement unavailable", exc_info=True)
    try:
        if last_execution:
            record_reviewer_slot_executions(request.surface, [actor], {slot.slot_id: slot},
                                            keep_on=usage_ctx, record_id=record_id)
    except Exception:
        log.debug("reviewer-slot last-execution write failed", exc_info=True)


def aggregate_outcomes(request: Any, slots: list, actors: list) -> dict:
    """Reduce finalized answers; no raw response is parsed by a panel consumer."""
    from ouroboros.review_projection import awaiting_panel_reason

    counted = [a for a in actors if not a.outcome.get("additional")]
    findings = [f for a in actors for f in a.outcome.get("findings", [])]
    awaiting = [a.slot_id for a in counted if a.outcome["status"] == "pending"]
    reasons = [f"{a.slot_id}:{a.error if a.status in {'error', 'not_dispatched'} else a.status}"
               for a in counted if a.status != "ok" and a.slot_id not in awaiting]
    reasons += [f"{a.slot_id}:degraded" for a in counted if a.signal == "DEGRADED" and a.slot_id not in awaiting]
    # This transport panel may contain only one part of the wave. Preserve its
    # caller's participation policy; the gate reduces the complete assigned roster.
    required = max(1, int((request.policy or {}).get("min_successful_slots") or 1))
    errors = any(a.status != "ok" for a in counted)
    signal = ("FAIL" if any(a.signal == "FAIL" for a in counted) else "PASS"
              if sum(a.signal == "PASS" for a in counted) >= required
              and not (errors and (request.policy or {}).get("fail_closed_on_errors")) else "DEGRADED")
    if awaiting:
        reasons.insert(0, awaiting_panel_reason(awaiting, len(counted), signal))
    elif signal == "DEGRADED" and not reasons:
        reasons.append(f"quorum_not_met: pass_count={sum(a.signal == 'PASS' for a in counted)} < min_successful={required}")
    return {"parsed_findings": findings, "aggregate_signal": signal, "degraded": signal == "DEGRADED",
            "degraded_reasons": reasons, "single_reviewer_no_diversity": len(slots) == 1}


def outcome_identity(record: Mapping[str, Any]) -> List[str]:
    """Each settled seat's outcome, advisers included: the per-operation ``outcome_id`` plus that outcome's own
    terminal status. An explicit continuation (a new operation) or a late answer under the same operation
    changes it; cost, tests, wait cursors and author decisions that raise the record's revision never do."""
    from ouroboros.review_ledger import seat_open

    identity = []
    for row in record.get("rows") or []:
        if isinstance(row, dict) and not seat_open(row):
            outcome = row.get("outcome") or {}
            key = outcome.get("outcome_id") or row.get("outcome_id") or f"{row.get('operation_id') or ''}:{row.get('seat_id') or ''}"
            identity.append(f"{key}:{outcome.get('status') or row.get('status') or ''}")
    return sorted(identity)


def producer_outcome_fields(actor: Any) -> dict:
    """The actor facts a producer receipt's payload carries. ``producer_outcome`` keeps the keywords an older
    build rebuilds its actor from, so the newer fact rides beside it, and only when set (#5691)."""
    apart = {"raw_text", "usage", "prompt_ref", "response_ref", "error_event_unconfirmed"}
    return {"producer_outcome": {key: value for key, value in asdict(actor).items() if key not in apart},
            **({"error_event_unconfirmed": True} if actor.error_event_unconfirmed else {})}


def retain_collected_outcome(root, request, slot, actor, *, transcript="", transcript_gap="", earlier_assistant_output=None):
    """Cold observation uses the saved contract and the same durable producer receipt (an unreadable
    output's named ``session_transcript_gap`` included)."""
    from ouroboros.observability import persist_call
    from ouroboros.plan_intention_ledger import persist_plan_producer
    from ouroboros.triad_review import emit_review_run_errors

    finalize_seat_outcome(request, slot, actor)
    intent = _held_error_append(root, request, actor)
    if intent is None:
        return None  # Remain deferred: an append never begins before a durable record that it may have.
    if intent:  # only the claim's holder ever writes the row
        emit_review_run_errors(None, request, [actor], drive_root=root)
        _settle_error_append(root, request, actor)
    suffix = "error" if actor.status == "error" else "response"
    try:
        actor.response_ref = persist_plan_producer(
            persist_call, root, request, actor, task_id=request.task_id or "review", call_id=f"{actor.operation_id}_{suffix}",
            call_type=f"{request.surface}_review_collected",
            payload={"message": {"content": actor.raw_text, "session_transcript": transcript,
                                 **({"earlier_assistant_output": earlier_assistant_output} if earlier_assistant_output else {}),
                                 **({"session_transcript_gap": transcript_gap} if transcript_gap else {})}, "usage": actor.usage,
                     "error": actor.error, **producer_outcome_fields(actor)},
            manifest={"surface": request.surface, "slot_id": slot.slot_id, "collection": "attach_only_observation",
                      "producer_complete": True, "review_operation_binding": actor.recovery_binding})
    except Exception:
        log.warning("Collected review outcome could not be retained: %s", actor.operation_id, exc_info=True)
        return None  # Remain deferred: collection never advertises undurable readiness.
    return actor


def _held_error_append(root, request, actor):
    """The ``review_model_error`` append of a collected outcome is claimed per operation BEFORE it begins (#5691):
    its receipt may fail to save after the row is in the log, and two cold readers may collect one operation.
    The claim is one exclusive create in the canonical owner root (where the row's log lives), so only its
    holder appends; another reader takes the claim's fact (``keep_append_facts``: its own settled operation only;
    an unproven claim reads as unconfirmed). True: this reader holds the claim; False: no append from this reader
    (none owed, another's claim, or no exclusive create on this store: kept without its row); ``None``: nothing
    was written and the collection stays deferred (no claim made, or one refused us and is gone on reread)."""
    from ouroboros.observability import CallManifestPublicationUnsupported, write_call_manifest
    from ouroboros.triad_review import owes_review_error_row

    if not actor.operation_id or not owes_review_error_row(request, actor):
        return False
    try:
        if _read_error_append(root, request, actor):
            return False
        write_call_manifest(_claim_root(root), **_error_append_call(request, actor), create_only=True,
                            manifest=_error_append_manifest(request, actor, unconfirmed=True))
    except FileExistsError:
        return False if _read_error_append(root, request, actor, observed=True) else None
    except CallManifestPublicationUnsupported:
        log.warning("No exclusive append claim on this store; outcome kept without its error row: %s",
                    actor.operation_id, exc_info=True)
        return False
    except Exception:
        log.warning("Review error append could not be claimed: %s", actor.operation_id, exc_info=True)
        return None
    return True


def _claim_root(root):
    from ouroboros.task_custody import canonical_owner_root

    return canonical_owner_root(str(root))


def _read_error_append(root, request, actor, *, observed=False) -> bool:
    """Whether this operation's claim exists; its facts land on the actor (unreadable: unconfirmed). A failed
    lookup proves no claim, so the exclusive create decides; only one ``observed`` to exist reads as unconfirmed."""
    from ouroboros.observability import call_manifest_path
    from ouroboros.review_dispatch import keep_append_facts

    call = _error_append_call(request, actor)
    path = call_manifest_path(_claim_root(root), **call)
    try:
        claim = json.loads(path.read_bytes())
    except FileNotFoundError:
        return False
    except OSError:
        if not observed:
            return False
        claim = None
    except Exception:
        claim = None
    if isinstance(claim, dict) and (claim.get("task_id"), claim.get("call_id")) == (call["task_id"], path.stem):
        keep_append_facts(actor, claim)
    if not (actor.error_event_logged or actor.error_event_unconfirmed):
        actor.error_event_unconfirmed = True  # a claim this reader cannot prove settled may have its row
    return True


def _settle_error_append(root, request, actor) -> None:
    """The claim's holder records a confirmed row; a refusal before writing releases the claim for a later
    collection. A failed update keeps the claim standing as unconfirmed: the row is never written twice."""
    from ouroboros.observability import call_manifest_path, write_call_manifest

    if actor.error_event_unconfirmed:
        return
    call = _error_append_call(request, actor)
    try:
        if actor.error_event_logged:
            write_call_manifest(_claim_root(root), **call, manifest=_error_append_manifest(request, actor, unconfirmed=False))
        else:
            call_manifest_path(_claim_root(root), **call).unlink()
    except Exception:
        log.warning("Review error append claim could not be settled: %s", actor.operation_id, exc_info=True)


def _error_append_call(request, actor) -> dict:
    return {"task_id": request.task_id or "review", "call_id": f"{actor.operation_id}_error_append"}


def _error_append_manifest(request, actor, *, unconfirmed: bool) -> dict:
    return {"call_type": f"{request.surface}_review_error_append", "operation_id": actor.operation_id,
            "operation_state": actor.operation_state, "error_event_unconfirmed": unconfirmed,
            "error_event_logged": actor.error_event_logged is True and not unconfirmed}


def ensure_producer_prompt(root, request, slot, actor, *, original=None, write=None):
    """A producer's assignment is durable before its outcome counts as saved; a saved prompt is read, never rewritten.
    ``original`` is the write the route rendered before its send and failed to save (``call_type``/``payload``/
    ``manifest``): saved now with those same words, never re-rendered from current settings. Without it, an
    exception outside slot preparation retains its in-memory assignment."""
    from ouroboros.observability import persist_call, read_call_payload

    call_id = f"{actor.operation_id}_prompt"
    try:
        return read_call_payload(root, task_id=request.task_id or "review", call_id=call_id)[2]
    except FileNotFoundError:
        held = original or {"call_type": f"{request.surface}_review_prompt",
                            "payload": {"request": asdict(request), "slot": asdict(slot)},
                            "manifest": {"surface": request.surface, "slot_id": slot.slot_id,
                                         "review_operation_binding": actor.recovery_binding}}
        return (write or persist_call)(root, task_id=request.task_id or "review", call_id=call_id, **held)


def answer_awaits_its_prompt(root: Any, address: Mapping[str, Any], attempt: Any = None) -> bool:
    """A reader with no registry entry (another process) finds this seat's own complete producer outcome saved
    before its prompt (``ReviewCoordinator._save_held_prompt`` failed; ``review_wave.hold_unsaved_answer`` keeps the
    sent words for a save-only retry): while the holding controller is alive or unverifiable that is a pending gap.
    A dead or absent holder took the only copy of those words: the seat stays lost, its answer stays on disk. A
    missing, foreign, differently bound or observed (attach-only) outcome changes nothing; unreadable bytes raise.
    A row still the wave's early reservation (``parallel_review._reserved_actor_row``: its settlement never wrote the
    roster back) has no binding of its own: the ``attempt`` that reserved this operation on this seat binds it
    (``review_owner_custody.reservation_stands``), its own live wave included. The words wait for the saved prompt."""
    from ouroboros.review_dispatch import recorded_binding_conflicts, recorded_invocation_tokens
    from ouroboros.review_operation import attempt_owner_controller, controller_state
    from ouroboros.review_owner_custody import reservation_stands
    from ouroboros.review_state_custody import _attempt_review_roster_rows

    row = address["row"]
    operation, slot_id = str(row.get("operation_id") or ""), str(row.get("slot_id") or row.get("slot") or "")
    if not operation or str(row.get("operation_state") or "") not in {"in_flight", "pending_dispatch"}:
        return False
    holder = (row.get("usage") or {}).get("review_controller") or attempt_owner_controller(attempt)
    life = controller_state(holder) if isinstance(holder, dict) else "dead"
    recorded = row.get("recovery_binding")
    reserved = not recorded and reservation_stands(attempt, operation, str(address.get("retry_key") or "")) and any(
        (str(seat.get("operation_id") or ""), str(seat.get("slot_id") or seat.get("slot") or "")) == (operation, slot_id)
        for seat in _attempt_review_roster_rows(attempt))
    if life not in {"alive", "unknown"} and not (life == "local" and reserved):
        return False
    try:
        receipt = read_review_producer_receipt(root, address["task_id"] or "review", operation)
    except (ValueError, KeyError, TypeError):
        return False
    if receipt is None:
        return False
    _, (manifest, payload, _refs) = receipt
    outcome = payload.get("producer_outcome") if isinstance(payload, dict) else None
    binding = manifest.get("review_operation_binding")
    if (not manifest.get("producer_complete") or manifest.get("collection") == "attach_only_observation"
            or not isinstance(outcome, dict) or not isinstance(binding, dict) or outcome.get("recovery_binding") != binding):
        return False
    bound = {key: value for key, value in binding.items() if key != "pending_invocation_id"}
    return bool(
        (outcome.get("operation_id"), outcome.get("slot_id"), bound.get("operation_id"), bound.get("slot_id"),
         bound.get("task_id"), bound.get("surface")) == (
            operation, slot_id, operation, slot_id, address["task_id"], address["surface"])
        and all(not address.get(key) or bound.get(key) == address[key] for key in ("root_task_id", "review_contract"))
        and (reserved or bool(recorded) and not recorded_binding_conflicts(recorded, bound))
        and recorded_invocation_tokens(row) in (set(), {str(binding.get("pending_invocation_id") or "")}))
