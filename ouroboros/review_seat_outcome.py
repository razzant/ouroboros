"""Contract-aware producer outcomes shared by review gates, records and cards.

The response CAS remains the durable owner. This module finalizes its interpretation
once, before publication; legacy collection uses the same saved request and parser.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict
from typing import Any, List, Mapping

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
        # Historical object-shaped assessments and prose organs retain their own contract.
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
    }
    return actor.outcome


def answer_received(usage_ctx: Any, request: Any, slot: Any) -> None:
    """The transport has returned bytes; interpretation has not completed yet."""
    from ouroboros.review_execution_projection import review_actor_progress_text

    emit = getattr(usage_ctx, "emit_progress_fn", None)
    if callable(emit):
        try:
            emit(review_actor_progress_text(request.surface, "answer_received", slot))
        except Exception:
            log.debug("review answer progress failed", exc_info=True)


def publish_seat_execution(request: Any, slot: Any, actor: Any, usage_ctx: Any, *, fallback_root: Any = None) -> None:
    """A seat publishes its actual execution when it settles, even after its drain left."""
    from ouroboros.reviewer_slot_config import record_reviewer_slot_executions

    from ouroboros.subagent_metric_events import review_execution
    try:
        review_execution(request, slot, actor, usage_ctx, fallback_root=fallback_root)
    except Exception:
        log.debug("review measurement unavailable", exc_info=True)
    try:
        record_reviewer_slot_executions(request.surface, [actor], {slot.slot_id: slot}, keep_on=usage_ctx)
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


def retain_collected_outcome(root, request, slot, actor, *, session_transcript="", session_transcript_gap="",
                             session_transcript_source="", earlier_assistant_output=None):
    """Cold observation uses the saved contract and the same durable producer receipt (an unreadable
    output's named ``session_transcript_gap``, which output the text is, ``session_transcript_source``,
    and the earlier assistant output beside it included)."""
    from ouroboros.observability import persist_call
    from ouroboros.triad_review import emit_review_run_errors

    finalize_seat_outcome(request, slot, actor)
    emit_review_run_errors(None, request, [actor], drive_root=root)
    suffix = "error" if actor.status == "error" else "response"
    beside = {"earlier_assistant_output": earlier_assistant_output, "session_transcript_gap": session_transcript_gap,
              "session_transcript_source": session_transcript_source}
    try:
        actor.response_ref = persist_call(
            root, task_id=request.task_id or "review", call_id=f"{actor.operation_id}_{suffix}",
            call_type=f"{request.surface}_review_collected",
            payload={"message": {"content": actor.raw_text, "session_transcript": session_transcript,
                                 **{key: value for key, value in beside.items() if value}}, "usage": actor.usage,
                     "error": actor.error, "producer_outcome": {k: v for k, v in asdict(actor).items()
                         if k not in {"raw_text", "usage", "prompt_ref", "response_ref"}}},
            manifest={"surface": request.surface, "slot_id": slot.slot_id, "collection": "attach_only_observation",
                      "producer_complete": True, "review_operation_binding": actor.recovery_binding})
    except Exception:
        log.warning("Collected review outcome could not be retained: %s", actor.operation_id, exc_info=True)
        return None  # Remain deferred: collection never advertises undurable readiness.
    return actor


def owed_cold_receipt(payload: Any, run_id: str, token: str) -> tuple[Any, dict, list]:
    """What a producer receipt's ``payload`` names of its run's earlier answer (``earlier_assistant_output``, as saved)
    and, for a verified receipt this module wrote for a cold collection (``review_operation._attach_only_run``, which
    reads ``run_id`` as invoked by ``token``; an older collector's receipt has the same fields) while that answer is
    still owed (``retry: transient``), the identity of its whole primary-output final as that collector measured it
    before any masking (``verdict_provenance``'s ``raw_transcript_chars``/``raw_transcript_sha256``; ``same_final``)
    and the attempts it read, each named (``attempt_ids``); ``{}`` and ``[]`` for any other receipt, for one that knew
    no attempt or kept no such identity: none is inferred from their absence, nor from the kept words, which one store
    masks and another keeps raw. A collector that read the final from its answer checkpoint measured that masked copy
    there, never the delivery; its receipt keeps the delivery the checkpoint bound (``verified_answer``, in
    ``answer_identity``'s form), and that identity is the final's here. An older such receipt keeps none: its masked
    measure matches no final its masking changed, so its saved words and gap stand."""
    message = (payload or {}).get("message") or {}
    usage = (payload or {}).get("usage") or {}
    owed, provenance = message.get("earlier_assistant_output"), usage.get("verdict_provenance")
    provenance = provenance if isinstance(provenance, dict) else {}
    final = {key: provenance.get(key) for key in ("raw_transcript_chars", "raw_transcript_sha256")}
    attempts = attempt_ids(usage.get("attempt_execution"))
    delivered = usage.get("verified_answer", {})
    if (not isinstance(owed, dict) or owed.get("retry") != "transient" or not message.get("session_transcript")
            or message.get("session_transcript_source") != "primary_output" or provenance.get("raw_transcript_gap")
            or type(final["raw_transcript_chars"]) is not int or final["raw_transcript_chars"] <= 0
            or not isinstance(final["raw_transcript_sha256"], str) or len(final["raw_transcript_sha256"]) != 64
            or not attempts or not run_id or not token or usage.get("collection") != "attach_only_observation"
            or (usage.get("delegated_run_id"), usage.get("invocation_id")) != (run_id, token)
            or not isinstance(delivered, dict) or delivered and not _delivery_identity(delivered)):
        return owed, {}, []
    return owed, _delivery_identity(delivered) or final, attempts


def _delivery_identity(delivered: dict) -> dict:
    """A recorded delivery's ``answer_identity`` (``sha256``/``chars``) when it is whole and bound to a check, else
    ``{}``."""
    identity = {key: delivered.get(key) for key in ("sha256", "chars")}
    whole = (type(identity["chars"]) is int and identity["chars"] > 0 and isinstance(identity["sha256"], str)
             and len(identity["sha256"]) == 64 and isinstance(delivered.get("checked_by"), str)
             and bool(delivered["checked_by"]))
    return identity if whole else {}


def same_final(primary: Any, final: dict) -> bool:
    """Is ``primary``'s whole text, as the engine serves it and before any masking, the final whose identity a cold
    receipt recorded (``owed_cold_receipt``), measured as that identity was measured: a bound delivery as
    ``answer_identity`` (strict UTF-8; a text it cannot encode was never one), a collector's own reading as
    ``transcript_provenance`` (UTF-8 with replacement). Both are the text's characters and its UTF-8 bytes' sha256,
    neither normalizes spacing, and they agree on every text the strict one measures."""
    from ouroboros.review_session_custody import answer_identity, complete_session_primary_text
    from ouroboros.review_verdict_extraction import transcript_provenance

    text = complete_session_primary_text(primary)
    if not (text and final):
        return False
    if "sha256" in final:
        try:
            return answer_identity(text) == final
        except UnicodeEncodeError:
            return False
    return transcript_provenance(text) == final


def owed_run(gateway: Any, run_id: str, attempts: list, timeout_sec: Any = None) -> dict:
    """``run_id`` as its one GET (``gateway.get_run``) answers now, while that answer names it positively and shows the
    named ``attempts`` the run's cold receipt read (``owed_cold_receipt``); ``{}`` for an answer that names no run,
    another run or other attempts. Read only: nothing is sent, started or kept, and no earlier answer is asked."""
    from ouroboros.delegate_custody_usage import run_names

    detail = gateway.get_run(run_id, timeout_sec=timeout_sec)
    named = isinstance(detail, dict) and run_id in run_names(detail)
    return detail if named and attempts and attempt_ids(detail.get("attemptExecution")) == attempts else {}


def attempt_ids(rows: Any) -> list:
    """The attempt ids of a run's ``attemptExecution``, in order; ``[]`` where it names none or a row names no id."""
    ids = [row.get("attemptId") if isinstance(row, dict) else None for row in rows] if isinstance(rows, list) else []
    return ids if all(isinstance(i, str) and i.strip() for i in ids) else []


def ensure_producer_prompt(root, request, slot, actor):
    """An exception outside slot preparation still retains its exact assignment."""
    from ouroboros.observability import persist_call, read_call_payload

    call_id = f"{actor.operation_id}_prompt"
    try:
        return read_call_payload(root, task_id=request.task_id or "review", call_id=call_id)[2]
    except FileNotFoundError:
        return persist_call(root, task_id=request.task_id or "review", call_id=call_id,
                            call_type=f"{request.surface}_review_prompt",
                            payload={"request": asdict(request), "slot": asdict(slot)},
                            manifest={"surface": request.surface, "slot_id": slot.slot_id,
                                      "review_operation_binding": actor.recovery_binding})
