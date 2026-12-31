"""The intention-ledger record of one plan ask — a narrow adapter over ``review_ledger``.

One review-ledger record per ask (``surface="intention"``): the seats the mind named (their
requested and effective route, model, effort and profile, the model the substrate observed,
their receipts and capability deltas), the retained delivery of each seat and its raw reply,
costs and custody state. It is written at dispatch (``write_intention_record``) and revised
as each seat settles (``settle_ledger_seat``); its verdict is always ``NOT_PERFORMED`` with
the reason ``intention_no_verdict_question`` — an intention is weighed by the author, never
voted on, so this adapter never asks the change/coupling reducer for a verdict. The plan
record (``plan_record``) keeps the typed projection the gate reads; the exact texts live here.
"""

from __future__ import annotations

import json
import logging
import pathlib
import re
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional

from ouroboros.review_execution_projection import requested_slot_tier
from ouroboros.tools.plan_review_runtime import slot_retrieves
from ouroboros.utils import utc_now_iso
from ouroboros.review_session_usage import plan_seat_cash

if TYPE_CHECKING:  # the ask's own types; the adapter reads their fields and imports nothing from the tool at runtime
    from ouroboros.tools.plan_ask import Participant, PreparedAsk

log = logging.getLogger(__name__)

INTENTION_SURFACE = "intention"
_LEDGER_STATUS = {"answered": "responded", "unparseable": "parse_failure", "failed": "error",
                  "pending": "pending", "not_dispatched": "not_dispatched"}


def _ledger_seat(participant: Participant, facts: Mapping[str, Any]) -> Dict[str, Any]:
    slot = participant.slot
    route = getattr(slot, "route", "api_chat")
    requested = {"route": str(getattr(route, "value", route) or ""), "model": str(slot.model), "effort": str(slot.effort or ""),
                 "profile": str(getattr(slot, "session_profile", "") or ""),
                 "delivery": "retrieving" if slot_retrieves(slot) else "packet",
                 "session_target": str(getattr(slot, "session_target", "") or ""),
                 "processing_preference": requested_slot_tier(slot),
                 "subagent_id": str(getattr(slot, "subagent_id", "") or "")}
    status = _LEDGER_STATUS.get(facts.get("status"), "pending")
    effective = {**{k: requested[k] for k in ("route", "model", "effort", "profile", "delivery")}, "verdict_method": "", "source": "requested"}
    if facts.get("applied_profile"):
        effective["profile_id"] = str(facts["applied_profile"])
    cash = plan_seat_cash(facts, route=requested["route"], model=requested["model"])
    return {
        "seat_id": participant.seat_id, "subagent_id": requested["subagent_id"], "parts": [], "additional": not participant.owner_marked,
        "host_added": participant.host_added,
        "requested": requested, "effective": effective,
        **_model_facts(requested["route"], facts, status),
        "status": status, "operation_state": str(facts.get("operation_state") or ("settled" if status in {"responded", "parse_failure"} else status)),
        "answers": {}, "parts_answered": [], "coverage": "not_asked", "capability_delta": list(facts.get("capability_delta") or []),
        "receipts": _seat_receipts(facts), "usd": cash["cost_usd"], **cash,
        "critical_count": 0, "raw_text": "", "brief_sha": "", "source_refs": [],
        "intention": {"objections": [o.get("id") for o in (facts.get("reply") or {}).get("objections") or []],
                      "withdrawn": [w.get("id") for w in (facts.get("reply") or {}).get("withdrawn") or []],
                      "parse_error": str(facts.get("parse_error") or ""), "error": str(facts.get("error") or "")},
    }


def _model_facts(route: str, facts: Mapping[str, Any], status: str) -> dict:
    from ouroboros.review_execution_projection import plan_reply_model
    from ouroboros.review_ledger import UNKNOWN

    named = plan_reply_model(route, facts) if status in ("responded", "parse_failure", "error") else ""
    return {"observed_model": named or UNKNOWN, **({"reported_model": named} if named and route != "agent_session" else {})}


def _seat_receipts(facts: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: facts[k] for k in ("profile_continuity_receipt", "auth_route_receipt", "room_read_coverage",
                                  "host_file_read_attestation", "prompt_paged")
            if facts.get(k)}


def _intention_verdict(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """No verdict question is asked of an intention: never PASS, never FAIL."""
    from ouroboros.review_execution_projection import plan_ledger_quorum
    from ouroboros.review_ledger import VERDICT_NOT_PERFORMED

    return {"aggregate": VERDICT_NOT_PERFORMED, "reason": "intention_no_verdict_question",
            "quorum": plan_ledger_quorum(rows),
            "per_row": {str(r.get("seat_id")): VERDICT_NOT_PERFORMED for r in rows}, "per_question": {}}


def write_intention_record(ctx: Any, prepared: PreparedAsk, facts_by_seat: Mapping[str, Mapping[str, Any]], *,
                           record_id: str, state_root: pathlib.Path, task_id: str,
                           revision: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """One review-ledger record per ask (``surface=intention``): seats, routes, the retained
    delivery of each seat, costs and custody. Returns ``{seat_id: delivery_ref}``. A reading of
    the request before any plan (``revision=None``) records ``plan_revision: None``."""
    from ouroboros import review_ledger as ledger
    from ouroboros.config import get_runtime_mode
    from ouroboros.plan_record import ask_subject
    from ouroboros.review_records import RECORDED_REVIEW_AUTHORITY

    revision = revision or {}
    rows, delivery_refs = [], {}
    for participant in prepared.participants:
        sid = participant.seat_id
        seat = _ledger_seat(participant, facts_by_seat.get(sid) or {"status": "pending"})
        if sid in prepared.delivery["slot_messages"] or sid in prepared.delivery["slot_session_tasks"]:
            text = (json.dumps(prepared.delivery["slot_messages"][sid], ensure_ascii=False, default=str)
                    if sid in prepared.delivery["slot_messages"] else str(prepared.delivery["slot_session_tasks"][sid]))
            ref = ledger.retain_text_source(state_root, task_id, record_id=record_id, seat_id=sid, role="prompt",
                                            part=INTENTION_SURFACE, text=text)
            seat["source_refs"].append(ref)
            delivery_refs[sid] = ref
        rows.append(seat)
    pending = ledger.counted_pending(rows)
    panel = {**ledger.panel_facts(rows), **prepared.panel, "not_reached": ledger.panel_not_reached(rows)}
    record = ledger.ReviewLedgerRecord(
        record_id=record_id, state=ledger.STATE_PENDING if pending else ledger.STATE_SETTLED, ts=utc_now_iso(), task_id=task_id,
        root_task_id=str((getattr(ctx, "task_metadata", {}) or {}).get("root_task_id") or task_id),
        review_wave_id=prepared.retry_key, surface=INTENTION_SURFACE,
        subject={"root_kind": "system_repo" if pathlib.Path(prepared.active_root) == pathlib.Path(prepared.system_root) else "active_workspace",
                 "root": str(prepared.active_root), "kind": INTENTION_SURFACE, "base": "", "head": "", "tree_sha": "", "diff_sha": "",
                 "checkout": "", "candidate_branch": "", "governance_root": str(prepared.system_root),
                 "plan_revision": revision.get("n"), "plan_ask": prepared.ask_id, "body": prepared.body},
        brief={"goal": str(revision.get("goal") or ""), "scope": ask_subject(revision.get("n"), plan=True), "parts": [],
               "author_questions": [prepared.message] if prepared.message else [],
               "checklist": {"layer": "body" if prepared.body else "core", "body_fact": "true" if prepared.body else "false",
                             "how": "plan_is_body", "checklist_hash": "", "rules_source": {"path": "docs/CHECKLISTS.md", "sha": ""}},
               "plan_ask": prepared.ask_id, "plan_revision": revision.get("n")},
        enforcement=RECORDED_REVIEW_AUTHORITY, mode=str(get_runtime_mode() or ""), panel=panel, rows=rows,
        verdict=_intention_verdict(rows), tests={"policy": "NOT_RUN", "result": ledger.UNKNOWN},
        cost=ledger.record_cost(rows),
        fingerprints={"review_contract": "", "binding": str(revision.get("content_sha256") or ""), "reuse_key": "",
                      "retry_key": prepared.retry_key})
    try:
        ledger.write_record(state_root, record)
    except Exception:
        log.warning("intention ledger record %s could not be written", record_id, exc_info=True)
    return delivery_refs


class PlanReplySourceUnavailable(OSError):
    """A reply source could not be retained or read; a free collection remains possible."""


class LedgerRevisionRefused(OSError):
    """The ledger refused a seat's outcome again; the reply Plan holds stands and a free collection repeats the revision."""


def _reply_source_write_failed(exc: Exception) -> None:
    from ouroboros.evidence_packs import evidence_read_contended
    from ouroboros.store import StoreBusy

    if evidence_read_contended(exc) or evidence_read_contended(exc.__cause__):  # a busy SQLite write arrives as EIO
        raise StoreBusy("the reply's first source write is contended", reason="contention") from exc
    raise PlanReplySourceUnavailable(f"the reply could not be retained ({type(exc).__name__})") from exc


def _producer_source_id(task_id: str, record_id: str, seat_id: str, operation: str) -> str:
    # Checkpoint filenames are bounded and normalized: hash the full coordinates before that normalization.
    key = sha256(json.dumps([task_id, record_id, seat_id, operation]).encode()).hexdigest()
    return f"plan-original-{key}"


def persist_plan_producer(write, root, request, actor, **kwargs):
    """Before publishing a masked Plan outcome, keep the exact advice as its one private reply source."""
    from ouroboros.artifacts import store_actor_source_bytes
    from ouroboros.store import StoreBusy

    record_id = (request.reconciliation_identity or {}).get("plan_record_id")
    if request.surface != "plan_review" or not record_id or actor.status != "ok" or not actor.raw_text:
        return write(root, **kwargs)
    source_id = _producer_source_id(request.task_id, record_id, actor.slot_id, actor.operation_id)

    def before_manifest(redacted):
        if not any(rule.path == "$.message.content" for rule in redacted.records):
            return {}
        stamp = getattr(actor, "_plan_original", None)
        if stamp is None:
            args = dict(category="context_checkpoints", source_id=source_id, extension="txt", data=actor.raw_text.encode("utf-8"))
            try:
                ref = store_actor_source_bytes(root, request.task_id, **args)
            except OSError as exc:
                try:
                    _reply_source_write_failed(exc)
                except StoreBusy:
                    ref = store_actor_source_bytes(root, request.task_id, **args, loose=True, fsync=True)
            stamp = actor._plan_original = {"sha256": ref["sha256"], "size": ref["size"], "chars": len(actor.raw_text)}
        return {"plan_original": stamp}  # only measured facts in the call manifest, never a private source pointer

    response = write(root, finalize_manifest=before_manifest, **kwargs)
    return {**response, **({"plan_original": stamp} if (stamp := getattr(actor, "_plan_original", None)) else {})}


def producer_answer(root, task_id, record_id, seat_id, operation, row) -> tuple[dict, str]:
    """Resolve the original from its validated producer receipt, at exactly this Plan operation's address."""
    from ouroboros.artifacts import actor_source_reference
    from ouroboros.review_ledger import read_source

    receipt = row["response_ref"]
    stamp = receipt["plan_original"]
    if (not isinstance(stamp, dict) or not re.fullmatch(r"[0-9a-f]{64}", str(stamp.get("sha256") or ""))
            or any(type(stamp.get(k)) is not int or stamp[k] <= 0 for k in ("size", "chars"))):
        raise ValueError("Invalid original Plan reply measurement")
    source = {"task_id": task_id, "seat_id": seat_id, "role": "response", "part": INTENTION_SURFACE,
              "status": "retained", "chars": stamp["chars"], "ref": actor_source_reference(
                  category="context_checkpoints", source_id=_producer_source_id(task_id, record_id, seat_id, operation),
                  data=b"", extension="txt", measured=stamp)}
    text = read_source(root, task_id, source).decode("utf-8") if receipt.get("producer_projection") else str(row.get("text") or "")
    if len(text) != stamp["chars"] or sha256(text.encode("utf-8")).hexdigest() != stamp["sha256"]:
        raise ValueError("Original Plan reply measurement mismatch")
    return source, text


def settle_ledger_seat(state_root: pathlib.Path, task_id: str, record_id: str, seat_id: str, facts: Mapping[str, Any],
                       raw_text: str = "", *, reply_ref: Optional[Dict[str, Any]] = None, masked_producer: bool = False,
                       producer_assignment: Any = None) -> tuple[Optional[Dict[str, Any]], Optional[Exception]]:
    """Preserve the reply before settling it: a source that cannot be kept raises. Returns the kept source beside the
    error of a ledger that refused this revision or lacks its record (None when nothing is owed): such a reply is safe to
    link, and its Plan row owes the revision (``settle_owed_seat``). A masked producer cannot replace the reply at collection time:
    only for that case use the same private source's loose placement if its container is busy."""
    from ouroboros import review_ledger as ledger
    from ouroboros.store import StoreBusy

    if reply_ref is None and raw_text:
        args = dict(record_id=record_id, seat_id=seat_id, role="response", part=INTENTION_SURFACE,
                    text=raw_text, on_error=_reply_source_write_failed)
        try:
            reply_ref = ledger.retain_text_source(state_root, task_id, **args)
        except StoreBusy:
            if not masked_producer:
                raise
            reply_ref = ledger.retain_text_source(state_root, task_id, **args, loose=True)

    def _mutate(payload: Dict[str, Any]) -> Dict[str, Any]:
        if producer_assignment is not None:
            ask, participant = producer_assignment
            subject = payload.get("subject") or {}
            if ((payload.get("record_id"), payload.get("task_id"), payload.get("surface"), payload.get("review_wave_id"),
                 subject.get("plan_ask"), subject.get("plan_revision")) != (
                    record_id, task_id, INTENTION_SURFACE, ask.get("retry_key"), ask.get("ask_id"), ask.get("revision"))):
                raise ledger.RecordUnchanged()  # a mismatched record cannot expose this operation's private source
        rows = [dict(r) for r in payload.get("rows") or []]
        for seat in rows:
            if str(seat.get("seat_id") or "") != seat_id:
                continue
            before = dict(seat)
            operation = str(facts.get("operation_id") or "")
            if producer_assignment is not None and (not _same_assignment(participant, seat)
                                                     or seat.get("operation_id") not in (None, "", operation)):
                raise ledger.RecordUnchanged()
            if seat.get("superseded_operation_ids") and operation != seat.get("operation_id"):
                raise ledger.RecordUnchanged()  # a seat an explicit continuation reopened takes only its successor's facts
            status = _LEDGER_STATUS.get(facts.get("status"), "pending")
            if status != "responded" and seat.get("status") == "responded" and operation == str(seat.get("operation_id") or ""):
                raise ledger.RecordUnchanged()  # an accepted reply wins over a concurrent, weaker observation
            if (status == "pending" or facts.get("continuation_return_lost")) and seat.get("status") != "pending":
                raise ledger.RecordUnchanged()  # a same-operation terminal can win while the caller loses its return
            cash = plan_seat_cash(facts, route=seat["requested"]["route"], model=seat["requested"]["model"], prior=seat)
            if facts.get("delivery_only"):
                run, ref = facts.get("delegated_run_id"), seat.get("usage_ref") or {}
                if (not producer_assignment or not operation or participant.get("operation_id") != operation
                        or participant.get("status") != "pending" or not run
                        or any(r.get("delegated_run_id") not in (None, "", run) for r in (participant, ref))):
                    raise ledger.RecordUnchanged()
                seat.update(operation_id=operation, usage_ref={**ref, "delegated_run_id": run}, usd=cash["cost_usd"], **cash)
                if seat == before:
                    raise ledger.RecordUnchanged()
                return {**payload, "rows": rows, "cost": ledger.record_cost(rows)}
            seat.update(status=status, operation_state=str(facts.get("operation_state") or seat.get("operation_state") or ""),
                        usd=cash["cost_usd"], **cash)
            # The operation, its typed stop facts and its run: what an explicit continuation is offered from.
            seat.update({key: facts[key] for key in ("operation_id", "failure_code", "reported_cause", "failure_details")
                         if facts.get(key)})
            if facts.get("delegated_run_id"):
                seat["usage_ref"] = {"delegated_run_id": str(facts["delegated_run_id"])}
            seat.pop("reported_model", None)
            seat.update(_model_facts(seat["requested"]["route"], facts, status))
            if facts.get("capability_delta"):
                seat["capability_delta"] = list(facts["capability_delta"])
            receipts = _seat_receipts(facts)
            if receipts:
                seat["receipts"] = {**dict(seat.get("receipts") or {}), **receipts}
            if facts.get("applied_profile"):
                seat["effective"] = {**dict(seat.get("effective") or {}), "profile_id": str(facts["applied_profile"])}
            seat["intention"] = {"objections": [o.get("id") for o in (facts.get("reply") or {}).get("objections") or []],
                                 "withdrawn": [w.get("id") for w in (facts.get("reply") or {}).get("withdrawn") or []],
                                 "parse_error": str(facts.get("parse_error") or ""), "error": str(facts.get("error") or "")}
            if status == "not_dispatched":
                seat["intention"].update({key: facts[key] for key in ("transport_status", "reset_at", "http_status")
                                          if facts.get(key)})
            refs = [reply_ref] if reply_ref is not None else []
            refs.extend({"role": f"observability_{role}", "part": INTENTION_SURFACE, "seat_id": seat_id,
                         "status": "observability", "ref": ref} for role in ("prompt", "response")
                        if isinstance(ref := facts.get(f"{role}_ref"), dict) and ref)
            if refs:
                seat["source_refs"] = ledger._merge_evidence(seat.get("source_refs") or [], refs)
            if seat == before:
                raise ledger.RecordUnchanged()  # the same operation was collected again with no new evidence
            break
        else:
            raise ledger.RecordUnchanged()
        payload["rows"] = rows
        payload["verdict"] = {**dict(payload.get("verdict") or {}), **_intention_verdict(rows)}
        payload["state"] = ledger.STATE_PENDING if ledger.counted_pending(rows) else ledger.STATE_SETTLED
        payload["panel"]["not_reached"] = ledger.panel_not_reached(rows)
        payload["cost"] = ledger.record_cost(rows)
        return payload

    try:
        if ledger.revise_record(state_root, record_id, _mutate) is None:
            raise LedgerRevisionRefused(f"the ask's ledger record {record_id} is missing")
    except Exception as exc:
        log.warning("intention ledger record %s could not be revised for %s", record_id, seat_id, exc_info=True)
        return reply_ref, exc
    return reply_ref, None


def settle_owed_seat(state_root: pathlib.Path, task_id: str, ask: Mapping[str, Any],
                     participant: Mapping[str, Any]) -> Dict[str, Any]:
    """Repeat the ledger revision a settled Plan row owes (``ledger_owed``), at $0 and from that row's own facts and kept
    source. Returns the plan record without the debt; a ledger that refuses again raises and the debt stays."""
    from ouroboros.plan_record import update_participant
    from ouroboros.store import StoreBusy

    seat_id = participant["seat_id"]
    _source, refused = settle_ledger_seat(state_root, task_id, ask["record_id"], seat_id, participant,
                                          reply_ref=participant.get("reply_ref"), producer_assignment=(ask, participant))
    if isinstance(refused, StoreBusy):
        raise refused  # contention keeps the after-end pass due
    if getattr(refused, "reason", "") == "contention":  # so does the ledger's own held lock
        raise StoreBusy(f"the ledger is busy for {seat_id}'s outcome", reason="contention") from refused
    if refused is not None:
        raise LedgerRevisionRefused(f"the ledger still refuses {seat_id}'s outcome") from refused
    return update_participant(state_root, task_id, ask_id=ask["ask_id"], seat_id=seat_id, retry_key=ask["retry_key"],
                              facts={"operation_id": participant.get("operation_id"), "ledger_owed": False}, expected=participant)


def recorded_intention_seats(root: Any, task_id: str, ask: Mapping[str, Any]) -> Dict[str, dict]:
    """The original ask's current ledger seats, read once by address, not by ask number or history search."""
    from ouroboros.review_ledger import load_record

    record_id, retry_key = ask.get("record_id"), ask.get("retry_key")
    if not record_id or not retry_key:
        return {}
    record = load_record(root, record_id) or {}
    subject = record.get("subject")
    if ((record.get("record_id"), record.get("task_id"), record.get("surface"), record.get("review_wave_id"))
            != (record_id, task_id, INTENTION_SURFACE, retry_key) or not isinstance(subject, dict)
            or (subject.get("plan_ask"), subject.get("plan_revision")) != (ask.get("ask_id"), ask.get("revision"))):
        return {}
    rows = record.get("rows")
    if not isinstance(rows, list):
        return {}
    seats = {row["seat_id"]: row for row in rows if isinstance(row, dict) and isinstance(row.get("seat_id"), str)}
    return seats if len(seats) == len(rows) else {}


def _same_assignment(participant: Mapping[str, Any], row: Mapping[str, Any]) -> bool:
    request, slot = row.get("requested"), participant.get("slot")
    return (isinstance(request, dict) and isinstance(slot, dict) and row.get("seat_id") == participant.get("seat_id")
            and all(request.get(k) == slot.get(k) for k in ("route", "model", "subagent_id", "session_target",
                                                         "effort", "processing_preference"))
            and request.get("profile") == slot.get("session_profile"))


def recorded_answer(root: Any, task_id: str, participant: Mapping[str, Any], row: Mapping[str, Any]) -> tuple[dict, str] | None:
    """Read a matched original response when the observability projection masked it.

    A reopened seat's former responses are historical evidence, not this operation's reply.
    An unreadable current source raises, rather than letting a projection replace accepted evidence.
    """
    from ouroboros.review_ledger import read_source

    operation, seat_id = participant.get("operation_id"), participant.get("seat_id")
    if not operation or row.get("operation_id") != operation or row.get("status") not in {"responded", "parse_failure"}:
        return None
    if not _same_assignment(participant, row) or any(operation in (value.get("superseded_operation_ids") or ())
                                                     for value in (participant, row)):
        raise ValueError("The saved intention answer belongs to a different assignment")
    for source in reversed(row.get("source_refs") or []):
        if (isinstance(source, dict) and (source.get("task_id"), source.get("seat_id"), source.get("role"),
             source.get("part"), source.get("status")) == (task_id, seat_id, "response", INTENTION_SURFACE, "retained")):
            text = read_source(root, task_id, source).decode("utf-8")
            if len(text) == source.get("chars"):
                return source, text
            break
    raise ValueError("The saved intention answer has no matching retained response")


def can_recover_initial_refusal(participant: Mapping[str, Any]) -> bool:
    """A bound or continued seat is never recovered by the initial-refusal lookup."""
    binding = participant.get("recovery_binding") or {}
    return isinstance(binding, dict) and not (binding.get("pending_invocation_id") or any(
        participant.get(key) for key in ("superseded_operation_ids", "pending_invocation_id", "delegated_run_id")))


def recorded_refusal_facts(participant: Mapping[str, Any], row: Mapping[str, Any]) -> dict:
    """Link the typed refusal for this initial assignment; a reserved address and synthetic error alone prove nothing."""
    intention = row.get("intention")
    operation = str(participant.get("operation_id") or "")
    if (row.get("status") != "not_dispatched" or row.get("operation_state") != "not_dispatched"
            or not can_recover_initial_refusal(participant) or row.get("superseded_operation_ids") or row.get("usage_ref")
            or not _same_assignment(participant, row) or not isinstance(intention, dict)
            or not isinstance(error := intention.get("error"), str) or not error
            or (operation and operation != row.get("operation_id"))):
        return {}
    sources = row.get("source_refs")
    refs = {r["role"]: r.get("ref") for r in (sources if isinstance(sources, list) else []) if isinstance(r, dict)
            and r.get("seat_id") == participant.get("seat_id") and r.get("part") == INTENTION_SURFACE
            and r.get("role") in ("observability_prompt", "observability_response")}
    return {"operation_id": str(row.get("operation_id") or ""), "operation_state": "not_dispatched",
            "status": "not_dispatched", "dispatched": False, "late_result_pending": False, "unresolved": False,
            "error": error, "not_dispatched_reason": error, "cost": row.get("usd"),
            **({"prompt_paged": True} if (row.get("receipts") or {}).get("prompt_paged") is True else {}),
            **{key: row[key] for key in ("failure_code", "reported_cause", "failure_details") if key in row},
            **{key: intention[key] for key in ("transport_status", "reset_at", "http_status") if key in intention},
            **{f"{role}_ref": refs[f"observability_{role}"] for role in ("prompt", "response")
               if isinstance(refs.get(f"observability_{role}"), dict)}}


def plan_roster_rows(ask):
    """The ask's durable roster for both checking an offer and deciding it."""
    return {p["seat_id"]: ("plan_review", {**p, "slot_id": p["seat_id"]})
            for p in ask.get("participants") or [] if p.get("seat_id")}


def held_choice_handoff(root: Any, task_id: str, participant: Mapping[str, Any]) -> str:
    """One addressed START read for a frame about a previously held choice. No proof on a read gap."""
    from ouroboros.delegate_invocation import HANDOFF_ENTERED, HANDOFF_UNSENT, start_is_unsent
    from ouroboros.plan_record import read_choice_start
    from ouroboros.store import StoreError

    try:
        start = read_choice_start(root, task_id, participant)
    except (OSError, StoreError, ValueError):
        return ""  # the prior refusal remains evidence; unreadable is not still unsent
    if start_is_unsent(start):
        return HANDOFF_UNSENT
    return HANDOFF_ENTERED if start.get("handoff") == HANDOFF_ENTERED or start.get("run_id") else ""


def lost_continuation_facts(custody, request, seat, operation, invocation_id):
    """No transport call: the exact START receipt can still prove acceptance or refusal."""
    from ouroboros.delegate_custody import invocation_record
    from ouroboros.review_dispatch import invocation_mismatch

    identity = {"task_id": request.task_id, "surface": "plan_review", "slot_id": seat, "operation_id": operation,
                "root_task_id": (request.reconciliation_identity or {}).get("root_task_id") or request.task_id}
    try:
        start = invocation_record(custody, invocation_id) or {}
    except (OSError, RuntimeError, ValueError):
        start = {}
    facts = {"operation_id": operation, "status": "pending", "continuation_return_lost": True}
    # The addressed read above selects the exact invocation; its body does not repeat the lookup key.
    if start and not invocation_mismatch(start, identity, set()):
        if start.get("state") == "started" and start.get("run_id"):
            return {**facts, "operation_state": "in_flight", "unresolved": False, "delegated_run_id": start["run_id"]}
        if start.get("state") == "failed_definite" and not start.get("run_id"):
            return {**facts, "status": "not_dispatched", "operation_state": "not_dispatched", "unresolved": False,
                    "dispatched": False, "not_dispatched_reason": "the recorded start was definitively refused"}
    return {**facts, "operation_state": "custody_lost", "unresolved": True,
            "error": "the continued participant's dispatch outcome is unknown"}


def continuation_offers(ctx, state_root, task_id, record):
    """Read checked offers and per-seat gaps, each carrying its original ask's identity."""
    from types import SimpleNamespace

    from ouroboros.delegate_custody import custody_root
    from ouroboros.review_continuation import START_UNSENT, checked_offers, stopped_plan_operation
    from ouroboros.review_ledger import load_record

    result = {"continuable_seats": [], "continuation_unavailable": []}
    for ask in record.get("asks") or []:
        stopped = [p for p in ask.get("participants") or [] if stopped_plan_operation(p)]
        if not stopped:
            continue
        ask_id = ask["ask_id"]
        try:
            held = load_record(state_root, str(ask["record_id"])) if ask.get("record_id") else None
        except (OSError, RuntimeError, ValueError):
            log.warning("plan ask %s: its ledger record is unreadable", ask_id, exc_info=True)
            held = None
        if held is None:
            result["continuation_unavailable"].extend(
                {"ask_id": ask_id, "seat_id": p["seat_id"], "operation_id": p["operation_id"],
                 "run_id": p.get("delegated_run_id", ""), "reason": "ledger_unavailable",
                 "message": "ledger_unavailable: this ask's original review record cannot be read"}
                for p in stopped if (p.get("failure_details") or {}).get("resumable") or p.get("failure_code") == START_UNSENT)
            continue
        roster = SimpleNamespace(task_id=task_id, root_task_id="", rows=plan_roster_rows(ask))
        for key, rows in checked_offers(ctx, custody_root(ctx), held, roster).items():
            result[key].extend({**row, "ask_id": ask_id} for row in rows)
    return result
