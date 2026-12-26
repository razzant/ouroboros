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
from typing import Any, Callable, List, Mapping, Optional

from ouroboros.review_execution_projection import seat_marks
from ouroboros.triad_review import (
    default_output_contract, parse_review_findings, parse_seat_answer, request_output_shape, uncounted_row,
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
        # No question was asked for a verdict: a report is its own text, and Plan's own parser reads the
        # retained reply (its decoded fields here could break the producer receipt on a lone surrogate).
        if shape not in {"report", "plan_reply"}:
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
SESSION_ANSWER_CHECKPOINT = "review_session_answer"


def call_read(read, root, **args):
    """A retained review call's read: SQLite's operational refusal (a disk I/O error, a lock) is a read gap a later
    read may close; absence, a conflict and corruption (a plain ``DatabaseError``) propagate as they are (#3813)."""
    import sqlite3

    from ouroboros.store import busy

    try:
        return read(root, **args)
    except sqlite3.OperationalError as exc:
        gap = OSError(f"The review call {args.get('call_id', '')} did not read now ({exc})")
        gap._evidence_read_contended = busy(exc, exact=True)
        raise gap from exc


def read_review_producer_receipt(root: Any, task_id: str, operation_id: str, *, wait=None) -> tuple[str, tuple] | None:
    """Check responses before errors, reusing only the exact manifest of verified nonterminal progress."""
    from ouroboros.observability import read_call_manifest, read_call_payload

    saved = (wait or {}).get("producer") or {}
    for suffix in ("response", "error"):
        args = {"task_id": task_id, "call_id": f"{operation_id}_{suffix}"}
        try:
            if saved.get("suffix") == suffix:
                manifest, refs = call_read(read_call_manifest, root, **args)
                if refs["manifest_ref"]["sha256"] == saved["manifest_sha256"]:  # a copy: its reader mutates the actor
                    return suffix, (manifest, copy.deepcopy(saved["projection"]), refs)
            return suffix, call_read(read_call_payload, root, **args)
        except FileNotFoundError as exc:
            if getattr(exc, "call_manifest_present", False):
                gap = OSError("The addressed review producer receipt has no readable body")
                gap._evidence_read_contended = getattr(exc, "_evidence_read_contended", False)
                raise gap from exc
            continue
    return None


def in_flight_progress(failure_code, usage) -> bool:
    """A receipt that holds no answer yet, whose verified state a wait may keep: a bound run's (its poll unavailable,
    or only its earlier answer owed), or a start fenced to lookup only (``review_lookup_only``)."""
    from types import SimpleNamespace

    from ouroboros.review_records import review_lookup_only

    return (failure_code == "review_poll_unavailable" or bool((usage or {}).get("earlier_answer_read_pending"))
            or review_lookup_only(SimpleNamespace(failure_code=failure_code, usage=usage)))


def keep_wait_producer(wait, suffix, refs, outcome, actor, invocation):
    """Retain only the non-voting state of verified in-flight progress (``in_flight_progress``), never a response:
    an already-bound run's few facts, or the whole actor of a start fenced to lookup only, which a pass may return as
    its seat's own. A completed receipt keeps only its identity, for a liveness check (``settled_receipt_unchanged``);
    every collection still opens its body."""
    from ouroboros.review_records import review_lookup_only

    if wait is None:
        return
    wait.pop("settled", None)
    if actor.operation_state in {"settled", "late_settled", "not_dispatched"}:
        wait["settled"] = {"suffix": suffix, "manifest_sha256": refs["manifest_ref"]["sha256"]}
    projection = None
    if actor.operation_state == "in_flight" and invocation and in_flight_progress(actor.failure_code, actor.usage):
        if review_lookup_only(actor):
            projection = {"producer_outcome": outcome, "usage": actor.usage}
        elif (invocation["state"] == "started" and invocation.get("run_id")
              and actor.usage.get("delegated_run_id") == invocation["run_id"]):
            facts = ("slot_id", "model", "status", "operation_id", "operation_state", "failure_code", "http_status",
                     "recovery_binding", "error_event_logged")
            usage = ("delegated_run_id", "pending_invocation_id", "earlier_answer_read_pending", "physical_attempt_state",
                     "stream_incomplete", "provider_status_code")
            projection = {"producer_outcome": {k: outcome[k] for k in facts if k in outcome},
                          "usage": {k: actor.usage[k] for k in usage if k in actor.usage}}
    if projection is None:
        wait.pop("producer", None)
    else:
        wait["producer"] = {"suffix": suffix, "manifest_sha256": refs["manifest_ref"]["sha256"],
                            "projection": copy.deepcopy(projection)}


def settled_receipt_unchanged(root, task_id, operation_id, wait) -> bool:
    """Whether the first producer receipt is still the completed one this wait verified: manifests only, in the
    reader's order (``read_review_producer_receipt``), so a newer response or a rewrite is read whole again."""
    from ouroboros.observability import read_call_manifest

    saved = (wait or {}).get("settled") or {}
    for suffix in ("response", "error") if saved else ():
        try:
            _manifest, refs = call_read(read_call_manifest, root, task_id=task_id, call_id=f"{operation_id}_{suffix}")
        except FileNotFoundError:
            continue
        return suffix == saved["suffix"] and refs["manifest_ref"]["sha256"] == saved["manifest_sha256"]
    return False


def owed_session_read(root, request, slot, operation_id, run_id, invocation, wait):
    """``(binding, digest, owed)`` of one attach-only read: the operation's binding, the digest of its checkpoint pinned
    before the body opens (only under a ``wait``), and which one read of that checkpoint's pair this wait already found
    owed for this run and invocation (``owe_session_read``): ``"earlier"`` beside a whole final, ``"final"`` beside a
    whole earlier answer, else "". An unchanged pass retries that read alone; the body opens again once the pair can
    settle or the manifest changes."""
    from ouroboros.review_dispatch import review_operation_binding

    binding = review_operation_binding(request, slot, operation_id)
    pinned = read_session_answer_checkpoint(root, binding, manifest_only=True) if wait is not None else None
    digest = (pinned or {}).get("manifest_sha256", "")
    bound = [digest, run_id, invocation.get("invocation_id")]
    return binding, digest, next((kind for kind in ("earlier", "final") if digest and wait.get(f"{kind}_owed") == bound), "")


def owe_session_read(wait, kind, digest, run_id, invocation):
    """Keep on ``wait`` that only the ``kind`` read of this pinned checkpoint's pair is owed (``owed_session_read``)."""
    if digest:
        wait[f"{kind}_owed"] = [digest, run_id, invocation.get("invocation_id")]


def assignment_inputs(root, task_id, operation, wait):
    """Reuse only an already verified observation projection of the same call manifest."""
    from ouroboros.observability import read_call_manifest, read_call_payload

    args = {"task_id": task_id, "call_id": f"{operation}_prompt"}
    cached = (wait or {}).get("assignment")
    if isinstance(cached, dict):
        manifest, ref = call_read(read_call_manifest, root, **args)
        if ref["manifest_ref"]["sha256"] == cached.get("manifest_sha256"):
            return manifest, cached, ref
    return call_read(read_call_payload, root, **args)


def keep_wait_assignment(wait, ref, request, recorded_slot):
    """Inputs of the free observer after the ordinary binding check, never a replay body.

    An explicit retry key is already the prompt-content identity (``_attempt_key``).
    The original bytes remain available by ref; a new producer receipt still verifies
    its original assignment before it can count. Do not copy the brief or history here.
    """
    if wait is not None and request.retry_key:
        fields = ("surface", "task_id", "retry_key", "session_root", "call_type", "resolved_wave_id",
                  "reconciliation_identity", "usage_attribution")
        wait["assignment"] = {"manifest_sha256": ref["manifest_ref"]["sha256"], "slot": recorded_slot,
                              "request": {**{key: getattr(request, key) for key in fields}, "goal": "",
                                          "policy": {key: request.policy[key] for key in
                                                     ("parts", "additional", "output_shape", "output_contract", "severity_policy")
                                                     if key in (request.policy or {})}}}


def stage_terminal_answer_candidate(root, request, slot, row, invocation, wait):
    """Failure to verify independent words does not change the official collector's pending fact."""
    wait.pop("candidate", None)
    try:
        if candidate := _terminal_answer_candidate(root, request, slot, row, invocation):
            wait["candidate"] = candidate
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        log.debug("retained terminal words could not be bound", exc_info=True)


def _terminal_answer_candidate(root, request, slot, row, invocation):
    """The exact historical run's terminal observation, independent of engine reachability."""
    from ouroboros.delegate_custody import TERMINAL_STATES
    from ouroboros.delegate_custody_current import run as custody_run
    from ouroboros.delegate_engine_claims import opted_in
    from ouroboros.review_dispatch import invocation_mismatch, recorded_invocation_tokens, review_operation_binding
    op = str(row["operation_id"])
    identity = {"operation_id": op, "task_id": request.task_id, "slot_id": slot.slot_id, "surface": request.surface,
                "root_task_id": (request.reconciliation_identity or {}).get("root_task_id") or request.task_id}
    token, run_id = invocation.get("invocation_id"), invocation.get("run_id")
    if (invocation.get("state") != "started" or not token or not run_id
            or invocation_mismatch(invocation, identity, recorded_invocation_tokens(row))
            or any(value not in (None, "", run_id) for value in (
                row.get("delegated_run_id"), (row.get("usage") or {}).get("delegated_run_id"),
                (row.get("usage_ref") or {}).get("delegated_run_id")))):
        return None
    run = custody_run(root, run_id)
    if (run is None or (run.run_id, run.task_id, run.invocation_id) != (run_id, request.task_id, token)
            or run.root_task_id not in ("", identity["root_task_id"])
            or run.review_slot_id not in ("", slot.slot_id)
            or (opted_in(invocation) and not run.daemon_store_id)
            or run.terminal_state not in TERMINAL_STATES):
        return None
    source = None
    if run.terminal_state == "succeeded":
        binding = review_operation_binding(request, slot, op)
        if checkpoint := read_session_answer_checkpoint(root, binding, manifest_only=True):
            source = {"checkpoint": {**checkpoint, "binding": binding}}
    if source is None:
        if not run.terminal_source.get("sha256") or run.terminal_source.get("task_id") not in (None, "", request.task_id):
            return None
        source = {"terminal_source": dict(run.terminal_source)}
    return {**identity, "model": slot.model, "invocation_id": token, "run_id": run_id,
            "daemon_store_id": run.daemon_store_id, "run_state": run.terminal_state, **source}


def read_terminal_answer(root, candidate):
    """Hash-checked words: prefer the run's checkpoint; an observation can keep a preview or a stop's partial. Where the
    checkpoint kept its final only as its gap, its whole earlier answer is shown, named so in its words (``answer``)
    beside that gap (``final``); where it kept both whole, the final is named ``final`` and its earlier answer rides
    beside it with its own words (``earlier_assistant_output``, ``terminal_observation_seats``): masked, voting nothing."""
    if pinned := candidate.get("checkpoint"):
        answer = read_session_answer_checkpoint(root, pinned["binding"], manifest_sha256=pinned["manifest_sha256"])
        if (answer["invocation_id"], answer["run_id"]) != (candidate["invocation_id"], candidate["run_id"]):
            raise ValueError("session answer checkpoint belongs to another invocation")
        earlier = answer.get("earlier_assistant_output") or {}
        if not earlier.get("text"):
            return answer["text"], answer["words"]
        named = {**earlier, "answer": "earlier_assistant_output"}
        if answer["text"]:
            return answer["text"], {**answer["words"], "answer": "final", "earlier_assistant_output": named}
        words = {key: value for key, value in named.items() if key != "text"}
        return earlier["text"], {**words, "final": answer["words"]}
    detail = retained_terminal_detail(root, candidate["task_id"], candidate["run_id"], candidate["run_state"],
                                      candidate["terminal_source"], require_name=True)
    if detail is None:
        return "", {}
    return output_answer_words(terminal_primary(detail)) or (
        "", {"provenance": "unavailable", "reason": "the retained terminal observation has no textual output"})


_SHOWN_AS = {"final": "Final answer: ", "earlier_assistant_output": "Earlier report: "}


def terminal_observation_seats(candidate, text, words):
    """One terminal observation's seats in its room source, each masked with its own provenance and voting nothing:
    its words, then the whole earlier answer a checkpoint kept beside a whole final, as its own seat. Each is named
    in the room (``shown_as``) by what its words are (``answer``)."""
    earlier = words.get("earlier_assistant_output")
    own = {key: value for key, value in words.items() if key != "earlier_assistant_output"}
    parts = [(text, own)]
    if isinstance(earlier, dict) and earlier.get("text"):
        parts.append((earlier["text"], {key: value for key, value in earlier.items() if key != "text"}))
    seats = []
    for shown, named in parts:
        label = _SHOWN_AS.get(named.get("answer"), "")
        seats.append({**candidate, "raw_text": shown, "words": named, **({"shown_as": label} if label else {})})
    return seats


def retained_terminal_detail(root, task_id, run_id, run_state, source, *, require_name=False):
    """Read the run's exact observation. Identity-less input remains readable for legacy explicit history only."""
    from ouroboros.artifacts import read_actor_source_bytes  # D06->D05 is lazy-only
    from ouroboros.delegate_custody_usage import run_names, summary_of

    detail = json.loads(read_actor_source_bytes(root, task_id, source))
    if isinstance(detail, dict) and summary_of(detail).get("state") == run_state:
        names = run_names(detail)
        if run_id in names or not names and not require_name:
            return detail
    return None


def terminal_primary(detail):
    """A bare terminal observation never supplies the earlier assistant answer."""
    from ouroboros.delegate_output import _without_earlier_output

    primary = detail.get("primaryOutput")
    return _without_earlier_output(primary) if isinstance(primary, dict) else primary


def read_session_answer_checkpoint(root: Any, binding: dict, *, manifest_only=False, manifest_sha256="",
                                   require_final=False) -> Optional[dict]:
    """Verify the original-answer CAS and its delivery masking apart from the parser: ``words`` is ``answer_words`` over
    the delivery its manifest bound and its recorded masks (the earlier answer likewise); a final kept as its gap reads
    ``unavailable``. A wait may pick the manifest of a whole final, a whole earlier answer or both (``manifest_only``),
    then open that digest (``manifest_sha256``). A newly kept blocker requires the final's manifest, not A alone.
    Missing is None; a moved or unread pinned copy is a gap; a foreign
    binding, an unbound delivery or an unmasked change raise."""
    from ouroboros.observability import read_call_manifest, read_call_payload

    args = {"task_id": binding["task_id"], "call_id": f"{binding['operation_id']}_{SESSION_ANSWER_CHECKPOINT}"}
    try:
        if manifest_only:
            manifest, ref = read_call_manifest(root, **args)
        else:
            manifest, answer, ref = read_call_payload(root, **args)
    except FileNotFoundError:
        if manifest_sha256:
            raise
        return None
    if (manifest.get("call_type") != SESSION_ANSWER_CHECKPOINT or manifest.get("review_operation_binding") != binding
            or manifest_sha256 and ref["manifest_ref"]["sha256"] != manifest_sha256):
        raise ValueError("original session answer binding or manifest mismatch")
    if manifest_only:
        whole = manifest.get("verified_answer") or (not require_final and manifest.get("verified_earlier"))
        return {"manifest_sha256": ref["manifest_ref"]["sha256"]} if whole else None
    earlier = answer.get("earlier_assistant_output") if isinstance(answer, dict) else None
    gap = earlier.get("official_final_unavailable") if isinstance(earlier, dict) else None
    if (not isinstance(answer, dict) or not all(isinstance(answer.get(k), str) and answer[k].strip()
                                               for k in ("run_id", "invocation_id"))
            or not isinstance(answer.get("text"), str) or not (answer["text"].strip() or gap)):
        raise ValueError("original session answer payload mismatch")
    rules = (manifest.get("redaction") or {}).get("rules")
    if earlier is not None:
        earlier = earlier_answer_words(earlier, manifest.get("verified_earlier"), rules)
    words = answer_words(manifest.get("verified_answer"), answer["text"], _text_masks(rules)) if answer["text"].strip() else {
        "provenance": "unavailable", "reason": f"the final answer could not be read whole ({gap}), so none of its words are shown"}
    return {**answer, **({"earlier_assistant_output": earlier} if earlier is not None else {}), "words": words}


def session_earlier_evidence(primary: Any) -> dict:
    """The earlier assistant turn a resolved primary output carries, as evidence and never as the answer: ``{"text"}``
    when whole, ``{"unavailable": reason}`` for the engine's or this host's named gap, ``{"unknown": reason}`` where no
    read established whether the engine has one (``catalog_unreadable``, ``no_transport``), and ``{}`` where a read did
    establish there is none. ``retry: "transient"`` marks what a later read may still fill. It carries no identity of
    its own: a stored copy is masked, so its words are named where it is read (``earlier_answer_words``)."""
    from ouroboros.delegate_output import earlier_read_retry

    if not isinstance(primary, dict):
        return {}
    retry = {"retry": "transient"} if earlier_read_retry(primary) == "transient" else {}
    if reason := primary.get("earlierAssistantOutputUnavailable"):
        return {"unavailable": str(reason), **retry}
    if "earlierAssistantOutput" in primary:
        text = complete_session_primary_text(primary["earlierAssistantOutput"])
        return {"text": text} if text else {"unavailable": "artifact_unavailable"}
    note = primary.get("earlierAssistantOutputRead")
    if isinstance(note, dict):
        return {"unknown": {"catalog": "catalog_unreadable", "transport": "no_transport"}.get(
            str(note.get("stage") or ""), "not_read"), **retry}
    return {}


def earlier_answer_words(earlier: Any, delivered: Any, rules: Any) -> dict:
    """An earlier answer as a retained reader shows it: its masked text with ``answer_words`` over its own delivery and
    the masks recorded on ``$.earlier_assistant_output.text``; a gap passes as it is. A text whose change no recorded
    masking explains raises, like the final's."""
    if not isinstance(earlier, dict):
        raise ValueError("the earlier assistant output is not an object")
    if not earlier.get("text"):
        return dict(earlier)
    masks = _text_masks(rules, "$.earlier_assistant_output.text")
    return {**earlier, **answer_words(delivered, earlier["text"], masks)}


def output_earlier_words(primary: Any) -> dict:
    """The earlier answer of a resolved primary output (an older producer's run, read without a checkpoint), masked
    as ``persist_call(keep_raw=False)`` stores it before anything shows or keeps it, with its words."""
    from ouroboros.redaction import redact_projection

    earlier = session_earlier_evidence(primary)
    if not earlier.get("text"):
        return earlier
    masked = redact_projection({"earlier_assistant_output": earlier})
    return earlier_answer_words(masked.value["earlier_assistant_output"],
                                delivered_answer(primary["earlierAssistantOutput"], earlier["text"]),
                                masked.manifest()["rules"])


def complete_session_primary_text(primary: Any) -> str:
    """A complete textual primary output, not a preview or engine summary."""
    if isinstance(primary, dict):
        primary = primary.get("text") if primary.get("truncated", False) is False else None
    return primary if isinstance(primary, str) and primary.strip() else ""


def answer_identity(text: str) -> dict[str, Any]:
    """The identity of a text, as the standard readers measure it: its UTF-8 bytes' sha256 and its characters. The
    delivery binds it before any stored copy is masked; a retained copy names its own."""
    return {"sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "chars": len(text)}


def delivered_answer(primary: Any, text: str) -> dict[str, Any]:
    """The identity of the text the engine delivered and the check its own report of the output passed, under the check's
    existing name: ``size`` or ``preview_prefix`` for a fetched full artifact
    (``delegate_output._resolve_full_primary_output``), ``untruncated`` for the engine's whole inline text. The engine
    serves text through ``redactSecrets`` and publishes no hash of the file, so a matching length, a shared prefix or an
    untruncated flag compare the text with the engine's description of the output, never with the source's bytes: the
    identity binds this delivery only (``answer_words``). A truncated preview is no delivered answer."""
    fetched = isinstance(primary, dict) and primary.get("full_fetched") is True
    if isinstance(primary, dict) and primary.get("truncated") is True and not fetched:
        raise ValueError("a truncated preview is not a delivered answer")
    checked_by = str(primary.get("verified_by") or "") if fetched else "untruncated"
    return {**answer_identity(text), "checked_by": checked_by or "unrecorded"}


def _text_masks(rules: Any, path: str = "$.text") -> list:
    """The masking rules a stored projection recorded on one answer's text (the final's by default)."""
    return sorted({str(rule.get("rule") or "") for rule in rules or []
                   if isinstance(rule, dict) and rule.get("path") == path})


def answer_words(delivered: Any, shown: str, masked: list) -> dict[str, Any]:
    """The one reading of what a retained answer's words are, from its checkpoint or from an older run's output alike.
    What the engine delivered is a ``redacted_copy`` (retained as ``redacted_run_answer``, an earlier assistant output as
    ``redacted_earlier_assistant_output``): the source's bytes are never confirmed, so ``words_identity`` stays
    ``unknown`` and no ``sha256``/``chars`` is offered as the run's own.
    ``copy_sha256``/``copy_chars`` name exactly the bytes shown and retained, after the host's own masking (``masked``:
    the stored projection's rules, empty when it changed nothing), which the retained ref and ``read_source`` repeat.
    ``checked_by`` keeps the delivery's check. A delivery bound to no recorded check, or shown words it does not explain
    (changed, no recorded masking), prove nothing."""
    delivered = delivered if isinstance(delivered, dict) else {}
    bound = {"sha256": delivered.get("sha256"), "chars": delivered.get("chars")}
    if not isinstance(bound["sha256"], str) or not bound["sha256"] or not delivered.get("checked_by"):
        raise ValueError("the answer's delivered words are not bound to a recorded check")
    shown_id = answer_identity(shown)
    unchanged = shown_id == bound
    if not (unchanged or masked):
        raise ValueError("the shown words differ from the run's delivered answer and no recorded masking explains it")
    return {"provenance": "redacted_copy", "masked": [] if unchanged else list(masked),
            "checked_by": delivered["checked_by"], "words_identity": "unknown",
            "copy_sha256": shown_id["sha256"], "copy_chars": shown_id["chars"]}


_PREVIEW_ONLY = ("only a truncated preview of this run's answer is retained: its full text is unavailable, "
                 "so none of its words are shown")


def output_answer_words(primary: Any) -> Optional[tuple[str, dict[str, Any]]]:
    """A run's retained primary output read as its answer without a checkpoint (an older producer's run):
    ``(text, words)`` with the text masked as ``persist_call(keep_raw=False)`` stores it, before anything shows or keeps
    it, and ``answer_words`` over its delivery. A truncated preview is ``("", unavailable)``: the gap is named and
    nothing of the preview is kept. No textual output is None."""
    from ouroboros.redaction import redact_projection

    raw = complete_session_primary_text(primary)
    if not raw:
        truncated = isinstance(primary, dict) and primary.get("truncated") is True
        return ("", {"provenance": "unavailable", "reason": _PREVIEW_ONLY}) if truncated else None
    masked = redact_projection({"text": raw})
    text = masked.value["text"]
    return text, answer_words(delivered_answer(primary, raw), text, _text_masks(masked.manifest()["rules"]))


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


def bound_run_answer(ctx, attempt, record, kept, seat, *, task_id, wait=None, stop=None) -> Optional[dict]:
    """A seat's run answer as explicit history shows it, under its binding and eligibility (``review_history``): what its
    record kept (``kept``: the final or the earlier answer's source) read back once, else this host's own copy, no
    gateway; None when unbound, foreign or not owed. A kept or local read that may still heal raises, so the duty stays
    owed and nothing is read from an engine or bought; a kept source that can never be read again yields to this
    host's copy. ``wait``: the duty's progress for this operation (its verified assignment), kept across passes;
    ``stop`` is asked before each read (``review_pause._StopAsked``: nothing more is read and the duty stays owed)."""
    from ouroboros.review_history import needs_original_run_answer, read_original_run_answers, run_answer_binding
    from ouroboros.review_operation import retained_original_run_answer
    from ouroboros.review_pause import _ask_stop
    from ouroboros.store import StoreError

    def halt():
        _ask_stop(stop)

    if (bound := run_answer_binding(attempt, record, record.get("subject") or {})) is None:
        return None
    halt()
    held = kept.get("original_run_answer") or {}
    if any(isinstance(part, dict) and part.get("source") for part in (held, held.get("earlier_assistant_output"))):
        rows = [dict(kept)]
        read_original_run_answers(ctx, task_id, rows, raise_unread=True, halt=halt)  # its operation and identity checked
        answer = rows[0].get("original_run_answer") or {}
        if answer and not any("source_gap" in part for part in (answer, answer.get("earlier_assistant_output") or {})):
            return answer
    elif not needs_original_run_answer(kept, seat):
        return None
    retry, contract, root_task = bound
    halt()  # before its assignment (the prompt) is read
    try:
        return retained_original_run_answer(
            ctx.drive_root, task_id=task_id, surface=seat["surface"], row=seat, retry_key=retry, local=True,
            root_task_id=root_task, review_contract=contract, wait=wait, halt=halt)
    except (OSError, TypeError, ValueError, KeyError, RuntimeError) as exc:
        if read_gap(exc) or isinstance(exc, StoreError):
            raise
        return None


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
    message = {"content": actor.raw_text, "session_transcript": transcript,
               **({"earlier_assistant_output": earlier_assistant_output} if earlier_assistant_output else {}),
               **({"session_transcript_gap": transcript_gap} if transcript_gap else {})}
    try:
        actor.response_ref = persist_plan_producer(
            persist_call, root, request, actor, task_id=request.task_id or "review", call_id=f"{actor.operation_id}_{suffix}",
            call_type=f"{request.surface}_review_collected",
            payload={"message": message, "usage": actor.usage, "error": actor.error, **producer_outcome_fields(actor)},
            manifest={"surface": request.surface, "slot_id": slot.slot_id, "collection": "attach_only_observation",
                      "producer_complete": True, "review_operation_binding": actor.recovery_binding})
    except Exception:
        log.warning("Collected review outcome could not be retained: %s", actor.operation_id, exc_info=True)
        return None  # Remain deferred: collection never advertises undurable readiness.
    return unvoted_output(actor, message)


def unvoted_output(actor, message):
    """#3813: the one owner of which masked words of its own a seat carries to its room, from the message its
    durable producer receipt kept and never written back into that receipt. A seat whose verdict the Light model read
    from a story keeps that story as its answer, Light's reading (the receipt's ``content``) after it: the saved outcome
    is what votes, and whoever opens the answer can compare the two. A seat that told its verdict in words and then gave
    the form itself (``native_transcript``) keeps both the same way. A seat that voted nothing carries a stopped run's partial output
    (``stopped_partial``), or both texts of a pair read without a combined verdict (``paired_output``: its final and
    its earlier answer, each masked whole or as its named gap, whatever method left it without one). While the
    earlier answer is still owed, the pair shows nothing yet; a final blocker's pair (``paired_final_blocker``) rides
    beside its one vote the same way, as evidence (its earlier report may name a finding that vote cannot count)."""
    from ouroboros.redaction import redact_projection

    stopped_partial(actor, message)
    usage, earlier = actor.usage, message.get("earlier_assistant_output")
    attested = isinstance(earlier, dict) and bool({"text", "unavailable"} & set(earlier)) and earlier.get("retry") != "transient"
    if usage.get("verdict_method") == "light_model_extraction" and actor.outcome:
        from ouroboros.review_records import unvoted_words

        story = str(message.get("session_transcript") or message.get("native_transcript") or "")
        if told := unvoted_words({"paired_output": {"final": {"text": story}, "earlier": earlier if attested else {}}}):
            actor.raw_text = redact_projection(
                f"{told}\n\nThe Light model read it as:\n\n```json\n{message.get('content') or ''}\n```").value
    elif actor.outcome and usage.get("verdict_method") == "strict" and message.get("native_transcript") not in (None, "", message.get("content")):
        actor.raw_text = redact_projection(message["native_transcript"]).value
    unvoted_pair = actor.status == "empty" or (usage.get("verdict_method") == "paired_final_blocker"
                                               and actor.status not in {"error", "not_dispatched"})
    if unvoted_pair and attested and not usage.get("earlier_answer_read_pending"):
        final = str(message.get("session_transcript") or "")
        usage["paired_output"] = {"votes": False, **redact_projection({
            "final": {"text": final} if final.strip() else {"gap": str(earlier.get("official_final_unavailable") or "not read whole")},
            "earlier": {"text": earlier["text"]} if earlier.get("text") else {"gap": str(earlier.get("unavailable") or "not read")},
        }).value}
    return actor


STOPPED_RUN_CODES = frozenset({"review_run_cancelled", "review_run_failed"})
STOPPED_RUN_STATES = frozenset({"failed", "cancelled", "interrupted"})  # the engine's terminal states but ``succeeded``


def stopped_run_state(usage: Any) -> str:
    """The typed terminal state its engine stopped a seat's run in (``review_run_state``); any other value is ``""``."""
    state = usage.get("review_run_state") if isinstance(usage, dict) else ""
    return state if isinstance(state, str) and state in STOPPED_RUN_STATES else ""


def unvoted_shape(seat: Mapping[str, Any]) -> str:
    """#3813: which unvoted words a seat's row may carry, as any producer projected its row. ``stopped``: a failed seat
    (``error`` or the parser's ``interrupted``; any text it has is only the run's diagnostic) whose run is recorded as
    stopped: by its code, its engine state (``stopped_run_state``: a failed run keeps the engine's own code), or the
    ``partial_output`` as ``stopped_partial`` alone writes it; an error naming none of them is no stop. ``paired``: a
    run read without a combined verdict (``empty``, or the parser's ``parse_failure`` of that empty text). Else ``""``."""
    status, raw = str(seat.get("status") or ""), str(seat.get("raw_text") or "").strip()
    usage = seat.get("usage") or {}
    partial = usage.get("partial_output")
    stopped = (seat.get("failure_code") in STOPPED_RUN_CODES or stopped_run_state(usage)
               or isinstance(partial, dict) and partial.get("partial") is True and partial.get("votes") is False)
    if stopped and status in {"interrupted", "error"}:
        return "stopped"
    if status == "empty" or status == "parse_failure" and not raw:
        return "paired"
    return ""


def room_seat_words(seat: dict[str, Any], saved: Optional[dict] = None) -> str:
    """One seat's own outcome in words, per question it was asked (the gate's own seat parser), never a verdict."""
    state, status, shape = str(seat.get("operation_state") or ""), str(seat.get("status") or ""), unvoted_shape(seat)
    # What a seat's run kept rides the source and votes nothing: a stopped run's partial output, or the final answer and
    # earlier report of a run read without a combined verdict or whose outcome stays unknown (``unvoted_output``).
    usage, held = seat.get("usage") or {}, seat.get("original_run_answer") or {}
    partial, paired = usage.get("partial_output") or {}, usage.get("paired_output") or {}
    final = (paired.get("final") or {}).get("text") or held.get("text")
    earlier = (paired.get("earlier") or {}).get("text") or (held.get("earlier_assistant_output") or {}).get("text")
    kept = ("its final answer and earlier report (no vote) are in the retained source" if final and earlier else
            "its earlier report (no vote) is in the retained source; its final answer could not be read whole" if earlier
            else "its original run output (no vote) is in the retained source" if final else "")
    # Composed once no live drain of its author can collect it: a seat with no terminal record yet is unknown.
    if state in {"pending_dispatch", "in_flight", "custody_lost"} or seat.get("late_result_pending"):  # a lost one says why
        why = " ".join(str(seat.get("reported_cause") or seat.get("error") or "").split()) if state == "custody_lost" else ""
        return f"outcome unknown ({why or 'no retained outcome'}; never sent again)" + (f"; {kept}" if kept else "")
    if state == "not_dispatched" or status == "not_dispatched":
        return "not sent"
    raw = str(seat.get("raw_text") or "")
    unknown = seat.get("failure_code") == "provider_outcome_unknown" and status == "error"
    if shape == "paired" and (paired or kept):  # its run's words were read, and no verdict was formed from them
        return ("answered without a combined verdict; " if paired or earlier else "answered without a verdict read here; ") + (
            kept or "neither its final answer nor its earlier report could be read whole")
    if seat.get("critical_findings") and (saved or {}).get("answers", {}).get("change", {}).get("verdict") == "FAIL":
        return "change FAIL; its recorded findings are in the retained source"
    if not raw.strip() or unknown or shape == "stopped":  # a failed producer; a stopped one's text is its diagnostic
        return "failed: " + (" ".join(str(seat.get("error") or raw).split()) or "no answer") + (
            "; its partial output (no vote) is in the retained source" if partial.get("text")
            else f"; its partial output could not be read ({partial['gap']})" if partial.get("gap")
            else f"; {kept}" if kept else "; its original run output was not available" if unknown else "")
    parts = tuple(seat.get("parts") or ())
    if saved is not None and saved.get("status") in {"responded", "partial"}:
        answers = {part: answer for part, answer in (saved.get("answers") or {}).items()
                   if part in (saved.get("parts") or parts) and isinstance(answer, dict)}
    elif seat.get("outcome"):
        answers = seat["outcome"].get("answers")
    else:
        answers = parse_seat_answer({**seat, "text": raw}, parts).answers if parts else None
    if not any(answer.get("status") == "responded" for answer in (answers or {}).values()):  # no paid reading forms one here
        return "answered without a verdict read here; its full answer is in the retained source"
    marks = seat_marks(saved or {"effective": usage, "status": "responded", "capability_delta": usage.get("capability_delta")})
    told = "".join(said for mark, said in (("read_by_light", "; read by the Light model from its story"),
                                           ("author_wrote_to_it", "; the work under review wrote to it meanwhile")) if mark in marks)
    return "; ".join(f"{part} {answer.get('verdict') or answer.get('status')}"
                     + (f" ({answer['critical']} critical)" if answer.get("critical") else "")
                     for part, answer in answers.items()) + told + (f"; {kept}" if paired and kept else "")  # a final blocker's pair


def uncounted_said(seat: Any, words: str) -> str:
    """The one sentence for every place that hands an author a reviewer whose answer is no vote."""
    return (f"Reviewer seat {seat} answered, but no verdict could be read from its answer, so nothing in it is counted. "
            "Read its words, kept in the review record, and weigh them yourself." if words.strip()
            else f"Reviewer seat {seat} returned an empty answer; there is nothing in it to count or to read.")


def uncounted_answers(root: Callable[[], Any], record: Mapping[str, Any], seats: Any = None) -> List[dict]:
    """What the settled seats (of ``seats``) wrote that no verdict counts, each its row with one sentence (``said``)
    and the seat's own ``words``: a whole answer without a readable verdict, as the record retained it (or the named
    gap), or the rows it stated beside its verdict that the gate could not read. The author weighs them. ``root``
    names the data root and is asked only when a saved text is read."""
    from ouroboros.review_ledger import read_source, seat_text_source

    found = []
    for row in record.get("rows") or []:
        seat = str(row.get("seat_id") or "") if isinstance(row, dict) else ""
        if not seat or (seats is not None and seat not in seats):
            continue
        if row.get("status") != "parse_failure":
            lost = [f"- {item.get('item') or '?'}: {uncounted_row(part, answer, item)}"
                    for part, answer in (row.get("answers") or {}).items() if isinstance(answer, dict)
                    for item in answer.get("discarded") or []]
            if lost:
                found.append({**row, "said": f"Reviewer seat {seat} also wrote, beside its verdict:", "words": "\n".join(lost)})
            continue
        source = seat_text_source(row) or {}
        try:
            words = ("" if source.get("status") == "empty" else "(no text of its answer was saved)" if not source
                     else read_source(root(), str(record.get("task_id") or ""), source).decode("utf-8", "replace"))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            words = f"(its saved answer could not be read: {exc})"
        found.append({**row, "said": uncounted_said(seat, words), "words": words})
    return found


def stopped_partial(actor, message):
    """#3813: a stopped run's partial words as read (or their gap) on its failed actor, masked whole, voting nothing.
    A gap a later read may still fill (``session_transcript_retry``) says so (``retry: transient``): that same read
    stays owed (``review_owner_custody.recover_stop_words``)."""
    from ouroboros.redaction import redact_projection
    words, gap = (str(message.get(key) or "") for key in ("session_transcript", "session_transcript_gap"))
    stopped = actor.failure_code in STOPPED_RUN_CODES or stopped_run_state(actor.usage)
    if stopped and actor.status == "error" and not str(actor.raw_text or "").strip() and (words.strip() or gap):
        retry = {} if words.strip() or message.get("session_transcript_retry") != "transient" else {"retry": "transient"}
        actor.usage["partial_output"] = {"partial": True, "votes": False, **retry,
                                         **redact_projection({"text": words} if words.strip() else {"gap": gap}).value}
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
