"""Reads one saved start of a delegated run: who made it, its request body, runs and decisions, and names what is
missing.

Delegated invocation identity and the canonical first-request projection.

The custody facade re-exports these readers; the chain oracle stays independent
of the store reducer so imports and live publication can be compared directly.
Projections keep FIRST request (including definite refusals), LAST STARTED, the command state the
read that first bound it validated (``bound_facts``) and first request per operation/slot, ordered by
outbox ordinal; import preserves completeness.
Legacy reads require the indexed original request and one provable start, otherwise
legacy_gap, without chain replay. delegate_custody_current.rebuild repairs quiescent roots.
Review reconciliation, producer validation, commit collection and session retries share
this reader; review_custody_legacy_gap forbids replacement sends, including skill review.
Unknown controller custody defers collection (tests/test_review_invocation_current.py).
"""
from __future__ import annotations

import copy
import json
from typing import Any, Dict, List, Mapping, Optional

from ouroboros._usage_rows import REVIEW_ATTRIBUTION_KEYS

INVOCATIONS = "custody_invocations"
OPERATIONS = "custody_operation_invocations"
EVENTS = "custody_event_ordinals"
ORDINAL = "custody_append_ordinal"
COMPLETE = "custody_invocations_complete"
LEGACY_GAP = "legacy_gap"
QUEUED_WITHOUT_RUN_ID = "queued_without_run_id"  # an entered start returned before giving the host a run address
# A newly selected review Continue's START is recorded ``unsent``; START_HANDOFF, written right before its first
# transport call, moves it to ``entered`` and never back. No ``handoff`` (any other start, an older row) is unknown.
HANDOFF_UNSENT, HANDOFF_ENTERED = "unsent", "entered"
# A later START_REQUESTED of the same start is a replay's, durable before that replay may be sent
# (``delegate_unsent_start.unsent_admits``). An older body's sweep recorded only what became of its own, and of some sends
# only the engine tells: it says that it accepted the start (``replay_outcome``).
REPLAYED = "replay_requested"
# A START that creates only through its engine's start claim records ``MODE``; the claim it saved before that create
# (ENGINE_CLAIM, first one only, while pending) is ``CLAIM`` (``delegate_engine_claims``).
MODE, CLAIM = "settles_by_claim", "engine_claim"
CLAIM_SENDER = "engine_claim_sender"
CLAIM_RETURNED = "engine_claim_send_returned"
RECEIPT = "engine_claim_receipt"
CLAIM_FAILURE = "engine_claim_failure"  # preceding admission or transport failure, not the engine's settlement
# An after-end answer whose ``request`` is only the credit gate, or its verified absence, of an unbound start
# (``_pending_review_wire``).
PENDING_PROJECTION = "pending_request_projection"


def start_is_unsent(record: Mapping[str, Any]) -> bool:
    """Handoff proof on an already-read START; callers establish its identity."""
    return ((record.get("state"), record.get("handoff")) == ("pending", HANDOFF_UNSENT)
            and record.get(CLAIM) is None and not record.get("run_id"))


NOTHING_RAN = "This reviewer's start closed without a run."  # any definite end without a receipt


def never_entered(record: Mapping[str, Any]) -> bool:
    """A reserved START no sender entered, whether it still waits or was given up since: nothing of it was ever sent."""
    return (record.get("handoff") == HANDOFF_UNSENT and record.get("state") in {"pending", "failed_definite"}
            and RECEIPT not in record and not record.get("run_id"))


def sealed_later(record: Mapping[str, Any]) -> bool:
    """The engine refused a claim issued only after this start's plain create (``delegate_accepted.decide_unclaimed``):
    nothing of the start was alive then, and a request of it still on its way is refused, but that it never ran is not
    proven."""
    return (record.get(RECEIPT) or {}).get("status") == "refused" and MODE not in record and CLAIM not in record


def replay_outcome(event: Mapping[str, Any]) -> bool:
    """A sweep sent this start again and its answer proved nothing, or the engine said that it had accepted an old start whose
    run is not bound (``delegate_unsent_start``; a review's own lookup keeps only the reason, for its panel's rules): a run
    may be at work, in whichever store was asked. Before 7.10.2 a sweep took the refusal of its replay for the start's
    definite end and said so in two rows, either of which may be the only one that was kept."""
    from ouroboros.delegate_custody import RECONCILED, START_FAILED, START_LOOKED_UP

    kind, reason = event.get("type"), str(event.get("reason") or "")
    return (kind == START_FAILED and reason.startswith("recovery_refused_")
            or kind == RECONCILED and (event.get("action") in ("recovery_unreachable", "recovery_pending", "invocation_retired")
                                       or reason == "start_refusal_unproven")
            or kind == START_LOOKED_UP and bool(event.get("claim_resolution") or event.get("accepted_start_lookup")))


def operation_key(operation_id: str, slot_id: str) -> str:
    return json.dumps([operation_id, slot_id], ensure_ascii=False)


def event_ordinal(txn, event: dict) -> int:
    """The event's durable place in the serialized custody commits, never its clock.

    ``custody_event_ordinals`` also deduplicates repeated imports and publications.
    """
    prior = txn.get_row(EVENTS, str(event.get("event_id") or "")) if event.get("event_id") else None
    return int(prior["ordinal"]) if prior else max(int(txn.meta(ORDINAL) or 0) + 1,
                                                 int(event.get("custody_ordinal") or 0))


def bound_runs(txn, invocation_id: str) -> dict:
    # Spell out the predicate of the partial index; equality alone cannot use it.
    return txn.custody_rows("invocation_id<>'' AND invocation_id=?", (invocation_id,))


def advance(record: dict, event: dict, ordinal: int) -> dict:
    """Invocation transition; the independent ``rows=`` oracle below defines its meaning."""
    from ouroboros.delegate_custody import (ENGINE_CLAIM, ENGINE_CLAIM_OBSERVED, ENGINE_CLAIM_RETURNED, START_REQUESTED, STARTED,
                                            START_FAILED, START_UNSENT, START_RISK_ACCEPTED)

    record = dict(record or {"state": "pending", "run_id": ""})
    kind = event.get("type")
    record = _handoff(record, event)
    if record.get("request") and (kind == START_REQUESTED or replay_outcome(event)):
        record[REPLAYED] = True
    elif kind == START_REQUESTED:
        record.update(request=dict(event), request_ordinal=ordinal)
        if event.get(MODE) is True:
            record[CLAIM] = None  # explicit: a newly admitted claim-mode request has not saved a claim
    elif kind == START_RISK_ACCEPTED and record.get("request") and record["state"] == "pending":
        decisions = dict(record.get("resume_decisions") or {})
        decisions[event["resuming_task_id"]] = event["decision"]
        record["resume_decisions"] = decisions
    elif kind == ENGINE_CLAIM and record["state"] == "pending" and CLAIM in record and record[CLAIM] is None:
        record.update(claim_facts(event))
        if CLAIM_SENDER in event:
            record[CLAIM_SENDER] = copy.deepcopy(event[CLAIM_SENDER])
    elif kind in (ENGINE_CLAIM_OBSERVED, ENGINE_CLAIM_RETURNED) and record["state"] == "pending" and CLAIM in record:
        record.update(claim_facts(event))
    elif kind == STARTED:
        record.update(state="started", run_id=str(event.get("run_id") or ""), started_ordinal=ordinal)
        if event.get("accepted_start_state") and not record.get("accepted_start_state"):  # the first binding read's
            record["accepted_start_state"] = str(event["accepted_start_state"])
    # Not an ``elif``: an older sweep's definite refusal of its replay marks the start and still ends it.
    if kind in (START_UNSENT, START_FAILED) and event.get("definite") is True and record["state"] != "started":
        if not (kind == START_FAILED and event.get("pre_admission_rejected") is True
                and (record["state"] != "pending" or not record.get("request") or record.get("resume_decisions"))):
            record["state"] = "failed_definite"
            if RECEIPT in event:
                record.update(claim_facts(event))
    return record


def _handoff(record: dict, event: dict) -> dict:
    """The one-way handoff fact (``HANDOFF_UNSENT``): only the FIRST request may open it, any START_HANDOFF closes it."""
    from ouroboros.delegate_custody import START_HANDOFF, START_REQUESTED

    if event.get("type") == START_HANDOFF:
        return {**record, "handoff": HANDOFF_ENTERED,
                **({CLAIM_SENDER: event[CLAIM_SENDER]} if CLAIM_SENDER in event and not record.get(CLAIM_SENDER) else {})}
    if (event.get("type") == START_REQUESTED and not record.get("request") and "handoff" not in record
            and event.get("handoff") == HANDOFF_UNSENT):
        return {**record, "handoff": HANDOFF_UNSENT}
    return record


def legacy_record(txn, invocation_id: str, bound: Optional[dict] = None) -> Optional[dict]:
    """Named legacy path: only this invocation's stored facts, never the event chain.

    One STARTED and a retained original request suffice (including the F1 refusal).
    Multiple starts without ordinals, missing request facts or conflicting requests
    cannot prove the fold's answer and stay explicitly ``legacy_gap`` until repair.
    """
    requested = txn.get_row("custody_open", f"invocation:{invocation_id}")
    refused = txn.get_row("custody_refused", invocation_id)
    bound = bound_runs(txn, invocation_id) if bound is None else bound
    if not (requested or refused or bound):
        return None
    requests = [row["request"] for row in (requested, refused) if row and row.get("request")]
    requests.extend(facts["request_event"] for facts in bound.values() if facts.get("request_event"))
    gap = {"state": LEGACY_GAP, "run_id": "", "reason": "invocation_request_missing"}
    if not requests:
        return gap
    if any(request != requests[0] for request in requests[1:]):
        return {**gap, "reason": "original_request_unknown"}
    request = requests[0]
    started = {rid: facts for rid, facts in bound.items()
               if facts.get("started_ts") or facts.get("_invocation_started_ordinal")}
    if len(started) > 1 and not all(row.get("_invocation_started_ordinal") for row in started.values()):
        return {**gap, "request": request, "reason": "last_started_order_unknown"}
    if bound and not started:
        return {**gap, "request": request, "reason": "start_facts_missing"}
    rid = max(started, key=lambda key: started[key].get("_invocation_started_ordinal", 0)) if started else ""
    return {"request": request, **decision_facts(requested or {}),
            "state": "started" if rid else "failed_definite" if refused else "pending",
            "run_id": rid}


def decision_facts(record):
    return {"resume_decisions": copy.deepcopy(record["resume_decisions"])} if record.get("resume_decisions") else {}


def claim_facts(record):
    return {key: copy.deepcopy(record[key]) for key in (CLAIM, CLAIM_RETURNED, RECEIPT, CLAIM_FAILURE) if key in record}


def handoff_facts(record):
    return {"handoff": record["handoff"]} if record.get("handoff") in (HANDOFF_UNSENT, HANDOFF_ENTERED) else {}


def bound_facts(record):
    """The command state the read that first bound this invocation validated (its lookup's ``state``, on the STARTED
    row it wrote): that store's answer when it bound, neither custody's terminal record nor a settlement."""
    return {"accepted_start_state": record["accepted_start_state"]} if record.get("accepted_start_state") else {}


def reduce_event(txn, event: dict, ordinal: int) -> Optional[dict]:
    from ouroboros.delegate_custody import (ENGINE_CLAIM, ENGINE_CLAIM_OBSERVED, ENGINE_CLAIM_RETURNED, START_REQUESTED, STARTED,
                                            START_FAILED, START_UNSENT, START_RISK_ACCEPTED, START_HANDOFF)

    iid, kind = str(event.get("invocation_id") or ""), event.get("type")
    if kind == START_REQUESTED:
        key = operation_key(str(event.get("operation_id") or ""), str(event.get("slot_id") or ""))
        if txn.get_row(OPERATIONS, key) is None:
            txn.put_row(OPERATIONS, key, {"invocation_id": iid, "request_ordinal": ordinal})
    if not iid or not (kind in (START_REQUESTED, STARTED, START_FAILED, START_UNSENT, START_RISK_ACCEPTED, START_HANDOFF,
                                ENGINE_CLAIM, ENGINE_CLAIM_OBSERVED, ENGINE_CLAIM_RETURNED) or replay_outcome(event)):
        return None
    record = txn.get_row(INVOCATIONS, iid)
    if record is None:
        record = legacy_record(txn, iid)
        if record and record["state"] == LEGACY_GAP:
            record["legacy_gap"] = record["reason"]
    record = advance(record, event, ordinal)
    txn.put_row(INVOCATIONS, iid, record)
    return record


def _read(txn, invocation_id: str, *, bound: Optional[dict] = None) -> Optional[dict]:
    record = txn.get_row(INVOCATIONS, invocation_id)
    if bound is None:
        bound = bound_runs(txn, invocation_id)
    # A rollback writer knows neither the invocation row nor the new run fact.
    # Its addressed rows remain usable only when the legacy path can prove the answer.
    if (record is None or any(facts.get("started_ts") and not facts.get("_invocation_started_ordinal")
                              for facts in bound.values()) or record.get("state") == "pending"
            and txn.get_row("custody_open", f"invocation:{invocation_id}") is None):
        legacy = legacy_record(txn, invocation_id, bound)
        return {**legacy, **decision_facts(record or {})} if legacy else None
    if record.get("legacy_gap"):
        return {**record, "state": LEGACY_GAP, "reason": record["legacy_gap"], "run_id": ""}
    return record


def snapshot(root, invocation_ids):
    """First request and bound runs of only these invocations, in one current custody read.

    No request bodies, sibling history or proof cache. A missing or legacy-gap row stays in the
    result so a carried address cannot mistake it for closed custody.
    """
    from ouroboros import store

    with store.open_store(root, write=False) as txn:
        result = {}
        for iid in invocation_ids:
            bound = bound_runs(txn, iid)
            result[iid] = (_read(txn, iid, bound=bound), bound)
        return result


def _answer(root, record: Optional[dict], request_facts, *, wait=None, invocation_id="") -> Optional[dict]:
    if record is None:
        return None
    if record["state"] == LEGACY_GAP:
        return {"state": LEGACY_GAP, "run_id": "", "reason": record["reason"]}
    if not record.get("request"):
        return None  # A complete modern fold without REQUESTED has no invocation.
    start = record["request"]
    if wait is None:
        facts = request_facts(root, start)
    else:
        from ouroboros.delegate_engine_claims import closed_result

        # After the end a bound reviewer answers with its verified wire facts and an unbound start with its original
        # envelope; a body that cannot be read now stays owed (``_owed_body``) unless a claim already closed.
        wire, projected = ..., False
        if (record["state"] == "started" and record["run_id"]
                and invocation_id and start.get("invocation_id") == invocation_id):
            wire = _bound_review_wire(root, start, record["run_id"], wait)
        elif record["state"] == "pending" and not (start.get(MODE) is True and closed_result(record)):
            wire, projected = _pending_review_wire(root, start, wait, unsent=start_is_unsent(record))
        facts = {**_request_facts(root, start, wire=wire), **({PENDING_PROJECTION: True} if projected else {})}
    return {**facts, **decision_facts(record), **claim_facts(record), **handoff_facts(record),
            "state": record["state"], "run_id": record["run_id"], **bound_facts(record)}


def read(root, invocation_id: str, request_facts, *, wait=None, txn=None) -> Optional[dict]:
    """Read one START, optionally in the caller's transaction on this same store."""
    if txn is not None:
        return _answer(root, _read(txn, invocation_id), request_facts, wait=wait, invocation_id=invocation_id)
    from ouroboros import store

    with store.open_store(root, write=False) as txn:
        record = _read(txn, invocation_id)
    return _answer(root, record, request_facts, wait=wait, invocation_id=invocation_id)


def operation_record(root, operation_id: str, slot_id: str, *, run_id: str = "", wait=None) -> Optional[dict]:
    """The first matching REQUESTED in chain order, addressed by (operation, slot). With ``run_id``, an index that
    has no answer (absent row, or a store older than the index) yields the start that run was bound by instead;
    whose start that is, the caller proves (``review_operation.stopped_review_start``)."""
    from ouroboros import store

    with store.open_store(root, write=False) as txn:
        complete = txn.meta(COMPLETE)
        first = txn.get_row(OPERATIONS, operation_key(str(operation_id), str(slot_id))) if complete else None
        iid = str((first or {}).get("invocation_id") or "") or (
            str((txn.custody_row(str(run_id)) or {}).get("invocation_id") or "") if run_id else "")
        if not complete and not iid:
            return {"state": LEGACY_GAP, "run_id": "", "reason": "request_order_not_backfilled"}
        record = _read(txn, iid) if iid else None
    answer = _answer(root, record, _request_facts, wait=wait, invocation_id=iid)
    return {**answer, "invocation_id": iid} if answer is not None else None


def read_review_invocation(root, operation_id, slot_id, token, wait, *, strict=False):
    """An after-end wait permits a verified bound-run projection, and keeps an unreadable START owed; ``strict`` keeps
    it owed without a wait too (its whole envelope), never ``request: None`` for a source that is busy now."""
    if not token:
        return operation_record(root, operation_id, slot_id, wait=wait)
    if wait is not None:
        record = read(root, token, _request_facts, wait=wait)
    else:
        record = read(root, token, _owed_facts) if strict else invocation_record(root, token)
    return {**record, "invocation_id": token} if record is not None else None


def invocation_state(drive_root, invocation_id):
    """``invocation_record``'s answer without the START body: identity, state, run, handoff, decisions and claim facts.
    A plan reads this; whoever then acts on a start reads its whole record (``invocation_record``) under its own lock."""
    return read(drive_root, invocation_id, _start_identity) if invocation_id else None


def _start_identity(_root, start):
    return {key: str(start.get(key) or "") for key in ("task_id", "root_task_id", "surface", "slot_id", "operation_id")}


def _owed_facts(root, start):
    return _request_facts(root, start, wire=_owed_body(root, start))


def _owed_body(root, start):
    """After the end a START body that cannot be read now stays owed: typed unavailability, an ordinary I/O failure,
    or typed contention as a busy ``EvidenceUnavailable`` (each an ``OSError``, which every collector defers), never
    an unrecorded request. Only an absent or corrupt body answers None."""
    from ouroboros.delegate_pending import request_body
    from ouroboros.evidence_packs import EvidenceUnavailable

    try:
        return request_body(root, start, raise_unavailable=True, raise_retryable=True)
    except OSError:
        raise
    except Exception as exc:  # only typed contention leaves ``request_body`` here
        raise EvidenceUnavailable("evidence_unavailable: the start body's source is busy", reason="busy") from exc


def _source(start):
    """The exact referenced START source a wait may bind a verified fact to; None for an inline or undigested body."""
    ref, inline = start.get("request_ref"), start.get("request")
    if (isinstance(inline, dict) and inline or not isinstance(ref, dict)
            or not isinstance(ref.get("sha256"), str) or len(ref["sha256"]) != 64):
        return None
    identity = {key: start.get(key) for key in ("invocation_id", "task_id", "root_task_id", "surface", "slot_id", "operation_id")}
    identity.update(source_sha256=ref["sha256"], source_kind=ref.get("kind"), source_size=ref.get("size"),
                    source_encoding=ref.get("encoding"))
    return identity


def _pending_review_wire(root, start, wait, *, unsent):
    """An unbound start's whole envelope, ``(body, False)``. Of a referenced credit start a pass read whole, the wait
    keeps only that this exact source asked for credit (``wait["credit_start"]``, no body): a later pass of the same
    wait answers the credit gate alone, ``({"creditApproval": None}, True)``. Of a claim-mode start without credit
    (a subscription reviewer) it keeps that verified absence (``"credit": False``), answered as ``({}, True)``: its
    claim observation needs no other field. A START still ``unsent`` now (``start_is_unsent``, the current record,
    never its frozen request row) keeps its whole body for its own reader. Its claim and receipt are read fresh beside
    it. A legacy lookup reads the envelope only once its engine answers
    (``review_state_custody.lookup_recorded_continuation_start``); a claim binds only from the store's own START
    (``delegate_engine_claims.settle_saved``)."""
    source = _source(start)
    kept = wait.get("credit_start") or {}
    if source is not None and kept.get("source") == source:
        return ({"creditApproval": None} if kept.get("credit", True) else {}), True
    body = _owed_body(root, start)
    if source is not None and isinstance(body, dict) and "creditApproval" in body:
        wait["credit_start"] = {"source": source}
    elif source is not None and isinstance(body, dict) and body and start.get(MODE) is True and not unsent:
        wait["credit_start"] = {"source": source, "credit": False}
    return body, False


def _bound_review_wire(root, start, run_id, wait):
    """Keep the verified schema, route and credit fields of a started reviewer, never its submission body. A body that
    cannot be read now stays owed (``_owed_body``): an answer is never read without the schema it was asked for."""
    from ouroboros.delegate_custody_current import run
    from ouroboros.delegate_engine_claims import opted_in

    identity = _source(start)
    if identity is None:
        return _owed_body(root, start)
    entry = run(root, run_id)
    if (entry is None or (entry.run_id, entry.task_id, entry.invocation_id) != (run_id, start["task_id"], start["invocation_id"])
            or (opted_in(start) and not entry.daemon_store_id)):
        return _owed_body(root, start)  # insufficient local binding: the whole body
    identity.update(run_id=run_id, daemon_store_id=entry.daemon_store_id)
    saved = wait.get("wire") or {}
    if saved.get("source") == identity:
        return saved["body"]
    body = _owed_body(root, start)
    if body:
        wire = {"outputSchema": body.get("outputSchema", {}), **{key: body[key] for key in
                ("harnesses", "creditApproval") if key in body}}
        wait["wire"] = {"source": identity, "body": wire}
        return wire
    return body  # unverified input is not cached as a known omission


def invocation_record(drive_root: Any, invocation_id: str, *,
                      rows: Optional[List[Dict[str, Any]]] = None) -> Optional[Dict[str, Any]]:
    """One invocation's durable fate: who requested it, the EXACT body it sent,
    the resources that attempt bound, and how it resolved.
    ``state`` is ``pending`` (requested, unbound, no definite refusal). A recorded
    ``resume_decisions`` entry restricts every retry to lookup. ``started`` means a run bound to it
    and the caller can wait on its ``run_id``. ``failed_definite`` closes a proven
    unsent or definitely refused start.
    ``request`` is the canonical POST body recorded before the wire attempt: a retry
    replays THESE bytes, never a re-derivation, because the engine's replay match
    digests the request and answers a same-key-different-digest POST with 409
    ``idempotency_conflict``.
    ``route``, ``project_id``, ``project_owned`` and ``idempotency_key`` are the
    attempt facts that never ride the wire, read from the FIRST request row — the
    minting — because the invocation stores its facts ONCE and a retry replays them.
    A retry that re-derived any of these from the current route/model/workspace
    context wrote a durable record contradicting the body it actually POSTed.
    First-request lineage, usage attribution (category/source/skill/wave/slot),
    and isolation facts are likewise replayed rather than re-derived.
    ``rows`` folds a caller's chain snapshot; otherwise an addressed store row
    retains the first request and last STARTED. Legacy rows use ``legacy_record``;
    insufficient stored evidence returns ``legacy_gap``, never an absent run.
    """
    from ouroboros.delegate_custody import START_REQUESTED, STARTED, START_FAILED, START_UNSENT, START_RISK_ACCEPTED, _unique_rows
    from ouroboros.delegate_custody import ENGINE_CLAIM, ENGINE_CLAIM_OBSERVED, ENGINE_CLAIM_RETURNED, START_HANDOFF

    target = str(invocation_id or "").strip()
    if not target:
        return None
    if rows is None:
        from ouroboros.delegate_custody_current import invocation

        return invocation(drive_root, target, _request_facts)
    found: Optional[Dict[str, Any]] = None
    state, run_id, handoff, bound = "pending", "", "", {}
    for row in _unique_rows(rows):
        if str(row.get("invocation_id") or "") != target:
            continue
        kind = str(row.get("type") or "")
        if kind == START_HANDOFF:
            handoff = HANDOFF_ENTERED
        elif kind == START_REQUESTED and found is None:
            found = _request_facts(drive_root, row)
            if row.get(MODE) is True:
                found[CLAIM] = None
            handoff = handoff or (HANDOFF_UNSENT if row.get("handoff") == HANDOFF_UNSENT else "")
        elif kind == START_RISK_ACCEPTED and found is not None and state == "pending":
            found.setdefault("resume_decisions", {})[row["resuming_task_id"]] = row["decision"]
        elif kind == ENGINE_CLAIM and found is not None and state == "pending" and found.get(CLAIM, ...) is None:
            found.update(claim_facts(row))
        elif kind in (ENGINE_CLAIM_OBSERVED, ENGINE_CLAIM_RETURNED) and found is not None and state == "pending":
            found.update(claim_facts(row))
        elif kind == STARTED:
            state, run_id, bound = "started", str(row.get("run_id") or ""), bound or bound_facts(row)
        elif kind in (START_UNSENT, START_FAILED) and row.get("definite") is True and state != "started":
            if not (kind == START_FAILED and row.get("pre_admission_rejected") is True
                    and (state != "pending" or found is None or found.get("resume_decisions"))):
                state = "failed_definite"
                if found is not None and RECEIPT in row:
                    found.update(claim_facts(row))
    if found is None:
        return None
    return {**found, **({"handoff": handoff} if handoff else {}), "state": state, "run_id": run_id, **bound}


def _request_facts(drive_root: Any, row: Dict[str, Any], *, wire=...) -> Dict[str, Any]:
    """The attempt facts of ONE START_REQUESTED row, the shape ``invocation_record`` returns."""
    from ouroboros.delegate_pending import replay_input_evidence, request_body, store_facts

    if wire is ...:
        wire = request_body(drive_root, row)
    return {
        "task_id": str(row.get("task_id") or ""),
        "surface": str(row.get("surface") or ""),
        "slot_id": str(row.get("slot_id") or ""),
        "operation_id": str(row.get("operation_id") or ""),
        "request": wire,
        **replay_input_evidence(row),
        "route": str(row.get("route") or ""),
        "project_id": str(row.get("project_id") or ""),
        **({"project_resolution": row["project_resolution"]} if "project_resolution" in row else {}),
        "project_owned": bool(row.get("project_owned")),
        # Absence is a fact: legacy rows fall back to the stored request.
        **({"project_persistent": bool(row["project_persistent"])}
           if "project_persistent" in row else {}),
        "idempotency_key": str(row.get("idempotency_key") or ""),
        **store_facts(row),
        "root_task_id": str(row.get("root_task_id") or ""),
        "parent_task_id": str(row.get("parent_task_id") or ""),
        "category": str(row.get("category") or "subagent"),
        "source": str(row.get("source") or "delegated_subagent"),
        **{key: str(row.get(key) or "") for key in REVIEW_ATTRIBUTION_KEYS},
        # The C1 isolation binding: a retry reproduces EXACTLY these — the
        # snapshot, the execution root, the baseline and the authority
        # target the original attempt bound — never a re-derivation.
        "snapshot_id": str(row.get("snapshot_id") or ""),
        "execution_root": str(row.get("execution_root") or ""),
        # The start's one workspace fact as recorded (a thread's folder included); absent on an older row.
        **({"registration_workspace": row["registration_workspace"]}
           if isinstance(row.get("registration_workspace"), str) else {}),
        "execution_binding_fingerprint": str(row.get("execution_binding_fingerprint") or ""),
        "baseline_sha": str(row.get("baseline_sha") or ""),
        "target_root": str(row.get("target_root") or ""),
        "authority_source": str(row.get("authority_source") or ""),
        # Continuation lineage and the same-tree capture identity replay too.
        **{key: str(row.get(key) or "") for key in ("continuation_of", "capture_id", "snapshot_task_id")},
        **{key: copy.deepcopy(row[key]) for key in ("execution_mode", "effective_access", "thread_id", "authority_ceiling", "promotion",
                                                  "input_files", "named_notes",  # the selected inputs' source map, notes sent
                                                  "service_gap",  # the code of its failed preparation
                                                  "persistent", "persistent_replacement",  # the original reasoning choice
                                                  "review_prepaid_owner",  # first review START before its paid stamp
                                                  "start_owner_evidence",  # my human's rows its host blocks printed
                                                  "review_subject_restore",  # a released review checkout
                                                  MODE) if key in row},  # it creates only through a start claim
        # A copy: the source rows may be the shared, read-only custody memo.
        "resource_ref": copy.deepcopy(row.get("resource_ref")) if isinstance(row.get("resource_ref"), dict) else {},
        # The engine the attempt was bound to before its POST: a retry re-posts there, never elsewhere.
        **({"engine_ref": copy.deepcopy(row["engine_ref"])} if isinstance(row.get("engine_ref"), dict)
           and row["engine_ref"] else {}),
        "selected_subagent_id": str(row.get("selected_subagent_id") or ""),
        "config_fingerprint": str(row.get("config_fingerprint") or ""),
        "work_order_fingerprint": str(row.get("work_order_fingerprint") or ""),
        "work_order_coverage": str(row.get("work_order_coverage") or ""),
        "authority_fingerprint": str(row.get("authority_fingerprint") or ""),
        "processing": copy.deepcopy(row.get("processing")) if isinstance(row.get("processing"), dict) else {},
        **({"row_processing": row["row_processing"]} if "row_processing" in row else {}),
        "prompt_cache_ttl": copy.deepcopy(row.get("prompt_cache_ttl")) if isinstance(row.get("prompt_cache_ttl"), dict) else {},
        # #1196: the cap and HOW it was decided replay with the body a
        # retry re-POSTs, so the replayed STARTED row keeps the same basis.
        "max_seconds": int(row.get("max_seconds") or 0) if str(row.get("max_seconds") or "").lstrip("-").isdigit() else 0,
        "requested_at": str(row.get("ts") or ""),  # preserve an unbound start's original window
        # The instant a review START's window closes: an explicit continuation's, or a remote first start's slot end.
        **({"generation_end_at": str(row["generation_end_at"])} if row.get("generation_end_at") else {}),
        "max_seconds_basis": str(row.get("max_seconds_basis") or ""),
        "work_order_source_request": (
            copy.deepcopy(row.get("work_order_source_request"))
            if isinstance(row.get("work_order_source_request"), dict) else {}
        ),
    }
