"""Says how each reviewer really worked, `api`, `harness` or `native`, and which model answered.

Derive execution facts for Settings and the review ledger from actor receipts.
The same facts and bounded findings serve readers without deciding a verdict.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Mapping

from ouroboros.observability import redact_projection
from ouroboros.utils import truncate_review_artifact

# Bounded structured findings on the public actor projection: the bound is the
# ROW COUNT, never a second aggressive cut of the finding bodies — capping the
# only owner-reachable copy of reviewer text is the class v6.70.0 removed. The
# per-string bound is 2000 characters (not the 200-char path-list default); the
# durable remainder stays addressable through the actor's existing
# response_ref, so no full-set hash is needed.
MAX_PROJECTED_ACTOR_FINDINGS = 8
PROJECTED_FINDING_TEXT_CHARS = 2000
_PROJECTED_FINDING_KEYS = (
    "id", "severity", "verdict", "item", "summary", "evidence", "reason",
    "recommendation",
)


def projected_finding_row(item: Any) -> Dict[str, str]:
    """One bounded, redacted finding row for the public actor projection."""
    row: Dict[str, str] = {}
    if not isinstance(item, dict):
        return row
    for key in _PROJECTED_FINDING_KEYS:
        value = item.get(key)
        if value is None or value == "":
            continue
        if isinstance(value, str):
            rendered = str(redact_projection(value).value)
        else:
            # A non-string value keeps structural key-based masking: str()
            # first would flatten a nested secret past the key-name redactor.
            rendered = json.dumps(
                redact_projection(value).value, ensure_ascii=False, default=str,
            )
        row[key] = truncate_review_artifact(rendered, PROJECTED_FINDING_TEXT_CHARS)
    if not row:
        # An unknown finding shape still carries evidence; a silently empty row
        # would destroy it without a trace. Redact the OBJECT before
        # serializing: structural key-based secret masking does not survive a
        # pre-serialized string.
        row["item"] = truncate_review_artifact(
            json.dumps(redact_projection(item).value, ensure_ascii=False, default=str),
            PROJECTED_FINDING_TEXT_CHARS,
        )
    return row


_API_EXECUTION_RECEIPT_KEYS = frozenset({
    "resolved_model", "provider", "prompt_tokens", "completion_tokens",
    "cached_tokens", "cache_write_tokens", "cost", "total_cost",
    "ledger_attempt_ids",
})


def _has_receipt_value(value: Any) -> bool:
    """Return whether a receipt field carries a non-placeholder value."""
    if value is None or value == "":
        return False
    if isinstance(value, (list, tuple, set, dict)):
        return any(_has_receipt_value(item) for item in value)
    return True


def api_review_dispatch_evidence(usage: Dict[str, Any], *, operation_state: str = "") -> bool | None:
    """An explicit refusal proves no send, even if no usage receipt exists; a counted native round proves one."""
    if operation_state == "not_dispatched":
        return False
    rounds = usage.get("native_rounds")
    if type(rounds) is int and rounds > 0:
        return True
    state = str(usage.get("physical_attempt_state") or "").strip().lower()
    observed = usage.get("physical_dispatch_observed")
    return None if observed is None and state not in {"reserved", "released"} else observed is True


def api_reply_model(usage: Dict[str, Any]) -> str:
    """The model an API reply named for itself; '' when it named none.

    ``reported_model`` is stated by the reply's adapter (the reply's own outer ``model``, which a
    provider usage extension never sets) or by a native episode for the round that wrote its answer;
    once stated, even empty, it is the whole fact, and an episode saved before it stated one names
    none (its last round's route need not be the answer's). Otherwise a Claudexor model operation
    names the route it served in its terminal record (``claudexor.route.model``). ``resolved_model``
    is the request's accounting target and never names what answered."""
    if "reported_model" in usage or usage.get("delivery") == "native_tool_rounds":
        named = usage.get("reported_model")
    else:
        facts = usage.get("claudexor") if usage.get("provider") == "claudexor" else None
        route = facts.get("route") if isinstance(facts, dict) else None
        named = route.get("model") if isinstance(route, dict) else None
    return named.strip() if isinstance(named, str) and named.strip().lower() != "unknown" else ""


def session_processing_fields(route: Any, choice: Any, usage: Any = None) -> dict:
    """Only the requested tier leaves the session choice. A captured {} means the row had no tier of its own.

    A rejoined slot comes from the synthetic prompt, which retains the paid identity alone.
    Its own START receipt can still name the original request, including an omitted option.
    """
    from ouroboros.model_slots import CALL_TIERS

    if getattr(route, "value", route) != "agent_session":
        return {}
    usage = usage if isinstance(usage, dict) else {}
    delivery = usage.get("review_source_delivery")
    processing = delivery.get("processing") if isinstance(delivery, dict) else None
    # A closed start may retain only the request, independently of delivery.
    tier = processing.get("requested") if isinstance(processing, dict) else usage.get("processing_preference")
    if tier in ("", *CALL_TIERS):
        return {"processing_preference": tier}
    if isinstance(choice, dict) and (tier := choice.get("processing_preference", "")) in ("", *CALL_TIERS):
        return {"processing_preference": tier}
    return {}


def requested_slot_tier(slot: Any, usage: Any = None) -> str:
    """API seats and slots predating the capture keep their saved preference."""
    fields = session_processing_fields(getattr(slot, "route", ""), getattr(slot, "row_processing", None), usage)
    return fields.get("processing_preference", str(getattr(slot, "processing_preference", "") or ""))


def plan_session_processing(plan: dict, index: int, route: Any) -> dict:
    """One aligned row of the panel, with absent tails left in their historical shape."""
    choices = plan.get("row_processing") or ()
    return session_processing_fields(route, choices[index] if index < len(choices) else None)


def unsent_review_usage(usage: dict) -> dict:
    """Withdraw provisional send facts after a proven non-start. Keep independent receipts such as paging."""
    delivery = usage.get("review_source_delivery")
    if not isinstance(delivery, dict):
        return usage
    kept = {key: value for key, value in delivery.items() if key not in ("service_gap", "processing")}
    return {**usage, **session_processing_fields("agent_session", None, usage), "review_source_delivery": kept}


def ledger_seat_model(seat: Dict[str, Any]) -> str:
    """Before API replies carried reported_model, observed_model could be the request label.
    Session writers already required the engine's identity. A session used for an API
    request is identified by its own executed route, irrespective of the request label."""
    if seat.get("status") in ("pending", "in_flight", "pending_dispatch", "not_dispatched"):
        return ""
    effective = seat.get("effective") if isinstance(seat.get("effective"), dict) else {}
    requested = seat.get("requested") if isinstance(seat.get("requested"), dict) else {}
    if (effective.get("source") == "reviewer_slot_last_execution"
            and str(effective.get("route") or "").partition(":")[0] == "agent_session"):
        model = effective.get("model")
    elif requested.get("route") == "agent_session" and effective.get("source") != "reviewer_slot_last_execution":
        model = seat.get("observed_model")
    else:
        model = seat.get("reported_model")
    return model.strip() if isinstance(model, str) and model.strip() != "unknown" else ""


def ledger_execution_fields(seat: dict, execution: dict) -> dict:
    """Project a seat's own execution receipt independently of whether its answer has arrived."""
    requested = seat["requested"]
    effective = dict(execution.get("effective") or {})
    # An explicit empty route proves the send was released. Only a legacy row can omit the key.
    fields = {"effective": {
        "route": str(effective.get("route", requested["route"]) or ""),
        "model": str(effective.get("model") or ""),
        "effort": str(execution.get("effort") or requested["effort"]),
        "profile": str(effective.get("profile_id") or ""),
        "delivery": requested["delivery"],
        "verdict_method": str(effective.get("verdict_method") or ""),
        "source": "reviewer_slot_last_execution",
        **({"provider": effective["provider"]} if "provider" in effective else {}),
    }}
    if execution.get("capability_delta"):
        fields["capability_delta"] = list(execution["capability_delta"])
    if effective.get("physical_dispatch_observed") is True:
        fields["physical_dispatch_observed"] = True
    if seat.get("usd") == execution.get("cost_usd") and execution.get("cost_kind") in {"measured", "unknown"}:
        fields["cost_kind"] = execution["cost_kind"]  # this operation's classified amount, including zero or a gap
    return fields


_PREFLIGHT_WORDS = {"performed": "sent", "not_performed": "not performed", "skipped": "skipped",
                    "dispatch_unknown": "dispatch unconfirmed", "unknown": "not recorded"}


def commit_preflight_fact(record: Dict[str, Any]) -> Dict[str, Any]:
    """The commit's optional look, separately from panel participation; public typed facts only.

    ``reused`` is true when the call returned an earlier look and sent nothing. Before ``answered`` was kept,
    ``performed`` was also written for a refusal and a failed call: only the saved verdict says which, and whether
    that commit sent the answered look or reused it stays unknown (``reused`` is null)."""
    saved = record.get("preflight")
    fact = saved if isinstance(saved, dict) else {}
    status = fact.get("status")
    reason = fact.get("reason")
    if status == "performed" and type(fact.get("answered")) is not bool:
        status = {"PASS": "performed", "FAIL": "performed", "NOT_DISPATCHED": "not_performed"}.get(
            str(fact.get("aggregate")), "dispatch_unknown")
        fact = {"answered": True, "reused": None} if status == "performed" else {}
    return {"status": status if isinstance(status, str) and status in _PREFLIGHT_WORDS else "unknown",
            **({"answered": fact["answered"]} if type(fact.get("answered")) is bool else {}),
            **({"reused": fact["reused"]} if fact.get("reused", False) is True or fact.get("reused", False) is None else {}),
            **({"reason": reason} if isinstance(reason, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", reason) else {})}


def commit_preflight_words(record: Dict[str, Any]) -> str:
    fact = commit_preflight_fact(record)
    status = fact["status"]
    label = _PREFLIGHT_WORDS[status]
    if status == "performed":
        label = {True: "earlier look reused", None: "sent or an earlier look reused"}.get(fact.get("reused", False), label)
        label += ", answered" if fact["answered"] else ", no readable answer"
    return label + (f" ({fact['reason'].replace('_', ' ')})" if fact.get("reason") else "")


def plan_unparseable_ledger_row(seat: Mapping[str, Any]) -> bool:
    intention = seat.get("intention")
    return isinstance(intention, Mapping) and (seat.get("status") == "parse_failure" or bool(intention.get("parse_error")))


def plan_ledger_quorum(rows: Iterable[Mapping[str, Any]]) -> Dict[str, int]:
    """Plan asks have no vote; the ledger tally is only over marked seats with readable replies."""
    counted = [row for row in rows if not row.get("additional")]
    responded = sum(row.get("status") in ("responded", "partial") and not plan_unparseable_ledger_row(row)
                    for row in counted)
    return {"required": 0, "responded": responded, "assigned": len(counted)}


# What the compact actor of a Plan seat says, as ``_ledger_seat_actor`` writes it: the role names an adviser by its
# word, and ``parse_status`` is one of these (a reply was read, or known not to have been).
_PLAN_ROLES = {"intention reviewer": False, "intention additional reviewer": True}
_PARSE_READ = ("valid", "partial")
_PARSE_UNREAD = ("malformed", "none", "awaiting", "unavailable")


def _saved_adviser(actor: Any) -> bool | None:
    """Whether a compact Plan actor was an adviser: its ``additional`` flag and the role the writer emits must not
    disagree. ``None`` when neither says, or they differ; any other role text (``unknown``, prose) says nothing."""
    if not isinstance(actor, dict):
        return None
    flag = actor.get("additional") if type(actor.get("additional")) is bool else None
    role = _PLAN_ROLES.get(str(actor.get("actor_role") or "").strip())
    return role if flag is None else (flag if role in (None, flag) else None)


def plan_saved_tally(panel: Any) -> Any:
    """A saved compact Plan card's headcount, read again from its own actors by the rule ``plan_ledger_quorum`` counts a
    record's seats: marked seats with a readable reply. The saved totals and ``quorum_contribution`` are no evidence (an
    older writer counted advisers), and a gap is never a zero: ``configured`` is unknown unless every actor says whether
    it was an adviser (none lost) and the roster fits the panel facts' own seat counts; ``contributed`` is unknown too
    while a marked seat's parse word is missing or not one the writer emits. A copy: the saved card is not changed, and a
    member that is no actor is shown as ``None``, its absence kept without its bytes."""
    if not isinstance(panel, dict) or panel.get("authority") != "review_ledger" or panel.get("surface") != "intention":
        return panel
    actors = panel.get("actors") if isinstance(panel.get("actors"), list) else []
    held = {"actors": [actor if isinstance(actor, dict) else None for actor in actors]
            if isinstance(panel["actors"], list) else None} if "actors" in panel else {}
    marks = [_saved_adviser(actor) for actor in actors]
    facts = panel.get("panel_facts") if isinstance(panel.get("panel_facts"), dict) else {}
    seats, extra = facts.get("seats"), facts.get("additional_seats", 0)
    fits = not (type(seats) is type(extra) is int and (marks.count(False), marks.count(True)) != (seats, extra))
    said = bool(actors) and None not in marks and fits
    parses = [actor.get("parse_status") for actor, mark in zip(actors, marks) if mark is False]
    heard = said and all(parse in _PARSE_READ + _PARSE_UNREAD for parse in parses)
    tally = plan_ledger_quorum({"additional": False, "status": "responded" if parse in _PARSE_READ else ""} for parse in parses)
    return {**panel, **held, "quorum": {"required": tally["required"], "contributed": tally["responded"] if heard else "unknown",
                                "configured": tally["assigned"] if said else "unknown"}}


def saved_compact_actor(actor: Dict[str, Any], ledger: bool) -> Dict[str, Any]:
    """An old compact actor (written before ``models_from_receipts``) read under the current attribution rules, as a
    copy. In a saved snapshot only a harness execution identifies its model. A review-ledger seat still waiting for its
    own answer may carry a reopened predecessor's execution (``ledger_seat_for_read``), and an old snapshot keeps no
    operation link to tell which: what ran for this attempt is unknown, its requested target stays a request, and what
    the card recorded stays apart as ``recorded_executions`` (the allowlisted wire; a record, never proof of this attempt).
    Answered seats and other panels read as before."""
    runs = actor.get("executions")
    executions = [dict(item) for item in runs if isinstance(item, dict)] if isinstance(runs, list) else []
    for execution in executions:
        if execution.get("kind") != "harness":
            execution.pop("model", None)
    if (ledger and actor.get("parse_status") not in _PARSE_READ and (actor.get("operation_state") in (
            "in_flight", "pending_dispatch") or actor.get("transport_status") in ("pending", "awaiting"))):
        return {**actor, "model": "", "observed_model": "", "provider": "unknown", "executions": [],
                "recorded_executions": normalize_review_executions(executions)}
    model = next((run["model"] for run in reversed(executions) if isinstance(run.get("model"), str) and run["model"]), "")
    return {**actor, "model": model, "observed_model": model, "executions": executions}


def plan_panel_availability(panel: Dict[str, Any], seats: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    """A malformed Plan reply reached the host; remove stale absence labels on read."""
    unavailable = panel.get("not_reached")
    if not isinstance(unavailable, list):
        return {}
    unreadable = {seat.get("seat_id") for seat in seats if plan_unparseable_ledger_row(seat)}
    return {"not_reached": [row for row in unavailable if not isinstance(row, dict) or row.get("seat_id") not in unreadable]}


def plan_reply_model(route: Any, facts: Mapping[str, Any]) -> str:
    """The Plan seat's own API reply identity or observed session-engine identity."""
    model = facts.get("resolved_model" if route == "agent_session" else "reported_model")
    return model.strip() if isinstance(model, str) and model.strip() != "unknown" else ""


def plan_request_model(participant: Mapping[str, Any]) -> str:
    """The recorded assignment, never the mutable accounting or legacy display label."""
    slot = participant.get("slot")
    return str(participant.get("request_model") or (slot.get("model") if isinstance(slot, Mapping) else "") or "")


def plan_reply_name(participant: Mapping[str, Any], facts: Mapping[str, Any] | None = None) -> str:
    """Name the seat and separate its reply from its assignment (or an older label)."""
    facts = participant if facts is None else facts
    seat = str(participant.get("seat_id") or "a participant")
    replying = facts.get("status") in {"answered", "unparseable"}
    named = plan_reply_model(participant.get("route"), facts) if replying else ""
    requested = plan_request_model(participant) or plan_request_model(facts)
    labels = [named] if named else (["model not reported"] if replying else [])
    if requested and requested != named:
        labels.append(f"requested {requested}")
    elif not requested and not named and participant.get("model"):
        labels.append(f"saved label {participant['model']}")
    return f"{seat} ({'; '.join(labels)})" if labels else seat


def _has_api_execution_receipt(usage: Dict[str, Any], operation_state: str) -> bool:
    """Require typed dispatch or at least one substantive legacy API receipt fact."""
    dispatched = api_review_dispatch_evidence(usage, operation_state=operation_state)
    return dispatched if dispatched is not None else any(
        key in usage and _has_receipt_value(usage.get(key))
        for key in _API_EXECUTION_RECEIPT_KEYS
    )


def normalize_review_executions(value: Any) -> List[Dict[str, str]]:
    """Allowlist the tiny public execution wire and deduplicate it stably."""
    out: List[Dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for item in value if isinstance(value, list) else []:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "").strip().lower()
        if kind not in {"api", "harness", "native"}:
            continue
        harness_id = str(item.get("harness_id") or "").strip() if kind == "harness" else ""
        model = str(item.get("model") or "").strip()
        identity = (kind, harness_id, model)
        if identity in seen:
            continue
        seen.add(identity)
        row = {"kind": kind}
        if harness_id:
            row["harness_id"] = harness_id
        if model:
            row["model"] = model
        out.append(row)
    return out


_UNKNOWN_MODEL = "unknown"


def normalize_model_name(text: Any) -> str:
    """One name for one model across route spellings: case, a direct-provider
    prefix (``openai::``), the Claudexor transport and source (``claudexor::codex=``),
    a namespace (``openai/``), a version tag (``:free``) and blanks do not make two
    models — and two Claudexor rows running different models never collapse into
    the one name of their transport."""
    value = str(text or "").strip().lower()
    if not value or value == _UNKNOWN_MODEL:
        return _UNKNOWN_MODEL
    if "::" in value:
        from ouroboros.provider_models import parse_model_route

        claudexor = parse_model_route(value).kind == "claudexor"
        value = value.partition("::")[2]
        if claudexor:
            value = value.partition("=")[2] or value
    return value.rsplit("/", 1)[-1].removesuffix(":free") or _UNKNOWN_MODEL


def distinct_model_facts(observed: Iterable[Any]) -> Dict[str, Any]:
    """``distinct_models`` counts normalized KNOWN observations only; unknown seats
    are reported, not counted, and leave ``single_model_panel`` unknown whenever
    they could change the answer."""
    names = [normalize_model_name(item) for item in observed]
    known = {name for name in names if name != _UNKNOWN_MODEL}
    unknown_seats = names.count(_UNKNOWN_MODEL)
    single: Any = _UNKNOWN_MODEL if not names else False if len(known) >= 2 else _UNKNOWN_MODEL if unknown_seats else True
    return {"distinct_models": len(known), "observed_unknown_seats": unknown_seats, "single_model_panel": single}


def ledger_seat_for_read(seat: Dict[str, Any]) -> Dict[str, Any]:
    """A legacy reopen cleared outcome/usage but left the stopped operation's execution on the new id."""
    if (seat.get("status") != "pending" or seat.get("operation_state") != "in_flight"
            or any(seat.get(key) for key in ("outcome", "outcome_id", "usage_ref"))):
        return seat
    operations, decisions = seat.get("prior_operations"), seat.get("continuations")
    prior = operations[-1] if isinstance(operations, list) and operations else None
    choice = decisions[-1] if isinstance(decisions, list) and decisions else None
    if (not isinstance(prior, dict) or "effective" in prior or not isinstance(choice, dict)
            or not seat.get("operation_id") or choice.get("operation_id") != seat["operation_id"]
            or not choice.get("supersedes") or choice["supersedes"] != prior.get("operation_id")):
        return seat
    requested = seat.get("requested") or {}
    return {**{key: value for key, value in seat.items() if key not in ("reported_model", "physical_dispatch_observed")},
            "observed_model": _UNKNOWN_MODEL, "effective": {
                **{key: requested.get(key, "") for key in ("route", "model", "effort", "profile", "delivery")},
                "verdict_method": "", "source": "requested"}}


def seat_marks(seat: Dict[str, Any]) -> Dict[str, bool]:
    """What a reader of a seat's verdict is told beside it, only when true. ``read_by_light``: it answered, and the verdict is
    the Light model's reading of the reviewer's story, not the reviewer's own form. ``author_wrote_to_it``: the work it
    checks wrote to the reviewer while it worked (``delegate_message_store.author_wrote_to``)."""
    marks = {"read_by_light": (seat.get("effective") or {}).get("verdict_method") == "light_model_extraction"
             and seat.get("status") in {"responded", "partial"},
             "author_wrote_to_it": any(isinstance(delta, dict) and delta.get("author_wrote_to_it")
                                       for delta in seat.get("capability_delta") or [])}
    return {mark: True for mark, holds in marks.items() if holds}


def seat_marks_said(seats: Any) -> List[str]:
    """One line an author reads for each mark that seats carry, from a record's rows or their projection."""
    seats = [{**seat, **seat_marks(seat)} for seat in seats]
    return [f"{said}: {names}." for mark, said in (
        ("read_by_light", "Verdict read by the Light model from the reviewer's own story, kept in the review record"),
        ("author_wrote_to_it", "The work under review wrote to this reviewer while it was checking, so its answer may not be independent of those words"),
    ) if (names := ", ".join(str(seat.get("seat_id") or seat.get("slot_id") or "?") for seat in seats if seat.get(mark)))]


def ledger_seat_executions(seat: Dict[str, Any]) -> List[Dict[str, str]]:
    """What actually ran for one seat, when the reviewer row's own last execution proved it
    (``review_ledger._apply_execution``); a requested route alone proves nothing, and an
    explicitly empty recorded route — the slot projection's "send never left", a released
    reservation — proves no actor at all. A session route whose harness nobody observed (a
    start that was refused or never reported) proves none either, and is never an API run."""
    seat = ledger_seat_for_read(seat)
    effective = seat.get("effective") if isinstance(seat.get("effective"), dict) else {}
    if effective.get("source") != "reviewer_slot_last_execution":
        return []
    route = str(effective.get("route") or "")
    head, _, harness = route.partition(":")
    session = head == "agent_session"
    if not route or (session and not harness):
        # Nothing was witnessed sending: no harness, no delivery, no executed actor.
        return []
    kind = "harness" if session else ("native" if effective.get("delivery") == "retrieving" else "api")
    # A witnessed failed API request has a target but no answering model. This
    # execution badge describes the former; ledger_seat_model describes the latter.
    model = (effective.get("model") if session or (
        seat.get("status") == "error" and seat.get("physical_dispatch_observed") is True)
        else seat.get("reported_model"))
    return normalize_review_executions([{"kind": kind, "harness_id": harness if session else "", "model": model}])


def public_slot_execution(entry: Any) -> Any:
    """Display a saved Settings receipt without treating a legacy API pricing label as an answer."""
    if not isinstance(entry, dict):
        return entry
    row = dict(entry)
    effective, requested = row.get("effective"), row.get("requested")
    if isinstance(effective, dict):
        route = str(effective.get("route") or "").partition(":")[0]
        kind = (requested or {}).get("route_kind") if isinstance(requested, dict) else ""
        if (route or kind) == "api_chat" and not (row.get("status") == "error" and effective.get("physical_dispatch_observed") is True):
            row["effective"] = {**effective, "model": api_reply_model(row) if effective.get("route", None) != "" else ""}
    return row


def review_executions_from_actor_usage(actors: Any) -> List[Dict[str, str]]:
    """Project only executions proved by returned per-actor usage receipts."""
    executions: List[Dict[str, str]] = []
    for actor in actors if isinstance(actors, list) else []:
        if not isinstance(actor, dict):
            continue
        usage = actor.get("usage") if isinstance(actor.get("usage"), dict) else {}
        delegated_route = str(usage.get("delegated_route") or "").strip()
        model = str(usage.get("resolved_model") or "").strip()
        if delegated_route or (usage.get("provider") == "claudexor" and usage.get("delegated_run_id")):
            executions.append({
                "kind": "harness", **({"harness_id": delegated_route} if delegated_route else {}),
                **({"model": model} if model else {}),
            })
        elif _has_api_execution_receipt(usage, actor.get("operation_state") or ""):
            # The native tool-round episode is an API execution with a
            # different DELIVERY (the reviewer retrieved the subject itself);
            # the wire says so, or the owner reads a retrieving review as a
            # packet review.
            native = str(usage.get("delivery") or "") == "native_tool_rounds"
            executions.append({
                "kind": "native" if native else "api", **({"model": model} if model else {}),
            })
    return normalize_review_executions(executions)


# Host-owned owner labels per review surface (a closed table beside the renderer,
# never a client list); an unknown surface renders raw, disclosed.
_SURFACE_LABELS = {
    "plan_review": "Plan reviewer", "task_acceptance": "Acceptance reviewer",
    "multi_model_review": "Commit reviewer", "triad": "Commit reviewer",
    "commit_review": "Commit reviewer", "result_review": "Result reviewer",
    "commit_gate": "Commit reviewer", "scope_review": "Scope reviewer",
    "skill_review": "Skill reviewer", "advisory_review": "Preflight reviewer",
    "deep_self_review": "Deep-review reviewer",
}


def _reviewer_verb(surface: str, phase: str, actor: Any) -> str:
    """The verb comes from the ACTOR's typed facts, never from the phase name."""
    states = {str(getattr(actor, "operation_state", "") or ""), str(getattr(actor, "status", "") or "")}
    if "not_dispatched" in states:  # a $0 refusal is never "didn't answer" (06 invariant 25)
        return "wasn't sent " + ("the plan" if surface == "plan_review" else "its request")
    if phase == "answer_received":
        return "answer received, verdict being read"
    if getattr(actor, "transport_status", "") == "interrupted":
        return "was interrupted; its answer may be lost"
    if actor is None or phase == "started":
        return "started"
    if getattr(actor, "status", "") == "empty":
        return "gave an empty answer"
    if getattr(actor, "status", "") == "error" or getattr(actor, "ok", None) is False:
        return "didn't answer"
    if getattr(actor, "parse_status", "") == "valid":
        return "answered"
    return "returned an unreadable verdict" if getattr(actor, "parse_status", "") == "malformed" else "answer received, verdict being read"


def reviewer_name(surface: str, model: str) -> str:
    return f"{_SURFACE_LABELS.get(surface) or surface.replace('_', ' ') + ' reviewer'} {model or 'not specified'}"


def review_actor_progress_text(surface: str, phase: str, slot: Any, actor: Any = None) -> str:
    """One owner sentence per reviewer row: who it is (the frozen route display name),
    what it was asked for at start, and at settlement whether it answered, how it ran
    (observed harness/model/account, an API send's target and the model its reply names,
    or that this was not reported) or why it did not
    (the engine's reported sentence, quoted; a spent window's reset instant). No code,
    id or custody state reaches the row; the record keeps them."""
    verb = _reviewer_verb(surface, phase, actor)
    text = f"{reviewer_name(surface, getattr(slot, 'model', ''))} {verb}"
    usage = getattr(actor, "usage", {}) or {} if actor is not None else {}
    reset_at = str(getattr(actor, "reset_at", "") or "") if actor is not None else ""
    if verb == "started":
        route = getattr(slot, "route", "")
        asked = [f"effort {getattr(slot, 'effort', '')}"] if str(getattr(route, "value", route)) == "agent_session" and getattr(slot, "effort", "") else []
        asked += [f"account {slot.session_profile}"] if getattr(slot, "session_profile", "") else []
        text += f" — {', '.join(asked)}." if asked else "."
    elif verb == "answered":
        row = (review_executions_from_actor_usage([{"usage": usage}]) or [{}])[0]
        if row.get("kind") == "harness":
            ran = row.get("model") or row.get("harness_id", "")
            text += (f" — ran as {ran}" if ran else " — how it ran was not reported") + (
                "" if row.get("model") else ("; which model served it was not reported" if ran else ""))
        elif row:
            named = api_reply_model(usage)
            text += f" — sent as {row.get('model') or 'not reported'}; " + (
                f"its reply names {named}" if named else "the provider did not report which model served it")
        else:
            text += " — how it ran was not reported"
        text += (f" (account {usage['applied_profile']})" if usage.get("applied_profile") else "") + "."
    else:
        cause = str(getattr(actor, "reported_cause", "") or "").replace("\n", " ")
        if verb == "didn't answer" and cause:
            text += f' — "{cause}"'
        else:
            text += f" — its window resets at {reset_at}." if reset_at else "."
    return str(redact_projection(text).value)


__all__ = [
    "MAX_PROJECTED_ACTOR_FINDINGS",
    "PROJECTED_FINDING_TEXT_CHARS",
    "api_reply_model",
    "api_review_dispatch_evidence",
    "ledger_seat_executions",
    "ledger_seat_for_read",
    "ledger_seat_model",
    "normalize_review_executions",
    "projected_finding_row",
    "review_executions_from_actor_usage",
    "review_actor_progress_text",
]
