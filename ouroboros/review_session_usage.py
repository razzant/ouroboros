"""Review money presentation and delegated-session usage and custody attribution."""

from __future__ import annotations

import copy
import logging
import math
from typing import Any, Dict, Mapping, Sequence, Tuple

from ouroboros._usage_rows import REVIEW_ATTRIBUTION_KEYS
from ouroboros.event_usage import event_token_counts
from ouroboros.helper_receipt import service_gap_fact

log = logging.getLogger(__name__)

# A returned actor whose own request has no bound run. Collection may look up its original key;
# replay only where authorized (see review_pause._settle_left_record for pending seats).
START_UNBOUND = "start_unbound"


def review_cost_facts(cost: Any, *, route: str = "", model: str = "", provider: str = "",
                      observed: Any = None, incomplete: bool = False, credit_selected: bool = False,
                      recorded_kind: str = "") -> Dict[str, Any]:
    """Classify observed cash, or carry the same execution's already classified facts."""
    from ouroboros._usage_response import provider_cost_value
    from ouroboros.provider_models import provider_for_model
    from ouroboros.route_spec import ROUTE_KIND_AGENT_SESSION

    recorded_kind = recorded_kind if recorded_kind in ("measured", "subscription", "unknown") else ""
    seen = observed if isinstance(observed, dict) and observed.get("route") and observed.get("source") != "requested" else {}
    head, _, harness = str(seen.get("route") or "").partition(":")
    if head == ROUTE_KIND_AGENT_SESSION or seen.get("model") or seen.get("provider"):
        route, model, provider = head, str(seen.get("model") or ""), str(seen.get("provider") or "")
    subscription = route == ROUTE_KIND_AGENT_SESSION or (provider or provider_for_model(model)) == "claudexor"
    amount = provider_cost_value(cost) if not (incomplete or recorded_kind == "unknown") and type(cost) in (int, float) else None
    observed_charge = credit_selected or bool(amount and (harness or seen.get("model") or seen.get("provider")
                                                         or seen.get("physical_dispatch_observed") is True))
    if not recorded_kind and amount == 0 and isinstance(observed, dict) and observed.get("source") == "not_dispatched":
        kind = "measured"  # Only a confirmed non-send prices the refusal independently of the requested route.
    elif incomplete or recorded_kind == "unknown":
        kind = "unknown"
    elif recorded_kind == "subscription" or (not recorded_kind and subscription and not observed_charge):
        kind = "subscription"
    else:
        kind = "measured" if amount is not None else "unknown"
    return {"cost_usd": amount, "cost_kind": kind}


def plan_seat_cash(facts: Mapping[str, Any], *, route: str, model: str,
                   prior: Mapping[str, Any] | None = None) -> dict:
    """Keep a measured price across weaker observations of the same run. An unread bill
    leaves a gap. A refused ledger write replays Plan's settled price, including that gap."""
    observed = {"source": facts.get("operation_state")}
    if route == "agent_session" and facts.get("delegated_run_id"):
        observed = {"route": route, "physical_dispatch_observed": True}
    cash = review_cost_facts(facts.get("cost"), route=route, model=model, observed=observed,
                             incomplete=facts.get("cost_incomplete") is True,
                             recorded_kind=str(facts.get("cost_kind") or ""))
    if not prior or cash["cost_kind"] == "measured" or facts.get("cost_unread") or facts.get("ledger_owed"):
        return cash
    prior_run = prior.get("delegated_run_id") or (prior.get("usage_ref") or {}).get("delegated_run_id")
    if (facts.get("operation_id") and facts["operation_id"] == prior.get("operation_id")
            and (facts.get("delegated_run_id") or "") == (prior_run or "")
            and prior.get("cost_kind") == "measured" and (amount := prior.get("cost_usd", prior.get("cost"))) is not None):
        return review_cost_facts(amount, recorded_kind="measured")
    return cash


def seat_operation_cost(seat: Dict[str, Any]) -> Dict[str, Any]:
    """One recorded operation's measured cash, included usage, or unknown price.

    Legacy rows without cost fields use their reported ``usd``. An old subscription
    label cannot hide a positive exact bill bound to the same observed execution.
    """
    from ouroboros.review_execution_projection import ledger_seat_executions

    kind = str(seat.get("cost_kind") or "")
    value = seat.get("cost_usd") if kind or "cost_usd" in seat else seat.get("usd")
    known = type(value) in (int, float) and math.isfinite(value) and value >= 0
    if kind == "subscription" and not (known and value > 0 and (
            (isinstance(ref := seat.get("usage_ref"), dict) and ref.get("delegated_run_id"))
            or any(run.get("harness_id") or run.get("model") for run in ledger_seat_executions(seat)))):
        return {"kind": "subscription", "usd": None}
    return {"kind": "usd", "usd": float(value)} if kind != "unknown" and known else {"kind": "unknown", "usd": None}


def review_wave_cost(seats: Sequence[dict], current_costs: Sequence[dict]) -> dict:
    """Known cash and coverage over every seat's distinct recorded operations, with no money read."""
    from ouroboros.review_ledger import seat_open

    priced, counts, partial = [], dict.fromkeys(("usd", "subscription", "unknown"), 0), False
    for seat, current in zip(seats, current_costs):
        prior = seat.get("prior_operations")
        operations = [(seat, current)]
        unknown = bool(prior) and seat_open(seat) and current["kind"] != "usd"
        seen = {str(seat.get("operation_id") or "")}
        for operation in reversed(prior) if isinstance(prior, list) else (() if prior is None else (None,)):
            key = operation.get("operation_id") if isinstance(operation, dict) else None
            if not isinstance(key, str) or not key:
                unknown = True  # no identity: cannot count this row as a different operation
            elif key not in seen:
                seen.add(key)
                operations.append((operation, seat_operation_cost(operation)))
        # A local refusal costs $0 on its own. Beside a run it adds no cash receipt,
        # unlike a measured zero on a request that did leave.
        billed = [cost for op, cost in operations if op.get("operation_state") != "not_dispatched" or cost["usd"] != 0]
        if not billed and not unknown:
            billed = [current]  # every operation was unsent
        unknown |= any(cost["kind"] == "unknown" for cost in billed)
        amounts = [cost["usd"] for cost in billed if cost["kind"] == "usd"]
        counts["unknown" if unknown else "usd" if amounts else "subscription"] += 1
        partial |= bool(amounts) and unknown
        priced.extend(amounts)
    return {"usd": round(sum(priced), 6) if priced else None, "seats": counts,
            **({"partial": True} if partial else {})}


def review_credit_observed(usage: dict) -> bool:
    """Look only at this usage's physical selections or its host-folded observation. A booked row that calls the session
    plan work (``cost_included``) has already decided; a later reading's selections stay beside it as evidence."""
    from ouroboros.credit_admission_evidence import of_attempt_execution, raw_fields

    return usage.get("cost_included") is not True and (
        usage.get("credit_selection_observed") is True or bool(raw_fields(usage, usage.get("credit_operation_id")))
        or any(of_attempt_execution(usage.get("attempt_execution"))))


def incomplete_review_cash(usage: dict) -> bool:
    """A priced portion, selected credits or a refused claim's unknown cost cannot silently become ordinary subscription
    usage."""
    from ouroboros._usage_response import provider_cost_value
    from ouroboros.review_records import reported_review_cost

    if (any(usage.get(key) is True for key in ("cost_estimated", "cost_invalid", "cost_partial"))
            or (usage.get("start_sent") is True and usage.get("cost_final") is False)
            or (usage.get("claim_resolution") or {}).get("cost_kind") == "unknown"):
        return True
    if reported_review_cost(usage) is not None:
        return False
    return review_credit_observed(usage) or provider_cost_value(usage.get("cost_disclosed_usd", usage.get("cost"))) is not None


def record_observed_review_money(root: Any, task_id: str, invocation: dict, gateway: Any, detail: dict) -> Any:
    """Book an attach-only terminal against the invocation's own durable custody, never the reader's payer.
    Returns the run's custody entry once its ledger row is booked, else ``None``.

    Keep this exact read-back for the existing terminal collector's retries. No output is acknowledged or retired.
    Ledger and custody are idempotent by run ID, including when the original worker or orphan sweep got there first.
    Without a ``gateway`` the caller proved ``detail`` to be this host's own retained observation of that run: it is
    not retained twice, and a run too busy to read raises before anything is collected. Past that read, money that
    cannot be booked now stays owed as after any attach-only read: the answer comes with its cost disclosed and
    unbooked, and the orphan pass books it later from the retained observation.
    """
    from ouroboros.delegate_collection import observe_run, record_terminal_money
    from ouroboros.delegate_custody_current import run
    from ouroboros.delegate_custody_usage import summary_of
    from ouroboros.execution_domain import same_engine
    from ouroboros.review_seat_outcome import raise_review_read_contention
    from ouroboros.usage_accounting import UsageScope, usage_scope

    rid = invocation["run_id"]
    try:
        entry = run(root, rid)
        if (entry is None or not entry.review_owned or entry.task_id != task_id
                or entry.invocation_id != invocation.get("invocation_id") or not same_engine(gateway, entry)
                or (gateway is not None and entry.daemon_store_id
                    and entry.daemon_store_id != getattr(gateway, "store_identity", ""))
                or summary_of(detail).get("contentWithheld")):
            return None
        if entry.settled:
            return entry if entry.ledger_recorded else None
        # Save the verified detail (not a usage/event projection) before even a fallible monetary write.
        try:
            if gateway is not None:
                observe_run(root, entry, detail)
        except Exception:
            log.warning("Review terminal observation was not retained for %s", rid, exc_info=True)
        with usage_scope(UsageScope()):
            return entry if record_terminal_money(root, entry, detail)["ledger_recorded"] else None
    except Exception as exc:
        raise_review_read_contention(exc, enabled=gateway is None)
        log.warning("Review terminal money remains owed for %s", rid, exc_info=True)
        return None


def observe_collected_review_usage(ctx: Any, request: Any, slot: Any, invocation: dict, usage: dict) -> None:
    """Offer telemetry from either a new attach-only read or its retained receipt, once per run."""
    if ctx is None:
        return
    from ouroboros.delegate_custody_usage import observe_session_usage
    from ouroboros.tools.review_helpers import emit_review_usage

    observe_session_usage(lambda facts: emit_review_usage(
        ctx, model=str(facts.get("resolved_model") or ""), usage=facts,
        source=f"review_substrate:{request.surface}", extra={
            "task_id": request.task_id, "root_task_id": invocation.get("root_task_id") or request.task_id,
            "parent_task_id": invocation.get("parent_task_id") or "",
            "delegation_role": "subagent" if invocation.get("parent_task_id") else "",
            **{key: str(invocation.get(key) or "") for key in REVIEW_ATTRIBUTION_KEYS},
            "surface": request.surface, "slot_id": slot.slot_id}), usage)


def observe_retained_review_usage(root: Any, request: Any, slot: Any, actor: Any, usage_ctx: Any) -> None:
    """Offer a retained cold observation's usage to a collector with an endpoint. The same once-per-run latch
    applies, and the attribution is the recorded invocation's, never the collector's scope."""
    usage = actor.usage or {}
    if usage_ctx is None or usage.get("collection") != "attach_only_observation":
        return
    from ouroboros.delegate_custody import invocation_record

    token = str((actor.recovery_binding or {}).get("pending_invocation_id") or usage.get("invocation_id") or "")
    invocation = (invocation_record(root, token) if token else None) or {}
    observe_collected_review_usage(usage_ctx, request, slot, invocation, usage)


# The cash ``_session_cost_facts`` states of one run; the last three only where they hold.
_SESSION_CASH = ("cost", "cost_disclosed_usd", "cost_final", "cost_estimated", "cost_partial", "cost_unsettled", "cost_included",
                 "cost_unread")


def _session_cost_facts(summary: dict, attempt_execution: Any, budget: Any, booked: Any) -> dict:
    from ouroboros.delegate_custody_usage import disclosed_cost

    cash = booked or disclosed_cost(summary, attempt_execution=attempt_execution, budget=budget)
    spend, final = cash["cost_usd"], cash["cost_final"]
    partial = not cash.get("cost_included") if booked and spend is None else cash["cost_partial"]
    return {"cost": spend if final else None, "cost_disclosed_usd": spend, "cost_final": final,
            "cost_estimated": cash["cost_estimated"], "cost_partial": partial,
            **{key: True for key in ("cost_unsettled", "cost_included", "cost_unread", "credit_selection_observed") if key in cash}}


def _without_cash(usage: dict) -> dict:
    return {key: value for key, value in usage.items() if key not in _SESSION_CASH}


def _chain_cash(runs: list) -> dict:
    """A continued session's subtotal over its runs' own cash: a total only where every run states all of its own."""
    from ouroboros._usage_response import provider_cost_value

    known = [row["cost_disclosed_usd"] for row in runs if row["cost_disclosed_usd"] is not None]
    spend = provider_cost_value(sum(known)) if known else None
    partial = any(row["cost_partial"] for row in runs)
    estimated = any(row["cost_estimated"] for row in runs)
    final = spend is not None and not (partial or estimated)
    return {"cost": spend if final else None, "cost_disclosed_usd": spend, "cost_partial": partial,
            "cost_estimated": estimated, "cost_final": final, "session_usage_events": runs}


def session_usage_facts(run_id: str, *, requested_route: str = "",
                        observed_attempt: Any = None, summary: Any = None,
                        attempt_execution: Any = None, budget: Any = None, booked: Any = None) -> Dict[str, Any]:
    """A reviewer session's own usage identity for its ``llm_usage`` row (#1578).

    The ``claudexor`` receipt keeps the run, the requested route, the final
    attempt's delegated route and that observed attempt separately: a request
    echo or an earlier attempt is never an observation. Token counters are the
    run summary's disclosed native counts (the ledger's ``subscription_session``
    sources), null when the harness disclosed none; the light verdict-extraction
    call reports its own usage, never these. ``booked`` is the run's ledger row, which outranks this reading's cash.
    """
    from ouroboros.delegate_custody_usage import disclosed_input_split

    observed = copy.deepcopy(observed_attempt) if isinstance(observed_attempt, dict) else {}
    summary = summary if isinstance(summary, dict) else {}
    delegated_route = str(observed.get("harness_id") or "")
    receipt = {"run_id": str(run_id or ""), "requested_route": str(requested_route or ""),
               "delegated_route": delegated_route, "observed_attempt": copy.deepcopy(observed)}
    split = disclosed_input_split(summary.get("inputTokenUsage"))
    if split is not None:
        receipt["usage_scope"] = "run"  # totals span attempts, not just observed_attempt
    return {
        "provider": "claudexor", "resolved_model": str(observed.get("model") or ""),
        "delegated_run_started": bool(run_id), "delegated_run_id": str(run_id or ""),
        "requested_route": receipt["requested_route"], "delegated_route": delegated_route,
        "observed_attempt": observed, "claudexor": receipt,
        **_session_cost_facts(summary, attempt_execution, budget, booked),
        **({"attempt_execution": copy.deepcopy(attempt_execution)} if isinstance(attempt_execution, list) else {}),
        **({"input_token_usage": split} if split is not None else {}),
        # The engine's own receipt of how a continued run was carried (native, moved or packet), never inferred.
        **({"review_continuity": copy.deepcopy(summary["continuity"])} if isinstance(summary.get("continuity"), list)
           and summary["continuity"] else {}),
        **event_token_counts({"prompt_tokens": summary.get("inputTokens"),
                              "completion_tokens": summary.get("outputTokens"),
                              "cached_tokens": summary.get("cachedInputTokens")}),
    }


def session_usage_chain(run_id: str, *, requested_route: str, observed_attempt: Any,
                        summary: dict, attempt_execution: Any, previous: list, budget: Any = None,
                        source_delivery: dict | None = None, ledger_recorded: bool = True,
                        ledger_root: Any = None, entry: Any = None) -> Dict[str, Any]:
    """Keep per-run identity/attempts beside the continued session's cash subtotal.

    The final run's attempts describe only that run, never the combined chain.
    The same assembly covers a successful return and a failed successor.
    """
    from ouroboros.delegate_custody_usage import stated_session_costs

    booked = stated_session_costs(ledger_root, [entry]).get(run_id) if entry is not None and ledger_recorded else None
    part = session_usage_facts(run_id, requested_route=requested_route, observed_attempt=observed_attempt,
                               summary=summary, attempt_execution=attempt_execution, budget=budget, booked=booked)
    if source_delivery is not None:
        part["review_source_delivery"] = copy.deepcopy(source_delivery)
    if not ledger_recorded:  # keep the disclosure, but do not present unbooked money or included usage
        part.update(cost=None, cost_final=False, cost_partial=True)
    elif not booked and part["cost_disclosed_usd"] is None:
        part["cost_partial"] = not _settled_included_session(part, summary, attempt_execution)
    if not previous:
        return part
    runs = [*previous, part]
    usage = {key: value for key, value in _without_cash(part).items() if key not in ("attempt_execution", "input_token_usage")}
    usage["claudexor"] = {key: value for key, value in part["claudexor"].items() if key != "usage_scope"}
    for key in ("prompt_tokens", "completion_tokens", "cached_tokens"):
        values = [row.get(key) for row in runs]
        usage[key] = sum(values) if None not in values else None
    return {**usage, **_chain_cash(runs),
            **({"credit_selection_observed": True} if any(map(review_credit_observed, runs)) else {})}


def _settled_included_session(usage: dict, summary: dict, attempts: Any) -> bool:
    """A booked terminal summary may omit ordinary cash, but not a required bill or settlement (USAGE_STORE §4)."""
    from ouroboros.delegate_custody import is_terminal
    from ouroboros.delegate_custody_usage import names_paid_service

    # Claudexor sets spendEstimated even for a null spend. An unknown attempt can
    # carry the accumulator's initial zero, not an estimated or exact cash amount.
    if (not usage["delegated_run_id"] or not is_terminal({"summary": summary}) or summary.get("contentWithheld")
            or summary.get("spendUsd") is not None or usage.get("cost_unsettled") or review_credit_observed(usage)):
        return False
    if attempts is None:
        return True  # legacy summary-only run, nevertheless booked under this run's ID
    # An amount that cannot be read as cash already left the part ``cost_unsettled`` (``disclosed_cost``).
    return isinstance(attempts, list) and all(isinstance(attempt, dict) for attempt in attempts) and not names_paid_service(attempts)


def session_invocation_fields(invocation: Any) -> Tuple[Any, ...]:
    """Unpack the session policy fields without reinterpreting them."""
    return (
        invocation.task_id,
        invocation.surface,
        invocation.slot_id,
        invocation.timeout_sec,
        invocation.logical_key_extra,
        invocation.output_schema,
        invocation.session_route,
        invocation.instructions,
        invocation.retry_state,
    )


def session_custody_attribution(scope: Any) -> Tuple[str, str, Dict[str, str]]:
    """Project task lineage and every landed review-attribution key verbatim."""
    root_task_id = str(getattr(scope, "root_task_id", "") or "")
    parent_task_id = str(getattr(scope, "parent_task_id", "") or "")
    usage_custody = {
        "category": str(getattr(scope, "category", "") or "subagent"),
        "source": str(getattr(scope, "source", "") or "delegated_subagent"),
        **{
            key: str(getattr(scope, key, "") or "")
            for key in REVIEW_ATTRIBUTION_KEYS
        },
    }
    return root_task_id, parent_task_id, usage_custody


def session_failure_identity(usage: Dict[str, Any]) -> Dict[str, Any]:
    """Keep the stopped run's observed identity and bill, independently of its answer."""
    fields = ("provider", "requested_route", "delegated_route", "resolved_model", "observed_attempt", "claudexor",
              "review_source_delivery", "attempt_execution", "credit_selection_observed", "applied_profile", *_SESSION_CASH)
    return _with_observed_profile({key: usage[key] for key in fields if key in usage})


def _with_observed_profile(usage: dict) -> dict:
    observed = usage.get("observed_attempt")
    profile = observed.get("profile_id") if isinstance(observed, dict) else None
    if not usage.get("applied_profile") and isinstance(profile, str) and profile:
        usage["applied_profile"] = profile
    return usage


def plain_start_refusal(txn, token, task, record):
    """For an already verified failed_definite start without a claim, only its own refusal can price the send."""
    from ouroboros.delegate_custody import START_UNSENT
    from ouroboros.delegate_invocation import never_entered

    failure = (txn.get_row("custody_refused", token) or {}).get("failure") or {}
    if (failure.get("invocation_id"), failure.get("task_id")) != (token, task) or failure.get("definite") is not True:
        failure = {}
    if failure.get("start_sent") is True:
        return "sent_refusal", failure.get("reason") or ""
    if never_entered(record) or failure.get("type") == START_UNSENT or failure.get("unsent_proof"):
        return "legacy_unsent", ""
    return "legacy_refusal", ""  # The terminal state alone gives no price.


def _plain_refusal_usage(kind):
    if kind == "sent_refusal":
        return {"start_sent": True, "cost": None, "cost_final": False}
    return {"cost": 0.0, "cost_final": True} if kind == "legacy_unsent" else {}


def plain_start_closure_actor(root, slot, row, token, record):
    """Close a verified plain start from its own refusal, without inventing an engine claim."""
    from ouroboros import store
    from ouroboros.delegate_invocation import NOTHING_RAN
    from ouroboros.review_seat_outcome import row_gap_actor

    with store.open_store(root, write=False) as txn:
        kind, code = plain_start_refusal(txn, token, record["task_id"], record)
    state = "settled" if kind == "sent_refusal" else "not_dispatched"
    actor = row_gap_actor(slot, record["operation_id"], row, state=state, reason=NOTHING_RAN)
    actor.failure_code = code
    actor.usage.pop("pending_invocation_id", None)
    actor.usage.pop("custody_state", None)
    actor.usage.update(_plain_refusal_usage(kind))
    return actor


def claim_usage(fate: str, resolution: dict | None) -> dict:
    """Only a proven non-send costs zero. An engine refusal has its own diagnostic bill, still unknown."""
    from ouroboros.delegate_engine_claims import review_cost_gap

    if fate == "unsent" and not resolution:
        return {"engine_claim": fate, "cost": 0.0, "cost_final": True}
    return {**({"engine_claim": fate} if fate else {}), **review_cost_gap(resolution)}


def claim_exception_usage(exc: BaseException) -> dict:
    if plain := getattr(exc, "plain_refusal", None):
        return _plain_refusal_usage(plain)
    return claim_usage(getattr(exc, "engine_claim", ""), getattr(exc, "claim_resolution", None))


def claim_failure_details(usage: dict) -> dict:
    """The existing typed failure carrier retains the public claim receipt across cold wave settlement."""
    return {key: usage[key] for key in ("engine_claim", "claim_resolution") if usage.get(key)}


def _local_non_send(usage: dict, exc: BaseException | None) -> bool:
    # A proven non-send after START_REQUESTED prices the refusal. Recovery still needs that exact START.
    return usage.get("delegated_start_unrequested") is True or getattr(exc, "delegated_start_unsent", None) is True


def _session_has_run_or_bill(usage: dict) -> bool:
    return (any(usage.get(k) for k in ("delegated_run_id", "delegated_run_started", "physical_dispatch_observed",
                                      "physical_attempt_state", "start_sent"))
            or any(k in usage for k in (*_SESSION_CASH, "total_cost", "ledger_attempt_ids"))
            or incomplete_review_cash(usage))


def price_unrequested_start(usage: dict, operation_state: str, *, exc: BaseException | None = None) -> None:
    """Price only this seat's proven non-send, before START or after its verified closure."""
    if (operation_state == "not_dispatched" and _local_non_send(usage, exc)
            and not usage.get("pending_invocation_id") and not claim_failure_details(usage)
            and not _session_has_run_or_bill(usage)):
        usage.update(cost=0.0, cost_final=True)


def system_session_failure(exc: BaseException, usage: dict) -> dict:
    """A direct /review has no panel coordinator. Keep its own proof of non-send or its claim's diagnostic bill."""
    from ouroboros.review_execution_projection import unsent_review_usage

    if _session_has_run_or_bill(usage):
        return usage
    receipt = claim_exception_usage(exc)
    # A pending key can carry the engine's public decision without a run binding. It never proves a local zero.
    if usage.get("pending_invocation_id") and not receipt.get("claim_resolution"):
        return usage
    usage.update(receipt)
    claim = usage.get("engine_claim")
    local = _local_non_send(usage, exc)
    if not usage.get("claim_resolution") and (claim == "unsent" or (not claim and local)):
        usage = unsent_review_usage(usage)
        usage.update(operation_state="not_dispatched", cost=0.0, cost_final=True)
    if claim or local:
        usage["failure_code"] = str(getattr(exc, "code", "") or "")
    return usage


def system_report_usage(usage: dict, status: dict, *, session: bool) -> dict:
    """Keep a failed session's own price evidence for the ledger even without a Settings receipt.
    The seat needs no raw attempts, account data or report contents to recognize an incomplete bill."""
    facts = {"review_source_delivery": service_gap_fact(usage.get("review_source_delivery")),
             **status.get("failure_details", {})}
    if session and status.get("status") == "error":
        facts.update({k: usage[k] for k in (*_SESSION_CASH, "total_cost", "cost_invalid", "start_sent") if k in usage})
        if review_credit_observed(usage):
            facts["credit_selection_observed"] = True
    return facts


def recorded_source_delivery(invocation: dict) -> Dict[str, Any]:
    """A cold receipt keeps only this start's own options, service gap and Plan page addresses."""
    from ouroboros.workspace_preflight import preparation_failure

    recorded = invocation.get("work_order_source_request")
    recorded = recorded if isinstance(recorded, dict) else {}
    strict_model, gap = recorded.get("strict_model"), preparation_failure(recorded.get("service_gap"))
    delivery = {**processing_delivery(invocation), "prompt_cache_ttl": invocation.get("prompt_cache_ttl"), "service_gap": gap,
                "strict_model": strict_model if isinstance(strict_model, dict) else None}
    if invocation.get("surface") == "plan_review" and isinstance(recorded.get("turn_sources"), dict):
        delivery["turn_sources"] = recorded["turn_sources"]
    return {key: copy.deepcopy(value) for key, value in delivery.items() if value}


def prompt_page_delivery(recorded: Any) -> Dict[str, Any]:
    """On an already verified Plan start, a page of the prompt supersedes its layout's inline count."""
    pages = recorded.get("turn_sources") if isinstance(recorded, dict) else None
    prompt = pages.get("prompt") if isinstance(pages, dict) else None
    return {"turn_sources": {"prompt": dict(prompt)}} if isinstance(prompt, dict) and prompt else {}


def recovered_producer_usage(root: Any, payload: dict, invocation: dict | None, token: str) -> dict:
    """Restore identity and paging evidence. A producer-only read also takes its current bill."""
    usage = dict(payload.get("usage") or {})
    run_id = usage.get("delegated_run_id")
    if not invocation or not run_id or run_id != invocation.get("run_id"):
        return usage
    if token and usage.get("pending_invocation_id") == token:
        usage = recover_pending_money(root, usage, invocation, token)
    if invocation.get("surface") == "plan_review":
        delivery = usage.get("review_source_delivery") or {}
        if (isinstance(delivery, dict) and "turn_sources" not in delivery
                and (page := prompt_page_delivery(invocation.get("work_order_source_request")))):
            usage["review_source_delivery"] = {**delivery, **page}
    return _with_observed_profile(usage)


def recover_pending_money(root: Any, usage: dict, invocation: dict, token: str) -> dict:
    """The worker or the orphan collector can book a run before any producer saves its answer.
    A missed terminal read still has the verified STARTED binding. Read only its own bill."""
    from ouroboros.delegate_accepted import bound_custody
    from ouroboros.delegate_custody_usage import stated_session_costs

    run = invocation.get("run_id")
    if (not token or usage.get("pending_invocation_id") not in (None, "", token)
            or usage.get("delegated_run_id") not in (None, "", run)):
        return usage
    entry = bound_custody(root, token, invocation)
    # The money transaction can precede custody's ledger_recorded flag.
    if not entry or not entry.review_owned or entry.run_id != run:
        return usage
    bill = stated_session_costs(root, [entry]).get(run)
    if not bill and not entry.ledger_recorded:
        return usage
    cash = _session_cost_facts({}, None, None, bill)
    if not bill:
        cash["cost_partial"] = True
    return {**_with_booked_cash(usage, cash), "physical_dispatch_observed": True}


def replayed_producer_usage(payload: dict, reading: dict, booked: Any) -> dict:
    """The paid producer's own facts of the run whose answer it judged, without the earlier look it no longer owes.
    That producer may have saved its money before the ledger held it, or before a correction: once the run is ``booked``,
    the cash of this ``reading`` (what its ledger row says now, ``session_usage_chain``; a row that does not read says
    ``cost_unread``) replaces the saved one; an unbooked run keeps it. In the continued chain of an older host this run is
    the last part alone: its cash is replaced there, and the subtotal is counted again beside the runs before it."""
    kept = {key: value for key, value in payload["usage"].items()
            if key not in ("earlier_answer_read_pending", "pending_invocation_id")}
    return kept if booked is None else _with_booked_cash(kept, reading)


def _with_booked_cash(kept: dict, reading: dict) -> dict:
    """Replace only the run's cash, leaving answer and retry state to the caller."""
    # The row's credit selection distinguishes a measured zero from ordinary subscription coverage.
    cash = {key: reading[key] for key in (*_SESSION_CASH, "credit_selection_observed") if key in reading}
    if runs := kept.get("session_usage_events"):
        return {**kept, **_chain_cash([*runs[:-1], {**_without_cash(runs[-1]), **cash}])}
    return {**_without_cash(kept), **cash}


def observed_run_delivery(invocation: dict, observed: dict, summary: dict) -> dict:
    """Requested identity comes only from this paid invocation, never live settings
    or the summary's request echoes. Absent final-attempt facts stay unknown."""
    facts = {"applied_profile": observed.get("profile_id", ""),
             "applied_access": str(summary.get("effectiveAccess") or "")}
    if isinstance(observed.get("effort_resolution"), dict):
        facts["effort_resolution"] = observed["effort_resolution"]
    if delivery := recorded_source_delivery(invocation):
        facts["review_source_delivery"] = delivery
    return facts


def pending_run_usage(actor: Any, reading: dict, booked: Any, invocation: dict, delivery: dict) -> dict | None:
    """Keep the terminal run's receipt on its pending actor before either answer read can defer.

    Only a producer missing the earlier answer can supply a final for replay. Its full receipt keeps
    its own bill until the run has a booked row. A wait's bodyless projection has no such bill.
    """
    if actor is None:
        return None
    earlier = actor.usage.get("earlier_answer_read_pending")
    controller = actor.usage.get("review_controller")
    payload = getattr(actor, "_producer_payload", None) if earlier else None
    current = replayed_producer_usage(payload, reading, booked) if payload and "message" in payload else reading
    actor.usage = {**delivery, **current, "pending_invocation_id": invocation["invocation_id"]}
    if controller:
        actor.usage["review_controller"] = controller
    if earlier:
        actor.usage["earlier_answer_read_pending"] = True
    return payload


def collected_run_usage(root: Any, producer: Any, reading: dict, booked: Any, invocation: dict, detail: dict,
                        read: tuple, wait: Any, *, replayed: bool) -> dict:
    """What a collected vote says of its run: the own facts of the producer that paid for it (``replayed_producer_usage``).
    ``replayed``: the text ``read`` is that producer's saved final. Read beside an answer checkpoint instead, it must be
    the very answer this producer judged (``_judged_receipt``), looked up once nothing of the pair is owed any more. Any
    other text keeps this ``reading``, and so does a receipt that is gone or damaged: it never holds the vote back. One
    that does not read now (busy, an I/O error) is read by the next pass. Beside a checkpoint the pass still tries a failed
    capture of the seat's checking copy again, so that failure is not carried over; an older host's typed ``capture_gap`` is."""
    from ouroboros.delegate_pending import _retryable_io
    from ouroboros.evidence_packs import evidence_read_contended

    if not replayed:
        if not producer or not read[0] or read[1].get("retry") == "transient":
            return reading
        try:
            producer = _judged_receipt(root, producer, invocation, detail, read[0], wait)
        except Exception as exc:
            gone = getattr(exc.__cause__, "call_manifest_present", False)  # its manifest reads, but its body is no more
            if evidence_read_contended(exc) or (_retryable_io(exc) and not gone):
                raise
            log.warning("Producer facts of review run %s did not read; its vote keeps this reading", invocation["run_id"], exc_info=True)
            return reading
        if not producer:
            return reading
    usage = replayed_producer_usage(producer, reading, booked)
    evidence = usage.get("checking_evidence") or {}
    if not replayed and evidence.get("status") == "capture_failed" and not evidence.get("capture_gap"):
        del usage["checking_evidence"]
    return usage


def _judged_receipt(root: Any, producer: dict, invocation: dict, detail: dict, text: str, wait: Any) -> dict | None:
    """The producer's whole receipt if it judged exactly ``text``, of the same run, START and completion; else None. The
    projection a ``wait`` carries has no body (``keep_wait_producer``): it opens here, under the manifest that wait verified."""
    from ouroboros.delegate_output import kept_terminal_identity, terminal_answer_identity
    from ouroboros.review_seat_outcome import answer_identity, read_review_producer_receipt

    binding, run_id = producer["producer_outcome"]["recovery_binding"], invocation["run_id"]
    if "message" not in producer:
        found, pinned = read_review_producer_receipt(root, binding["task_id"], binding["operation_id"]), (wait or {}).get("producer") or {}
        if not (found and found[0] == pinned.get("suffix")
                and found[1][2]["manifest_ref"]["sha256"] == pinned.get("manifest_sha256")):
            return None
        producer = found[1][1]
    usage, message = producer["usage"], producer.get("message") or {}
    judged = usage.get("verdict_provenance") or {}
    if (usage.get("delegated_run_id") != run_id or binding.get("pending_invocation_id") != invocation.get("invocation_id")
            or answer_identity(text) != {key: judged.get(f"raw_transcript_{key}") for key in ("sha256", "chars")}):
        return None
    stamp = (message.get("earlier_assistant_output") or {}).get("terminal_answer_identity")
    return producer if kept_terminal_identity(root, run_id, stamp) in ("", terminal_answer_identity(detail, run_id)) else None


def processing_for_start(facts: dict, origin: Any) -> dict:
    """START.processing.choice supplies RunCustody.processing_source even after a cold bind."""
    from ouroboros.model_slots import ACCELERATED_TIERS
    from ouroboros.supervisor_route import processing_source

    receipt = facts.get("processing") or {}
    source = processing_source(origin) if receipt.get("requested") in ACCELERATED_TIERS else {}
    return {**receipt, "choice": source} if source else receipt


def processing_delivery(recorded: Any) -> dict:
    """A prepared preference is host request evidence, never an observed mode."""
    info = recorded.get("processing") if isinstance(recorded, dict) else None
    fields = ("requested", "submitted", "observed", "source", "reason")
    receipt = {k: info[k] for k in fields if k in info} if isinstance(info, dict) else {}
    return {"processing": receipt} if receipt else {}


def restore_start_delivery(delivery: dict, state: dict, record: dict) -> None:
    """Only the verified START can supply processing facts, even if today's slot knows more."""
    delivery.pop("processing", None)
    state.pop("processing", None)
    saved = record.get("work_order_source_request") or {}
    receipt = processing_delivery(record)
    delivery.update(saved, **receipt)
    state.update(service_gap_fact(saved), **receipt)


def pending_custody_facts(state: Any) -> Dict[str, Any]:
    """What a seat's row repeats of its shared custody cell (``retry_state``) when no run reported for it (the waiter's
    timeout, a Pause or wait-only detach, a start whose answer was lost): the exact pending invocation and run ids and,
    beside a pending start, its processing and service gap. Nothing is read."""
    state = state.copy() if isinstance(state, dict) else {}  # the producer may clear its ids while the waiter reads
    ids = {key: str(state[key]) for key in ("pending_invocation_id", "delegated_run_id") if state.get(key)}
    delivery = {**service_gap_fact(state), **processing_delivery(state)}
    return {**ids, **({"review_source_delivery": delivery} if ids.get("pending_invocation_id") and delivery else {})}


def service_gap_delivery(recorded: Any) -> Dict[str, Any]:
    """Project the recorded preparation failure code (no detail) in its delivery receipt."""
    return {"review_source_delivery": gap} if (gap := service_gap_fact(recorded)) else {}


def join_service_gap(actor: Any, recorded: Any) -> Any:
    return _join_source_delivery(actor, service_gap_fact(recorded))


def join_pending_source_delivery(actor: Any, recorded: Any) -> Any:
    """An attach-only read already proved this start; old Plan checkpoints use its prompt page as a fallback."""
    from ouroboros.review_execution_projection import unsent_review_usage

    _join_source_delivery(actor, {**service_gap_fact(recorded), **prompt_page_delivery(recorded),
                                  **processing_delivery(recorded)})
    if actor.operation_state == "not_dispatched":
        actor.usage = unsent_review_usage(actor.usage)
    return actor


def _join_source_delivery(actor: Any, delivery: dict) -> Any:
    if delivery:
        kept = actor.usage.get("review_source_delivery")
        kept = kept if isinstance(kept, dict) else {}
        if "turn_sources" in delivery and isinstance(kept.get("turn_sources"), dict):
            delivery["turn_sources"] = {**kept["turn_sources"], **delivery["turn_sources"]}
        actor.usage["review_source_delivery"] = {**kept, **delivery}
    return actor


def bound_run_pending(actor: Any, run_id: str, recorded: Any, *, lookup_only: bool) -> Any:
    """A verified run binding supersedes an unconfirmed start, not the missing terminal result."""
    from ouroboros.review_session_custody import REVIEW_START_LOOKUP_ONLY

    actor.usage["delegated_run_id"] = str(run_id)
    if actor.status == "not_dispatched":  # a bound run supersedes the reservation's provisional status
        actor.status = "error"
    actor.operation_state, actor.late_result_pending = "in_flight", True
    if lookup_only or actor.failure_code == REVIEW_START_LOOKUP_ONLY:
        actor.failure_code = actor.reported_cause = ""
        actor.error = "The delegated run is bound; its outcome is not available yet."
        actor.usage.pop("custody_state", None)
    return join_pending_source_delivery(actor, recorded)


def _run_reference(row: dict, run: str | None) -> dict | None:
    """A late observation may supply a missing binding, never replace the run already recorded."""
    ref = row.get("usage_ref") or {}
    outcome_ref = (row.get("outcome") or {}).get("usage_ref") or {}
    if not run or any(r.get("delegated_run_id") not in (None, "", run) for r in (row, ref, outcome_ref)):
        return None
    return {**ref, "delegated_run_id": run}


def _same_operation(seat: dict, actor: dict, wave: str) -> bool:
    operation = seat.get("operation_id")
    if (not operation or actor.get("operation_id") != operation or actor.get("slot_id", seat["seat_id"]) != seat["seat_id"]
            or (wave and actor.get("review_wave_id") and actor["review_wave_id"] != wave)):
        return False
    for binding in (actor.get("outcome"), actor.get("recovery_binding")):
        if binding and (not isinstance(binding, dict) or binding.get("operation_id", operation) != operation
                        or binding.get("slot_id", seat["seat_id"]) != seat["seat_id"]):
            return False
    return True


def pending_run_reference(seat: dict, actor: dict, wave: str) -> dict | None:
    """Join a terminal usage receipt to the locked, still-open operation. A run id alone is no bill."""
    from ouroboros.review_dispatch import recorded_invocation_tokens

    usage = actor.get("usage") or {}
    if (actor.get("operation_state") != "in_flight" or not _same_operation(seat, actor, wave)
            or not isinstance(usage, dict) or not isinstance(usage.get("cost_final"), bool)
            or len(recorded_invocation_tokens(seat) | recorded_invocation_tokens(actor)) > 1
            or not _run_reference(actor, usage.get("delegated_run_id"))):
        return None
    return _run_reference(seat, usage.get("delegated_run_id"))


def retained_run_fields(seat: dict, fresh: dict, *, actor: dict | None = None, wave: str = "") -> dict:
    """A final answer or a fresh bill can arrive without another look at the run's telemetry.
    A collector edits a copy of the old seat, so its actor must supply the matching run id.
    Only a still-open rejoin with nothing but the request can keep the previous price.
    """
    from ouroboros.review_ledger import ANSWERED_STATUSES, seat_open

    prior, current = seat.get("effective") or {}, fresh.get("effective") or {}
    source = fresh if actor is None else actor
    if not _same_operation(seat, source, wave) or prior.get("source") != "reviewer_slot_last_execution":
        return {}
    ref = seat.get("usage_ref") or (seat.get("outcome") or {}).get("usage_ref") or {}
    run = ref.get("delegated_run_id")
    bound = _run_reference(source, run)
    if run and (not bound or not _run_reference(seat, run)):
        return {}
    if current.get("source") == "reviewer_slot_last_execution":
        observed = source.get("usage") or source.get("usage_ref") or (source.get("outcome") or {}).get("usage_ref") or {}
        if (not run or observed.get("delegated_run_id") != run
                or current.get("route") not in ("agent_session", prior.get("route"))):
            return {}
        effective = {**current, **{k: prior[k] for k in ("model", "profile") if prior.get(k) and not current.get(k)}}
        if current.get("route") == "agent_session" and str(prior.get("route")).startswith("agent_session:"):
            effective["route"] = prior["route"]
        if fresh.get("status") in ANSWERED_STATUSES and not current.get("model") and effective.get("model"):
            return {"effective": effective, "observed_model": effective["model"]}
        return {"effective": effective}
    if (not seat_open(fresh) or current.get("source") != "requested" or fresh.get("usd") is not None
            or fresh.get("cost_usd") is not None or fresh.get("cost_kind") != "subscription"):
        return {}
    fields = {key: seat[key] for key in ("effective", "capability_delta", "usd", "cost_usd", "cost_kind") if key in seat}
    if bound:
        fields["usage_ref"] = {**ref, **bound}
    return fields


def with_open_gaps(rows: Any, sources: Any) -> list:
    """Project only this read's known run binding and preparation gap onto the same open seat/operation.

    Execution and price come from the locked ledger update. A later or superseded row and every verdict stay
    as recorded; this is never a settlement or watch input."""
    from ouroboros.helper_receipt import service_gap_fact
    from ouroboros.review_ledger import seat_open
    from ouroboros.review_session_custody import REVIEW_START_LOOKUP_ONLY

    def seat_key(row):
        key = (str(row.get("slot_id") or row.get("seat_id") or ""), str(row.get("operation_id") or ""))
        return key if all(key) else None

    observed = {}
    for source in sources:
        key = seat_key(source) if isinstance(source, dict) else None
        usage = source.get("usage") if key and isinstance(source.get("usage"), dict) else {}
        if key:
            gap = service_gap_fact(source) or service_gap_fact(source.get("outcome")) or service_gap_fact(usage.get("review_source_delivery"))
            run = usage.get("delegated_run_id") or (source.get("usage_ref") or {}).get("delegated_run_id")
            observed[key] = gap, run

    def project(row):
        if not isinstance(row, dict) or not seat_open(row) or seat_key(row) not in observed:
            return row
        gap, run = observed[seat_key(row)]
        if usage_ref := _run_reference(row, run):
            row = {**row, "usage_ref": usage_ref}
            if row.get("failure_code") == REVIEW_START_LOOKUP_ONLY:
                for key in ("failure_code", "reported_cause", "raw_text"):
                    row.pop(key, None)
        return {**row, **gap} if gap and not row.get("service_gap") else row

    return [project(row) for row in rows]


def review_event_identity(request: Any) -> Dict[str, str]:
    """Known task/root/parent/wave identity of a review event (#1578 B1).

    The request's own task and resolved wave, the bound usage scope's lineage;
    nothing is looked up from history, and an unknown id stays absent.
    """
    from ouroboros.usage_accounting import current_usage_scope

    scope = current_usage_scope()
    identity = {"task_id": str(getattr(request, "task_id", "") or getattr(scope, "task_id", "") or ""),
                **{key: str(getattr(scope, key, "") or "") for key in ("root_task_id", "parent_task_id")},
                "review_wave_id": str(getattr(request, "resolved_wave_id", "")
                                      or getattr(scope, "review_wave_id", "") or "")}
    return {key: value for key, value in identity.items() if value}
