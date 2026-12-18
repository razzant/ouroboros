"""UsageScope-to-custody attribution for delegated review sessions."""

from __future__ import annotations

import copy
from typing import Any, Dict, Tuple

from ouroboros._usage_rows import REVIEW_ATTRIBUTION_KEYS
from ouroboros.event_usage import event_token_counts
from ouroboros.helper_receipt import service_gap_fact


def _session_cost_facts(summary: dict, attempt_execution: Any) -> dict:
    from ouroboros.delegate_custody_usage import disclosed_cost

    cash = disclosed_cost(summary, attempt_execution=attempt_execution)
    spend, final = cash["cost_usd"], cash["cost_final"]
    return {"cost": spend if final else None, "cost_disclosed_usd": spend, "cost_final": final,
            "cost_estimated": cash["cost_estimated"], "cost_partial": cash["cost_partial"]}


def _combined_cost_facts(parts: list[dict]) -> dict:
    from ouroboros._usage_response import provider_cost_value

    amounts = [part["cost_disclosed_usd"] for part in parts if part["cost_disclosed_usd"] is not None]
    spend = provider_cost_value(sum(amounts)) if amounts else None
    partial = any(part["cost_partial"] or part["cost_disclosed_usd"] is None for part in parts)
    estimated = any(part["cost_estimated"] for part in parts)
    final = spend is not None and not partial and not estimated
    return {"cost": spend if final else None, "cost_disclosed_usd": spend, "cost_final": final,
            "cost_estimated": estimated, "cost_partial": partial}


def session_usage_facts(run_id: str, *, requested_route: str = "",
                        observed_attempt: Any = None, summary: Any = None,
                        attempt_execution: Any = None) -> Dict[str, Any]:
    """A reviewer session's own usage identity for its ``llm_usage`` row (#1578).

    The ``claudexor`` receipt keeps the run, the requested route, the final
    attempt's delegated route and that observed attempt separately: a request
    echo or an earlier attempt is never an observation. Token counters are the
    run summary's disclosed native counts (the ledger's ``subscription_session``
    sources), null when the harness disclosed none; the light verdict-extraction
    call reports its own usage, never these.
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
        **_session_cost_facts(summary, attempt_execution),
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
                        summary: dict, attempt_execution: Any, previous: list,
                        combined_summary: dict | None = None, source_delivery: dict | None = None) -> Dict[str, Any]:
    """Keep per-run identity/attempts beside the continued session's cash subtotal.

    The final run's attempts describe only that run, never the combined chain.
    The same assembly covers a successful return and a failed successor.
    """
    part = session_usage_facts(run_id, requested_route=requested_route, observed_attempt=observed_attempt,
                               summary=summary, attempt_execution=attempt_execution)
    if source_delivery is not None:
        part["review_source_delivery"] = copy.deepcopy(source_delivery)
    usage = dict(part)
    if combined_summary is not None:
        if previous:
            usage = session_usage_facts(run_id, requested_route=requested_route, observed_attempt=observed_attempt,
                                        summary=combined_summary)
        usage.update(combined_summary["_cost_facts"])
    elif previous:  # Failure before a combined summary: the same operation still owns its observed runs.
        usage.update(_combined_cost_facts([*previous, part]))
    if previous:
        usage["session_usage_events"] = [*previous, part]
    return usage


def combined_session_usage(custody: Any, stopped: list[Dict[str, Any]],
                            detail: Dict[str, Any]) -> Tuple[Any, bool, Dict[str, Any]]:
    """Fold each run's selected cash evidence; partial positive cash stays nonfinal.

    Per-run usage retains the original attempts, including any unpriced remainder.
    This subtotal does not establish an upper bound on the whole chain.
    """
    details = [*stopped, detail]
    summaries = [custody.summary_of(item) for item in details]
    cost_facts = _combined_cost_facts([_session_cost_facts(summary, item.get("attemptExecution"))
                                      for summary, item in zip(summaries, details)])
    spend, estimated = cost_facts["cost_disclosed_usd"], cost_facts["cost_estimated"]
    combined = dict(summaries[-1])
    if stopped:
        combined.pop("inputTokenUsage", None)  # per-run facts travel separately, not on a chain total
        for key in ("inputTokens", "outputTokens", "cachedInputTokens"):
            values = [item.get(key) for item in summaries]
            combined[key] = sum(values) if all(type(v) in (int, float) for v in values) else None
    combined.update(spendUsd=spend, spendEstimated=estimated)
    combined["_cost_facts"] = cost_facts
    return spend, estimated, combined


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
    """Keep a started reviewer's observed execution and cash facts, even if it gave no verdict."""
    return {key: usage[key] for key in ("provider", "requested_route", "delegated_route", "resolved_model",
                                        "observed_attempt", "claudexor", "review_source_delivery", "attempt_execution",
                                        "cost", "cost_disclosed_usd", "cost_final", "cost_partial", "cost_estimated") if key in usage}


def claim_exception_usage(exc: BaseException) -> dict:
    """Project the engine's start fate separately from the original failure and from metered calls."""
    from ouroboros.delegate_engine_claims import review_cost_gap

    fate = getattr(exc, "engine_claim", "")
    return {**({"engine_claim": fate} if fate else {}), **review_cost_gap(getattr(exc, "claim_resolution", None))}


def claim_failure_details(usage: dict) -> dict:
    """The existing typed failure carrier retains the public claim receipt across cold wave settlement."""
    return {key: usage[key] for key in ("engine_claim", "claim_resolution") if usage.get(key)}


def recorded_source_delivery(invocation: dict) -> Dict[str, Any]:
    """A cold receipt's ``review_source_delivery``: only what THIS paid start recorded, its TTL intent and, where its
    work-order source request kept them, its ``strict_model`` decision, ``service_gap`` code and Plan page addresses;
    never a live catalog's."""
    from ouroboros.workspace_preflight import preparation_failure

    recorded = invocation.get("work_order_source_request")
    recorded = recorded if isinstance(recorded, dict) else {}
    strict_model, gap = recorded.get("strict_model"), preparation_failure(recorded.get("service_gap"))
    delivery = {"prompt_cache_ttl": invocation.get("prompt_cache_ttl"), "service_gap": gap,
                "strict_model": strict_model if isinstance(strict_model, dict) else None}
    if invocation.get("surface") == "plan_review" and isinstance(recorded.get("turn_sources"), dict):
        delivery["turn_sources"] = recorded["turn_sources"]
    return {key: copy.deepcopy(value) for key, value in delivery.items() if value}


def prompt_page_delivery(recorded: Any) -> Dict[str, Any]:
    """On an already verified Plan start, a page of the prompt supersedes its layout's inline count."""
    pages = recorded.get("turn_sources") if isinstance(recorded, dict) else None
    prompt = pages.get("prompt") if isinstance(pages, dict) else None
    return {"turn_sources": {"prompt": dict(prompt)}} if isinstance(prompt, dict) and prompt else {}


def recovered_producer_usage(payload: dict, invocation: dict | None) -> dict:
    """An old attach-only producer may lack paging evidence. Its own already-verified run can supply it."""
    usage = dict(payload.get("usage") or {})
    if (invocation is not None and invocation.get("surface") == "plan_review"
            and usage.get("delegated_run_id") and usage["delegated_run_id"] == invocation.get("run_id")):
        delivery = usage.get("review_source_delivery") or {}
        if (isinstance(delivery, dict) and "turn_sources" not in delivery
                and (page := prompt_page_delivery(invocation.get("work_order_source_request")))):
            usage["review_source_delivery"] = {**delivery, **page}
    return usage


def pending_custody_facts(state: Any) -> Dict[str, Any]:
    """What a seat's row repeats of its shared custody cell (``retry_state``) when no run reported for it (the waiter's
    timeout, a Pause or wait-only detach, a start whose answer was lost): the exact pending invocation and run ids and,
    beside a pending start, its recorded service gap and Plan prompt page. Nothing is read."""
    state = state.copy() if isinstance(state, dict) else {}  # the producer may clear its ids while the waiter reads
    ids = {key: str(state[key]) for key in ("pending_invocation_id", "delegated_run_id") if state.get(key)}
    return {**ids, **(pending_source_delivery(state, include_prompt_page=True) if ids.get("pending_invocation_id") else {})}


def pending_delivery_fields(recorded: Any, *, include_prompt_page: bool) -> Dict[str, Any]:
    """Facts kept beside the pending token on both a fresh submission and a verified rejoin."""
    delivery = service_gap_fact(recorded)
    if include_prompt_page:
        delivery.update(prompt_page_delivery(recorded))
    return delivery


def pending_source_delivery(recorded: Any, *, include_prompt_page: bool) -> Dict[str, Any]:
    """The bare failed-preparation code and, for Plan, the prompt page, from the same start's recorded delivery."""
    delivery = pending_delivery_fields(recorded, include_prompt_page=include_prompt_page)
    return {"review_source_delivery": delivery} if delivery else {}


def join_pending_source_delivery(actor: Any, recorded: Any) -> Any:
    """Join the verified start's pending delivery facts; ``recorded_source_delivery`` admits pages only for Plan."""
    if delivery := pending_delivery_fields(recorded, include_prompt_page=True):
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


def with_open_gaps(rows: Any, sources: Any) -> list:
    """Project only this read's known run binding and preparation gap onto the same open seat/operation.

    A later or superseded row and every verdict stay as recorded; this is never a settlement or watch input."""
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
        if run:
            usage_ref = dict(row.get("usage_ref") or {})
            usage_ref["delegated_run_id"] = usage_ref.get("delegated_run_id") or run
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
