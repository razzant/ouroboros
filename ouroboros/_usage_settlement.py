"""Normalize settlement evidence outside the ledger's monetary transaction.

The writer owns transitions. This projection selects usage and price facts for each row;
passing in the estimator keeps ``usage_accounting.estimate_cost_optional`` patchable.

A DeepSeek attempt is priced only from the evidence pinned on its own reserved row
(``pricing_catalog.pin_tariff``), never a later catalog, and only for a key billed in USD:
a text call when the whole interval from the row's dispatch to this settlement (a reading
taken after the answer arrived, so never shorter than the call) lies in the entry's
published off-peak windows; a search answered HTTP 200 with results, one request.
Anything else, including incomplete usage, stays unknown; provider cash wins.

The exact free OpenRouter rejections and sends cut to free a local engine for a waiting owner
(``yielded_settlement``) settle without usage."""

from __future__ import annotations

import copy
import json
import math
import pathlib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import chain
from typing import Any, Dict, Optional, Tuple

from ouroboros._usage_response import (
    _METADATA_CARRIER_KEYS, _PRICE_AMOUNTS, _STANDARD_AMOUNTS, _billing_reports, _confirmed_zero_bill,
    _metadata_carriers, _reconcile_failure_price, _reported_token_count, _reported_token_usage, _reported_usage_empty,
    _response_failed, _valid_count, _work_counter_items, cache_write_split, cache_write_total,
    chat_usage_fields, chat_usage_receipt, failed_chat_completion, merge_usage_reports, model_response_fields,
    nontext_counts, observed_processing_mode, physical_failure_evidence,
    physical_timing_fields, processing_receipt, provider_cost_value, provider_failure_payload, provider_token_counts,
    provider_tool_work, refusal_body_conflicts, refusal_conflicts, reply_upstream, reported_price,
    stream_attempt_receipt, stream_shows_work, text_token_counts, update_snapshot, usage_from_response,
)
from ouroboros.credit_admission_evidence import OPERATION, drop_host_facts, raw_fields
from ouroboros.manual_pricing import pinned, stream_tier
from ouroboros.provider_models import aimlapi_reply_meta
from ouroboros.zai_chat import interrupted_stream_bill, interrupted_usage, private_batch_diagnostic


@dataclass(frozen=True)
class ProviderJob:
    """An adapter's explicit job receipt. Arbitrary provider JSON cannot opt in via a status key."""

    TERMINAL = frozenset({"completed", "failed", "cancelled", "expired"})
    payload: dict
    status: str

    class Projection(dict):
        """Only adapter-validated fields are operational. The private source is not a JSON field."""

        def __init__(self, source: dict, **fields):
            super().__init__(fields)
            self.source = source

    def local_response_fields(self) -> dict:
        """A matched job receipt ends the local model handoff independently of tool custody and money."""
        matched = (isinstance(self.payload, dict) and self.payload.get("status") == self.status
                   and isinstance(self.payload.get("id"), str) and bool(self.payload["id"]))
        if self.status in {"pending", "in_progress"}:
            if not matched:
                raise ValueError("Missing matching accepted job receipt")
            return {"reason": "provider_job_pending", "provider_job_status": self.status, "local_response_ended": True}
        return {"local_response_ended": True} if matched and self.status in self.TERMINAL else {}

    def terminal_fields(self, reservation) -> dict:
        """One observation for immediate replies and revision-checked recovery; failure never implies free."""
        if (self.status not in self.TERMINAL
                or not isinstance(self.payload, dict) or self.payload.get("status") != self.status):
            raise ValueError("Missing matching terminal job status")
        fields: dict = {"provider_job_status": self.status}
        if self.status != "completed":
            fields["physical_failure"] = physical_failure_evidence(
                reservation.drive_root, reservation.attempt_id, payload=self.payload, job_failure=True,
                private_body=self.payload.source if isinstance(self.payload, self.Projection) else None)
        return fields


def received_usage(reservation, request, response, payload, extractor):
    """Which frames and tariffs a received reply can use, before its settlement transaction."""
    from ouroboros.kimi_code import is_kimi_profile
    from ouroboros.pricing import openrouter_has_conditional_media

    if receipt := chat_usage_receipt(response):
        receipt.tiers.every_frame = receipt.attempt_id == reservation.attempt_id and (
            pinned(reservation.manual_tariff) is not None or failed_chat_completion(payload))
    reported_only = (request.provider_reported_cost_only or request.unpriced_add_on
                     or (request.provider == "openrouter" and request.has_nontext_input and openrouter_has_conditional_media(request.model)))
    usage, cost, final = (extractor(response, payload=payload, provider=request.provider, opencode_go=reservation.opencode_go,
                                    provider_reported_cost_only=reported_only) if extractor is usage_from_response else extractor(response))
    usage = dict(usage or {})
    if is_kimi_profile({"provider": request.provider, "profile": request.connection_profile}):
        usage.pop("prompt_cache_ttl", None)  # a Kimi reply states no cache tier: the accepted attempt's own, or none
    if request.prompt_cache_ttl and not usage.get("prompt_cache_ttl"):
        usage["prompt_cache_ttl"] = request.prompt_cache_ttl
    return usage, cost, final


def has_nontext_usage(usage) -> bool:
    """Aggregate prompt totals cannot price reported audio/image usage as text. A null count is unreported (an SDK
    model fills its absent detail fields with None), not usage; any other nonzero value, or a non-text modality
    without a zero count, is."""
    return any(count != 0 for count in nontext_counts(usage))


_MALFORMED = object()


def _exact(source: Any, key: str) -> Any:
    """``None`` when absent, ``_MALFORMED`` when not a nonnegative integer, else the count."""
    if isinstance(source, Mapping) and (value := source.get(key)) is not None:
        return value if type(value) is int and value >= 0 else _MALFORMED
    return None


def _billed_tokens(usage: Mapping[str, Any]) -> Tuple[Optional[Tuple[int, int, int]], str]:
    """``(prompt, cache hit, completion)`` when the reply states its whole billed split, else why not. An absent
    hit count is unknown, never zero; DeepSeek states it twice (top level and details), and both must agree. A
    stated total must be prompt plus completion, and stated reasoning lies within completion (priced there once);
    an absent total or reasoning count is not required. Validate the pre-coercion witness when present: exact
    integers only, so a malformed reported count never becomes a known tariff."""
    nontext = has_nontext_usage(usage)
    usage = usage.get("_reported_token_usage", usage)
    counts = {key: _exact(usage, key) for key in ("prompt_tokens", "completion_tokens", "prompt_cache_hit_tokens",
                                                  "prompt_cache_miss_tokens", "cache_write_tokens", "total_tokens")}
    detail_hit = _exact(usage.get("prompt_tokens_details"), "cached_tokens")
    reasoning = _exact(usage.get("completion_tokens_details"), "reasoning_tokens")
    writes = [counts["cache_write_tokens"], _exact(usage, "cache_creation_input_tokens")]
    for detail in ("prompt_tokens_details", "input_tokens_details"):
        writes.extend(_exact(usage.get(detail), key) for key in (
            "cache_write_tokens", "cache_creation_tokens", "cache_creation_input_tokens"))
    writes.extend(_exact(usage.get("cache_creation"), key) for key in (
        "ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens"))
    if _MALFORMED in (*counts.values(), detail_hit, reasoning, *writes):
        return None, "usage_malformed"
    prompt, completion, miss = counts["prompt_tokens"], counts["completion_tokens"], counts["prompt_cache_miss_tokens"]
    if prompt is None or completion is None:
        return None, "usage_unreported"
    if counts["total_tokens"] is not None and counts["total_tokens"] != prompt + completion:
        return None, "usage_total_inconsistent"
    if reasoning is not None and reasoning > completion:
        return None, "reasoning_exceeds_completion"
    hits = {value for value in (counts["prompt_cache_hit_tokens"], detail_hit) if value is not None}
    if len(hits) != 1:
        return None, "cache_hit_unreported" if not hits else "cache_hit_reports_disagree"
    hit = hits.pop()
    if hit > prompt or (miss is not None and hit + miss != prompt):
        return None, "cache_split_inconsistent"
    if any(writes) or nontext:
        return None, "usage_unpriced_class"
    return (prompt, hit, completion), ""


def _pinned_attempt(reservation) -> Tuple[Dict[str, Any], str]:
    """The reserved row's own pinned evidence and its dispatch instant: the carrier every settler shares. An unread row
    is not an unpinned one: it raises, so the settlement cannot write the pin away."""
    from ouroboros import usage_store
    from ouroboros._usage_wait import once_more

    def read():
        with usage_store.read(reservation.drive_root) as txn:
            return txn.conn.execute("SELECT ts_dispatched, extra FROM attempts WHERE attempt_id=?",
                                    (str(reservation.attempt_id),)).fetchone()
    if (record := once_more(read)) is None:
        return {}, ""  # no row yet: a receipt recorded whole (``record_received_attempt``)
    evidence = json.loads(record["extra"]).get("cost_evidence")
    return (evidence if isinstance(evidence, dict) else {}), str(record["ts_dispatched"] or "")


def _pinned_price(evidence: Mapping[str, Any], usage: Mapping[str, Any],
                  dispatched_at: str) -> Tuple[Optional[float], Dict[str, Any]]:
    """``(cost, tariff_pricing facts)`` of a DeepSeek attempt from its pinned quote; cost None is unknown."""
    from ouroboros import pricing_catalog as catalog

    quote = evidence.get("tariff_quote")
    settled_at = datetime.now(timezone.utc)
    try:
        start = datetime.fromisoformat(dispatched_at)
        sent_on = start.astimezone(timezone.utc).date() if start.tzinfo else None
    except ValueError:
        start = sent_on = None
    if sent_on is None:
        return None, {"interval": [dispatched_at, settled_at.isoformat()], "unpriced": "dispatch_instant_unknown"}
    # The pinned quote is judged on the day it was sent: a later retirement never unprices a call made before it.
    per_query = catalog.per_query_terms(quote, on=sent_on)
    terms = None if per_query is not None else catalog.off_peak_terms(quote, on=sent_on)
    currency = (evidence.get("account_currency") or {}).get("currency")
    if per_query is None and terms is None:
        return None, {"unpriced": "no_applicable_quote"}
    if per_query is None and evidence.get("input") != "text":
        return None, {"unpriced": "media_input_unqualified"}  # aggregate usage could price media as text
    if currency != "USD":
        return None, {"unpriced": "currency_not_usd" if currency else "currency_unknown"}
    if per_query is not None:
        outcome = evidence.get("outcome")  # gateways/search_api.search_usage: the guide's billable answer or why not
        if outcome != "results" or evidence.get("http_status") != 200:
            return None, {"unpriced": f"search_{outcome or 'outcome_unknown'}"}
        return per_query, {"billable_requests": 1}
    facts: Dict[str, Any] = {"interval": [dispatched_at, settled_at.isoformat()]}
    tokens, reason = _billed_tokens(usage)
    if reason or tokens is None:
        return None, {**facts, "unpriced": reason}
    if not catalog.wholly_off_peak(terms["windows"], start, settled_at):
        return None, {**facts, "unpriced": "not_wholly_off_peak"}
    prompt, hit, completion = tokens
    rates = terms["rates"]
    cost = ((prompt - hit) * rates["input_cost_per_token"] + hit * rates["cache_read_input_token_cost"]
            + completion * rates["output_cost_per_token"])
    return cost, {**facts, "period": "off_peak", "rates": dict(rates),
                  "tokens": {"prompt": prompt, "cache_hit": hit, "completion": completion}}


def _manual_price(reservation, usage: Mapping[str, Any], cache_usage: Dict[str, Any], prompt_tokens: Optional[int],
                  completion_tokens: Optional[int], *, billed: bool) -> Tuple[Optional[float], Dict[str, Any]]:
    """``(cost, tariff_pricing facts)`` of an attempt from the owner's tariff it pinned (``manual_pricing``), the one
    verdict its reply, reservation and Costs split read; cost None is unknown, ``unpriced`` says why: a bill its text
    counts alone cannot carry (a provider-run tool asked or reported, media, a special processing mode served, money
    the reply stated without its whole, unless ``billed`` already holds the amount) or counts that do not name each
    token's class once (an unreported total, a stated total that is not prompt plus completion, reads and writes
    beyond the prompt)."""
    from ouroboros.manual_pricing import served_ordinary
    from ouroboros.pricing import _cost_from_pricing

    own = reservation.manual_tariff if isinstance(reservation.manual_tariff, Mapping) else {}
    facts: Dict[str, Any] = {"source": "manual", "key": str(own.get("key") or "")}
    details = usage.get("cost_details") if isinstance(usage.get("cost_details"), Mapping) else {}
    classes = sum(int(cache_usage.get(key) or 0) for key in ("cached_tokens", "cache_write_tokens"))
    reason = (own.get("unpriced") or ("tariff_invalid" if (pin := pinned(own)) is None else "")
              or ("add_on" if provider_tool_work(usage) else "")
              or ("usage_nontext" if has_nontext_usage(usage) or reservation.has_nontext_input else "")
              or ("processing_mode" if not served_ordinary(usage) else "")
              or ("usage_partial" if usage.get("cost_coverage") == "partial" or usage.get("cache_write_tokens_invalid")
                  else "")
              or ("usage_unreported" if None in (prompt_tokens, completion_tokens) else "")
              or ("usage_total_inconsistent" if _stated_total_contradicts(usage, prompt_tokens, completion_tokens)
                  else "")
              or ("cache_split_inconsistent" if classes > prompt_tokens else "")
              or ("bill_partial" if not billed and (usage.get("cost"), details.get("upstream_inference_cost")) != (None, None)
                  else ""))
    cost = None if reason else _cost_from_pricing(pin, prompt_tokens, completion_tokens, cache_usage)
    if cost is not None and not math.isfinite(cost):
        cost, reason = None, "amount_nonfinite"  # rates too large to multiply out: unknown, never infinite money
    return cost, {**facts, "unpriced": reason or "usage_unpriced_class"} if cost is None else facts


def _stated_total_contradicts(usage: Mapping[str, Any], prompt: Optional[int], completion: Optional[int]) -> bool:
    """Whether the reply states a total that is not its prompt plus completion (``_billed_tokens``' rule, on the
    reported witness): which tokens were billed is then unknown, so no tariff prices them. A side the reply states
    under no Chat name (Responses' ``input_tokens``/``output_tokens``, a native prompt the host builds inclusive) is
    the count about to be priced; a reply that states no total says nothing."""
    usage = usage.get("_reported_token_usage", usage)
    counts = [_exact(usage, "prompt_tokens"), _exact(usage, "completion_tokens"), _exact(usage, "total_tokens")]
    counts[:2] = [own if own is not None else priced for own, priced in zip(counts, (prompt, completion))]
    return (None not in counts and _MALFORMED not in counts) and counts[2] != counts[0] + counts[1]


def _cloudru_price(reservation, usage: Dict[str, Any], cache: Dict[str, Any],
                   prompt: Optional[int], completion: Optional[int], *, billed: bool) -> Optional[float]:
    from ouroboros._usage_response import malformed_token_counts
    from ouroboros.pricing import cloudru_cost

    if (usage.get("cost_invalid") or usage.get("cost_coverage") == "partial" or not (prompt or completion)
            or None in (prompt, completion) or usage.get("cache_write_tokens_invalid")
            or malformed_token_counts(usage) or _stated_total_contradicts(usage, prompt, completion)
            or sum(int(cache.get(name) or 0) for name in ("cached_tokens", "cache_write_tokens")) > prompt
            or provider_tool_work(usage) or (not billed and usage.get("cost_details"))):
        return None
    return cloudru_cost(reservation.cloudru_tariff, prompt, completion, cache,
                        nontext=reservation.has_nontext_input or has_nontext_usage(usage))


def pinned_reply_price(row: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """What a settled row shows its reply when a pinned tariff priced it (DeepSeek, Cloud.ru, manual): the
    row's own amount with the counts and route it priced, which the attempt's capture carries to the reply
    (``settled_cost_facts``); None for any other row."""
    priced = ((row or {}).get("cost_evidence") or {}).get("tariff_pricing")
    if (not isinstance(priced, dict) or "unpriced" in priced or row.get("state") != "settled"
            or row.get("cost_usd") is None or row.get("cost_final")):
        return None
    return {key: copy.deepcopy(row.get(key)) for key in (
        "cost_usd", "price_source", "cost_basis", "prompt_tokens", "completion_tokens", "provider", "model")}


def settled_cost_facts(reply_usage: Mapping[str, Any], *, attempt_id: str = "") -> Dict[str, Any]:
    """The amount the pinned tariff settled on this reply's own attempt row, so the reply shows exactly that and is
    never priced again: its settlement's row as this context's last attempt capture carries it
    (``pinned_reply_price``), with no ledger read. A row that did not settle these very counts on this route, or
    that no pin priced, is not borrowed."""
    from ouroboros.usage_accounting import last_physical_attempt_capture

    capture = last_physical_attempt_capture()
    if reply_usage.get("provider") == "cloudru" and (not attempt_id or getattr(capture, "attempt_id", None) != attempt_id):
        return {}
    row = getattr(capture, "settled_price", None)
    if not isinstance(row, Mapping) or any(
            row.get(key) != _reported_token_count(reply_usage, key) for key in ("prompt_tokens", "completion_tokens")) \
            or (row.get("provider"), row.get("model")) != (reply_usage.get("provider"), reply_usage.get("resolved_model")):
        return {}
    return {"cost": float(row["cost_usd"]), "cost_estimated": True,
            **{key: row[key] for key in ("price_source", "cost_basis") if row.get(key)}}


def attempt_money_fact(drive_root: Any, attempt_id: Any) -> Dict[str, Any]:
    """What the ledger settled for one attempt, for the display event that names it (``ledger_attempt_ids``): its
    amount (None: unknown), whether that is the provider's final amount or the ledger's own estimate, whether the
    row found a reported amount unreadable (``cost_invalid``, the settlement's own fact) and the row's counts.
    The reader prices nothing itself. A display read (``usage_store.read(allow_stale=True)``): it never holds its
    caller for the money wait. Empty when the row cannot be read in that wait or is not settled: the event then
    states none of these."""
    from ouroboros import usage_store

    try:
        with usage_store.read(drive_root, allow_stale=True) as txn:
            row = txn.attempt(str(attempt_id))
    except Exception:
        return {}
    if not row or row.get("state") != "settled":
        return {}
    cost = provider_cost_value(row.get("cost_usd"))
    counts = ("prompt_tokens", "completion_tokens", "cached_tokens", "cache_write_tokens")
    return {"cost": cost, "cost_final": cost is not None and bool(row.get("cost_final")),
            "cost_estimated": cost is not None and bool(row.get("cost_estimated")),
            "cost_invalid": cost is None and bool(row.get("cost_invalid")),
            **{key: row.get(key) for key in counts}}


def _provider_rejection(exc: BaseException, phrase: str, code: int) -> bool:
    """Match one existing OpenRouter rejection signature."""
    text = str(exc or "").lower()
    if phrase not in text:
        return False
    status = getattr(exc, "status_code", None)
    try:
        status = int(status) if status is not None else None
    except (TypeError, ValueError):
        status = None
    return status == code or f"error code: {code}" in text or f'"code": {code}' in text or f"'code': {code}" in text


def _is_pre_routing_rejection(exc: BaseException, *, payload: Any = None) -> bool:
    """True for free OpenRouter router-side 404 rejections (zero upstream attempts)."""
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    try:
        status = int(status) if status is not None else None
    except (TypeError, ValueError):
        status = None
    body = payload if isinstance(payload, Mapping) else provider_failure_payload(exc)
    if status is None and isinstance(body, Mapping) and isinstance(body.get("error"), Mapping):
        raw_code = body["error"].get("code")
        status = raw_code if isinstance(raw_code, int) else None
    if status != 404 and not _provider_rejection(exc, "no endpoints found", 404):
        return False
    err_meta = (body.get("error") or {}).get("metadata") if isinstance(body, Mapping) and isinstance(body.get("error"), Mapping) else None
    if isinstance(err_meta, Mapping) and err_meta.get("provider_name"):
        return False  # upstream provider answered 404, not OpenRouter's router
    or_meta = body.get("openrouter_metadata") if isinstance(body, Mapping) else None
    if isinstance(or_meta, Mapping):
        attempts = or_meta.get("attempts")
        if (isinstance(attempts, list) and len(attempts) > 0) or or_meta.get("attempt"):
            return False
        if attempts == [] or "ineligibility_reasons" in or_meta:
            return True
    return _provider_rejection(exc, "no endpoints found", 404) or _provider_rejection(exc, "no endpoints available", 404)


def _is_tos_rejection(exc: BaseException) -> bool:
    """True for the exact free OpenRouter ToS-policy 403 signature."""
    return _provider_rejection(exc, "prohibited due to a violation of provider terms of service", 403)


def openrouter_http_400(request, exc: BaseException, payload: Any) -> bool:
    """The bound public Chat POST returned a complete HTTP 400, regardless of its routing or billing evidence."""
    if request is None or request.provider != "openrouter":
        return False
    import httpx
    from ouroboros.openrouter_attribution import is_public_openrouter_api
    from ouroboros.openrouter_cost import is_bound_chat_post

    binding = request.provider_receipt_binding or {}
    response = getattr(exc, "response", None)
    error = payload.get("error") if isinstance(payload, dict) else None
    if (not is_public_openrouter_api(binding.get("endpoint")) or not is_bound_chat_post(binding, response)
            or response.status_code != 400 or getattr(exc, "status_code", None) not in (None, 400)
            or not isinstance(error, dict) or type(error.get("code")) is not int or error["code"] != 400
            or error.get("status_code") not in (None, 400)
            or any(getattr(exc, flag, False) for flag in ("response_body_error", "refusal_envelope_conflict",
                                                       "stream_incomplete", "explicit_timeout", "receiver_abandoned"))
            or any(getattr(exc, key, None) is not None for key in (
                "stream_receipt", "stream_usage", "stream_prior_usage", "stream_terminal_usage"))):
        return False
    try:
        return bool(response.content)  # never open or drain an unread stream here
    except (RuntimeError, httpx.ResponseNotRead):
        return False


def _router_work_conflicts(node: Any) -> bool:
    """A routing or billing carrier vetoes inferred zero even if another carrier says no attempts."""
    if not isinstance(node, dict):
        return True
    if (type(node.get("attempt", 0)) is not int or node.get("attempt", 0) != 0
            or node.get("attempts", []) != [] or node.get("is_byok", False) is not False
            or any(node.get(key) is not None for key in (
                "id", "generation_id", "provider", "raw", "usage",
                "cost_details", "upstream_inference_cost", *_PRICE_AMOUNTS))
            or provider_tool_work(node) or not _reported_usage_empty(node, _reported_token_usage(node))
            or refusal_body_conflicts(node, 400)):
        return True
    endpoints = node.get("endpoints", {})
    available = endpoints.get("available", []) if isinstance(endpoints, dict) else None
    return not isinstance(available, list) or any(
        not isinstance(row, dict) or row.get("selected") is not False for row in available)


def _openrouter_pre_upstream_400(reservation, request, exc: BaseException, payload: Any) -> bool:
    """The public Chat gateway's router receipt proves zero upstream attempts, not a zero price by itself."""
    # A sealed, text-only candidate's computed endpoint-pool bound uses fresh tariffs that rejected
    # an unpriced fee. An explicit cap, a model-level estimate or a later catalog supplies no such fact.
    if (request is None or request.candidate_measurement_kind != "canonical_json_v1"
            or not request.candidate_raw_sha256 or reservation.reservation_upper_bound_usd is None
            or request.max_budget_usd is not None or request.reservation_usd is not None
            or request.force_unknown_reservation or reservation.manual_tariff is not None
            or reservation.unpriced_add_on or reservation.has_nontext_input
            or not (request.estimate_ordinary_pool or request.provider_routing_pinned is not None)):
        return False
    if not openrouter_http_400(request, exc, payload) or exc.response.headers.get("x-generation-id"):
        return False
    error, router = payload["error"], payload.get("openrouter_metadata")
    if not isinstance(router, dict) or "attempt" not in router or router.get("is_byok") is not False:
        return False
    # Unlike a display's preferred list, an empty list must not shadow work in another supported carrier.
    receipt = getattr(exc, "openrouter_metadata", None)
    return not any(_router_work_conflicts(node) for node in (
        payload, error, router, error.get("metadata", {}), payload.get("metadata", {}),
        receipt if receipt is not None else {}))


def video_job_request(request) -> bool:
    return (getattr(request, "provider_receipt_binding", None) or {}).get("api_surface") == "video_generation"


def openrouter_free_rejection(reservation, request, exc: BaseException, payload: Any) -> str:
    """The basis for an inferred zero after an actual priced failure has already been considered."""
    if str(reservation.provider or "").strip().lower() != "openrouter" or reservation.provider_reported_cost_only:
        return ""
    # A gateway 400 must not fall through to the legacy text signatures for 403/404.
    wire_status = getattr(getattr(exc, "response", None), "status_code", None)
    error = payload.get("error", payload) if isinstance(payload, dict) else None
    if (wire_status == 400 or getattr(exc, "status_code", None) == 400
            or (isinstance(error, dict) and error.get("code") == 400)):
        reason = "pre_routing_rejection" if _openrouter_pre_upstream_400(reservation, request, exc, payload) else ""
    elif _is_pre_routing_rejection(exc, payload=payload):
        reason = "pre_routing_rejection"
    else:
        reason = "tos_rejection" if _is_tos_rejection(exc) else ""
    return reason if reason and not refusal_conflicts(exc, retained_payload=payload, for_zero=True) else ""


def failure_settlement_price(error: BaseException, payload: Any, provider: str, *, opencode_go: bool, facts=None):
    if opencode_go:
        # Go's only designated cash field may be explicitly estimated.
        for evidence in ({"usage": getattr(error, "stream_usage", None)}, payload):
            usage, cost, final = usage_from_response(evidence, opencode_go=True)
            if cost is not None:
                return usage, cost, final
        return None
    return (*priced, True) if (priced := priced_failure_usage(error, payload, provider, facts=facts)) else None


def unresolved_fields(reservation, reason, token_source):
    try:
        from ouroboros.observability import redact_projection

        safe_reason = str(redact_projection(str(reason or "provider_outcome_unknown")).value)
    except Exception:
        safe_reason = "provider_outcome_unknown:redaction_failed"
    return dict(reason=safe_reason[:500], **chat_usage_fields(token_source, reservation.attempt_id),
                **model_response_fields(token_source, reservation),
                **physical_timing_fields(token_source, reservation.attempt_id))


def failure_description(exc):
    """Keep the typed cause ahead of provider words, since the unresolved reason is bounded."""
    from ouroboros.transport_custody import attempt_custody_event_fields

    cause = attempt_custody_event_fields(exc).get("transport_cause_type")
    suffix = f" [cause: {cause}]" if cause else ""
    return f"{type(exc).__name__}{suffix}: {private_batch_diagnostic(exc) or exc}"


def _last_counter_work_report(frames, receipt, provider, *, has_alias) -> int:
    """Add counter evidence on the wire frame axis. On Z.ai an error can restate the same counters."""
    last = receipt.last_work_report if receipt is not None else -1
    if not has_alias and provider not in {"aimlapi", "zai"}:
        return last
    high_water: dict[tuple, dict[tuple, int | float]] = {}
    for index, frame in enumerate(frames):
        chat_alias = has_alias and receipt is not None and frame.get("type") != "message"
        sources = {("usage",): frame.get("usage")}
        for name in _METADATA_CARRIER_KEYS:
            if isinstance(meta := frame.get(name), dict):
                sources[(name,)] = meta
                sources[(name, "usage")] = meta.get("usage")
        detail = frame.get("error") if provider == "zai" else None
        nested = ((("usage",), detail.get("usage")),) if isinstance(detail, dict) else ()
        for source, usage in chain(sources.items(), nested):
            if not isinstance(usage, dict):
                continue
            seen = high_water.setdefault(source, {})
            if (tools := usage.get("server_tool_use")) and not isinstance(tools, dict):
                last = max(last, index)  # The provider signalled tool work without a readable count.
            for key, raw in _work_counter_items(_reported_token_usage(usage), usage):
                media = key[0] == "media"
                if raw is None and not media:
                    continue  # An absent token count is not new work.
                count = provider_cost_value(raw) if media else _valid_count(raw)
                if count is None:
                    last = max(last, index)  # Malformed counts and named modalities without a count are evidence.
                    continue
                # A trailer may first itemize already counted tokens or total the two known counts.
                # Keep the first split (even zero) so an actual increase still dates new work.
                parent = key[0].removesuffix("_details") if chat_alias and key[0].endswith("_tokens_details") else None
                if parent or key in (("prompt_tokens_details", "cached_tokens"), ("input_tokens_details", "cached_tokens")):
                    key = (key[1], "")
                elif key[0] in ("precached_prompt_tokens", "prompt_cache_hit_tokens", "cache_read_input_tokens"):
                    key = ("cached_tokens", "")
                prompt, completion = seen.get(("prompt_tokens", "")), seen.get(("completion_tokens", ""))
                included = key not in seen and (
                    key == ("cached_tokens", "") and count <= (prompt or 0)
                    or key == ("total_tokens", "") and prompt is not None and count - prompt == completion
                    or parent is not None and count <= seen.get((parent, ""), 0))
                if count > seen.get(key, 0) and not included:
                    last = max(last, index)
                seen[key] = max(seen.get(key, 0), count)
    return last


def _reports_after_work(reports, last_work_report, *, envelopes=0):
    """Newest-first wire reports at or after the latest work, including any SDK or error envelopes."""
    return max(envelopes, len(reports) - max(0, last_work_report))


def _phase_reports(frames, *, cumulative_meta=False):
    """Newest-first reports; keep the finished AI/ML phase's latest usable meta amount on its own frame."""
    ordered = reversed(frames)
    if cumulative_meta:
        reports = list(ordered)
        selected = next((index for index, frame in enumerate(reports) if provider_cost_value(
            aimlapi_reply_meta(frame, "aimlapi", "usage", "usd_spent")) is not None), None)
        ordered = (frame if selected in (None, index) else {key: val for key, val in frame.items() if key != "meta"}
                   for index, frame in enumerate(reports))
    return _billing_reports((frame, None) for frame in ordered)


def completed_stream_price(accumulator):
    """Project completed Chat or Messages money from its ordered reports, not the merged body."""
    from ouroboros.llm_stream import ChatAccumulator, response_price_snapshot

    frames = accumulator.usage_reports
    if (terminal_start := accumulator.terminal_usage_start) is None:
        return None

    receipt = accumulator.token_receipt
    provider = receipt.tiers.provider
    aimlapi = provider == "aimlapi"
    reports = _phase_reports(frames[terminal_start:], cumulative_meta=aimlapi) + _phase_reports(frames[:terminal_start])
    # A single positive bill keeps ordinary field priority, even across alias-only frames.
    # Separate reports (including wallet hints) must reconcile. Zero still needs the phase and work checks below.
    priced = ((frame, raw) for frame, _, raw in reports if response_price_snapshot(frame, usage_keys=_STANDARD_AMOUNTS))
    if not aimlapi and (sole := next(priced, None)) is not None and next(priced, None) is None:
        frame, raw = sole
        total = frame.get("total_cost_usd")
        amount, _, basis = reported_price(raw, total)
        if amount is not None and amount > 0 and provider_cost_value(total) != 0 and not (
                provider == "zai" and frame.get("is_byok") is True and raw.get("is_byok") is not True):
            return amount, False, basis, False
    has_alias = any(raw.get("cost_usd") is not None for _, _, raw in reports)
    last_work_report = _last_counter_work_report(frames, receipt, provider, has_alias=has_alias)
    # Reports are newest first. Later work makes even a finish-frame price provisional.
    terminal_count = min(len(frames) - terminal_start, _reports_after_work(reports, last_work_report))

    def eligible_zero(index):
        # Messages' start cannot price the answer. Chat may state the bill with its last counted output
        # before finish_reason arrives, provided no further work follows.
        return index < terminal_count or (
            not aimlapi and isinstance(accumulator, ChatAccumulator)
            and 0 <= last_work_report <= len(reports) - 1 - index
            and bool(_reported_token_count(reports[index][2], "completion_tokens", "output_tokens")))

    bill = _reconcile_failure_price(reports, terminal_count, provider=provider, prefer_standard=aimlapi,
                                    success_zero=eligible_zero, receipt=receipt)
    if bill.chosen is None:
        return None, bill.invalid, "", bill.disputed
    cost, selected = bill.chosen
    if cost == 0 and (not eligible_zero(selected) or (bill.invalid and not bill.confirmed_zero)):
        return None, True, "", False  # A provisional zero cannot be replaced by a tariff estimate.
    return cost, False, bill.basis, False


def priced_failure_usage(error: BaseException, payload: Any, provider: str, *, facts=None):
    """Settle whole bills from the failure's wire reports, never a second reading of the SDK body."""
    import httpx
    from ouroboros.llm_stream import AssembledResponse, IncompleteProviderStream, ProviderStreamError, RejectedProviderStream
    from ouroboros.transport_custody import is_processing_refusal

    stream_usage = getattr(error, "stream_usage", None)
    prior = getattr(error, "stream_prior_usage", None)
    stated = receipt.tiers.words() if (receipt := chat_usage_receipt(error)) else ()
    response = getattr(error, "response", None)
    if prior is None and isinstance(response, AssembledResponse):  # a returned reply was raised as a tier error
        prior = getattr(response, "stream_prior_usage", None)
    alternate = getattr(error, "refusal_alternate_payload", None)
    processing = is_processing_refusal(error)
    interrupted = getattr(error, "interrupted_tool_batch", False)
    reports = _billing_reports(((payload, getattr(response, "total_cost_usd", None)), (alternate, None)))
    end_of_envelopes = len(reports)
    terminal_frames = getattr(error, "stream_terminal_usage", None)
    prior_terminal = getattr(error, "stream_prior_terminal_count", 0)
    if provider == "zai" and prior is not None and prior_terminal:
        # Split on wire-frame positions before expanding each frame's body and nested error into bills.
        terminal_frames = [*prior[-prior_terminal:], *(terminal_frames or ())]
        prior, prior_terminal = prior[:-prior_terminal], 0
    aimlapi_error = provider == "aimlapi" and isinstance(error, ProviderStreamError)
    aimlapi_finish = provider == "aimlapi" and not aimlapi_error and terminal_frames is not None
    reports.extend(_phase_reports(terminal_frames or (), cumulative_meta=aimlapi_finish))
    terminal_count = len(reports)
    # A legacy cumulative view is not an additional report if the exact frames exist.
    reports.extend(_phase_reports(prior) if prior is not None else _billing_reports((
        ({"usage": stream_usage, "meta": getattr(error, "stream_meta", None)}, None),)))
    metadata = getattr(error, "openrouter_metadata", None)
    routing = (metadata,) if isinstance(metadata, dict) else ()
    hints = chain(routing, (meta for body, _, _ in reports for meta in _metadata_carriers(body)))
    has_alias = any(raw.get("cost_usd") is not None for _, _, raw in reports) or any(
        isinstance(raw := meta.get("usage"), dict) and raw.get("cost_usd") is not None for meta in hints)
    if (not interrupted and provider != "aimlapi" and prior is None and not processing and not has_alias
            and alternate is None and not isinstance(error, ProviderStreamError)
            and not _response_failed(payload) and not (provider == "openrouter" and isinstance(response, httpx.Response))):
        # Adapters without ordered reports may return one intact usage view.
        for source in ({"usage": stream_usage}, payload):
            usage, cost, final = usage_from_response(source, payload=source, provider=provider, provider_reported_cost_only=True)
            if final and cost is not None and (cost != 0 or source is not payload
                    or _confirmed_zero_bill(source, cost, final)
                    or not refusal_conflicts(error, check_stream_framing=False, retained_payload=payload)):
                return stream_tier(usage, stream_usage, stated), cost
        return None

    last_work_report = receipt.last_work_report if receipt is not None else -1
    after_work_count = len(reports)
    if prior is not None:
        if not aimlapi_error:  # An explicit AI/ML error is a new bill report; preceding frames are provisional.
            terminal_count += prior_terminal
            extra = (error.body,) if provider == "zai" and isinstance(error, ProviderStreamError) else ()
            counter_frames = chain(prior, terminal_frames or (), extra)
            last_work_report = _last_counter_work_report(counter_frames, receipt, provider, has_alias=has_alias)
        if provider == "zai":
            # The separate error frame is already in the envelopes; flatten earlier frames only after taking the suffix.
            frames = (*prior, *(terminal_frames or ()))
            after_work_count = end_of_envelopes + len(_phase_reports(frames[max(0, last_work_report):]))
        else:
            after_work_count = _reports_after_work(reports, last_work_report, envelopes=end_of_envelopes)
        terminal_count = min(terminal_count, after_work_count)
    direct_counts = (interrupted_usage(reports, stated)
                     if provider == "zai" and (interrupted or private_batch_diagnostic(error)) else None)
    if direct_counts is not None and facts is not None:
        facts.clear()
        facts.update(direct_counts)
    bill = (interrupted_stream_bill(reports, terminal_count, routing)
            if provider == "zai" and prior is not None else
            _reconcile_failure_price(reports, terminal_count, routing=routing, provider=provider, receipt=receipt,
                                     prefer_standard=aimlapi_finish and not end_of_envelopes))
    if facts is not None and bill.invalid and (provider in {"aimlapi", "zai"} or interrupted
                                              or has_alias and not bill.partial_wallet):
        facts["cost_invalid"] = True
        if bill.disputed:
            facts["_failure_price_disputed"] = True
    if bill.chosen is None:
        return None
    cost, selected = bill.chosen
    if cost == 0:
        def counted_chat(index):
            report, _, raw = reports[index]
            return (report.get("object") != "response" and report.get("type") != "message"
                    and _reported_token_count(raw, "completion_tokens", "output_tokens"))

        if aimlapi_error and selected >= end_of_envelopes:
            return None  # Only the error itself can declare a final zero after a provider rejection.
        stale = selected >= after_work_count
        work = stream_shows_work(stream_attempt_receipt(error))
        unfinished_aimlapi_zero = (provider == "aimlapi" and prior is not None and not aimlapi_finish
                                   and selected >= terminal_count and (last_work_report >= 0 or work))
        choice_final = end_of_envelopes <= selected < terminal_count
        unproved_zero = interrupted and (selected >= terminal_count or not (choice_final or bill.confirmed_zero))
        # A repeated alias cannot demote a standard zero covering the same work, even before finish.
        # The alias alone cannot price work, including input-only usage and a Response without any deltas.
        alias_zero = False
        if not bill.confirmed_zero and reports[selected][2].get("cost_usd") is not None:
            if selected >= end_of_envelopes:
                selected = next((i for i in range(selected, after_work_count)
                                 if (i < terminal_count or receipt and (not choice_final or not interrupted and counted_chat(i)))
                                 and provider_cost_value(reports[i][2].get("cost")) == 0), selected)
            alias_zero = provider_cost_value(reports[selected][2].get("cost")) != 0 and (
                last_work_report >= 0 or work or refusal_body_conflicts({"usage": stream_usage}, for_zero=True)
                or any(refusal_body_conflicts(body, for_zero=True) for body, _, _ in reports))
        if stale or unfinished_aimlapi_zero or unproved_zero or alias_zero:
            if facts is not None:
                if alias_zero or provider == "aimlapi" or interrupted and bill.partial_wallet:
                    facts["_failure_price_disputed"] = True  # Unaccounted wallet shares keep the late-bill right.
                if aimlapi_finish or interrupted or (provider == "zai" and stale):
                    facts["cost_invalid"] = True
            return None  # A zero that predates work or cannot account for it is not a bill.
        if bill.invalid and not bill.confirmed_zero:
            return None  # A malformed snapshot alone need not invalidate an independently confirmed terminal zero.
        if selected >= terminal_count:
            if (not (isinstance(error, httpx.TransportError) or type(error) is IncompleteProviderStream
                     or provider == "aimlapi" and type(error) is RejectedProviderStream)
                    or _response_failed(payload) or processing):
                return None
            if provider == "aimlapi" and (work or last_work_report >= 0):
                if aimlapi_finish and facts is not None:
                    facts["cost_invalid"] = True
                return None  # A provisional zero cannot price generation seen in output or counters.
            if work and not counted_chat(selected):
                return None  # A start snapshot or counterless Chat report cannot price this work.
        elif not bill.confirmed_zero and not choice_final and refusal_conflicts(
                error, check_stream_framing=False, retained_payload=payload):
            return None
    if direct_counts is not None:
        usage = direct_counts
    elif isinstance(assembled := getattr(error, "_assembled_chat_usage", None), dict):
        # Cleanup failed after Chat accepted the assembly. Keep the reply's normal accounting counters,
        # not the independent wire receipt or the per-report fallback used when no usable assembly exists.
        usage, _, _ = usage_from_response({"usage": assembled}, provider=provider, provider_reported_cost_only=True)
    else:
        usage = _failure_counts(reports, selected, provider)
    usage.pop("cost_basis", None)  # Only the matching, whole bill supplies its basis.
    usage.pop("cost_invalid", None)
    if isinstance(stream_usage, dict) and any(report.get("object") == "response" for report, _, _ in reports):
        current, _, _ = usage_from_response({"object": "response", "usage": stream_usage}, provider=provider,
                                            provider_reported_cost_only=True)
        for key in ("prompt_tokens", "completion_tokens", "cached_tokens", "cache_write_tokens"):
            if usage[key] is None:
                usage[key] = current[key]  # Preserved counters, never another source for the bill.
    usage.update(cost=cost)
    if bill.basis:
        usage["cost_basis"] = bill.basis
    return stream_tier(usage, stream_usage, stated), cost


def _failure_counts(reports, selected, provider):
    """Newest reported counters win independently of which report supplies the whole bill."""
    usage, _, _ = usage_from_response(reports[selected][0], provider=provider, provider_reported_cost_only=True)
    keys = ["prompt_tokens", "completion_tokens", "cached_tokens"]
    if not usage.get("cache_write_tokens_invalid"):
        keys.append("cache_write_tokens")
    latest = {}
    for index, (report, _, raw) in enumerate(reports):
        if raw:
            counts = usage if index == selected else usage_from_response(report, provider=provider, provider_reported_cost_only=True)[0]
            latest.update({key: counts[key] for key in keys if key not in latest and counts[key] is not None})
    return {**usage, **latest}


def yielded_settlement(reservation, exc) -> Dict[str, Any]:
    """The settled fields of an attempt whose send the host cut to give a local engine to a turn the owner awaits
    (``transport_custody.YieldedToOwnerTurn``): a known end with no answer and no usage, its request sent again. The
    built-in model costs nothing; another server's price stays unknown (it may meter what it computed)."""
    from ouroboros.transport_custody import YieldedToOwnerTurn

    local = str(reservation.provider or "").strip().lower() == "local"
    return dict(cost_usd=0.0 if local else None, cost_final=local, settle_reason=YieldedToOwnerTurn.code,
                **physical_timing_fields(exc, reservation.attempt_id))


def log_yielded(reservation, exc, request=None) -> None:
    """The ``llm_call_yielded`` row of ``logs/events.jsonl`` for such an attempt, after its settlement; best effort:
    the ledger row is the record. ``cut_error``: the type of the error the cut connection raised."""
    from ouroboros.transport_custody import YieldedToOwnerTurn
    from ouroboros.utils import append_jsonl, utc_now_iso

    try:
        append_jsonl(pathlib.Path(reservation.drive_root) / "logs" / "events.jsonl", {
            "ts": utc_now_iso(), "type": "llm_call_yielded", "task_id": getattr(reservation.scope, "task_id", "") or "",
            "round_id": getattr(getattr(request, "physical_context", None), "round_id", "") or "",
            "physical_attempt_id": reservation.attempt_id, "model": reservation.model, "provider": reservation.provider,
            "reason": YieldedToOwnerTurn.code, "cut_error": getattr(exc, "cut_error", ""),
            **physical_timing_fields(exc, reservation.attempt_id)})
    except Exception:
        pass


def frame_estimate_ttl(reservation, request, exc) -> Optional[str]:
    """An OpenRouter failure frame may use its own measured send's tier for an estimate. Empty means unbound."""
    if reservation.provider != "openrouter":
        return None
    receipt = getattr(exc, "stream_receipt", None)
    if (request is not None and request.candidate_measurement_kind == "canonical_json_v1" and request.candidate_raw_sha256
            and isinstance(receipt, dict) and receipt.get("attempt_id") == reservation.attempt_id):
        return request.prompt_cache_ttl or ""
    return ""


def failure_upstream(error: BaseException, payload: Any, provider: str) -> Dict[str, str]:
    """AI/ML API: a failed attempt's ``response_provider``, as its error body, else its stream's envelope, named it."""
    label = reply_upstream(payload, provider) or reply_upstream({"meta": getattr(error, "stream_meta", None)}, provider)
    return {"response_provider": label} if label and provider == "aimlapi" else {}


def stated_meta(reports: list, *, provisional: bool = False) -> Any:
    """AI/ML API's ``meta`` as these reports of one Chat stream state it, oldest first: one running statement, not a
    bill per frame. A later usable upstream or amount replaces the earlier one; an unreadable repeat restates neither,
    as a malformed repeat of a standard price does not. While none is usable, the latest value stays the fact.
    ``provisional``: no finish makes any report the bill, so an amount once stated unreadable stays the fact."""
    stated: Dict[str, Any] = {}
    upstream = spent = None
    for report in reports:
        if "meta" not in report:  # no other route's report carries one
            continue
        update_snapshot(stated, {"meta": report["meta"]})
        upstream = reply_upstream(report, "aimlapi") or upstream
        amount = aimlapi_reply_meta(report, "aimlapi", "usage", "usd_spent")
        if provisional and spent is not None and provider_cost_value(spent) is None:
            continue  # a later usable amount does not make an earlier unreadable claim readable
        spent = amount if provider_cost_value(amount) is not None or (provisional and amount is not None) else spent
    if upstream:
        update_snapshot(stated, {"meta": {"provider": upstream}})
    if spent is not None:
        update_snapshot(stated, {"meta": {"usage": {"usd_spent": spent}}})
    return stated.get("meta")


def held_usage(previous: Any, latest: dict) -> dict:
    """Keep the labelled BYOK wallet fields in the cumulative view, used even before a finish. Once all choices
    finish, ``completed_stream_price`` reads the original reports to reconcile the bill."""
    sides = [previous if isinstance(previous, dict) else {}, latest]
    if any(side.get("is_byok") is True for side in sides):
        sides = [side if side.get("is_byok") is True else {key: value for key, value in side.items() if key != "cost"}
                 for side in sides]
    return merge_usage_reports(*sides)


def _provider_token_receipt(usage: Mapping[str, Any], reservation: Any, token_source: Any) -> dict | None:
    """Read the response parser's pre-accounting witness, never the billing-shaped fallback.

    Only a stream witness needs the attempt id it is bound to; without one the reservation's id is never read."""
    if (stream := chat_usage_receipt(token_source)) is not None:
        return stream.for_attempt(reservation.attempt_id)  # An empty stream witness is distinct from no usage frame.
    raw = usage.get("_reported_token_usage")
    return provider_token_counts(raw) if isinstance(raw, dict) else None


def settlement_fields(reservation, usage, cost_usd, cost_final, *, estimate_cost_optional,
                      estimate_cache_ttl: Optional[str] = None, token_source: Any = None) -> Dict[str, Any]:
    """Normalize reported usage before the monetary transaction; no live pricing I/O."""
    normalized = dict(usage or {})
    credit = raw_fields(normalized, normalized.get(OPERATION)) if reservation.provider == "claudexor" else {}
    drop_host_facts(normalized)
    for key in ("duration_ms", "ttft_ms"):
        normalized.pop(key, None)  # Host admission and measurement cannot come from provider usage.
    # Only this attempt's own host measurement (its reply or raised send) is timing; a usage dict's is no evidence.
    # Without a carrier there is nothing to bind, so the reservation's id is never read (as for a token witness).
    if token_source is not None:
        normalized.update(physical_timing_fields(token_source, reservation.attempt_id))
    evidence = copy.deepcopy(normalized.get("cost_evidence") or {})
    if not isinstance(evidence, dict):
        evidence = {"provider_evidence": evidence}
    if reservation.provider == "openrouter":
        evidence.pop("cache_write_ttl", None)  # only the measured send below can supply this source
    pinned = str(reservation.provider or "").lower() == "deepseek"
    billed_itself = pinned and provider_cost_value(cost_usd) is not None  # it needs no tariff: its row keeps the pin unread
    if pinned:  # the reserved row's pin stays the attempt's evidence; a reply's own price claims are not
        own, dispatched_at = ({}, "") if billed_itself else _pinned_attempt(reservation)
        for key in ("tariff_quote", "account_currency", "tariff_pricing"):
            evidence.pop(key, None)
        evidence.update(own)
        for key in ("price_source", "cost_coverage"):
            normalized.pop(key, None)
    receipt = processing_receipt(reservation.provider, normalized,
                                 requested=reservation.processing_preference,
                                 submitted_native=reservation.submitted_processing_mode)
    if receipt is not None:
        normalized["processing"] = receipt
        if isinstance(token_source, BaseException):  # a raised send's own receipt, its Last call (failed_call_last)
            try:  # a display annotation, bound to its attempt; an exception refusing it never changes what this settles
                token_source.settled_processing = (reservation.attempt_id, copy.deepcopy(receipt))
            except (AttributeError, TypeError):
                pass
    prompt_tokens, completion_tokens = text_token_counts(normalized)
    cached_tokens = _reported_token_count(normalized, "cached_tokens")
    split = cache_write_split(normalized)
    cache_write_tokens, invalid_write = cache_write_total(normalized, split)
    if invalid_write:
        normalized["cache_write_tokens_invalid"] = True
    if split:
        normalized["cache_write_tokens_by_ttl"] = split
    reported_ttl = str(normalized.get("prompt_cache_ttl") or "")
    pricing_ttl = reported_ttl or estimate_cache_ttl
    # A failure frame needs an observation or the explicit tier on this send to price aggregate writes.
    frame_tier_missing = (estimate_cache_ttl is not None and cache_write_tokens and not split
                          and pricing_ttl not in ("5m", "1h"))
    cost = provider_cost_value(cost_usd)
    if cost_usd is not None and cost is None:
        normalized["cost_invalid"] = True
    pricing_mode = observed_processing_mode(reservation.provider, normalized)
    has_usage = bool((prompt_tokens or 0) or (completion_tokens or 0))
    if cost is None and str(reservation.provider or "").lower() == "local":
        cost, cost_final = 0.0, True
    elif reservation.provider == "cloudru":
        evidence.pop("cloudru_tariff", None)  # only a reservation can pin a catalogue row
        evidence.pop("tariff_pricing", None)
        if (tariff := getattr(reservation, "cloudru_tariff", None)) is not None:
            evidence["cloudru_tariff"] = list(tariff)
            billed = cost is not None or cost_usd is not None
            priced = _cloudru_price(reservation, normalized, {
                "cached_tokens": cached_tokens, "cache_write_tokens": cache_write_tokens,
                "cache_write_tokens_by_ttl": split, "prompt_cache_ttl": pricing_ttl}, prompt_tokens, completion_tokens,
                billed=billed)
            if priced is None or not billed:
                evidence["tariff_pricing"] = {"source": "cloudru"} if priced is not None else {"unpriced": "cloudru_usage"}
            if not billed:
                cost, cost_final = priced, False
                if cost is not None:
                    normalized["price_source"] = "cloudru_catalog"
    elif pinned and evidence.get("tariff_quote"):
        if cost is None and cost_usd is None and not normalized.get("cost_invalid"):
            cost, evidence["tariff_pricing"] = _pinned_price(evidence, normalized, dispatched_at)
            cost_final = False
            if cost is not None:
                normalized["price_source"] = f"litellm@{evidence['tariff_quote']['fetched_at']}"
        elif (cost is None and cost_usd is None and normalized.get("cost_invalid")
              and evidence.get("operation") == "chat" and evidence.get("input") == "text"):
            # A rejected charge must not be estimated. The raw counters can still explain why pricing is unknown.
            _, reason = _billed_tokens(normalized)
            if reason == "usage_malformed":
                evidence["tariff_pricing"] = {"unpriced": reason}
    elif (cost is None and cost_usd is None and not normalized.get("cost_invalid") and has_usage
          and not reservation.provider_reported_cost_only and not reservation.unpriced_add_on
          and not normalized.get("cache_write_tokens_invalid")
          and not frame_tier_missing and normalized.get("cost_coverage") != "partial" and not has_nontext_usage(normalized)):
        cost = estimate_cost_optional(
            reservation.model,
            prompt_tokens,  # an unreported count stays None: both base text rates stay required
            completion_tokens,
            cache_usage={"cached_tokens": cached_tokens, "cache_write_tokens": cache_write_tokens,
                         "cache_write_tokens_by_ttl": split, "prompt_cache_ttl": pricing_ttl},
            allow_live_fetch=False,
            provider=reservation.provider or "unknown",
            has_nontext_input=bool(getattr(reservation, "has_nontext_input", False)),
            **({"processing_mode": pricing_mode} if pricing_mode else {}),
        )
        cost_final = False
        if cost is not None and estimate_cache_ttl and cache_write_tokens and not (reported_ttl or split):
            evidence["cache_write_ttl"] = {"source": "sent_candidate", "ttl": estimate_cache_ttl}
        quote = getattr(cost, "quote", None)
        if quote:
            evidence["tariff_quote"] = copy.deepcopy(quote)
            normalized["price_source"] = f"litellm@{quote['fetched_at']}"
    if getattr(reservation, "manual_tariff", None) is not None and not normalized.get("cost_invalid") and has_usage:
        # The tariff the call pinned prices what no catalog or bill did; whatever priced it, the verdict says whether
        # the call's text counts alone carry its bill, so a recorded total is divided by the pin only then.
        billed = cost is not None or cost_usd is not None
        priced, facts = _manual_price(reservation, normalized, {
            "cached_tokens": cached_tokens, "cache_write_tokens": cache_write_tokens,
            "cache_write_tokens_by_ttl": split, "prompt_cache_ttl": pricing_ttl}, prompt_tokens, completion_tokens,
            billed=billed)
        if not billed or "unpriced" in facts:
            evidence["tariff_pricing"] = facts
        if not billed:
            cost, cost_final = priced, False
            if cost is not None:
                normalized["price_source"] = "manual"
    # The row's counters are a projection of text usage. Usage they cannot carry
    # (audio and image modalities) is preserved beside them, inspectable.
    if has_nontext_usage(normalized):
        evidence.setdefault("usage", copy.deepcopy({key: value for key, value in normalized.items()
                                                   if key != "cost_evidence"}))
    token_receipt = _provider_token_receipt(normalized, reservation, token_source)
    return dict(
        cost_usd=cost,
        cost_final=bool(cost_final and cost is not None),
        cost_estimated=cost is not None and not cost_final,
        **({} if billed_itself else {"cost_evidence": evidence}),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        cache_write_tokens=cache_write_tokens,
        prompt_cache_ttl=reported_ttl,
        **({"provider_token_receipt": token_receipt} if token_receipt is not None else {}),
        # ``response_provider``: the upstream that served the call, as the response named it (a cache is one
        # upstream's); ``cache_write_tokens_by_ttl``: the provider's own split of the writes by lifetime.
        **{key: copy.deepcopy(normalized[key]) for key in (
            "effort", "effort_resolution", "processing", "speed", "service_tier", "cost_basis", "cost_coverage",
            "price_source", "cost_invalid", "response_provider", "duration_ms", "ttft_ms",
            "cache_write_tokens_by_ttl", "cache_write_tokens_invalid")
           if key in normalized},
        **model_response_fields(token_source if token_source is not None else usage, reservation),
        **credit,
    )
