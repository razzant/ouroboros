"""Normalize settlement evidence outside the ledger's monetary transaction.

The writer owns state transitions; this projection owns which provider usage and
price facts reach those rows. The estimator is passed in so the historical
``usage_accounting.estimate_cost_optional`` seam remains patchable.

A DeepSeek attempt is priced only from the evidence pinned on its own reserved row
(``pricing_catalog.pin_tariff``), never a later catalog, and only for a key billed in USD:
a text call when the whole interval from the row's dispatch to this settlement (a reading
taken after the answer arrived, so never shorter than the call) lies in the entry's
published off-peak windows; a search answered HTTP 200 with results, one request.
Anything else, including incomplete usage, stays unknown; provider cash wins.

It also names the failures that settle with no usage: the exact free OpenRouter rejections, and a send the
host cut to give a local engine to a turn the owner awaits (``yielded_settlement``).
"""

from __future__ import annotations

import copy
import json
import math
import pathlib
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

from ouroboros._usage_response import (
    StreamBillUsage, _billing_reports, _reconcile_failure_price, _reported_token_count, cache_write_split, cache_write_total,
    chat_usage_receipt, merge_usage_reports, nontext_counts, observed_processing_mode, physical_timing_fields,
    processing_receipt, provider_cost_value, provider_failure_payload, provider_token_counts, reply_upstream,
    text_token_counts, update_snapshot,
)
from ouroboros.manual_pricing import stream_tier
from ouroboros.provider_models import aimlapi_reply_meta


def has_nontext_usage(usage) -> bool:
    """Aggregate prompt totals cannot price reported audio/image usage as text. A null count is unreported (an SDK
    model fills its absent detail fields with None), not usage; any other nonzero value, or a non-text modality
    without a zero count, is."""
    return any(count != 0 for count in nontext_counts(usage))


_MALFORMED = object()


def _exact(source: Any, key: str) -> Any:
    """``None`` when absent, ``_MALFORMED`` when not a nonnegative integer, else the count."""
    if not isinstance(source, Mapping) or source.get(key) is None:
        return None
    value = source[key]
    return value if type(value) is int and value >= 0 else _MALFORMED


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
    """The reserved row's own pinned evidence and its dispatch instant: the carrier every settler shares."""
    from ouroboros import usage_store

    try:
        with usage_store.read(reservation.drive_root) as txn:
            record = txn.conn.execute("SELECT ts_dispatched, extra FROM attempts WHERE attempt_id=?",
                                      (str(reservation.attempt_id),)).fetchone()
        evidence = json.loads(record["extra"]).get("cost_evidence") if record is not None else None
        return (copy.deepcopy(evidence) if isinstance(evidence, dict) else {}), str(record["ts_dispatched"] or "")
    except Exception:
        return {}, ""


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
    from ouroboros._usage_response import provider_tool_work
    from ouroboros.manual_pricing import pinned, served_ordinary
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


def pinned_reply_price(row: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """What a settled row shows its reply when a pinned tariff priced it (DeepSeek's quote, the owner's tariff): the
    row's own amount with the counts and route it priced, which the attempt's capture carries to the reply
    (``settled_cost_facts``); None for any other row."""
    priced = ((row or {}).get("cost_evidence") or {}).get("tariff_pricing")
    if (not isinstance(priced, dict) or "unpriced" in priced or row.get("state") != "settled"
            or row.get("cost_usd") is None or row.get("cost_final")):
        return None
    return {key: copy.deepcopy(row.get(key)) for key in (
        "cost_usd", "price_source", "cost_basis", "prompt_tokens", "completion_tokens", "provider", "model")}


def settled_cost_facts(reply_usage: Mapping[str, Any]) -> Dict[str, Any]:
    """The amount the pinned tariff settled on this reply's own attempt row, so the reply shows exactly that and is
    never priced again: its settlement's row as this context's last attempt capture carries it
    (``pinned_reply_price``), with no ledger read. A row that did not settle these very counts on this route, or
    that no pin priced, is not borrowed."""
    from ouroboros.usage_accounting import last_physical_attempt_capture

    row = getattr(last_physical_attempt_capture(), "settled_price", None)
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
    finish, the bill instead reads the original reports through ``aimlapi_stream_usage``."""
    sides = [previous if isinstance(previous, dict) else {}, latest]
    if any(side.get("is_byok") is True for side in sides):
        sides = [side if side.get("is_byok") is True else {key: value for key, value in side.items() if key != "cost"}
                 for side in sides]
    return merge_usage_reports(*sides)


def aimlapi_stream_usage(usage: dict, reports: list, start: int, *, complete: bool = True) -> StreamBillUsage:
    """Price one Chat stream whose choices finished, regardless of how its socket ended. A whole standard
    report on either side of the finish outranks a fallback; terminal meta is one cumulative statement, on both
    passes: what corroborates a terminal zero is the amount that statement ends on, never an amount it replaced."""
    terminal_count = len(reports) - start
    terminal = reports[start:]
    if (meta := stated_meta(terminal)) is not None:
        terminal = [{**report, "meta": meta} for report in terminal]
    stated = _billing_reports([*reversed(terminal), *reversed(reports[:start])], "aimlapi")
    chosen, basis, invalid, confirmed = _reconcile_failure_price(stated, terminal_count, fallback=lambda: stated)
    if chosen is not None and chosen[0] == 0 and (chosen[1] >= terminal_count or (invalid and not confirmed)):
        chosen, invalid = None, True  # A prior or unconfirmed zero is not a terminal bill.
    result = StreamBillUsage(usage if complete or chosen is not None else {})  # a cut without a bill keeps no counts
    result.pop("cost_basis", None)
    result.bill = (None, invalid, "") if chosen is None else (chosen[0], False, basis)
    return result


def retain_chat_failure_bill(error, reports, start, usage, *, complete: bool, aimlapi: bool) -> bool:
    """Retain both sides of a finish; transport failure does not replace a provider error or make a reply usable.
    Without a finish, or when an error frame ends the stream (reports preset), each meta amount is only a claim."""
    preset = getattr(error, "stream_prior_usage", None) is not None
    error.stream_meta = stated_meta(reports, provisional=preset or start is None)
    if not reports or preset:
        return False
    if not complete or (aimlapi and start is None):  # AI/ML API's [DONE] without a finish ends no bill either
        error.stream_prior_usage = reports[:start]
        error.stream_terminal_usage = reports[start:] if start is not None else []
    if not aimlapi or start is None:
        return False
    bill = aimlapi_stream_usage(usage, reports, start, complete=complete)
    receipt = chat_usage_receipt(error)
    error.stream_usage = stream_tier(bill, None, receipt.tiers.words()) if bill and receipt else bill
    return True


def chat_usage_fields(source: Any, attempt_id: str) -> dict:
    receipt = chat_usage_receipt(source)
    counts = receipt.for_attempt(attempt_id) if receipt is not None else None
    return {"provider_token_receipt": counts} if counts is not None else {}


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
    # Only this attempt's own host measurement (its reply or raised send) is timing; a usage dict's is no evidence.
    # Without a carrier there is nothing to bind, so the reservation's id is never read (as for a token witness).
    normalized.pop("duration_ms", None)
    normalized.pop("ttft_ms", None)
    if token_source is not None:
        normalized.update(physical_timing_fields(token_source, reservation.attempt_id))
    evidence = copy.deepcopy(normalized.get("cost_evidence") or {})
    if not isinstance(evidence, dict):
        evidence = {"provider_evidence": evidence}
    if reservation.provider == "openrouter":
        evidence.pop("cache_write_ttl", None)  # only the measured send below can supply this source
    pinned = str(reservation.provider or "").lower() == "deepseek"
    if pinned:  # the reserved row's pin stays the attempt's evidence; a reply's own price claims are not
        own, dispatched_at = _pinned_attempt(reservation)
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
            provider=reservation.provider,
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
        cost_evidence=evidence,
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
    )
