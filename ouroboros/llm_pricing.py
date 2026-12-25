"""Provider price catalogs and settled-cost projection.

Prices are never hand-maintained here: each catalog is read from the provider
that will bill the call, and a missing price stays unknown rather than
inheriting a synthetic coefficient. Explicit late generation-price receipts
belong to ``openrouter_cost`` and the accounting writer, never normalization.
"""


from __future__ import annotations

import hmac
import logging
import re
import secrets
from dataclasses import dataclass
from decimal import Decimal, DecimalException
from math import isfinite
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Tuple

from ouroboros.provider_models import normalize_model_identity
from ouroboros.config import runtime_setting
from ouroboros.net_transport import requests_verify_kwargs

if TYPE_CHECKING:
    from ouroboros.pricing import PartialEndpointCatalog, PriceRows

# The moved warnings keep the logger identity they were emitted under.
log = logging.getLogger("ouroboros.llm")


def add_usage(total: Dict[str, Any], usage: Dict[str, Any]) -> None:
    """Accumulate usage from one LLM call into a running total.

    The numeric fold below is the billing shape; events read the separate cumulative
    ``reported_tokens`` fact, unknown per counter once any summed call was (#1578)."""
    from ouroboros.event_usage import REPORTED_TOKENS_KEY, cumulative_reported_tokens
    from ouroboros.request_wire_recovery import merge_request_wire_usage

    total[REPORTED_TOKENS_KEY] = cumulative_reported_tokens(total, usage)  # reads the pre-fold seed
    for k in ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens", "cache_write_tokens"):
        total[k] = int(total.get(k) or 0) + int(usage.get(k) or 0)
    if (cost := usage.get("cost")) is not None:
        total["cost"] = float(total.get("cost") or 0) + float(cost)
    if usage.get("cost_estimated") is True:
        total["cost_estimated"] = True
    if cost is None or usage.get("cost_partial") is True:
        total["cost_partial"] = True
    if total.get("cost_partial") or total.get("cost_estimated") or usage.get("cost_final") is False:
        total["cost_final"] = False
    merge_request_wire_usage(total, usage)


def _openrouter_rate_per_million(value: Any, *, strict: bool = False) -> Optional[float]:
    """Convert a stated per-token rate to dollars per million, keeping a missing or invalid rate unknown."""
    from decimal import Decimal, DecimalException

    if value is None or isinstance(value, bool):
        return None
    try:
        number = Decimal(str(value))
        if not number.is_finite() or number < 0:
            return None
        result = float(number * 1_000_000)
        return result if isfinite(result) else None
    except (DecimalException, TypeError, ValueError, OverflowError) as exc:
        if strict:
            raise ValueError("Malformed OpenRouter token price") from exc
        return None


_OPENROUTER_TOKEN_RATES = ("prompt", "input_cache_read", "input_cache_write", "completion", "input_cache_write_1h")
_OPENROUTER_MODEL_RATE_CAP = 1000
# Token-billed meters and discount metadata covered by text-token estimation.
_OPENROUTER_TEXT_METERS = frozenset({
    "prompt", "completion", "input_cache_read", "input_cache_write",
    "input_cache_write_1h", "internal_reasoning", "discount",
})
# Opt-in add-on and non-text media meters: zero on proven text-only calls, guarded at send time
# (``transport_custody.carries_add_on_charge`` / ``carries_nontext_input`` / ``carries_nontext_output``) and on Vision display.
OPENROUTER_MEDIA_METERS = frozenset({
    "image", "image_token", "audio", "input_audio_cache",
    "image_output", "audio_output", "video",
})
_OPENROUTER_CONDITIONAL_METERS = OPENROUTER_MEDIA_METERS | frozenset({"web_search"})
_OPENROUTER_KNOWN_METERS = _OPENROUTER_TEXT_METERS | _OPENROUTER_CONDITIONAL_METERS


def _openrouter_base_rates(pricing: dict, *, strict: bool = False) -> Tuple[Optional[float], ...]:
    return tuple(_openrouter_rate_per_million(pricing.get(key), strict=strict and key != "input_cache_write_1h")
                 for key in _OPENROUTER_TOKEN_RATES)


def _openrouter_minimum(rule: dict) -> Optional[int]:
    value = rule.get("min_prompt_tokens")
    return value if type(value) is int and value >= 0 else None


def _openrouter_has_utc_condition(rule: dict) -> bool:
    return any(str(key).startswith("utc_") for key in rule)


def _openrouter_override_schedule(raw: Any, base_rates: tuple, *, source: Optional[dict] = None,
                                  model_rate_cap: Optional[float] = None):
    """Normalize provider-order, per-key overrides to the effective rows at each length boundary.

    A missing key leaves the last applicable value (or base) alone. With an unresolved condition,
    only listed rates that could change become unknown; a later definite price still wins.
    """
    from ouroboros.pricing import PricingSchedule

    raw = [] if raw is None else raw
    if not isinstance(raw, list) or any(not isinstance(rule, dict) for rule in raw):
        return PricingSchedule((None,) * 4, source=source)
    rules = []
    for rule in raw:
        minimum = _openrouter_minimum(rule)
        uncertain = minimum is None or _openrouter_has_utc_condition(rule)
        changes = {}
        for index, key in enumerate(_OPENROUTER_TOKEN_RATES):
            if key not in rule:
                continue
            rate = _openrouter_rate_per_million(rule[key])
            if (model_rate_cap is not None and key in ("prompt", "completion")
                    and rate is not None and rate > model_rate_cap):
                rate = None
            changes[index] = rate
        rules.append((minimum, uncertain, changes))

    def row_at(prompt_tokens: int):
        rates = list(base_rates)
        for minimum, uncertain, changes in rules:
            if minimum is not None and prompt_tokens <= minimum:
                continue
            for index, rate in changes.items():
                rates[index] = None if uncertain and rates[index] != rate else rate
        return PricingSchedule(tuple(rates[:4]), cache_write_1h=rates[4], source=source)

    base = row_at(0)
    thresholds = sorted({minimum for minimum, _, _ in rules if minimum is not None})
    tiers = tuple((minimum, row_at(minimum + 1)) for minimum in thresholds)
    return PricingSchedule(base, tiers, cache_write_1h=base.cache_write_1h, source=source)


def openrouter_price_row(model: Dict[str, Any]) -> Optional[Tuple[Optional[float], ...]]:
    """One model catalog record as four per-1M rates and its separate stated hourly write rate.

    Missing, negative or implausibly large base input/output prices give no model row. An
    unreadable base rate parsed strictly raises; invalid stated override rates are unknown.
    """
    pricing = model.get("pricing")
    if not isinstance(pricing, dict) or pricing.get("prompt") is None or pricing.get("completion") is None:
        return None
    rates = _openrouter_base_rates(pricing, strict=True)
    prompt_price, _, _, completion_price, _ = rates
    if prompt_price is None or completion_price is None:
        return None
    if max(prompt_price, completion_price) > _OPENROUTER_MODEL_RATE_CAP:
        model_id = str(model.get("id") or "").strip()
        log.warning("Skipping %s: prices seem wrong (prompt=%s, completion=%s)", model_id, prompt_price, completion_price)
        return None
    condition, conditional = classify_openrouter_tariff(pricing, allow_unreadable_cache_rates=True)
    if condition:
        return None
    source = {"conditional_charges": list(conditional)} if conditional else None
    return _openrouter_override_schedule(
        pricing.get("overrides"), rates, source=source, model_rate_cap=_OPENROUTER_MODEL_RATE_CAP,
    )


def _number(value: Any) -> bool:
    try:
        return isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


_OPENROUTER_OPTIONAL_CACHE_METERS = frozenset({"input_cache_read", "input_cache_write", "input_cache_write_1h"})


def classify_openrouter_tariff(
    pricing: Any, *, allow_unreadable_cache_rates: bool = False,
) -> Tuple[str, Tuple[str, ...]]:
    """Single classifier for OpenRouter model and endpoint pricing dicts.

    Returns ``(condition, conditional_charges)``:
    - ``condition == ""``: text token rates price proven text-only calls; ``conditional_charges``
      lists positive opt-in/media meters present on the base row or any override band.
    - ``condition == "unpriced"``: readable rates may still compare ceilings, never estimate or display
      (missing base text rates, negative/non-finite meters, unconditional ``request > 0``, distinct
      ``internal_reasoning`` rate, unknown positive meters, or $0/$0 text with any paid extra).
    - ``condition == "unknown"``: unreadable schedule (non-dict, bool meter, base UTC condition, or
      unreadable UTC bound).
    """
    overrides = pricing.get("overrides") if isinstance(pricing, dict) else None
    overrides = [] if overrides is None else overrides
    if not isinstance(pricing, dict) or not isinstance(overrides, list) or not all(
            isinstance(tier, dict) for tier in overrides):
        return "unknown", ()
    stated = [pricing, *overrides]
    if _openrouter_has_utc_condition(pricing) or any(
            isinstance(value, bool)
            for part in stated for key, value in part.items()
            if not (allow_unreadable_cache_rates and key in _OPENROUTER_OPTIONAL_CACHE_METERS)):
        return "unknown", ()
    conditional: set[str] = set()
    # Evaluate provider-order per-key overrides cumulatively (matching _openrouter_override_schedule):
    # each override inherits prior band values for omitted keys, plus base for bands without a numeric threshold.
    def _check_band(part: dict, *, is_base: bool) -> str:
        given = {key: value for key, value in part.items() if key not in ("overrides", "min_prompt_tokens")
                 and value is not None}
        if not all(_number(value) for key, value in given.items() if str(key).startswith("utc_")):
            return "unknown"  # An unreadable window is an unreadable schedule.
        non_utc = {key: value for key, value in given.items() if not str(key).startswith("utc_")}
        figures: Dict[str, float] = {}
        skipped_cache = False
        for key, value in non_utc.items():
            if not isinstance(value, bool) and _number(value) and float(value) >= 0:
                figures[key] = float(value)
            elif allow_unreadable_cache_rates and key in _OPENROUTER_OPTIONAL_CACHE_METERS:
                skipped_cache = True
                continue  # optional cache tier stays None in _openrouter_rate_per_million
            else:
                return "unpriced"  # an unreadable, negative or non-finite charge is no free one
        if is_base and ("prompt" not in figures or "completion" not in figures):
            for key in _OPENROUTER_CONDITIONAL_METERS:
                if figures.get(key, 0) > 0:
                    conditional.add(key)
            return "unpriced"
        for key in _OPENROUTER_CONDITIONAL_METERS:
            if figures.get(key, 0) > 0:
                conditional.add(key)
        if any(value != 0 for key, value in figures.items() if key not in _OPENROUTER_KNOWN_METERS):
            return "unpriced"
        if figures.get("internal_reasoning", 0) not in (0, figures.get("completion")):
            return "unpriced"
        if not (figures.get("prompt") or figures.get("completion")) and (
                skipped_cache or any(
                    value > 0 for key, value in figures.items() if key not in ("prompt", "completion", "discount"))):
            return "unpriced"
        return ""

    base_cond = _check_band(pricing, is_base=True)
    if base_cond:
        return base_cond, tuple(sorted(conditional))
    # Validate each standalone override against base AND each cumulative prompt-length threshold band.
    thresholds = sorted({m for tier in overrides if (m := _openrouter_minimum(tier)) is not None})
    bands: list[dict] = [{**pricing, **tier} for tier in overrides]
    for minimum in thresholds:
        assembled = dict(pricing)
        for tier in overrides:
            t_min = _openrouter_minimum(tier)
            if t_min is None or minimum + 1 > t_min:
                assembled.update(tier)
        bands.append(assembled)
    for band in bands:
        cond = _check_band(band, is_base=False)
        if cond:
            return cond, tuple(sorted(conditional))
    return "", tuple(sorted(conditional))


def openrouter_catalog_price(model: Any, cache_ttl: str = "") -> Optional[Dict[str, Any]]:
    """The price a model picker shows for one OpenRouter catalog record, USD per 1M tokens.

    ``{"input", "output"}``, plus ``tiers`` (``[{"min_prompt_tokens", "input",
    "output"}]``) when the price changes with input length: the row accounting
    reads (``openrouter_price_row``). ``cache_write`` is the record's own figure for
    the prompt-cache tier the caller names (``cache_ttl``, the install's resolved
    setting: ``1h`` reads ``input_cache_write_1h``, any other named tier
    ``input_cache_write``), only for a price without length tiers and only where the
    record states that field: never the other tier's figure, never a derived one, none
    when no tier is named. ``cache_write_ttl`` carries that tier with the figure, so a
    reader says it only while the settings still name it. None, so a picker shows no price rather than
    a partial or false one, when the record states no complete token price, adds a
    per-request fee or bills reasoning at another rate, is free by tokens yet charges for
    something else, varies its price by anything but input length (a time window),
    holds a malformed meter or an out-of-range input/output price in any tier,
    or charges less than four decimals per 1M print (it would read as free).
    """
    pricing = model.get("pricing") if isinstance(model, dict) else None
    if not isinstance(pricing, dict) or classify_openrouter_tariff(pricing, allow_unreadable_cache_rates=True)[0]:
        return None
    overrides = pricing.get("overrides")
    overrides = [] if overrides is None else overrides
    try:
        if not all(_openrouter_minimum(tier) is not None and not _openrouter_has_utc_condition(tier) for tier in overrides):
            return None
        stated = (pricing.get("prompt"), pricing.get("completion"), *(
            tier[key] for tier in overrides for key in ("prompt", "completion") if key in tier))
        # Before displaying a complete token price, keep rejecting tiers whose cache rates
        # could not be parsed even when that invalid value never wins a length band.
        for tier in overrides:
            for key in ("input_cache_read", "input_cache_write"):
                _openrouter_rate_per_million(tier.get(key), strict=True)
        figures = [_openrouter_rate_per_million(value) for value in stated]
        row = openrouter_price_row(model)
    except (TypeError, ValueError, ArithmeticError):
        return None
    tiers = getattr(row, "tiers", ())
    if row is None or any(figure is None or figure > _OPENROUTER_MODEL_RATE_CAP
                          or (figure > 0 and round(figure, 4) == 0) for figure in figures):
        return None
    price = {"input": round(row[0], 4), "output": round(row[3], 4), **({"tiers": [
        {"min_prompt_tokens": minimum, "input": round(tier[0], 4), "output": round(tier[3], 4)}
        for minimum, tier in tiers]} if tiers else {})}
    tier = str(cache_ttl or "").strip()
    stated = pricing.get("input_cache_write_1h" if tier == "1h" else "input_cache_write")
    if tier and not tiers and stated is not None and not isinstance(stated, bool) and _number(stated) and float(stated) >= 0:
        write = round(float(stated) * 1_000_000, 4)
        if write or float(stated) == 0:  # a charge below four decimals would read as free
            price["cache_write"], price["cache_write_ttl"] = write, tier
    return price


class OpenRouterPriceRows(dict):
    """Model-level OpenRouter price map carrying unpriced models that still state conditional media meters."""

    def __init__(self, *args: Any, unpriced_media_models: frozenset[str] = frozenset(), **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.unpriced_media_models = unpriced_media_models


def openrouter_pricing_rows(models: Any) -> Dict[str, Tuple[Optional[float], ...]]:
    """OpenRouter ``/models`` records as model_id -> per-1M prices (``openrouter_price_row``), under the id and its
    normalized form: one parser for a fetched answer and for the catalogue the install recorded
    (``recorded_openrouter_pricing``)."""
    pricing_dict = {}
    unpriced_media: set[str] = set()
    for model in models:
        model_id = str(model.get("id") or "").strip() if isinstance(model, dict) else ""
        row = openrouter_price_row(model)
        if row is None:
            if model_id and isinstance(model.get("pricing"), dict):
                _, charges = classify_openrouter_tariff(model["pricing"], allow_unreadable_cache_rates=True)
                if OPENROUTER_MEDIA_METERS.intersection(charges):
                    unpriced_media.add(model_id)
                    unpriced_media.add(normalize_model_identity(model_id))
            continue
        pricing_dict[model_id] = row
        normalized_model_id = normalize_model_identity(model_id)
        if normalized_model_id != model_id:
            pricing_dict[normalized_model_id] = row
    return OpenRouterPriceRows(pricing_dict, unpriced_media_models=frozenset(unpriced_media))


def recorded_openrouter_pricing() -> Tuple[Dict[str, Tuple[Optional[float], ...]], str]:
    """Tariffs of the install's dated catalogue record (``llm_capability_policy.recorded_openrouter_catalog``) and
    its date: no fetch and no freshness claim, for a price DISPLAY in a process that has priced no call itself."""
    from ouroboros.llm_capability_policy import recorded_openrouter_catalog

    models, observed = recorded_openrouter_catalog()
    try:
        rows = openrouter_pricing_rows([{"id": mid, "pricing": row["pricing"]} for mid, row in models.items()
                                        if isinstance(row.get("pricing"), dict)])
    except (TypeError, ValueError, KeyError):  # an unreadable record prices nothing
        return {}, ""
    return rows, (observed if rows else "")


def fetch_openrouter_pricing(*, timeout_sec: float = 5.0) -> Dict[str, Tuple[Optional[float], ...]]:
    """Fetch OpenRouter pricing as model_id -> per-1M prices.

    Tuples are ``(input, cached_read, cache_write, output)``. Missing cache
    prices remain ``None`` instead of inheriting a synthetic coefficient.
    """
    import logging
    log = logging.getLogger("ouroboros.llm")

    try:
        import requests
    except ImportError:
        log.warning("requests not installed, cannot fetch pricing")
        return {}

    try:
        url = "https://openrouter.ai/api/v1/models"
        resp = requests.get(url, timeout=max(0.1, min(5.0, float(timeout_sec))), **requests_verify_kwargs())
        resp.raise_for_status()

        data = resp.json()
        models = data.get("data", [])

        pricing_dict = openrouter_pricing_rows(models)
        log.info(f"Fetched pricing for {len(pricing_dict)} models from OpenRouter")
        return pricing_dict

    except (requests.RequestException, ValueError, KeyError) as e:
        log.warning(f"Failed to fetch OpenRouter pricing: {e}")
        return {}


def _charge_condition(pricing: Any) -> str:
    """Read the part of an endpoint tariff that its published token rates cannot account for."""
    return classify_openrouter_tariff(pricing)[0]


def _endpoint_pricing_schedule(pricing: Any, source: dict):
    """Retain exact endpoint rates and source, even when its tariff is unknown."""
    pricing = pricing if isinstance(pricing, dict) else {}
    return _openrouter_override_schedule(pricing.get("overrides"), _openrouter_base_rates(pricing), source=source)


# The endpoints API's ``service_tier`` words (null, ``flex``, ``priority``, ``ultrafast``: no other is documented) as
# host processing modes (``model_slots.CALL_TIERS``). Null is the endpoint's ordinary tier, Standard; an absent field,
# another word or a non-string is an unknown tier, never Standard. A tag (``…/fast``) is a name, never a tier.
OPENROUTER_ENDPOINT_TIERS = {"flex": "economy", "priority": "fast", "ultrafast": "ultrafast"}

# Routing shortcuts that sort one model's endpoint list and admit a tier into the sort, never narrowing it:
# ``:nitro`` admits Priority endpoints, ``:floor`` Flex ones. Their tariffs are the model's.
_POOL_SHORTCUTS = frozenset({"nitro", "floor"})

# A public OpenRouter model slug as its endpoints API names one: ``author/slug``, nothing a route head could hide.
_PUBLIC_SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._:~-]*")


def openrouter_endpoint_mode(endpoint: Any) -> Optional[str]:
    """The host mode one endpoint record's own ``service_tier`` names, or None when it names none it can be read as."""
    if not isinstance(endpoint, dict) or "service_tier" not in endpoint:
        return None
    native = endpoint["service_tier"]
    return "standard" if native is None else OPENROUTER_ENDPOINT_TIERS.get(native) if isinstance(native, str) else None


def _openrouter_route_model(model: str) -> str:
    """An OpenRouter route's model as written (``openrouter[@name]::`` folded), '' for any other route."""
    from ouroboros.provider_models import parse_model_route

    route = parse_model_route(str(model or "").strip())
    return route.model.strip() if route.valid and route.kind == "openrouter" and not route.local else ""


def openrouter_pool_sort(model: str) -> str:
    """The route's sort shortcut, ``nitro`` or ``floor``, or ''."""
    _base, colon, variant = _openrouter_route_model(model).rpartition(":")
    return variant if colon and variant in _POOL_SHORTCUTS else ""


def is_public_openrouter_route(model: str) -> bool:
    """Whether the model's connection can use the public OpenRouter catalogue."""
    from ouroboros.openrouter_attribution import is_public_openrouter_api, openrouter_connection_base_url
    from ouroboros.provider_models import parse_model_route

    route = parse_model_route(model)
    return (route.valid and route.kind == "openrouter"
            and is_public_openrouter_api(openrouter_connection_base_url(route.connection)))


def openrouter_endpoint_slug(model: str) -> str:
    """The slug OpenRouter's endpoints API lists a route under, or '' when it is no public OpenRouter slug.

    An OpenRouter route's model, a sort shortcut dropped (``openrouter_pool_sort``). Any other head, a ``::`` left
    inside (an unknown kind stays an opaque id: ``parse_model_route``) or a character no public slug has is none,
    so nothing private is sent to the public catalogue, and its case is kept: two spellings are two models."""
    if not is_public_openrouter_route(model):
        return ""
    slug = _openrouter_route_model(model)
    if openrouter_pool_sort(model):
        slug = slug.rpartition(":")[0]
    return slug if "::" not in slug and _PUBLIC_SLUG.fullmatch(slug) else ""


def fetch_openrouter_endpoint_pricing(model: str, *, timeout_sec: float = 5.0) -> PriceRows | PartialEndpointCatalog:
    """Read one model's endpoint tariffs. Unbound rows leave only uniquely bound peers as partial evidence.

    Tier words and prices are provider facts from the documented endpoints API: each row's source keeps the
    endpoint's own ``service_tier`` only where the record states it as null or a string, ``processing`` the host
    mode it reads as (``openrouter_endpoint_mode``; absent when unknown), ``unpriced`` where its token rates cannot
    price a call (``_charge_condition``) and only otherwise ``price``, the figure a picker may show
    (``openrouter_catalog_price``, no cache tier). Status is retained as evidence, never used to erase an
    expensive endpoint; a temporary outage cannot turn a tariff into an execution prohibition.
    """
    from urllib.parse import quote
    from ouroboros.pricing import PartialEndpointCatalog
    import requests

    model = openrouter_endpoint_slug(model)
    author, separator, slug = model.partition("/")
    if not separator or not author or not slug:
        return {}
    url = f"https://openrouter.ai/api/v1/models/{quote(author, safe='')}/{quote(slug, safe='')}/endpoints"
    try:
        response = requests.get(url, timeout=max(0.1, min(5.0, float(timeout_sec))), **requests_verify_kwargs())
        response.raise_for_status()
        payload = response.json().get("data") or {}
        endpoints = payload.get("endpoints")
        if payload.get("id") != model or not isinstance(endpoints, list):
            return {}
        bound, seen = {}, set()
        duplicate_rows: list[dict[str, Any]] = []
        duplicate_tags: set[str] = set()
        incomplete = False
        for endpoint in endpoints:
            tag = endpoint.get("tag") if isinstance(endpoint, dict) else None
            if not isinstance(tag, str) or not tag.strip() or endpoint.get("model_id") != model:
                incomplete = True
            elif tag in seen:
                incomplete = True
                duplicate_tags.add(tag)
                prev = bound.pop(tag, None)  # No unique endpoint behind this tag, regardless of row order.
                if prev is not None:
                    duplicate_rows.append(prev)
                duplicate_rows.append(endpoint)
            else:
                seen.add(tag)
                bound[tag] = endpoint
        # Observations ``route_inspection`` shows beside each tariff. The read's own date is the catalogue
        # snapshot's (``pricing.read_openrouter_endpoint_catalog`` ``observed_at``), never a per-row stamp.
        _EXTRA_META_KEYS = (
            "provider_name",
            "quantization",
            "supports_implicit_caching",
            "uptime_last_5m",
            "uptime_last_30m",
            "uptime_last_1d",
            "latency_last_30m",
            "throughput_last_30m",
            "is_zdr",
            "supported_parameters",  # what a ``require_parameters`` send can be served by (``admitted_endpoints``)
        )

        def _endpoint_source(ep_tag: str, ep: dict[str, Any], *, mode: Optional[str],
                             price: Optional[dict[str, Any]], condition: str,
                             conditional_charges: Tuple[str, ...] = ()) -> dict[str, Any]:
            native = ep.get("service_tier")
            return {
                "provider": "openrouter", "model": model, "endpoint_tag": ep_tag, "url": url,
                "status": ep.get("status"),
                **({"service_tier": native} if "service_tier" in ep and (
                    native is None or isinstance(native, str)) else {}),
                **({"processing": mode} if mode else {}), **({"price": price} if price else {}),
                **({"unpriced": True} if condition else {}),
                **({"conditional_charges": list(conditional_charges)} if not condition and conditional_charges else {}),
                # The endpoint's declared token limits, kept beside its tariff (``pricing.declared_token_limits``).
                **{key: ep[key] for key in ("context_length", "max_prompt_tokens", "max_completion_tokens")
                   if ep.get(key) is not None},
                **{key: ep[key] for key in _EXTRA_META_KEYS if ep.get(key) is not None},
            }

        rows = {}
        for tag, endpoint in bound.items():
            mode, pricing = openrouter_endpoint_mode(endpoint), endpoint.get("pricing")
            condition, conditional_charges = classify_openrouter_tariff(pricing)
            price = None if condition else openrouter_catalog_price({"id": tag, "pricing": pricing})
            source = _endpoint_source(
                tag, endpoint, mode=mode, price=price, condition=condition, conditional_charges=conditional_charges,
            )
            # An unreadable schedule shows no rates at all; an unpriced one still shows what it is dearer than.
            rows[tag] = _endpoint_pricing_schedule(None if condition == "unknown" else pricing, source)
        dup_summary = tuple(
            {
                "tag": str(ep.get("tag") or ""),
                "provider_name": ep.get("provider_name"),
                "quantization": ep.get("quantization"),
                "status": ep.get("status"),
                "pricing": ep.get("pricing") if isinstance(ep.get("pricing"), dict) else {},
                "context_length": ep.get("context_length"),
                "max_completion_tokens": ep.get("max_completion_tokens"),
            }
            for ep in duplicate_rows
        )
        if incomplete and (rows or dup_summary):
            return PartialEndpointCatalog(rows, dup_summary)
        return rows
    except (requests.RequestException, TypeError, ValueError, AttributeError) as error:
        log.warning("Failed to fetch OpenRouter endpoint pricing for %s: %s", model, error)
        return {}


_CLOUDRU_CACHE_SALT = secrets.token_bytes(32)


@dataclass(frozen=True)
class CloudruCatalog:
    """Secret-free attempt binding. The process-local key tag is not a credential or a ledger field."""

    connection: Tuple[str, str, str, str]
    credential_tag: str
    rate: Optional[Decimal]

    @property
    def cache_key(self) -> tuple:
        return ("cloudru", self.connection, self.credential_tag, self.rate)


def _decimal(value: Any) -> Optional[Decimal]:
    try:
        number = Decimal(str(value))
        return number if number.is_finite() else None
    except DecimalException:
        return None


def cloudru_catalog(model: str = "", *, target: Optional[Mapping[str, Any]] = None,
                    settings: Optional[Mapping[str, Any]] = None) -> Optional[CloudruCatalog]:
    """Select the exact public target; an unqualified usage name never selects another provider."""
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_routing import provider_reported_cost_only, resolve_target, target_connection_identity

    if target is None:
        try:
            route = model if "::" in model else f"cloudru::{model.removeprefix('cloudru/')}"
            target = resolve_target(route, None if settings is None else dict(settings))
        except ConnectionUnavailable:
            return None
    key = str(target.get("api_key") or "")
    if target.get("provider") != "cloudru" or not key.strip() or provider_reported_cost_only(target):
        return None
    read = runtime_setting if settings is None else settings.get
    rate = _decimal(read("OUROBOROS_RUB_USD_RATE", ""))
    return CloudruCatalog(target_connection_identity(target), hmac.digest(_CLOUDRU_CACHE_SALT, key.encode(), "sha256").hex(),
                          rate if rate is not None and rate > 0 else None)


def saved_cloudru_catalog(model: str, settings: Mapping[str, Any], *,
                          target: Optional[Mapping[str, Any]] = None) -> Optional[CloudruCatalog]:
    """Match Settings' route view to a runtime quote key, without fetching a tariff.

    Test supplies its already resolved draft target. Use the live resolver's
    revision for price lookup only, after matching route, endpoint, credential and FX.
    """
    shown = cloudru_catalog(model, target=target, settings=settings)
    if shown is None or (live := cloudru_catalog(model)) is None:
        return None
    if (shown.connection[:3], shown.credential_tag, shown.rate) == (live.connection[:3], live.credential_tag, live.rate):
        return live
    return None


def cloudru_attempt_catalog(target: Mapping[str, Any]) -> Optional[CloudruCatalog]:
    """Select a catalog binding for the candidate; a Test needs a matching saved binding."""
    if (draft := target.get("_cloudru_test_price_settings")) is not None:
        return saved_cloudru_catalog(target["capability_route"]["model"], draft, target=target)
    return cloudru_catalog(target=target)


def _cloudru_row(meta: Mapping[str, Any], rate: Optional[Decimal]) -> Optional[tuple]:
    if meta.get("is_billable") is False:
        return (0.0,) * 4
    if rate is None or meta.get("is_billable") is not True:
        return None
    row = []
    for name in ("prompt", "cache_read", "cache_write", "generated"):
        raw = meta.get(f"{name}_tokens_cost")
        rub = _decimal(raw)
        if raw is None or rub == -1:  # missing / provider's explicit N/A cache meter
            row.append(None)
            continue
        try:
            usd = float(rub / rate) if rub is not None and rub >= 0 else float("nan")
        except (DecimalException, OverflowError):
            return None
        if not isfinite(usd) or (usd == 0 and rub != 0):
            return None
        row.append(usd)
    return tuple(row) if None not in (row[0], row[3]) and any(row) else None


def fetch_cloudru_pricing(*, timeout_sec: float = 5.0, catalog: Optional[CloudruCatalog] = None) -> PriceRows:
    """Read the public target's /models: USD per million (input, cache read/write, output).

    An explicit bound read may ask for free rows without FX. The legacy default call without a rate makes no GET.
    The currency setting is RUB per USD; literal nonbillability alone proves a free model.
    """
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_routing import resolve_target

    name = catalog.connection[1] if catalog else ""
    try:
        target = resolve_target(f"cloudru@{name}::" if name else "cloudru::")
    except ConnectionUnavailable:
        return {}
    current = cloudru_catalog(target=target)
    if current is None:
        return {}
    if catalog is None:
        if current.rate is None:
            return {}
        catalog = current
    elif (current.connection, current.credential_tag) != (catalog.connection, catalog.credential_tag):
        return {}  # no longer the captured public recipient/revision; FX stays as captured
    try:
        import requests

        resp = requests.get(f"{catalog.connection[2].rstrip('/')}/models",
                            headers={"Authorization": f"Bearer {target['api_key']}"}, allow_redirects=False,
                            timeout=max(0.1, min(5.0, float(timeout_sec))), **requests_verify_kwargs())
        resp.raise_for_status()
        if resp.status_code != 200:
            return {}  # a catalogue at a different recipient cannot qualify this connection
        body = resp.json()
    except (ImportError, OSError, ValueError, TypeError) as error:
        log.warning("Cloud.ru pricing catalog unavailable (%s)", type(error).__name__)
        return {}
    models = body.get("data") if isinstance(body, dict) else None
    rows, seen = {}, set()
    for model in models if isinstance(models, list) else ():
        if not isinstance(model, dict) or not isinstance(model.get("id"), str) or not model["id"].strip():
            continue
        name = f"cloudru/{model['id'].strip()}"
        meta = model.get("metadata")
        if name in seen:  # duplicate rows cannot certify absence of spend
            rows.pop(name, None)
        elif isinstance(meta, dict) and (row := _cloudru_row(meta, catalog.rate)) is not None:
            rows[name] = row
        seen.add(name)
    return rows
