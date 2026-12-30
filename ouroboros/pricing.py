"""
Ouroboros — LLM pricing and cost estimation.

Provides best-effort provider-catalog pricing, nullable cost estimation, and
usage event emission. Missing pricing is data, not a model-admission gate.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from collections import Counter
from dataclasses import replace
from math import isfinite
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, NamedTuple, Optional, Tuple

import logging

from ouroboros.model_slots import local_lane_label
from ouroboros.provider_models import connection_id, normalize_model_identity, parse_model_route, provider_for_model
from ouroboros.utils import utc_now_iso
from ouroboros.config import runtime_setting

if TYPE_CHECKING:
    from ouroboros.llm_pricing import CloudruCatalog

log = logging.getLogger(__name__)


class PricingSchedule(tuple):
    """A tuple-compatible base price with effective rows above strict prompt-length thresholds."""

    def __new__(
        cls,
        base: Tuple[Optional[float], ...],
        tiers: Tuple[Tuple[int, Tuple[Optional[float], ...]], ...] = (),
        *, cache_write_1h: Optional[float] = None, source: Optional[Dict[str, Any]] = None,
    ) -> "PricingSchedule":
        value = super().__new__(cls, base)
        value.tiers = tuple(sorted(tiers, key=lambda item: int(item[0])))
        value.cache_write_1h = cache_write_1h
        value.source = dict(source or {})
        return value

PriceRows = Dict[str, Tuple[Optional[float], ...]]


class PartialEndpointCatalog(NamedTuple):
    """Individually bound endpoint rows, never a price bound for the pool."""

    rows: PriceRows
    duplicates: Tuple[Dict[str, Any], ...] = ()


# Prices are intentionally never seeded from hand-maintained model rows. Each
# provider cache contains only data returned by that exact route's catalog.
CatalogKey = str | tuple
_cached_pricing: Dict[CatalogKey, PriceRows | PartialEndpointCatalog] = {}
_pricing_fetched_at: Dict[CatalogKey, float] = {}
_pricing_observed_at: Dict[CatalogKey, str] = {}
_pricing_retry_after: Dict[CatalogKey, float] = {}
_pricing_fetch_in_progress: set[CatalogKey] = set()
# A condition, so a caller that may read and meets a read of the same key in flight waits for its rows (#5062).
_pricing_lock = threading.Condition()
_FETCH_TIMEOUT_SEC = 5.0  # one catalog request's own timeout, which also bounds a wait for it
# Keep recent bindings per Cloud.ru connection, including stale rows for passive estimates.
_CLOUDRU_IDLE_CATALOGS = 4
_cloudru_cached_keys: Dict[str, Dict[CatalogKey, None]] = {}
_cloudru_readers: Counter[CatalogKey] = Counter()


def _retain_cloudru_catalog(key: tuple) -> None:
    """Under the pricing lock: retire idle bindings only, including failed reads' cooldowns."""
    if key not in _cached_pricing:
        return
    keys = _cloudru_cached_keys.setdefault(key[1][1], {})
    keys.pop(key, None)
    keys[key] = None
    idle = [old for old in keys if old not in _cloudru_readers and old not in _pricing_fetch_in_progress]
    # A run of cold misses must not push out the latest usable (even stale) quote.
    if priced := next((old for old in reversed(idle) if _cached_pricing.get(old)), None):
        idle.remove(priced)
        idle.append(priced)
    for old in idle[:-_CLOUDRU_IDLE_CATALOGS]:
        del keys[old]
        for table in (_cached_pricing, _pricing_fetched_at, _pricing_observed_at, _pricing_retry_after):
            table.pop(old, None)


def _pricing_ttl_sec() -> float:
    """Live-pricing refetch interval (provider prices/ FX rates drift). Default 6h."""
    try:
        return max(60.0, float(runtime_setting("OUROBOROS_PRICING_TTL_SEC", "") or 21600.0))
    except (TypeError, ValueError):
        return 21600.0


def _fetch_live_rows(provider: str, route_model: str | CloudruCatalog = "") -> PriceRows | PartialEndpointCatalog:
    if provider == "openrouter":
        if route_model:
            from ouroboros.llm_pricing import fetch_openrouter_endpoint_pricing
            return fetch_openrouter_endpoint_pricing(route_model, timeout_sec=_FETCH_TIMEOUT_SEC)
        from ouroboros.llm import fetch_openrouter_pricing
        return fetch_openrouter_pricing(timeout_sec=_FETCH_TIMEOUT_SEC)
    if provider == "cloudru":
        from ouroboros.llm import fetch_cloudru_pricing
        return fetch_cloudru_pricing(timeout_sec=_FETCH_TIMEOUT_SEC, catalog=route_model)
    return {}


CATALOG_PROVIDERS = frozenset({"openrouter", "cloudru"})


def get_pricing(
    *, provider: str = "openrouter", allow_live_fetch: bool = True, model: str = "", require_fresh: bool = False,
) -> PriceRows:
    """Return pricing from the exact provider route's live catalog.

    Direct/OpenAI-compatible/GigaChat routes have no automatic catalog here and
    therefore return an empty mapping. A cold/expired fetch is bounded to five
    seconds; failures expose unknown pricing rather than a fabricated fallback.
    An OpenRouter route (``model``) selects its endpoint-tagged tariff catalog lazily, sharing this cache's TTL
    and in-flight owner, keyed by its exact public slug (``llm_pricing.openrouter_endpoint_slug``: case kept, a
    ``:nitro``/``:floor`` shortcut shares its model's read). A route with no public slug reads, shares and scans
    nothing: it never falls back to the all-model catalog or another route's warm rows. An incomplete pool
    prices nothing here; the catalog's endpoint-specific view still reports individually bound facts.
    ``require_fresh`` holds a provider's whole catalog to the endpoint lists' rule: past its TTL it answers nothing.
    """
    provider = str(provider or "").strip().lower()
    if provider not in CATALOG_PROVIDERS:
        return {}
    if provider == "cloudru":
        from ouroboros.llm_pricing import cloudru_catalog

        return dict(cloudru_rows(cloudru_catalog(model), allow_live_fetch=allow_live_fetch, require_fresh=require_fresh))
    rows = (_read_endpoint_catalog(model, allow_live_fetch) if model
            else _read_catalog(provider, "", allow_live_fetch, require_fresh=require_fresh))
    return {} if isinstance(rows, PartialEndpointCatalog) else dict(rows)


def _catalog_key(provider: str, model: str = "") -> Optional[Tuple[str | tuple[str, str], str]]:
    """``(cache key, route model)`` of the catalog ``get_pricing`` reads: a provider's whole catalog, or one public
    OpenRouter model's endpoint list, keyed by its public slug (not the route that authorized the read); None: none."""
    if provider not in CATALOG_PROVIDERS or (model and provider != "openrouter"):
        return None
    if not model:
        return provider, ""
    from ouroboros.llm_pricing import openrouter_endpoint_slug

    slug = openrouter_endpoint_slug(model)
    return (("openrouter", slug), model) if slug else None


def _read_endpoint_catalog(model: str, allow_live_fetch: bool = True, *,
                           force_refresh: bool = False) -> PriceRows | PartialEndpointCatalog:
    read = _catalog_key("openrouter", model) if model else None
    return _read_catalog(*read, allow_live_fetch, force_refresh=force_refresh) if read else {}


class OrdinaryCatalogReseal(Exception):
    """A complete quote obtained before any reservation: rebuild the unsent Chat candidate with these rows."""

    def __init__(self, rows: PriceRows):
        super().__init__("unsent Chat candidate needs the ordinary endpoint catalog")
        self.rows = rows


def ordinary_reservation_second_look(request):
    if not request.reseal_ordinary_chat or request.openrouter_catalog is not None:
        return request
    rows = _read_endpoint_catalog(request.model)
    if rows and not isinstance(rows, PartialEndpointCatalog):
        raise OrdinaryCatalogReseal(rows)
    return replace(request, openrouter_catalog=rows)  # failed reads cannot price the candidate or fetch twice


def read_openrouter_endpoint_catalog(
    model: str, *, allow_live_fetch: bool = False, force_refresh: bool = False,
) -> Tuple[PriceRows | PartialEndpointCatalog, str]:
    """Read one public OpenRouter model's endpoint catalog and its observation ISO timestamp.

    Non-OpenRouter or non-public routes return ``({}, "")`` with zero network requests,
    even when ``force_refresh=True``.
    """
    from ouroboros.llm_pricing import openrouter_endpoint_slug

    slug = openrouter_endpoint_slug(model)
    if not slug:
        return {}, ""
    rows = _read_catalog(("openrouter", slug), model, allow_live_fetch or force_refresh, force_refresh=force_refresh)
    with _pricing_lock:
        observed_at = _pricing_observed_at.get(("openrouter", slug), "")
    return rows, observed_at


def _freshness(key: CatalogKey) -> Tuple[bool, bool]:
    """Under ``_pricing_lock``: whether ``key``'s cached catalog is fresh, and whether a failed read holds it in its
    retry cooldown (an incomplete endpoint list is fresh only for that cooldown)."""
    retry_later = time.time() < _pricing_retry_after.get(key, 0.0)
    if isinstance(_cached_pricing.get(key, {}), PartialEndpointCatalog):
        return retry_later, retry_later
    fetched = _pricing_fetched_at.get(key)
    return bool(fetched) and time.time() - fetched < _pricing_ttl_sec(), retry_later


def _read_catalog(key: CatalogKey, route_model: str | CloudruCatalog, allow_live_fetch: bool, *,
                  force_refresh: bool = False, require_fresh: bool = False) -> PriceRows | PartialEndpointCatalog:
    """One catalog through the shared cache: ``key`` is a provider (its all-model catalog, answered stale unless
    ``require_fresh``) or ``(provider, slug)`` (one model's endpoints, never answered stale). A caller that may read
    and meets a read of ``key`` in flight waits for it, at most one request's own timeout, and decides on what is
    stored when its wait ends (a row published just as it times out answers too): never an empty answer for a read it
    could have joined, and past that deadline (by the clock, whatever woke it) no read of its own."""
    deadline, timed_out = time.monotonic() + _FETCH_TIMEOUT_SEC, False
    with _pricing_lock:
        while True:
            fresh, retry_later = _freshness(key)
            cached, flying = _cached_pricing.get(key, {}), key in _pricing_fetch_in_progress
            if flying and allow_live_fetch and not (force_refresh or fresh or retry_later or timed_out):
                woken = _pricing_lock.wait(max(0.0, deadline - time.monotonic()))
                timed_out = not woken or time.monotonic() >= deadline  # a wake-up regained past it is expiry too
                continue  # woken or timed out: look again at the entry under the reacquired lock
            if not force_refresh and (not allow_live_fetch or fresh or retry_later or flying or timed_out):
                endpoint_read = isinstance(route_model, str) and bool(route_model)
                return {} if (endpoint_read or require_fresh) and not fresh else cached
            if flying:
                return cached if fresh else {}
            _pricing_fetch_in_progress.add(key)
            break
    return _fetch_claimed(key, route_model)


def _fetch_claimed(key: CatalogKey, route_model: str | CloudruCatalog) -> PriceRows | PartialEndpointCatalog:
    """Read ``key``'s catalog as the owner of its claim in ``_pricing_fetch_in_progress`` (taken under the lock by the
    caller), store what came back, then release the claim and wake every waiter, whatever happened."""
    provider = key[0] if isinstance(key, tuple) else key
    rows: PriceRows | PartialEndpointCatalog = {}
    try:
        rows = _fetch_live_rows(provider, route_model) if route_model else _fetch_live_rows(provider)
    except Exception as exc:
        log.warning("Failed to fetch %s pricing catalog (%s)", provider, type(exc).__name__)
    finally:
        observed_iso = utc_now_iso()
        with _pricing_lock:
            _pricing_fetch_in_progress.discard(key)
            _cached_pricing[key] = rows
            if rows:
                _pricing_observed_at[key] = observed_iso
            if rows and not isinstance(rows, PartialEndpointCatalog):
                _pricing_fetched_at[key] = time.time()
                _pricing_retry_after.pop(key, None)
            else:
                _pricing_fetched_at.pop(key, None)
                # A missing or incomplete catalogue prices nothing. Avoid its outage delay
                # on every dispatch, but retry on the short cooldown, not the tariff TTL.
                _pricing_retry_after[key] = time.time() + 30.0
            if provider == "cloudru":
                _retain_cloudru_catalog(key)
            _pricing_lock.notify_all()
    return rows


def cloudru_rows(catalog: Optional[CloudruCatalog], *, allow_live_fetch: bool = False,
                 require_fresh: bool = False, probe_free: bool = False) -> PriceRows:
    if catalog is None:
        return {}
    key = catalog.cache_key
    with _pricing_lock:
        _cloudru_readers[key] += 1
    try:
        return _read_catalog(key, catalog, allow_live_fetch and (probe_free or catalog.rate is not None),
                             require_fresh=require_fresh)
    finally:
        with _pricing_lock:
            _cloudru_readers[key] -= 1
            if not _cloudru_readers[key]:
                del _cloudru_readers[key]
            _retain_cloudru_catalog(key)


def cloudru_request_tariff(request: Any, *, allow_ordinary_lookup: bool = False,
                          allow_stale: bool = False) -> Optional[tuple]:
    """The pinned or fresh quote; a passive review estimate can read an expired row offline."""
    facts = request.cost_evidence or {}
    if "cloudru_tariff" in facts:
        return facts["cloudru_tariff"]
    return cloudru_rows(request.cloudru_catalog, allow_live_fetch=request.allow_live_fetch and not allow_stale,
                        require_fresh=not allow_stale, probe_free=allow_ordinary_lookup).get(
                            normalize_model_identity(request.model))


def pin_cloudru_request(request: Any) -> Any:
    """Pin the physical reservation's quote once, allowing a bound read for free rows even without FX."""
    if request.cloudru_catalog is None:
        return request
    return replace(request, cost_evidence={**(request.cost_evidence or {}), "cloudru_tariff":
                   cloudru_request_tariff(request, allow_ordinary_lookup=True)})


def tariff_read_pending(model: str, *, provider: Optional[str] = None, processing_mode: str = "",
                        warm: bool = False, cloudru: Optional[CloudruCatalog] = None) -> bool:
    """Whether this process is reading the catalog ``zero_tariff`` prices this route by. With ``warm``, a cold one (not
    fresh, no read in flight, no failed read in its retry cooldown) is claimed here and read on one short-lived daemon
    thread: the caller learns at once that it is pending and never reads the network itself (a supervisor-loop door
    skips that work this tick). Nothing is stored beyond the cache the read fills."""
    route = _route(model, provider)
    read = ((cloudru.cache_key, cloudru) if cloudru else None) if route == "cloudru" else _catalog_key(
        route, str(model or "").strip() if processing_mode else "")
    if read is None:
        return False
    with _pricing_lock:
        if read[0] in _pricing_fetch_in_progress:
            return True
        if not warm or any(_freshness(read[0])):
            return False
        _pricing_fetch_in_progress.add(read[0])
    try:
        threading.Thread(target=_fetch_claimed, args=read, daemon=True, name="pricing-warm").start()
    except Exception:  # no thread: release the claim, and the price stays unknown
        with _pricing_lock:
            _pricing_fetch_in_progress.discard(read[0])
            _pricing_lock.notify_all()
        return False
    return True


def declared_token_limits(provider: str, model: str) -> Dict[int, Tuple[str, str]]:
    """The token limits the route's endpoint catalogue declares for ``model``, each with what it limits and where:
    ``max_prompt_tokens`` caps the input, ``context_length`` is a total that holds the reply.

    Read from the endpoint rows ``get_pricing`` keeps beside the tariffs: its cache, else its one free bounded
    fetch; a route without a catalogue, or a failed read, declares nothing. What one refusal's number may equal
    (``context_anchor.cited_limit_refusal``), never a planning limit: one model id spans endpoints with different
    windows, and the observation scope does not name the serving one."""
    limits: Dict[int, Tuple[str, str]] = {}
    route = str(model or "").strip()  # none names no endpoints: never the all-model catalogue
    for tag, row in (get_pricing(provider=provider, model=route) if route else {}).items():
        source = getattr(row, "source", {})
        for key, kind in (("max_prompt_tokens", "input"), ("context_length", "total")):
            if type(source.get(key)) is int and source[key] > 0 and (
                    source[key] not in limits or (kind, limits[source[key]][0]) == ("input", "total")):
                limits[source[key]] = (kind, f"the endpoint catalogue ({tag} {key})")  # an input cap wins: it sheds less
    return limits


# The tier a call asked, from a host tier or the native word its request carried; another word ("auto") prices
# nothing. An explicit Standard (``default``) keeps every other tier out, a sort shortcut's admission included.
# ``ordinary`` is no tier: see ``_ordinary_pool``.
_POOL_MODES = {"standard": "standard", "default": "standard", "fast": "fast", "priority": "fast",
               "economy": "economy", "flex": "economy", "ultrafast": "ultrafast"}
# The endpoint tiers each asked tier may be served and billed by (OpenRouter's service-tier routing): Ultrafast and
# Priority fall back down. Flex with no Flex endpoint routes normally at the default router (``_ROUTED_NORMALLY``),
# where a Priority endpoint of an open-weight model takes part (no catalogue field says which models are open-weight),
# never Ultrafast.
_ROUTED_NORMALLY = ("standard", "fast")
_POOL_TIERS = {"ultrafast": ("ultrafast", "fast", "standard"), "fast": ("fast", "standard"), "standard": ("standard",),
               "economy": _ROUTED_NORMALLY}


def _no_dearer(row: tuple, ceiling: tuple) -> bool:
    """Whether neither ``row``'s input nor its output rate is proven above ``ceiling``'s; an unknown rate proves nothing."""
    for index in (0, 3):
        if row[index] is not None and ceiling[index] is not None and float(row[index]) > float(ceiling[index]):
            return False
    return True


def processing_pool(endpoints: Mapping[str, tuple], mode: str, *, prompt_tokens: int = 0,
                    pinned: bool = False) -> List[tuple]:
    """The endpoint tariffs (``get_pricing`` rows of one model) a call asked at host tier ``mode`` may be billed by.

    Flex takes its Flex endpoints and any other its rule could admit: no dearer by input and by output than one of
    them, at base rates or at this prompt's input-length band (either reading the provider may apply), an unknown
    rate proving nothing; without a Flex endpoint, what normal routing reaches (``_POOL_TIERS``). An endpoint whose
    tier is unknown (``source["processing"]`` absent) may serve any tier, so it is in every pool; with provider
    routing ``pinned`` (an order or preset may admit any endpoint) the whole list is. The bound overstates rather
    than prices the call below what it may cost."""
    rows = list(endpoints.values())
    if pinned:
        return rows

    def tier(row: tuple) -> Optional[str]:
        return getattr(row, "source", {}).get("processing")

    unknown = [row for row in rows if tier(row) is None]
    prompt = max(0, int(prompt_tokens or 0))
    flex = [row for row in rows if tier(row) == "economy"] if mode == "economy" else []
    if flex:
        return flex + [row for row in rows if tier(row) not in (None, "economy") and any(
            _no_dearer(row, ceiling) or _no_dearer(pricing_at_prompt(row, prompt), pricing_at_prompt(ceiling, prompt))
            for ceiling in flex)] + unknown
    return [row for row in rows if tier(row) in _POOL_TIERS[mode]] + unknown


def _row_has_conditional_media(row: Any) -> bool:
    from ouroboros.llm_pricing import OPENROUTER_MEDIA_METERS, classify_openrouter_tariff

    if not row:
        return False
    if isinstance(row, Mapping):
        charges = row.get("conditional_charges")
        if charges is None and isinstance(row.get("pricing"), Mapping):
            _, charges = classify_openrouter_tariff(row.get("pricing"))
        return bool(OPENROUTER_MEDIA_METERS.intersection(charges or ()))
    return bool(OPENROUTER_MEDIA_METERS.intersection(
        getattr(row, "source", {}).get("conditional_charges") or ()))


def _model_catalog_has_conditional_media(raw: str) -> bool:
    from ouroboros.llm_pricing import openrouter_endpoint_slug

    slug = openrouter_endpoint_slug(raw) or normalize_model_identity(raw)
    norm = normalize_model_identity(raw)
    cached = _read_catalog("openrouter", "", allow_live_fetch=False)
    unpriced_media = getattr(cached, "unpriced_media_models", ())
    if slug in unpriced_media or norm in unpriced_media:
        return True
    catalog, _ = display_tariffs("openrouter")
    display_unpriced = getattr(catalog, "unpriced_media_models", ())
    if slug in display_unpriced or norm in display_unpriced:
        return True
    return _row_has_conditional_media(catalog.get(slug) or catalog.get(norm))


def openrouter_has_conditional_media(model: str) -> bool:
    """Whether any known OpenRouter tariff for ``model`` carries a non-zero conditional media meter
    (``image``, ``audio``, ``video``, etc.) that text-token rates do not bound."""
    raw = str(model or "").strip()
    if not raw:
        return False
    rows = _read_endpoint_catalog(raw, allow_live_fetch=False)
    endpoint_rows = (list(rows.rows.values()) + list(rows.duplicates)
                     if isinstance(rows, PartialEndpointCatalog) else list(rows.values()))
    if any(_row_has_conditional_media(row) for row in endpoint_rows):
        return True
    return _model_catalog_has_conditional_media(raw)


def _unpriced_for(row: Any, has_nontext_input: bool) -> bool:
    """Whether an endpoint row's token rates cannot price this request: the tariff charges what they cannot carry
    (``unpriced``, a media-metered "Price unknown" row included), or it states a conditional media meter that a
    request carrying non-text input may incur. The estimate and the zero test read only this."""
    return bool(getattr(row, "source", {}).get("unpriced")) or (has_nontext_input and _row_has_conditional_media(row))


def _endpoint_cost(row: tuple, prompt_tokens: int, completion_tokens: int,
                   cache_usage: Optional[Dict[str, Any]], *, has_nontext_input: bool = False) -> Optional[float]:
    """One endpoint's whole cost for this call, or None when its token rates cannot price it (``_unpriced_for``)."""
    if _unpriced_for(row, has_nontext_input):
        return None
    return _cost_from_pricing(row, prompt_tokens, completion_tokens, cache_usage, exact_cache_tiers=True)


def _ordinary_pool(rows: List[tuple]) -> Optional[List[tuple]]:
    """``processing_mode="ordinary"``: what bounds a public OpenRouter call that carries no native tier, which
    a workspace default or preset the host cannot see may serve at ANY tier, Ultra included.

    It is every endpoint on the selected model's fresh list. Missing tier evidence leaves the bound unknown (None)."""
    return rows if rows and all(getattr(row, "source", {}).get("processing") for row in rows) else None


def _routing_pinned(route: str, *, flex: bool = False) -> bool:
    """Whether OpenRouter provider routing for ``route`` (Settings floor composed with any active
    standing/work serving preference) may admit endpoints a tier pool leaves out
    (``llm_routing.routing_admits_any_endpoint``). Only a figure with no candidate reads it: a
    candidate's own routing (``AttemptRequest.provider_routing_pinned``) is what its send carries."""
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_routing import openrouter_chat_routing, resolve_target, routing_admits_any_endpoint

    try:
        target = resolve_target(route)
    except ConnectionUnavailable:
        return True  # the connection's routing cannot be read: only the whole list bounds its calls
    return routing_admits_any_endpoint(openrouter_chat_routing(target, []), flex=flex)


def wrapup_screen_bound(model: str, native_tier: str, output_limit: int, *,
                        routing_pinned: Optional[bool] = None) -> Optional[float]:
    """A transcript-independent public router bound for an authored last-fit screen.

    None means there is no tariff to consult. Infinity asks for the actual candidate: the previous
    round's input count cannot bound a new prompt, a cache write, or a prompt-dependent tier.
    Only a flat output-only tariff can clear this screen without reading the transcript.
    ``routing_pinned`` is the screened candidate's own routing fact; None reads the settings (``_routing_pinned``).
    """
    from ouroboros.llm_pricing import openrouter_endpoint_slug

    if not openrouter_endpoint_slug(model) or (native_tier and native_tier not in _POOL_MODES):
        return None
    rows = get_pricing(provider="openrouter", model=model)
    if not rows:
        return None
    mode = _POOL_MODES.get(native_tier)
    if not native_tier and any(not getattr(row, "source", {}).get("processing") for row in rows.values()):
        return None  # even the exact ordinary request would have no bound
    pool = (processing_pool(rows, mode, pinned=_routing_pinned(model) if routing_pinned is None else routing_pinned)
            if mode and mode != "economy" else list(rows.values()))  # Flex eligibility depends on input length
    if not pool:
        return None
    cache_writes = normalize_model_identity(model).startswith("anthropic/")
    highest_output = 0.
    for row in pool:
        source = getattr(row, "source", {})
        if source.get("unpriced"):
            return float("inf") if mode == "economy" else None
        if source.get("conditional_charges"):
            return float("inf")
        for rates in (row, *(tier for _, tier in getattr(row, "tiers", ()))):
            input_rates = (rates[0], rates[1], rates[2], getattr(rates, "cache_write_1h", None)) if cache_writes else rates[:1]
            if any(rate != 0 for rate in input_rates) or rates[3] is None:
                return float("inf")
            highest_output = max(highest_output, rates[3])
    return highest_output * output_limit / 1_000_000


def endpoint_processing(catalog: PriceRows | PartialEndpointCatalog, only: Optional[list[str]] = None) -> Dict[str, Any]:
    """One model's endpoint catalogue as the tiers it lists: ``{modes, complete, endpoints}``.

    ``modes`` are the host tiers some endpoint's own tier word reads as, in ``CALL_TIERS`` order; ``complete`` says
    every endpoint's word was read (a catalogue fact, never a price or a key's entitlement), so an empty or unread
    catalogue is ``[]`` and false. Each endpoint keeps its ``tag``, its native ``service_tier`` only where its record
    carries the field (null stays null), ``mode`` where read, and ``price`` only where its figure is honest
    (``llm_pricing.openrouter_catalog_price``): a tier without a price is still a tier."""
    from ouroboros.model_slots import CALL_TIERS

    partial = isinstance(catalog, PartialEndpointCatalog)
    endpoints = catalog.rows if partial else catalog
    if only:
        endpoints = {tag: row for tag, row in endpoints.items() if tag in only}
    listed = [{"tag": source["endpoint_tag"],
               **{key: source[key] for key in ("service_tier", "price", "conditional_charges") if key in source},
               **({"mode": source["processing"]} if source.get("processing") else {})}
              for source in (getattr(row, "source", {}) for row in endpoints.values()) if source.get("endpoint_tag")]
    seen = {row["mode"] for row in listed if "mode" in row}
    return {"modes": [mode for mode in CALL_TIERS if mode in seen],
            "complete": not (partial or only) and len(listed) == len(endpoints) and bool(listed)
                        and all("mode" in row for row in listed),
            "endpoints": listed}


def route_processing(value: str, read_settings: Any) -> Dict[str, Any]:
    """``GET /api/model-catalog?processing_model=``: the tiers one OpenRouter route's model lists, ``{value, processing}``.

    Only a public slug (``llm_pricing.openrouter_endpoint_slug``) reads anything: then the settings
    (``read_settings()``), and only on a configured OpenRouter connection whose resolved base is OpenRouter's own its
    public endpoint list, through the pricing cache. Any other value, connection or base, an unread or empty list
    is ``[]`` and not complete. With provider restrictions, only explicitly included endpoint tags can
    attest a tier. Aliases, broader provider families and other routing rules stay unverified."""
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_pricing import openrouter_endpoint_slug
    from ouroboros.llm_routing import _or_provider_value, processing_transport_modes, resolve_target
    from ouroboros.provider_connections import connection_configured, connection_routes, connection_rows
    from ouroboros.provider_models import CONNECTIONS_KEY

    unknown = {"value": value, "processing": {"modes": [], "complete": False, "endpoints": []}}
    if not openrouter_endpoint_slug(value):
        return unknown
    settings = dict(read_settings())
    rows, connection = connection_rows(settings.get(CONNECTIONS_KEY)), parse_model_route(value).connection
    own = next((known for known in connection_routes(rows) if (known.kind, known.connection) == ("openrouter", connection)),
               None)
    if own is None or not connection_configured(own, settings.get, rows):
        return unknown
    try:
        target = resolve_target(value, settings)
    except ConnectionUnavailable:
        return unknown
    if target.get("provider") != "openrouter" or not processing_transport_modes(target):
        return unknown
    routing = {**_or_provider_value(settings.get("OUROBOROS_OR_PROVIDER")),
               **_or_provider_value(target.get("provider_routing"))}
    if set(routing) - {"only", "allow_fallbacks"} or routing.get("allow_fallbacks", True) is not True:
        return unknown
    only = routing.get("only")
    if "only" in routing and (not isinstance(only, list) or not only or
                              not all(isinstance(tag, str) and tag for tag in only)):
        return unknown
    return {"value": value, "processing": endpoint_processing(_read_endpoint_catalog(value), only)}


def estimate_cost_optional(model: str, prompt_tokens: Optional[int], completion_tokens: Optional[int], *,
                           cache_usage: Optional[Dict[str, Any]] = None,
                           allow_live_fetch: bool = True,
                           provider: Optional[str] = None,
                           processing_mode: str = "",
                           routing_pinned: Optional[bool] = None,
                           has_nontext_input: bool = False,
                           require_fresh: bool = False, openrouter_catalog=None) -> Optional[float]:
    """Estimate cost from exact provider/model data, preserving unknown as None.

    A received reply passes a text count it did not report as None (``_usage_response.text_token_counts``):
    it adds nothing, and both base text rates stay required; only a reported zero frees its class's rate.

    ``cache_usage`` and everything after it are KEYWORD-ONLY: the 4th slot used
    to be a positional ``cached_tokens: int``, and a stale positional caller
    would otherwise be silently coerced through the isinstance guard to ``{}``,
    dropping cache accounting invisibly. Keyword-only makes such a caller a
    loud ``TypeError`` instead.

    ``cache_usage`` folds the prompt-cache facts into one mapping (the <8-parameter
    contract; keys are the usage-row field names, all optional):

    - ``cached_tokens``: prompt tokens served from cache (read tier).
    - ``cache_write_tokens``: prompt tokens written to cache this call.
    - ``prompt_cache_ttl``: the requested write tier (``"5m"``/``"1h"``).
    - ``cache_write_tokens_by_ttl``: Anthropic's per-tier write split
      (``usage.cache_creation`` → ``{"5m": n, "1h": n}``), harvested when the
      provider reports it: on a ``1h`` request whose payload also produced 5m
      writes (e.g. a server-tool block cached at the default tier beside the 1h
      prefix) only the genuine 1h share bills the extended-tier price. An incomplete
      split cannot price the whole call. Absent a split, the estimate uses the requested tier.

    A named ``processing_mode`` (a host tier or its native word) uses an OpenRouter endpoint-pool upper estimate
    with literal tier prices (``processing_pool``); it is not an exact endpoint quote, and a missing tariff or a
    charge token rates cannot carry keeps the amount unknown. ``ordinary`` (only a public OpenRouter reservation or
    preflight that carries no native tier asks it) bounds every tier on the selected model (``_ordinary_pool``).
    Empty mode keeps the legacy model-catalog estimate: a reference figure, no bound on the endpoint that serves the
    call, and it adds no per-model read. Provider-reported cost remains the settlement authority.
    ``routing_pinned`` is the priced candidate's own routing fact (``llm_routing.routing_admits_any_endpoint``);
    None, for a figure with no candidate, reads the settings (``_routing_pinned``). ``require_fresh`` (a binding
    decision's quote) prices by no catalog past its TTL, as ``zero_tariff`` reads them: such a price is unknown.
    A raised dispatch's ``openrouter_catalog`` is the result of this reservation's own lookup, even if it found nothing.
    """
    route = _route(model, provider)
    if route == "local":
        return 0.0
    billed = _billed_rows(model, route, processing_mode, allow_live_fetch, routing_pinned, require_fresh=require_fresh,
                          has_nontext_input=has_nontext_input, openrouter_catalog=openrouter_catalog)
    if billed is None:
        return None
    _rows, pool, endpoint = billed
    if not endpoint:
        if route == "cloudru":
            return cloudru_cost(pool(0)[0], prompt_tokens, completion_tokens, cache_usage or {}, nontext=has_nontext_input)
        return _cost_from_pricing(pool(0)[0], prompt_tokens, completion_tokens, cache_usage)
    costs = [_endpoint_cost(row, prompt_tokens, completion_tokens, cache_usage, has_nontext_input=has_nontext_input)
             for row in pool(prompt_tokens) or ()]
    return max(costs) if costs and all(cost is not None for cost in costs) else None


def _route(model: Any, provider: Optional[str]) -> str:
    route = provider_for_model(str(model or "").strip()) if provider is None else provider
    return str(route or "").strip().lower() or "unknown"


def _billed_rows(model: str, route: str, processing_mode: str, allow_live_fetch: bool, routing_pinned: Optional[bool],
                 *, require_fresh: bool = False,
                 has_nontext_input: bool = False, openrouter_catalog=None) -> Optional[Tuple[List[tuple], Any, bool]]:
    """The tariff rows a request of this shape is priced by before its size is known, the one selection
    ``estimate_cost_optional`` and ``zero_tariff`` share: ``(rows, pool, endpoint)`` (every row of the catalog read;
    ``pool(prompt_tokens)`` the rows a prompt of that length may be billed by, None when nothing bounds it; whether
    they are endpoint tariffs), or None when nothing prices the route. A request with ``has_nontext_input`` is also
    priced by nothing when an OpenRouter model-level tariff states a conditional media meter it may incur."""
    raw_model = str(model or "").strip()
    if route == "openrouter":
        from ouroboros.llm_pricing import is_public_openrouter_route

        if not is_public_openrouter_route(raw_model):
            return None  # even the model-level reference tariff belongs only to the public API
    if not processing_mode:
        fresh = {"require_fresh": True} if require_fresh else {}  # the estimate's read keeps its call shape
        pricing = get_pricing(provider=route, allow_live_fetch=allow_live_fetch,
                              **({"model": raw_model} if route == "cloudru" else {}), **fresh).get(
            normalize_model_identity(raw_model))
        if not pricing:
            return None
        if route == "openrouter" and has_nontext_input:
            if _row_has_conditional_media(pricing) or openrouter_has_conditional_media(raw_model):
                return None
            cached_ep = _read_endpoint_catalog(raw_model, allow_live_fetch=False)
            if not cached_ep or isinstance(cached_ep, PartialEndpointCatalog):
                return None
        return [pricing], lambda _prompt: [pricing], False
    from ouroboros.llm_pricing import openrouter_endpoint_slug

    mode = _POOL_MODES.get(processing_mode)
    if (route != "openrouter" or not openrouter_endpoint_slug(raw_model)
            or (mode is None and processing_mode != "ordinary")):
        return None  # no public slug: nothing to price it by, and no scan of the whole catalogue
    endpoints = (get_pricing(provider=route, model=raw_model, allow_live_fetch=allow_live_fetch)
                 if openrouter_catalog is None else openrouter_catalog)
    if isinstance(endpoints, PartialEndpointCatalog):
        return None
    if has_nontext_input and _model_catalog_has_conditional_media(raw_model):
        return None
    rows = list(endpoints.values())
    if mode is None:
        return rows, lambda _prompt: _ordinary_pool(rows), True
    pinned = bool(endpoints) and (_routing_pinned(raw_model, flex=mode == "economy")
                                  if routing_pinned is None else routing_pinned)
    return rows, lambda prompt: processing_pool(endpoints, mode, prompt_tokens=prompt, pinned=pinned), True


def zero_tariff(model: str, *, provider: Optional[str] = None, processing_mode: str = "",
                routing_pinned: Optional[bool] = None, cache_ttl: str = "", has_nontext_input: bool = False,
                allow_live_fetch: bool = False, cloudru: Optional[CloudruCatalog] = None) -> Optional[bool]:
    """Whether every call the estimate could bound for a request of this shape costs exactly $0, whatever its size.

    True only when, at every prompt length and every change of pool membership (each tier threshold and the length
    just past it: OpenRouter's ``min_prompt_tokens`` is exclusive for the pool's selector and the charge alike,
    ``pricing_at_prompt``, so a band begins one token past its threshold), every row the request may be billed by
    (``_billed_rows``) is priced and bills $0 for input and output and, with ``cache_ttl``, the cache read and the
    write at that lifetime (the classes the reservation charges this model,
    ``_usage_cache_splits.reservation_cache_write``). False once any of them is positive; None when the catalog is
    missing, partial, unbound or past its TTL, or a class the request bills is unpriced. ``has_nontext_input`` meets
    the estimate's own gate (``_billed_rows``, ``_unpriced_for``): a conditional media meter such a request may incur
    leaves it unknown, while a text-only request is decided by its text meters. A cache rate the request never incurs
    does not block a zero. ``local`` is True. ``allow_live_fetch`` reads a catalog this process does not hold fresh
    (joining a read in flight); without it only fresh cached rows answer."""
    route = _route(model, provider)
    if route == "local":
        return True
    if route == "cloudru":
        from ouroboros.llm_pricing import cloudru_catalog

        rows = cloudru_rows(cloudru or cloudru_catalog(model), allow_live_fetch=allow_live_fetch,
                           require_fresh=True, probe_free=True)
        row = rows.get(normalize_model_identity(model))
        if row is None or processing_mode:
            return None
        return True if not any(row) else None if has_nontext_input else False
    billed = _billed_rows(model, route, processing_mode, allow_live_fetch, routing_pinned, require_fresh=True,
                          has_nontext_input=has_nontext_input)
    if billed is None:
        return None
    rows, pool, endpoint = billed
    lengths = {0} | {length for row in rows for minimum, _rates in getattr(row, "tiers", ())
                     for length in (int(minimum), int(minimum) + 1)}
    verdicts: set = set()
    for length in sorted(lengths):
        priced = pool(length)
        verdicts |= ({_zero_rates(row, length, cache_ttl, endpoint, has_nontext_input) for row in priced}
                     if priced else {None})
    return False if False in verdicts else None if None in verdicts else True


def _zero_rates(row: tuple, prompt_tokens: int, cache_ttl: str, endpoint: bool,
                has_nontext_input: bool = False) -> Optional[bool]:
    """Whether ``row`` bills a prompt of this length $0 in every class the request is charged (``zero_tariff``): False
    for a positive rate, None for an unpriced or unknown one, as ``_endpoint_cost`` and ``_cost_addends`` read it."""
    if endpoint and _unpriced_for(row, has_nontext_input):
        return None
    rates = pricing_at_prompt(row, prompt_tokens)
    if len(rates) != 4:
        return None
    charged = [rates[0], rates[3]]
    if cache_ttl:
        hourly = getattr(rates, "cache_write_1h", None) if not endpoint or _has_endpoint_price_source(rates) else None
        charged += [rates[1], hourly if cache_ttl == "1h" else rates[2]]
    if any(rate is not None and float(rate) > 0 for rate in charged):
        return False
    return None if any(rate is None or float(rate) != 0 for rate in charged) else True


def pricing_at_prompt(pricing: tuple, prompt_tokens: int) -> tuple:
    """Select a catalog's effective row; OpenRouter's min_prompt_tokens is exclusive."""
    prompt = max(0, int(prompt_tokens or 0))
    for minimum, tier in getattr(pricing, "tiers", ()):
        if prompt > int(minimum):
            pricing = tier
    return pricing


def _has_endpoint_price_source(row: tuple) -> bool:
    """A published endpoint or tier tariff, not the model-level reference price."""
    source = getattr(row, "source", {})
    native = source.get("service_tier")
    return bool(source.get("endpoint_tag") or source.get("processing") or
                (isinstance(native, str) and native in _POOL_MODES))


def _cost_addends(pricing: tuple, prompt_tokens: Optional[int], completion_tokens: Optional[int], cached_tokens: int,
                  write_tokens_by_ttl: Tuple[int, int], *, exact_cache_tiers: bool = False) -> Optional[Tuple[float, ...]]:
    """One complete tariff's five addends in dollars for one call: uncached input, cache reads, default-tier
    cache writes, extended-tier cache writes, output; None when a price a class of its tokens needs is unknown.
    With both text counts reported, a class reported as zero needs no price. An unreported text count (None) adds
    nothing and keeps the strict check of both base text rates. An endpoint bound can use an hourly
    price only from an endpoint or tier tariff, not from a model-level reference."""
    pricing = pricing_at_prompt(pricing, prompt_tokens)
    if len(pricing) != 4 or (None in (prompt_tokens, completion_tokens) and None in (pricing[0], pricing[3])):
        return None
    default_write_tokens, extended_write_tokens = write_tokens_by_ttl
    regular_input = max(0, (prompt_tokens or 0) - cached_tokens - default_write_tokens - extended_write_tokens)
    hourly_price = getattr(pricing, "cache_write_1h", None)
    if exact_cache_tiers and not _has_endpoint_price_source(pricing):
        hourly_price = None
    classes = ((regular_input, pricing[0]), (cached_tokens, pricing[1]), (default_write_tokens, pricing[2]),
               (extended_write_tokens, hourly_price), (completion_tokens or 0, pricing[3]))
    if any(tokens and price is None for tokens, price in classes):
        return None
    return tuple(tokens * float(price or 0.0) / 1_000_000 for tokens, price in classes)


def _cost_from_pricing(pricing: tuple, prompt_tokens: Optional[int], completion_tokens: Optional[int],
                       cache_usage: Optional[Dict[str, Any]], *, exact_cache_tiers: bool = False) -> Optional[float]:
    """Price one complete tariff; endpoint bounds compare whole costs, not rate maxima."""
    cache_row = cache_usage if isinstance(cache_usage, dict) else {}
    read = int(cache_row.get("cached_tokens") or 0)
    lifetimes = write_lifetimes(cache_row, assume_short=True)
    if lifetimes is None:
        return None
    addends = _cost_addends(pricing, prompt_tokens, completion_tokens, read, lifetimes,
                            exact_cache_tiers=exact_cache_tiers)
    if addends is None:
        return None
    return addends[0] + addends[1] + addends[2] + addends[3] + addends[4]


def cloudru_cost(tariff: Optional[tuple], prompt: Optional[int], completion: Optional[int],
                 cache_usage: Dict[str, Any], *, nontext: bool = False) -> Optional[float]:
    if tariff is None:
        return None
    if not any(tariff):
        return 0.0
    amount = None if nontext else _cost_from_pricing(tariff, prompt, completion, cache_usage)
    # A nonzero tariff never proves a free send, even if only a $0 token class was counted or a product underflowed.
    return amount if amount is not None and amount > 0 and isfinite(amount) else None


COST_CLASSES = ("cache_write", "cache_read", "output", "uncached_input")


def display_tariffs(provider: Optional[str]) -> Tuple[Dict[str, tuple], str]:
    """The route's tariffs a price DISPLAY may use, never fetched: what this process holds, else what the install's
    dated catalogue record holds (OpenRouter; the server prices no call itself). Keys are
    ``normalize_model_identity`` names; the second value is the record's date when the record answered."""
    route = str(provider or "").strip().lower()
    rows = get_pricing(provider=route, allow_live_fetch=False)
    if rows or route != "openrouter":
        return rows, ""
    from ouroboros.llm_pricing import recorded_openrouter_pricing

    return recorded_openrouter_pricing()


def cost_class_weights(pricing: Optional[tuple], usage: Dict[str, Any]) -> Optional[Dict[str, float]]:
    """What ``pricing`` charges one call for each class of its tokens (``COST_CLASSES``), as WEIGHTS for sharing
    that call's RECORDED cost out by class; None when a price or a token count it needs is unknown.

    ``usage`` carries the usage-row fields (``prompt_tokens``, ``completion_tokens``, ``cached_tokens``,
    ``cache_write_tokens``, ``prompt_cache_ttl``, the reported ``cache_write_tokens_by_ttl``). These are the
    addends ``_cost_from_pricing`` sums; only their ratios are meant, the recorded cost stays the amount."""
    counts = [usage.get(name) for name in ("prompt_tokens", "completion_tokens", "cached_tokens")]
    if not pricing or any(count is None for count in counts):
        return None  # a count the row does not have is unknown, never zero
    prompt, completion, read = (max(0, int(count)) for count in counts)
    lifetimes = write_lifetimes(usage)
    if lifetimes is None:
        return None  # written at a lifetime the row does not name: never assumed to be the cheaper one
    addends = _cost_addends(pricing, prompt, completion, read, lifetimes)
    if addends is None:
        return None
    uncached, cache_read, short_write, hourly_write, output = addends
    return {"cache_write": short_write + hourly_write, "cache_read": cache_read, "output": output, "uncached_input": uncached}


def write_lifetimes(usage: Dict[str, Any], writes: Optional[int] = None, *,
                    assume_short: bool = False) -> Optional[Tuple[int, int]]:
    """A reported split must account for every write. Only an absent split permits a request-tier estimate."""
    from ouroboros._usage_response import cache_write_split, cache_write_total

    split = cache_write_split(usage)
    if usage.get("cache_write_tokens_invalid"):
        return None
    if writes is None:
        writes, invalid = cache_write_total(usage, split)
        if invalid:
            return None
    if split:
        if None in split.values() or sum(split.values()) != writes:
            return None
        return split.get("5m", 0), split.get("1h", 0)
    if writes is None:
        return (0, 0) if assume_short else None
    if writes == 0:
        return 0, 0
    if usage.get("prompt_cache_ttl") == "1h":
        return 0, writes
    if usage.get("prompt_cache_ttl") == "5m" or assume_short:
        return writes, 0
    return None


def infer_api_key_type(model: str, provider: Optional[str] = None) -> str:
    """An explicit provider's key type, unknown for an unrecognized provider.

    ``claudexor`` is explicit route evidence (#1578): a session's seat or observed
    model text never relabels it as an OpenRouter or Anthropic key, empty model included.
    Callers classifying a requested model may omit the provider to parse the route."""
    provider_name = str(provider or "").strip().lower()
    if provider_name in {"local", "openrouter", "openai", "anthropic", "openai-compatible", "cloudru", "gigachat",
                         "minimax", "deepseek", "zai", "aimlapi", "claudexor", "unknown"}:
        return provider_name
    if provider_name:
        return "unknown"
    raw_model = str(model or "").strip()
    route = parse_model_route(raw_model)
    if route.kind != "openrouter":
        return route.kind
    head, separator, _ = raw_model.partition("::")
    if separator and head.partition("@")[0] == "openrouter" and route.valid:
        return "openrouter"  # An explicit connection outranks heuristics about its native model name.
    normalized = normalize_model_identity(raw_model)
    if normalized.startswith("openai/"):
        return "openrouter"
    if normalized.startswith("openai-compatible/"):
        return "openai-compatible"
    if normalized.startswith("cloudru/"):
        return "cloudru"
    if normalized.startswith("gigachat/"):
        return "gigachat"
    # NB: un-prefixed "minimax/..." deliberately falls through to OpenRouter below —
    # unlike cloudru/gigachat, minimax IS a real OpenRouter vendor namespace, and
    # slash-form ids stay router-style by design (direct routing uses minimax::,
    # already resolved by provider_for_model above). Classifying minimax/ as the
    # direct key would make safety.py demand MINIMAX_API_KEY on OpenRouter installs.
    if normalized.startswith(("anthropic/", "google/", "openai/", "x-ai/", "qwen/", "minimax/", "deepseek/")):
        return "openrouter"
    if "claude" in normalized.lower():
        return "anthropic"
    return "openrouter"


def infer_provider_from_model(model: str) -> str:
    """Derive the billing provider string from a model identifier.

    Rules (same prefix logic as infer_api_key_type, returns canonical provider name;
    the registry drives it, so every direct prefix — anthropic::, openai::,
    openai-compatible::, cloudru::, gigachat::, minimax::, deepseek:: — maps to
    its provider):
      anthropic::*          → "anthropic"
      openai::*             → "openai"
      openai-compatible::*  → "openai-compatible"
      cloudru::*            → "cloudru"
      gigachat::*           → "gigachat"
      anything else         → "openrouter"  (un-prefixed OpenRouter routing)

    This classifies requested routes, not missing evidence after a send.
    """
    provider = provider_for_model(model)
    # Historical billing attribution: local-suffixed ids billed as openrouter.
    return "openrouter" if provider == "local" else provider


def infer_model_category(model: str) -> str:
    """Infer model category by comparing against configured model env vars."""
    model = str(model or "").strip()
    if model.endswith(" (local)"):
        model = model[:-8]
    normalized = normalize_model_identity(model)
    for cat, val in (
        ("main", runtime_setting("OUROBOROS_MODEL", "")),
        ("heavy", runtime_setting("OUROBOROS_MODEL_HEAVY", "")),
        ("light", runtime_setting("OUROBOROS_MODEL_LIGHT", "")),
    ):
        if val and normalized == normalize_model_identity(val):
            return cat
    # Fallbacks is a comma chain -> a model is "fallback" if it is ANY link of the chain
    # (parsed via the shared SSOT, which also honors the legacy singular env), not only
    # when it equals the whole raw comma-string.
    from ouroboros.config import parse_fallback_chain
    for fb in parse_fallback_chain():
        if fb and normalized == normalize_model_identity(fb):
            return "fallback"
    return "other"


def normalize_usage_cost(usage: Dict[str, Any], *, model: str, use_local: bool,
                         provider: str = "unknown") -> tuple[Optional[float], str, str, bool]:
    """Project reported cash, estimating only absent prices; mutate the usage facts together.

    Callers pass normalized usage, including the host's ``cost_invalid`` marker.
    Local execution is the explicit free exception; subscription absence is unknown.
    """
    from ouroboros._usage_response import (
        malformed_token_counts, observed_processing_mode, provider_cost_value, text_token_counts,
    )
    from ouroboros._usage_settlement import has_nontext_usage

    raw_cost = usage.get("cost")
    cost = provider_cost_value(raw_cost)
    display_model = str(usage.get("resolved_model") or model)
    provider = "local" if use_local else (str(usage.get("provider") or provider).strip().lower() or "unknown")
    estimated = bool(usage.get("cost_estimated"))
    if use_local:
        cost, estimated = 0.0, False
        display_model = local_lane_label(model, True)
        usage.update(cost_invalid=False, cost_final=True)
    elif cost is None and (raw_cost is not None or usage.get("cost_invalid")):
        log.warning("Provider reported an invalid cost (type=%s) for %s; keeping unknown, skipping estimation",
                    type(raw_cost).__name__, display_model)
        usage["cost_invalid"] = True
    elif (cost is None and provider not in {"claudexor", "cloudru", "unknown"} and not usage.get("provider_reported_cost_only")
          and any(counts := text_token_counts(usage))
          and not has_nontext_usage(usage) and not malformed_token_counts(usage)
          and usage.get("cost_coverage") != "partial"):
        # The ledger's rules (``_usage_settlement.settlement_fields``): without reported text counts a paid call
        # stays unknown, never an estimated $0; reported audio or image usage is never priced as text; a malformed
        # count is no observed zero — an adapter's partial row, the same fact settlement
        # refuses, prices nothing here either.
        processing_mode = observed_processing_mode(provider, usage)
        cost = estimate_cost_optional(
            display_model, *counts,
            cache_usage=usage,
            provider=provider, **({"processing_mode": processing_mode} if processing_mode else {}),
        )
        estimated = cost is not None
    usage.update(provider=provider, cost=cost, cost_estimated=estimated)
    if cost is None or estimated:
        usage["cost_final"] = False
    return cost, display_model, provider, estimated


def emit_llm_usage_event(
    event_queue: Optional[queue.Queue],
    task_id: str,
    model: str,
    usage: Dict[str, Any],
    cost: Optional[float],
    category: str = "task",
    provider: Optional[str] = None,
    source: str = "loop",
    cost_estimated: Optional[bool] = None,
    *,
    response_received_at: Optional[str] = None,
) -> None:
    """
    Emit llm_usage event to the event queue.

    Args:
        event_queue: Queue to emit events to (may be None)
        task_id: Task ID for the event
        model: Model name used for the LLM call
        usage: Usage dict from LLM response
        cost: Calculated cost for this call
        category: Budget category (task, evolution, consciousness, consciousness_task,
            review, summarize, other)
    """
    if not event_queue:
        return
    try:
        # Task-tree attribution from the bound usage scope (worker-side truth;
        # the supervisor additionally backfills lane/role from RUNNING).
        root_task_id = parent_task_id = ""
        try:
            from ouroboros.usage_accounting import current_usage_scope

            scope = current_usage_scope()
            if scope is not None:
                root_task_id = str(scope.root_task_id or "")
                parent_task_id = str(scope.parent_task_id or "")
        except Exception:
            pass
        from ouroboros.event_usage import event_token_counts
        from ouroboros.provider_connections import PROVIDER_KINDS
        from ouroboros.provider_models import parse_model_route

        resolved_provider = str(provider or usage.get("provider") or "").strip().lower() or "unknown"
        resolved_connection = str(usage.get("connection") or "").strip()
        if not resolved_connection and resolved_provider in PROVIDER_KINDS:
            resolved_connection = parse_model_route(str(model or ""), use_local=False).connection or "default"
        event_queue.put_nowait({
            "type": "llm_usage",
            "ts": utc_now_iso(),
            **({"response_received_at": response_received_at} if response_received_at is not None else {}),
            "task_id": task_id,
            "root_task_id": root_task_id,
            "parent_task_id": parent_task_id,
            "model": model,
            "api_key_type": infer_api_key_type(model, resolved_provider),
            "model_category": infer_model_category(model),
            "provider": resolved_provider,
            **({"connection": resolved_connection} if resolved_connection else {}),
            "source": source,
            **{key: usage[key] for key in ("llm_call_id", "execution_id", "round_id", "round", "session_id")
               if key in usage},
            # #1578: each counter is reported, a measured 0, or null — never an invented zero.
            **event_token_counts(usage),
            "prompt_cache_ttl": str(usage.get("prompt_cache_ttl") or ""),
            "cost": cost,
            "cost_estimated": (
                bool(cost_estimated)
                if cost_estimated is not None
                else bool(usage.get("cost_estimated"))
            ),
            "usage": usage,
            "category": category,
            # Compatibility telemetry only. Monetary authority is the durable
            # physical-attempt ledger; ids allow joining without double charge.
            "accounting_authority": "physical_attempt_ledger",
            "ledger_attempt_ids": list(usage.get("ledger_attempt_ids") or []),
        })
    except Exception:
        log.debug("Failed to put llm_usage event to queue", exc_info=True)


def price_source(provider: Any, settings: Optional[Mapping[str, Any]] = None, model: str = "", *,
                 search: bool = False, full_route: str = "", live: bool = False, has_nontext_input: bool = False) -> str:
    """How a route's price is known: ``local`` (no charge), ``subscription`` (the plan's time, not money), ``catalog``
    (its provider's live catalog, ``get_pricing``), ``manual`` (the owner's own tariff for a route no catalog prices,
    ``manual_pricing``; ``full_route`` names its connection), ``reported`` (AI/ML API: no catalog or owner's tariff
    prices it, a call counts by the price its reply states, ``_usage_response.response_reported_price``, and adds
    nothing to known spend when it states none), ``unknown`` (a call adds nothing to known spend), or only under a
    condition its published entry for ``model`` (or its ``search``) sets (DeepSeek,
    ``pricing_catalog.price_condition``): ``off_peak_usd`` (a call wholly off-peak, on a key billed in USD) or
    ``usd`` (a search on a key billed in USD). Cloud.ru uses ``live`` only for Settings' current read;
    a draft does not acquire a live dispatch revision. ``has_nontext_input`` needs a Cloud.ru free row."""
    kind = str(provider or "").strip().lower()
    if kind in ("local", "claudexor"):
        return "local" if kind == "local" else "subscription"
    if kind == "aimlapi":
        return "reported"
    if kind == "deepseek":
        from ouroboros.pricing_catalog import price_condition

        return price_condition(model, search=search) or "unknown"
    if kind == "cloudru":
        from ouroboros.llm_pricing import cloudru_catalog, saved_cloudru_catalog

        route = full_route or model
        catalog = saved_cloudru_catalog(route, settings) if live and settings is not None else cloudru_catalog(
            route, settings=settings)
        if catalog and ((catalog.rate is not None and not has_nontext_input) or zero_tariff(
                route, provider=kind, cloudru=catalog, has_nontext_input=has_nontext_input) is True):
            return "catalog"
        return "unknown"
    from ouroboros.manual_pricing import route_price_source  # OpenRouter's catalog, else the owner's tariff

    return route_price_source(kind, full_route or model, settings, search=search, read_setting=runtime_setting)


# The Models roles in their order, with the label Settings gives each.
_SPEND_ROLES = (("main", "Main"), ("light", "Light"), ("safety", "Safety Supervisor"), ("vision", "Vision"),
                ("consciousness", "Consciousness"), ("fallback", "Fallback"))


def _role_routes(settings: Mapping[str, Any], role: str) -> List[Tuple[str, bool]]:
    """The ``(model, local)`` routes a role's calls may take by this document, as the runtime resolves them: the
    one rule of a role's slot asked over the document (``route_choice.following_route``). The fallback chain runs
    its entries on its own box."""
    from ouroboros.route_choice import box_checked, following_route

    read = settings.get
    if role == "fallback":
        local = box_checked(read("USE_LOCAL_FALLBACK"))
        return [(entry.strip(), local) for entry in str(read("OUROBOROS_MODEL_FALLBACKS") or "").split(",") if entry.strip()]
    return [following_route(role, read=read)]


def _coverage_catalog(value: Any) -> Tuple[List[Mapping[str, Any]], bool]:
    """Rows and whether they can inherit a helper's tier. Turning off delegation still permits named reviews."""
    if isinstance(value, str):
        try:
            value = json.loads(value or "null")
        except ValueError:
            return [], False
    enabled = not isinstance(value, Mapping) or value.get("enabled") is not False
    items = value.get("items") if isinstance(value, Mapping) else value
    rows = [row for row in items if isinstance(row, Mapping)] if isinstance(items, list) else []
    return rows, enabled


def _routing_coverage_routes(settings: Mapping[str, Any]) -> Dict[str, Tuple[str, List[dict]]]:
    """Configured price groups, independent of whether any room or live plugin sends on them."""
    from ouroboros.routing_policy import normalize_policy, normalize_tool_models, saved_profile

    profile = saved_profile(settings)
    routes = {}
    try:
        if policy := normalize_policy(profile["policy"]):
            routes["Configured router model"] = ("model_router", [policy["evaluator"]])
            routes["Configured lead options"] = ("lead", policy["options"])
    except ValueError:
        pass  # the runtime refuses an unreadable policy; independent tool bindings can still resolve
    try:
        if tools := normalize_tool_models(profile["tool_models"]):
            routes["Configured plugin tool models"] = ("plugin_tool", list(tools.values()))
    except ValueError:
        pass  # the runtime refuses unreadable tool bindings without dropping the policy
    return routes


def spend_coverage(settings: Mapping[str, Any], subagents: Any = None, *,
                   live: bool = False) -> Tuple[List[str], List[Dict[str, str]]]:
    """What spends money the limits cannot count, as Dashboard › Costs names it under them: ``(not counted,
    partly counted)``. Not counted: a role whose route has no known price, a catalog kind's route resolved to another
    endpoint included (``all model roles`` when none of the
    configured ones has; the Safety Supervisor only while a Safety mode asks it), a leg of built-in web search (a
    later one runs when the earlier fails, as a fallback model does), enabled API helpers (``Agents``;
    ``subagents`` is the resolved catalog, else the document's), and configured routing options, evaluator and
    plugin tool models. The routing groups describe saved possibilities, not selection, permission or spend.
    Partly counted, ``{name, condition}``: a group whose
    every route is priced, some only under a ``price_source`` condition (``off_peak_usd`` outranks ``usd``;
    ``reported``, a call whose reply states its price, stands beside either and beside an unpriced route, so such a
    group is in both lists, its published condition kept): a group under two conditions is named once for each.
    ``off_peak_usd`` and the owner's flat tariff (``manual``) price text alone, so Vision, whose every call carries an
    image, is not counted there. Cloud.ru Vision needs a fresh free tariff; paid text rates cannot bound it.
    Neither is a group whose calls on a route are sent in a special mode, the tier their dispatch resolves
    (``special_mode``): a flat tariff does not cover it. The Main chat's own model joins Main's routes only while
    the owner's tariff or its own replies price it (``manual``, ``reported``): with an empty table only an AI/ML API
    chat changes what Main shows.
    ``live``: ``settings`` is this installation's own read, so the retired environment tier its dispatch still reads
    beneath every role resolves here too."""
    from ouroboros.composer_cognition import main_chat_choice, ordinary_model_choice
    from ouroboros.deployment_policy import checker
    from ouroboros.manual_pricing import has_configured_tariffs
    from ouroboros.model_slots import _row_tier_on_route, resolve_processing_preference, task_processing_preference
    from ouroboros.route_choice import PROCESSING_KEY, room_processing
    from ouroboros.settings_scales import normalize_safety_mode

    chat = main_chat_choice(settings)  # its tolerant readers keep an unreadable chat following Main
    choice = chat["model_choice"]
    chosen = ordinary_model_choice(choice)
    chat_route = (chosen["model"], bool(chosen.get("use_local"))) if chosen.get("kind") == "model" else None
    chat_work = {"model_role": "lead" if chat_route else "main", "metadata": {PROCESSING_KEY: room_processing(chat)}}
    works = ({"model_role": "main"}, chat_work, {"model_role": "consciousness"})
    checks = any(normalize_safety_mode(settings.get(key)) != "off"
                 for key in ("OUROBOROS_SAFETY_MODE", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"))
    managed = checker() if checks else None

    def private_base(model: str) -> bool:
        """A route whose resolved endpoint is not its provider's public one is priced only by what that endpoint
        reports (``llm_routing.provider_reported_cost_only``), whatever the public catalog lists; a connection
        that cannot resolve keeps its kind's answer."""
        from ouroboros.llm_routing import provider_reported_cost_only, resolve_target

        try:
            return provider_reported_cost_only(resolve_target(model, dict(settings)))
        except Exception:
            return False

    catalog_rows, helpers_enabled = _coverage_catalog(
        subagents if subagents is not None else settings.get("OUROBOROS_SUBAGENTS"))
    reserves = _role_routes(settings, "fallback")
    document = dict(settings)

    def special_mode(model: str, local: Optional[bool], role: str, *, override: Optional[str] = None) -> bool:
        """Project the same work and role choices as dispatch, including a return to a held tier."""
        from ouroboros.llm_routing import resolve_target
        from ouroboros.manual_pricing import ORDINARY_MODES
        from ouroboros.transport_custody import apply_processing_preference, submitted_processing_mode

        if role == "safety" and managed is not None:
            return False  # the deployment pins ordinary processing on each of its checker routes
        try:
            base, here = resolve_target(model, document), (model, bool(local))

            def asked(work: dict, acting: str = "", route: Any = here) -> str:
                return task_processing_preference(work, model_role=acting, route=route, settings=document,
                                                  allow_env_fallback=live)

            if role == "safety_recheck" and override == "fast":
                own = _row_tier_on_route(role, override, here, settings=document)
            else:
                own = resolve_processing_preference(role, override=override, settings=document, model=model,
                                                    use_local=local, strict_retired=False, allow_env_fallback=live)
            if role.startswith("fallback:"):
                tiers = [asked(work, role) for work in works]
                # An unmanaged checker walks each distinct API route once, without inheriting the work's tier.
                if checks and managed is None:
                    earlier = reserves[:int(role.removeprefix("fallback:"))]
                    if here not in _role_routes(settings, "safety") and here not in earlier:
                        tiers.append(own)
            elif role in ("lead", "model_router", "plugin_tool", "safety_recheck"):
                # Only lead options can carry a room tier. The other calls use their own role.
                tiers = [own]
                if role == "lead" and choice["kind"] == "rules":
                    tiers.append(asked(chat_work, role))
            elif role == "subagent":
                # A named reviewer's legacy Fast has no payer. A helper can inherit from its actual work.
                tiers = [own] if override or own != "fast" else []
                if override is None and helpers_enabled:
                    chain = ("", *(f"fallback:{i}" for i in range(len(reserves))))
                    tiers.extend(asked(work, acting) for acting in chain for work in works)
            else:
                tiers = [own] if here in _role_routes(settings, role) else []
                if role == "main" and here == (chat_route or _role_routes(settings, "main")[0]):
                    tiers.append(asked(chat_work, route=chat.get("processing_route") or here))
        except Exception:
            return False
        for value in tiers:
            if not value:
                continue
            target, payload = {**base, "processing_preference": value}, {}
            apply_processing_preference(target, payload)
            if submitted_processing_mode(target, payload) not in ORDINARY_MODES:
                return True
        return False

    def source(model: str, local: Optional[bool], *, role: str, override: Optional[str] = None) -> str:
        if not model:
            return "catalog"
        route = parse_model_route(model, use_local=local)
        said = price_source(route.kind, settings, route.model, full_route=model, live=live,
                            has_nontext_input=role == "vision")
        if said == "catalog" and route.kind != "cloudru" and (private_base(model) or (
                role == "vision" and route.kind == "openrouter" and openrouter_has_conditional_media(route.model))):
            return "unknown"
        return "unknown" if said == "manual" and special_mode(model, local, role, override=override) else said

    def conditions(sources: List[str]) -> List[str]:
        # An unpriced route hides a published entry's condition unless a reply's own price keeps the group partly
        # counted: then every condition its counted calls carry is said beside the gap.
        published = [c for c in ("off_peak_usd", "usd") if c in sources][:1]
        reported = ["reported"] if "reported" in sources else []
        head = (["unknown"] + (published if reported else [])) if "unknown" in sources else published
        return head + reported

    def joins_main(model: str, local: bool) -> bool:
        route = parse_model_route(model, use_local=local)
        return price_source(route.kind, settings, route.model, full_route=model) in ("manual", "reported")

    def role_routes(role: str) -> List[Tuple[str, bool]]:
        routes = _role_routes(settings, role)
        # An empty table retains the original notice. Once configured, a missing price is a gap,
        # never a reason to drop the deployment's reserve routes from its Safety group.
        if role == "safety" and managed is not None:
            reserves = [(model, local) for model, local, _account in managed.routes()]
            # Without one, a reserve that only its reply prices (reported) still joins: Safety can send it.
            return reserves if has_configured_tariffs(settings) else [
                *routes, *(route for route in reserves if route not in routes and source(*route, role=role) == "reported")]
        if role == "main" and chat_route and chat_route not in routes and joins_main(*chat_route):
            return [*routes, chat_route]
        return routes

    routed = [(role, label, role_routes(role)) for role, label in _SPEND_ROLES if role != "safety" or checks]
    routed = [(label, conditions([("unknown" if said in ("off_peak_usd", "manual") and role == "vision" else said)
                                  for said in (source(model, local, role=f"fallback:{index}" if role == "fallback" else role)
                                               for index, (model, local) in enumerate(routes))]))
              for role, label, routes in routed if any(model for model, _ in routes)]
    groups: List[Tuple[str, str]] = []
    # Roles fold into `all model roles` only when each is counted alike; a role both unpriced and reported, or one
    # under a condition the others lack, is named itself (one partly counted line), never folded and named again.
    whole = len(routed) > 1 and all(said == routed[0][1] for _label, said in routed) and not (
        len(routed[0][1]) > 1 and "unknown" in routed[0][1])
    for kind in ("unknown", "off_peak_usd", "reported"):
        roles = [label for label, said in routed if kind in said]
        groups += [("all model roles", kind)] if whole and roles else [(label, kind) for label in roles]
    try:
        from ouroboros.search_routes import resolve_web_search_route
        legs = resolve_web_search_route(settings=settings).get("legs") or []
    except Exception:
        log.debug("Could not resolve the web search route for the spend gaps", exc_info=True)
        legs = []
    search_prices = []
    for leg in legs:
        if (name := leg.get("source")) not in (None, "", "ddgs"):
            route = connection_id(name, leg.get("connection", "")) + "::" + (leg.get("model") or "search")
            price = price_source(name, settings, search=True, full_route=route)
            search_prices.append("unknown" if price == "catalog" and private_base(route) else price)
    groups += [("Web search", said) for said in conditions(search_prices)]
    rows = [row for row in catalog_rows
            if row.get("enabled", True) is not False and isinstance(row.get("route"), Mapping)]
    held = {}
    if live and rows and settings.get("OUROBOROS_SUBAGENTS"):
        from ouroboros.remote_placement import agent_fast_status

        held = agent_fast_status(settings)

    def agent_tier(row):
        # An explicit but withheld choice cannot borrow the parent's tier.
        if state := held.get(row.get("subagent_id")):
            return "fast" if state == "active" else ""
        return str(row.get("processing_preference") or "") or None

    groups += [("Agents", said) for said in conditions([
        source(str(route.get("target_id") or ""), None, role="subagent", override=agent_tier(row))
        for row in rows for route in (row["route"],) if route.get("kind") == "api_model"])]
    for label, (role, bindings) in _routing_coverage_routes(settings).items():
        exact_routes = dict.fromkeys((row["model"], row["use_local"]) for row in bindings)
        groups.extend((label, said) for said in conditions([source(*route, role=role) for route in exact_routes]))
    if checks and managed is None:
        from ouroboros.provider_models import claudexor_engine
        recheck_raw = str(settings.get("OUROBOROS_MODEL_SAFETY_RECHECK") or "").strip()
        if recheck_raw and not recheck_raw.endswith(" (local)") and not claudexor_engine(recheck_raw):
            recheck_tier = str(settings.get("OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING") or "").strip() or None
            groups += [("Safety second check", said) for said in conditions([
                source(recheck_raw, False, role="safety_recheck", override=recheck_tier)])]
    return ([name for name, kind in groups if kind == "unknown"],
            [{"name": name, "condition": kind} for name, kind in groups if kind != "unknown"])
