"""Single-owner OpenRouter provider-routing validation, composition, and endpoint projection.

Dated live-probe facts (2026-12-05T19:58:19Z, public ``openrouter.ai`` Chat Completions,
``z-ai/glm-5.3`` and ``deepseek/deepseek-v4.1-flash``):
- ``P-R3`` (output limit vs ``order``): OpenRouter filters endpoints in pipeline order
  ``Tier Endpoint Rows -> Context Length -> Fallback``. With ``allow_fallbacks=True``,
  endpoints below ``max_tokens`` are skipped before ``order``/fallback (HTTP 200 on a
  larger endpoint); with ``allow_fallbacks=False``, OpenRouter returns HTTP 404 rather
  than silently truncating.
- ``P2`` (selector matching): ``only`` and ``ignore`` accept exact tags (``wafer/us``),
  base slugs (``wafer``, ``pearl-research``), and case-insensitive display names
  (``Wafer``, ``InferenceNet``, ``Pearl Research``, ``Relace``).
- ``P3`` (ranking precedence): ``order`` overrides ``sort`` and ``preferred_max_latency``;
  ``only`` + ``sort="price"`` honors ``sort`` inside the allowed pool.
- ``P4`` (stickiness vs filters): ``only`` preserves ``session_id`` stickiness across the
  allowed subset; ``ignore`` (exact tag or base slug) applies before stickiness and is a
  hard exclusion even under ``allow_fallbacks=True`` (returning HTTP 404 when ``only``
  and ``ignore`` cancel out).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

# Native OpenRouter provider routing keys validated for mind/owner route_options.
# Excluded unconditionally: service_tier, enforce_distillable_text, model, effort, headers, credentials.
ALLOWED_ROUTE_OPTION_KEYS = frozenset({
    "order",
    "only",
    "ignore",
    "allow_fallbacks",
    "require_parameters",
    "sort",
    "quantizations",
    "max_price",
    "preferred_min_throughput",
    "preferred_max_latency",
    "zdr",
    "data_collection",
})
FORBIDDEN_ROUTE_OPTION_KEYS = frozenset({
    "service_tier",
    "enforce_distillable_text",
    "model",
    "effort",
    "headers",
    "api_key",
    "base_url",
    "session_id",
})
_SORT_VALUES = frozenset({"price", "throughput", "latency"})
_SORT_PARTITIONS = frozenset({"model", "none"})
_MAX_PRICE_KEYS = frozenset({"prompt", "completion", "image", "request"})
_PERCENTILE_KEYS = frozenset({"p50", "p75", "p90", "p99"})
_DATA_COLLECTION_VALUES = frozenset({"allow", "deny"})
_RANKING_KEYS = frozenset({"order", "sort", "preferred_min_throughput", "preferred_max_latency"})
_POOL_AXIS_KEYS = frozenset({"only", "ignore", "order", "quantizations"})
_SET_LIST_KEYS = frozenset({"only", "ignore", "quantizations"})
_PROVEN_FILTER_KEYS = frozenset({
    "only",
    "ignore",
    "order",
    "allow_fallbacks",
    "require_parameters",
    "sort",
    "quantizations",
    "max_price",
    "preferred_min_throughput",
    "preferred_max_latency",
    "zdr",
    "data_collection",
})

# Presets keep explicit booleans so a connection "resilience" overrides a global "repro".
OPENROUTER_PROVIDER_PRESETS: Mapping[str, Dict[str, Any]] = {
    "resilience": {"allow_fallbacks": True},
    "repro": {"allow_fallbacks": False},
}


class RouteOptionsError(ValueError):
    """Typed refusal for invalid, unsupported, or conflicting OpenRouter serving options."""

    def __init__(self, code: str, message: str, *, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = dict(details or {})


@dataclass(frozen=True)
class ComposedRouting:
    """Canonical composed OpenRouter provider dict plus per-key authority provenance."""

    provider: Dict[str, Any]
    provenance: Dict[str, str]


def _clean_string_list(value: Any, *, key: str, sort_canonical: bool) -> List[str]:
    if not isinstance(value, list) or not value:
        raise RouteOptionsError("invalid_route_options", f"{key} must be a non-empty list of provider strings.")
    cleaned: List[str] = []
    seen_lower: set[str] = set()
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise RouteOptionsError("invalid_route_options", f"{key} entries must be non-empty strings.")
        token = item.strip()
        lowered = token.lower()
        if lowered not in seen_lower:
            seen_lower.add(lowered)
            cleaned.append(token)
    return sorted(cleaned, key=str.lower) if sort_canonical else cleaned


def _clean_sort(value: Any) -> Any:
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm not in _SORT_VALUES:
            raise RouteOptionsError("invalid_route_options", f"sort must be one of {sorted(_SORT_VALUES)}.")
        return norm
    if isinstance(value, Mapping):
        unknown = set(value) - {"by", "partition"}
        if unknown or "by" not in value:
            raise RouteOptionsError("invalid_route_options", "sort object accepts 'by' and optional 'partition'.")
        by = str(value.get("by") or "").strip().lower()
        if by not in _SORT_VALUES:
            raise RouteOptionsError("invalid_route_options", f"sort.by must be one of {sorted(_SORT_VALUES)}.")
        out: Dict[str, Any] = {"by": by}
        if "partition" in value and value["partition"] is not None:
            part = str(value["partition"]).strip().lower()
            if part not in _SORT_PARTITIONS:
                raise RouteOptionsError("invalid_route_options", f"sort.partition must be one of {sorted(_SORT_PARTITIONS)}.")
            out["partition"] = part
        return out
    raise RouteOptionsError("invalid_route_options", "sort must be 'price', 'throughput', 'latency', or {by, partition}.")


def _clean_max_price(value: Any) -> Dict[str, float]:
    if not isinstance(value, Mapping) or not value:
        raise RouteOptionsError("invalid_route_options", "max_price must be a non-empty object.")
    unknown = set(value) - _MAX_PRICE_KEYS
    if unknown:
        raise RouteOptionsError("invalid_route_options", f"max_price keys must be within {sorted(_MAX_PRICE_KEYS)}.")
    cleaned: Dict[str, float] = {}
    for comp in sorted(value):
        raw = value[comp]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or float(raw) < 0:
            raise RouteOptionsError("invalid_route_options", f"max_price.{comp} must be a non-negative number.")
        cleaned[comp] = float(raw)
    return cleaned


def _clean_preferred_metric(value: Any, *, key: str) -> Any:
    if not isinstance(value, bool) and isinstance(value, (int, float)) and float(value) > 0:
        return float(value) if isinstance(value, float) else int(value)
    if isinstance(value, Mapping) and value:
        unknown = set(value) - _PERCENTILE_KEYS
        if unknown:
            raise RouteOptionsError("invalid_route_options", f"{key} keys must be within {sorted(_PERCENTILE_KEYS)}.")
        cleaned: Dict[str, float] = {}
        for pct in sorted(value):
            raw = value[pct]
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or float(raw) <= 0:
                raise RouteOptionsError("invalid_route_options", f"{key}.{pct} must be a positive number.")
            cleaned[pct] = float(raw)
        return cleaned
    raise RouteOptionsError("invalid_route_options", f"{key} must be a positive number or percentile map.")


def validate_openrouter_route_options(raw: Any) -> Dict[str, Any]:
    """Validate and canonicalize an OpenRouter ``route_options`` mapping.

    Empty dict ``{}`` is valid and means "clear this layer". Unknown keys, forbidden
    billing/tier/model keys, and contradictory ranking keys (``order`` combined with
    ``sort`` or ``preferred_*``, per Probe P3 2026-12-05) are refused before send.
    """
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise RouteOptionsError("invalid_route_options", "route_options must be a JSON object.")
    if not raw:
        return {}
    forbidden = sorted(set(raw) & FORBIDDEN_ROUTE_OPTION_KEYS)
    if forbidden:
        raise RouteOptionsError(
            "forbidden_route_option",
            f"route_options may not set {', '.join(forbidden)} (use dedicated model/tier/effort controls).",
            details={"keys": forbidden},
        )
    unknown = sorted(set(raw) - ALLOWED_ROUTE_OPTION_KEYS)
    if unknown:
        raise RouteOptionsError(
            "unknown_route_option",
            f"Unknown OpenRouter route_options key(s): {', '.join(unknown)}.",
            details={"keys": unknown, "allowed": sorted(ALLOWED_ROUTE_OPTION_KEYS)},
        )
    cleaned: Dict[str, Any] = {}
    for key, value in raw.items():
        if value is None:
            continue
        if key == "order":
            cleaned["order"] = _clean_string_list(value, key="order", sort_canonical=False)
        elif key in _SET_LIST_KEYS:
            cleaned[key] = _clean_string_list(value, key=key, sort_canonical=True)
        elif key in ("allow_fallbacks", "require_parameters", "zdr"):
            if not isinstance(value, bool):
                raise RouteOptionsError("invalid_route_options", f"{key} must be a boolean.")
            cleaned[key] = value
        elif key == "sort":
            cleaned["sort"] = _clean_sort(value)
        elif key == "max_price":
            cleaned["max_price"] = _clean_max_price(value)
        elif key in ("preferred_min_throughput", "preferred_max_latency"):
            cleaned[key] = _clean_preferred_metric(value, key=key)
        elif key == "data_collection":
            if not isinstance(value, str) or value.strip().lower() not in _DATA_COLLECTION_VALUES:
                raise RouteOptionsError("invalid_route_options", "data_collection must be 'allow' or 'deny'.")
            cleaned["data_collection"] = value.strip().lower()
    if "order" in cleaned and any(k in cleaned for k in ("sort", "preferred_min_throughput", "preferred_max_latency")):
        raise RouteOptionsError(
            "contradictory_ranking_options",
            "Do not combine 'order' with 'sort' or 'preferred_*' (OpenRouter 'order' overrides sort/preferred ranking; "
            "use 'only' + 'sort'/'preferred_*' instead).",
        )
    if "only" in cleaned and "ignore" in cleaned:
        surviving = [sel for sel in cleaned["only"] if not any(
            selector_contains(ign, sel) for ign in cleaned["ignore"]
        )]
        if not surviving:
            raise RouteOptionsError(
                "empty_provider_pool",
                "route_options 'only' and 'ignore' leave no eligible provider.",
            )
    return canonicalize_provider_routing(cleaned)


def canonicalize_provider_routing(routing: Any) -> Dict[str, Any]:
    """Canonical copy: sort unordered set-valued lists while keeping ``order`` intact."""
    if not isinstance(routing, Mapping):
        return {}
    out: Dict[str, Any] = {}
    for key in sorted(routing):
        value = copy.deepcopy(routing[key])
        if key in _SET_LIST_KEYS and isinstance(value, list):
            seen: Dict[str, str] = {}
            for item in value:
                if isinstance(item, str) and item.strip():
                    seen.setdefault(item.strip().lower(), item.strip())
            value = [seen[k] for k in sorted(seen)]
        out[key] = value
    return out


def _norm_family(selector: str) -> str:
    """Normalize a display name or slug to compare family equivalence (e.g. 'Pearl Research' ~ 'pearl-research')."""
    text = str(selector or "").strip().lower()
    base = text.partition("/")[0]
    return "".join(ch for ch in base if ch.isalnum())


def selector_matches_endpoint(selector: str, tag: str, provider_name: str = "") -> bool:
    """Whether OpenRouter selector ``selector`` matches catalog row ``(tag, provider_name)``.

    Grounded in Probe P2 (2026-12-05): OpenRouter accepts exact tags (``wafer/us``),
    base slugs (``wafer``, ``pearl-research``), and display names (``Wafer``,
    ``InferenceNet``, ``Pearl Research``, ``Relace``).
    """
    sel = str(selector or "").strip().lower()
    if not sel:
        return False
    t = str(tag or "").strip().lower()
    pname = str(provider_name or "").strip().lower()
    if t and (t == sel or t.startswith(sel + "/")):
        return True
    if pname and pname == sel:
        return True
    # Exact base-slug match when selector has no slash and matches normalized display family.
    if "/" not in sel and t and _norm_family(sel) == _norm_family(t):
        return True
    return False


def selector_contains(broader: str, narrower: str) -> bool:
    """Whether ``broader`` covers every endpoint ``narrower`` selects (exact or family containment)."""
    b = str(broader or "").strip().lower()
    n = str(narrower or "").strip().lower()
    if not b or not n:
        return False
    if b == n:
        return True
    if "/" not in b:
        if n.startswith(b + "/"):
            return True
        if _norm_family(b) == _norm_family(n):
            return True
    return False


def intersect_provider_selectors(
    incumbent: Sequence[str],
    narrowing: Sequence[str],
    catalog: Optional[Mapping[str, Any]] = None,
) -> List[str]:
    """Intersect two ``only`` lists without ever widening an exact tag into a broader family.

    If ``incumbent`` has ``["wafer/us"]`` and ``narrowing`` has ``["Wafer"]`` (e.g., from
    ``openrouter_metadata.attempts``), returns ``["wafer/us"]``. Returns ``[]`` when disjoint.
    """
    inc = [str(s).strip() for s in incumbent if isinstance(s, str) and s.strip()]
    nar = [str(s).strip() for s in narrowing if isinstance(s, str) and s.strip()]
    if not inc or not nar:
        return []
    kept: List[str] = []
    seen: set[str] = set()

    def _add(item: str) -> None:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            kept.append(item)

    for a in inc:
        for b in nar:
            if selector_contains(b, a):
                _add(a)
            elif selector_contains(a, b):
                _add(b)
    if isinstance(catalog, Mapping) and catalog:
        # Catalog-assisted exact intersection so mixed display names / slugs (e.g. "Google" vs "google-vertex/global")
        # are not dropped just because another pair in the list matched syntactically.
        for tag, row in catalog.items():
            pname = str((getattr(row, "source", {}) or {}).get("provider_name") or "")
            if any(selector_matches_endpoint(a, tag, pname) for a in inc) and any(
                selector_matches_endpoint(b, tag, pname) for b in nar
            ):
                if not any(selector_matches_endpoint(k, tag, pname) for k in kept):
                    _add(str(tag))
    return sorted(kept, key=str.lower)


def _endpoint_matches_any(selectors: Sequence[str], tag: str, source: Mapping[str, Any]) -> bool:
    pname = str(source.get("provider_name") or "")
    return any(selector_matches_endpoint(sel, tag, pname) for sel in selectors)


def merge_owner_words_layers(
    standing_owner_words: Optional[Mapping[str, Any]],
    work_owner_words: Optional[Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Compose standing and work-scoped verified ``owner_words`` layers on one route.

    Preserves non-conflicting standing owner restrictions (e.g. a new standing ``only`` reaches
    a running task with work ``preferred_max_latency``), unions ``ignore``, joins ``max_price`` part by part, and lets explicit
    work-scoped owner overrides win on same-key or ranking-axis conflicts.
    """
    if not work_owner_words:
        return copy.deepcopy(dict(standing_owner_words)) if standing_owner_words else None
    if not standing_owner_words:
        return copy.deepcopy(dict(work_owner_words))
    merged = copy.deepcopy(dict(standing_owner_words))
    work_copy = copy.deepcopy(dict(work_owner_words))
    # If work sets 'order', drop conflicting standing sort/preferred_* (and vice versa).
    if "order" in work_copy:
        for rk in ("sort", "preferred_min_throughput", "preferred_max_latency"):
            merged.pop(rk, None)
    elif any(k in work_copy for k in ("sort", "preferred_min_throughput", "preferred_max_latency")):
        merged.pop("order", None)
    for k, v in work_copy.items():
        if k == "ignore" and isinstance(merged.get("ignore"), list) and isinstance(v, list):
            seen: Dict[str, str] = {}
            for item in [*merged["ignore"], *v]:
                if isinstance(item, str) and item.strip():
                    seen.setdefault(item.strip().lower(), item.strip())
            merged["ignore"] = [seen[key] for key in sorted(seen)]
        elif k == "max_price" and isinstance(merged.get(k), Mapping) and isinstance(v, Mapping):
            merged[k] = {**merged[k], **v}  # each part stands on its own: a work's word replaces that part alone
        else:
            merged[k] = v
    return canonicalize_provider_routing(merged)


def _filter_by_processing_mode(rows: Dict[str, Any], processing_mode: str = "", *, model: str = "",
                               prompt_tokens: int = 0) -> Dict[str, Any]:
    """Model OpenRouter funnel Step 1 (Tier Endpoint Rows, Probe P-R3 2026-12-05).

    When an explicit ``processing_mode`` is supplied, keep only endpoints eligible in
    ``pricing.processing_pool(..., pinned=False)``. Models carrying ``:floor`` or ``:nitro``
    suffixes lawfully admit tier endpoints (``llm_pricing.py``). Otherwise (ordinary default
    request), drop opt-in tier rows (``economy``/flex, ``fast``/priority, ``ultrafast``)
    while keeping ``standard`` and unlabelled (``None``) rows.
    """
    from ouroboros.llm_pricing import openrouter_pool_sort
    from ouroboros.pricing import _POOL_MODES, processing_pool

    pm = str(processing_mode or "").strip().lower()
    mode = _POOL_MODES.get(pm) if pm else None
    if mode:
        eligible = {id(r) for r in processing_pool(rows, mode, pinned=False, prompt_tokens=prompt_tokens)}
        return {tag: row for tag, row in rows.items() if id(row) in eligible}
    if model and openrouter_pool_sort(model):
        return dict(rows)
    return {
        tag: row for tag, row in rows.items()
        if (getattr(row, "source", {}) or {}).get("processing") in (None, "", "standard")
    }


# OpenRouter's documented quantization families (provider selection, Quantization): a level admits its variants.
_QUANTIZATION_FAMILIES = {"fp4": ("mxfp4", "nvfp4"), "fp8": ("mxfp8",)}


def _quantization_admits(level: str, quantization: str) -> bool:
    return quantization == level or quantization in _QUANTIZATION_FAMILIES.get(level, ())


def admitted_endpoints(
    catalog: Any,
    routing: Any,
    *,
    processing_mode: str = "",
    model: str = "",
    prompt_tokens: int = 0,
    parameters: frozenset = frozenset(),
    unproven: bool = False,
) -> Optional[Dict[str, Any]]:
    """Return the subset of a COMPLETE catalog admitted by ``routing``, or ``None`` if catalog is incomplete/unknown.

    Single-owner endpoint filter shared by output-limit proof (``response_limits``),
    tariff range quotes (``loop_messages``), tier-floor validation, and ``inspect_route``.
    ``require_parameters`` drops an endpoint whose catalogued ``supported_parameters`` omit one of the request's
    sent ``parameters``; an endpoint without that list stays. ``unproven`` also keeps an endpoint no quantization
    level of its own excludes (the catalogue states none): what a send cannot rule out may still serve it.
    """
    from ouroboros.pricing import PartialEndpointCatalog

    if not catalog or isinstance(catalog, PartialEndpointCatalog) or not isinstance(catalog, Mapping):
        return None
    base_rows = _filter_by_processing_mode(dict(catalog), processing_mode, model=model, prompt_tokens=prompt_tokens)
    if not routing:
        return base_rows
    if not isinstance(routing, Mapping):
        return None
    cleaned = {k: v for k, v in routing.items() if v not in ([], {}, "", None)}
    if set(cleaned) - _PROVEN_FILTER_KEYS:
        return None  # Unknown routing key: cannot prove subset.

    rows = base_rows
    only = cleaned.get("only")
    if only is not None:
        if not isinstance(only, list) or not all(isinstance(s, str) and s.strip() for s in only):
            return None
        rows = {
            tag: row for tag, row in rows.items()
            if _endpoint_matches_any(only, tag, getattr(row, "source", {}) or {})
        }

    ignore = cleaned.get("ignore")
    if ignore is not None:
        if not isinstance(ignore, list) or not all(isinstance(s, str) and s.strip() for s in ignore):
            return None
        rows = {
            tag: row for tag, row in rows.items()
            if not _endpoint_matches_any(ignore, tag, getattr(row, "source", {}) or {})
        }

    order = cleaned.get("order")
    if order is not None and cleaned.get("allow_fallbacks") is False:
        if not isinstance(order, list) or not all(isinstance(s, str) and s.strip() for s in order):
            return None
        rows = {
            tag: row for tag, row in rows.items()
            if _endpoint_matches_any(order, tag, getattr(row, "source", {}) or {})
        }

    quantizations = cleaned.get("quantizations")
    if quantizations is not None:
        if not isinstance(quantizations, list) or not all(isinstance(q, str) and q.strip() for q in quantizations):
            return None
        allowed_q = {q.strip().lower() for q in quantizations}
        allowed_q |= {variant for level in allowed_q for variant in _QUANTIZATION_FAMILIES.get(level, ())}
        rows = {
            tag: row for tag, row in rows.items()
            if (level := str((getattr(row, "source", {}) or {}).get("quantization") or "").strip().lower()) in allowed_q
            or (unproven and not level)
        }

    if cleaned.get("require_parameters") is True and parameters:
        rows = {tag: row for tag, row in rows.items()
                if not isinstance(listed := (getattr(row, "source", {}) or {}).get("supported_parameters"), list)
                or not listed or set(parameters) <= set(listed)}

    max_price = cleaned.get("max_price")
    if isinstance(max_price, Mapping):
        prompt_cap = max_price.get("prompt")
        comp_cap = max_price.get("completion")
        filtered = {}
        for tag, row in rows.items():
            ok = True
            if prompt_cap is not None and len(row) >= 1 and row[0] is not None and float(row[0]) > float(prompt_cap):
                ok = False
            if comp_cap is not None and len(row) >= 4 and row[3] is not None and float(row[3]) > float(comp_cap):
                ok = False
            if ok:
                filtered[tag] = row
        rows = filtered

    if cleaned.get("zdr") is True:
        zdr_known = any((getattr(row, "source", {}) or {}).get("is_zdr") is not None for row in rows.values())
        if zdr_known:
            rows = {
                tag: row for tag, row in rows.items()
                if (getattr(row, "source", {}) or {}).get("is_zdr") is True
            }
    return rows


def catalog_quantization_summary(catalog: Any, admitted: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Disclose eligible and excluded quantization formats transparently (Fork 3A)."""
    from ouroboros.pricing import PartialEndpointCatalog

    rows = catalog.rows if isinstance(catalog, PartialEndpointCatalog) else (catalog if isinstance(catalog, Mapping) else {})

    def formats(pool: Mapping[str, Any]) -> List[str]:
        return sorted({str((getattr(row, "source", {}) or {}).get("quantization") or "unknown").strip() or "unknown"
                       for row in pool.values()})
    all_formats = formats(rows)
    if admitted is None:
        return {"catalog_complete": False, "all_formats": all_formats, "admitted_formats": [], "excluded_formats": []}
    admitted_formats = formats(admitted)
    return {"catalog_complete": not isinstance(catalog, PartialEndpointCatalog) and bool(rows),
            "all_formats": all_formats, "admitted_formats": admitted_formats,
            "excluded_formats": sorted(set(all_formats) - set(admitted_formats)),
            "admitted_count": len(admitted), "total_count": len(rows)}


def _apply_lower_layer(
    base: Dict[str, Any],
    provenance: Dict[str, str],
    lower: Mapping[str, Any],
    *,
    layer_name: str,
    strict_monotonic: bool,
    catalog: Optional[Mapping[str, Any]] = None,
) -> None:
    """Compose ``lower`` under ``base`` by meaning (monotonic narrowing when ``strict_monotonic``)."""
    # Snapshot higher-authority ranking keys BEFORE iterating this layer so two compatible
    # ranking keys in the same layer (e.g. sort + preferred_max_latency) never block each other.
    upper_ranking = set(base) & _RANKING_KEYS
    for key, value in lower.items():
        if value is None:
            continue
        if not strict_monotonic:
            base[key] = copy.deepcopy(value)
            provenance[key] = layer_name
            continue
        if key == "ignore":
            merged_ignore = list(base.get("ignore") or []) + list(value)
            seen: Dict[str, str] = {}
            for item in merged_ignore:
                seen.setdefault(item.lower(), item)
            # Lower layer may not ignore a higher layer's explicit first ordered choice.
            if base.get("order"):
                first = base["order"][0]
                if any(selector_contains(ign, first) for ign in seen.values()):
                    raise RouteOptionsError(
                        "owner_floor_holds",
                        f"Cannot ignore '{first}' because a higher authority ordered it first.",
                    )
            base["ignore"] = [seen[k] for k in sorted(seen)]
            provenance["ignore"] = f"{provenance['ignore']}+{layer_name}" if "ignore" in provenance else layer_name
        elif key == "only":
            if "only" in base:
                inter = intersect_provider_selectors(base["only"], value, catalog=catalog)
                if not inter:
                    raise RouteOptionsError(
                        "empty_provider_pool",
                        "Requested 'only' pool has no overlap with the binding higher-authority 'only' restriction.",
                    )
                if base.get("order"):
                    first = base["order"][0]
                    if not any(selector_contains(sel, first) or selector_contains(first, sel) for sel in inter):
                        raise RouteOptionsError(
                            "owner_floor_holds",
                            f"Cannot narrow 'only' to exclude higher-authority first choice '{first}'.",
                        )
                base["only"] = inter
                provenance["only"] = f"{provenance['only']}+{layer_name}"
            else:
                if base.get("order"):
                    first = base["order"][0]
                    if not any(selector_contains(sel, first) or selector_contains(first, sel) for sel in value):
                        raise RouteOptionsError(
                            "owner_floor_holds",
                            f"Cannot narrow 'only' to exclude higher-authority first choice '{first}'.",
                        )
                base["only"] = sorted(list(value), key=str.lower)
                provenance["only"] = layer_name
        elif key == "quantizations":
            if "quantizations" in base:
                upper_q = {q.lower() for q in base["quantizations"]}
                lower_q = {q.lower() for q in value}
                # A documented level admits its variants (``fp8``: ``mxfp8``): the meet keeps the narrower of a pair.
                inter_q = sorted({q for q in lower_q if any(_quantization_admits(u, q) for u in upper_q)}
                                 | {u for u in upper_q if any(_quantization_admits(q, u) for q in lower_q)})
                if not inter_q:
                    raise RouteOptionsError(
                        "empty_quantization_pool",
                        "Requested 'quantizations' conflicts with the owner's precision floor.",
                    )
                base["quantizations"] = inter_q
                provenance["quantizations"] = f"{provenance['quantizations']}+{layer_name}"
            else:
                base["quantizations"] = sorted({q.lower() for q in value})
                provenance["quantizations"] = layer_name
        elif key == "allow_fallbacks":
            if base.get("allow_fallbacks") is False and value is True:
                raise RouteOptionsError(
                    "owner_floor_holds",
                    "Cannot enable allow_fallbacks=true because a higher authority requires allow_fallbacks=false.",
                )
            if "allow_fallbacks" not in base or value is False:
                base["allow_fallbacks"] = value
                provenance["allow_fallbacks"] = layer_name
        elif key in ("require_parameters", "zdr"):
            if base.get(key) is True and value is False:
                raise RouteOptionsError(
                    "owner_floor_holds",
                    f"Cannot relax {key}=true set by a higher authority.",
                )
            if key not in base or value is True:
                base[key] = value
                provenance[key] = layer_name
        elif key == "data_collection":
            if base.get("data_collection") == "deny" and value != "deny":
                raise RouteOptionsError(
                    "owner_floor_holds",
                    "Cannot relax data_collection='deny' set by a higher authority.",
                )
            if "data_collection" not in base or value == "deny":
                base["data_collection"] = value
                provenance["data_collection"] = layer_name
        elif key == "max_price":
            cur = dict(base.get("max_price") or {})
            for comp, cap in value.items():
                if comp in cur and float(cap) > float(cur[comp]):
                    raise RouteOptionsError(
                        "owner_floor_holds",
                        f"Cannot raise max_price.{comp} ({cap}) above higher-authority ceiling ({cur[comp]}).",
                    )
                cur[comp] = min(float(cur[comp]), float(cap)) if comp in cur else float(cap)
            base["max_price"] = cur
            provenance["max_price"] = f"{provenance['max_price']}+{layer_name}" if "max_price" in provenance else layer_name
        elif key in _RANKING_KEYS:
            if upper_ranking:
                if base.get(key) != value:
                    raise RouteOptionsError(
                        "owner_floor_holds",
                        f"Cannot override higher-authority ranking ({', '.join(sorted(upper_ranking))}) with '{key}'.",
                    )
                continue
            base[key] = copy.deepcopy(value)
            provenance[key] = layer_name
        else:
            if key not in base:
                base[key] = copy.deepcopy(value)
                provenance[key] = layer_name


def compose_openrouter_routing(
    *,
    model: str,
    host_pins: Optional[Mapping[str, Any]] = None,
    owner_floor: Optional[Mapping[str, Any]] = None,
    owner_words_options: Optional[Mapping[str, Any]] = None,
    standing_options: Optional[Mapping[str, Any]] = None,
    work_options: Optional[Mapping[str, Any]] = None,
    cyber_pro: bool = False,
    catalog: Any = None,
    processing_mode: str = "",
    names: Optional[Mapping[str, Any]] = None,
) -> ComposedRouting:
    """Compose all OpenRouter provider-routing authorities into one canonical dict.

    ``catalog`` admits or refuses the composed pool and relates selector names; ``names`` (endpoint rows) only
    relates them: a display name and an endpoint tag of one provider meet as that tag, and nothing is refused.

    Authority order:
    - Outside Cyber Pro: ``host_pins > owner_floor (Settings) > owner_words > mind``
      (within mind authority, ``work_options`` replaces ``standing_options`` wholesale).
    - Inside Cyber Pro (BIBLE P0/P1): ``host_pins > owner_words > mind`` over inherited
      ``owner_floor`` defaults (Settings floor is not an internal veto).
    - ``host_pins`` (sealed-reasoning ``allow_fallbacks=False``, ``anthropic/*``
      ``require_parameters=True``) are inviolable runtime protocol clamps applied after
      layer composition so they always outrank every layer without discarding unrelated
      ``only``/``ignore``/``order`` rules on Round 2+ turns.
    - Fork 4A: outside Cyber Pro, ``:floor`` / ``:nitro`` on ``model`` holds sort intent
      (refuses conflicting ``order``/``sort`` while allowing ``ignore``/``only``).
    """
    from ouroboros.llm_pricing import openrouter_pool_sort

    base: Dict[str, Any] = {}
    provenance: Dict[str, str] = {}
    pool_sort = openrouter_pool_sort(model)
    selector_rows = names if isinstance(names, Mapping) else catalog if isinstance(catalog, Mapping) else None

    if owner_floor:
        src_label = "owner_settings_default" if cyber_pro else "owner_settings"
        for k, v in copy.deepcopy(dict(owner_floor)).items():
            base[k] = v
            provenance[k] = src_label

    def _pop_conflicting_cyber_pro_defaults(layer: Mapping[str, Any]) -> None:
        """In Cyber Pro, drop Settings defaults on the axes this layer overrides (ranking / pool / exact key)
        while preserving unrelated privacy/price defaults (data_collection, zdr, max_price)."""
        touches_rank = any(rk in layer for rk in _RANKING_KEYS)
        touches_pool = any(pk in layer for pk in _POOL_AXIS_KEYS)
        for k in [k for k, src in provenance.items() if src == "owner_settings_default"]:
            if k in layer or (touches_rank and k in _RANKING_KEYS) or (touches_pool and k in _POOL_AXIS_KEYS):
                base.pop(k, None)
                provenance.pop(k, None)

    if owner_words_options:
        validated_owner = validate_openrouter_route_options(owner_words_options)
        if pool_sort and not cyber_pro and any(k in validated_owner for k in ("order", "sort")):
            raise RouteOptionsError(
                "owner_suffix_holds",
                f"Model suffix ':{pool_sort}' carries explicit sort intent on this route outside Cyber Pro; "
                f"conflicting 'order'/'sort' is refused without removing ':{pool_sort}' (non-conflicting "
                f"'ignore'/'only' remain allowed).",
            )
        if cyber_pro:
            _pop_conflicting_cyber_pro_defaults(validated_owner)
        _apply_lower_layer(
            base, provenance, validated_owner,
            layer_name="owner_words",
            strict_monotonic=not cyber_pro,
            catalog=selector_rows,
        )

    # Within mind authority, work_options replaces standing_options wholesale (even when work_options == {}).
    mind_raw: Optional[Mapping[str, Any]] = None
    mind_layer_name = ""
    if work_options is not None:
        mind_raw = work_options
        mind_layer_name = "mind_work"
    elif standing_options:
        mind_raw = standing_options
        mind_layer_name = "mind_standing"

    if mind_raw:
        validated_mind = validate_openrouter_route_options(mind_raw)
        if pool_sort and not cyber_pro and any(k in validated_mind for k in ("order", "sort")):
            raise RouteOptionsError(
                "owner_suffix_holds",
                f"Model suffix ':{pool_sort}' carries explicit owner sort intent outside Cyber Pro; "
                f"conflicting 'order'/'sort' is refused (non-conflicting 'ignore'/'only' remain allowed, "
                f"or present inspect_route facts to ask your human to remove ':{pool_sort}').",
            )
        if cyber_pro:
            _pop_conflicting_cyber_pro_defaults(validated_mind)
        _apply_lower_layer(
            base, provenance, validated_mind,
            layer_name=mind_layer_name,
            strict_monotonic=True,
            catalog=selector_rows,
        )

    # Apply inviolable host protocol pins last: they always win per key (even in Cyber Pro over
    # owner_words) without raising RouteOptionsError and wiping unrelated pool filters on Round 2+.
    if host_pins:
        for k, v in copy.deepcopy(dict(host_pins)).items():
            # A layer that asked the same value keeps its name beside the pin: a reroute that drops the
            # protocol pin may relax only what the pin alone held (``llm_fallback``, #4951).
            held = provenance.get(k) if k in base and base[k] == v else ""
            base[k] = v
            provenance[k] = f"{held}+host_pin" if held else "host_pin"

    # Check final combined ranking contradiction & empty-pool conflict.
    if "order" in base and any(k in base for k in ("sort", "preferred_min_throughput", "preferred_max_latency")):
        raise RouteOptionsError(
            "contradictory_ranking_options",
            "Composed routing combines 'order' with 'sort' or 'preferred_*'; adjust options to keep one ranking axis.",
        )
    if "only" in base and "ignore" in base:
        surviving = [sel for sel in base["only"] if not any(selector_contains(ign, sel) for ign in base["ignore"])]
        if not surviving:
            raise RouteOptionsError(
                "empty_provider_pool",
                "Composed 'only' and 'ignore' rules leave zero eligible endpoints.",
            )

    admitted = admitted_endpoints(catalog, base, processing_mode=processing_mode, model=model) if catalog else None
    if admitted is not None and not admitted and base:
        # Distinguish tier-floor exclusion (K8a) from an unconditionally empty provider pool.
        if processing_mode and not cyber_pro and mind_raw:
            tier_agnostic = admitted_endpoints(catalog, base, processing_mode="", model=model)
            if tier_agnostic:
                raise RouteOptionsError(
                    "processing_tier_floor_holds",
                    f"Requested provider pool admits no endpoint eligible for processing tier '{processing_mode}'.",
                )
        raise RouteOptionsError(
            "empty_provider_pool",
            "No catalog endpoints satisfy the composed OpenRouter routing options.",
        )

    # Enforce owner processing-tier floor when catalog service_tier metadata is complete (K8a):
    # under Flex/economy with real Flex endpoints, refuse a mind pool that excludes every Flex endpoint.
    if admitted and processing_mode and not cyber_pro and mind_raw:
        from ouroboros.pricing import _POOL_MODES, processing_pool

        mode = _POOL_MODES.get(str(processing_mode).strip().lower())
        if mode == "economy" and isinstance(catalog, Mapping):
            flex_tags = {
                tag for tag, row in catalog.items()
                if (getattr(row, "source", {}) or {}).get("processing") == "economy"
            }
            if flex_tags and not any(tag in flex_tags for tag in admitted):
                raise RouteOptionsError(
                    "processing_tier_floor_holds",
                    f"Requested provider pool admits no endpoint eligible for processing tier '{processing_mode}'.",
                )
        elif mode and isinstance(catalog, Mapping):
            allowed_ids = {id(r) for r in processing_pool(catalog, mode, pinned=False)}
            if allowed_ids and not any(id(row) in allowed_ids for row in admitted.values()):
                raise RouteOptionsError(
                    "processing_tier_floor_holds",
                    f"Requested provider pool admits no endpoint eligible for processing tier '{processing_mode}'.",
                )

    return ComposedRouting(provider=canonicalize_provider_routing(base), provenance=provenance)


def _composable_owner_words(compose: Callable[..., ComposedRouting], words: Optional[Mapping[str, Any]]
                            ) -> Tuple[Optional[Dict[str, Any]], List[str], Optional[RouteOptionsError]]:
    """Owner words as far as they compose under host pins and Settings, one constraint at a time (#4951).

    Each ``max_price`` component and each ``ignore`` selector stands on its own, any other key whole: in the words'
    order, one stays unless a higher layer, or a constraint already kept, contradicts it. Returns the words kept,
    the constraints set aside (``max_price.prompt``, ``ignore:baidu``, ``only``) and why the whole words did not
    compose (``None`` when they did)."""
    try:
        compose(owner_words_options=words)
        return (dict(words) if words else None), [], None
    except RouteOptionsError as exc:
        cause = exc
    kept: Dict[str, Any] = {}
    dropped: List[str] = []

    def keep(name: str, trial: Dict[str, Any]) -> None:
        nonlocal kept
        try:
            compose(owner_words_options=trial)
        except RouteOptionsError:
            dropped.append(name)
        else:
            kept = trial

    for key, value in dict(words or {}).items():
        if key == "max_price" and isinstance(value, Mapping):
            for part, cap in value.items():
                keep(f"max_price.{part}", {**kept, key: {**kept.get(key, {}), part: cap}})
        elif key == "ignore" and isinstance(value, list):
            for selector in value:
                keep(f"ignore:{selector}", {**kept, key: [*kept.get(key, []), selector]})
        else:
            keep(key, {**kept, key: value})
    return kept or None, dropped, cause


def _note_drops(provenance: Dict[str, str], drops: Sequence[Tuple[str, Optional[RouteOptionsError]]],
                words: Optional[Mapping[str, Any]], cut: Sequence[str]) -> None:
    """Name what one send set aside and why: ``_dropped_layer`` (a mind layer before owner words, joined by ``+``),
    ``_drop_code``/``_drop_message`` (their causes in that order) and, when owner words kept other constraints,
    ``_dropped_keys`` (those they lost)."""
    drops = [(label, cause) for label, cause in drops if cause is not None]
    if not drops:
        return
    provenance["_dropped_layer"] = "+".join(label for label, _ in drops)
    provenance["_drop_code"] = "+".join(cause.code for _, cause in drops)
    provenance["_drop_message"] = " | ".join(cause.message for _, cause in drops)
    if words and cut:
        provenance["_dropped_keys"] = ",".join(cut)


def compose_openrouter_routing_for_dispatch(
    *,
    route_model: str,
    route_key: str,
    host_pins: Mapping[str, Any],
    owner_floor: Mapping[str, Any],
    owner_words_options: Optional[Mapping[str, Any]],
    standing_options: Optional[Mapping[str, Any]],
    work_options: Optional[Mapping[str, Any]],
    cyber_pro: bool,
    processing_mode: str = "",
    request_input: Optional[Callable[[], int]] = None,
    reply_tokens: int = 0,
    request_parameters: frozenset = frozenset(),
    reply_for: Optional[Callable[[Mapping[str, Any], int, Callable[..., int]], int]] = None,
    catalog: Any = None,
) -> ComposedRouting:
    """Compose OpenRouter routing at send time with layer-wise degradation (work -> standing -> owner_words).

    Never fails open by discarding a higher authority's binding restriction when a lower layer conflicts: owner words
    that conflict lose only the constraints a higher layer contradicts (``_composable_owner_words``, ``_dropped_keys``),
    and a mind layer compatible with what stays still composes under them. Selector names meet through the cached
    endpoint catalogue (``names``), which never refuses a pool at the send. A send's own request
    (``request_input``, its input counted as its reply allowance counts it; its sent ``request_parameters`` and reply
    allowance) also drops a mind layer whose pool that catalogue proves to serve it worse than the pool without that
    layer (``openrouter_serving_fit.serving_shortfall``): the mind's serving choice never makes a send fail, shrink
    its intact input, lose a field the owner's route takes or the reply that route offers it. Owner layers never yield
    to that. Each drop names its own cause (``_drop_code``).
    """
    import functools
    import logging

    from ouroboros.openrouter_serving_fit import send_window_check
    from ouroboros.pricing import PartialEndpointCatalog, _read_endpoint_catalog

    if catalog is None:  # no dispatch tariff already in hand: cache only
        catalog = _read_endpoint_catalog(route_model, allow_live_fetch=False)
    compose = functools.partial(
        compose_openrouter_routing, model=route_model, host_pins=host_pins, owner_floor=owner_floor,
        cyber_pro=cyber_pro, processing_mode=processing_mode,
        names=catalog.rows if isinstance(catalog, PartialEndpointCatalog) else catalog)
    words, cut, words_cause = _composable_owner_words(compose, owner_words_options)
    if words_cause is not None:
        logging.getLogger(__name__).warning(
            "Owner words for %s lose %s under higher layers (%s: %s)",
            route_key, ", ".join(cut) or "nothing", words_cause.code, words_cause.message)
    window = send_window_check(catalog, route_model, request_input, reply_tokens, processing_mode,
                               request_parameters, reply_for)
    cause: Optional[RouteOptionsError] = None  # why the candidate before this one was passed over
    for dropped_label, st, wk in (("none", standing_options, work_options), ("work", standing_options, None),
                                  ("standing", None, None)):
        try:
            composed = compose(owner_words_options=words, standing_options=st, work_options=wk)
        except RouteOptionsError as exc:
            if cause is None:
                logging.getLogger(__name__).warning(
                    "OpenRouter serving preference for %s did not compose cleanly (%s: %s); degrading lowest conflicting layer",
                    route_key, exc.code, exc.message,
                )
            cause = exc
            continue
        if window is not None and (wk if wk is not None else st):  # the mind's layer in this candidate, if any
            try:  # the same send without the mind's layers
                owner = compose(owner_words_options=words).provider
            except RouteOptionsError:  # Cyber Pro Settings that contradict themselves without the mind's override
                owner = None
            code, message = window(composed.provider, owner) if owner is not None else ("", "")
            if code:
                logging.getLogger(__name__).info("OpenRouter serving preference for %s yields for this send (%s: %s)",
                                                 route_key, code, message)
                cause = RouteOptionsError(code, message)
                continue
        prov = dict(composed.provenance)
        _note_drops(prov, [(dropped_label, cause if dropped_label != "none" else None), ("owner_words", words_cause)],
                    words, cut)
        return ComposedRouting(provider=composed.provider, provenance=prov)

    # Settings that contradict themselves go out as written, the pins over them, and every lower layer is set aside.
    fallback, fallback_prov = copy.deepcopy(dict(owner_floor)), {key: "owner_settings" for key in owner_floor}
    for key, value in copy.deepcopy(dict(host_pins)).items():
        held = "owner_settings+" if key in fallback and fallback[key] == value else ""
        fallback[key], fallback_prov[key] = value, f"{held}host_pin"
    mind = standing_options is not None or work_options is not None
    _note_drops(fallback_prov, [("standing", cause if mind else None), ("owner_words", words_cause)], words, cut)
    return ComposedRouting(provider=fallback, provenance=fallback_prov)
