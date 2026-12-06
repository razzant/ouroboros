"""Unified cross-lane route observer (``inspect_route`` tool and ``GET /api/route-observation``).

Combines for ANY route (OpenRouter, direct API, Claudexor subscriptions, local):
1. Resolved binding & active controls (owner Settings floor, standing preference,
   work-local override, per-key provenance, quantization disclosure, output limits).
2. Dated catalog claims (OpenRouter ``/endpoints`` metadata kept strictly separate
   from empirical receipts; zero OpenRouter HTTP calls on non-OpenRouter routes,
   even when ``refresh_catalog=True``).
3. Bounded empirical ``usage.sqlite`` delivery facts using the route/time index
   (per-upstream settled cost, observed all-in $/M, cache hit %, zero-cache rate,
   adjacent upstream switches, latency/TTFT percentiles, error counts, denominators).
4. Deterministic conditional cold/warm counterfactual arithmetic via ``pricing.py``
   (facts only — zero host-side scoring, ranking, or auto-routing).
5. Full compatibility with configured subagents (delegates to ``inspect_subagent``,
   preserving passive Claudexor quota/computer facts and fail-closed
   ``remote_engine_unobserved`` / ``placement_unreadable`` isolation).
"""

from __future__ import annotations

import datetime as _dt
import json
import pathlib
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ouroboros.provider_models import parse_model_route
from ouroboros.utils import utc_now_iso

PERIODS = {"24h": 24 * 3600, "7d": 7 * 24 * 3600, "30d": 30 * 24 * 3600}

_MAX_EMPIRICAL_ROWS = 5_000


def _percentile(values: List[float], pct: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * pct))))
    return round(ordered[idx], 1)


def _empirical_route_stats(
    drive_root: pathlib.Path,
    *,
    provider: str,
    model_candidates: Tuple[str, ...],
    period: str,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Bounded indexed read of settled/failed attempts for one route over ``period``."""
    from ouroboros import usage_store
    from ouroboros.usage_ledger import UsageLockUnavailable

    until = time.time() if now is None else float(now)
    since = until - PERIODS[period]
    since_iso = _dt.datetime.fromtimestamp(since, _dt.timezone.utc).isoformat()

    rows: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    truncated = False
    try:
        with usage_store.read(drive_root, allow_stale=True) as txn:
            for model_key in dict.fromkeys(m for m in model_candidates if m):
                limit = _MAX_EMPIRICAL_ROWS + 1
                fetched = txn.conn.execute(
                    "SELECT attempt_id, state, settle_reason, ts_reserved, ts_dispatched, "
                    "cost_usd, prompt_tokens, completion_tokens, cached_tokens, cache_write_tokens, "
                    "json_extract(extra, '$.response_provider') AS response_provider, "
                    "json_extract(extra, '$.duration_ms') AS duration_ms, "
                    "json_extract(extra, '$.ttft_ms') AS ttft_ms, "
                    "json_extract(extra, '$.physical_context.prefix') AS prefix, "
                    "json_extract(extra, '$.cache_write_tokens_invalid') AS cache_write_tokens_invalid "
                    "FROM attempts "
                    "WHERE provider=? AND model=? AND COALESCE(kind, 'attempt')='attempt' "
                    "AND julianday(ts_reserved)>=julianday(?) "
                    "ORDER BY julianday(ts_reserved) DESC, attempt_id DESC LIMIT ?",
                    (provider, model_key, since_iso, limit),
                ).fetchall()
                if len(fetched) >= limit:
                    truncated = True
                    fetched = fetched[: _MAX_EMPIRICAL_ROWS]
                for r in fetched:
                    item = dict(r)
                    aid = str(item.get("attempt_id") or "")
                    if aid and aid in seen_ids:
                        continue
                    if aid:
                        seen_ids.add(aid)
                    rows.append(item)
    except (UsageLockUnavailable, Exception) as exc:
        return {
            "available": False, "period": period, "since": since_iso,
            "error": f"ledger_unavailable: {type(exc).__name__}",
        }

    # Global chronological sort descending before capping when multiple legacy keys contributed.
    rows.sort(key=lambda r: (str(r.get("ts_reserved") or ""), str(r.get("attempt_id") or "")), reverse=True)
    if len(rows) > _MAX_EMPIRICAL_ROWS:
        truncated = True
        rows = rows[:_MAX_EMPIRICAL_ROWS]

    total_calls = 0
    settled_calls = 0
    priced_calls = 0
    unpriced_calls = 0
    errored_calls = 0
    open_calls = 0
    total_cost = 0.0
    total_prompt = 0
    priced_prompt = 0
    total_completion = 0
    cache_counted_calls = 0
    cache_counted_prompt = 0
    cache_counted_cached = 0
    zero_cache_calls = 0
    adjacent_pairs = 0
    adjacent_switches = 0
    durations: List[float] = []
    ttfts: List[float] = []
    by_upstream: Dict[str, Dict[str, Any]] = {}

    for row in rows:
        state = str(row.get("state") or "")
        settle_reason = str(row.get("settle_reason") or "").strip().lower()
        if state == "released":
            continue  # pre-dispatch release: never reached an upstream
        if state in ("reserved", "dispatched"):
            open_calls += 1
            continue  # still in flight: neither settled nor errored
        is_abandoned_settled = state == "settled" and settle_reason == "abandoned"
        if state not in ("settled", "unresolved"):
            continue
        total_calls += 1
        upstream = str(row.get("response_provider") or "").strip() or "(unlabelled)"
        up = by_upstream.setdefault(upstream, {
            "provider": upstream, "calls": 0, "settled_calls": 0, "priced_calls": 0, "errored_calls": 0,
            "cost": 0.0, "prompt_tokens": 0, "priced_prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0,
            "cache_counted_calls": 0, "cache_counted_prompt": 0, "zero_cache_calls": 0,
            "_durations": [], "_ttfts": [],
        })
        up["calls"] += 1
        if state != "settled" or is_abandoned_settled:
            errored_calls += 1
            up["errored_calls"] += 1
            continue
        settled_calls += 1
        up["settled_calls"] += 1

        p_tok = max(0, int(row.get("prompt_tokens") or 0))
        c_tok = max(0, int(row.get("completion_tokens") or 0))
        total_prompt += p_tok
        total_completion += c_tok
        up["prompt_tokens"] += p_tok
        up["completion_tokens"] += c_tok

        raw_cost = row.get("cost_usd")
        if raw_cost is not None:
            try:
                c = float(raw_cost)
                total_cost += c
                priced_calls += 1
                priced_prompt += p_tok
                up["cost"] += c
                up["priced_calls"] += 1
                up["priced_prompt_tokens"] += p_tok
            except (TypeError, ValueError):
                unpriced_calls += 1
        else:
            unpriced_calls += 1

        if p_tok > 0 and row.get("cached_tokens") is not None and not row.get("cache_write_tokens_invalid"):
            cached_n = max(0, int(row["cached_tokens"]))
            cache_counted_calls += 1
            cache_counted_prompt += p_tok
            cache_counted_cached += cached_n
            up["cache_counted_calls"] += 1
            up["cache_counted_prompt"] += p_tok
            up["cached_tokens"] += cached_n
            if cached_n == 0:
                zero_cache_calls += 1
                up["zero_cache_calls"] += 1

        if row.get("duration_ms") is not None:
            try:
                d_ms = float(row["duration_ms"])
                durations.append(d_ms)
                up["_durations"].append(d_ms)
            except (TypeError, ValueError):
                pass
        if row.get("ttft_ms") is not None:
            try:
                t_ms = float(row["ttft_ms"])
                ttfts.append(t_ms)
                up["_ttfts"].append(t_ms)
            except (TypeError, ValueError):
                pass

        # Adjacent upstream switches across accepted settled turns (c_tok > 0 excludes billed-empty glitches).
        if c_tok > 0 and row.get("prefix") and upstream != "(unlabelled)":
            try:
                pf = json.loads(row["prefix"])
            except (TypeError, ValueError):
                pf = None
            if isinstance(pf, dict):
                prev_up = str(pf.get("base_served_by") or "").strip()
                if prev_up:
                    adjacent_pairs += 1
                    if prev_up != upstream:
                        adjacent_switches += 1

    upstream_list: List[Dict[str, Any]] = []
    for up in by_upstream.values():
        d_list = up.pop("_durations")
        t_list = up.pop("_ttfts")
        eff_per_m = (round(up["cost"] / up["priced_prompt_tokens"] * 1_000_000, 4)
                     if up["priced_calls"] and up["priced_prompt_tokens"] > 0 else None)
        hit_rate = (round(up["cached_tokens"] / up["cache_counted_prompt"], 4)
                    if up["cache_counted_prompt"] > 0 else None)
        zero_rate = (round(up["zero_cache_calls"] / up["cache_counted_calls"], 4)
                     if up["cache_counted_calls"] > 0 else None)
        upstream_list.append({
            "provider": up["provider"],
            "calls": up["calls"],
            "settled_calls": up["settled_calls"],
            "priced_calls": up["priced_calls"],
            "errored_calls": up["errored_calls"],
            "cost_usd": round(up["cost"], 6) if up["priced_calls"] else None,
            "prompt_tokens": up["prompt_tokens"],
            "priced_prompt_tokens": up["priced_prompt_tokens"],
            "completion_tokens": up["completion_tokens"],
            "effective_usd_per_m_prompt": eff_per_m,
            "cache_hit_rate": hit_rate,
            "cache_counted_calls": up["cache_counted_calls"],
            "zero_cache_rate": zero_rate,
            "duration_ms_p50": _percentile(d_list, 0.5),
            "duration_ms_p90": _percentile(d_list, 0.9),
            "duration_samples": len(d_list),
            "ttft_ms_p50": _percentile(t_list, 0.5),
            "ttft_ms_p90": _percentile(t_list, 0.9),
            "ttft_samples": len(t_list),
        })
    upstream_list.sort(key=lambda u: (-(u["cost_usd"] or 0.0), -u["calls"], u["provider"]))

    return {
        "available": True,
        "period": period,
        "since": since_iso,
        "rows_examined": len(rows),
        "truncated": truncated,
        "calls": total_calls,
        "settled_calls": settled_calls,
        "open_calls": open_calls,
        "priced_calls": priced_calls,
        "unpriced_calls": unpriced_calls,
        "errored_calls": errored_calls,
        "cost_usd": round(total_cost, 6) if priced_calls else None,
        "prompt_tokens": total_prompt,
        "priced_prompt_tokens": priced_prompt,
        "completion_tokens": total_completion,
        "effective_usd_per_m_prompt": (round(total_cost / priced_prompt * 1_000_000, 4)
                                       if priced_calls and priced_prompt > 0 else None),
        "cache_hit_rate": (round(cache_counted_cached / cache_counted_prompt, 4)
                           if cache_counted_prompt > 0 else None),
        "cache_counted_calls": cache_counted_calls,
        "zero_cache_rate": (round(zero_cache_calls / cache_counted_calls, 4)
                            if cache_counted_calls > 0 else None),
        "adjacent_upstream_pairs": adjacent_pairs,
        "adjacent_upstream_switches": adjacent_switches,
        "upstream_switch_rate": round(adjacent_switches / adjacent_pairs, 4) if adjacent_pairs > 0 else None,
        "duration_ms_p50": _percentile(durations, 0.5),
        "duration_ms_p90": _percentile(durations, 0.9),
        "duration_samples": len(durations),
        "ttft_ms_p50": _percentile(ttfts, 0.5),
        "ttft_ms_p90": _percentile(ttfts, 0.9),
        "ttft_samples": len(ttfts),
        "by_upstream": upstream_list if any(u["provider"] != "(unlabelled)" for u in upstream_list) else [],
    }


def _openrouter_catalog_view(
    route_model: str,
    effective_routing: Mapping[str, Any],
    *,
    refresh_catalog: bool,
    sample_prompt_tokens: int,
    sample_output_tokens: int,
    sample_cache_hit_rate: float,
    processing_mode: str = "",
) -> Dict[str, Any]:
    """Advertised OpenRouter endpoint facts + conditional cold/warm cost arithmetic (never a host rank)."""
    from ouroboros.openrouter_routing import admitted_endpoints, catalog_quantization_summary
    from ouroboros.pricing import PartialEndpointCatalog, pricing_at_prompt, read_openrouter_endpoint_catalog

    catalog, observed_at = read_openrouter_endpoint_catalog(
        route_model, allow_live_fetch=bool(refresh_catalog), force_refresh=bool(refresh_catalog),
    )
    partial = isinstance(catalog, PartialEndpointCatalog)
    rows = catalog.rows if partial else (catalog if isinstance(catalog, Mapping) else {})
    duplicates = list(catalog.duplicates) if partial else []
    admitted = admitted_endpoints(catalog, effective_routing, processing_mode=processing_mode, model=route_model) if not partial and rows else None
    admitted_tags = set(admitted.keys()) if isinstance(admitted, Mapping) else None

    endpoints_out: List[Dict[str, Any]] = []
    for tag, schedule in rows.items():
        src = getattr(schedule, "source", {}) or {}
        rates = pricing_at_prompt(schedule, sample_prompt_tokens)
        in_r = rates[0] if len(rates) >= 1 else None
        cache_r = rates[1] if len(rates) >= 2 else None
        write_r = rates[2] if len(rates) >= 3 else None
        out_r = rates[3] if len(rates) >= 4 else None

        cold_usd = None
        warm_usd = None
        if in_r is not None and out_r is not None and not src.get("unpriced"):
            cold_usd = round((sample_prompt_tokens * float(in_r) + sample_output_tokens * float(out_r)) / 1_000_000, 6)
            if cache_r is not None:
                cached_part = sample_prompt_tokens * sample_cache_hit_rate
                uncached_part = sample_prompt_tokens - cached_part
                warm_usd = round(
                    (uncached_part * float(in_r) + cached_part * float(cache_r) + sample_output_tokens * float(out_r))
                    / 1_000_000,
                    6,
                )

        endpoints_out.append({
            "tag": tag,
            "provider_name": src.get("provider_name"),
            "status": src.get("status"),
            "quantization": src.get("quantization") or "unknown",
            "supports_implicit_caching": src.get("supports_implicit_caching"),
            "service_tier": src.get("service_tier"),
            "processing": src.get("processing"),
            "context_length": src.get("context_length"),
            "max_prompt_tokens": src.get("max_prompt_tokens"),
            "max_completion_tokens": src.get("max_completion_tokens"),
            "uptime_last_5m": src.get("uptime_last_5m"),
            "uptime_last_30m": src.get("uptime_last_30m"),
            "uptime_last_1d": src.get("uptime_last_1d"),
            "latency_last_30m": src.get("latency_last_30m"),
            "throughput_last_30m": src.get("throughput_last_30m"),
            "is_zdr": src.get("is_zdr"),
            "admitted_now": (tag in admitted_tags) if admitted_tags is not None else None,
            "rates_usd_per_m": {
                "prompt": in_r,
                "cache_read": cache_r,
                "cache_write": write_r,
                "output": out_r,
            },
            "conditional_cost_usd": {
                "cold_round": cold_usd,
                "warm_round": warm_usd,
            },
        })
    endpoints_out.sort(key=lambda e: (e["admitted_now"] is False, str(e["tag"])))

    return {
        "available": bool(rows or duplicates),
        "complete": (not partial) and bool(rows),
        "observed_at": observed_at,
        "quantization_summary": catalog_quantization_summary(catalog, admitted),
        "conditional_assumptions": {
            "prompt_tokens": sample_prompt_tokens,
            "output_tokens": sample_output_tokens,
            "cache_hit_rate": sample_cache_hit_rate,
            "note": "Deterministic catalog arithmetic only (advertised rates != observed billing).",
        },
        "endpoints": endpoints_out,
        **({"ambiguous_duplicates": duplicates} if duplicates else {}),
    }


def inspect_route(
    *,
    route: str = "",
    subagent_id: str = "",
    role: str = "",
    period: str = "24h",
    request_kind: str = "text",
    refresh_catalog: bool = False,
    sample_prompt_tokens: int = 200_000,
    sample_output_tokens: int = 4_000,
    sample_cache_hit_rate: float = 0.9,
    drive_root: Any = None,
    work_route_options: Optional[Mapping[str, Any]] = None,
    work_route_options_route: str = "",
    work_route_options_by: str = "mind",
    active_route: str = "",
    active_use_local: bool = False,
) -> Dict[str, Any]:
    """Inspect any route (active binding, subagent row, role, or explicit route string)."""
    import os
    from ouroboros import route_choice
    from ouroboros.config import DATA_DIR, get_runtime_mode
    from ouroboros.llm_pricing import is_public_openrouter_route, openrouter_pool_sort
    from ouroboros.llm_routing import _resolve_or_provider, openrouter_chat_routing, resolve_target
    from ouroboros.openrouter_routing import ALLOWED_ROUTE_OPTION_KEYS
    from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency
    from ouroboros.serving_preferences import canonical_route_key, get_serving_preference

    if period not in PERIODS:
        raise ValueError(f"period must be one of {sorted(PERIODS)}")
    if request_kind not in ("text", "image"):
        raise ValueError("request_kind must be 'text' or 'image'")
    sample_prompt_tokens = max(1, int(sample_prompt_tokens))
    sample_output_tokens = max(0, int(sample_output_tokens))
    sample_cache_hit_rate = max(0.0, min(1.0, float(sample_cache_hit_rate)))

    env_dir = str(os.environ.get("OUROBOROS_DATA_DIR") or "").strip()
    root = pathlib.Path(drive_root) if drive_root else pathlib.Path(env_dir or DATA_DIR)
    subagent_view: Optional[Dict[str, Any]] = None
    resolved_route = str(route or "").strip()
    target_use_local = False

    if subagent_id:
        from ouroboros.subagent_inspection import inspect_subagent

        subagent_view = inspect_subagent(subagent_id, request_kind=request_kind, drive_root=root)
        # Preserve fail-closed remote-engine isolation: never mix local ledger onto remote server engines!
        avail_reason = (subagent_view.get("availability") or {}).get("reason")
        if avail_reason in ("remote_engine_unobserved", "placement_unreadable"):
            return {
                "ok": True,
                "inspected_at": utc_now_iso(),
                "target": {"kind": "subagent", "subagent_id": subagent_id},
                **subagent_view,
                "controls": {"supported": False, "reason": avail_reason},
            }
        cfg_route = (subagent_view.get("configured") or {}).get("route") or {}
        if cfg_route.get("kind") == "api_model" and cfg_route.get("target_id"):
            resolved_route = str(cfg_route["target_id"])
            # Never bleed caller's work override onto an inspected subagent row; use the row's own if any.
            work_route_options = None
            work_route_options_route = ""
            work_route_options_by = "mind"
        else:
            # Session/Claudexor subagent: return full inspect_subagent payload with clean controls note.
            return {
                "ok": True,
                "inspected_at": utc_now_iso(),
                "target": {"kind": "subagent", "subagent_id": subagent_id},
                **subagent_view,
                "controls": {"supported": False, "reason": "no_serving_choice_on_lane"},
            }
    elif role and not resolved_route:
        role_key = str(role).strip().lower()
        if role_key not in ("main", "light", "consciousness"):
            raise ValueError(f"Unknown role '{role}'. Use 'main', 'light', 'consciousness', or pass route/subagent_id.")
        resolved_route, target_use_local = route_choice.following_route(role_key)
        resolved_route = str(resolved_route or "").strip()
    elif not resolved_route:
        resolved_route = str(active_route or "").strip()
        if resolved_route:
            target_use_local = bool(active_use_local)
        else:
            resolved_route, target_use_local = route_choice.following_route("main")
            resolved_route = str(resolved_route or "").strip()

    if not resolved_route:
        raise ValueError("No route specified and no active model is configured.")

    if resolved_route.lower().startswith("local::"):
        target_use_local = True
        resolved_route = resolved_route.split("::", 1)[1].strip() or resolved_route
    elif resolved_route.endswith(" (local)") and "::" not in resolved_route:
        target_use_local = True
        resolved_route = resolved_route.removesuffix(" (local)").strip()

    parsed = parse_model_route(resolved_route, use_local=target_use_local)
    provider = "local" if (target_use_local or parsed.local or parsed.kind == "local") else (parsed.kind or "openrouter")
    canonical = f"local::{parsed.model}" if provider == "local" else canonical_route_key(resolved_route)

    # Apply work_route_options ONLY when unbound or explicitly bound to this exact canonical route.
    matched_work_opts: Optional[Dict[str, Any]] = None
    matched_work_by = "mind"
    if work_route_options is not None:
        if not work_route_options_route or canonical_route_key(work_route_options_route) == canonical:
            matched_work_opts = dict(work_route_options)
            matched_work_by = str(work_route_options_by or "mind").strip() or "mind"

    target: Dict[str, Any] = {}
    resolve_error = ""
    if provider != "local":
        try:
            target = resolve_target(resolved_route)
        except Exception as exc:
            resolve_error = f"{type(exc).__name__}: {exc}"

    is_public_or = provider == "openrouter" and is_public_openrouter_route(resolved_route)
    cyber_pro = mode_has_unrestricted_agency(get_runtime_mode())
    standing_entry = get_serving_preference(canonical, drive_root=root) if provider == "openrouter" else None
    owner_floor = _resolve_or_provider(target.get("provider_routing")) if provider == "openrouter" else {}
    effective_routing: Dict[str, Any] = {}
    provenance: Dict[str, str] = {}
    if provider == "openrouter" and target:
        target_copy = dict(target)
        if matched_work_opts is not None:
            target_copy["work_route_options"] = dict(matched_work_opts)
            target_copy["work_route_options_by"] = matched_work_by
        effective_routing = openrouter_chat_routing(target_copy, [], drive_root=root)
        provenance = dict(target_copy.get("_routing_provenance") or {})

    # Build exact model keys for indexed usage.sqlite lookup.
    # For named connections (@conn), NEVER query bare resolved_model (that belongs to the default connection).
    usage_model = str(target.get("usage_model") or "")
    resolved_model = str(target.get("resolved_model") or parsed.model or resolved_route)
    if parsed.connection:
        conn_key = usage_model or f"{provider}@{parsed.connection}::{resolved_model}"
        model_candidates: Tuple[str, ...] = (conn_key,)
    else:
        model_candidates = tuple(dict.fromkeys(m for m in (usage_model, resolved_model, resolved_route) if m))
    empirical = _empirical_route_stats(
        root, provider=provider, model_candidates=model_candidates, period=period,
    )

    catalog_view: Dict[str, Any]
    if is_public_or:
        from ouroboros.model_slots import resolve_processing_preference

        proc_mode = str(resolve_processing_preference(str(role or "").strip().lower()) or "").strip()
        catalog_view = _openrouter_catalog_view(
            resolved_route,
            effective_routing,
            refresh_catalog=bool(refresh_catalog),
            sample_prompt_tokens=sample_prompt_tokens,
            sample_output_tokens=sample_output_tokens,
            sample_cache_hit_rate=sample_cache_hit_rate,
            processing_mode=proc_mode,
        )
    else:
        # Zero OpenRouter network requests on direct API, Claudexor, or local routes — even if refresh_catalog=True.
        catalog_view = {
            "available": False,
            "reason": "no_endpoint_catalog_on_lane",
            "refresh_ignored": bool(refresh_catalog),
        }

    result: Dict[str, Any] = {
        "ok": True,
        "inspected_at": utc_now_iso(),
        "target": {
            "route": canonical,
            "requested": resolved_route,
            "provider": provider,
            "connection": parsed.connection or "",
            "model": resolved_model,
            **({"pool_sort_suffix": openrouter_pool_sort(resolved_route)} if openrouter_pool_sort(resolved_route) else {}),
            **({"resolve_error": resolve_error} if resolve_error else {}),
        },
        "controls": {
            "supported": provider == "openrouter",
            "reason": None if provider == "openrouter" else "no_serving_choice_on_lane",
            "runtime_mode": get_runtime_mode(),
            "cyber_pro": cyber_pro,
            **({
                "allowed_keys": sorted(ALLOWED_ROUTE_OPTION_KEYS),
                "owner_settings_floor": owner_floor,
                "standing_preference": standing_entry,
                "work_override": dict(matched_work_opts) if matched_work_opts is not None else None,
                **({"work_override_by": matched_work_by} if matched_work_opts is not None else {}),
                "effective_routing": effective_routing,
                "provenance": provenance,
            } if provider == "openrouter" else {}),
        },
        "catalog_claims": catalog_view,
        "empirical": empirical,
    }
    if subagent_view is not None:
        for key in ("request_kind", "configured", "start", "measurements", "availability", "execution_guaranteed", "engine", "computer"):
            if key in subagent_view:
                result[key] = subagent_view[key]
    return result


def inspect_route_tool(
    ctx,
    route: str = "",
    subagent_id: str = "",
    role: str = "",
    period: str = "24h",
    request_kind: str = "text",
    refresh_catalog: bool = False,
    sample_prompt_tokens: int = 200_000,
    sample_output_tokens: int = 4_000,
    sample_cache_hit_rate: float = 0.9,
) -> str:
    """Tool handler for ``inspect_route`` (scoped to caller's authorized drive root)."""
    from ouroboros.subagent_runtime import SubagentSelectionError
    from ouroboros.tools.tool_result import ToolResult, _publish_tool_result

    try:
        drive_root = getattr(ctx, "budget_drive_root", None) or ctx.drive_root
        active_route = str(getattr(ctx, "active_model_override", None) or getattr(ctx, "active_model", "") or "")
        active_local = bool(getattr(ctx, "active_use_local_override", None)
                            if getattr(ctx, "active_use_local_override", None) is not None
                            else getattr(ctx, "active_use_local", False))
        work_opts = getattr(ctx, "active_route_options", None)
        work_route = str(getattr(ctx, "active_route_options_route", "") or "") if work_opts is not None else ""
        work_by = str(getattr(ctx, "active_route_options_by", "mind") or "mind") if work_opts is not None else "mind"
        if work_opts is None:
            sub_cfg = (getattr(ctx, "task_metadata", None) or {}).get("configured_subagent")
            if isinstance(sub_cfg, dict) and isinstance(sub_cfg.get("route_options"), dict):
                work_opts = sub_cfg["route_options"]
                work_route = str(sub_cfg.get("route_options_route") or "")
        body = inspect_route(
            route=route,
            subagent_id=subagent_id,
            role=role,
            period=period,
            request_kind=request_kind,
            refresh_catalog=refresh_catalog,
            sample_prompt_tokens=sample_prompt_tokens,
            sample_output_tokens=sample_output_tokens,
            sample_cache_hit_rate=sample_cache_hit_rate,
            drive_root=drive_root,
            work_route_options=work_opts,
            work_route_options_route=work_route,
            work_route_options_by=work_by,
            active_route=active_route,
            active_use_local=active_local,
        )
        result = ToolResult(status="ok", code="OK", text=json.dumps(body, ensure_ascii=False))
    except (ValueError, SubagentSelectionError) as exc:
        result = ToolResult(status="error", code="TOOL_ARG_ERROR", text=str(exc))
    return _publish_tool_result(ctx, result)
