"""Unified cross-lane route observer (``inspect_route`` tool and ``GET /api/route-observation``).

Combines for ANY route (OpenRouter, direct API, Claudexor subscriptions, local):
1. Resolved binding & active controls (owner Settings floor, standing preference,
   work-local override, per-key provenance, quantization disclosure, output limits).
2. Dated catalog claims (OpenRouter ``/endpoints`` metadata kept strictly separate
   from empirical receipts; zero OpenRouter HTTP calls on non-OpenRouter routes,
   even when ``refresh_catalog=True``).
3. Bounded empirical ``usage.sqlite`` delivery facts using the route/time index
   (per-upstream settled cost, observed all-in $/M, cache hit %, zero-cache rate,
   cache-base provenance, answer latency/TTFT percentiles, outcome counts, denominators).
   An answer's outcome is not its bill: ``accepted``/``failed``/``unresolved`` say what the
   send returned (a provider-stated failure, or a stream received whole and rejected, is
   ``failed`` and a cut wire ``unresolved``, priced or not; a price applied later proves money,
   never an answer), ``settled_calls`` whose bill settled. ``unresolved_causes`` partitions unknown outcomes.
   ``post_response_accounting_failed_calls`` includes known replies whose accounting also failed. Both are
   counted in total and by upstream.
4. Deterministic conditional cold/warm counterfactual arithmetic via ``pricing.py``
   (facts only — zero host-side scoring, ranking, or auto-routing).
5. Full compatibility with configured subagents (delegates to ``inspect_subagent``,
   preserving passive Claudexor quota/computer facts and fail-closed
   ``remote_engine_unobserved`` / ``placement_unreadable`` isolation).
"""

from __future__ import annotations

import contextlib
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


def _response_outcome(provider, row, recorded):
    """Project the reported result; the bill cannot close a gap in its evidence."""
    status = row.get("failure_status")
    if row.get("physical_failure") and (row.get("failure_stage") == "response_body_error" or type(status) is int
            or row.get("failure_rejected") or row.get("failure_exception") == "RejectedProviderStream"):
        return "failed_calls", status, row.get("failure_words") or row.get("failure_exception")
    if provider == "claudexor":
        response = row.get("model_outcome")
        if response == "accepted":
            return "accepted_calls", None, ""
        if response == "failed":
            return "failed_calls", row.get("model_status"), row.get("model_cause") or "model_operation_failed"
    accepted = provider != "claudexor" and recorded and not row.get("physical_failure")
    return ("accepted_calls" if accepted else "unresolved_calls"), None, ""


def _unresolved_cause(row):
    """Report only closed causes. A network event may precede a good answer, an incomplete stream can be malformed,
    and a task's eventual end explains neither. Only the raised error and its explicit transport cause count. httpx's
    ``RemoteProtocolError`` and urllib3's ``ProtocolError`` also name a malformed status line or framing: without a
    typed loss beside them they stay unknown."""
    from ouroboros.usage_ledger import WAIT_INTERRUPTION_CAUSES

    if row["accounting_failed"]:
        return "post_response_accounting_failed"
    if row["interruption_cause"] in WAIT_INTERRUPTION_CAUSES:
        return row["interruption_cause"]
    if row["failure_stage"] == "raised_exception":
        if row["failure_exception"] == "CancelledError":
            return "cancelled"
        errors = row["failure_exception"], row["transport_cause"]
        if any(name in ("ReadTimeout", "WriteTimeout", "ReadTimeoutError", "APITimeoutError") for name in errors):
            return "host_timeout"
        if any(name in ("ReadError", "WriteError", "RemoteDisconnected", "ConnectionResetError",
                        "ConnectionAbortedError", "BrokenPipeError") for name in errors):
            return "connection_lost"
    return "unknown"


def _empirical_route_stats(
    drive_root: pathlib.Path,
    *,
    provider: str,
    model_candidates: Tuple[str, ...],
    period: str,
    connection: str = "",
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Bounded indexed read of settled/failed attempts for one route over ``period``."""
    from ouroboros import usage_store
    from ouroboros.usage_ledger import UsageLockUnavailable, WAIT_INTERRUPTION_CAUSES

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
                    "json_extract(extra, '$.connection') AS attempt_connection, "
                    "json_extract(extra, '$.response_provider') AS response_provider, "
                    "json_extract(extra, '$.duration_ms') AS duration_ms, "
                    "json_extract(extra, '$.ttft_ms') AS ttft_ms, "
                    "json_extract(extra, '$.physical_context.prefix') AS prefix, "
                    "json_extract(extra, '$.cache_write_tokens_invalid') AS cache_write_tokens_invalid, "
                    "json_type(extra, '$.physical_failure') IS NOT NULL AS physical_failure, "
                    "json_extract(extra, '$.physical_failure.stage') AS failure_stage, "
                    "json_extract(extra, '$.physical_failure.provider_status_code') AS failure_status, "
                    "json_extract(extra, '$.physical_failure.stream_rejected') AS failure_rejected, "
                    "json_extract(extra, '$.physical_failure.exception_type') AS failure_exception, "
                    "json_extract(extra, '$.physical_failure.transport_cause_type') AS transport_cause, "
                    "json_extract(extra, '$.interruption_cause') AS interruption_cause, "
                    # Administrative closure moves the original host reason. Never project its text.
                    "CASE WHEN state='unresolved' OR settle_reason IN ('abandoned','late_receipt') THEN "
                    "COALESCE(json_extract(extra, '$.unresolved_reason'), json_extract(extra, '$.reason')) "
                    "GLOB 'post_response_accounting_failed:?*' END AS accounting_failed, "
                    "json_extract(extra, '$.physical_failure.words') AS failure_words, "
                    "json_extract(extra, '$.model_response.outcome') AS model_outcome, "
                    "json_extract(extra, '$.model_response.status') AS model_status, "
                    "json_extract(extra, '$.model_response.cause') AS model_cause, "
                    "json_type(extra, '$.provider_price_receipt') IS NOT NULL AS price_receipt, "
                    "json_extract(extra, '$.provider_price_receipt.prior.state') AS prior_state, "
                    "json_extract(extra, '$.provider_price_receipt.prior.settle_reason') AS prior_settle_reason "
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
    outcomes = {"accepted_calls": 0, "failed_calls": 0, "unresolved_calls": 0}
    unresolved_causes = dict.fromkeys((*WAIT_INTERRUPTION_CAUSES, "connection_lost",
                                       "post_response_accounting_failed", "unknown"), 0)
    accounting_failures = 0
    priced_calls = 0
    unpriced_calls = 0
    open_calls = 0
    total_cost = 0.0
    total_prompt = 0
    priced_prompt = 0
    total_completion = 0
    cache_counted_calls = 0
    cache_counted_prompt = 0
    cache_counted_cached = 0
    zero_cache_calls = 0
    base_known = 0
    base_moved = 0
    durations: List[float] = []
    ttfts: List[float] = []
    by_upstream: Dict[str, Dict[str, Any]] = {}
    expected_conn = str(connection or "").strip()
    unattributed_legacy_calls = 0
    failure_cause_counts: Dict[Tuple[Optional[int], str], int] = {}

    for row in rows:
        state = str(row.get("state") or "")
        settle_reason = str(row.get("settle_reason") or "").strip().lower()
        if state == "released" or settle_reason == "yielded_to_owner_turn":
            continue  # pre-dispatch release, or a send cut for a turn the owner awaits (sent again): no outcome
        row_conn = str(row.get("attempt_connection") or "").strip()
        if expected_conn and row_conn and row_conn != expected_conn:
            continue
        if state in ("reserved", "dispatched"):
            # A local wait can end, or a recovered reply arrive, while its bill is still at dispatch.
            recovered = provider == "claudexor" and row["model_outcome"] in ("accepted", "failed")
            if state == "reserved" or not (recovered or row["interruption_cause"] in WAIT_INTERRUPTION_CAUSES):
                open_calls += 1
                continue
        elif state not in ("settled", "unresolved"):
            continue
        if expected_conn and not row_conn:
            unattributed_legacy_calls += 1
        total_calls += 1
        upstream = str(row.get("response_provider") or "").strip() or "(unlabelled)"
        up = by_upstream.setdefault(upstream, {
            "provider": upstream, "calls": 0, "settled_calls": 0, "accepted_calls": 0, "failed_calls": 0,
            "unresolved_calls": 0, "unresolved_causes": dict.fromkeys(unresolved_causes, 0),
            "post_response_accounting_failed_calls": 0, "priced_calls": 0,
            "cost": 0.0, "prompt_tokens": 0, "priced_prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0,
            "cache_counted_calls": 0, "cache_counted_prompt": 0, "zero_cache_calls": 0,
            "_durations": [], "_ttfts": [],
        })
        up["calls"] += 1
        # A later price settles money only; its prior names the send's own settlement, if any.
        billed = state == "settled" and settle_reason != "abandoned"
        recorded = billed and (not row.get("price_receipt") or (
            row.get("prior_state") == "settled" and str(row.get("prior_settle_reason") or "") != "abandoned"))
        outcome, status, words = _response_outcome(provider, row, recorded)
        outcomes[outcome] += 1
        up[outcome] += 1
        if row["accounting_failed"]:
            accounting_failures += 1
            up["post_response_accounting_failed_calls"] += 1
        if outcome == "unresolved_calls":
            cause = _unresolved_cause(row)
            unresolved_causes[cause] += 1
            up["unresolved_causes"][cause] += 1
        if outcome == "failed_calls":
            f_status = status if type(status) is int else None
            f_words = str(words or "").strip()[:160]
            if f_status is not None or f_words:
                ck = (f_status, f_words)
                failure_cause_counts[ck] = failure_cause_counts.get(ck, 0) + 1
        if outcome == "accepted_calls":  # A measured, usable reply can outlive a failed settlement.
            for key, samples in (("duration", durations), ("ttft", ttfts)):
                if (value := row.get(f"{key}_ms")) is not None:
                    try:
                        sample = float(value)
                    except (TypeError, ValueError):
                        continue
                    samples.append(sample)
                    up[f"_{key}s"].append(sample)
        if not billed:
            continue  # an unknown bill counts no tokens or money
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

        # Cache-base provenance: ``base_served_by`` is the upstream label of this route's previous answered
        # request, the base ``departs`` compares against. Another label here says the upstream changed between
        # the two sends; it proves neither that this call extended that prefix nor what any cache did
        # (c_tok > 0 excludes billed-empty glitches).
        if outcome == "accepted_calls" and c_tok > 0 and row.get("prefix") and upstream != "(unlabelled)":
            try:
                pf = json.loads(row["prefix"])
            except (TypeError, ValueError):
                pf = None
            if isinstance(pf, dict):
                prev_up = str(pf.get("base_served_by") or "").strip()
                if prev_up:
                    base_known += 1
                    if prev_up != upstream:
                        base_moved += 1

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
            "accepted_calls": up["accepted_calls"],
            "failed_calls": up["failed_calls"],
            "unresolved_calls": up["unresolved_calls"],
            "unresolved_causes": up["unresolved_causes"],
            "post_response_accounting_failed_calls": up["post_response_accounting_failed_calls"],
            "priced_calls": up["priced_calls"],
            "cost": round(up["cost"], 6) if up["priced_calls"] else None,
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
    upstream_list.sort(key=lambda u: (-(u["cost"] or 0.0), -u["calls"], u["provider"]))

    return {
        "available": True,
        "period": period,
        "since": since_iso,
        "rows_examined": len(rows),
        "truncated": truncated,
        "calls": total_calls,
        "settled_calls": settled_calls,
        **outcomes,
        "unresolved_causes": unresolved_causes,
        "post_response_accounting_failed_calls": accounting_failures,
        "open_calls": open_calls,
        "priced_calls": priced_calls,
        "unpriced_calls": unpriced_calls,
        "cost": round(total_cost, 6) if priced_calls else None,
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
        "cache_base_known_calls": base_known,
        "cache_base_other_upstream_calls": base_moved,
        "cache_base_other_upstream_rate": round(base_moved / base_known, 4) if base_known > 0 else None,
        "duration_ms_p50": _percentile(durations, 0.5),
        "duration_ms_p90": _percentile(durations, 0.9),
        "duration_samples": len(durations),
        "ttft_ms_p50": _percentile(ttfts, 0.5),
        "ttft_ms_p90": _percentile(ttfts, 0.9),
        "ttft_samples": len(ttfts),
        "unattributed_legacy_calls": unattributed_legacy_calls,
        "failure_causes": [
            {"status": st, "words": w, "count": cnt}
            for (st, w), cnt in sorted(failure_cause_counts.items(), key=lambda kv: (-kv[1], kv[0][0] or 0, kv[0][1]))[:10]
        ],
        "failure_causes_omitted": max(0, len(failure_cause_counts) - 10),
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
    from ouroboros.openrouter_serving_fit import ORDINARY_CHAT_PARAMETERS
    from ouroboros.pricing import PartialEndpointCatalog, pricing_at_prompt, read_openrouter_endpoint_catalog

    catalog, observed_at = read_openrouter_endpoint_catalog(
        route_model, allow_live_fetch=bool(refresh_catalog), force_refresh=bool(refresh_catalog),
    )
    partial = isinstance(catalog, PartialEndpointCatalog)
    rows = catalog.rows if partial else (catalog if isinstance(catalog, Mapping) else {})
    duplicates = list(catalog.duplicates) if partial else []
    admitted = admitted_endpoints(catalog, effective_routing, processing_mode=processing_mode, model=route_model,
                                  parameters=ORDINARY_CHAT_PARAMETERS) if not partial and rows else None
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
            "supported_parameters": src.get("supported_parameters"),  # null: unknown, never "supports all"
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
        "admission_assumptions": {
            "sent_fields": sorted(ORDINARY_CHAT_PARAMETERS),
            "note": ("admitted_now projects a send carrying only these fields: a real send's tools, response format, "
                     "temperature, input and reply size can narrow its pool, and a mind layer may yield for that "
                     "send, so no endpoint here is promised admission."),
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
    work_routes: Any = None,
    active_route: str = "",
    active_use_local: bool = False,
    tool_ctx: Any = None,
) -> Dict[str, Any]:
    """Inspect any route (active binding, subagent row, role, or explicit route string). ``work_routes`` is the
    caller's own work layer (``serving_preferences.work_route_state``), read for the inspected route only."""
    import os
    from ouroboros import route_choice
    from ouroboros.config import DATA_DIR, get_runtime_mode
    from ouroboros.llm_pricing import is_public_openrouter_route, openrouter_pool_sort
    from ouroboros.llm_routing import _resolve_or_provider, openrouter_chat_routing, resolve_target
    from ouroboros.openrouter_routing import ALLOWED_ROUTE_OPTION_KEYS, RouteOptionsError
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
    role_key = str(role or "").strip().lower()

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
                "context_window": {"inspection": "subagent", "reason": avail_reason},
                "controls": {"supported": False, "reason": avail_reason},
            }
        cfg_route = (subagent_view.get("configured") or {}).get("route") or {}
        if cfg_route.get("kind") == "api_model" and cfg_route.get("target_id"):
            resolved_route = str(cfg_route["target_id"])
            # Never bleed caller's work override onto an inspected subagent row; use the row's own if any.
            work_routes = None
        else:
            # Session/Claudexor subagent: return full inspect_subagent payload with clean controls note.
            return {
                "ok": True,
                "inspected_at": utc_now_iso(),
                "target": {"kind": "subagent", "subagent_id": subagent_id},
                **subagent_view,
                "context_window": {"inspection": "agent_session", "reason": "Session limits are separate from model calls."},
                "controls": {"supported": False, "reason": "no_serving_choice_on_lane"},
            }
    elif role:
        from ouroboros.model_slots import MODEL_ROLE_SETTINGS, parse_fallback_chain

        single_roles = tuple(k for k in MODEL_ROLE_SETTINGS if k != "fallback")
        if role_key in single_roles:
            if not resolved_route:
                resolved_route, target_use_local = route_choice.following_route(role_key)
                resolved_route = str(resolved_route or "").strip()
        elif role_key == "fallback" or role_key.startswith("fallback:"):
            idx = 0
            if ":" in role_key:
                raw_idx = role_key.split(":", 1)[1].strip()
                if not raw_idx.isdigit():
                    raise ValueError(f"Invalid fallback role '{role}'. Use 'fallback:0', 'fallback:1', ...")
                idx = int(raw_idx)
            role_key = f"fallback:{idx}"
            if not resolved_route:
                chain = parse_fallback_chain()
                if idx < 0 or idx >= len(chain):
                    raise ValueError(f"Fallback slot '{role}' is not configured ({len(chain)} fallback(s) configured).")
                resolved_route = str(chain[idx] or "").strip()
                target_use_local = route_choice.local_flag("USE_LOCAL_FALLBACK")
        else:
            valid = ", ".join((*single_roles, "fallback:0"))
            raise ValueError(f"Unknown role '{role}'. Use one of {valid}, or pass route/subagent_id.")
    elif not resolved_route:
        resolved_route = str(active_route or "").strip()
        if resolved_route:
            target_use_local = bool(active_use_local)
        else:
            # No work is running here: this is Main as Settings have it.
            role_key = "main"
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

    # The caller's work options for exactly this route, if it has any.
    work = work_routes.choice(canonical) if work_routes is not None and provider != "local" else None
    matched_work_opts: Optional[Dict[str, Any]] = work.options if work is not None else None
    matched_work_by = work.by if work is not None else "mind"

    target: Dict[str, Any] = {}
    resolve_error = ""
    if provider != "local":
        try:
            target = resolve_target(resolved_route)
        except Exception as exc:
            resolve_error = f"{type(exc).__name__}: {exc}"

    is_public_or = provider == "openrouter" and is_public_openrouter_route(resolved_route)
    cyber_pro = mode_has_unrestricted_agency(get_runtime_mode())
    standing_entry = None
    if provider == "openrouter":
        with contextlib.suppress(RouteOptionsError):  # not read: the provenance below says so, and that nothing is sent
            standing_entry = get_serving_preference(canonical, drive_root=root)
    standing_yielding = False
    if provider == "openrouter" and standing_entry:
        from ouroboros.route_health import connection_revision_key, live_connection_revision_key
        from ouroboros.serving_preferences import is_standing_refused

        conn_rev = (
            connection_revision_key(
                resolved_route, dispatch_account=str(target.get("dispatch_account") or ""),
                connection_document=str(target.get("connection_document") or ""), use_local=False)
            if target else live_connection_revision_key(resolved_route, use_local=False)
        )
        standing_yielding = is_standing_refused(standing_entry, conn_rev, route_key=canonical) is not None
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

    from ouroboros.provider_connections import PROVIDER_KINDS
    from ouroboros.route_health import active_connection_refusal, connection_display_for_route

    effective_connection = parsed.connection or ("default" if provider in PROVIDER_KINDS else "")
    conn_display = connection_display_for_route(resolved_route, use_local=(provider == "local"))
    refusal_episode = (
        active_connection_refusal(root, provider, parsed.connection)
        if provider in PROVIDER_KINDS else None
    )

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
        connection=effective_connection,
    )

    catalog_view: Dict[str, Any]
    if is_public_or:
        from ouroboros.model_slots import resolve_processing_preference

        proc_mode = (subagent_view["configured"]["processing_on_route"] if subagent_view is not None else
                     resolve_processing_preference(role_key, model=resolved_route, use_local=False))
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
            "effective_connection": effective_connection,
            **({"connection_display": conn_display} if conn_display else {}),
            **({"refusal_episode": refusal_episode} if refusal_episode else {}),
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
                **({"standing_yielding": True} if standing_yielding else {}),
                "work_override": dict(matched_work_opts) if matched_work_opts is not None else None,
                **({"work_override_by": matched_work_by} if matched_work_opts is not None else {}),
                **({"work_override_basis": work.basis} if work is not None and work.basis else {}),
                "effective_routing": effective_routing,
                "provenance": provenance,
            } if provider == "openrouter" else {}),
        },
        "catalog_claims": catalog_view,
        "empirical": empirical,
    }
    if request_kind == "text":
        from ouroboros.route_window import inspect_window

        try:
            result["context_window"] = inspect_window(
                resolved_route, provider, target, ctx=tool_ctx, role=role_key,
                named=bool(str(route or "").strip()), subagent=subagent_view)
        except (OSError, ValueError, TypeError, AttributeError, KeyError, OverflowError):
            # An unreadable observation cannot hide the independent route history or leak record contents.
            result["context_window"] = {"reason": "Saved window evidence unavailable"}
    if subagent_view is not None:
        for key in ("request_kind", "configured", "start", "measurements", "availability", "execution_guaranteed", "engine", "computer"):
            if key in subagent_view:
                result[key] = subagent_view[key]
    if provider == "claudexor":
        try:
            from ouroboros.gateways.claudexor_routing import read_routing_observations
            if parsed.connection:
                from ouroboros import remote_engines
                gw = remote_engines.gateway(parsed.connection, new_work=False, timeout_sec=3.0, attach=False)
            else:
                from ouroboros.llm_claudexor import metadata_gateway
                gw = metadata_gateway("", timeout_sec=3.0)
            try:
                obs = read_routing_observations(gw)
                if obs is not None:
                    result["claudexor_observations"] = obs
            finally:
                gw.close()
        except Exception:
            result["claudexor_observations"] = {"failed_at": utc_now_iso()}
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
        from ouroboros.serving_preferences import work_route_state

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
            work_routes=work_route_state(ctx),
            active_route=active_route,
            active_use_local=active_local,
            tool_ctx=ctx,
        )
        result = ToolResult(status="ok", code="OK", text=json.dumps(body, ensure_ascii=False))
    except (ValueError, SubagentSelectionError) as exc:
        result = ToolResult(status="error", code="TOOL_ARG_ERROR", text=str(exc))
    return _publish_tool_result(ctx, result)
