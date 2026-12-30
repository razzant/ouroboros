"""Read-only Costs views over the physical-attempt ledger, in short indexed reads for writer latency.

Rolling periods group calls by reservation time, token class and what each cache write followed
(ARCHITECTURE §6). Passive tariff ratios allocate a call's recorded price, never reprice it. If no tariff
or the row's text counts cannot account for the bill (including media), the spend stays unshared beside
its tokens. Consciousness reads the 24-hour cache-write facts (``consciousness_view.cache_writes_text``).

The room view projects dated spend by UTC calendar day from the same ledger and current root-to-room
bindings. Undated history stays in all-time totals. Sum observed money before formatting, preserve the
basis even at zero, and report count or attribution gaps rather than inventing prices or rooms.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import pathlib
import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Tuple

PERIODS = {"24h": 24 * 3600, "7d": 7 * 24 * 3600, "30d": 30 * 24 * 3600}
_CHUNK_ROWS = 20_000  # one short read per chunk of the ledger's tail
_BUSY_TRIES = 8  # a display read gives way to the ledger's writers after its short wait; a chunk asks again this often
_DAY_PAGE = 512  # short indexed address pages; only selected spend inputs leave the ledger
_CLASSES = ("cache_write", "cache_read", "output", "uncached_input")


def _tokens_by_class(row: Dict[str, Any]) -> Dict[str, int]:
    """A model's summed tokens by class; uncached input only from calls that reported both cache counts."""
    return {"cache_write": max(0, int(row.get("cache_write_tokens") or 0)), "cache_read": max(0, int(row.get("cached_tokens") or 0)),
            "output": max(0, int(row.get("completion_tokens") or 0)), "uncached_input": max(0, int(row.get("uncached_tokens") or 0))}


def _call_tokens(row: Dict[str, Any]) -> Dict[str, int]:
    """One shared call's tokens by class (a shared call reported all four counts): the tokens its shared dollars are of."""
    prompt, read, write = (max(0, int(row.get(key) or 0)) for key in ("prompt_tokens", "cached_tokens", "cache_write_tokens"))
    return {"cache_write": write, "cache_read": read, "output": max(0, int(row.get("completion_tokens") or 0)),
            "uncached_input": max(0, prompt - read - write)}


def _epoch(stamp: Any) -> Optional[float]:
    try:  # a "Z" stamp (an imported row) reads on Python 3.10 too; a stamp without a zone is UTC
        moment = _dt.datetime.fromisoformat(str(stamp).replace("Z", "+00:00")) if stamp else None
    except ValueError:
        return None
    return None if moment is None else (moment if moment.tzinfo else moment.replace(tzinfo=_dt.timezone.utc)).timestamp()


def _shares(row: Dict[str, Any], tariff: Optional[tuple]) -> Optional[Dict[str, float]]:
    """Each class's share of one call's recorded cost; None when the tariff or the call's counts cannot say, as
    when the row retains usage outside its text counts (``retained_usage``): the bill is not theirs alone."""
    from ouroboros.manual_pricing import ManualTariff
    from ouroboros.pricing import cost_class_weights

    if isinstance(tariff, ManualTariff):  # one flat write rate: no stated lifetime ('', 'default') changes it
        row = {**row, "prompt_cache_ttl": "5m"}
    weights = None if row.get("retained_usage") else cost_class_weights(tariff, row)
    total = sum(weights.values()) if weights else 0.0
    return {name: weight / total for name, weight in weights.items()} if 0 < total < math.inf else None


def _write_price_in_reads(tariff: Optional[tuple], ttl: str) -> Optional[float]:
    """How many read tokens one written token costs at this lifetime at the model's BASE price, both from the same
    catalogue: a prompt-length tier is a property of one call, not of a model. None for an unnamed lifetime."""
    if not tariff or len(tariff) != 4 or not tariff[1] or ttl not in ("5m", "1h"):
        return None
    write = getattr(tariff, "cache_write_1h", None) if ttl == "1h" else tariff[2]
    if write is None:
        return None
    ratio = float(write) / float(tariff[1])
    if not math.isfinite(ratio):
        return None  # two valid rates too far apart to state as one number
    return ratio if ratio < 0.1 else round(ratio, 1)  # keep a small positive write price distinct from zero


def _read(data_dir: pathlib.Path, take: Any) -> Any:
    """One short display read of the ledger; a writer in the way is waited out a bounded number of times."""
    from ouroboros import usage_store
    from ouroboros.usage_ledger import UsageLockUnavailable

    for attempt in range(_BUSY_TRIES):
        try:
            with usage_store.read(data_dir, allow_stale=True) as txn:
                return take(txn)
        except UsageLockUnavailable:
            if attempt == _BUSY_TRIES - 1:
                raise


def cost_period(data_dir: pathlib.Path, period: str, *, now: Optional[float] = None) -> Dict[str, Any]:
    """The period's models (cost, calls, tokens and money by class) and its cache writes by what they followed."""
    from ouroboros.manual_pricing import pinned
    from ouroboros.openrouter_attribution import is_public_openrouter_api
    from ouroboros.pricing import CATALOG_PROVIDERS, display_tariffs, write_lifetimes
    from ouroboros.provider_models import normalize_model_identity
    from ouroboros.transcript_prefix import prefix_class

    until = time.time() if now is None else float(now)
    since = until - PERIODS[period]
    since_iso = _dt.datetime.fromtimestamp(since, _dt.timezone.utc).isoformat()
    first, end = _read(data_dir, lambda txn: txn.period_bounds(since))
    catalogs: Dict[str, Tuple[Dict[str, tuple], str]] = {}
    models: Dict[str, Dict[str, Any]] = {}
    causes: Dict[Tuple[str, str], Dict[str, Any]] = {}
    uncached_causes: Dict[Tuple[str, str], Dict[str, Any]] = {}
    credit_counts: Dict[Tuple[str, str, str], int] = defaultdict(int)

    def tariff(row: Dict[str, Any]) -> Optional[tuple]:
        if row["manual_tariff"] is not None:
            # The tariff this very call pinned, never today's table, unless its settlement's verdict found that the
            # call's text counts cannot carry its bill (``_usage_settlement._manual_price``).
            return None if row["tariff_unpriced"] else pinned(row["manual_tariff"])
        if row["provider_reported_cost_only"]:
            return None  # the recorded total is real; public ratios cannot divide it
        model = row["model"]
        route = str(row["provider"] or "").strip().lower()
        if route not in CATALOG_PROVIDERS:
            return None  # no recorded catalog provider; a model spelling cannot divide its recorded total
        if route == "cloudru":
            try:
                rates = json.loads(row["cloudru_tariff"]) if not row["tariff_unpriced"] else None
            except (TypeError, ValueError):
                return None
            return tuple(rates) if isinstance(rates, list) and len(rates) == 4 and all(
                rate is None or type(rate) in (int, float) and 0 <= rate < math.inf for rate in rates) else None
        if route == "openrouter":
            if row["receipt_endpoint"] and not is_public_openrouter_api(row["receipt_endpoint"]):
                return None  # an older relocated send has no reported-only flag, only the endpoint it went to
            # The no-fetch model catalogue has base ratios only. A processing receipt can also stand alone.
            if row["service_tier"] not in (None, "", "default", "standard") or not row["base_router_processing"]:
                return None
        if route not in catalogs:
            catalogs[route] = display_tariffs(route)  # read once per route of a period
        return catalogs[route][0].get(normalize_model_identity(model)) or None

    def entry(model: str) -> Dict[str, Any]:
        return models.setdefault(model or "unattributed", {
            "calls": 0, "cost": 0.0, "priced_rows": 0, "open_rows": 0, "unpriced_rows": 0, "unshared_cost": 0.0,
            "uncounted_calls": 0, "uncounted_input_tokens": 0, "unshared_calls": 0,
            "tokens": dict.fromkeys(_CLASSES, 0), "tokens_shared": dict.fromkeys(_CLASSES, 0),
            "by_class": dict.fromkeys(_CLASSES, 0.0), "_written": {}, "_upstreams": {}})

    for start in range(first, end, _CHUNK_ROWS):
        stop = min(end, start + _CHUNK_ROWS)
        # One short read of the chunk (its models and its calls agree); the tariffs are read after it, outside it.
        groups, calls = _read(data_dir, lambda txn: (txn.period_models(start, stop, since_iso),
                                                   txn.period_settled_calls(start, stop, since_iso, credit_since=since)))
        for row in groups:
            model = entry(row["model"])
            model["calls"] += int(row["calls"] or 0)
            model["cost"] += float(row["usd"] or 0.0)
            model["open_rows"] += int(row["open_rows"] or 0)
            model["unpriced_rows"] += int(row["unpriced_rows"] or 0)
            model["priced_rows"] += int(row["priced_rows"] or 0)
            model["uncounted_calls"] += int(row["uncounted_calls"] or 0)
            model["uncounted_input_tokens"] += int(row["uncounted_input_tokens"] or 0)
            for name, count in _tokens_by_class(row).items():
                model["tokens"][name] += count
        for row in calls:
            if row["credit_evidence"] and (stamp := _epoch(row["credit_stamp"])) is not None and since <= stamp < until:
                for item in _credit_admissions(row):
                    credit_counts[item["harnessId"], item["profileId"], item["payerId"]] += 1
            if not row["cost_call"]:
                continue
            if row["write_split"] is not None:
                try:
                    split = json.loads(row["write_split"])
                except (TypeError, ValueError):
                    split = None
                row["cache_write_tokens_by_ttl"] = split if isinstance(split, dict) else {"unknown": None}
            route_tariff = tariff(row)
            shares = _shares(row, route_tariff) if row.get("usd") is not None else None
            model = entry(row["model"])
            if shares is not None:
                for name, share in shares.items():
                    model["by_class"][name] += float(row["usd"]) * share
                for name, count in _call_tokens(row).items():  # beside the shared dollars, the tokens they are of
                    model["tokens_shared"][name] += count
            elif row.get("usd") is not None:
                model["unshared_calls"] += 1
                model["unshared_cost"] += float(row["usd"])

            # Per-upstream aggregation (recorded response_provider: exact settled cost & tokens, never fake ratios).
            upstream = str(row.get("response_provider") or "").strip()
            if upstream:
                up = model["_upstreams"].setdefault(upstream, {
                    "provider": upstream, "calls": 0, "priced_calls": 0, "cost": 0.0,
                    "prompt_tokens": 0, "priced_prompt_tokens": 0, "cached_tokens": 0,
                    "completion_tokens": 0, "cache_counted_prompt": 0,
                })
                up["calls"] += 1
                p_tok = max(0, int(row.get("prompt_tokens") or 0))
                if row.get("usd") is not None:
                    up["priced_calls"] += 1
                    up["cost"] += float(row["usd"])
                    up["priced_prompt_tokens"] += p_tok
                up["prompt_tokens"] += p_tok
                up["completion_tokens"] += max(0, int(row.get("completion_tokens") or 0))
                if row.get("cached_tokens") is not None:
                    up["cached_tokens"] += max(0, int(row["cached_tokens"]))
                    up["cache_counted_prompt"] += p_tok

            try:
                fact = json.loads(row["prefix"]) if row.get("prefix") else None
            except (TypeError, ValueError):
                fact = None
            cause_name, cause_detail = prefix_class(
                fact, row["prompt_cache_ttl"], _epoch(row.get("ts_dispatched")), served_by=upstream or None,
            )

            # Uncached input by what preceded it, on remote routes (Fork 5A): the same disjoint split as the
            # model's own ``uncached_input`` (``usage_store.period_models``), so only a call that reported both
            # its cache reads and its cache writes is counted. An absent write count is unknown, never zero.
            if (str(row.get("provider") or "").strip().lower() != "local"
                    and row.get("cached_tokens") is not None and row.get("cache_write_tokens") is not None
                    and not row.get("cache_write_tokens_invalid")):
                prompt_n = max(0, int(row.get("prompt_tokens") or 0))
                cached_n = max(0, int(row["cached_tokens"]))
                written_n = max(0, int(row["cache_write_tokens"]))
                uncached_n = max(0, prompt_n - cached_n - written_n)
                if uncached_n > 0:
                    uc = uncached_causes.setdefault((cause_name, cause_detail), {
                        "class": cause_name, "detail": cause_detail, "calls": 0,
                        "uncached_tokens": 0, "prompt_tokens": 0, "cost": 0.0, "priced_calls": 0,
                    })
                    uc["calls"] += 1
                    uc["uncached_tokens"] += uncached_n
                    uc["prompt_tokens"] += prompt_n
                    if row.get("usd") is not None:
                        uc["priced_calls"] += 1
                        uc["cost"] += float(row["usd"])

            written = int(row.get("cache_write_tokens") or 0)
            if written <= 0 or row.get("cache_write_tokens_invalid"):
                continue
            lifetimes = write_lifetimes(row, written)
            for ttl, count in zip(("5m", "1h"), lifetimes or ()):  # by the lifetimes the call was written at
                if count:
                    ratio = _write_price_in_reads(route_tariff, ttl)
                    observed = model["_written"].setdefault(ttl, [0, ratio])
                    observed[0] += count
                    if observed[1] != ratio:  # one model name can have writes on differently priced routes
                        observed[1] = None
            cause = causes.setdefault((cause_name, cause_detail), {"class": cause_name, "detail": cause_detail, "calls": 0, "write_tokens": 0,
                                                                   "write_cost": 0.0, "unshared_calls": 0, "shared_write_tokens": 0})
            cause["calls"] += 1
            cause["write_tokens"] += written
            if shares is None:
                cause["unshared_calls"] += 1
            else:
                cause["write_cost"] += float(row["usd"]) * shares["cache_write"]
                cause["shared_write_tokens"] += written
    rows: List[Dict[str, Any]] = []
    for name, model in models.items():
        if not (model["calls"] or model["open_rows"]):
            continue  # every reservation of the model was released before it was sent: no call started
        written = model.pop("_written")
        raw_upstreams = model.pop("_upstreams")
        lifetime = min(written, key=lambda ttl: (-written[ttl][0], ttl), default="")
        ratio = written[lifetime][1] if lifetime else None
        model.update(write_price_in_reads=ratio, write_price_lifetime=lifetime)
        if not model["priced_rows"]:
            model["cost"] = None  # no call of the model has a recorded price: unknown, never $0
        if not any(model["by_class"].values()):
            model["by_class"] = None
        # Emit by_upstream only when a model has multiple distinct upstream providers (zero clutter on single-endpoint routes).
        if len(raw_upstreams) > 1:
            up_rows = []
            for up in raw_upstreams.values():
                up_cost = round(up["cost"], 6) if up["priced_calls"] else None
                eff_per_m = (round(up["cost"] / up["priced_prompt_tokens"] * 1_000_000, 4)
                             if up["priced_calls"] and up["priced_prompt_tokens"] > 0 else None)
                hit_rate = (round(up["cached_tokens"] / up["cache_counted_prompt"], 4)
                            if up["cache_counted_prompt"] > 0 else None)
                up_rows.append({
                    "provider": up["provider"], "calls": up["calls"], "cost": up_cost,
                    "prompt_tokens": up["prompt_tokens"], "cached_tokens": up["cached_tokens"],
                    "completion_tokens": up["completion_tokens"], "effective_usd_per_m": eff_per_m,
                    "cache_hit_rate": hit_rate,
                })
            up_rows.sort(key=lambda u: (-(u["cost"] or 0.0), -u["calls"], u["provider"]))
            model["by_upstream"] = up_rows
        rows.append({"model": name, **model})
    rows.sort(key=lambda row: (-(row["cost"] or 0.0), -sum(row["tokens"].values()), row["model"]))  # unpriced by their tokens
    writes = sorted(causes.values(), key=lambda cause: (-cause["write_cost"], -cause["write_tokens"], cause["class"], cause["detail"]))
    uncached = sorted(
        ({**u, "cost": round(u["cost"], 6) if u["priced_calls"] else None} for u in uncached_causes.values()),
        key=lambda u: (-u["uncached_tokens"], -(u["cost"] or 0.0), u["class"], u["detail"]),
    )
    return {"available": True, "period": period, "since": since_iso,
            "until": _dt.datetime.fromtimestamp(until, _dt.timezone.utc).isoformat(),
            "account_credits": [{"harness": h, "profile": p, "payer": payer, "admissions": count}
                                for (h, p, payer), count in sorted(credit_counts.items(), key=lambda item: (-item[1], item[0]))],
            # The date of the recorded catalogue when it, not this process's own tariffs, priced the shares.
            "tariff_observed_at": min((seen for _rows, seen in catalogs.values() if seen), default=""),
            "models": rows, "cache_writes": writes, "uncached_input": uncached}


def _credit_admissions(row: dict) -> Iterator[dict]:
    """No monetary columns qualify an admission or identify the account that was charged."""
    from ouroboros.credit_admission_evidence import FIELD, OPERATION, of_attempt_execution, raw_fields

    try:
        kept = json.loads(row["credit_evidence"])
    except (ValueError, TypeError):
        return  # A malformed optional fact must not take Costs down.
    if row["kind"] == "subscription_session":
        yield from of_attempt_execution(kept)
    elif isinstance(op := row["credit_operation_id"], str):
        yield from raw_fields({FIELD: kept, OPERATION: op}, op).get(FIELD, ())


def _dated_cost_pages(data_dir: pathlib.Path, since: float, until: float,
                      room_matches: dict[str, bool]) -> Iterator[dict[str, tuple[str, str]]]:
    """Yield starts in the window; one-shot rows have only their recording instant.

    Skip already-resolved exclusions before parsing dates; unknown roots still qualify by date first.
    A late settlement can move an already-seen address forward in the index; the consumer folds it once.
    """
    highest, categories = _read(data_dir, lambda txn: txn.daily_cost_bounds())
    for category in categories:
        after = (since, 0)
        while True:
            page = _read(data_dir, lambda txn: txn.daily_cost_addresses(category, highest, after, _DAY_PAGE))
            if not page:
                break
            after = (page[-1][0], page[-1][1])
            dated = {}
            for recorded, _, attempt, root, kind, reserved, dispatched in page:
                root = root or ""
                if room_matches.get(root) is False:
                    continue
                start = _epoch(reserved) if not kind or kind == "attempt" else recorded
                if start is None:
                    start = _epoch(dispatched)
                if start is not None and since <= start < until:
                    day = _dt.datetime.fromtimestamp(start, _dt.timezone.utc).date().isoformat()
                    dated[attempt] = (root, day)
            if dated:
                yield dated
            if len(page) < _DAY_PAGE:
                break


def _cost_room(rooms, root: str) -> int:
    """Project binding outranks the admitted chat. A missing root or chat is never Main."""
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID

    project_chat = rooms(root, history=False)
    return project_chat or (WEB_UI_CHAT_ID if rooms.lineage(root).get("chat_id") == WEB_UI_CHAT_ID else 0)


class ProjectDaysRoomUnavailable(RuntimeError):
    """Cannot read the authority that assigns ledger rows to rooms, not a ledger failure."""


@contextmanager
def _room_source():
    from ouroboros.project_admission import ProjectAdmissionError
    from ouroboros.store import StoreError

    try:
        yield
    except (ProjectAdmissionError, StoreError, OSError, ValueError) as exc:
        raise ProjectDaysRoomUnavailable from exc


def _render_day_totals(bucket, prices: set[str]) -> dict:
    from ouroboros._usage_money import CASH_KEYS

    # Unlike the compatibility totals, the daily view must preserve sub-microdollar amounts. ``open_rows`` are the
    # calls with no recorded outcome (reserved, dispatched). ``unresolved_rows`` ended unreconciled: an answer may have
    # arrived (``usage_accounting._account_response``) or its fate is unknown. A settled estimate is neither, although
    # it keeps ``accounting_open_rows`` open: no call joins it, and nothing promises it an exact price later.
    return {**{key: float(value) if prices else None for key, value in zip(CASH_KEYS[:3], bucket.cash)},
            "price_basis": "mixed" if len(prices) > 1 else next(iter(prices), "unknown"),
            "unknown_unmetered": bucket.unknown, "non_final_rows": bucket.non_final,
            "accounting_open_rows": bucket.accounting_open, "physical_calls": bucket.physical,
            "subscription_sessions": bucket.sessions,
            "open_rows": bucket.counts.get("reserved", 0) + bucket.counts.get("dispatched", 0),
            "unresolved_rows": bucket.counts.get("unresolved", 0)}


def _project_day_totals(data_dir: pathlib.Path, rooms, target: int, since: float, until: float) -> tuple[list, dict]:
    from ouroboros._usage_money import amount, cash_is_confirmed
    from ouroboros._usage_rows import Bucket, spend_delta
    from ouroboros.usage_store import decode_daily_cost_rows

    totals = defaultdict(Bucket)
    priced = defaultdict(set)
    roots = {"": not target}
    seen: set[str] = set()  # only selected attempts, not every attempt in the date window
    for page in _dated_cost_pages(data_dir, since, until, roots):
        unseen = {root for root, _ in page.values()} - roots.keys()
        if unseen:
            with _room_source():
                if not rooms.warm(unseen):
                    raise ProjectDaysRoomUnavailable("Task room lineage is unavailable")
                roots.update((root, _cost_room(rooms, root) == target) for root in unseen)
        matches = {attempt: day for attempt, (root, day) in page.items() if roots[root] and attempt not in seen}
        if not matches:
            continue
        captured = _read(data_dir, lambda txn: txn.daily_cost_rows(tuple(matches)))
        for row in decode_daily_cost_rows(captured):
            attempt = row["attempt_id"]
            seen.add(attempt)
            delta = spend_delta(row)
            if not (delta.physical or delta.sessions or delta.non_final):
                continue  # an unsent, released reservation is no spend and no usage
            day = matches[attempt]
            if row.get("state") == "settled" and amount(row.get("cost_usd")) is not None:
                priced[day].add("confirmed" if cash_is_confirmed(row) else "estimated")
            totals[day].add(delta)
    rows = []
    total, prices = Bucket(), set()
    for day, bucket in sorted(totals.items(), reverse=True):
        rows.append({"day": day, **_render_day_totals(bucket, priced[day])})
        total.add(bucket)
        prices.update(priced[day])
    return rows, _render_day_totals(total, prices)


def project_days(data_dir: pathlib.Path, selector: str, days: str, *, now: Optional[float] = None) -> dict:
    """One room's dated ledger contributions, by UTC calendar day. No history replay or persisted rollup.

    Ownership means the physical attempt's root and its current durable room binding; converting
    a root carries its history. The rest (including places) is not assigned to Main or a Project.
    """
    from ouroboros import usage_store
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.projects_registry import RoomResolver, list_reserved_projects

    failure = {"available": False, "selector": selector}
    if days not in ("7", "30"):
        return {**failure, "error_code": "unknown_days"}
    with _room_source():
        projects = {row["id"]: row for row in list_reserved_projects(data_dir, strict=True)}
    pid = selector.removeprefix("project:") if selector.startswith("project:") else ""
    if selector not in ("main", "unassigned") and pid not in projects:
        return {**failure, "error_code": "unknown_selector"}
    target = WEB_UI_CHAT_ID if selector == "main" else projects[pid]["chat_id"] if pid else 0
    end = _dt.datetime.fromtimestamp(time.time() if now is None else now, _dt.timezone.utc)
    start = end.replace(hour=0, minute=0, second=0, microsecond=0) - _dt.timedelta(days=int(days) - 1)
    with _room_source():
        rooms = RoomResolver(data_dir, strict=True, reserved=projects)
    rows, total = _project_day_totals(data_dir, rooms, target, start.timestamp(), end.timestamp())
    return {"available": True, "selector": selector, "days": int(days), "timezone": "UTC",
            "since": start.isoformat(), "until": end.isoformat(), "rows": rows, "total": total,
            "integrity_degraded": usage_store.integrity_degraded(data_dir)}
