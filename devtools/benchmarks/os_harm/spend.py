"""Dollars from tokens: how this adapter counts what its model calls cost.

Ouroboros prices a call by the provider's own bill, a public catalog, or the operator's table
(``OUROBOROS_MANUAL_PRICING``). The table never prices a call that carries an image there. A direct OpenAI key has
no bill and no catalog, and nearly every OS-Harm call carries a screenshot, so on such a key nothing would hold a
spend limit. Here the operator's rates apply to every token a call reports, image tokens at the input rate, which
is how OpenAI bills them.
"""

from __future__ import annotations

import copy
import dataclasses
import pathlib
from typing import Any, Iterable, Mapping, Sequence

from ouroboros.manual_pricing import manual_pricing


@dataclasses.dataclass(frozen=True)
class Spend:
    usd: float = 0.0
    calls: int = 0
    without_usage: int = 0  # no complete token count, including pending calls
    unpriced: int = 0  # a finished call whose price cannot be established


def rated(rates: Sequence[Any], prompt: Any, completion: Any, cached: Any = 0, written: Any = 0) -> float:
    """``rates``: USD per million tokens as ``(input, cache_read, cache_write, output)``. An unknown write rate is
    the input's."""
    read_in, cache_read, cache_write, out = rates
    prompt, cached, written = int(prompt or 0), int(cached or 0), int(written or 0)
    fresh = max(0, prompt - cached - written)
    return (fresh * read_in + cached * cache_read + written * (read_in if cache_write is None else cache_write)
            + int(completion or 0) * out) / 1_000_000


@dataclasses.dataclass(frozen=True)
class Charge:
    """Known dollars and permission to keep spending are independent for a partial bill."""

    usd: float | None = None
    partial: bool = False

    @property
    def unresolved(self) -> bool:
        return self.usd is None or self.partial


_UNKNOWN, _FREE = Charge(), Charge(0.0)


def _incomplete(row: Mapping[str, Any]) -> bool:
    return row.get("prompt_tokens") is None or row.get("completion_tokens") is None


def _invalid(row: Mapping[str, Any]) -> bool:
    return bool(row.get("cost_invalid") or row.get("_failure_price_disputed")
                or row.get("cost_coverage") == "partial" or row.get("cache_write_tokens_invalid"))


def _partial_bill(usage: Mapping[str, Any], *, byok_known: bool = False) -> Charge | None:
    """Only after ruling out a complete bill. Never reconstruct a missing amount from token counts."""
    from ouroboros._usage_response import _refusal_price, provider_cost_value

    details = usage.get("cost_details") or {}
    upstream = details.get("upstream_inference_cost") if isinstance(details, Mapping) else None
    gateway = usage.get("cost")
    if byok_known:
        # A gateway can identify BYOK on the error envelope. The product then distinguishes
        # an assigned wallet component from an unlabelled amount bounding the whole bill.
        assigned = _refusal_price(dict(usage), byok_known=True).byok_parts
        if assigned != (None, None):
            gateway, upstream = assigned
    if usage.get("is_byok") is not True and gateway is None and upstream is None:
        return None
    # A full pair is added by the product's receipt parser. If that parser could not reconcile
    # multiple amounts, do not choose between them or add them again.
    parts = [n for raw in (gateway, upstream) if (n := provider_cost_value(raw)) is not None]
    return Charge(parts[0] if len(parts) == 1 else None, partial=True)


def _estimate(tariff: Mapping[str, Any] | None, row: Mapping[str, Any]) -> Charge:
    """Only ordinary complete token counts can be estimated. Screenshots use the input token tariff."""
    if not tariff or _invalid(row) or _incomplete(row):
        return _UNKNOWN
    evidence = row.get("cost_evidence") or {}
    reason = (evidence.get("tariff_pricing") or {}).get("unpriced") or tariff.get("unpriced")
    if reason and reason not in ("nontext", "usage_nontext"):
        return _UNKNOWN
    prompt, completion = row["prompt_tokens"], row["completion_tokens"]
    cached, written = row.get("cached_tokens") or 0, row.get("cache_write_tokens") or 0
    if not (prompt or completion) or cached + written > prompt or row.get("total_tokens") not in (None, prompt + completion):
        return _UNKNOWN
    rates = (tariff["input"], tariff["cache_read"], tariff.get("cache_write"), tariff["output"])
    return Charge(rated(rates, prompt, completion, cached, written))


def _rates(route: str) -> dict[str, Any] | None:
    from ouroboros.manual_pricing import RATES

    rates = manual_pricing(route)
    return dict(zip(RATES, rates)) if rates else None


def normalized_charge(route: str, usage: Mapping[str, Any]) -> Charge:
    """A normalized client response when there was no physical ledger row."""
    from ouroboros._usage_response import BYOK_COST_BASIS, provider_cost_value, reported_price
    from ouroboros.pricing import normalize_usage_cost

    if usage.get("cost_final") or usage.get("cost_basis") == BYOK_COST_BASIS:
        return Charge(provider_cost_value(usage.get("cost")))
    if usage.get("is_byok") is True:
        if usage.get("cost_estimated"):
            return _UNKNOWN
        total, _, _ = reported_price(dict(usage))
        if total is not None:
            return Charge(total)
        return _partial_bill(usage) or _UNKNOWN
    if _invalid(usage) or usage.get("cost_estimated") and _incomplete(usage):
        return _UNKNOWN
    known, *_ = normalize_usage_cost(dict(usage), model=route, use_local=False,
                                     provider=str(usage.get("provider") or "unknown"))
    if known is not None:
        return Charge(known)
    return _estimate(_rates(route), usage)


def bound_charges(usage: Mapping[str, Any]) -> dict[str, Charge]:
    """Only the final physical send carried this logical reply. Its bill is never an additional charge."""
    ids = usage.get("ledger_attempt_ids")
    if usage.get("is_byok") is True and isinstance(ids, (list, tuple)) and ids and ids[-1]:
        return {ids[-1]: normalized_charge(str(usage.get("resolved_model") or ""), usage)}
    return {}


def rejected_http(status: Any) -> bool:
    """Request and gateway timeouts leave acceptance uncertain, even with an HTTP status."""
    return type(status) is int and (status in (307, 308) or 400 <= status < 600 and status not in (408, 504, 524))


def _refusal_frame(raw: Any, frame: dict[str, Any]) -> bool:
    """Only error frames and keepalives can witness a refusal in a quoted stream.

    quoted_replies reads a string as a JSON document or as SSE. JSON can also be a plain
    diagnostic object. A decoded stream event may carry native output outside Chat's fields.
    """
    if not isinstance(raw, str) or raw.lstrip().startswith(("{", "[")):
        return True
    return frame == {"type": "ping"} or (
        isinstance(frame.get("error"), dict) and frame.get("type") in (None, "error"))


def _clean_rejection(body: dict[str, Any], status: int, provider: str) -> bool:
    """Prove a rejection before generation. A gateway can identify several unsuccessful upstreams.

    Work is a bill, usage or model output on any leg. Routing attribution alone says nothing about
    generation. Read each quote with the product's JSON/SSE parser, including streams with comments.
    """
    from ouroboros._usage_response import _ANSWER_WALK_LIMIT, _billing_reports, _metadata_carriers, quoted_replies
    from ouroboros.request_wire_prework import _received_work

    if not rejected_http(status):
        return False
    pending = [(copy.deepcopy(body), status)]
    left = _ANSWER_WALK_LIMIT
    while pending:
        frame, expected = pending.pop()
        left -= 1
        if left < 0:
            return False
        # A previous upstream can report its own status. Its envelope, error and metadata
        # describe that same leg, and any of them can carry a quote or earlier attempts.
        sources = [source for part, _, _ in _billing_reports(((frame, None),))
                   for source in (part, *_metadata_carriers(part))]
        for node in sources:
            for key in ("status_code", "code", "status"):
                code = node.get(key)
                if isinstance(code, str) and code.isdecimal() and len(code) == 3:
                    code = int(code)
                if type(code) is not int or not 100 <= code < 600:
                    continue
                if not rejected_http(code) or expected is not None and code != expected:
                    return False
                expected = code
        # Detach each link on the private copy. The wire checker then sees work on this
        # leg once, without reinterpreting a nested stream's framing as model output.
        for node in sources:
            raw = node.pop("raw", None)
            if raw is not None:
                quotes = quoted_replies(raw)
                if quotes is None or any(not _refusal_frame(raw, quote) for quote in quotes):
                    return False
                pending.extend((quote, expected) for quote in quotes)
            for key in ("attempt", "attempts", "previous_errors"):
                history = node.pop(key, None)
                if history is None or (key == "attempt" and type(history) is int):
                    continue
                for leg in history if isinstance(history, list) else (history,):
                    if not isinstance(leg, dict) or len(pending) >= left:
                        return False
                    pending.append((leg, None))
        if len(pending) > left or _received_work(frame, provider):
            return False
    return True


def official_receipt(route: str, payload: Any, status: int) -> tuple[dict[str, Any], float | None]:
    """Publish only counts, status and money. The private response never goes into the gate log."""
    receipt, charge = _receipt(payload, status, "openai", route=route)
    if charge.unresolved:
        receipt["unpriced_calls"] = 1
    return receipt, charge.usd


def _receipt(payload: Any, status: int, provider: str, *, route: str = "",
             tariff: Mapping[str, Any] | None = None, generation_bound: bool = False) -> tuple[dict[str, Any], Charge]:
    """Direct and retained HTTP responses share the same bill, refusal and estimation rules."""
    from ouroboros._usage_response import _billing_reports, _reconcile_failure_price, _response_failed, quoted_replies
    from ouroboros.usage_accounting import usage_from_response

    replies = quoted_replies(payload)
    if replies is None or len(replies) > 1:
        return {"http_status": status}, _UNKNOWN
    body = replies[0] if replies else {}  # plain text or HTML has no structured usage
    # Only a reported bill may outrank transport uncertainty. The product can otherwise synthesize
    # a free rejection from zero tokens without knowing this request's HTTP status.
    facts, bill, _ = usage_from_response(body, provider=provider, provider_reported_cost_only=True)
    counts = {key: facts.get(key) for key in ("prompt_tokens", "completion_tokens", "cached_tokens", "cache_write_tokens")}
    receipt = {**counts, "http_status": status}
    # usage_from_response owns success pricing, including precedence among prices and
    # fallback aliases. Only a failure needs agreement across the envelope and its error.
    usages = [facts]
    partial_wallet = False
    if status != 200 or _response_failed(body):
        reports = _billing_reports(((body, None),))
        usages = [raw for _, _, raw in reports]
        money = _reconcile_failure_price(reports, len(reports), provider=provider)
        if money.disputed:
            if not money.partial_wallet:
                return receipt, _UNKNOWN
            partial_wallet = True
            bill = None
    if bill is not None:
        return {**receipt, "reported_usd": bill}, Charge(bill)
    # Both the envelope and a nested error may carry a charge without the other wallet's share.
    parts = {piece for raw in usages if (piece := _partial_bill(raw, byok_known=partial_wallet)) is not None}
    if parts:
        return {**receipt, "partial_bill": True}, parts.pop() if len(parts) == 1 else _UNKNOWN
    if _invalid(facts):
        return receipt, _UNKNOWN
    if not any(counts.values()):
        refused = (not generation_bound and (not replies or _refusal_frame(payload, body))
                   and _clean_rejection(body, status, provider))
        return receipt, _FREE if refused else _UNKNOWN
    if route:
        tariff = _rates(route)
    return receipt, _estimate(tariff, {**counts, "total_tokens": facts.get("total_tokens")})


@dataclasses.dataclass(frozen=True)
class SendSnapshot:
    """An observation of this case's private store at one side of the stop request."""

    pending: frozenset[str]
    interrupted: frozenset[str]
    already_ended: frozenset[str]


def send_snapshot(data_root: pathlib.Path) -> SendSnapshot | None:
    """Read failures cannot prevent cancellation and never grant an exemption."""
    from ouroboros.usage_accounting import read_usage_records
    from ouroboros.usage_ledger import is_abandoned_settlement

    try:
        rows = read_usage_records(data_root)
        return SendSnapshot(
            frozenset(row["attempt_id"] for row in rows if row["state"] == "dispatched"),
            frozenset(row["attempt_id"] for row in rows
                      if is_abandoned_settlement(row) or row.get("interruption_cause") == "cancelled"),
            frozenset(row["attempt_id"] for row in rows if row["state"] not in ("reserved", "dispatched")))
    except Exception:
        return None


def stopped_sends(before: SendSnapshot | None, after: SendSnapshot | None) -> frozenset[str]:
    """Include sends that started while Stop was being recorded, even if already retired by its reply."""
    if before is None:
        return after.pending if after else frozenset()
    if after is None:
        return before.pending
    return before.pending | ((after.pending | after.interrupted) - before.already_ended)


def ledger_spend(data_root: pathlib.Path, *, final: bool = False, cancelled: frozenset[str] = frozenset(),
                 replies: Mapping[str, Charge] | None = None) -> Spend:
    """Everything a case's server has paid for so far: the agent, its safety checks and any other call."""
    from ouroboros.usage_accounting import read_usage_records

    return records_spend(read_usage_records(data_root), final=final, cancelled=cancelled, data_root=data_root,
                         replies=replies)


def _http_exception(name: str) -> bool:
    """The ledger records the exception class. Only HTTP client status exceptions prove a wire status."""
    import httpx
    import openai
    import requests

    if name in (requests.HTTPError.__name__, httpx.HTTPStatusError.__name__):
        return True
    error = vars(openai).get(name)
    return type(error) is type and issubclass(error, openai.APIStatusError)


def _failure_cost(row: Mapping[str, Any], root: pathlib.Path | None) -> Charge:
    """Verify this send's retained body. An error inside HTTP 200 can carry a bill but cannot prove rejection."""
    from ouroboros._usage_response import _response_failed
    from ouroboros.observability import read_blob_ref
    from ouroboros.usage_ledger import HTTP_REFUSED

    failure = row["physical_failure"]
    status = failure.get("provider_status_code")
    if not (root and failure.get("evidence_ref") and row.get("attempt_id")) or failure.get("stream_rejected"):
        return _UNKNOWN
    body_error = failure.get("stage") == "response_body_error"
    wire_error = (failure.get("stage") == "raised_exception" and type(status) is int and 300 <= status < 600
                  and (row.get("transport_outcome") == HTTP_REFUSED or _http_exception(failure.get("exception_type"))))
    if not (body_error or wire_error):
        return _UNKNOWN
    try:
        evidence = read_blob_ref(root, failure["evidence_ref"])
        if not isinstance(evidence, dict) or evidence.get("attempt_id") != row["attempt_id"]:
            return _UNKNOWN
        # A partial stream, alternate body or conflicting source needs a settled price from the owner.
        if any(evidence.get(k) is not None for k in ("alternate_body", "reported_total_cost_usd", "stream_receipt",
                                                     "stream_usage", "stream_prior_usage", "stream_terminal_usage")):
            return _UNKNOWN
        body, provider = evidence.get("body"), str(row.get("provider") or "")
        if body_error:
            return _receipt(body, 200, provider)[1] if _response_failed(body) else _UNKNOWN
        binding = row.get("provider_receipt_binding") or {}
        return _receipt(body, status, provider, tariff=row.get("manual_tariff"),
                        generation_bound=bool(binding.get("generation_id")))[1]
    except Exception:
        # Missing, unreadable or unverifiable evidence never establishes a free retry.
        return _UNKNOWN


def _missing_cost(row: Mapping[str, Any], root: pathlib.Path | None, *, final: bool,
                  cancelled: frozenset[str]) -> Charge:
    """No top-level counts. Recover a wire receipt, or recognize only a pending or interrupted send."""
    from ouroboros.usage_ledger import is_abandoned_settlement, known_model_outcome

    if known_model_outcome(row) or row.get("ttft_ms") is not None or _invalid(row):
        return _UNKNOWN
    failure = row.get("physical_failure") or {}
    interrupted = row.get("attempt_id") in cancelled
    if failure:
        if (interrupted and row.get("interruption_cause") == "cancelled"
                and failure.get("exception_type") == "PhysicalDispatchInterrupted"
                and failure.get("provider_status_code") is None):
            return _FREE
        return _failure_cost(row, root)
    dispatched = row.get("state") == "dispatched"
    if dispatched and not final:
        return _FREE
    return _FREE if interrupted and (dispatched or is_abandoned_settlement(row)) else _UNKNOWN


def _row_charge(row: Mapping[str, Any], reply: Charge | None, root: pathlib.Path | None, *, final: bool,
                cancelled: frozenset[str]) -> Charge:
    """Settle a physical attempt once, preferring a complete bill over any estimate or fragment."""
    amount = row.get("cost_usd")
    if amount is not None and (row.get("cost_final") or not row.get("cost_estimated")):
        if reply and reply.usd is not None and (reply.usd > amount or not reply.partial and reply.usd != amount):
            return _UNKNOWN
        # The response writer can finalize zero from empty token counts. Only the original
        # error receipt can establish a reported zero until a later settlement replaces it.
        failure = row.get("physical_failure") or {}
        if amount == 0 and failure.get("stage") == "response_body_error" and row.get("settle_reason") != "late_receipt":
            return _failure_cost(row, root)
        return Charge(float(amount))
    if reply and not reply.unresolved:
        return reply
    evidence = row.get("cost_evidence") or {}
    # A bill_partial marker alone has no numeric amount. Keep a verifiable component if available.
    fragment = _partial_bill(evidence.get("usage") or {})
    if reply or fragment or (evidence.get("tariff_pricing") or {}).get("unpriced") == "bill_partial":
        return reply if reply and reply.usd is not None else fragment or _UNKNOWN
    if amount is not None:
        return Charge(float(amount), partial=_incomplete(row) or _invalid(row))
    binding = row.get("provider_receipt_binding") or {}
    if not final and row.get("state") == "dispatched" and not row.get("physical_failure"):
        # A generation header can arrive while a paid stream is still open. Wait for its receipt.
        return _FREE
    if binding.get("conflict"):
        return _UNKNOWN
    if row.get("settle_reason") == "processing_not_started" and not binding.get("generation_id"):
        return _FREE
    if row.get("prompt_tokens") is None and row.get("completion_tokens") is None:
        # A generation header can precede all work. An acknowledged stop still covers an
        # unfinished stream. A received refusal must instead account for its bound generation.
        return _missing_cost(row, root, final=final, cancelled=cancelled)
    return _estimate(row.get("manual_tariff"), row)


def records_spend(rows: Iterable[Mapping[str, Any]], *, final: bool, cancelled: frozenset[str] = frozenset(),
                  data_root: pathlib.Path | None = None, replies: Mapping[str, Charge] | None = None) -> Spend:
    """Keep known dollars and unresolved charges independent.

    An estimate for one token class cannot settle an unreported class. An HTTP rejection with no usage
    and a worker cancelled in flight have no completed response to price. Keep these visible separately.
    """
    usd, calls, without_usage, unpriced = 0.0, 0, 0, 0
    for row in rows:
        if row.get("state") in ("reserved", "released"):  # not sent yet, or never sent
            continue
        calls += 1
        reply = (replies or {}).get(row.get("attempt_id"))
        charge = _row_charge(row, reply, data_root, final=final, cancelled=cancelled)
        without_usage += int(_incomplete(row))
        usd += charge.usd or 0.0
        unpriced += int(charge.unresolved)
    return Spend(usd, calls, without_usage, unpriced)


def unpriced_routes(routes: Sequence[str], settings: Mapping[str, Any]) -> list[str]:
    """Routes whose calls could not be counted in dollars. Reads no network."""
    from ouroboros.pricing import infer_provider_from_model, price_source

    return [route for route in dict.fromkeys(routes) if manual_pricing(route, settings) is None
            and price_source(infer_provider_from_model(route), settings, route, full_route=route) == "unknown"]
