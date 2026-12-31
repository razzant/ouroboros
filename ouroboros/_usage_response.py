"""Provider-response usage normalization and private physical-failure evidence."""

from __future__ import annotations

import copy
import json
import math
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Tuple

from ouroboros.credit_admission_evidence import drop_host_facts
from ouroboros.manual_pricing import StreamTiers, stream_tier, tier_reports
from ouroboros.provider_models import aimlapi_reply_meta

_UNREAD_PAYLOAD = object()
_RESPONSE_METADATA_LABEL_MAX_CHARS = 160


def _bounded_response_metadata_label(value: Any) -> Optional[str]:
    """Return a small printable response label for usage, or omit an unsafe/unknown value."""
    from ouroboros.utils import sanitize_tool_result_for_log

    if not isinstance(value, str):
        return None
    label = value.strip()
    if not label or len(label) > _RESPONSE_METADATA_LABEL_MAX_CHARS or not label.isprintable():
        return None
    return label if sanitize_tool_result_for_log(label) == label else None


def _first_chat_choice(body: dict) -> dict:
    choices = body.get("choices")
    first = choices[0] if isinstance(choices, list) and choices else None
    return first if isinstance(first, dict) else {}


def provider_body_error(body: Any) -> Optional[Dict[str, Any]]:
    """A top-level provider error is nonfatal if the first completion is usable."""
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return None
    first = _first_chat_choice(body)
    message = first.get("message")
    usable = isinstance(message, dict) and (message.get("content") or message.get("tool_calls"))
    return None if usable and reply_usability(first.get("finish_reason"), None, message) != "unusable" else error


def failed_chat_completion(body: Any) -> bool:
    """A Chat error finish is a failure even without a top-level error object."""
    finish = _first_chat_choice(body).get("finish_reason") if isinstance(body, dict) else None
    return reply_usability(finish, None, None) == "unusable"


def failed_chat_completion_shows_work(body: Any) -> bool:
    """A Chat error finish may carry partial work, not permission for another physical send."""
    return failed_chat_completion(body) and refusal_body_conflicts(body)


def responses_body(body: Any) -> bool:
    """A Responses-shaped reply: it carries its own terminal ``status``."""
    return isinstance(body, dict) and (body.get("object") == "response" or "output" in body) and "status" in body


def _response_failed(body: Any) -> bool:
    if responses_body(body):
        incomplete = body.get("incomplete_details")
        reason = incomplete.get("reason") if isinstance(incomplete, dict) else None
        return reply_usability(reason, body.get("status"), None) == "unusable"
    return provider_body_error(body) is not None or failed_chat_completion(body)


def _plain(value: Any) -> Any:
    if (value is None or isinstance(value, (str, int, float, bool, dict, list))
            or _unread_native_reply(value)):
        return value
    for method_name in ("model_dump", "dict", "json"):
        method = getattr(value, method_name, None)
        if callable(method):
            try:
                return method()
            except Exception:
                pass
    return value


def _unread_native_reply(response: Any) -> bool:
    """Unlike httpx, reading requests.Response.content can consume the socket."""
    from requests import Response as RequestsResponse
    return isinstance(response, RequestsResponse) and not response._content_consumed


def _received_failure_body(response: Any) -> Any:
    envelope = _plain(response)
    if envelope is response and not _unread_native_reply(response) and callable(getattr(response, "json", None)):
        try:
            return response.text
        except Exception:
            return None  # A response interface may be closed, unread or expose only JSON.
    return envelope


def provider_cost_value(value: Any) -> Optional[float]:
    """The ledger and loop accept finite, nonnegative amounts, including zero. A boolean cannot bill $1."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


# The ``cost_basis`` of a reply priced as the gateway charge plus the provider-billed share.
BYOK_COST_BASIS = "byok_gateway_plus_upstream"


def consumed_cost_value(usage: Any) -> Any:
    """Raw BYOK needs both the gateway fee and the upstream share. On retail OpenRouter repeats the charge
    upstream, and normalized BYOK already includes it in ``cost`` (``cost_basis``). Adding either would count twice."""
    charge = usage.get("cost") if isinstance(usage, dict) else None
    if not isinstance(usage, dict) or usage.get("is_byok") is not True or provider_cost_value(charge) is None:
        return charge
    details = usage.get("cost_details")
    upstream = provider_cost_value(details.get("upstream_inference_cost")) if isinstance(details, dict) else None
    return None if upstream is None else provider_cost_value(charge) + upstream


def reported_price(usage: Dict[str, Any], *fallbacks: Any, envelope=None) -> Tuple[Optional[float], bool, str]:
    """Ledger and loop take the first usable charge, total or envelope amount, then the retail alias if allowed.
    Return (amount, invalid, basis). Invalid means prices were reported but none was usable."""
    consumed = consumed_cost_value(usage)
    candidates = (consumed, usage.get("total_cost"), usage.get("total_cost_usd"), *fallbacks)
    if envelope is not None and (alias := usage.get("cost_usd")) is not None and not any(
            node.get("is_byok") is True for carrier in (envelope, *_metadata_carriers(envelope))
            for node in (carrier, carrier.get("usage"), usage) if isinstance(node, dict)):
        if provider_cost_value(alias) != 0 or not any(value is not None for value in candidates):
            candidates += (alias,)  # Only a total can confirm zero beside an unreadable charge.
    cost = next((number for value in candidates if (number := provider_cost_value(value)) is not None), None)
    byok = usage.get("is_byok") is True and cost is not None and provider_cost_value(consumed) is not None
    return cost, cost is None and any(value is not None for value in candidates), BYOK_COST_BASIS if byok else ""


class _RefusalPrice(NamedTuple):
    total: Optional[float]
    byok_parts: tuple[Optional[float], Optional[float]]  # gateway, upstream
    unlabelled_min: float
    disagreement: bool
    malformed: bool
    partial_wallet: bool


def _byok_subtotal(parts: tuple[Optional[float], Optional[float]]) -> float:
    return float(sum(Decimal(str(part)) for part in parts if part is not None))


def _refusal_price(usage: Any, *fallbacks: Any, byok_known: bool = False, meta: Any = None, use_alias=True) -> _RefusalPrice:
    """Read agreeing totals and their wallet bounds. The route's meta backs only an absent or malformed total."""
    usage = usage if isinstance(usage, dict) else {}
    charge = usage.get("cost")
    details = usage.get("cost_details")
    upstream = (details if isinstance(details, dict) else usage).get("upstream_inference_cost")
    upstream_cost = provider_cost_value(upstream)
    parts, unlabelled_min, malformed = (None, None), upstream_cost or 0.0, upstream is not None and upstream_cost is None
    labelled = usage.get("is_byok") is True
    if labelled or byok_known:
        gateway = provider_cost_value(charge)
        malformed |= charge is not None and gateway is None
        # An unlabelled charge may repeat the gateway fee or the whole bill; it only bounds a reported total.
        parts, unlabelled_min = ((gateway, upstream_cost), 0.0) if labelled else ((None, upstream_cost), gateway or 0.0)
        charge = _byok_subtotal(parts) if None not in parts else None
    prices = {provider_cost_value(raw) for raw in (
        charge, usage.get("total_cost"), usage.get("total_cost_usd"), *fallbacks) if raw is not None}
    if meta is not None and not prices - {None}:
        prices.add(provider_cost_value(meta))
    if use_alias and not (labelled or byok_known) and usage.get("cost_usd") is not None:
        prices.add(provider_cost_value(usage["cost_usd"]))
    malformed |= None in prices
    prices.discard(None)
    total = next(iter(prices), None)
    disagreement = len(prices) > 1 or (total is not None and total < max(unlabelled_min, _byok_subtotal(parts)))
    return _RefusalPrice(total if not disagreement else None, parts, unlabelled_min, disagreement, malformed,
                         (labelled or byok_known) and (usage.get("cost") is not None or upstream is not None))


def normalize_go_price(usage: Dict[str, Any]) -> Tuple[Optional[float], bool]:
    """Only usage.cost gives Go cash or a BYOK estimate. List price, allowance and billed-token splits
    have their own units (https://opencode.ai/docs/console/api/inference/#cost)."""
    raw = usage.get("cost")
    cost = provider_cost_value(raw)
    opencode = usage.get("opencode")
    estimated = cost is not None and isinstance(opencode, dict) and opencode.get("estimated") is True
    for host_key in ("cost_basis", "cost_invalid", "price_source"):
        usage.pop(host_key, None)
    final = cost is not None and not estimated
    usage.update(cost=cost, cost_final=final, cost_estimated=estimated)
    if raw is not None and cost is None:
        usage["cost_invalid"] = True
    return cost, final


def update_snapshot(target: dict, update: dict) -> None:
    """Usage counters and metadata are cumulative snapshots, never token deltas."""
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            update_snapshot(target[key], value)
        elif value is not None:
            target[key] = copy.deepcopy(value)


_STANDARD_AMOUNTS = ("cost", "total_cost", "total_cost_usd")
_PRICE_AMOUNTS = (*_STANDARD_AMOUNTS, "cost_usd")
_PRICE_REPORT = (*_PRICE_AMOUNTS, "is_byok", "cost_details", "cost_basis")


def merge_usage_reports(previous: Any, latest: Any, *, previous_total: Any = None) -> dict:
    """Overlay cumulative counters, taking the price and its qualifiers from a single report."""
    previous = previous if isinstance(previous, dict) else {}
    if not isinstance(latest, dict):
        return copy.deepcopy(previous)
    if not previous and previous_total is None:
        return copy.deepcopy(latest)
    counters = {key: copy.deepcopy(value) for key, value in previous.items() if key not in _PRICE_REPORT}
    update_snapshot(counters, {key: value for key, value in latest.items() if key not in _PRICE_REPORT})
    source = previous
    if reported_price(latest)[0] is not None:
        source = latest
    elif reported_price(previous, previous_total)[0] is None:
        # Keep the latest unusable amount for diagnosis across counters-only frames.
        if any(latest.get(key) is not None for key in _PRICE_AMOUNTS) or not any(key in previous for key in _PRICE_REPORT):
            source = latest
        if latest.get("cost_usd") is not None or previous.get("cost_usd") is not None:
            def priority(raw):  # Preserve actual shares, then wallet labels, ahead of any retail alias.
                details, labelled = raw.get("cost_details"), raw.get("is_byok") is True
                share = (details if isinstance(details, dict) else raw).get("upstream_inference_cost") is not None
                return (share or labelled and raw.get("cost") is not None, labelled,
                        provider_cost_value(raw.get("cost_usd")) is not None, raw is source)
            source = max((latest, previous), key=priority)
    counters.update({key: copy.deepcopy(source[key]) for key in _PRICE_REPORT if key in source})
    return counters


# Finish reasons that mean a reply reached its output allowance: OpenAI-family ``length``, Anthropic
# ``max_tokens`` and Responses ``max_output_tokens``. The one vocabulary every finish-reason reader shares.
OUTPUT_LIMIT_FINISH_REASONS = frozenset({"length", "max_tokens", "max_output_tokens"})
# A provider's own content refusal: OpenAI-family ``content_filter`` and Anthropic ``refusal``.
CONTENT_REFUSAL_FINISH_REASONS = frozenset({"content_filter", "refusal"})
# A reply that ended to call a tool: OpenAI-family ``tool_calls``/``function_call`` and Anthropic ``tool_use``.
TOOL_CALL_FINISH_REASONS = frozenset({"tool_calls", "function_call", "tool_use"})
# A completed reply its provider marked as intermediate progress, not an answer: Responses' last assistant
# ``phase`` ``commentary`` (the adapter's label). Healthy: its owner continues it as an ordinary round.
INTERMEDIATE_FINISH_REASONS = frozenset({"commentary"})
# Round telemetry uses exact labels only; the admission readers own their own normalization.
KNOWN_FINISH_REASONS = (OUTPUT_LIMIT_FINISH_REASONS | CONTENT_REFUSAL_FINISH_REASONS | TOOL_CALL_FINISH_REASONS
                        | INTERMEDIATE_FINISH_REASONS
                        | frozenset({"stop", "end_turn", "stop_sequence", "pause_turn", "error"}))
_ROUND_FINISH_OBSERVATION_KEY = "_round_finish_observation"


def _project_round_finish(present: bool, value: Any) -> dict:
    if not present:
        return {}
    if value is None or (isinstance(value, str) and value in KNOWN_FINISH_REASONS):
        return {"finish_reason": value}
    return {"finish_reason_unrecognized": True}


def sdk_choice_has_finish_reason(completion: Any, value: Any) -> bool:
    """An SDK default is not a report. Without field provenance, a null proves nothing."""
    choices = getattr(completion, "choices", None) or ()
    first = choices[0] if choices else None
    if isinstance(first, Mapping):
        return "finish_reason" in first
    fields = getattr(first, "model_fields_set", None)
    if fields is None:
        fields = getattr(first, "__fields_set__", None)
    return "finish_reason" in fields if isinstance(fields, (set, frozenset)) else value is not None


def preserve_round_finish(usage: dict, msg: dict, *, present: bool, value: Any) -> None:
    """Keep only the safe round fact lost by the existing reply projection."""
    usage.pop(_ROUND_FINISH_OBSERVATION_KEY, None)  # never trust a provider usage extension
    observed = _project_round_finish(present, value)
    if observed != _project_round_finish(*response_finish_reason(usage, msg)):
        usage[_ROUND_FINISH_OBSERVATION_KEY] = observed


def finish_reason_field(usage: Any, msg: Any) -> dict:
    """Project only the bounded observation into llm_round, never into admission."""
    observed = usage.get(_ROUND_FINISH_OBSERVATION_KEY) if isinstance(usage, dict) else None
    if isinstance(observed, dict):  # even {} is evidence that no field was observed
        if observed.get("finish_reason_unrecognized") is True:
            return {"finish_reason_unrecognized": True}
        return _project_round_finish("finish_reason" in observed, observed.get("finish_reason"))
    return _project_round_finish(*response_finish_reason(usage, msg))


def reply_usability(finish: Any, status: Any, msg: Any) -> str:
    """One reply's usability from its provider's own terminal facts (finish label, terminal ``status``), never
    its words. ``intermediate``: completed commentary with text and no call — continue it as an ordinary round;
    ``unusable``: a provider-stated terminal that is no result — ``incomplete`` for any reason but its output
    limit (``content_filter``, ``max_messages``, ``steered``, none), a completed one ending as the provider's
    content refusal, or a failed/cancelled one (including a Chat ``error`` finish) — neither text, JSON nor call
    counts; ``usable``: everything else,
    which the existing finish rules (output-limit cut, tool-call finish, refusal, empty) still read. A reply
    without a terminal status (every Chat-shaped lane) is judged by its finish alone. The reply's items, reason
    and usage are retained by their owners either way."""
    label, state = str(finish or "").strip().lower(), str(status or "").strip().lower()
    if state and state != "completed" and not (state == "incomplete" and label in OUTPUT_LIMIT_FINISH_REASONS):
        return "unusable"
    if label == "error" or (state and label in CONTENT_REFUSAL_FINISH_REASONS):
        return "unusable"
    text = isinstance(msg, dict) and bool(str(msg.get("content") or "").strip())
    if label in INTERMEDIATE_FINISH_REASONS and text and not (isinstance(msg, dict) and msg.get("tool_calls")):
        return "intermediate"
    return "usable"


def usage_reply_usability(usage: Any, msg: Any) -> str:
    """``reply_usability`` read from one normalized ``(usage, msg)`` pair."""
    status = usage.get("response_status") if isinstance(usage, dict) else None
    return reply_usability(response_finish_reason(usage, msg)[1], status, msg)


def usage_reply_unfinished(usage: Any) -> bool:
    """Whether the provider's own terminal says the reply did not finish (Responses ``incomplete``). Its usable
    output cut is continued only by Main's output-cut recovery; a caller without that recovery, a tool-less
    one-shot or a review verdict, never takes it as a result, however well its text parses."""
    status = usage.get("response_status") if isinstance(usage, dict) else None
    return str(status or "").strip().lower() == "incomplete"


class UnusableReplyError(RuntimeError):
    """A tool-less one-shot call whose reply is no result by its provider's own terminal facts
    (``reply_usability`` intermediate or unusable, or ``unfinished``: ``usage_reply_unfinished``): raised before
    any caller parses its text, carrying the reply and its usage. The attempt is already settled; no other turn
    is started."""

    code = "unusable_reply"

    def __init__(self, usability: str, message: Any, usage: Any):
        self.usability = usability
        self.reply_message = copy.deepcopy(message) if isinstance(message, dict) else {}
        self.usage = copy.deepcopy(usage) if isinstance(usage, dict) else {}
        finish = self.usage.get("response_finish_reason")
        super().__init__(f"unusable_reply: the provider ended this reply as {usability} "
                         f"(status={self.usage.get('response_status') or 'unknown'}, finish_reason={finish}); "
                         "it is not a result")


def response_finish_reason(usage: Any, msg: Any) -> Tuple[bool, Optional[str]]:
    """The provider's finish fact for one response → ``(present, value)``.

    Read by PRESENCE of the key, in this order: the usage fact ``response_finish_reason``
    (written by the OpenAI-compatible, Claudexor, local and GigaChat lanes), then the
    message's ``finish_reason``, then its ``stop_reason`` (the native Anthropic lane).
    An explicit null stays ``(True, None)``; a lower field never replaces it.
    """
    for source, key in ((usage, "response_finish_reason"), (msg, "finish_reason"), (msg, "stop_reason")):
        if isinstance(source, dict) and key in source:
            return True, source[key]
    return False, None


_OUTPUT_TOKEN_DETAIL_FIELDS = {
    "completion_tokens_details": ("reasoning_tokens", "accepted_prediction_tokens", "rejected_prediction_tokens"),
    # Messages states its thinking count here. It is that output (never a non-text unit), and a reported work counter
    # all the same: a zero-text rejection that states one consumed something.
    "output_tokens_details": ("reasoning_tokens", "thinking_tokens"),
}
_CACHE_TTL_BINS = {"ephemeral_5m_input_tokens": "5m", "ephemeral_1h_input_tokens": "1h"}  # Messages' cache-write bins


def reported_reasoning_tokens(usage: Any) -> Optional[int]:
    """Reasoning tokens a provider reported for one reply: top level (the Claudexor
    mapping) or inside its completion/output token details (OpenAI-family shapes);
    ``None`` when none was reported, never a guessed zero."""
    if isinstance(usage, dict):
        for source in (usage, *(usage.get(key) for key in _OUTPUT_TOKEN_DETAIL_FIELDS)):
            value = source.get("reasoning_tokens") if isinstance(source, dict) else None
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                return value
    return None


def output_exhaustion_facts(usage: Any, sent_max_tokens: Any) -> Dict[str, Optional[int]]:
    """What one output-exhausted reply's own records prove, for the host fact the next
    round reads: the allowance its physical receipt shows was sent — none when its usage
    says no output cap was applied (Claudexor's receipt carries a reservation, not a
    sent cap) — and the reasoning tokens its provider reported. Absent stays None."""
    usage = usage if isinstance(usage, dict) else {}
    capped = (usage.get("claudexor") or {}).get("output_cap_applied") is not False
    sent = sent_max_tokens if capped and isinstance(sent_max_tokens, int) and not isinstance(sent_max_tokens, bool) else 0
    return {"sent_allowance_tokens": sent if sent > 0 else None, "reasoning_tokens": reported_reasoning_tokens(usage)}


def processing_receipt(provider: str, usage: Dict[str, Any], *, requested: str = "", submitted_native: str = "",
                       reason: Optional[str] = None, stated: Tuple[str, ...] = ()) -> Optional[Dict[str, Any]]:
    """Keep native observations separate from captured intent. Merge a stream's extra tiers (``StreamTiers``) on a
    copy: the reply retains its original wire field even when the receipt reports a conflict."""
    usage = stream_tier(dict(usage), None, stated) if stated else usage
    if provider not in {"openai", "openrouter", "anthropic"} and isinstance(usage.get("processing"), dict):
        return copy.deepcopy(usage["processing"])
    if provider in {"openai", "openrouter"}:
        observed_native = usage.get("service_tier")
        modes = {"default": "standard", "priority": "fast", "fast": "fast", "flex": "economy", "ultrafast": "ultrafast"}
    elif provider == "anthropic":
        observed_native = usage.get("speed")
        modes = {"standard": "standard", "fast": "fast"}
    else:
        observed_native, modes = None, {}
    # A failed or priced-pin stream's disagreeing tiers (``stream_tier``) are all observed and none is the mode served.
    natives = list(tier_reports(usage))
    observed_native = observed_native if isinstance(observed_native, str) and observed_native else None
    reported_tier = provider in {"openai", "openrouter"} and "service_tier" in usage or len(natives) > 1
    if not requested and not submitted_native and not observed_native and not reported_tier:
        return None
    submitted, observed = modes.get(submitted_native), modes.get(observed_native, "unknown")
    observed, observed_native = ("mixed", None) if len(natives) > 1 else (observed, observed_native)
    if reason is None:
        if requested and not submitted_native:
            reason = "processing_not_submitted"
        elif requested and submitted and requested != submitted:
            reason = "submitted_mode_differs"
        elif observed not in ("unknown", "mixed") and submitted and submitted != observed:
            reason = "provider_mode_changed"
    return {"requested": requested or None, "submitted": submitted,
            "submittedNative": submitted_native or None, "observed": observed,
            "observedNative": natives if len(natives) > 1 else [observed_native] if observed_native else [],
            "reason": reason, "source": "provider_response" if observed_native or reported_tier else "host_request"}


def _valid_count(value: Any) -> Optional[int]:
    """A reported count that is a nonnegative integer (an integral number or its digits), else None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        count = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return count if count >= 0 and (isinstance(value, str) or value == count) else None


def _reported_token_count(usage: Dict[str, Any], *keys: str) -> Optional[int]:
    """The first reported count when it is a nonnegative integer; a reported zero stays zero. A malformed one
    reads None like an absent one, never a clamped or truncated number, and never costs the reply its explicit
    price: ``malformed_token_counts`` and ``cache_write_total`` say which of the two it was."""
    for key in keys:
        if usage.get(key) is not None:
            return _valid_count(usage[key])
    return None


def has_reported_service_tier(response: Any, body: dict) -> bool:
    """An SDK dump can synthesize a null for an omitted field. Keep only a provider's own field."""
    fields = getattr(response, "model_fields_set", None)
    return "service_tier" in body and (not isinstance(fields, set) or "service_tier" in fields)


def malformed_token_counts(usage: Any) -> bool:
    """Whether a reply reported a text or cache-read count that is not a nonnegative integer. It is unknown on
    the row and no tariff reads it: taken for zero it would free its class of a rate, as only a reported zero
    may. The ledger and the loop share this (written counts: ``cache_write_total``)."""
    if not isinstance(usage, dict):
        return False
    reported = [usage.get(key) for key in (
        "prompt_tokens", "completion_tokens", "input_tokens", "output_tokens",
        "cached_tokens", "cache_read_input_tokens", "precached_prompt_tokens", "prompt_cache_hit_tokens")]
    reported += [details.get("cached_tokens") for key in ("prompt_tokens_details", "input_tokens_details")
                 if isinstance(details := usage.get(key), dict)]
    return any(value is not None and _valid_count(value) is None for value in reported)


def text_token_counts(usage: Dict[str, Any]) -> Tuple[Optional[int], Optional[int]]:
    """``(prompt, completion)`` as settlement and the loop read one normalized reply. An explicit ``prompt_tokens``
    null keeps the inclusive prompt unknown: native ``input_tokens`` is then only a subtotal."""
    return (_reported_token_count(usage, "prompt_tokens" if "prompt_tokens" in usage else "input_tokens"),
            _reported_token_count(usage, "completion_tokens", "output_tokens"))


def native_prompt_tokens(usage: Dict[str, Any], split: Dict[str, Optional[int]], written: Optional[int],
                         invalid_write: bool) -> Optional[int]:
    """The inclusive prompt of a native Messages reply, whose ``input_tokens`` excludes cache reads and writes:
    fresh input plus reads plus the one write total (``cache_write_total``: any valid alias, or both lifetime
    bins). The ledger and the adapter share it. Unknown without a reported fresh input (reads or writes alone
    are no prompt), when a reported part is not a count or when writes were reported without a total (a
    malformed aggregate, one lifetime bin); an unreported read or write count adds nothing."""
    fresh, read = _valid_count(usage.get("input_tokens")), _valid_count(usage.get("cache_read_input_tokens"))
    if fresh is None or invalid_write or (written is None and split) or (
            read is None and usage.get("cache_read_input_tokens") is not None):
        return None
    return fresh + (read or 0) + (written or 0)


def cache_read_count(usage: Dict[str, Any]) -> Optional[int]:
    """The reply's one cache-read count, read alike by the ledger and the loop: its details block when that reports
    a count, else the first reported top-level name (DeepSeek's ``prompt_cache_hit_tokens`` mirror last). A
    reported zero is a measurement: no later name replaces it. A count that is no count is unknown."""
    read = _reported_token_count(
        usage, "cache_read_input_tokens", "cached_tokens", "precached_prompt_tokens", "prompt_cache_hit_tokens")
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    detail_read = _reported_token_count(details, "cached_tokens") if isinstance(details, dict) else None
    return detail_read if detail_read is not None else read


def cache_write_split(usage: Dict[str, Any]) -> Dict[str, Optional[int]]:
    """The reported lifetime bins. Keep explicit zeros and mark unreadable bins so they cannot look absent."""
    bins = usage.get("cache_creation")
    names = _CACHE_TTL_BINS
    if bins is None or bins == {}:
        bins = usage.get("cache_write_tokens_by_ttl")
        names = {"5m": "5m", "1h": "1h"}
    if bins is None:
        return {}
    if not isinstance(bins, dict):
        return {"unknown": None}
    return {names.get(key, "unknown"): count if key in names and type(count) is int and count >= 0 else None
            for key, count in bins.items()}


def cache_write_total(usage: Dict[str, Any], split: Dict[str, Optional[int]]) -> Tuple[Optional[int], bool]:
    """The reply's one write total and whether only malformed aggregates were reported.

    A usable alias (including zero) or both lifetime bins establish the total; otherwise it is unknown.
    """
    malformed = False
    detail_keys = ("cache_write_tokens", "cache_creation_tokens", "cache_creation_input_tokens")
    for source, keys in ((usage.get("prompt_tokens_details"), detail_keys), (usage.get("input_tokens_details"), detail_keys),
                         (usage, ("cache_creation_input_tokens", "cache_write_tokens"))):
        if isinstance(source, dict):
            for key in keys:
                if source.get(key) is None:
                    continue
                count = _valid_count(source[key])
                if count is not None:
                    return count, False
                malformed = True
    short, hourly = split.get("5m"), split.get("1h")
    if len(split) == 2 and short is not None and hourly is not None:
        return short + hourly, False
    return None, malformed


def cache_pricing_usage(usage: Dict[str, Any], written: Optional[int], split: Dict[str, Optional[int]]) -> Dict[str, Any]:
    """Cache counts, their validity and lifetime for the reply estimator, including detail-only reports."""
    from ouroboros.event_usage import event_token_counts

    read = usage.get("cached_tokens")
    if read is None:
        read = event_token_counts(usage)["cached_tokens"]
    return {"cached_tokens": read, "cache_write_tokens": written, "prompt_cache_ttl": usage.get("prompt_cache_ttl"),
            "cache_write_tokens_by_ttl": split or None,
            **({"cache_write_tokens_invalid": True} if usage.get("cache_write_tokens_invalid") else {})}
def observed_processing_mode(provider: str, usage: Dict[str, Any]) -> str:
    """A pricing qualifier from observation; absent explicit-mode proof stays unknown."""
    receipt = usage.get("processing")
    if isinstance(receipt, dict):
        modes = receipt.get("observedNative")
        if receipt.get("observed") in {"unknown", "mixed"} or not isinstance(modes, list) or len(modes) != 1:
            return "unknown"
        value = modes[0]
    else:
        field = "speed" if provider == "anthropic" else "service_tier"
        value = usage.get(field)
        if field in usage and value is None:
            return "unknown"
    if value == "ordinary":  # Host-only price of an unspecified pool, never a served tier.
        return "unknown"
    return value if isinstance(value, str) else ""


_TOKEN_DETAIL_FIELDS = {
    "prompt_tokens_details": ("cached_tokens", "cache_write_tokens", "cache_creation_tokens", "cache_creation_input_tokens"),
    "input_tokens_details": ("cached_tokens", "cache_write_tokens", "cache_creation_tokens", "cache_creation_input_tokens"),
    **_OUTPUT_TOKEN_DETAIL_FIELDS,
    "cache_creation": tuple(_CACHE_TTL_BINS),
}


def _reported_token_usage(usage: Dict[str, Any]) -> Dict[str, Any]:
    """Only known wire counters, before any alias selection or int/clamp projection."""
    reported = {key: usage[key] for key in (
        "prompt_tokens", "completion_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens", "total_tokens",
        "input_tokens", "output_tokens", "cached_tokens", "precached_prompt_tokens", "cache_read_input_tokens",
        "cache_write_tokens", "cache_creation_input_tokens", "reasoning_tokens") if key in usage}
    reported.update({key: {field: usage[key][field] for field in fields if field in usage[key]}
                     for key, fields in _TOKEN_DETAIL_FIELDS.items() if isinstance(usage.get(key), dict)})
    return reported


def provider_token_counts(raw: Dict[str, Any]) -> dict:
    """Bound the report's counters using this raw witness, not accounting projections."""
    written, invalid = cache_write_total(raw, cache_write_split(raw))
    return {key: value for key, value in {
        "prompt_tokens": _reported_token_count(raw, "prompt_tokens"),
        "input_tokens": _reported_token_count(raw, "input_tokens"),
        "completion_tokens": _reported_token_count(raw, "completion_tokens", "output_tokens"),
        "cached_tokens": cache_read_count(raw),
        "cache_write_tokens": None if invalid else written,
    }.items() if value is not None and value <= 2**53 - 1}


def _work_counter_items(reported: dict, wire: dict | None = None):
    for key, value in reported.items():
        fields = value.items() if key in _TOKEN_DETAIL_FIELDS else (("", value),)
        yield from (((key, field), count) for field, count in fields)
    if wire is not None:
        if isinstance(tools := wire.get("server_tool_use"), dict):
            yield from ((("server_tool_use", field), count) for field, count in tools.items())
        yield from _nontext_items(wire, wire_only=True)


class ChatUsageReceipt:
    """Attempt-bound Chat or native Messages counters. None means no usage object arrived."""

    def __init__(self, attempt_id: str, provider: str = ""):
        self.attempt_id = attempt_id
        self.counts: dict | None = None
        self.last_work_report = -1  # Billing-report position of the most recent work evidence.
        self.outer_byok = False  # Disqualifies a retail alias even on another frame. It supplies no wallet share.
        self.tiers = StreamTiers(provider)  # Chat frame evidence for failed sends and a priced manual pin

    def observe_frame(self, frame: Any, report_index: int) -> None:
        """Read error detail before the frame's own usage, and mark later work on the same report axis."""
        if not isinstance(frame, dict):
            return
        self.outer_byok |= frame.get("is_byok") is True
        previous_completion = (self.counts or {}).get("completion_tokens", 0)
        for source in (frame.get("error"), frame):
            if isinstance(source, dict) and isinstance(usage := source.get("usage"), dict):
                self.counts = (self.counts or {}) | provider_token_counts(_reported_token_usage(usage))
        # Ordered settlement reads each stream's high-water counters instead of this public snapshot.
        if self.tiers.provider not in {"aimlapi", "zai"} and (self.counts or {}).get("completion_tokens", 0) > previous_completion:
            self.last_work_report = report_index

    def for_attempt(self, attempt_id: str) -> dict | None:
        return self.counts if self.attempt_id == attempt_id else None


def chat_usage_receipt(source: Any) -> ChatUsageReceipt | None:
    """Read a typed host observation, never an extension field from a provider body."""
    receipt = getattr(source, "_chat_usage_receipt", None)
    if receipt is None and isinstance(source, BaseException):
        receipt = getattr(getattr(source, "response", None), "_chat_usage_receipt", None)
    return receipt if isinstance(receipt, ChatUsageReceipt) else None


def chat_usage_fields(source: Any, attempt_id: str) -> dict:
    receipt = chat_usage_receipt(source)
    counts = receipt.for_attempt(attempt_id) if receipt is not None else None
    return {"provider_token_receipt": counts} if counts is not None else {}


class PhysicalTiming(dict):
    """One physical send's wall time as its host dispatch measured it, bound to that attempt (``attempt_id``,
    ``duration_ms``). Only the host builds this type: a provider body is parsed JSON, so its own field of the
    same name is a plain dict, never read as timing. A dict, so a reply carrying it stays JSON."""


class ModelResponse(dict):
    """An adapter's attempt-local result or recovered usage, with evidence outside the wire keys."""

    def __init__(self, body: dict, attempt_id: str, observation: dict) -> None:
        super().__init__(body)
        self.model_observation = attempt_id, observation


def model_response_fields(source: Any, reservation: Any) -> dict:
    if isinstance(source, BaseException):
        source = getattr(source, "_model_response", None)
    if isinstance(source, ModelResponse):
        attempt_id, observation = source.model_observation
        if attempt_id and attempt_id == reservation.attempt_id:
            return {"model_response": observation}
    return {}


def stamp_physical_timing(carrier: Any, started_mono: float, *, ended_mono: float | None = None) -> None:
    """Bind the time since ``started_mono`` to the attempt now sending, on its reply or the error it raised.
    A carrier taking neither the dict slot nor an attribute keeps its time unknown."""
    from ouroboros.usage_accounting import last_physical_attempt_capture

    end = time.monotonic() if ended_mono is None else ended_mono
    attempt_id = (carrier.model_observation[0] if isinstance(carrier, ModelResponse)
                  else str(getattr(last_physical_attempt_capture(), "attempt_id", "") or ""))
    timing = PhysicalTiming(attempt_id=attempt_id,
                            duration_ms=round(max(0.0, end - started_mono) * 1000))
    try:
        if isinstance(carrier, dict) and not isinstance(carrier, ModelResponse):
            carrier["_physical_timing"] = timing
        else:
            object.__setattr__(carrier, "_physical_timing", timing)
    except Exception:
        pass


def stream_attempt_receipt(source: Any) -> dict:
    """Read the host's assembly or error attribute, never a same-named wire field."""
    from ouroboros.llm_stream import AssembledResponse

    if isinstance(source, BaseException):
        if isinstance(receipt := getattr(source, "stream_receipt", None), dict):
            return receipt
        source = getattr(source, "response", None)
    receipt = source.body.get("_stream_receipt") if isinstance(source, AssembledResponse) else None
    return receipt if isinstance(receipt, dict) else {}


def stream_shows_work(receipt: dict) -> bool:
    return bool(receipt.get("model_output_received") or receipt.get("refusal_prior_work"))


def physical_timing_fields(source: Any, attempt_id: str) -> dict:
    """Timing bound to this attempt: its stream receipt, then its dispatch timer. A send that raised may hold the
    timer on its response, or on the model result the adapter had already received."""
    receipt = stream_attempt_receipt(source)
    slots = ("response", "_model_response") if isinstance(source, BaseException) else ()
    for item in (source, *(getattr(source, slot, None) for slot in slots)):
        timer = (item.get("_physical_timing") if isinstance(item, dict) and not isinstance(item, ModelResponse)
                 else getattr(item, "_physical_timing", None))
        for carrier in (receipt, timer if isinstance(timer, PhysicalTiming) else None):
            if isinstance(carrier, dict) and attempt_id and carrier.get("attempt_id") == attempt_id:
                fields = {key: int(value) for key in ("duration_ms", "ttft_ms")
                          if type(value := carrier.get(key)) in (int, float) and math.isfinite(value) and value >= 0}
                if "duration_ms" in fields:
                    return fields
    return {}


_MEDIA_DETAIL_FIELDS = frozenset(_TOKEN_DETAIL_FIELDS) | {
    "input_token_details", "output_token_details", "cached_tokens_details",
    "promptTokensDetails", "responseTokensDetails", "response_tokens_details", "cacheTokensDetails", "cache_tokens_details",
}


def nontext_counts(usage: Any, *, wire_only: bool = False) -> Iterator[Any]:
    """Read media units in native usage details, or anywhere in the settlement projection.

    A named non-text modality with an absent count is itself evidence. On the wire an extension or a
    provider-supplied copy of a host field is not a usage detail. Thinking inside an output's details is that output.
    """
    yield from (count for _, count in _nontext_items(usage, wire_only))


def _nontext_items(usage, wire_only, path=("media",)):
    """Keep each counter's identity across sparse or reordered cumulative reports."""
    if isinstance(usage, Mapping):
        if "modality" in usage and str(usage["modality"]).upper() != "TEXT":
            yield (*path, str(usage["modality"]).upper()), usage.get("tokenCount", usage.get("token_count"))
            return
        for key, value in usage.items():
            if key in {"audio_input_tokens", "audio_output_tokens", "image_input_tokens", "image_output_tokens",
                       "audio_tokens", "image_tokens", "video_tokens", "input_audio_tokens", "output_audio_tokens",
                       "input_image_tokens", "output_image_tokens", "cached_audio_input_tokens",
                       "cached_image_input_tokens", "video_input_tokens", "thinking_tokens", "connected_seconds"}:
                if value is not None:
                    yield (*path, key), value
            elif not wire_only or key in _MEDIA_DETAIL_FIELDS:
                inside = key in _OUTPUT_TOKEN_DETAIL_FIELDS and isinstance(value, Mapping)  # Messages' thinking count
                yield from _nontext_items({**value, "thinking_tokens": None} if inside else value, wire_only, (*path, key))
    elif isinstance(usage, (list, tuple)):
        for item in usage:
            yield from _nontext_items(item, wire_only, path)


def _reported_usage_empty(raw: dict, reported: dict) -> bool:
    """Only absent or explicitly zero work counters can support a pre-generation rejection."""
    counts = [count for _, count in _work_counter_items(reported)]
    if isinstance(tools := raw.get("server_tool_use"), dict):
        counts.append(tools.get("web_search_requests"))
    return (all(count is None or (type(count) is int and count == 0) for count in counts)
            and all(type(count) in (int, float) and count == 0 for count in nontext_counts(raw, wire_only=True)))


def provider_tool_work(usage: Mapping[str, Any]) -> bool:
    """A ``server_tool_use`` count that is not zero: a search the provider ran and bills beside the tokens."""
    tools = usage.get("server_tool_use")
    return bool(tools) and (not isinstance(tools, dict) or any(count not in (None, 0) for count in tools.values()))


def usage_from_response(response: Any, *, payload=_UNREAD_PAYLOAD, provider: str = "",
                        provider_reported_cost_only: bool = False,
                        opencode_go: bool = False) -> Tuple[Dict[str, Any], Optional[float], bool]:
    """Extract common usage/cost facts without retaining response text."""
    if payload is _UNREAD_PAYLOAD:
        payload = _plain(response)
    if not isinstance(payload, dict) and not _unread_native_reply(response) and callable(getattr(response, "json", None)):
        try:
            payload = response.json()
        except Exception:
            payload = None
    usage = _plain(payload.get("usage") if isinstance(payload, dict) else getattr(response, "usage", None))
    witnessed_usage = isinstance(usage, dict)
    if not witnessed_usage:
        usage = {}
    cache_read = cache_read_count(usage)
    split = cache_write_split(usage)
    cache_write, invalid_write = cache_write_total(usage, split)
    input_tokens = _reported_token_count(usage, "input_tokens")
    prompt = _reported_token_count(usage, "prompt_tokens")
    if usage.get("prompt_tokens") is None and input_tokens is not None:  # No cache-only or malformed prompt.
        if "input_tokens_details" in usage or (isinstance(payload, dict) and payload.get("object") == "response"):
            prompt = input_tokens  # Responses already includes cache reads and writes.
        elif (isinstance(payload, dict) and payload.get("type") == "message") or any(
                usage.get(key) is not None for key in ("cache_creation", "cache_read_input_tokens", "cache_creation_input_tokens")):
            prompt = native_prompt_tokens(usage, split, cache_write, invalid_write)  # one total with the adapter
        elif not invalid_write:
            prompt = input_tokens  # No native field: the count already holds its cache reads and writes.
    normalized = {
        **usage,
        "prompt_tokens": prompt,
        "completion_tokens": _reported_token_count(usage, "completion_tokens", "output_tokens"),
        "cached_tokens": cache_read,
        "cache_write_tokens": cache_write,
    }
    # Tariff validation needs the counts as reported, before normalization reads a malformed one as unknown.
    # Keep only token fields; never accept a provider-supplied witness under this internal key.
    if witnessed_usage:
        normalized["_reported_token_usage"] = copy.deepcopy(_reported_token_usage(usage))
    # Host facts come from reply_upstream, physical_timing_fields at settlement, model_operation_usage for
    # native sessions and stream_tier for tier disagreements. A usage extension cannot assert these facts.
    drop_host_facts(normalized)
    for host_fact in ("effort", "effort_resolution", "response_provider", "duration_ms", "ttft_ms", "processing", "cost_invalid",
                      "service_tier_reports", "provider_reported_cost_only", "cache_write_tokens_invalid", "_failure_price_disputed", "interrupted_batch_end_attempt_id"):
        normalized.pop(host_fact, None)
    if invalid_write:
        normalized["cache_write_tokens_invalid"] = True
    # Messages reports capacity in usage and speed separately. Chat/Responses report tier on the envelope.
    if provider != "anthropic":
        normalized.pop("service_tier", None)
    if isinstance(payload, dict):
        if upstream := reply_upstream(payload, provider):  # The accounting provider stays the route's.
            normalized["response_provider"] = upstream
        if has_reported_service_tier(response, payload):
            normalized["service_tier"] = payload["service_tier"]
        if (receipt := chat_usage_receipt(response)) and (stated := receipt.tiers.for_reply()):
            stream_tier(normalized, None, stated)
    creation = usage.get("cache_creation")
    if isinstance(creation, dict):
        ttl_bins = {tier: count for key, tier in _CACHE_TTL_BINS.items()
                    if (count := _reported_token_count(creation, key)) is not None and count > 0}
        if ttl_bins:
            normalized["cache_write_tokens_by_ttl"] = ttl_bins
    if opencode_go:
        return normalized, *normalize_go_price(normalized)
    cost, invalid, basis, disputed = response_reported_price(payload, usage, response, provider=provider)
    if disputed:
        normalized["_failure_price_disputed"] = True
    if invalid:  # Derive from provider prices, never trust their marker.
        normalized["cost_invalid"] = True
    if basis or provider == "aimlapi" or getattr(response, "stream_reply_price", None) is not None:
        normalized.pop("cost_basis", None)
        normalized.update(cost=cost, **({"cost_basis": basis} if basis else {}))
    if cost is not None:
        return normalized, cost, True
    if malformed_token_counts(usage):
        normalized["cost_coverage"] = "partial"  # the count is unknown on the row; settlement prices nothing from it
    if prompt == normalized["completion_tokens"] == 0 and provider_body_error(payload) is not None:
        if stream_shows_work(stream_attempt_receipt(response)):
            normalized["_failure_price_disputed"] = True  # Later counters cannot erase this stream's work.
        elif (provider != "aimlapi" and not provider_reported_cost_only and not invalid and not (cache_read or cache_write)
                and not (creation is not None and (not isinstance(creation, dict) or any(count != 0 for count in creation.values())))
                and not refusal_body_conflicts(payload, for_zero=True)):
            normalized.update(prompt_tokens=0, completion_tokens=0, cached_tokens=0, cache_write_tokens=0)
            return normalized, 0.0, True
    return normalized, None, False


def usage_from_failure(payload: Any, stream_usage: Any, *, opencode_go: bool = False, provider: str = "",
                       stream_meta: Any = None) -> Tuple[Dict[str, Any], Optional[float], bool]:
    """Settle reported money with this attempt's counters; only stream counters may support a failure estimate.
    On AI/ML API alone an unreadable ``usd_spent`` of its stream, body or error object, or a disputed reply, is a fact."""
    invalid = any(provider_cost_value(amount) is None for body in ({"meta": stream_meta}, payload, provider_body_error(payload))
                  if (amount := aimlapi_reply_meta(body, provider, "usage", "usd_spent")) is not None)
    has_frame = isinstance(stream_usage, dict) and bool(stream_usage)
    if not isinstance(payload, dict) and not has_frame and not invalid:
        return usage_from_response(payload, opencode_go=opencode_go)
    payload = {key: value for key, value in payload.items() if key != "error"} if isinstance(payload, dict) else {}
    combined = merge_usage_reports(payload.get("usage"), stream_usage, previous_total=payload.get("total_cost_usd"))
    if "cost_basis" in combined:
        raw_price, _, basis = reported_price(combined)
        envelope_only = raw_price is None and provider_cost_value(payload.get("total_cost_usd")) is not None
        if envelope_only or (combined["cost_basis"] == BYOK_COST_BASIS and not basis):
            combined.pop("cost_basis")  # An envelope fallback or standalone total does not prove a BYOK sum.
    facts, cost, final = usage_from_response({**payload, "usage": combined}, opencode_go=opencode_go)
    if cost is None and has_frame:
        # Estimates use only the stream's counters (both must be exact) and their own tariff qualifiers.
        invalid |= bool(facts.get("cost_invalid"))
        facts, _, _ = usage_from_response({**payload, "usage": stream_usage}, opencode_go=opencode_go)
        if None in text_token_counts(facts) or any(
            type(value) is not int or value < 0
            for key in ("prompt_tokens", "completion_tokens", "input_tokens", "output_tokens")
            if (value := stream_usage.get(key)) is not None
        ):
            facts["cost_coverage"] = "partial"
        if facts.get("cost_basis") == BYOK_COST_BASIS:
            facts.pop("cost_basis")
    if invalid:  # the accounting reader keeps this fact even when nothing settled
        facts["cost_invalid"] = True
    return stream_tier(facts, stream_usage), cost, final


def provider_failure_payload(exc: BaseException) -> Any:
    """The received body, when available; never synthesize it from an error string."""
    if (body := getattr(exc, "body", None)) is not None:
        return _plain(body)
    response = getattr(exc, "response", None)
    envelope = _received_failure_body(response)
    return envelope if envelope is not response else None


_ANSWER_CODE_KEYS = ("code", "type", "provider_code", "provider_error_code", "error_type", "limit_source")
_ANSWER_WALK_LIMIT = 400  # nodes and JSON scans of one answer: a parser bound, never a judgment
_SSE_FRAME = re.compile(r"(?:^|\n)[ \t]*(?:(?:data|event|id|retry)[ \t]*:|:)[^\n]*")
_CITATION_MARKER = re.compile(r"previous (?:response|diagnostic)\s*:", re.I)
_PYDANTIC_LOC = re.compile(
    r"^\[\{['\"]type['\"]:\s*['\"](?P<kind>extra_forbidden|string_type|value_error)['\"],\s*['\"]loc['\"]:\s*\((?P<loc>[^()]{1,200})\)"
    r"""(?:,\s*['"]msg['"]:\s*(?P<quote>['"])(?P<msg>(?:\\.|[^\\])*?)(?P=quote))?""")


def _wire_envelope(prefix: str) -> bool:
    """True when only SSE framing (or whitespace) precedes an embedded JSON document."""
    return not _SSE_FRAME.sub("", prefix).strip()


@dataclass(frozen=True)
class AnswerObject:
    """One object and its place in the received answer; never serialized into usage."""
    value: Dict[str, Any]
    parent: int
    speaker: str
    history: bool
    sentences: Tuple[str, ...]
    codes: Tuple[str, ...]
    message: str = ""
    inline: bool = False  # embedded JSON after non-SSE prose in a string
    via: str = ""  # parent field carrying this object; blank at the answer's root
    error_text: Tuple[Tuple[str, str], ...] = ()  # normalized non-message error carriers, not sibling diagnostics


@dataclass(frozen=True)
class ProviderAnswer:
    """Provider testimony: current path outermost first, then earlier upstream attempts of this request (``history``)."""

    status: Optional[int] = None  # the integer ``error.code`` of a top-level error object: an HTTP 200 body's status
    said: Tuple[Tuple[str, str, bool], ...] = ()  # (speaker, sentence, history)
    codes: Tuple[Tuple[str, str, bool], ...] = ()  # (speaker, code or type value, history)

    objects: Tuple[AnswerObject, ...] = field(default=(), repr=False, compare=False)  # structural fields, read once with the sentences
    walk_complete: bool = field(default=True, repr=False, compare=False)  # the bounded walk did not exhaust its budget
    validator_echo: bool = field(default=False, repr=False, compare=False)

    def own_codes(self) -> List[str]:
        return [code for _speaker, code, history in self.codes if not history]

    def innermost(self) -> Tuple[str, str]:
        """Deepest current speaker and its first sentence, ahead of its wrapper."""
        own = [(speaker, text) for speaker, text, history in self.said if not history]
        return next((row for row in own if row[0] == own[-1][0]), ("", ""))

    def recognized_subtree(self, speaker: str, sentence: str, code: str) -> List[int]:
        """Current object speaking the sentence (else carrying the code) and its descendants, excluding siblings/history."""
        root = next((i for i, obj in enumerate(self.objects) if not obj.history and obj.speaker == speaker
                     and (sentence in obj.sentences if sentence else code in obj.codes)), None)
        if root is None:
            return []
        selected = [root]
        for i, obj in enumerate(self.objects):  # a parent is read before its children
            if i > root and not obj.history and obj.parent in selected:
                selected.append(i)
        return selected

    def direct_error(self, index: int, *, raw_text: bool = False) -> bool:
        """Direct body or its bare JSON/SSE error forward, never a cited or diagnostic object."""
        path = []
        while index > 0:
            obj = self.objects[index]
            if obj.history or obj.inline or obj.parent < 0:
                return False
            path.append(obj.via)
            index = obj.parent
        # Plain ``metadata.raw`` text sits on the metadata object; its decoded JSON would be a child.
        if raw_text:
            if not path or path[0] != "metadata":
                return False
            path = path[1:]
        return path in ([], [""], ["error", ""], ["raw", "metadata"], ["error", "raw", "metadata"])

    def facts(self, quoted: Tuple[str, str] = ("", ""), **recognition: Any) -> Dict[str, Any]:
        """Sanitized owner/mind facts: recognized or innermost speaker and uncut sentence (for arithmetic),
        ``said`` triples including history, current ``codes`` pairs, and recognition; omit empty facts."""
        from ouroboros.utils import sanitize_tool_result_for_log

        def clean(text: str) -> str:
            return sanitize_tool_result_for_log(" ".join(text.split()))

        speaker, sentence = quoted if quoted[1] else self.innermost()
        facts = {"speaker": speaker, "sentence": clean(sentence), **recognition,
                 "said": [[who, clean(text), history] for who, text, history in self.said],
                 "codes": [[who, code] for who, code, history in self.codes if not history]}
        return {key: value for key, value in facts.items() if value}


def provider_answer(source: Any, *, exclude_attempt_history: bool = False,
                    include_request_echoes: bool = False) -> ProviderAnswer:
    """Read one reply or explicit exception causes by structure, independent of gateway name.
    Read prose (any nonempty ``message``) and objects from bare, SSE or inline JSON. Skip citation tails (#3858)
    and validator echoes, but keep their sibling diagnostics. ``provider_name`` names the speaker; typed codes
    include metadata, not ``param``. Lists are history beside prose; callers can always exclude explicit history.
    Engine ``problem`` wrappers speak via ``typed_values``; only the conservative work/billing check walks echoes.
    """
    objects, left, validator_echo = [], [_ANSWER_WALK_LIMIT], False

    def fields(node: dict):
        nonlocal validator_echo
        for key, value in node.items():
            if key == "input" and not include_request_echoes and isinstance(node.get("loc"), list) and isinstance(node.get("msg", node.get("type")), str):
                validator_echo = True
                continue
            if not include_request_echoes and key in ("", "message", "detail", "error") and isinstance(value, str) and (match := _PYDANTIC_LOC.match(value)):
                validator_echo = True
                value = match["msg"] or ""
            yield key, value

    def opened(text: str) -> Tuple[List[Tuple[Any, bool]], str]:
        found, kept, index, decoder = [], [], 0, json.JSONDecoder()
        cited = inline = False
        while left[0] > 0 and (start := text.find("{", index)) >= 0:
            left[0] -= 1
            try:
                value, end = decoder.raw_decode(text, start)
            except ValueError:
                value, end = None, start + 1
            document = isinstance(value, dict) and bool(value)
            segment = text[index:start] if document else text[index:end]
            if not cited:
                marker = _CITATION_MARKER.search(segment)
                kept.append(segment[:marker.start()] if marker else segment)
                cited = marker is not None
                if document and not cited:
                    inline = inline or not _wire_envelope(segment)
                    found.append((value, inline))
            index = end
        if not cited:
            marker = _CITATION_MARKER.search(text, index)
            kept.append(text[index:marker.start() if marker else None])
            cited = marker is not None
        raw_words = "".join(kept)
        return found, "" if found and not inline and not cited and _wire_envelope(raw_words) else " ".join(raw_words.split())

    def states(node: Any) -> bool:
        return isinstance(node, dict) and any(
            states(value) or (isinstance(value, str) and key not in _ANSWER_CODE_KEYS and key != "provider_name"
                              and " " in opened(value)[1])
            for key, value in fields(node))

    def walk(node: Any, speaker: str, history: bool, lists_are_history: bool, parent: int = -1,
             inline: bool = False, via: str = "") -> None:
        left[0] -= 1
        if left[0] <= 0:
            return
        if isinstance(node, list):
            for item in node:
                walk(item, speaker, history or lists_are_history, lists_are_history, parent, inline, "[]")
            return
        if not isinstance(node, (dict, str)):
            return
        node = {"": node} if isinstance(node, str) else node
        name = node.get("provider_name")
        speaker = (name.strip() or speaker) if isinstance(name, str) else speaker
        index, inner, sentences, codes, error_text, message = len(objects), [], [], [], [], ""
        for key, value in sorted(fields(node), key=lambda item: item[0] != "message"):  # its message leads
            if exclude_attempt_history and key in ("previous_errors", "attempts", "history"):
                continue
            if key in _ANSWER_CODE_KEYS:
                if isinstance(value, (str, int)) and not isinstance(value, bool) and str(value).strip():
                    codes.append(str(value).strip())
            elif isinstance(value, str) and key != "provider_name":
                documents, words = opened(value)
                if key == "message":
                    message = words
                elif words and key in ("", "detail", "raw"):
                    error_text.append((key, words))
                if " " in words or (words and key == "message"):  # a ``message`` is a sentence even as one word
                    sentences.append(words)
                inner.extend((document, None, embedded, key) for document, embedded in documents)
            elif isinstance(value, (dict, list)):
                inner.append((value, lists_are_history, inline, key))
        objects.append(AnswerObject(node, parent, speaker, history, tuple(sentences), tuple(codes),
                                    message, inline, via, tuple(error_text)))
        for value, rule, embedded, key in inner:  # an opened document applies the history rule to itself
            walk(value, speaker, history, states(value) if rule is None else rule, index, inline or embedded, key)

    raised, status = isinstance(source, BaseException), None
    for item in ((source, source.__cause__, getattr(source.__cause__, "__cause__", None)) if raised else (source,)):
        if raised and (item is None or isinstance(getattr(item, "problem", None), dict)):
            continue
        payload = provider_failure_payload(item) if raised else item
        top = payload["error"] if isinstance(payload, dict) and isinstance(payload.get("error"), (dict, str)) else payload
        prior_echo, validator_echo = validator_echo, False
        walk(top, "", False, states(top))
        if top is not payload:
            # A sibling can state another reason without changing the error's own code or fields.
            sibling = {k: payload[k] for k in (*_ANSWER_CODE_KEYS, "message", "detail")
                       if k in payload and (validator_echo or k == "detail" and isinstance(payload[k], str))}
            if isinstance(meta := payload.get("metadata"), dict) and (typed := {k: meta[k] for k in _ANSWER_CODE_KEYS if k in meta}):
                sibling["metadata"] = typed
            if sibling:
                walk(sibling, "", False, states(sibling))
            top = top if isinstance(top, dict) and "code" in top else sibling
        validator_echo |= prior_echo
        if not raised and isinstance(top, dict) and type(code := top.get("code")) is int and 100 <= code <= 599:
            status = code
    ordered = sorted(objects, key=lambda obj: obj.history)  # the current path first, then earlier attempts
    said = tuple(dict.fromkeys((o.speaker, text, o.history) for o in ordered for text in o.sentences))
    codes = tuple(dict.fromkeys((o.speaker, code, o.history) for o in ordered for code in o.codes))
    return ProviderAnswer(status, said, codes, tuple(objects), left[0] > 0, validator_echo)


def refusal_failure_payload(error: BaseException) -> Any:
    """Keep the full received provider error for accounting when the SDK exposes only its inner error."""
    if (response := getattr(error, "response", None)) is None:
        return provider_failure_payload(error)
    body = _plain(getattr(error, "body", None))
    if _unread_native_reply(response):
        error.refusal_envelope_conflict = True
        return body
    envelope = _received_failure_body(response)
    if not isinstance(envelope, dict):
        if envelope is response and not callable(getattr(response, "json", None)):
            return body
        import httpx
        from requests import Response as RequestsResponse
        # On these adapters decoded empty text comes from read bytes; an unread response never returns it.
        if (envelope == "" and isinstance(response, (httpx.Response, RequestsResponse))
                and response.status_code == 401 and response.content == b""
                and getattr(error, "status_code", None) in (None, 401) and body in (None, "", b"")):
            return ""  # Proves access refusal, not a bill.
        error.refusal_envelope_conflict = True
        return envelope if body is None and envelope is not response else body
    if getattr(error, "adapter_typed_body", False):
        return envelope  # a native adapter's typed reading of this same envelope (``llm_ollama._http_error``): no conflict
    if isinstance(body, dict) and "error" not in envelope and "usage" in envelope and "code" not in envelope:
        envelope = {"error": body.get("error", body), **envelope}
    if body and body != envelope and body != envelope.get("error") and not (
            isinstance(body, dict) and all(k in envelope and envelope[k] == v for k, v in body.items())):
        error.refusal_envelope_conflict = True
        if isinstance(body, dict) and _reply_shows_work(body):
            error.refusal_alternate_payload = envelope
            return body
        error.refusal_alternate_payload = body
    error.body = envelope
    return envelope


_METADATA_CARRIER_KEYS = ("metadata", "openrouter_metadata")


def _metadata_carriers(body: dict):
    return (body[key] for key in _METADATA_CARRIER_KEYS if isinstance(body.get(key), dict))


def _billing_reports(frames):
    """An SDK envelope and its fatal error can each carry part of one bill."""
    return [(node, total, raw if isinstance(raw := _plain(node.get("usage")), dict) else {})
            for body, sdk_total in frames if isinstance(body, dict)
            for node, total in ((body, sdk_total), (body.get("error"), None)) if isinstance(node, dict)]


class _FailureBill(NamedTuple):
    chosen: tuple[float, int] | None = None
    basis: str = ""
    invalid: bool = False
    confirmed_zero: bool = False
    disputed: bool = False
    partial_wallet: bool = False


def _reconcile_failure_price(reports, terminal_count, *, routing=(), provider="", prefer_standard=False,
                             strict_wallet=False, success_zero=None, receipt=None):
    """Terminal bills agree; older snapshots can be lower. Only AI/ML API can fill a missing bill from metadata."""
    hints = [(node, nested) for meta in (*routing, *(m for body, _, _ in reports for m in _metadata_carriers(body)))
             for node, nested in ((meta, False), (meta.get("usage"), True)) if isinstance(node, dict)]
    has_byok = (any(node.get("is_byok") is True for node, _ in hints)
                or any(body.get("is_byok") is True or raw.get("is_byok") is True for body, _, raw in reports))
    # Choose sources for the entire reply. A standard bill displaces AI/ML meta after finish, even on a cut.
    # On success only, either source displaces the retail alias. A zero must qualify in its own phase.
    retail = not (strict_wallet or has_byok or receipt and receipt.outer_byok)
    use_alias = retail and any(u.get("cost_usd") is not None for _, _, u in reports)
    if use_alias and (success_zero or prefer_standard):
        for i, (body, sdk, raw) in enumerate(reports):
            meta = aimlapi_reply_meta(body, provider, "usage", "usd_spent") if success_zero else None
            amount = reported_price(raw, body.get("total_cost_usd"), sdk, meta)[0]
            if amount is not None and (amount > 0 or (success_zero(i) if success_zero else i < terminal_count)):
                use_alias = not success_zero
                break
        else:
            prefer_standard = False
    chosen, basis, confirmed_zero = None, "", False
    meta_amounts = {provider_cost_value(aimlapi_reply_meta(body, provider, "usage", "usd_spent"))
                    for body, _, _ in reports[:terminal_count]} - {None} if provider == "aimlapi" else set()
    gateway_min = upstream_min = unlabelled_min = 0.0
    malformed = partial_wallet = False
    conflict = _FailureBill(invalid=True, disputed=True)
    sources = [(*report, use_alias) for report in reports]
    sources.extend((None, None, node, retail and nested and not success_zero) for node, nested in hints)
    for index, (body, sdk_total, raw, alias) in enumerate(sources):
        total = body.get("total_cost_usd") if body is not None else None
        meta = aimlapi_reply_meta(body, provider, "usage", "usd_spent") if not prefer_standard else None
        if success_zero and use_alias:  # An unlabelled retail upstream quote is no wallet bound.
            raw = {k: raw[k] for k in _PRICE_AMOUNTS if k in raw}
        price = _refusal_price(raw, total, sdk_total, byok_known=has_byok, meta=meta, use_alias=alias)
        if price.disagreement:
            return conflict
        gateway, upstream = price.byok_parts
        gateway_min, upstream_min = max(gateway_min, gateway or 0.0), max(upstream_min, upstream or 0.0)
        unlabelled_min = max(unlabelled_min, price.unlabelled_min)
        malformed |= price.malformed
        partial_wallet |= price.partial_wallet
        if price.total is None or body is None:
            unlabelled_min = max(unlabelled_min, price.total or 0.0)  # Metadata bounds, never supplies a bill.
            continue
        split = None not in price.byok_parts
        if index < terminal_count and price.total == 0:
            confirmed_zero |= split or any(provider_cost_value(v) == 0 for v in (
                total, sdk_total, raw.get("total_cost"), raw.get("total_cost_usd")))
        if chosen is None or (strict_wallet and not basis and index < terminal_count and split and price.total == chosen[0]):
            chosen, basis = (price.total, index), BYOK_COST_BASIS if split else ""
        elif price.total != chosen[0] and not (index >= terminal_count and price.total < chosen[0]):
            return conflict
    minimum = max(unlabelled_min, _byok_subtotal((gateway_min, upstream_min)))
    if chosen is not None and chosen[0] < minimum:
        return conflict
    if prefer_standard and (chosen is None or chosen[0] == 0 and chosen[1] >= terminal_count):
        bill = _reconcile_failure_price(reports, terminal_count, routing=routing, provider=provider,
                                        success_zero=success_zero, receipt=receipt)
        if bill.chosen is not None and bill.chosen[0] == 0 and bill.chosen[1] >= terminal_count:
            # The provisional zero cannot settle the fee or discharge the missing wallet share.
            return _FailureBill(invalid=True, disputed=partial_wallet)
        return bill
    disputed = (chosen is None and (partial_wallet or minimum > 0)) or (strict_wallet and has_byok and not basis)
    return _FailureBill(None if disputed else chosen, basis, malformed or disputed,
                        confirmed_zero or meta_amounts == {0.0}, disputed, partial_wallet)


def _confirmed_zero_bill(payload: Any, cost: Optional[float], final: bool) -> bool:
    reports = _billing_reports(((payload, None),)) if final and cost == 0 else []
    return bool(reports and _reconcile_failure_price(reports, len(reports)).confirmed_zero)


def reply_upstream(payload: Any, provider: str = "") -> Optional[str]:
    """The bounded serving label never becomes the accounting route."""
    if isinstance(payload, dict):
        return (_bounded_response_metadata_label(payload.get("provider"))
                or _bounded_response_metadata_label(aimlapi_reply_meta(payload, provider, "provider"))
                or _bounded_response_metadata_label(aimlapi_reply_meta(provider_body_error(payload), provider, "provider")))
    return None


def response_reported_price(payload: Any, usage: dict, response: Any = None, *, provider: str = ""):
    """The ledger and loop price the original reply before any lossy Chat projection."""
    from ouroboros.llm_stream import AssembledResponse, response_price_snapshot

    if isinstance(response, AssembledResponse) and (price := getattr(response, "stream_reply_price", None)) is not None:
        return price
    sdk_total = getattr(response, "total_cost_usd", None)
    prior = getattr(response, "stream_prior_usage", ()) if isinstance(response, AssembledResponse) else ()
    failed = _response_failed(payload)
    ordinary = not prior and not failed
    body = payload if isinstance(payload, dict) else {}
    if not failed and provider != "aimlapi":
        price = reported_price(usage, body.get("total_cost_usd"), sdk_total, envelope=body if ordinary else None)
        if ordinary or price[0] is not None and not any(response_price_snapshot(frame, usage_keys=_STANDARD_AMOUNTS)
                                                        for frame in prior):
            return (*price, False)
    # A usable completion's error sidecar is not its bill. SDK usage can exist without a body.
    reports = [(body, sdk_total, usage)] if ordinary else _billing_reports(((payload, sdk_total),))
    terminal_count = len(reports)
    reports.extend(_billing_reports((frame, None) for frame in reversed(prior)))
    bill = _reconcile_failure_price(reports, terminal_count, provider=provider, prefer_standard=ordinary and provider == "aimlapi",
                                    success_zero=None if failed else lambda i: i < terminal_count)
    if bill.chosen is None:
        return None, bill.invalid, "", bill.disputed
    cost, selected = bill.chosen
    if cost == 0 and not bill.confirmed_zero and (bill.invalid or (failed or selected >= terminal_count) and (
            stream_shows_work(stream_attempt_receipt(response)) or refusal_body_conflicts(payload, for_zero=True)
            or failed and selected >= terminal_count)):
        return None, True, "", not ordinary
    return cost, False, bill.basis, False


def search_failure_usage(error: BaseException, payload: Any, reported: Any, *, work_seen: bool):
    usage, cost, final = reported or usage_from_response(
        getattr(error, "response", None), payload=payload, provider="openai", provider_reported_cost_only=True)
    if cost is None and isinstance(getattr(error, "stream_usage", None), dict):
        usage, cost, final = usage_from_response({"usage": error.stream_usage}, provider="openai",
                                                provider_reported_cost_only=True)
    if not _confirmed_zero_bill(payload, cost, final) and cost == 0 and (
            work_seen or refusal_conflicts(error, check_stream_framing=False)):
        return usage, None, False
    return usage, cost, final


def typed_search_refusal(status, code, error_type) -> bool:
    """A provider rejection that precedes work, subject to this send's other evidence."""
    kinds = (code, error_type)
    if status == 429:
        return any(kind in ("rate_limit_exceeded", "rate_limit_error", "insufficient_quota") for kind in kinds)
    if status in (503, 529):
        return "overloaded_error" in kinds
    return status in (400, 401, 402, 403, 404, 422) and any(kind in (
        "invalid_request_error", "authentication_error", "invalid_api_key", "permission_error",
        "billing_error", "model_not_found", "not_found_error") for kind in kinds)


def _routing_shows_work(node: dict) -> bool:
    endpoints = node.get("endpoints")
    candidates = endpoints.get("available") if isinstance(endpoints, dict) else None
    return (any(node.get(key) for key in ("attempt", "attempts", "provider_name", "provider_code",
                                          "provider_error_code", "previous_errors"))
            or isinstance(candidates, list) and any(isinstance(row, dict) and row.get("selected") is True for row in candidates))


def _content_or_usage_shows_work(body: dict, raw: dict) -> bool:
    error = body.get("error", body)
    metadata = error.get("metadata") if isinstance(error, dict) else None
    if (body.get("output") or body.get("content") or body.get("status") in ("in_progress", "completed", "incomplete")
            or body.get("stop_reason") in ("end_turn", "stop_sequence", "pause_turn", "max_tokens", "tool_use", "refusal")
            or (isinstance(metadata, dict) and metadata.get("error_type") == "timeout")):
        return True
    choices = body.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if isinstance(choice, dict):
                finish = choice.get("finish_reason")
                if isinstance(finish, str) and (finish == "stop" or finish in (
                        OUTPUT_LIMIT_FINISH_REASONS | CONTENT_REFUSAL_FINISH_REASONS | TOOL_CALL_FINISH_REASONS
                        | INTERMEDIATE_FINISH_REASONS)):
                    return True
                message = choice.get("message") or choice.get("delta")
                if isinstance(message, dict) and any(value for key, value in message.items() if key != "role"):
                    return True
    # A completion charge or unreadable amount vetoes retry without pricing the attempt.
    return (any((amount := details.get("upstream_inference_completions_cost")) is not None and provider_cost_value(amount) != 0
                for node in (body, raw) if isinstance(details := node.get("cost_details"), dict))
            or provider_tool_work(raw) or not _reported_usage_empty(raw, _reported_token_usage(raw)))


def _reply_shows_work(body: dict, *, provider: str = "", quoted=None, for_zero=False) -> bool:
    reports = _billing_reports(((body, None),))
    bill = _reconcile_failure_price(reports, len(reports), provider=provider)
    return bill.invalid or bool(bill.chosen and bill.chosen[0] > 0) or any(
        _routing_shows_work(node) or _content_or_usage_shows_work(node, raw)
        or for_zero and (raw.get("is_byok") is True or node.get("is_byok") is True
                         or _bounded_response_metadata_label(node.get("provider")))
        or any((meta is not quoted and (_routing_shows_work(meta) or meta.get("raw") or meta.get("provider")))
               or (meta is quoted and (meta.get("previous_errors") or meta.get("attempts")))
               or for_zero and (meta.get("is_byok") is True or counts.get("is_byok") is True)
               or _content_or_usage_shows_work(meta, meta) or _content_or_usage_shows_work(meta, counts)
               for meta in _metadata_carriers(node)
               for counts in (meta["usage"] if isinstance(meta.get("usage"), dict) else {},))
        for node, _, raw in reports)


def quoted_replies(raw: Any, limit: int = _ANSWER_WALK_LIMIT) -> Optional[list]:
    """The replies a gateway quotes (``metadata.raw``): a JSON document or list, or SSE frames (the gateway can quote
    frame data without the final blank line); [] for prose, None if malformed, over ``limit``, wrong SSE event, or only [DONE]."""
    try:
        if isinstance(raw, str) and raw.lstrip().startswith(("{", "[")):
            raw = json.loads(raw)
        elif isinstance(raw, str):
            from itertools import islice
            from ouroboros.llm_stream import _SSEFrames

            events = list(islice(_SSEFrames().feed((raw + "\n\n").encode(), final=True), limit + 1))
            frames = [(event, json.loads(data)) for event, data in events if (event, data) != ("", "[DONE]")]
            if len(events) > limit or (events and not frames) or not all(isinstance(frame, dict) and (
                    event in ("", "message") or event == frame.get("type")) for event, frame in frames):
                return None
            return [frame for _, frame in frames]
    except (ValueError, RecursionError):
        return None
    replies = raw if isinstance(raw, list) else [raw]
    return replies if 0 < len(replies) <= limit and all(isinstance(reply, dict) for reply in replies) else None


def refusal_body_conflicts(body: Any, status: Optional[int] = None, *, provider: str = "", for_zero: bool = False,
                           validate_rejection=None) -> bool:
    if not isinstance(body, dict):
        return False
    error = node if isinstance(node := body.get("error", body), dict) else {}
    quoted = isinstance(metadata := error.get("metadata"), dict) and metadata.get("raw")
    # An attributed quote may prove a refused dispatch, but cannot establish a free one.
    if _reply_shows_work(body, provider=provider, quoted=metadata if quoted and not for_zero else None, for_zero=for_zero):
        return True
    code = error.get("code")
    body_status = error.get("status_code", code if type(code) is int and 100 <= code <= 599 else None)
    if body_status in (408, 504) or (status is not None and body_status is not None and status != body_status):
        return True
    if not quoted:
        return bool(validate_rejection and not validate_rejection(status or body_status, error))
    # Read each quoted JSON/SSE reply, not just the recognizable objects in a diagnostic excerpt.
    try:
        if not (replies := quoted_replies(quoted)) or not (answer := provider_answer(
                {"raw": replies}, include_request_echoes=True)).walk_complete:
            return True
    except (ValueError, RecursionError):
        return True
    outer_status = status or body_status
    rejected = False
    for obj in answer.objects[1:]:  # skip the synthetic root; its direct children are the quoted frames
        if _reply_shows_work(obj.value, provider=provider):
            return True
        native = obj.value.get("error")
        if obj.parent == 0 and obj.value != {"type": "ping"} and not (
                isinstance(native, dict) and obj.value.get("type") in (None, "error")):
            return True
        if not isinstance(native, dict):
            continue
        code = native.get("code")
        inner_status = native.get("status_code", code if type(code) is int else outer_status)
        if not (validate_rejection(inner_status, native) if validate_rejection else typed_search_refusal(inner_status, code, native.get("type"))):
            return True
        rejected = True
    return not rejected


def refusal_conflicts(source: Any, *, reported_cost: Optional[float] = None, check_stream_framing: bool = True,
                      retained_payload: Any = _UNREAD_PAYLOAD, for_zero: bool = False, validate_rejection=None) -> bool:
    """Contrary evidence on this send and its explicit causes; a rejection reader checks the received body."""
    if reported_cost is not None and reported_cost > 0:
        return True
    for_zero = for_zero or not check_stream_framing
    if not isinstance(source, BaseException):
        return refusal_body_conflicts(source, for_zero=for_zero, validate_rejection=validate_rejection)
    import httpx
    from ouroboros.llm_stream import AssembledResponse
    from ouroboros.transport_custody import is_pre_dispatch_transport_failure

    seen = set()
    current = source
    status_seen = None
    while isinstance(current, BaseException) and id(current) not in seen:
        seen.add(id(current))
        body = retained_payload if current is source and retained_payload is not _UNREAD_PAYLOAD else refusal_failure_payload(current)
        response = getattr(current, "response", None)
        native_cost = getattr(response, "total_cost_usd", None)
        if native_cost is not None and provider_cost_value(native_cost) != 0:
            return True
        status = getattr(current, "status_code", None)
        wire_status = getattr(response, "status_code", None)
        if getattr(current, "response_body_error", False) and type(wire_status) is int and 200 <= wire_status < 300:
            wire_status = None  # The HTTP success envelope does not override its body's error status.
        prior = getattr(current, "stream_prior_usage", None)
        if prior is None and isinstance(response, AssembledResponse):
            prior = getattr(response, "stream_prior_usage", None)
        receipt = stream_attempt_receipt(current)
        # An explicit Chat error can report zero even when its framing cannot
        # prove no generation. Only billing may inspect that narrower question.
        check_stream = check_stream_framing or prior is None or receipt.get("refusal_prior_work") is not False
        if (getattr(current, "refusal_envelope_conflict", False)
                or (check_stream and getattr(current, "processing_refusal_conflict", False))
                or (status is not None and wire_status is not None and status != wire_status)):
            return True
        capture = getattr(current, "physical_attempt_capture", None)
        state = getattr(capture, "state", None)
        capture_status = getattr(capture, "provider_status_code", None)
        if state == "dispatched" or (validate_rejection is None and state in ("settled", "unresolved") and not typed_search_refusal(
                capture_status, getattr(capture, "provider_code", None), getattr(capture, "provider_error_type", None))):
            return True
        status = status or wire_status or capture_status
        if status is not None:
            if status in (408, 504) or (status_seen is not None and status != status_seen):
                return True
            status_seen = status
        if (stream_shows_work(receipt) or receipt.get("generation_conflict") or receipt.get("generation_binding_error")
                or (check_stream and getattr(current, "stream_incomplete", False))
                or getattr(current, "receiver_abandoned", False)
                or getattr(current, "explicit_timeout", False) or getattr(current, "code", "") == "model_outcome_unknown"
                or (isinstance(current, (httpx.TransportError, TimeoutError)) and not is_pre_dispatch_transport_failure(current))):
            return True
        if refusal_body_conflicts(body, status, for_zero=for_zero, validate_rejection=validate_rejection) or _reply_shows_work({
            "openrouter_metadata": getattr(current, "openrouter_metadata", None),
        }, for_zero=for_zero) or any(_reply_shows_work(frame, for_zero=for_zero) for frame in (prior if prior is not None else (
                {"usage": getattr(current, "stream_usage", None)},))):
            return True
        current = current.__cause__
    return False


def processing_refusal_reason(provider, mode, status, body: Any) -> str:
    """The submitted tier and the provider's documented error identify a refusal, independently of cost."""
    native_error = body.get("error", body) if isinstance(body, dict) else None
    if not isinstance(native_error, dict):
        return ""
    if (provider == "anthropic" and mode == "fast" and status == 429
            and native_error.get("type") == "rate_limit_error"):
        return "capacity"
    elif provider in {"openai", "openrouter"} and mode in {"priority", "fast", "flex", "ultrafast"}:
        code = native_error.get("code")
        if mode == "flex" and status in {400, 429, 503} and code in ("resource_unavailable", "unsupported_service_tier"):
            return "capacity"
        elif status == 400:
            tier_param = native_error.get("param") == "service_tier"
            if code == "unsupported_service_tier" or (tier_param and code in ("unsupported_parameter", "unsupported_value")):
                return "unsupported"
    return ""


def typed_values(exc: Any, answer: ProviderAnswer) -> List[str]:
    """Current codes, first seen first: exception (alone for engine problems), outer-to-inner replies, then capture."""
    capture = getattr(exc, "physical_attempt_capture", None)
    values = (getattr(exc, "code", None), getattr(exc, "type", None), *answer.own_codes(),
              getattr(capture, "provider_code", None), getattr(capture, "provider_error_type", None))
    return list(dict.fromkeys(text for value in values if (text := str(value or "").strip())))


def _provider_exception_facts(exc: BaseException, *, payload=_UNREAD_PAYLOAD) -> Tuple[Optional[int], str, str, str]:
    response = getattr(exc, "response", None)
    status = getattr(exc, "status_code", None) or getattr(response, "status_code", None)
    try:
        status = int(status) if status is not None else None
    except (TypeError, ValueError, OverflowError):
        status = None
    if payload is _UNREAD_PAYLOAD:
        payload = provider_failure_payload(exc)
    error = payload.get("error") if isinstance(payload, dict) and isinstance(payload.get("error"), dict) else payload
    code, error_type, message = getattr(exc, "code", None), getattr(exc, "type", None), str(exc or "")
    if isinstance(error, dict):
        code, error_type = error.get("code", code), error.get("type", error_type)
        details = json.dumps(error, ensure_ascii=False, sort_keys=True, default=str)
        message = f"{message}; provider_error={details}" if message else details
    try:
        from ouroboros.observability import redact_projection
        message = str(redact_projection(message).value)
    except Exception:
        message = f"{type(exc).__name__}: provider error details unavailable"
    return status, str(code or ""), str(error_type or type(exc).__name__), message


def physical_failure_evidence(root, attempt_id: str, *, payload, exc=None, response=None, job_failure=False,
                              private_body=None) -> Optional[dict]:
    """Retain full failure source in private CAS and expose only structural facts.

    A returned reply is a failure exactly when the adapters find it no result (``_response_failed``: a provider error
    beside no usable completion, a Chat ``error`` finish; a Responses body as its adapter reads it, a typed refusal
    without a valid call included), even when its monetary evidence settles; a raised one marks ``stream_rejected``
    when its stream ended whole and was judged unusable, whatever it cost. A provider job's adapter has already judged
    its terminal state (``job_failure``). Retention failure leaves an explicit gap.
    """
    from ouroboros.credit_admission_evidence import create_refusal_fields
    from ouroboros.llm_stream import AssembledResponse
    from ouroboros.observability import write_blob
    from ouroboros.openai_responses import body_usability
    from ouroboros.transport_custody import attempt_custody_event_fields, stream_rejected_on_chain
    from ouroboros.zai_chat import private_batch_diagnostic

    if not isinstance(payload, dict) and callable(getattr(response, "json", None)):
        try:
            payload = response.json()
        except Exception:
            pass
    if exc is None and not job_failure and not (body_usability(payload) == "unusable" if responses_body(payload) else _response_failed(payload)):
        return None
    error = payload.get("error") if isinstance(payload, dict) and isinstance(payload.get("error"), dict) else {}
    status, code, error_type, _ = _provider_exception_facts(exc, payload=payload) if exc is not None else (
        getattr(response, "status_code", None), error.get("code"), error.get("type"), "")
    from ouroboros.route_health import extract_openrouter_attempts, extract_provider_words
    words = extract_provider_words(exc=exc, payload=payload)
    upstream = extract_openrouter_attempts(exc=exc, payload=payload)
    facts = {"stage": "response_body_error" if exc is None or getattr(exc, "response_body_error", False) else "raised_exception",
             "exception_type": type(exc).__name__ if exc is not None else None,
             "provider_status_code": status if isinstance(status, int) else None,
             "provider_code": int(code) if not private_batch_diagnostic(exc)
             and str(code).isascii() and str(code).isdigit() and len(str(code)) < 10 else None,
             "transport_cause_type": attempt_custody_event_fields(exc).get("transport_cause_type") if exc is not None else None,
             "stream_rejected": exc is not None and stream_rejected_on_chain(exc),
             **({"words": words} if words else {}), **({"upstream": upstream} if upstream else {})}
    facts.update(create_refusal_fields(exc, attempt_id))
    sdk_total = getattr(getattr(exc, "response", None), "total_cost_usd", None)
    alternate = getattr(exc, "refusal_alternate_payload", None)
    carrier = exc if exc is not None else response if isinstance(response, AssembledResponse) else None
    prior = getattr(carrier, "stream_prior_usage", None)
    try:
        facts["evidence_ref"] = write_blob(root, {"attempt_id": attempt_id, "body": payload if private_body is None else private_body,
            "exception_type": facts["exception_type"], "message": str(exc) if exc is not None else None,
            "provider_code": code, "provider_error_type": error_type,
            **({"reported_total_cost_usd": sdk_total} if sdk_total is not None else {}),
            **({"alternate_body": alternate} if alternate is not None else {}),
            **({"stream_prior_usage": prior} if prior is not None else {}),
            **({"stream_terminal_usage": exc.stream_terminal_usage} if getattr(exc, "stream_terminal_usage", None) else {}),
            "stream_usage": getattr(exc, "stream_usage", None),
            "stream_receipt": getattr(exc, "stream_receipt", None),
            "stream_evidence": getattr(exc, "stream_evidence", None)})
    except Exception as failure:
        facts["retention_gap"] = type(failure).__name__
    return facts
