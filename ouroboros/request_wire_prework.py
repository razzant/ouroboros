"""Evidence that a received Chat refusal cannot justify a new physical send.

Wire repair and transient rerouting need to know whether this attempt did work,
not whether a router selected an upstream or a price can be inferred as zero.
Billing, key waits and processing tiers retain their own stronger contracts.
"""
from __future__ import annotations

import json
import re
from typing import Any

from ouroboros import _usage_response as usage
from ouroboros.transport_custody import returned_refusal_conflicts

FIELD_PATH = r"[a-z_][a-z0-9_]*(?:\[-?[0-9]+\]|\.[a-z0-9_]+)*"
# The first field these diagnostic envelopes name, never a field in echoed input.
_LEADING_FIELD = re.compile(
    rf"^(?:the )?(?:unrecognized request argument supplied:\s*|"
    rf"(?:(?:unknown|unsupported|invalid) )?(?:parameter|field)[:\s]+)?['\"`]?({FIELD_PATH})(?![\w\[\]-]|\.[\w.])")
_LITELLM_PATH = re.compile(
    rf"^litellm\.badrequesterror:\s*(?:openaiexception\s*-\s*)?"
    rf"(?:unknown|unsupported) parameter:\s*['\"`]({FIELD_PATH})['\"`]")
# Match the whole diagnostic: generic "invalid request" text alone names no field.
_UNSUPPORTED_HINT = re.compile(r"^invalid request:\s*['\"`]?(cache_control)['\"`]? is not supported\.?$")
_PYDANTIC_LOC = re.compile(
    r"^\[\{['\"]type['\"]:\s*['\"](?:extra_forbidden|string_type)['\"],\s*['\"]loc['\"]:\s*\(([^()]{1,200})\)")


def diagnostic_field_path(message: str) -> str:
    """Read the field of a leading diagnostic, including LiteLLM and serialized Pydantic errors."""
    if match := _PYDANTIC_LOC.match(message):
        parts = [part.strip().strip("'\"") for part in match[1].split(",")]
        if all(re.fullmatch(r"[a-z_]+|-?[0-9]{1,9}", part) for part in parts) and len(
                re.findall(r"['\"]loc['\"]\s*:", message)) == 1:
            return ".".join(parts)
        return ""
    if found := _LITELLM_PATH.match(message) or _UNSUPPORTED_HINT.match(message) or _LEADING_FIELD.match(message):
        return found[1]
    return ""


def string_refusal_path(message: str, typed: str = "") -> str:
    """The one path a typed Pydantic ``string_type`` refusal names: its ``param``, FastAPI ``detail`` location or
    leading serialized ``loc``; never prose, a second location, echoed input or a ``param`` its ``loc`` contradicts."""
    head = re.split(r"['\"]input['\"]|\binput:", message, maxsplit=1)[0]
    if ("string_type" not in head and "input should be a valid string" not in head) or len(
            re.findall(r"['\"]loc['\"]", message)) > 1:
        return ""
    stated = diagnostic_field_path(message) if _PYDANTIC_LOC.match(message) else ""
    paths = {re.sub(r"\[(\d+)\]", r".\1", path).removeprefix("body.").removesuffix(".str")
             for path in (typed, stated) if path}
    return (typed or stated).removeprefix("body.") if len(paths) == 1 else ""


def _output_billed(raw: dict) -> bool:
    """An upstream's completion charge (OpenRouter ``cost_details``) bills generated output with no total
    reported; a zero one, as on a prompt-only refusal, does not. Unknown amounts count as charged."""
    details = raw.get("cost_details")
    amount = details.get("upstream_inference_completions_cost") if isinstance(details, dict) else None
    return amount is not None and usage.provider_cost_value(amount) != 0


def _received_work(body: Any, provider: str = "") -> bool:
    """Read actual bills, tokens and content, including in a gateway's quoted reply. The physical attempt's
    provider reads a route-owned bill as billing does (AI/ML API ``meta.usage.usd_spent``)."""
    pending = [body]
    left = usage._ANSWER_WALK_LIMIT
    while pending:
        if left <= 0:
            return True  # unresolved remainder, not evidence of an empty reply
        left -= 1
        node = pending.pop()
        if isinstance(node, str):
            text = node.lstrip()
            if text.startswith(("data:", "event:")):
                return True  # quoted stream framing is not a request-schema refusal
            if text.startswith(("{", "[")):
                try:
                    pending.append(json.loads(text))
                except (ValueError, RecursionError):
                    return True
        elif isinstance(node, list):
            if len(node) > left:
                return True
            pending.extend(node)
        elif isinstance(node, dict):
            reports = usage._billing_reports(((node, None),))
            bill = usage._reconcile_failure_price(reports, len(reports), provider=provider)
            if bill.invalid or (bill.chosen and bill.chosen[0] > 0):
                return True
            for frame, _, tokens in reports:
                if any(_output_billed(raw) or usage._content_or_usage_shows_work(frame, raw)
                       for raw in (tokens, frame)):
                    return True
                for meta in usage._metadata_carriers(frame):
                    pending.extend(meta[key] for key in ("raw", "attempt", "attempts") if meta.get(key))
                    pending.append({key: value for key, value in meta.items() if key not in {
                        "raw", "attempt", "attempts", "metadata", "openrouter_metadata"}})
    return False


def returned_retry_conflicts(body: Any, response: Any, capture: Any, provider: str = "") -> bool:
    """The response's own assembly and SDK bill can carry work outside its error node; its body is read
    on the captured physical attempt's route."""
    receipt = usage.stream_attempt_receipt(response)
    cost = getattr(response, "total_cost_usd", None)
    return bool((cost is not None and usage.provider_cost_value(cost) != 0)
                or (receipt and returned_refusal_conflicts(capture, {"_stream_receipt": receipt}, None))
                or _received_work(body, str(getattr(capture, "provider", "") or provider)))


def _status_conflicts(status: int | None, response: Any, body: Any) -> bool:
    error = body.get("error", body) if isinstance(body, dict) else None
    seen = {status, getattr(response, "status_code", None)}
    if isinstance(error, dict):
        for key in ("code", "status_code", "status"):
            code = str(error.get(key, ""))
            if re.fullmatch(r"[45][0-9]{2}", code):
                seen.add(int(code))
    seen = {code for code in seen if type(code) is int and code >= 400}
    return len(seen) > 1 and not seen <= {400, 422}  # common compatibility wrappers disagree on these two spellings


def raised_retry_conflicts(error: BaseException, status: int | None) -> bool:
    """A read HTTP refusal may be plain text; lost custody or disagreeing bodies cannot authorize repair."""
    current: BaseException | None = error
    seen: set[int] = set()
    provider = ""
    while current is not None:
        if id(current) in seen or len(seen) >= 8:
            return True
        seen.add(id(current))
        response = getattr(current, "response", None)
        capture = getattr(current, "physical_attempt_capture", None)
        provider = str(getattr(capture, "provider", "") or provider)  # a cause is read on its wrapper's route
        if (any(getattr(current, flag, False) for flag in ("stream_incomplete", "processing_refusal_conflict",
                "model_output_received", "receiver_abandoned", "explicit_timeout"))
                or getattr(current, "code", "") == "model_outcome_unknown"
                or (capture is not None and (not status or getattr(capture, "state", None) == "dispatched"))):
            return True
        sdk_body = getattr(current, "body", None)
        body = usage.refusal_failure_payload(current)
        if getattr(current, "refusal_envelope_conflict", False):
            # The SDK marks a plain or list reply as a conflict even when it kept
            # the whole read body. Disagreement and unread HTTP bodies still hold.
            received = usage._received_failure_body(response) if response is not None else None
            matching_plain = isinstance(sdk_body, str) and isinstance(received, str) and sdk_body.strip() == received.strip()
            if (not isinstance(received, (str, list)) or not received
                    or (sdk_body is not None and sdk_body != received and not matching_plain)
                    or getattr(current, "refusal_alternate_payload", None) is not None):
                return True
            body = received
        if (_status_conflicts(status, response, body) or usage.stream_attempt_receipt(current)
                or returned_retry_conflicts(body, response, capture, provider)
                or any(_received_work(frame, provider)
                       for frame in (getattr(current, "stream_prior_usage", None) or ()))
                or _received_work({"usage": getattr(current, "stream_usage", None)}, provider)):
            return True
        current = current.__cause__
    return False
