"""Google's Gemini Chat endpoint and its own refusal of a tool-envelope cache marker (#5269).

#5269 reports HTTP 400 for ``cache_control`` on tool envelope 34 of 35 in Google's compatible Chat API
(https://ai.google.dev/gemini-api/docs/openai). Synthetic fixtures, not a captured reply, model the
matched diagnostic: ``Unknown name "cache_control" at 'tools[N]': Cannot find field.``, in an error
object or one-item array. The finalizer skips the marker for Google's own base URL,
and request-wire recovery reads this exact refusal, directly or forwarded whole by a gateway in
``error.metadata.raw``, to drop the tool-envelope marker once (``request_wire_recovery``).

This recognizes Google's answer and nothing else: every other wording, an unclear or contradictory
reason, or a reply showing started output (content, output tokens or completion charges)
is not this refusal and stays with the existing classifier. Message markers, a function parameter
named ``cache_control`` and price settlement are untouched here. Recheck if Google changes the route
or starts accepting the marker: a stale exception only forgoes tool caching on that endpoint.
"""

from __future__ import annotations

import json
import re
from typing import Any, Mapping
from urllib.parse import urlsplit

_REFUSAL = re.compile(r'(?:Invalid JSON payload received\. )?Unknown name "cache_control" at '
                      r"'tools\[(0|[1-9][0-9]*)\]': Cannot find field\.")
_CODES, _STATUSES = (None, 400, "400"), (None, "INVALID_ARGUMENT")
_INPUT_USAGE = {"prompt_tokens", "input_tokens", "total_tokens", "cost", "is_byok",
                "prompt_tokens_details", "input_tokens_details", "cost_details"}
_OUTPUT_USAGE = ("completion_tokens", "output_tokens", "completion_tokens_details", "output_tokens_details")


def google_chat_endpoint(base_url: Any) -> bool:
    """Google's documented Chat base URL (default HTTPS port, one trailing slash allowed)."""
    try:
        url = urlsplit(str(base_url or "").strip())
        return (url.scheme == "https" and url.hostname == "generativelanguage.googleapis.com"
                and url.port in (None, 443) and url.path.removesuffix("/") == "/v1beta/openai"
                and url.username is None and not (url.query or url.fragment))
    except ValueError:
        return False


def _zero(value: Any) -> bool:
    return value is None or (type(value) is int and value == 0)


def _no_output(usage: Any) -> bool:
    """Only a usage that proves nothing was generated; anything else is uncertainty, not a refusal."""
    if usage is None:
        return True
    if not isinstance(usage, dict) or set(usage) - _INPUT_USAGE - set(_OUTPUT_USAGE):
        return False
    cost_details = usage.get("cost_details")
    if cost_details is not None:
        if not isinstance(cost_details, dict):
            return False
        output_cost = cost_details.get("upstream_inference_completions_cost")
        if output_cost is not None and (type(output_cost) not in (int, float) or output_cost != 0):
            return False
    counts, details = _OUTPUT_USAGE[:2], _OUTPUT_USAGE[2:]
    prompt = usage.get("prompt_tokens", usage.get("input_tokens"))
    return (all(_zero(usage.get(key)) for key in counts)
            and usage.get("total_tokens") in (None, prompt)  # a larger total counts generated tokens
            and all(usage.get(key) is None or (isinstance(usage[key], dict) and all(map(_zero, usage[key].values())))
                    for key in details))


def _envelope(body: Any, extra: frozenset = frozenset()) -> dict | None:
    """One error object, alone or as a one-item array, carrying no output."""
    if isinstance(body, list) and len(body) == 1:
        body = body[0]
    if (not isinstance(body, dict) or not isinstance(body.get("error"), dict)
            or set(body) - {"error", "usage"} - extra or not _no_output(body.get("usage"))):
        return None
    return body["error"]


def _located(text: Any) -> str:
    match = _REFUSAL.fullmatch(text.strip()) if isinstance(text, str) else None
    return match[1] if match else ""


def _google_index(node: dict) -> str:
    """The tool index of Google's own refusal, or "" for any other or contradictory reason."""
    index = _located(node.get("message"))
    if (not index or set(node) - {"code", "message", "status", "details"}
            or node.get("code") not in _CODES or node.get("status") not in _STATUSES):
        return ""
    details = node.get("details")
    if details is None:
        return index
    fields = (f"tools[{index}]", f"tools[{index}].cache_control")
    agree = isinstance(details, list) and bool(details) and all(
        isinstance(detail, dict) and detail.get("@type") == "type.googleapis.com/google.rpc.BadRequest"
        and isinstance(detail.get("fieldViolations"), list) and bool(detail["fieldViolations"])
        and all(isinstance(v, dict) and v.get("field") in fields and _located(v.get("description")) == index
                for v in detail["fieldViolations"])
        for detail in details)
    return index if agree else ""


def _forwarded_index(node: dict) -> str:
    """A gateway's neutral error that carries Google's whole reply in ``metadata.raw``."""
    metadata = node.get("metadata")
    if (not isinstance(metadata, dict) or set(metadata) - {"raw", "provider_name"}
            or set(node) - {"code", "message", "metadata"} or node.get("code") not in _CODES):
        return ""
    raw = metadata.get("raw")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if len(raw) <= 65536 else None
        except (ValueError, RecursionError):
            return ""
    inner = _envelope(raw)
    if inner is None or node.get("message") not in (None, "Provider returned error", inner.get("message")):
        return ""
    return _google_index(inner)


def refused_tool_marker(error: Any, payload: Mapping[str, Any]) -> bool:
    """Google's pre-output HTTP 400 refusal of the marker on a tool envelope this very payload marked."""
    response = getattr(error, "response", None)
    if getattr(error, "status_code", None) != 400 or getattr(response, "status_code", None) != 400:
        return False
    if any(getattr(error, name, None) for name in ("stream_usage", "stream_prior_usage", "stream_evidence")):
        return False
    try:
        body = response.json()
    except Exception:
        return False
    node = _envelope(body, frozenset({"user_id"}))
    if node is None:
        return False
    index = _google_index(node) or _forwarded_index(node)
    tools, extra = payload.get("tools"), payload.get("extra_body")
    if not index or not isinstance(tools, list) or (
            isinstance(extra, Mapping) and "tools" in extra):  # the SDK merges extra_body last
        return False
    limit = str(len(tools))
    # _REFUSAL matches canonical decimal strings, so range-check before converting.
    if (len(index), index) >= (len(limit), limit):
        return False
    tool = tools[int(index)]
    return (isinstance(tool, dict) and isinstance(tool.get("function"), dict)
            and isinstance(tool.get("cache_control"), dict))
