"""OpenRouter dispatch endpoint, public identity, application attribution and its public Chat request policy."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Mapping
from urllib.parse import urlsplit

PUBLIC_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"  # Editable for the built-in connection only.
OPENROUTER_APP_URL = "https://ouroboros-agent.ai/"
OPENROUTER_APP_TITLE = "Ouroboros"
OPENROUTER_APP_CATEGORIES = ("personal-agent", "programming-app")
CONTEXT_COMPRESSION_OFF = ({"id": "context-compression", "enabled": False},)
INVALID_OPENROUTER_API_BASE = "invalid-openrouter-api-base"
OPENROUTER_APP_HEADERS = {
    "HTTP-Referer": OPENROUTER_APP_URL,
    "X-OpenRouter-Title": OPENROUTER_APP_TITLE,
    "X-OpenRouter-Categories": ",".join(OPENROUTER_APP_CATEGORIES),
}


def openrouter_base_url() -> str:
    """Read the built-in connection's dispatch endpoint, not an import-time copy."""
    return OPENROUTER_BASE_URL


def openrouter_connection_base_url(connection: str) -> str:
    return PUBLIC_OPENROUTER_BASE_URL if connection else openrouter_base_url()


def normalized_openrouter_api_base(base_url: str) -> str:
    """Secret-free absolute base with the path separator the OpenAI SDK uses when appending a resource."""
    import httpx

    text = str(base_url or "").strip()
    try:
        parts = urlsplit(text)
        if "?" in text or "#" in text or "@" in parts.netloc:
            return ""
        url = httpx.URL(text)
        if url.scheme not in {"http", "https"} or not url.host or url.userinfo:
            return ""
        path = url.raw_path
        return str(url.copy_with(raw_path=path if path.endswith(b"/") else path + b"/"))
    except (ValueError, httpx.InvalidURL):
        return ""


def is_public_openrouter_api(base_url: Any) -> bool:
    """Whether the URL identifies the public API namespace that owns catalog and billing facts."""
    text = str(base_url or "").strip()
    return (is_openrouter_endpoint(text) and "?" not in text and "#" not in text
            and urlsplit(text).path in {"/api/v1", "/api/v1/"})


def context_compression_fields(base_url: Any, body: Any) -> Dict[str, Any]:
    """Fields to merge into a public OpenRouter Chat body (#3578).

    https://openrouter.ai/docs/guides/features/message-transforms (read 2026-11-29) documented default
    compression on endpoints of 8,192 tokens or less and the plugin opt-out below. Without the opt-out the
    gateway can silently shorten the input. A change to the plugin contract could make the gateway reject
    the request. Wire tests check the body only; recheck with a synthetic over-window request if the
    contract changes or silent shortening recurs.
    """
    if not is_public_openrouter_api(base_url) or not isinstance(body, dict):
        return {}
    plugins = body.get("plugins") or []
    if isinstance(plugins, list) and not any(isinstance(plugin, dict) and plugin.get("id") == "context-compression"
                                             for plugin in plugins):
        return {"plugins": [*plugins, *(dict(plugin) for plugin in CONTEXT_COMPRESSION_OFF)]}
    return {}


def disable_context_compression(target: Mapping[str, Any], kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Keep the provider selection of the readiness probe and dedicated web-search call."""
    if target.get("provider") in ("openrouter", "openai-compatible"):
        apply_chat_compression_policy(target.get("base_url"), kwargs)
    return kwargs


def apply_chat_compression_policy(base_url: Any, kwargs: Dict[str, Any]) -> None:
    """The ordinary SDK Chat sends the public gateway's opt-out to that API namespace."""
    fields = context_compression_fields(base_url, kwargs.get("extra_body", {}))
    if fields:
        kwargs.setdefault("extra_body", {}).update(fields)


PDF_NATIVE_ENGINE = ({"id": "file-parser", "pdf": {"engine": "native"}},)


def apply_pdf_engine_policy(base_url: Any, kwargs: Dict[str, Any]) -> None:
    """A public OpenRouter Chat carrying a PDF (a ``file`` part) asks the gateway for the model's own file input.

    Without a named engine the gateway falls back to ``mistral-ocr`` ($2 per 1,000 pages) where a model has no
    file input (https://openrouter.ai/docs/guides/overview/multimodal/pdfs, read 2026-12-10): a charge nobody
    chose. What ``native`` does for such a model is not stated there; the route's answer is returned as is.
    Wire tests check the body only.
    """
    if not is_public_openrouter_api(base_url) or not any(
            isinstance(part, dict) and part.get("type") == "file"
            for message in kwargs.get("messages") or () if isinstance(message, dict)
            for part in (message["content"] if isinstance(message.get("content"), list) else ())):
        return
    plugins = kwargs.setdefault("extra_body", {}).setdefault("plugins", [])
    if isinstance(plugins, list) and not any(isinstance(plugin, dict) and plugin.get("id") == "file-parser"
                                             for plugin in plugins):
        plugins.extend(dict(plugin) for plugin in PDF_NATIVE_ENGINE)


def openrouter_capability_base_url(base_url: str) -> str:
    """Keep the legacy empty public fingerprint; other API namespaces have their own identity."""
    return "" if is_public_openrouter_api(base_url) else (
        normalized_openrouter_api_base(base_url) or INVALID_OPENROUTER_API_BASE)


def is_openrouter_endpoint(base_url: Any) -> bool:
    """Whether a configured base URL is OpenRouter's own public HTTPS endpoint (no userinfo, default port)."""
    try:
        parts = urlsplit(str(base_url or "").strip())
        port = parts.port
    except ValueError:
        return False
    return (parts.scheme == "https" and parts.hostname == "openrouter.ai" and port in (None, 443)
            and "@" not in parts.netloc)


# Soft discretionary OpenRouter routing preferences that sticky session_id can otherwise defeat.
# Hard filters (only/ignore/max_price/quantizations/zdr/data_collection) apply before stickiness,
# ``order`` overrides stickiness, and ``require_parameters``/``allow_fallbacks`` toggle across rounds.
_SOFT_ROUTING_KEYS = ("sort", "preferred_max_latency", "preferred_min_throughput")


def openrouter_session_key(
    base: str,
    *,
    connection: str = "",
    service_tier: str = "",
    provider_routing: Any = None,
) -> str:
    """Fold serving determinants into OpenRouter's sticky ``session_id``.

    Returns ``base`` byte-identical when on built-in OpenRouter with omitted tier and no soft
    ranking (zero cold-cache churn on upgrade). Otherwise hashes ``base``, named connection,
    wire ``service_tier``, and soft ranking (absent ``order``) into a bounded key.
    """
    seed = str(base or "").strip()
    if not seed:
        return ""
    conn = str(connection or "").strip()
    tier = str(service_tier or "").strip()
    soft: Dict[str, Any] = {}
    if isinstance(provider_routing, Mapping) and "order" not in provider_routing:
        for key in _SOFT_ROUTING_KEYS:
            if key in provider_routing and provider_routing[key] is not None:
                soft[key] = provider_routing[key]
    if not conn and not tier and not soft:
        return seed
    soft_json = json.dumps(soft, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str) if soft else ""
    digest = hashlib.sha256(f"{seed}\0conn={conn}\0tier={tier}\0soft={soft_json}".encode("utf-8")).hexdigest()[:32]
    return f"ouroboros-session-{digest}"


def seal_openrouter_session_id(target: Mapping[str, Any], payload: Dict[str, Any]) -> None:
    """Recompute ``extra_body.session_id`` on an OpenRouter payload from ``target['openrouter_session_base']``."""
    from ouroboros.provider_models import parse_model_route
    from ouroboros.transport_custody import sealed_provider_routing, submitted_processing_mode

    extra = payload.get("extra_body")
    base = str(target.get("openrouter_session_base") or "").strip()
    if not isinstance(extra, dict) or not base or not extra.get("session_id"):
        return
    route = parse_model_route(str(target.get("usage_model") or ""))
    conn = route.connection if route.valid and route.kind == "openrouter" else ""
    tier = submitted_processing_mode(dict(target), payload)
    extra["session_id"] = openrouter_session_key(
        base, connection=conn, service_tier=tier, provider_routing=sealed_provider_routing(payload),
    )
