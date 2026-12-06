"""OpenRouter dispatch endpoint, public identity, application attribution and its public Chat request policy."""

from __future__ import annotations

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
