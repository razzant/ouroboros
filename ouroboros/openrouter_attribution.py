"""OpenRouter dispatch endpoint, public identity and application attribution."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit

PUBLIC_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"  # Editable for the built-in connection only.
OPENROUTER_APP_URL = "https://ouroboros-agent.ai/"
OPENROUTER_APP_TITLE = "Ouroboros"
OPENROUTER_APP_CATEGORIES = ("personal-agent", "programming-app")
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


def is_public_openrouter_api(base_url: Any) -> bool:
    """Whether the URL identifies the public API namespace that owns catalog and billing facts."""
    text = str(base_url or "").strip()
    return (is_openrouter_endpoint(text) and "?" not in text and "#" not in text
            and urlsplit(text).path in {"/api/v1", "/api/v1/"})


def openrouter_capability_base_url(base_url: str) -> str:
    """Keep the legacy empty public fingerprint; other API namespaces have their own identity."""
    return "" if is_public_openrouter_api(base_url) else base_url


def is_openrouter_endpoint(base_url: Any) -> bool:
    """Whether a configured base URL is OpenRouter's own public HTTPS endpoint (no userinfo, default port)."""
    try:
        parts = urlsplit(str(base_url or "").strip())
        port = parts.port
    except ValueError:
        return False
    return (parts.scheme == "https" and parts.hostname == "openrouter.ai" and port in (None, 443)
            and "@" not in parts.netloc)
