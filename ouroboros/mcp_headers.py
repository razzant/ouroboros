"""Literal HTTP headers of configured MCP servers: validation, masks and restoration.

An HTTP/SSE server may carry an optional ``headers`` map of ``{name: value}``.
Values are sent exactly as written (no scheme is added or removed), only to
the configured origin, and Settings protects every value whatever its header
name: passive projections emit one placeholder per value, and only the exact
placeholder of the one saved server with the same identity and the same
case-insensitive header name restores a saved value. That is a display and
forwarding policy, not a text filter: a value may be ``7`` or ``en``, so
results, descriptions, errors and logs are never searched for header values,
and a server's echo of one stays visible (the legacy token is still redacted).
An empty value is kept in the configuration but is not sent. The legacy ``auth_header``/``auth_token`` pair keeps its own storage and
prefix mask; the Settings editor shows it as one more header row without
rewriting it. A header that the active legacy pair also sets is a
configuration error, never a silent precedence.

``***set***`` (``CONFIGURED_SECRET_PLACEHOLDER``) is the Settings-wide "keep
the saved value" marker, so it cannot itself be stored as a header value: the
editor and the import preview refuse it as a literal, and an API caller that
sends it under an unchanged name keeps the saved value.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Mapping

from ouroboros.secret_masking import CONFIGURED_SECRET_PLACEHOLDER

HEADER_VALUE_PLACEHOLDER = CONFIGURED_SECRET_PLACEHOLDER
HEADER_NAME_RE = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
_VALUE_RE = re.compile(r"^[\x20-\x7e]*$")  # printable ASCII: no control or non-ASCII bytes


def validate_headers(value: Any, *, legacy_header: str = "Authorization", legacy_token: str = "") -> Dict[str, str]:
    """Return the literal header map or raise ``ValueError`` naming the problem.

    Messages name a header only when its name is a valid token and never repeat
    a value, so a misplaced credential is not echoed into a status row.
    """
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("headers must be an object of header names and string values")
    seen: Dict[str, str] = {}
    for position, (name, item) in enumerate(value.items(), start=1):
        if not isinstance(name, str) or not HEADER_NAME_RE.fullmatch(name):
            raise ValueError(f"header #{position} name is not a single HTTP header token")
        if not isinstance(item, str):
            raise ValueError(f"header {name!r} value must be a string")
        if not _VALUE_RE.fullmatch(item):
            raise ValueError(f"header {name!r} value must be printable ASCII without control characters")
        if item != item.strip():
            raise ValueError(f"header {name!r} value must not start or end with whitespace")
        folded = name.casefold()
        if folded in seen:
            raise ValueError(f"header names {seen[folded]!r} and {name!r} differ only by case; keep one")
        seen[folded] = name
    legacy = str(legacy_header or "Authorization").casefold()
    if str(legacy_token or "").strip() and value.get(seen.get(legacy, "")):
        raise ValueError(
            f"header {seen[legacy]!r} is also set by the legacy auth token; clear the legacy "
            "Auth token or remove the header")
    return dict(value)


def mask_headers(value: Any) -> Any:
    """Passive projection: names stay, every nonempty or malformed value is a placeholder."""
    if isinstance(value, dict):
        return {name: "" if item == "" else HEADER_VALUE_PLACEHOLDER for name, item in value.items()}
    return value if value is None else HEADER_VALUE_PLACEHOLDER


def holds_placeholder(value: Any) -> bool:
    """Whether a projected ``headers`` value carries a placeholder only restoration may resolve."""
    if isinstance(value, dict):
        return any(item == HEADER_VALUE_PLACEHOLDER for item in value.values())
    return value == HEADER_VALUE_PLACEHOLDER


def find_saved_header(saved: Any, name: str) -> tuple[str, Any]:
    """``(status, value)`` of one saved header: found, missing, ambiguous or malformed."""
    if not isinstance(saved, dict):
        return "malformed", None
    folded = str(name or "").casefold()
    matches = [key for key in saved if isinstance(key, str) and key.casefold() == folded]
    if len(matches) != 1:
        return ("ambiguous" if matches else "missing"), None
    return "found", saved[matches[0]]


class MCPHeaderPlaceholderUnmatched(ValueError):
    """A masked header value without exactly one saved value to restore."""

    code = "MCP_HEADER_REENTER"


def restore_headers(incoming: Any, saved_server: Mapping[str, Any], *, server_id: str) -> Any:
    """Replace exact placeholders with the saved values of the same server identity.

    ``saved_server`` is the one saved server with this identity (empty when
    there is none). A placeholder under a header name that server does not
    carry exactly once is refused, so a credential never moves to another name.
    """
    saved = saved_server.get("headers")
    if incoming == HEADER_VALUE_PLACEHOLDER:
        if saved is not None and not isinstance(saved, dict):
            return saved  # the whole-map placeholder of a malformed saved value
        raise MCPHeaderPlaceholderUnmatched(
            f"MCP_HEADER_REENTER: server {server_id!r} has no saved headers to keep; enter its "
            "headers again. Nothing was saved.")
    if not isinstance(incoming, dict):
        return incoming
    out: Dict[str, Any] = {}
    for name, item in incoming.items():
        if item != HEADER_VALUE_PLACEHOLDER:
            out[name] = item
            continue
        status, value = find_saved_header(saved, name)
        if status != "found":
            reason = ("several saved headers match it case-insensitively" if status == "ambiguous"
                      else "it is not saved under that name for this server")
            label = repr(name) if isinstance(name, str) and HEADER_NAME_RE.fullmatch(name) else "(invalid name)"
            raise MCPHeaderPlaceholderUnmatched(
                f"MCP_HEADER_REENTER: the masked value of header {label} on server {server_id!r} "
                f"cannot be kept because {reason}. Enter the value again (or restore the original "
                "header name and server ID). Nothing was saved.")
        out[name] = value
    return out


def _header_selection(row: Mapping[str, Any]) -> tuple:
    """The fields that decide which headers one entry sends."""
    return (row.get("headers"), str(row.get("transport") or "streamable_http").strip().lower(),
            str(row.get("auth_header") or "Authorization").strip(), str(row.get("auth_token") or "").strip())


def validate_changed_headers(incoming: Any, current: Any) -> None:
    """Validate newly authored header settings, not unrelated legacy damage.

    A save can round-trip a malformed saved map untouched. Editing its map,
    transport or legacy pair is the point at which the header contract applies.
    """
    from ouroboros.mcp_client import raw_server_id

    saved: Dict[str, list] = {}
    for entry in current if isinstance(current, list) else []:
        if raw_server_id(entry):
            saved.setdefault(raw_server_id(entry), []).append(entry)
    for entry in incoming if isinstance(incoming, list) else []:
        if not isinstance(entry, dict) or "headers" not in entry:
            continue
        matches = saved.get(raw_server_id(entry), [])
        old = matches[0] if len(matches) == 1 else {}
        if old and _header_selection(entry) == _header_selection(old):
            continue
        headers = validate_headers(entry["headers"],
                                   legacy_header=str(entry.get("auth_header") or "Authorization").strip(),
                                   legacy_token=entry.get("auth_token", ""))
        if str(entry.get("transport") or "streamable_http").strip().lower() == "stdio" and headers:
            raise ValueError("headers are unsupported for stdio")


# The origin guard: every saved credential stays on the configured origin (`06-5-planning-memory-and-skills.md`).
class MCPRedirectRefused(RuntimeError):
    """A request that would carry saved credentials to another origin; it was never sent."""

    code = "MCP_REDIRECT_REFUSED"


def _origin(url: Any) -> tuple:
    """``(scheme, host, port)`` with the scheme's default port made explicit."""
    import httpx

    parsed = url if isinstance(url, httpx.URL) else httpx.URL(str(url))
    return parsed.scheme, parsed.host, parsed.port or {"http": 80, "https": 443}.get(parsed.scheme, 0)


def _origin_text(origin: tuple) -> str:
    """An origin for messages: never userinfo, path or query."""
    scheme, host, port = origin
    shown = f"[{host}]" if ":" in host else host
    return f"{scheme}://{shown}" + ("" if port == {"http": 80, "https": 443}.get(scheme) else f":{port}")


def reads_trust(cfg: Any) -> bool:
    """Whether a server's connections and its sign-in verify TLS with the owner's Extra certificate bundle: an
    HTTP/SSE server at an ``https`` address. A plain ``http`` address (a loopback server, say) never reads the file;
    an HTTPS redirect from it keeps httpx's own trust. The scheme is read as the row's address was admitted
    (``mcp_client._validate_url``): a host that later fails to connect never fails this question."""
    import urllib.parse

    return cfg.transport in ("streamable_http", "sse") and urllib.parse.urlparse(str(cfg.url)).scheme == "https"


class _CredentialOriginGuard:
    """One connection's HTTP client factory: saved credentials stay on the configured origin.

    The SDK (mcp>=1.30) follows a redirect itself only within the endpoint's
    origin, but it counts ``http`` → ``https`` on default ports as the same
    origin, and an SSE message POST whose redirect it leaves unfollowed fails
    only by its tool timeout. While the server carries credentials, a redirect
    response that points to a different scheme, host or port is refused when it
    arrives, and a request hook stops any request to another origin before it is
    sent; requests on the configured origin, same-origin redirects included, are
    unchanged. A server without credentials keeps the SDK's redirect behavior: a
    stored sign-in bearer (``mcp_oauth``) is attached only on the configured
    origin and is ``Authorization``, which the HTTP client drops when a redirect
    leaves it. The SDK factory keeps its timeouts and the transport keeps the
    client's lifetime. A pinned read refuses redirects even with no credentials;
    an SSE session may still post to its negotiated path on the configured
    origin. ``trust`` is httpx's own trust plus the owner's Extra
    certificate bundle (``net_transport.extra_ca_context``), read once per
    connection where ``reads_trust``: without it the SDK factory runs unchanged;
    with it the factory's own construction gains only that ``verify`` context
    (certificate and hostname checks stay on). A file that cannot serve refuses
    the connection before any request.
    """

    def __init__(self, cfg: Any, *, pinned: bool = False) -> None:  # an MCPServerConfig
        from ouroboros.net_transport import ExtraCaBundleError, extra_ca_context

        self.cfg, self.refusal, self.pinned = cfg, None, pinned
        try:
            self.trust = extra_ca_context() if reads_trust(cfg) else None
        except ExtraCaBundleError as refused:
            refused.mcp_unsent_joined = True  # refused before any transport exists: a proven no-send
            raise

    def client(self, headers: Any = None, timeout: Any = None, auth: Any = None) -> Any:
        from mcp.shared import _httpx_utils as sdk  # the SDK's default factory

        if self.trust is None:
            client = sdk.create_mcp_http_client(headers=headers, timeout=timeout, auth=auth)
        else:  # the factory takes no ``verify``: its construction (mcp 1.30), plus the trust context
            import httpx

            kwargs: dict = {"timeout": httpx.Timeout(sdk.MCP_DEFAULT_TIMEOUT, read=sdk.MCP_DEFAULT_SSE_READ_TIMEOUT)
                            if timeout is None else timeout, "verify": self.trust}
            kwargs.update({key: value for key, value in (("headers", headers), ("auth", auth)) if value is not None})
            client = httpx.AsyncClient(**kwargs)
        if self.pinned or self.cfg.carries_credentials():
            expected = _origin(self.cfg.url)

            async def refuse(actual: tuple) -> None:
                reason = ("A pinned read cannot follow a redirect or contact a different origin" if self.pinned
                          else "Saved headers go only to the configured origin (scheme, host and port)")
                self.refusal = MCPRedirectRefused(
                    f"MCP_REDIRECT_REFUSED: server {self.cfg.id!r} at {_origin_text(expected)} redirected a "
                    f"request to {_origin_text(actual)}. {reason}, so that request was stopped before it was sent. "
                    "If the service has moved, "
                    "enter its new address as the Server URL.")
                # Ending the connection fails the pending session call now; an
                # SSE message POST would otherwise wait for its tool timeout.
                await client.aclose()
                raise self.refusal

            async def stay_on_origin(request: Any) -> None:
                if _origin(request.url) != expected:
                    await refuse(_origin(request.url))

            async def redirect_stays_on_origin(response: Any) -> None:
                if response.has_redirect_location:
                    target = _origin(response.request.url.join(response.headers["Location"]))
                    if self.pinned or target != expected:
                        await refuse(target)

            client.event_hooks["request"].append(stay_on_origin)
            client.event_hooks["response"].append(redirect_stays_on_origin)
        return client


origin_of = _origin  # public spelling for mcp_oauth
