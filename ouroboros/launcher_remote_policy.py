"""OS-agnostic validation, WebKit allowlist rules, and origin policies for macOS remote server view.

Contains zero AppKit/WebKit imports so every security and isolation rule can be tested
directly on any platform and shared with the native controller in ``launcher_remote_view.py``.
"""

from __future__ import annotations

import ipaddress
import re
import threading
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

PROJECT_ENTRY_PATH = "/static/project-entry-v1.html"
BOOT_PARAM_PROJECT = "ouro_project"
BOOT_PARAM_ROOM = "ouro_room"
BOOT_PARAM_SCOPE = "ouro_scope"
BOOT_PARAM_NEW_PROJECT = "ouro_new_project"
_BOOT_PARAMS = frozenset({BOOT_PARAM_PROJECT, BOOT_PARAM_ROOM, BOOT_PARAM_SCOPE, BOOT_PARAM_NEW_PROJECT})

_PROJECT_ID_RE = re.compile(r"\A[a-z0-9_](?:[a-z0-9_.-]{0,62}[a-z0-9_])?\Z", re.ASCII)
_RESERVED_PROJECT_STEMS = frozenset(
    {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
)
_SCOPE_HEX_RE = re.compile(r"\A[0-9a-f]{16}\Z", re.ASCII)
MAX_SAFE_ROOM_ID = (1 << 53) - 1  # JS Number.MAX_SAFE_INTEGER (9007199254740991, 16 ASCII digits)
_ASCII_POSITIVE_INT_RE = re.compile(r"\A[1-9][0-9]{0,15}\Z", re.ASCII)
_MAX_LABEL_LENGTH = 80
_NS_URL_ERROR_CANCELLED = -999
_WK_ERROR_FRAME_LOAD_INTERRUPTED = 102
_INLINE_DATA_TYPES = ("image", "font", "media", "style-sheet", "svg-document")
_REGEX_SPECIALS = re.compile(r"([.\\+*?^$()\[\]{}|])")
_AUTH_PATH_PREFIXES = ("/auth", "/login", "/signin", "/sign-in", "/oauth", "/oauth2", "/sso")
_SAFE_HISTORY_METHODS = frozenset({"", "GET", "HEAD"})
RULE_LIST_ID = "ouroboros-server-view"  # one compiled slot, never looked up by name
WK_NAV_TYPES = {0: "link_activated", 1: "form_submitted", 2: "back_forward", 3: "reload", 4: "form_resubmitted"}


class MainThreadCallTimeout(TimeoutError):
    """Typed timeout distinguishing an aborted queued AppKit call from one already running."""

    def __init__(self, message: str, *, started: bool) -> None:
        super().__init__(message)
        self.started = bool(started)


def empty_remote_status(supported: bool, ready: bool) -> dict[str, Any]:
    return {
        "supported": supported, "ready": ready, "open": False, "active": False, "phase": "",
        "origin": "", "host": "", "entry_url": "", "requested_entry_url": "",
        "requested_kind": "", "current_kind": "", "label": "", "project_id": "",
    }


def timeout_response(exc: MainThreadCallTimeout, *, action_label: str) -> dict[str, Any]:
    if exc.started:
        return {
            "ok": False, "unsupported": False, "reason": "ui_thread_in_progress",
            "started": True, "unconfirmed": True,
            "error": f"The macOS UI thread started {action_label} and is still finishing; check its status.",
        }
    return {
        "ok": False, "unsupported": False, "reason": "ui_thread_timeout", "started": False,
        "error": f"Timed out before the macOS UI thread started {action_label}.",
    }


def clean_label(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()[:_MAX_LABEL_LENGTH]


def is_loopback_host(hostname: Any) -> bool:
    """True only for localhost, ::1, or an actual IPv4 127.0.0.0/8 literal."""
    host = str(hostname or "").strip().lower()
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        return bool(ipaddress.ip_address(host).is_loopback)
    except ValueError:
        return False


def format_host(hostname: str, port: int, scheme: str) -> str:
    host = hostname.lower()
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    default_port = 443 if scheme == "https" else 80
    return host if port == default_port else f"{host}:{port}"


def format_origin(scheme: str, hostname: str, port: int) -> str:
    return f"{scheme}://{format_host(hostname, port, scheme)}"


def parse_origin_key(raw_url: Any) -> Optional[tuple[str, str, int]]:
    """Canonical ``(scheme, hostname_lower, effective_port)`` for credential-free http(s) URLs."""
    text = str(raw_url or "").strip()
    if not text:
        return None
    try:
        parsed = urllib.parse.urlsplit(text)
    except ValueError:
        return None
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https") or parsed.username is not None or parsed.password is not None:
        return None
    hostname = (parsed.hostname or "").lower()
    if not hostname:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    effective_port = port if port is not None else (443 if scheme == "https" else 80)
    return (scheme, hostname, effective_port) if 1 <= effective_port <= 65535 else None


def sanitize_url_for_log(raw_url: Any) -> str:
    """Redact credentials, query parameters, and fragments before logging or showing errors."""
    text = str(raw_url or "").strip()
    if not text:
        return "<empty>"
    try:
        parsed = urllib.parse.urlsplit(text)
    except ValueError:
        return "<malformed>"
    scheme = (parsed.scheme or "").lower()
    if scheme == "about":
        return f"about:{parsed.path or ''}"
    if scheme not in ("http", "https", "ws", "wss"):
        return f"{scheme or 'unknown'}://<redacted>"
    hostname = (parsed.hostname or "").lower()
    if not hostname:
        return f"{scheme}://<invalid>"
    try:
        port = parsed.port
    except ValueError:
        return f"{scheme}://<invalid>"
    default_port = 443 if scheme in ("https", "wss") else 80
    effective_port = port if port is not None else default_port
    host = format_host(hostname, effective_port, "https" if scheme in ("https", "wss") else "http")
    return f"{scheme}://{host}{parsed.path or '/'}"


def is_valid_explicit_project_id(value: Any) -> bool:
    if not isinstance(value, str) or not value or value != value.strip() or len(value) > 64:
        return False
    return bool(_PROJECT_ID_RE.match(value)) and value.split(".", 1)[0] not in _RESERVED_PROJECT_STEMS


def parse_project_room_id(value: Any) -> int:
    """Normalize room id to the JS safe positive integer domain (> 1 and <= 2^53-1), ASCII-only before int()."""
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value if 1 < value <= MAX_SAFE_ROOM_ID else 0
    if not isinstance(value, str):
        return 0
    if not _ASCII_POSITIVE_INT_RE.match(value):
        return 0
    room = int(value)
    return room if 1 < room <= MAX_SAFE_ROOM_ID else 0


def validate_remote_entry_url(raw_url: Any, *, local_port: Optional[int] = None) -> dict[str, Any]:
    """Validate canonical entry URL (bare root ``/`` or versioned ``/static/project-entry-v1.html``)."""
    text = str(raw_url or "").strip()
    if not text:
        return {"ok": False, "reason": "empty_url", "error": "Enter a server address or copied project link."}
    try:
        parsed = urllib.parse.urlsplit(text)
    except ValueError:
        return {"ok": False, "reason": "invalid_url", "error": "Enter a full https:// or loopback http:// address."}

    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return {"ok": False, "reason": "blocked_scheme", "error": "Only https:// or loopback http:// server addresses are allowed."}
    if parsed.username is not None or parsed.password is not None:
        return {"ok": False, "reason": "embedded_credentials", "error": "Do not put credentials in the server address. Sign in on the server page instead."}
    hostname = (parsed.hostname or "").lower()
    if not hostname:
        return {"ok": False, "reason": "invalid_host", "error": "Enter a server address with a valid host."}
    try:
        explicit_port = parsed.port
    except ValueError:
        return {"ok": False, "reason": "invalid_port", "error": "Enter a server address with a valid port."}
    effective_port = explicit_port if explicit_port is not None else (443 if scheme == "https" else 80)
    if not (1 <= effective_port <= 65535):
        return {"ok": False, "reason": "invalid_port", "error": "Enter a server address with a valid port."}
    if scheme == "http" and not is_loopback_host(hostname):
        return {"ok": False, "reason": "insecure_non_loopback", "error": "Plain http:// is only allowed for a loopback SSH tunnel (localhost, 127.0.0.1, or [::1]). Use https:// for remote hosts."}
    if local_port is not None and not isinstance(local_port, bool):
        if scheme == "http" and is_loopback_host(hostname) and effective_port == int(local_port):
            return {"ok": False, "reason": "local_origin", "error": "That address is this local Ouroboros app. Return to this Mac instead."}
    if parsed.fragment:
        return {"ok": False, "reason": "fragment_not_allowed", "error": "A server address or project link must not include a fragment."}

    origin_key = (scheme, hostname, effective_port)
    origin = format_origin(scheme, hostname, effective_port)
    host = format_host(hostname, effective_port, scheme)
    path = parsed.path or "/"

    if path == "/":
        if parsed.query:
            return {"ok": False, "reason": "root_query_not_allowed", "error": "A bare server address must not include a query string. Use Copy project link for a project permalink."}
        return {"ok": True, "kind": "server", "url": f"{origin}/", "origin": origin, "origin_key": origin_key, "host": host, "project_id": "", "room_id": 0, "scope": ""}

    if path != PROJECT_ENTRY_PATH:
        return {"ok": False, "reason": "unsupported_path", "error": "Enter the server root address without a path, or paste a link from Copy project link."}

    pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    keys = [k for k, _ in pairs]
    if not keys:
        return {"ok": False, "reason": "missing_boot_intent", "error": "This project entry link has no project parameters."}
    if any(k not in _BOOT_PARAMS for k in keys):
        return {"ok": False, "reason": "unexpected_params", "error": "This project link contains unexpected parameters."}
    if len(set(keys)) != len(keys):
        return {"ok": False, "reason": "duplicate_params", "error": "This project link is malformed (duplicate parameters)."}

    params = dict(pairs)
    has_new = BOOT_PARAM_NEW_PROJECT in params
    has_proj = any(k in params for k in (BOOT_PARAM_PROJECT, BOOT_PARAM_ROOM, BOOT_PARAM_SCOPE))
    if has_new and has_proj:
        return {"ok": False, "reason": "conflicting_intent", "error": "This link mixes new-project and open-project parameters."}
    if has_new:
        if params.get(BOOT_PARAM_NEW_PROJECT) != "1":
            return {"ok": False, "reason": "invalid_new_project", "error": "This new-project link is malformed."}
        return {"ok": True, "kind": "new_project", "url": f"{origin}{PROJECT_ENTRY_PATH}?{BOOT_PARAM_NEW_PROJECT}=1", "origin": origin, "origin_key": origin_key, "host": host, "project_id": "", "room_id": 0, "scope": ""}

    project_id, room_raw, scope = params.get(BOOT_PARAM_PROJECT, ""), params.get(BOOT_PARAM_ROOM, ""), params.get(BOOT_PARAM_SCOPE, "")
    if not (project_id and room_raw and scope):
        return {"ok": False, "reason": "incomplete_identity", "error": "This project link is missing its server profile, project id, or room id."}
    if not is_valid_explicit_project_id(project_id):
        return {"ok": False, "reason": "invalid_project_id", "error": "This project link has an invalid project id."}
    room_id = parse_project_room_id(room_raw)
    if not room_id:
        return {"ok": False, "reason": "invalid_room_id", "error": "This project link has an invalid room id."}
    if not _SCOPE_HEX_RE.match(scope):
        return {"ok": False, "reason": "invalid_scope", "error": "This project link has an invalid server data-profile identity."}

    query = urllib.parse.urlencode([(BOOT_PARAM_PROJECT, project_id), (BOOT_PARAM_ROOM, str(room_id)), (BOOT_PARAM_SCOPE, scope)])
    return {"ok": True, "kind": "project", "url": f"{origin}{PROJECT_ENTRY_PATH}?{query}", "origin": origin, "origin_key": origin_key, "host": host, "project_id": project_id, "room_id": room_id, "scope": scope}


def build_origin_content_rules(origin_key: tuple[str, str, int]) -> list[dict[str, Any]]:
    """Build a WebKit ``WKContentRuleList`` default-deny allowlist for one exact origin.

    Uses only WebKit ``URLFilterParser``-safe ASCII regex primitives (no ``|`` alternation,
    no lookarounds) so compilation succeeds across macOS WebKit versions.
    """
    scheme, hostname, port = origin_key
    if scheme not in ("http", "https") or not hostname or not (1 <= port <= 65535):
        raise ValueError("Invalid origin key for content rules.")
    host_ascii = f"[{hostname}]" if ":" in hostname else hostname.encode("idna").decode("ascii")
    default_port = 443 if scheme == "https" else 80
    ws_scheme = "wss" if scheme == "https" else "ws"

    authorities = [f"{host_ascii}:{port}"]
    if port == default_port:
        authorities.insert(0, host_ascii)

    rules: list[dict[str, Any]] = [{"trigger": {"url-filter": ".*"}, "action": {"type": "block"}}]
    for auth in authorities:
        esc = _REGEX_SPECIALS.sub(r"\\\1", auth)
        for proto in (scheme, ws_scheme):
            rules.append({"trigger": {"url-filter": f"^{proto}://{esc}$"}, "action": {"type": "ignore-previous-rules"}})
            rules.append({"trigger": {"url-filter": f"^{proto}://{esc}[/?#]"}, "action": {"type": "ignore-previous-rules"}})
        rules.append({"trigger": {"url-filter": f"^blob:{scheme}://{esc}/"}, "action": {"type": "ignore-previous-rules"}})

    rules.append({"trigger": {"url-filter": "^about:blank$"}, "action": {"type": "ignore-previous-rules"}})
    rules.append({"trigger": {"url-filter": "^about:srcdoc$"}, "action": {"type": "ignore-previous-rules"}})
    rules.append({"trigger": {"url-filter": "^data:", "resource-type": list(_INLINE_DATA_TYPES)}, "action": {"type": "ignore-previous-rules"}})
    return rules


def evaluate_content_rules(rules: list[dict[str, Any]], url: str, resource_type: str = "raw") -> bool:
    """Reference evaluator for WebKit ordered content rules (True = allowed, False = blocked)."""
    blocked = False
    for rule in rules:
        trigger = rule["trigger"]
        types = trigger.get("resource-type")
        if types is not None and resource_type not in types:
            continue
        if re.search(trigger["url-filter"], url, re.IGNORECASE):
            action = rule["action"]["type"]
            if action == "block":
                blocked = True
            elif action == "ignore-previous-rules":
                blocked = False
    return not blocked


def decide_navigation_policy(
    allowed_origin_key: tuple[str, str, int],
    target_url: Any,
    *,
    is_main_frame: bool = True,
    navigation_type: str = "other",
    http_method: str = "",
) -> dict[str, Any]:
    """Origin-restrict every navigation and redirect inside the isolated remote WKWebView.

    Reload and form-resubmission actions (and non-GET back/forward history entries) are
    rejected so WebKit never replays a POST; main-frame same-origin cases instruct the
    controller to replace them with an explicit safe intentional GET.
    """
    text = str(target_url or "").strip()
    allowed_origin = format_origin(*allowed_origin_key)
    method = str(http_method or "").strip().upper()
    if not text:
        return {"allow": False, "reason": "empty_url", "message": f"Blocked navigation outside {allowed_origin}.", "replace_with_get": False}
    try:
        parsed = urllib.parse.urlsplit(text)
    except ValueError:
        return {"allow": False, "reason": "invalid_url", "message": f"Blocked malformed address outside {allowed_origin}.", "replace_with_get": False}

    scheme = (parsed.scheme or "").lower()
    if scheme == "file":
        return {"allow": False, "reason": "blocked_file_url", "message": "Local file URLs are blocked in remote server views.", "replace_with_get": False}
    if not is_main_frame:
        if text.lower() in ("about:blank", "about:srcdoc"):
            return {"allow": True, "reason": "subframe_blank", "message": "", "replace_with_get": False}
        if parse_origin_key(text) != allowed_origin_key:
            return {"allow": False, "reason": "subframe_cross_origin", "message": f"Blocked frame outside {allowed_origin}.", "replace_with_get": False}
        if navigation_type in ("reload", "form_resubmitted") or (
            navigation_type == "back_forward" and method not in _SAFE_HISTORY_METHODS
        ):
            return {"allow": False, "reason": "subframe_resubmission_blocked", "message": "", "replace_with_get": False}
        return {"allow": True, "reason": "subframe_same_origin", "message": "", "replace_with_get": False}

    if scheme not in ("http", "https"):
        return {"allow": False, "reason": "blocked_scheme", "message": f"Blocked unsupported scheme in {allowed_origin} view.", "replace_with_get": False}
    if parsed.username is not None or parsed.password is not None:
        return {"allow": False, "reason": "embedded_credentials", "message": "Blocked address with embedded credentials.", "replace_with_get": False}
    if parse_origin_key(text) != allowed_origin_key:
        reason = "cross_origin_link" if navigation_type == "link_activated" else "cross_origin_redirect"
        verb = "link" if navigation_type == "link_activated" else "redirect"
        return {"allow": False, "reason": reason, "message": f"Blocked {verb} outside {allowed_origin}.", "replace_with_get": False}

    if navigation_type == "reload":
        return {"allow": False, "reason": "reload_replaced", "message": "", "replace_with_get": True}
    if navigation_type == "form_resubmitted" or (
        navigation_type == "back_forward" and method not in _SAFE_HISTORY_METHODS
    ):
        return {"allow": False, "reason": "form_resubmission_replaced", "message": "", "replace_with_get": True}
    return {"allow": True, "reason": "same_origin", "message": "", "replace_with_get": False}


def decide_response_policy(
    allowed_origin_key: tuple[str, str, int],
    response_url: Any,
    status_code: int,
    *,
    is_main_frame: bool = True,
) -> dict[str, Any]:
    """Final response check before committing: reject any foreign origin and catch older-server 404 entry."""
    text = str(response_url or "").strip()
    origin = format_origin(*allowed_origin_key)
    if not is_main_frame:
        if text.lower() in ("about:blank", "about:srcdoc") or parse_origin_key(text) == allowed_origin_key:
            return {"allow": True, "kind": "ok", "message": "", "home_url": ""}
        return {"allow": False, "kind": "foreign_subframe", "message": f"Blocked frame response outside {origin}.", "home_url": ""}

    if parse_origin_key(text) != allowed_origin_key:
        return {"allow": False, "kind": "foreign_origin", "message": f"Blocked response outside {origin}.", "home_url": f"{origin}/"}

    path = urllib.parse.urlsplit(text).path or "/"
    if int(status_code) == 404 and path == PROJECT_ENTRY_PATH:
        return {"allow": False, "kind": "older_server_entry_404", "message": "Older server (HTTP 404 on direct project link). Open server home instead.", "home_url": f"{origin}/"}
    return {"allow": True, "kind": "ok", "message": "", "home_url": ""}


def decide_popup_policy(allowed_origin_key: tuple[str, str, int], target_url: Any) -> dict[str, Any]:
    """Popups never spawn windows; same-origin HTTP(S) navigates in place, everything else blocks."""
    allowed_origin = format_origin(*allowed_origin_key)
    decision = decide_navigation_policy(allowed_origin_key, target_url, is_main_frame=True, navigation_type="link_activated")
    if decision["allow"]:
        return {"action": "navigate_in_place", "url": str(target_url).strip(), "reason": "same_origin_popup", "message": ""}
    return {"action": "block", "url": "", "reason": "popup_blocked", "message": f"Blocked popup outside {allowed_origin}."}


def decide_auth_challenge(auth_method: Any) -> str:
    """Default system TLS validation for ServerTrust only; reject all other auth challenges."""
    return "perform_default" if str(auth_method or "") == "NSURLAuthenticationMethodServerTrust" else "reject"


def is_ignored_navigation_error(domain: Any, code: int) -> bool:
    try:
        numeric = int(code)
    except (TypeError, ValueError):
        return False
    return numeric == _NS_URL_ERROR_CANCELLED or (str(domain or "") == "WebKitErrorDomain" and numeric == _WK_ERROR_FRAME_LOAD_INTERRUPTED)


def verify_local_bridge_caller(current_window_url: Any, local_port: Optional[int]) -> bool:
    """Refuse unknown/missing local port or any caller not on our local loopback port."""
    if local_port is None or isinstance(local_port, bool):
        return False
    try:
        port_num = int(local_port)
    except (TypeError, ValueError):
        return False
    if not (1 <= port_num <= 65535) or not current_window_url:
        return False
    origin_key = parse_origin_key(current_window_url)
    if origin_key is None:
        return False
    scheme, hostname, port = origin_key
    return scheme == "http" and is_loopback_host(hostname) and port == port_num


def _is_auth_path(path: str) -> bool:
    low = (path or "/").lower()
    return any(low == prefix or low.startswith(f"{prefix}/") for prefix in _AUTH_PATH_PREFIXES)


def classify_remote_url(allowed_origin_key: tuple[str, str, int], raw_url: Any) -> dict[str, Any]:
    """Classify a live remote WKWebView URL into canonical room/entry identity without query leaks.

    Distinguishes:
    - ``project``: exact validated project permalink on ``/`` or ``/static/project-entry-v1.html``
    - ``new_project``: explicit ``ouro_new_project=1`` entry URL
    - ``server``: bare server root ``/`` without project boot parameters
    - ``auth``: same-origin login / auth path (preserves requested canonical Retry GET target)
    - ``other``: other same-origin path or malformed boot parameters (never matches a project or clean root)
    - ``foreign``: empty, malformed, or foreign-origin URL
    """
    origin = format_origin(*allowed_origin_key)
    if parse_origin_key(raw_url) != allowed_origin_key:
        return {"same_origin": False, "kind": "foreign", "entry_url": f"{origin}/", "project_id": ""}
    parsed = urllib.parse.urlsplit(str(raw_url))
    path = parsed.path or "/"
    if path in ("/", PROJECT_ENTRY_PATH):
        pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True) if parsed.query else []
        boot_vals: dict[str, list[str]] = {}
        for k, v in pairs:
            if k in _BOOT_PARAMS:
                boot_vals.setdefault(k, []).append(v)
        if not boot_vals:
            if path == "/":
                return {"same_origin": True, "kind": "server", "entry_url": f"{origin}/", "project_id": ""}
            return {"same_origin": True, "kind": "other", "entry_url": f"{origin}/", "project_id": ""}
        if any(len(vals) != 1 for vals in boot_vals.values()):
            return {"same_origin": True, "kind": "other", "entry_url": f"{origin}/", "project_id": ""}
        has_new = BOOT_PARAM_NEW_PROJECT in boot_vals
        has_proj = any(k in boot_vals for k in (BOOT_PARAM_PROJECT, BOOT_PARAM_ROOM, BOOT_PARAM_SCOPE))
        if has_new and has_proj:
            return {"same_origin": True, "kind": "other", "entry_url": f"{origin}/", "project_id": ""}
        if has_new:
            if boot_vals[BOOT_PARAM_NEW_PROJECT][0] == "1":
                return {
                    "same_origin": True,
                    "kind": "new_project",
                    "entry_url": f"{origin}{PROJECT_ENTRY_PATH}?{BOOT_PARAM_NEW_PROJECT}=1",
                    "project_id": "",
                }
            return {"same_origin": True, "kind": "other", "entry_url": f"{origin}/", "project_id": ""}
        pid = boot_vals.get(BOOT_PARAM_PROJECT, [""])[0]
        room_raw = boot_vals.get(BOOT_PARAM_ROOM, [""])[0]
        scope = boot_vals.get(BOOT_PARAM_SCOPE, [""])[0]
        room_id = parse_project_room_id(room_raw)
        if is_valid_explicit_project_id(pid) and room_id and _SCOPE_HEX_RE.match(scope):
            query = urllib.parse.urlencode([(BOOT_PARAM_PROJECT, pid), (BOOT_PARAM_ROOM, str(room_id)), (BOOT_PARAM_SCOPE, scope)])
            return {"same_origin": True, "kind": "project", "entry_url": f"{origin}{PROJECT_ENTRY_PATH}?{query}", "project_id": pid}
        return {"same_origin": True, "kind": "other", "entry_url": f"{origin}/", "project_id": ""}
    if _is_auth_path(path):
        return {"same_origin": True, "kind": "auth", "entry_url": f"{origin}/", "project_id": ""}
    return {"same_origin": True, "kind": "other", "entry_url": f"{origin}/", "project_id": ""}


def canonical_committed_identity(allowed_origin_key: tuple[str, str, int], committed_url: Any) -> tuple[str, str]:
    """Derive safe ``(canonical_entry_url, project_id)`` from a committed same-origin URL."""
    info = classify_remote_url(allowed_origin_key, committed_url)
    return (info["entry_url"], info["project_id"])


def format_identity_banner(*, origin: str, label: str = "", project_id: str = "") -> str:
    clean = clean_label(label)
    parts = ["Remote"]
    if clean and clean.lower() not in (origin.lower(), urllib.parse.urlsplit(origin).netloc.lower()):
        parts.append(clean)
    parts.append(origin)
    if project_id:
        parts.append(project_id)
    return " · ".join(parts)


@dataclass
class RemoteSession:
    token: int
    origin: str
    origin_key: tuple[str, str, int]
    host: str
    entry_url: str
    requested_entry_url: str = ""
    requested_kind: str = "server"  # server | project | new_project
    current_kind: str = ""  # "" (uncommitted) | server | project | new_project | auth | other
    label: str = ""
    label_bound_url: str = ""
    project_id: str = ""
    active: bool = False
    phase: str = "preparing"  # preparing | loading | connected | error
    filter_installed: bool = False
    status_text: str = "Preparing…"
    status_tone: str = "meta"  # meta | warn | error
    offer_home: bool = False
    url_observed: bool = False
    pending_safe_get: bool = False
    webview: Any = field(default=None, repr=False)
    delegate: Any = field(default=None, repr=False)
    datastore: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not self.requested_entry_url:
            self.requested_entry_url = self.entry_url

    @property
    def visible_label(self) -> str:
        if not self.label:
            return ""
        if self.label_bound_url and self.entry_url != self.label_bound_url:
            return ""
        return self.label

    def public_dict(self, *, supported: bool, ready: bool) -> dict[str, Any]:
        return {
            "supported": supported,
            "ready": ready,
            "open": True,
            "active": self.active,
            "phase": self.phase,
            "origin": self.origin,
            "host": self.host,
            "entry_url": self.entry_url,
            "requested_entry_url": self.requested_entry_url or self.entry_url,
            "requested_kind": self.requested_kind,
            "current_kind": self.current_kind,
            "label": self.visible_label,
            "project_id": self.project_id,
        }


def apply_live_url_state(session: RemoteSession, actual: dict[str, Any], *, update_requested: bool) -> bool:
    """Apply classified live URL state to ``session``; preserve requested Retry GET through auth/non-room paths."""
    prev = (
        session.entry_url, session.project_id, session.current_kind,
        session.requested_entry_url, session.requested_kind, session.visible_label,
    )
    kind = actual["kind"]
    session.current_kind = kind
    if kind in ("project", "new_project", "server"):
        session.entry_url, session.project_id = actual["entry_url"], actual["project_id"]
        if update_requested:
            session.requested_entry_url, session.requested_kind = actual["entry_url"], kind
    else:
        session.entry_url, session.project_id = f"{session.origin}/", ""
    curr = (
        session.entry_url, session.project_id, session.current_kind,
        session.requested_entry_url, session.requested_kind, session.visible_label,
    )
    return curr != prev


def can_reuse_live_session(
    session: RemoteSession,
    actual: Optional[dict[str, Any]],
    *,
    target_kind: str,
    target_url: str,
) -> bool:
    """True only when the live URL verified on the WKWebView matches the exact requested kind and URL."""
    return bool(
        actual is not None
        and session.phase == "connected"
        and target_kind == "project"  # '/' may represent any SPA room, including one with a draft
        and not session.pending_safe_get
        and actual["kind"] == target_kind
        and actual["entry_url"] == target_url
    )


def run_scheduled_call(
    schedule: Callable[[Callable[[], None]], None],
    fn: Callable[[], Any],
    *,
    timeout: float = 5.0,
    finish_grace: float = 2.0,
) -> Any:
    """Run ``fn`` via ``schedule`` with atomic cancel-before-start and started-call completion/reporting."""
    lock, done = threading.Lock(), threading.Event()
    state: dict[str, Any] = {"phase": "queued"}

    def runner() -> None:
        with lock:
            if state["phase"] != "queued":
                return
            state["phase"] = "running"
        try:
            state["result"] = fn()
        except BaseException as exc:
            state["error"] = exc
        finally:
            with lock:
                state["phase"] = "done"
            done.set()

    schedule(runner)
    if not done.wait(timeout):
        started = finished = False
        with lock:
            if state["phase"] == "queued":
                state["phase"] = "cancelled"
            elif state["phase"] == "running":
                started = True
            else:
                finished = True
        if not finished:
            if not started:
                raise MainThreadCallTimeout("Timed out before the macOS UI thread started the request.", started=False)
            grace = max(0.0, float(finish_grace))
            if not (done.is_set() or (grace > 0.0 and done.wait(grace))):
                raise MainThreadCallTimeout("The macOS UI thread started the request and has not finished yet.", started=True)
    if "error" in state:
        raise state["error"]
    return state.get("result")


def reset_session_for_target(
    session: RemoteSession,
    *,
    target_url: str,
    target_kind: str,
    project_id: str,
    label: Optional[str] = None,
) -> None:
    """Reset session identity fields for an intentional GET navigation to a new canonical target."""
    session.requested_entry_url, session.requested_kind = target_url, target_kind
    session.entry_url, session.project_id, session.current_kind = target_url, project_id, ""
    if label is not None:
        session.label = label
        session.label_bound_url = target_url if target_kind == "project" else ""
    elif session.label_bound_url:
        session.label = session.label_bound_url = ""
    session.offer_home = session.pending_safe_get = False
