"""Task browser targets and Ouroboros control-request policy.

Playwright lifecycle and operations remain in tools.browser(_session). This owner composes
existing resource authority, concrete origins and live service identity.

Owner control is admitted from the actual HTTP requests a page makes and three-valued
service identity, not from JavaScript text, per-request LLMs or a second policy engine.
Every browser surface (the Playwright tools, an MCP server through ``mcp_browser_guard``)
asks these same predicates instead of carrying a script-text rule of its own.
"""
from __future__ import annotations

import ipaddress
import re
import socket
from typing import Any
from urllib.parse import urlparse

from ouroboros.contracts.task_contract import normalize_allowed_origins, normalize_browser_origin
from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency
from ouroboros.server_auth import is_loopback_host
from ouroboros.server_process import SERVICE_IDENTITY_UNKNOWN, runtime_service_identity

_NONSTANDARD_NUMERIC_IPV4_RE = re.compile(r"^(?:0x[0-9a-f]+|[0-9]+)(?:\.(?:0x[0-9a-f]+|[0-9]+)){0,3}$", re.I)
# IPv4 metadata is link-local; the IPv6 metadata address also needs its exact check.
_METADATA_IPV6_ADDRESSES = frozenset({ipaddress.ip_address("fd00:ec2::254")})


def _resolved_addresses(host: str) -> set:
    try:
        return {ipaddress.ip_address(host)}
    except ValueError:
        addresses = {ipaddress.ip_address(info[4][0])
                     for info in socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)}
        if not addresses:
            raise OSError(f"DNS lookup returned no addresses for {host}")
        return addresses


def _is_local_address(address: Any) -> bool:
    """Test local interface ownership without connecting to the destination."""
    if address.is_loopback:
        return True
    family = socket.AF_INET6 if address.version == 6 else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as probe:
            probe.bind((str(address), 0))
        return True
    except OSError:
        return False


def runtime_service_kind(url: str, ctx: Any = None) -> str:
    """The Ouroboros service behind ``url``: a proven kind, unknown, or nothing.

    ``main``/``host_service``/``local_model`` when a live binding or this
    installation's own process facts prove the endpoint ours;
    ``SERVICE_IDENTITY_UNKNOWN`` when a recorded or configured Ouroboros endpoint
    matches but its process cannot be verified; ``""`` for any other target,
    including an unrelated application on a default port. Truthy means "treat as
    Ouroboros" — an unverifiable expected endpoint is refused, never opened.
    Identity is read from the actual binding and live process, never inferred
    from a port number or an ``/api/owner/...`` pathname alone.
    """
    from ouroboros.tools.core_secret_paths import runtime_data_roots

    origin = normalize_browser_origin(url)
    if not origin:
        return ""
    parsed = urlparse(origin)
    resolved: dict = {}

    def host_matches(bind_host: str) -> bool:
        # Resolve once for matched endpoints and the legacy loopback check.
        try:
            bound = ipaddress.ip_address(bind_host)
        except ValueError:
            return False
        if "addresses" not in resolved:
            resolved["addresses"] = _resolved_addresses(parsed.hostname or "")
        return any(address == bound or (bound.is_unspecified and _is_local_address(address))
                   for address in resolved["addresses"])

    try:
        for root in runtime_data_roots(ctx):
            if identity := runtime_service_identity(root, parsed.port, host_matches):
                return identity
        return ""
    except OSError:
        # A recorded endpoint's port matched and the target could not be resolved.
        return SERVICE_IDENTITY_UNKNOWN


def browser_runtime_mode(ctx: Any) -> str:
    """The effective mode for owner-control browser operations: the boot mode, narrowed by the task's cap."""
    try:
        from ouroboros.config import get_runtime_mode
        from ouroboros.consciousness_authority import effective_runtime_mode

        return effective_runtime_mode(get_runtime_mode(), getattr(ctx, "task_metadata", None))
    except Exception:
        return "advanced"


def browser_script_block_reason(ctx: Any) -> str:
    """Whether this actor may run arbitrary page JavaScript (every browser surface asks here).

    The broad restricted-subagent predicate stays the URL/install and secret/control
    protection, not a JavaScript capability: acting children already have an isolated
    write surface and may inspect the pages of their own work. Invalid or missing
    delegated constraints resolve to local-readonly through ``active_tool_profile`` and
    stay blocked; keeping the restricted predicate in the condition also fails closed
    for a future restricted profile added without an explicit acting contract.
    """
    from ouroboros.tool_access import active_tool_profile
    from ouroboros.tools.core import is_restricted_subagent_profile

    if is_restricted_subagent_profile(ctx) and active_tool_profile(ctx) != "acting_subagent":
        return "BROWSER_LOCAL_READONLY_BLOCKED: local-readonly subagents cannot run arbitrary browser JavaScript."
    return ""


def _task_allowed_origins(ctx: Any) -> list[str]:
    metadata = getattr(ctx, "task_metadata", None)
    metadata = metadata if isinstance(metadata, dict) else {}
    contract = getattr(ctx, "task_contract", None) or metadata.get("task_contract")
    contract = contract if isinstance(contract, dict) else {}
    policy = contract.get("resource_policy") or metadata.get("resource_policy")
    return normalize_allowed_origins(policy.get("allowed_origins")) if isinstance(policy, dict) else []


def browser_url_block_reason(
    url: str, ctx: Any = None, *, restricted: bool, runtime_mode: str = ""
) -> str:
    """One target decision for navigation, actions and requests exposed by Playwright."""
    if not restricted and mode_has_unrestricted_agency(runtime_mode):
        return ""  # The browser still reports malformed URLs and actual network failures.
    parsed = urlparse(str(url or ""))
    if not restricted:
        return "BROWSER_METADATA_BLOCKED: link-local/cloud metadata target" if _is_metadata_blocked_browser_url(url) else ""
    if parsed.scheme == "file":
        return ""  # Same local-file reach as the parent; network/action policy stays separate.
    origin = normalize_browser_origin(url)
    if not origin:
        return "BROWSER_LOCAL_READONLY_BLOCKED: expected a concrete HTTP(S) target"
    host = (parsed.hostname or "").rstrip(".").lower()
    try:
        ipaddress.ip_address(host)
    except ValueError:
        if _NONSTANDARD_NUMERIC_IPV4_RE.match(host):
            return "BROWSER_LOCAL_READONLY_BLOCKED: nonstandard numeric IP spelling"
    try:
        addresses = _resolved_addresses(host)
    except OSError as exc:
        # An unclassifiable target is refused before any navigation; this is a
        # policy-availability fact, not an invented denial of authority.
        return f"BROWSER_POLICY_UNAVAILABLE: DNS lookup failed for {host} ({exc}); the target could not be classified"
    if any(_is_metadata_ip(address) or address.is_unspecified for address in addresses):
        return "BROWSER_LOCAL_READONLY_BLOCKED: metadata/link-local/reserved target"
    identity = runtime_service_kind(url, ctx)
    if identity == SERVICE_IDENTITY_UNKNOWN:
        return "BROWSER_LOCAL_READONLY_BLOCKED: expected Ouroboros control-service endpoint whose identity could not be verified"
    if identity:
        return "BROWSER_LOCAL_READONLY_BLOCKED: actual Ouroboros control-service endpoint"
    # The pre-existing literal-loopback capability is unchanged. DNS aliases
    # resolving privately need the same concrete origin grant as LAN services.
    if is_loopback_host(host) or host == "localhost":
        return ""
    if any(address.is_reserved for address in addresses):
        return "BROWSER_LOCAL_READONLY_BLOCKED: reserved target"
    if origin in _task_allowed_origins(ctx):
        return ""
    if any(_is_blocked_subagent_ip(address) for address in addresses):
        return f"RESOURCE_POLICY_BLOCKED: browser origin_not_granted; task resource_policy.allowed_origins does not include {origin}"
    return ""


def browser_request_block_reason(
    request: Any, ctx: Any, *, restricted: bool, runtime_mode: str = ""
) -> str:
    """One request decision: the target decision plus owner-operation shapes at Ouroboros.

    The owner POST shapes apply at a proven Ouroboros endpoint and at an expected
    one whose identity is unknown; an unrelated application reusing the pathname
    on any other port keeps working. A body-dependent shape whose body existed
    but is unavailable (``_readable_body``) is not proof of an ordinary request:
    it matches, so the owner's endpoint refuses what could not be read; a
    genuinely absent or empty body stays ordinary."""
    reason = browser_url_block_reason(
        request.url, ctx, restricted=restricted, runtime_mode=runtime_mode)
    if reason or restricted:
        return reason  # Restricted target checks already refused every runtime identity.
    if mode_has_unrestricted_agency(runtime_mode):
        return ""
    if any(predicate(request) for predicate in (
        _is_context_mode_owner_post, _is_effort_range_owner_post,
        _is_safety_mode_owner_post, _is_owner_skill_attest_post, _is_owner_settings_self_elevation_post,
        _is_model_wait_owner_post, _is_model_owner_post, _is_remote_engine_owner_post, _is_code_copy_owner_post,
    )) and runtime_service_kind(request.url, ctx):
        return "BROWSER_OWNER_CONTROL_BLOCKED: this operation belongs to the owner"
    return ""


def _is_blocked_subagent_ip(ip: ipaddress._BaseAddress) -> bool:
    return bool(
        ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or ip.is_unspecified
        or ip.is_reserved
    )



def _is_metadata_ip(ip: ipaddress._BaseAddress) -> bool:
    # Unwrap IPv4-mapped IPv6 (http://[::ffff:169.254.169.254]/) so the
    # link-local check sees the real IPv4 — mirrors mcp_client's guard.
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    return bool(ip.is_link_local) or ip in _METADATA_IPV6_ADDRESSES



def _is_metadata_blocked_browser_url(url: str) -> bool:
    """Main-agent guard: True only for link-local/cloud-metadata destinations."""
    parsed = urlparse(str(url or ""))
    if parsed.scheme not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").strip().rstrip(".").lower()
    if not host:
        return False
    try:
        return _is_metadata_ip(ipaddress.ip_address(host))
    except ValueError:
        pass
    if _NONSTANDARD_NUMERIC_IPV4_RE.match(host):
        # Decimal/hex IPv4 spellings (e.g. http://2852039166/) bypass naive
        # string checks; resolve via inet_aton normalization below.
        try:
            packed = socket.inet_aton(host)
            return _is_metadata_ip(ipaddress.ip_address(socket.inet_ntoa(packed)))
        except OSError:
            return True
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except OSError:
        return False  # unresolvable hosts fail naturally at fetch time
    for info in infos:
        try:
            if _is_metadata_ip(ipaddress.ip_address(str(info[4][0]))):
                return True
        except ValueError:
            continue
    return False



def _readable_body(request: Any) -> Any:
    """The request's body text (``""`` when it has none), or None when a body exists but is unavailable.

    A genuinely absent or empty body stays an ordinary empty body. A body the transport saw but
    could not hand over as text is not: ``body_present`` true (the MCP guard's fact), bytes in
    ``post_data_buffer``, or a raise on reading (Playwright decodes strictly, so a binary body
    raises). An owner shape judged on such a request would read missing data as ordinary."""
    try:
        text = request.post_data
    except Exception:
        return None
    if isinstance(text, str):
        return text
    try:
        buffered = getattr(request, "post_data_buffer", None)
    except Exception:
        return None
    present = getattr(request, "body_present", None) is True or bool(buffered)
    return "" if text is None and not present else None



def _is_model_owner_post(request: Any) -> bool:
    import urllib.parse

    path = urllib.parse.unquote(urllib.parse.unquote(urlparse(str(request.url or "")).path)).rstrip("/")
    parts = path.split("/")
    return str(request.method or "").upper() == "POST" and (path in {"/api/owner/chat-model", "/api/owner/chat-processing"} or (
        len(parts) == 5 and parts[1:3] == ["api", "tasks"] and bool(parts[3]) and parts[4] == "model"))


def _is_context_mode_owner_post(request: Any) -> bool:
    try:
        parsed = urlparse(str(request.url or ""))
        method = str(request.method or "").upper()
    except Exception:
        return False
    return method == "POST" and parsed.path.rstrip("/") == "/api/owner/context-mode"



def _is_effort_range_owner_post(request: Any) -> bool:
    """POST to the owner effort-range endpoint (the chat composer's control), decoded like safety-mode."""
    import urllib.parse

    try:
        parsed = urlparse(str(request.url or ""))
        method = str(request.method or "").upper()
    except Exception:
        return False
    path = urllib.parse.unquote(urllib.parse.unquote(parsed.path)).rstrip("/")
    return method == "POST" and path == "/api/owner/effort-range"


def _is_safety_mode_owner_post(request: Any) -> bool:
    """POST to the owner safety-mode endpoint — decoded, so a percent-encoded
    path cannot slip past (the broad ``**/api/owner/**`` route registration
    feeds RAW URLs here; Starlette decodes server-side, so we must too)."""
    import urllib.parse

    try:
        parsed = urlparse(str(request.url or ""))
        method = str(request.method or "").upper()
    except Exception:
        return False
    path = urllib.parse.unquote(urllib.parse.unquote(parsed.path)).rstrip("/")
    return method == "POST" and path in {"/api/owner/safety-mode", "/api/owner/safety-model", "/api/owner/safety-rules"}


def _is_remote_engine_owner_post(request: Any) -> bool:
    """The remote settings and custody operations that need the owner's press."""
    import urllib.parse

    try:
        if str(request.method or "").upper() != "POST":
            return False
        path = urllib.parse.unquote(urllib.parse.unquote(urlparse(str(request.url or "")).path)).rstrip("/")
    except (AttributeError, TypeError, ValueError):
        return False
    parts = path.split("/")
    return len(parts) == 5 and bool(parts[3]) and (
        (parts[1:3] == ["api", "engine-connections"] and parts[4] in {"install", "test-session", "disconnect"})
        or (parts[1:3] == ["api", "remote-sessions"] and parts[4] in {"permission", "release-copy"})
    )


def _is_code_copy_owner_post(request: Any) -> bool:
    """Only a recognized GitHub copy preview stays on the ordinary browser path."""
    import json
    import urllib.parse

    try:
        path = urllib.parse.unquote(urllib.parse.unquote(urlparse(str(request.url)).path)).rstrip("/")
        if str(request.method).upper() != "POST" or path != "/api/settings/github-origin":
            return False
    except (AttributeError, TypeError, ValueError):
        return False
    if (text := _readable_body(request)) is None:
        return True
    try:
        body = json.loads(text)
    except (ValueError, RecursionError):
        return True
    from ouroboros.gateway.github_origin import github_origin_request_kind

    return github_origin_request_kind(body) != "preview"


def _has_recipient_answer(body: dict) -> bool:
    from ouroboros.remote_recipients import CONFIRMATION_FIELD, normalize_answer

    try:
        answer = normalize_answer(body.get(CONFIRMATION_FIELD))
    except ValueError:
        return True
    return bool(answer and not answer["preview"])


def _is_model_wait_owner_post(request: Any) -> bool:
    """Keeping a waiting role's model or confirming a remote recipient is an owner act."""
    import json
    import urllib.parse

    try:
        path = urllib.parse.unquote(urllib.parse.unquote(urlparse(str(request.url)).path)).rstrip("/")
        if str(request.method).upper() != "POST" or path != "/api/decisions":
            return False
        if (text := _readable_body(request)) is None:
            return True
        body = json.loads(text or "{}")
        return (isinstance(body, dict) and str(body.get("decision_id", "")).startswith("model_wait:")
                and (body.get("persist_role") is True or _has_recipient_answer(body)))
    except (AttributeError, TypeError, ValueError):
        return False



def _is_owner_skill_attest_post(request: Any) -> bool:
    """An actual browser POST to the owner-only skill attestation endpoint."""
    try:
        import urllib.parse
        parsed = urlparse(str(request.url or ""))
        method = str(request.method or "").upper()
        # Decode so a percent-encoded path (which the server decodes before routing) is
        # matched the same way the route is registered.
        path = urllib.parse.unquote(urllib.parse.unquote(parsed.path)).rstrip("/").lower()
    except Exception:
        return False
    return method == "POST" and path.startswith("/api/owner/skills/") and path.endswith("/attest-review")



def _is_owner_settings_self_elevation_post(request: Any) -> bool:
    """An actual browser POST /api/settings carrying an owner-only setting."""
    import urllib.parse

    try:
        if str(request.method or "").upper() != "POST":
            return False
        parsed = urlparse(str(request.url or ""))
        path = urllib.parse.unquote(urllib.parse.unquote(parsed.path)).rstrip("/")
        if path != "/api/settings":
            return False
    except Exception:
        return False
    if (text := _readable_body(request)) is None:
        return True
    body = text.lower()
    from ouroboros import config
    from ouroboros.server_runtime import repropose_unedited_slots
    import json
    try:
        proposed = json.loads(text or "{}")
        if not isinstance(proposed, dict):
            return True
        from ouroboros.remote_engines import ENGINE_CONNECTIONS_KEY, TRUST_KEY
        from ouroboros.remote_placement import COMPUTERS_KEY, NEW_SESSIONS_KEY
        from ouroboros.remote_server_ui import ENGINE_WEB_ORIGINS_KEY

        # A stored web destination is an owner's choice too. A precondition only reads it.
        removed = proposed.get("unset", [])
        if not isinstance(removed, list) or not all(isinstance(key, str) for key in removed):
            return True
        changed_keys = proposed.keys() | set(removed)
        if ({ENGINE_CONNECTIONS_KEY, TRUST_KEY, COMPUTERS_KEY, NEW_SESSIONS_KEY, ENGINE_WEB_ORIGINS_KEY} & changed_keys
                or _has_recipient_answer(proposed)):
            return True
        from ouroboros.repo_remotes import settings_keep_code_local
        from ouroboros.gateway.owner_settings import settings_read_view, settings_writer_fields

        if settings_keep_code_local(settings_writer_fields(proposed)):
            return True
        snapshot = {}
        current, _ = settings_read_view(snapshot_out=snapshot)
        candidate = {**current, **proposed}
        repropose_unedited_slots(candidate, snapshot["raw"] or {}, proposed, current)
        if config.safety_configuration(current) != config.safety_configuration(candidate):
            return True
    except (TypeError, ValueError):
        return True
    return (
        "ouroboros_post_task_evolution" in body
        or "ouroboros_allow_mutative_subagents" in body
        or "ouroboros_evolution_persistent_objective" in body
        # v6.88: the delegated-executor POLICY. D1 makes the executor axis the OWNER's,
        # and this key is the whole of it — which route answers, on whose subscription.
        # It rides the generic settings path deliberately (the Settings UI sets a route
        # string often, and a dedicated endpoint would be ceremony for nothing), so it
        # joins the keys already guarded here rather than getting a mechanism of its own.
        or "ouroboros_subagent_harness" in body
    )
