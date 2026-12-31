"""Client-only MCP integration for external HTTP/SSE/stdio tool servers.

Configured servers are hot-reloaded from settings, listed tools are exposed
through ToolRegistry as provider-safe ``mcp_<server>__<tool>`` names, and each
call opens a fresh session unless an owner opted a stdio server into one session
per task loop (``task_session``, owned by ``mcp_task_session``). Secrets, server
descriptions/results, and obvious metadata SSRF targets are handled defensively
because MCP servers are external.

For ``stdio``, ``command`` is an executable and ``args`` is passed as an exact
list without a shell. Optional cwd, literal and settings-backed environment selections
apply to both discovery and calls; omitted fields retain SDK defaults.
"""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import logging
import os
import re
import tempfile
import threading
import urllib.parse
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional

from ouroboros.secret_masking import (
    MCP_RESPONSE_ONLY_FIELDS,
    looks_masked_secret as looks_masked_secret,
)
from ouroboros.mcp_browser_guard import refuse_reserved_env
from ouroboros import mcp_oauth
from ouroboros.mcp_headers import (  # noqa: F401 -- the origin guard's re-export
    MCPRedirectRefused, _CredentialOriginGuard, _origin, _origin_text, validate_headers,
)
from ouroboros.tools.arg_feedback import json_type_refusal
from ouroboros.tools.tool_result import ToolResult, _replace_tool_result
from ouroboros.platform_layer import IS_WINDOWS
from ouroboros.config import MCP_STDIO_STDERR_NOTE_BYTES, MCP_STDIO_STDERR_TAIL_BYTES, get_runtime_mode
from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency
from ouroboros.workspace_executor import resolve_process_env, validate_process_env

from ouroboros import mcp_catalog
from ouroboros.mcp_catalog import MCPNameResolution
from ouroboros.mcp_discovery import Discovery, settings_fingerprint
from ouroboros.mcp_schema import (
    carrying_server_stderr, filter_schema_literals, heard_from_server,
    redact_metadata, server_stderr_note, tool_metadata,
    _redact_error_text as _redact_error_text,
    _serialize_content_part as _serialize_content_part,
    _stringify_call_result as _stringify_call_result,
    _exception_text, _model_facing_description, _model_facing_result, _normalize_input_schema, _stderr_diagnostic,
)

log = logging.getLogger(__name__)


try:  # pragma: no cover - import guard exercised by tests via monkeypatch
    from mcp import ClientSession  # type: ignore
    ClientSession = mcp_catalog.answering_session(ClientSession)  # a call's session says when its server answered
    from mcp.client.sse import sse_client  # type: ignore
    from mcp.client.stdio import StdioServerParameters, stdio_client  # type: ignore
    from mcp.client.streamable_http import streamablehttp_client  # type: ignore
    from mcp.shared._httpx_utils import create_mcp_http_client  # type: ignore  # the SDK's default factory

    _MCP_SDK_AVAILABLE = True
    _MCP_SDK_IMPORT_ERROR: Optional[str] = None
except Exception as _import_exc:  # pragma: no cover - defensive
    ClientSession = None  # type: ignore[assignment]
    streamablehttp_client = None  # type: ignore[assignment]
    sse_client = None  # type: ignore[assignment]
    stdio_client = None  # type: ignore[assignment]
    StdioServerParameters = None  # type: ignore[assignment]
    create_mcp_http_client = None  # type: ignore[assignment]
    _MCP_SDK_AVAILABLE = False
    _MCP_SDK_IMPORT_ERROR = f"{type(_import_exc).__name__}: {_import_exc}"


SUPPORTED_TRANSPORTS = ("streamable_http", "sse", "stdio")
TOOL_NAME_PREFIX = "mcp_"
_TOOL_NAME_PATTERN = re.compile(r"^mcp_[A-Za-z0-9_]+__[A-Za-z0-9_]+$")
_MAX_TOOL_NAME_LEN = 64
_MAX_SERVER_SLUG = 24
_MAX_TOOL_SLUG = 32
_HEADER_NAME_RE = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_SDK_DIAGNOSTIC_CONFIG = ContextVar("mcp_sdk_diagnostic_config", default=None)

# Block obvious metadata SSRF targets, but allow localhost/private LAN MCP servers.
_DENIED_HOSTS = frozenset(
    {
        "169.254.169.254",  # AWS / Azure / OCI metadata
        "100.100.100.200",  # Alibaba metadata
        "metadata.google.internal",
        "metadata",
    }
)


@dataclass(frozen=True)
class MCPServerConfig:
    """Validated MCP server config."""

    id: str
    name: str
    enabled: bool
    transport: str
    url: str
    command: str
    args: List[str]
    auth_header: str
    auth_token: str = field(repr=False)
    allowed_tools: List[str]
    cwd: str = ""
    env_from_settings: Dict[str, str] = field(default_factory=dict)
    env: Dict[str, str] = field(default_factory=dict, repr=False)
    secret_values: tuple[str, ...] = field(default=(), repr=False)
    configuration_warnings: tuple[str, ...] = ()
    headers: Dict[str, str] = field(default_factory=dict, repr=False)
    # Owner pin: ask for call schemas from task start (Low/Max; grants and model limits apply), else on demand via the map.
    schemas_at_start: bool = False
    # stdio only: a task loop's calls share one session (mcp_task_session); listings stay per call.
    task_session: bool = False
    # Requires task_session: that session's process may ask browser_policy about each request (mcp_browser_guard).
    browser_policy: bool = False
    # A skill-bound row's launch, revision, settings digest and refusal: derived at every skill_mcp.bind_config.
    skill: str = ""
    skill_revision: str = ""
    skill_settings: str = ""  # digest of the granted settings its start receives (never their values)
    skill_error: str = ""
    skill_installation: str = ""
    window_preview: bool = False  # derived exclusively by skill_mcp from the admitted payload

    def has_auth(self) -> bool:
        return bool(self.auth_token.strip())

    def wire_headers(self) -> Dict[str, str]:
        """Literal nonempty values, with the non-colliding legacy pair."""
        result = {name: value for name, value in self.headers.items() if value}
        if self.has_auth():
            result[self.auth_header] = self.auth_token
        return result

    def carries_credentials(self) -> bool:
        """Whether requests carry saved values: a header, the legacy token or URL userinfo."""
        parsed = urllib.parse.urlparse(self.url)
        return bool(self.wire_headers() or parsed.username or parsed.password)


@dataclass
class MCPTool:
    """Discovered MCP tool normalized for ToolRegistry."""

    server_id: str
    raw_name: str
    prefixed_name: str
    description: str
    schema: Dict[str, Any]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MCPServerRuntime:
    """Mutable per-server tools and status."""

    config: MCPServerConfig
    tools: List[MCPTool] = field(default_factory=list)
    tool_name_collisions: List[Dict[str, str]] = field(default_factory=list)
    schema_omissions: List[str] = field(default_factory=list)
    last_error: str = ""
    last_refreshed: str = ""
    last_attempted: str = ""
    catalog: Optional[dict] = None
    publication_error: str = ""
    published_before_failure: Optional[dict] = None


def _normalized_stem(value: str) -> str:
    """The character-class normalization every slug starts from (before any cap or digest)."""
    safe = re.sub(r"[^A-Za-z0-9_]", "_", str(value or "").strip())
    return re.sub(r"_+", "_", safe).strip("_").lower()


def _name_digest(value: str) -> str:
    return hashlib.sha1(str(value or "").strip().encode("utf-8", errors="replace")).hexdigest()[:12]


def _slugify(value: str, *, max_len: int, injective: bool = False) -> str:
    """Return a provider-safe slug, hashing truncated tails to avoid collisions.

    ``injective=True`` (E5, capinv-447) also appends the hash tail whenever the
    character-class normalization was LOSSY (case folding, ``-``/``.`` → ``_``),
    so distinct legal MCP tool names like ``get-user`` / ``get_user`` /
    ``get.User`` can no longer collide into one slug and silently drop tools.
    Server ids stay non-injective: their slugs are persisted settings/UI keys.
    """
    text = str(value or "").strip()
    if not text:
        return ""
    safe = _normalized_stem(text)
    if not safe:
        return ""
    lossy = injective and safe != text
    if len(safe) <= max_len and not lossy:
        return safe
    digest = _name_digest(text)
    keep = max_len - len(digest) - 1
    if keep <= 0:
        return digest
    return f"{safe[:keep]}_{digest}"


def canonical_server_id(value: str) -> str:
    """Canonicalize the id shared by settings, UI routes, Presence and MCPManager.

    A fixed point (#1328): one ``_slugify`` pass can join a cut stem ending in
    ``_`` to its digest as ``__``, which ``parse_tool_name`` then splits early.
    The second pass collapses that join; it is exactly the slug every advertised
    ``mcp_<server>__<tool>`` name already carried, so wire names are unchanged
    and ``parse_tool_name(make_tool_name(cfg.id, t))["server_slug"] == cfg.id``.
    """
    return _slugify(_slugify(value, max_len=_MAX_SERVER_SLUG), max_len=_MAX_SERVER_SLUG)


def raw_server_id(entry: Any) -> str:
    """The canonical identity one raw ``MCP_SERVERS`` entry claims (loader expression)."""
    if not isinstance(entry, dict):
        return ""
    return canonical_server_id(entry.get("id") or entry.get("slug") or entry.get("name"))


def make_tool_name(server_id: str, tool_name: str) -> str:
    """Return provider-safe ``mcp_<server>__<tool>``."""
    server_slug = canonical_server_id(server_id)
    tool_slug = _slugify(tool_name, max_len=_MAX_TOOL_SLUG, injective=True)
    if not server_slug or not tool_slug:
        return ""
    candidate = f"{TOOL_NAME_PREFIX}{server_slug}__{tool_slug}"
    if len(candidate) > _MAX_TOOL_NAME_LEN:
        # If capped parts still overflow, hash the combined tail.
        digest = hashlib.sha1(candidate.encode("utf-8")).hexdigest()[:6]
        candidate = f"{TOOL_NAME_PREFIX}{server_slug}__{digest}"
    return candidate


def parse_tool_name(name: str) -> Optional[Dict[str, str]]:
    """Split an ``mcp_<server>__<tool>``-shaped name, or return ``None``.

    Syntactic only: it proves neither catalog membership nor a raw name (a
    digest is not reversible); :meth:`MCPManager.resolve_tool_name` answers those.
    """
    text = str(name or "")
    if not text.startswith(TOOL_NAME_PREFIX):
        return None
    if not _TOOL_NAME_PATTERN.match(text):
        return None
    body = text[len(TOOL_NAME_PREFIX):]
    if "__" not in body:
        return None
    server, tool = body.split("__", 1)
    return {"server_slug": server, "tool_slug": tool}


def is_mcp_tool_name(name: str) -> bool:
    """Return whether ``name`` has the MCP wire-name shape (not whether it is listed)."""
    return parse_tool_name(name) is not None


_DIGEST_TAIL_RE = re.compile(r"_([0-9a-f]{12})$")


def naming_rule_matches(requested_tool: str, tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Rows of ONE server that the naming rule relates exactly to a missed name.

    ``requested_tool`` is the part after ``mcp_<server>__``; ``tools`` are that
    server's callable rows (``name`` + ``raw_name``). A row matches when the
    requested part normalizes like the row's raw name, equals the row's
    registered stem without its digest, or ends in the row's digest (sha1 of
    the raw name). These are identities of ``make_tool_name``, not similarity:
    nothing is ranked, and several matches are an ambiguity the caller resolves.
    """
    text = str(requested_tool or "").strip()
    wanted = _normalized_stem(text)
    tail = _DIGEST_TAIL_RE.search(text)
    matches: List[Dict[str, Any]] = []
    for tool in tools:
        raw = str(tool.get("raw_name") or "")
        digest = _name_digest(raw)
        slug = str(tool.get("name") or "").partition("__")[2]
        stem = slug[:-len(digest) - 1] if slug.endswith("_" + digest) else ""
        related = bool(wanted) and wanted in {_normalized_stem(raw), stem}
        if raw and (related or (tail is not None and tail.group(1) == digest)):
            matches.append(tool)
    return matches


def _validate_url(url: str) -> str:
    """Normalize HTTP(S) URLs, applying metadata policy outside Cyber."""
    text = str(url or "").strip()
    if not text:
        raise ValueError("url is required")
    parsed = urllib.parse.urlparse(text)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(
            "MCP server url must use http:// or https:// (got "
            f"{parsed.scheme or 'no scheme'!r})"
        )
    host = (parsed.hostname or "").strip().lower()
    host = host.rstrip(".")
    if not host:
        raise ValueError("MCP server url is missing a hostname")
    # Python 3.10.11 accepts malformed bracketed hosts while newer urllib
    # releases reject them during parsing. Keep URL admission consistent on
    # the older CI runtimes by applying the RFC 3986 bracket-host check here.
    if "[" in parsed.netloc:
        if host.startswith("v"):
            if not re.fullmatch(r"v[0-9a-f]+\..+", host):
                raise ValueError("MCP server url contains an invalid IPvFuture host")
        else:
            try:
                address = ipaddress.ip_address(host)
            except ValueError as exc:
                raise ValueError("MCP server url contains an invalid bracketed host") from exc
            if isinstance(address, ipaddress.IPv4Address):
                raise ValueError("MCP server url cannot bracket an IPv4 host")
    parsed.port  # Raises for a malformed or out-of-range port.
    if mode_has_unrestricted_agency(get_runtime_mode()):
        return text
    if parsed.username or parsed.password:
        raise ValueError("MCP server url must not include username/password credentials")
    if host in _DENIED_HOSTS:
        raise ValueError(f"MCP server hostname {host!r} is on the deny list")
    # Also block link-local IPs when supplied with a port or IPv6 mapping.
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        addr = None
    if addr is not None and addr.is_link_local:
        raise ValueError(
            f"MCP server hostname {host!r} is a link-local address"
        )
    mapped = getattr(addr, "ipv4_mapped", None) if addr is not None else None
    if mapped is not None and (str(mapped) in _DENIED_HOSTS or mapped.is_link_local):
        raise ValueError(
            f"MCP server hostname {host!r} maps to a denied IPv4 address"
        )
    return text


def _validate_auth_header(value: str) -> str:
    text = str(value or "Authorization").strip() or "Authorization"
    if not _HEADER_NAME_RE.match(text):
        raise ValueError("MCP auth_header must be a single HTTP header token")
    return text


def _validate_auth_token(value: str) -> str:
    text = str(value or "").strip()
    if _CONTROL_CHARS_RE.search(text):
        raise ValueError("MCP auth_token must not contain control characters")
    return text


def _validate_stdio_command(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("MCP stdio command must be a string")
    command = value.strip()
    if not command:
        raise ValueError("MCP stdio command is required")
    if _CONTROL_CHARS_RE.search(command):
        raise ValueError("MCP stdio command must not contain control characters")
    return command


def _validate_stdio_args(value: Any) -> List[str]:
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError("MCP stdio args must be a list of strings")
    if any("\x00" in item for item in value):
        raise ValueError("MCP stdio args must not contain NUL characters")
    return list(value)


def _validate_call_lifetime(transport: str, task_session: bool, browser_policy: bool) -> None:
    """The rule on a server's call-lifetime choices, shared by the loader and the import preview."""
    if (task_session or browser_policy) and transport != "stdio":
        raise ValueError("task_session and browser_policy apply only to stdio servers")
    if browser_policy and not task_session:
        raise ValueError("browser_policy requires task_session (its callback lives with the task's session)")


def setting_flag(value: Any) -> bool:
    """A settings boolean as the loader reads it: a bool, or ``1``/``true``/``yes``/``on`` text."""
    return value if isinstance(value, bool) else str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def allowed_tool_names(value: Any) -> List[str]:
    """Read the tool names shared by the runtime and Settings' list editor."""
    if value in (None, "", [], ()):
        return []
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def normalize_server_config(
    raw: Dict[str, Any], *, settings: Optional[Dict[str, Any]] = None,
    errors: Optional[List[str]] = None,
) -> Optional[MCPServerConfig]:
    """Validate one ``MCP_SERVERS`` entry; return ``None`` if unsalvageable."""
    from ouroboros.extension_ui_validation import destination_problem
    def invalid(message: str) -> None:
        if errors is not None:
            errors.append(f"MCP_CONFIG_ERROR: {message}")
        log.warning("Invalid MCP server config: %s", message)

    if not isinstance(raw, dict):
        return invalid("server must be an object")
    raw = {key: value for key, value in raw.items() if key not in MCP_RESPONSE_ONLY_FIELDS}

    server_slug = raw_server_id(raw)
    if not server_slug:
        return invalid("server id or name is required")

    transport = str(raw.get("transport") or "streamable_http").strip().lower()
    if transport not in SUPPORTED_TRANSPORTS:
        return invalid("unsupported transport; use streamable_http, sse, or stdio")

    def flag(key: str) -> bool:
        return setting_flag(raw.get(key, False))

    try:
        known = {"id", "slug", "name", "label", "enabled", "transport", "url", "command", "args", "auth_header", "auth_token",
                 "allowed_tools", "cwd", "env", "env_from_settings", "headers", "schemas_at_start", "task_session", "browser_policy",
                 "skill", *([] if destination_problem(raw.get("destination")) else ["destination"])}
        unknown = set(raw) - known
        warnings = ("Fields retained but not applied: " + ", ".join(sorted(map(str, unknown))),) if unknown else ()
        cwd = raw.get("cwd", "")
        if not isinstance(cwd, str) or "\x00" in cwd:
            raise ValueError("cwd must be a string without NUL")
        refs = validate_process_env(raw.get("env_from_settings"))
        env, secret_values = resolve_process_env(raw.get("env"), refs, settings=settings)
        unused = ("url", "auth_token", "headers") if transport == "stdio" else ("command", "args", "cwd", "env", "env_from_settings")
        if any(raw.get(key) for key in unused):
            raise ValueError("fields unsupported by this transport: " + ", ".join(key for key in unused if raw.get(key)))
        if transport == "stdio" and raw.get("auth_header", "Authorization") not in (None, "", "Authorization"):
            raise ValueError("auth_header is unsupported for stdio")
        _validate_call_lifetime(transport, flag("task_session"), flag("browser_policy"))
        skill = raw.get("skill") or ""
        if skill and (transport != "stdio" or not isinstance(skill, str) or any(raw.get(k) for k in ("command", "args", "cwd"))):
            raise ValueError("a skill-bound server is stdio and takes command, args and cwd from its skill, never from settings")
        refuse_reserved_env(env)
        if transport == "stdio":
            url = ""
            command = "" if skill else _validate_stdio_command(raw.get("command"))
            args = _validate_stdio_args(raw.get("args"))
            auth_header = "Authorization"
            auth_token = ""
        else:
            url = _validate_url(raw.get("url") or "")
            parsed_url = urllib.parse.urlparse(url)
            url_secrets = tuple(value for value in (parsed_url.username, parsed_url.password) if value)
            secret_values = (*secret_values, *url_secrets, *(urllib.parse.unquote(value) for value in url_secrets))
            command = ""
            args = []
            auth_header = _validate_auth_header(raw.get("auth_header") or "Authorization")
            auth_token = _validate_auth_token(raw.get("auth_token") or "")
        # Header values are forwarded configuration, not redaction keys: Settings masks them
        # and the origin guard bounds their destination, but text from or about the server
        # is never searched for them (a value may be "7" or "en"; an echo stays visible).
        headers = validate_headers(raw.get("headers"), legacy_header=auth_header, legacy_token=auth_token)
    except ValueError as exc:
        return invalid(str(exc))

    name = str(raw.get("name") or raw.get("label") or server_slug).strip() or server_slug
    enabled = flag("enabled")
    allowed_tools = allowed_tool_names(raw.get("allowed_tools"))

    return MCPServerConfig(
        id=server_slug,
        name=name,
        enabled=enabled,
        transport=transport,
        url=url,
        command=command,
        args=args,
        auth_header=auth_header,
        auth_token=auth_token,
        allowed_tools=allowed_tools,
        cwd=cwd,
        env_from_settings=refs,
        env=env,
        secret_values=secret_values,
        configuration_warnings=warnings,
        headers=headers,
        schemas_at_start=flag("schemas_at_start"),
        task_session=flag("task_session"),
        browser_policy=flag("browser_policy"),
        skill=skill.strip(),
    )


def parse_servers(
    raw_list: Any, *, settings: Optional[Dict[str, Any]] = None,
    errors: Optional[List[Dict[str, Any]]] = None,
) -> List[MCPServerConfig]:
    """Normalize a raw ``MCP_SERVERS`` list. Invalid entries are warned and skipped.

    Identity is judged on the FULL raw list before anything is dropped: when
    several entries claim one canonical id, none of them is used — keeping the
    first would silently retarget its tools, Presence grants and saved secrets
    to whichever entry happens to come first. That id gets one typed
    ``MCP_ID_AMBIGUOUS`` row; every other server keeps working.
    """
    if not isinstance(raw_list, list):
        return []
    claimants: Dict[str, List[Dict[str, Any]]] = {}
    for entry in raw_list:
        server_id = raw_server_id(entry)
        if server_id:
            claimants.setdefault(server_id, []).append(entry)
    ambiguous = {server_id: entries for server_id, entries in claimants.items() if len(entries) > 1}
    out: List[MCPServerConfig] = []
    for entry in raw_list:
        if raw_server_id(entry) in ambiguous:
            continue
        entry_errors: List[str] = []
        cfg = normalize_server_config(entry, settings=settings, errors=entry_errors)
        if cfg is None:
            if errors is not None:
                source = entry if isinstance(entry, dict) else {}
                errors.append({"id": raw_server_id(source),
                               "enabled": setting_flag(source.get("enabled")), "tool_count": 0,
                               "last_error": "; ".join(entry_errors), "code": "MCP_CONFIG_ERROR"})
            continue
        out.append(cfg)
    for server_id, entries in ambiguous.items():
        message = (f"MCP_ID_AMBIGUOUS: {len(entries)} configured servers resolve to server id "
                   f"{server_id!r}; none of them is used until their ids are made distinct.")
        log.warning("Invalid MCP server config: %s", message)
        if errors is not None:
            errors.append({"id": server_id, "enabled": any(setting_flag(e.get("enabled")) for e in entries),
                           "configured_count": len(entries), "tool_count": 0, "last_error": message, "code": "MCP_ID_AMBIGUOUS"})
    return out

@contextmanager
def _redacted_sdk_logs(cfg: MCPServerConfig, logger_name: str, *, pinned: bool = False):
    """Project this connection's SDK log records through ``_redact_error_text``.

    Invalid server JSON makes the transport logger record a validation traceback,
    and an invalid message makes the shared session warn on the root logger, both
    with the raw input (an echoed saved token or environment secret) before Ouroboros
    sees an error. The record's message and formatted exception become one
    redacted message. The selection is a context variable the SDK's tasks
    inherit, so concurrent servers and other root records are never projected;
    the filters leave with the connection.
    """
    sdk_logs = (logging.getLogger(logger_name), logging.getLogger())

    def project_log(record: logging.LogRecord) -> bool:
        if _SDK_DIAGNOSTIC_CONFIG.get() is cfg:
            if pinned:
                return False  # a background read does not publish raw wire diagnostics
            message = record.getMessage()
            if record.exc_info:
                message += "\n" + logging.Formatter().formatException(record.exc_info)
                record.exc_info = record.exc_text = None
            record.msg, record.args = _redact_error_text(message, cfg), ()
        return True

    token = _SDK_DIAGNOSTIC_CONFIG.set(cfg)
    for sdk_log in sdk_logs:
        sdk_log.addFilter(project_log)
    try:
        yield
    finally:
        for sdk_log in sdk_logs:
            sdk_log.removeFilter(project_log)
        _SDK_DIAGNOSTIC_CONFIG.reset(token)


@asynccontextmanager
async def _stdio_with_diagnostics(params: Any, cfg: MCPServerConfig, launch: Any = None, *, pinned: bool = False):
    # SDK stderr otherwise goes straight to the host console, outside masking.
    with _redacted_sdk_logs(cfg, "mcp.client.stdio", **({"pinned": True} if pinned else {})):
        try:
            if launch is not None:
                launch.require_cli()
            stderr = (open(os.devnull, "w") if pinned else
                      tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace"))
        except OSError as refused:
            refused.mcp_unsent_joined = True  # no adoption or SDK entry was attempted
            raise
        with stderr:
            if launch is not None:  # a managed domain's server: its container side is the executor's record first
                launch.adopt()
            entered = False
            try:
                async with stdio_client(params, errlog=stderr) as streams:
                    entered = True
                    yield streams
            except OSError as refused:
                if not entered:  # the program is missing or cannot run: nothing is left of the start
                    refused.mcp_unsent_joined = True
                raise
            finally:  # a task session's file spans its task loop: a bounded tail, never the whole file
                # Any failure after adoption may follow the CLI's spawn (the SDK can raise attaching its pipes), so
                # the container side is settled, never abandoned: an unconfirmed end keeps the executor's record.
                settled = launch is None or await asyncio.to_thread(launch.settle)
                diagnostic = "" if pinned else _stderr_diagnostic(stderr, cfg, MCP_STDIO_STDERR_TAIL_BYTES)
                if diagnostic:
                    log.warning("MCP stdio stderr (%s): %s", cfg.id, diagnostic)
                    heard_from_server(_stderr_diagnostic(stderr, cfg, MCP_STDIO_STDERR_NOTE_BYTES))
                if not settled:
                    from ouroboros.work_domain import WorkDomainUnsettled

                    raise WorkDomainUnsettled("The MCP container process group has not been confirmed ended; its "
                                              "executor record is kept. The call may have completed; do not retry "
                                              "without reconciling its result.")


@asynccontextmanager
async def _http_with_guards(cfg: MCPServerConfig, *, pinned: bool = False):
    """One HTTP/SSE connection: the SDK transport behind the origin guard, with redacted SDK logs.

    Configured headers are the client's defaults and go as written, except names the
    transport sets per request: Streamable HTTP sets Accept and Content-Type on every
    request and its session and protocol-version headers once known; SSE sets Accept and
    Cache-Control on its stream, while its message POSTs keep a configured Accept or
    Content-Type. URL userinfo (Cyber only) makes the HTTP client send Basic credentials
    in Authorization instead of a configured value. A server without saved credentials
    carries the stored sign-in bearer (``mcp_oauth.StoredBearer``). The guard reads the
    owner's Extra certificate bundle once (``mcp_headers.reads_trust``).
    """
    from ouroboros.mcp_oauth import StoredBearer, applies

    guard = _CredentialOriginGuard(cfg, pinned=True) if pinned else _CredentialOriginGuard(cfg)
    bearer = StoredBearer(cfg) if not pinned and applies(cfg) else None

    def bearer_client(headers: Any = None, timeout: Any = None, auth: Any = None) -> Any:
        client = guard.client(headers=headers, timeout=timeout, auth=auth)
        bearer.clients.append(client)  # a sign-in refusal ends the connection (``StoredBearer``)
        return client

    client_factory = bearer_client if bearer is not None else guard.client
    sse = cfg.transport == "sse"
    with _redacted_sdk_logs(cfg, "mcp.client.sse" if sse else "mcp.client.streamable_http", **({"pinned": True} if pinned else {})):
        opened = mcp_catalog.http_transport(sse_client if sse else streamablehttp_client)(  # tells a call it was refused
            cfg.url, headers=cfg.wire_headers(), httpx_client_factory=client_factory, auth=bearer)
        try:
            async with opened as streams:
                yield streams
        except Exception:
            # The SDK's task groups wrap the hook's refusal or report a closed
            # connection instead; name the stopped request (or the needed sign-in).
            # Cancellation and other base exceptions pass through unchanged.
            if guard.refusal is not None:
                raise MCPRedirectRefused(str(guard.refusal)) from None
            if bearer is not None and bearer.refusal is not None:
                raise bearer.refusal from None
            raise


def _transport_factory(cfg: MCPServerConfig, host_env: Optional[Dict[str, str]] = None, *, pinned: bool = False):
    if cfg.transport in ("streamable_http", "sse"):
        return _http_with_guards(cfg, pinned=True) if pinned else _http_with_guards(cfg)
    if cfg.transport != "stdio":
        raise RuntimeError(f"Unsupported transport: {cfg.transport!r}")
    from ouroboros.node_runtime import forward_playwright_node
    from ouroboros.process_scope import installation_scope_entries
    from ouroboros.skill_mcp import leased_stdio, stdio_launch

    def transport():  # Unset env/cwd keep SDK defaults; canonical Windows keys prevent a second Path/PATH entry.
        try:  # a managed domain runs the server in its pinned executor, never here
            argv, cwd, start_env, launch = stdio_launch(cfg, host_env)
        except (ValueError, RuntimeError, OSError) as refused:  # a path, network, grant or work-copy contract refused
            refused.mcp_unsent_joined = True  # refused before any transport exists: a proven no-send
            raise
        # The installation scope marker rides every stdio server (a long-lived shared
        # helper belongs to the installation, never to the task that first touched it);
        # a task session's ``host_env`` adds that task's scope marker and guard address last.
        env = installation_scope_entries()
        if launch is not None:  # a managed executor keeps its own runtime, never a host driver path
            argv, selected = launch.argv, {"env": {**env, **launch.env}}
        else:
            env.update({key.upper() if IS_WINDOWS else key: value for key, value in start_env.items()})
            forward_playwright_node(env)  # explicit config/host choices retain authority
            selected = {key: value for key, value in (("env", env), ("cwd", cwd)) if value}
        params = StdioServerParameters(command=argv[0], args=argv[1:], **selected)
        return _stdio_with_diagnostics(params, cfg, launch, **({"pinned": True} if pinned else {}))  # only foreground calls retain masked stderr
    return leased_stdio(cfg, transport) if cfg.skill else transport()


@asynccontextmanager
async def _session(cfg: MCPServerConfig, *, pinned: bool = False):
    """One fresh client session over ``cfg``'s transport; leaving it joins both contexts."""
    if not _MCP_SDK_AVAILABLE:  # raised before any transport exists: a proven no-send
        missing = RuntimeError("MCP client SDK not installed. Add `mcp>=1.30,<2.0` to the runtime.")
        missing.mcp_unsent_joined = True
        raise missing
    async with (_transport_factory(cfg, pinned=True) if pinned else _transport_factory(cfg)) as streams:
        async with ClientSession(streams[0], streams[1]) as session:
            yield session


async def _list_tools_async(cfg: MCPServerConfig, *, timeout_sec: int) -> List[Dict[str, Any]]:
    """Connect to ``cfg`` and return raw tools; errors surface to status."""
    from ouroboros.owner_pause import submit_async_preparation

    async def _do_with_session() -> List[Dict[str, Any]]:
        async with _session(cfg) as session:
            initialized = await session.initialize()
            # The server's own usage text rides as a marker row (mcp_catalog.split_instructions).
            instructions = getattr(initialized, "instructions", None)
            # Follow nextCursor (E5, capinv-447): the MCP listing is paginated
            # and a single call silently loses every tool after page one. The
            # page bound only guards against a cursor loop from a broken server.
            tools_raw: List[Dict[str, Any]] = [{"_server_instructions": instructions}] if instructions else []
            cursor: Any = None
            for _page in range(50):
                result = await (
                    session.list_tools(cursor=cursor) if cursor else session.list_tools()
                )
                for tool in result.tools or []:
                    tools_raw.append(
                        {
                            "name": getattr(tool, "name", ""),
                            "description": getattr(tool, "description", "") or "",
                            "input_schema": getattr(tool, "inputSchema", {}) or {},
                        }
                    )
                    for key in ("annotations", "metadata"):
                        value = getattr(tool, key, None)
                        if value is not None:
                            tools_raw[-1][key] = value.model_dump(mode="json", by_alias=True) if hasattr(value, "model_dump") else value
                    if metadata := tool_metadata(tool):
                        tools_raw[-1]["metadata"] = {**(tools_raw[-1].get("metadata") or {}), **metadata}
                cursor = getattr(result, "nextCursor", None)
                if not cursor:
                    break
            else:
                if cursor:
                    # Cap exhausted with pages remaining: a partial catalog
                    # must not read as the complete one (#447 P1).
                    tools_raw.append({"name": "", "_pagination_truncated": True})
                    log.warning("MCP tool listing stopped at the 50-page bound with "
                                "nextCursor still present; catalog is PARTIAL")
            return tools_raw

    # Server listings and draft probes name no task; no task's Pause gates them.
    with carrying_server_stderr(), mcp_catalog.carrying_http_rejection():
        return await asyncio.wait_for(submit_async_preparation(_do_with_session), timeout=timeout_sec)


async def _call_tool_async(
    cfg: MCPServerConfig, tool_name: str, arguments: Dict[str, Any], *, timeout_sec: int, keep_raw: bool = False,
    before_call: Optional[Callable[[Any], Awaitable[Callable[..., Awaitable[Any]]]]] = None,
    before_transport: Callable[[], None] | None = None,
) -> ToolResult:
    """One session; an optional host read proof supplies the checked sender for that session."""
    from ouroboros.owner_pause import submit_async_operation, submit_async_preparation, OwnerPauseRefused, _TOOL_OPERATION
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.usage_accounting import UsageAccountingError
    from ouroboros.store import StoreError
    from ouroboros.mcp_result_images import with_returned
    from ouroboros.work_domain import WorkDomainUnsettled
    unsent_joined, returned, used, handed = False, None, None, False

    async def _do() -> ToolResult:
        nonlocal unsent_joined, returned, used, handed
        if before_transport is not None:
            before_transport()
        refusal = None
        async with (_session(cfg, pinned=True) if before_call is not None else _session(cfg)) as session:
            used = session  # whether its call was answered outlives a timeout in the SDK's own checks
            try:
                await session.initialize()
                send = await before_call(session) if before_call is not None else session.call_tool
            except BaseException as exc:
                # Retain even a pre-call timeout; join both contexts before proving no send.
                refusal = exc
            else:
                try:
                    pending = submit_async_operation(None, send, tool_name, arguments)
                except (OwnerPauseRefused, ModelWaitInterrupted, PhysicalDispatchInterrupted, UsageAccountingError, StoreError) as exc:
                    refusal = exc
                else:
                    handed = True  # any error from here on may follow a send
                    result = await pending
                    returned = with_returned(_tool_result_from_call_result(result), result, keep_raw=keep_raw)
        if refusal is not None:
            # Failed/unfinished cleanup never reaches this positive phase fact.
            unsent_joined = True
            active = _TOOL_OPERATION.get()
            if active:
                active[2]["settled"] = True
            refusal.mcp_unsent_joined = True
            raise refusal
        return returned

    # Launch admission precedes transport entry: a stdio server starts there.
    with carrying_server_stderr(), mcp_catalog.carrying_http_rejection():
        try:
            pending = submit_async_preparation(_do)
        except (OwnerPauseRefused, ModelWaitInterrupted, PhysicalDispatchInterrupted, UsageAccountingError, StoreError) as exc:
            exc.mcp_unsent_joined = True  # no transport task was handed off
            raise
        try:
            return await asyncio.wait_for(pending, timeout=timeout_sec)
        except BaseException as exc:
            if returned is not None and isinstance(exc, WorkDomainUnsettled):
                return _replace_tool_result(returned, code="MCP_ERROR",
                    text=returned.text + "\n⚠️ The response above was received, but server cleanup is unconfirmed. "
                    "Do not repeat the completed call. " + str(exc), meta_updates={"backend_settled": False})
            if isinstance(exc, Exception) and getattr(used, "mcp_call_refused", None):  # the rest only ended this connection
                raise used.mcp_call_refused from None
            if unsent_joined or not handed and cfg.transport != "stdio":
                # Proof is carried, never read from the exception's class (wait_for turns a cancellation into a timeout).
                # Nothing outlives a connection that never carried the call; a started local program may.
                exc.mcp_unsent_joined = True
            elif not handed and not getattr(exc, "mcp_unsent_joined", False):  # never sent, but its server's end is not proven
                exc.mcp_unsent_closing = True
            if returned is not None or getattr(used, "mcp_call_answered", False):  # answered; what came after ran out
                exc.mcp_server_answered = True
            raise


def _tool_result_from_call_result(result: Any) -> ToolResult:
    """Preserve the SDK error bit without trusting result-body markers."""
    is_error = bool(
        getattr(result, "isError", False)
        or getattr(result, "is_error", False)
    )
    return ToolResult(
        status="error" if is_error else "ok",
        code="MCP_ERROR" if is_error else "OK",
        text=_stringify_call_result(result),
        meta={"mcp_is_error": is_error},
    )


def _run_async(coro_factory: Callable[[], Awaitable[Any]], *, join_timeout: Optional[int] = None,
               exited: Callable[[Any, Optional[BaseException]], None] = lambda _value, _error: None) -> Any:
    """Run async work from sync code; the factory avoids reusing closed coroutines.

    ``exited(value, error)`` runs where ``asyncio.run`` ran, once its loop has shut down
    (leftover tasks, async generators, default executor). A nested runner thread holds the
    active invocation until then, so the call cannot settle while the thread lives; a caller
    whose join it outlives gets ``TimeoutError`` and owns none of its outcome.
    """
    def run() -> Any:
        try:
            value = asyncio.run(coro_factory())
        except BaseException as exc:
            exited(None, exc)
            raise
        exited(value, None)
        return value

    try:
        running = asyncio.get_running_loop() is not None
    except RuntimeError:
        running = False
    if not running:  # outside the handler, whose RuntimeError would be every failure's context
        return run()

    # Existing loop: run the coroutine in a sub-thread that joins the invocation's lifetime.
    import contextvars
    from ouroboros.tool_custody import hold_invocation

    holder: Dict[str, Any] = {}
    release = hold_invocation()

    def _runner() -> None:
        try:
            holder["value"] = run()
        except BaseException as exc:
            holder["error"] = exc
        finally:
            release()

    context = contextvars.copy_context()
    thread = threading.Thread(target=lambda: context.run(_runner), name="mcp-sync-runner", daemon=True)
    try:
        thread.start()
    except Exception as exc:  # Thread.start raises these only before the thread exists
        exc.mcp_unsent_joined = True  # nothing was entered, so nothing was sent
        try:
            exited(None, exc)
        finally:
            release()
        raise
    thread.join(timeout=join_timeout)
    if thread.is_alive():
        raise TimeoutError("MCP async runner did not finish before timeout")
    if "error" in holder:
        raise holder["error"]
    return holder.get("value")


# Manager singleton.


def normalize_listing(cfg: MCPServerConfig, tools_raw: list, complete: bool) -> tuple:
    """Pure provider presentation shared by publication, seeding and adoption."""
    tools_raw, literal_omissions = filter_schema_literals(tools_raw, lambda text: _redact_error_text(text, cfg))
    normalized = [
        MCPTool(
            server_id=cfg.id,
            raw_name=str(item.get("name") or "").strip(),
            prefixed_name=make_tool_name(cfg.id, item.get("name") or ""),
            description=_redact_error_text(str(item.get("description") or ""), cfg),
            schema=_normalize_input_schema(item.get("input_schema"), cfg),
            metadata=redact_metadata(item.get("metadata") or {}, lambda text: _redact_error_text(text, cfg)),
        )
        for item in tools_raw
        if str(item.get("name") or "").strip()
    ]
    normalized = [tool for tool in normalized if tool.prefixed_name]
    # Drop duplicates caused by slug collisions. A residual collision (the
    # 12-hex tail makes it astronomically rare) DROPS a tool — a capability
    # omission that must be disclosed, not silently swallowed (#447 P1).
    seen: Dict[str, MCPTool] = {}
    deduped: List[MCPTool] = []
    collisions: List[Dict[str, str]] = []
    for tool in normalized:
        if tool.prefixed_name in seen:
            kept = seen[tool.prefixed_name]
            collisions.append({
                "prefixed_name": tool.prefixed_name,
                "kept_raw_name": kept.raw_name,
                "dropped_raw_name": tool.raw_name,
            })
            continue
        seen[tool.prefixed_name] = tool
        deduped.append(tool)
    omission_notes: List[str] = literal_omissions
    if collisions:
        omission_notes.append(
            f"{len(collisions)} tool(s) unavailable due to slug collision: "
            + ", ".join(item["dropped_raw_name"] for item in collisions[:5])
        )
    if not complete:
        omission_notes.append(
            "tool catalog is PARTIAL: listing stopped at the 50-page bound "
            "with more pages remaining"
        )

    return deduped, collisions, omission_notes


class MCPManager:
    """Process-wide MCP server/tool registry."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._enabled = False
        self._tool_timeout_sec = 60
        self._servers: Dict[str, MCPServerRuntime] = {}
        self._configuration_errors: List[Dict[str, Any]] = []
        self._configured = False
        self._settings_fingerprint = ""
        self._configuration_revision = 0
        self._settings_mtime_ns: Optional[int] = None
        self.discovery = Discovery(self)
        self._listing_locks: dict[str, threading.Lock] = {}
        self._catalog_reader = mcp_catalog.CatalogReader()
        self._lister_pid: Optional[int] = None
        # The last server-owned event, separate from passive GET reconfiguration.
        self._listing_fingerprint = ""
        # Test hook; production uses the real async transports.
        self._async_list_tools: Callable[[MCPServerConfig, int], Awaitable[List[Dict[str, Any]]]] = (
            lambda cfg, timeout: _list_tools_async(cfg, timeout_sec=timeout)
        )
        self._async_call_tool: Callable[
            [MCPServerConfig, str, Dict[str, Any], int], Awaitable[ToolResult]
        ] = (
            lambda cfg, name, args, timeout: _call_tool_async(
                cfg, name, args, timeout_sec=timeout
            )
        )

    @property
    def is_lister(self) -> bool:
        return self._lister_pid == os.getpid()

    def become_lister(self) -> None:
        # A forked worker must not inherit its parent's discovery role.
        self._lister_pid = os.getpid()

    # -- configuration ------------------------------------------------------

    _fingerprint = staticmethod(settings_fingerprint)

    def reconfigure(self, settings: Dict[str, Any], *, settings_mtime_ns: Optional[int] = None) -> bool:
        """Rebuild servers, preserving tools for unchanged configs."""
        with self._lock:
            fingerprint = self._fingerprint(settings)
            if self._configured and fingerprint == self._settings_fingerprint:
                if settings_mtime_ns is not None:
                    self._settings_mtime_ns = settings_mtime_ns
                self.rebind()
                return False
            self._configured = True
            self._settings_fingerprint = fingerprint
            self._configuration_revision += 1
            self._settings_mtime_ns = settings_mtime_ns
            self._enabled = bool(settings.get("MCP_ENABLED"))
            try:
                self._tool_timeout_sec = max(1, int(settings.get("MCP_TOOL_TIMEOUT_SEC") or 60))
            except (TypeError, ValueError):
                self._tool_timeout_sec = 60
            self._configuration_errors = []
            from ouroboros.skill_mcp import bind_config  # a skill-bound row launches only what its skill derives now
            new_configs = [bind_config(cfg, previous=self.server_config(cfg.id)) for cfg in parse_servers(
                settings.get("MCP_SERVERS"), settings=settings, errors=self._configuration_errors)]
            self._servers = {cfg.id: self._runtime_for(cfg) for cfg in new_configs}
            from ouroboros.mcp_task_session import retire_changed  # a changed or disabled server ends its sessions
            retire_changed(new_configs if self._enabled else [])
            self._catalog_reader.retain(new_configs)
            self.rebind()
            return True

    def _runtime_for(self, cfg: MCPServerConfig) -> MCPServerRuntime:
        """``cfg``'s runtime: the current one, its listing kept, while the catalog identity holds; else a new one."""
        runtime = self._servers.get(cfg.id)
        if runtime is None or mcp_catalog.identity(runtime.config) != mcp_catalog.identity(cfg):
            runtime = MCPServerRuntime(config=cfg)
        runtime.config = cfg
        return runtime

    def _adopt_catalog(self, runtime: MCPServerRuntime, envelope: Optional[dict]) -> None:
        """ONE post-listing item path for live publication, boot seed and adoption."""
        runtime.catalog = envelope
        items = envelope["items"] if envelope else []
        runtime.tools, runtime.tool_name_collisions, notes = normalize_listing(
            runtime.config, items, bool(envelope and envelope["complete"]))
        notes.extend(envelope.get("schema_omissions", []) if envelope else [])
        runtime.schema_omissions = list(dict.fromkeys(note for note in notes if note.startswith("MCP_SCHEMA_")))
        from ouroboros.tool_effects import record_mcp_annotations  # every process learns the published hints
        record_mcp_annotations(runtime.config.id, items)
        attempt = envelope["latest_attempt"] if envelope else {}
        runtime.last_refreshed = (envelope.get("listed_at") or "") if envelope else ""
        runtime.last_attempted = attempt.get("at", "")
        runtime.last_error = attempt.get("error", "") or ("; ".join(notes) if envelope else "")

    def rebind(self, *, skill: str = "", server_id: str = "", event_queue: Any = None) -> List[str]:
        """Re-derive skill bindings, retire changed sessions and adopt published catalogs, never discovering or
        modifying a resident request array; return unlisted ready servers. Passive reads leave discovery owed
        until an attempt; a worker's event queue asks the lister for it."""
        from ouroboros.mcp_task_session import retire_changed
        from ouroboros.skill_mcp import bind_config

        with self._lock:
            bound = [rt.config for rt in self._servers.values()
                     if rt.config.skill and skill in ("", rt.config.skill) and server_id in ("", rt.config.id)]
        fresh = [(old, bind_config(old)) for old in bound]
        with self._lock:
            for old, cfg in fresh:
                if (runtime := self._servers.get(cfg.id)) is not None and runtime.config is old and cfg != old:
                    self._servers[cfg.id] = self._runtime_for(cfg)
                    retire_changed([rt.config for rt in self._servers.values()] if self._enabled else [])
            for runtime in self._servers.values():
                envelope = self._catalog_reader.load(runtime.config)
                # A failed publication retains the local listing until disk changes.
                if runtime.publication_error:
                    if envelope is runtime.published_before_failure:
                        continue
                    runtime.publication_error = ""
                if envelope is not runtime.catalog:
                    self._adopt_catalog(runtime, envelope)
            unlisted = [cfg.id for _, cfg in fresh if self._enabled and cfg.enabled and not cfg.skill_error
                        and (rt := self._servers.get(cfg.id)) is not None and rt.config == cfg and rt.catalog is None]
        if unlisted and event_queue is not None and not self.is_lister:
            event_queue.put_nowait({"type": "mcp_configuration_changed", "reason": "mcp_dispatch", "skill": skill})
        return unlisted

    def configuration_changed(self, settings: dict, *, reason: str) -> None:
        """Server-owned boot/save/mtime event: prune, then schedule what it owes (``Discovery.owed``)."""
        with self._lock:
            self.reconfigure(settings)
            configs = [rt.config for rt in self._servers.values()]
            mcp_catalog.prune_catalogs(configs)
            mcp_oauth.prune(configs)  # a removed server or a changed address loses its sign-in too
            owed = self.discovery.owed(settings, self._listing_fingerprint, configs if self._enabled else [])
            self._listing_fingerprint = self._settings_fingerprint
        self.discovery.schedule(reason, owed)

    def listed(self, settings: Dict[str, Any]) -> bool:
        """Whether this process's last server-owned configuration event already covered ``settings``."""
        return self._listing_fingerprint == self._fingerprint(settings)

    def catalog_notices(self) -> list[dict]:
        with self._lock:
            if not self._enabled:
                return []
            return [{"id": item["id"], "detail": f"not listed under the current configuration: {item['last_error']}"}
                    for item in self._configuration_errors if item["enabled"]] + [
                    {"id": rt.config.id, "detail": mcp_catalog.catalog_notice(rt)}
                    for rt in self._servers.values() if rt.config.enabled and (
                        not rt.catalog or not rt.catalog.get("complete") or rt.catalog["latest_attempt"].get("partial")
                        or rt.config.skill_error or rt.last_error or rt.publication_error)]

    # -- introspection ------------------------------------------------------

    def is_enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def server_ids(self) -> List[str]:
        with self._lock:
            return list(self._servers.keys())

    def settings_mtime_ns(self) -> Optional[int]:
        with self._lock:
            return self._settings_mtime_ns

    def is_configured(self) -> bool:
        with self._lock:
            return self._configured

    def tool_timeout_sec(self) -> int:
        with self._lock:
            return self._tool_timeout_sec

    def enabled_servers_without_tools(self) -> List[Dict[str, str]]:
        """Only complete empty listings whose latest attempt succeeded in full."""
        with self._lock:
            if not self._enabled:
                return []
            return [{"id": rt.config.id, "last_error": ""} for rt in self._servers.values()
                    if rt.config.enabled and rt.catalog and rt.catalog["complete"] and not rt.catalog["items"]
                    and rt.catalog["latest_attempt"].get("ok") is True
                    and not rt.catalog["latest_attempt"].get("partial") and not rt.config.skill_error]

    def server_records(self) -> Dict[str, Any]:
        """The internal (config, envelope) pairs, notice facts by id, and invalid settings rows."""
        with self._lock:
            return {"enabled": self._enabled, "servers": [(rt.config, rt.catalog) for rt in self._servers.values()],
                    "facts": {key: mcp_catalog.recovery_facts(rt, sdk_available=_MCP_SDK_AVAILABLE, internal=True)
                              for key, rt in self._servers.items()},
                    "invalid": [dict(item) for item in self._configuration_errors]}

    def server_facts(self) -> Dict[str, Dict[str, Any]]:
        """Each enabled server's display name, pin, transport and ``task_session`` lifetime, and redacted
        ``initialize`` instructions (the map's headers)."""
        with self._lock:
            return {rt.config.id: {"name": rt.config.name, "schemas_at_start": rt.config.schemas_at_start,
                                   "transport": rt.config.transport, "task_session": rt.config.task_session,
                                   "instructions": "" if rt.config.skill_error else _redact_error_text(
                                       (rt.catalog or {}).get("instructions", ""), rt.config)}
                    for rt in self._servers.values() if self._enabled and rt.config.enabled}

    def list_tools_for_registry(self) -> List[Dict[str, Any]]:
        """Return enabled MCP tools in ToolRegistry shape."""
        with self._lock:
            if not self._enabled:
                return []
            results: List[Dict[str, Any]] = []
            for runtime in self._servers.values():
                cfg = runtime.config
                if not cfg.enabled or cfg.skill_error:
                    continue
                allowed = set() if mode_has_unrestricted_agency(get_runtime_mode()) else set(cfg.allowed_tools)
                for tool in runtime.tools:
                    if allowed and tool.raw_name not in allowed:
                        continue
                    results.append(
                        {
                            "name": tool.prefixed_name,
                            "description": _model_facing_description(tool),
                            "schema": tool.schema,
                            "server_id": tool.server_id,
                            "raw_name": tool.raw_name,
                            "raw_description": _redact_error_text(tool.description, cfg),
                            "metadata": tool.metadata,
                            "schemas_at_start": cfg.schemas_at_start,
                        }
                    )
            return results

    def tool_name_collisions(self) -> List[Dict[str, str]]:
        """Return provider-name collisions omitted by first-wins normalization."""

        with self._lock:
            if not self._enabled:
                return []
            return [
                dict(item, server_id=runtime.config.id)
                for runtime in self._servers.values()
                if runtime.config.enabled
                for item in runtime.tool_name_collisions
                if (
                    mode_has_unrestricted_agency(get_runtime_mode())
                    or not runtime.config.allowed_tools
                    or item.get("kept_raw_name") in runtime.config.allowed_tools
                    or item.get("dropped_raw_name") in runtime.config.allowed_tools
                )
            ]

    def get_tool(self, prefixed_name: str) -> Optional[Dict[str, Any]]:
        for tool in self.list_tools_for_registry():
            if tool["name"] == prefixed_name:
                return tool
        return None

    def status_payload(self) -> Dict[str, Any]:
        """Return a redacted status snapshot for ``/api/mcp/status``."""
        with self._lock:
            return {
                "enabled": self._enabled,
                "sdk_available": _MCP_SDK_AVAILABLE,
                "sdk_error": _MCP_SDK_IMPORT_ERROR or "",
                "tool_timeout_sec": self._tool_timeout_sec,
                "servers": [*({**item, "sign_in_supported": False} for item in self._configuration_errors),
                            *(mcp_catalog.status_row(rt, sdk_available=_MCP_SDK_AVAILABLE) for rt in self._servers.values())],
            }

    def refresh_server(self, server_id: str, *, expected_identity: str | None = None,
                       expected_consent: str | None = None) -> Dict[str, Any]:
        """Serialize one listing. Post-sign-in work carries its saved config and consent, both private."""
        self.rebind(server_id=server_id)
        with self._lock:
            cfg = self.server_config(server_id)
            expected = (mcp_catalog.identity(cfg) if cfg else "") if expected_identity is None else expected_identity
            serial = self._listing_locks.setdefault(server_id, threading.Lock())
        with serial:
            if cfg and cfg.skill:  # a grant/payload can be withdrawn while the listing lock is held elsewhere
                self.rebind(server_id=server_id)
            return self._refresh_server(server_id, expected, expected_consent)

    def _refresh_server(self, server_id: str, expected_identity: str, expected_consent: str | None) -> Dict[str, Any]:
        unavailable = mcp_catalog.refresh_unavailable
        stale = f"stale MCP refresh discarded for server {server_id!r}"
        if expected_consent is not None:
            self.discovery.adopt_saved(confirm=True)
        with self._lock:
            runtime = self._servers.get(server_id)
            if expected_identity != (mcp_catalog.identity(runtime.config) if runtime else ""):
                return unavailable(stale, code="MCP_REFRESH_STALE", not_started=True)
            if not self._enabled:
                return unavailable("MCP client is disabled.", code="MCP_DISABLED", not_started=True)
            if runtime is None:
                for error in self._configuration_errors:
                    if error["id"] == server_id:
                        return unavailable(error["last_error"], code=error["code"], not_started=True)
                return unavailable(f"unknown server id: {server_id!r}", not_started=True)
            cfg, timeout = runtime.config, self._tool_timeout_sec
            if not cfg.enabled:
                return unavailable(f"MCP server {server_id!r} is disabled.", code="MCP_DISABLED", not_started=True)
            if cfg.skill_error:
                return unavailable(cfg.skill_error, code="MCP_SKILL_UNAVAILABLE", not_started=True)
            consent = mcp_oauth.listing_snapshot(cfg)
            if expected_consent is not None and (consent is None or consent[0] != expected_consent or consent[1]):
                return unavailable(stale, code="MCP_REFRESH_STALE", not_started=True)
        from ouroboros.owner_pause import OwnerPauseRefused

        items, complete, error, instructions, auth = None, False, "", "", None
        schema_omissions = []
        try:
            with mcp_oauth.listing_scope(cfg, consent):
                raw = _run_async(lambda: self._async_list_tools(cfg, timeout), join_timeout=timeout + 3)
            raw, instructions = mcp_catalog.split_instructions(raw)
            raw, schema_omissions = filter_schema_literals(raw, lambda text: _redact_error_text(text, cfg))
            items, complete = mcp_catalog.sanitize_items(raw, lambda text: _redact_error_text(text, cfg))
        except OwnerPauseRefused as exc:
            return unavailable(f"MCP listing NOT STARTED: {exc}", not_started=True)
        except mcp_oauth.StaleRequest:
            return unavailable(stale, code="MCP_REFRESH_STALE", not_started=False)
        except BaseException as exc:  # noqa: BLE001 - retain last-known tools on every failure
            error = _exception_text(exc, cfg)
            if isinstance(exc, mcp_oauth.MCPAuthRequired):
                auth = exc
        at = datetime.now(timezone.utc).isoformat()
        if expected_consent is not None:
            self.discovery.adopt_saved(confirm=True)
        with mcp_oauth.consent_publication(cfg, consent) as locked, self._lock:
            target = self._servers.get(server_id)
            # A refusal can itself drop the token. Its observation under the grant lock, not its code,
            # permits this attempt to be recorded under the resulting unsigned state.
            observed = auth.observed_consent if auth is not None and auth.observed_consent is not None else consent
            if (target is not runtime or mcp_catalog.identity(target.config) != expected_identity
                    or (locked and mcp_oauth.listing_snapshot(cfg) != observed)):
                return unavailable(stale, code="MCP_REFRESH_STALE", not_started=False, complete=complete,
                                   partial=items is not None and not complete)
            if not locked:
                return unavailable("MCP catalog publication is unconfirmed while sign-in is busy.",
                                   code="MCP_REFRESH_ERROR", not_started=False,
                                   complete=complete, partial=items is not None and not complete)
            previous = target.catalog or {}
            retained = bool(previous.get("listed_at") and (items is None or (previous["complete"] and not complete)))
            envelope = mcp_catalog.attempt_envelope(cfg, target.catalog, at=at, error=error, items=items, complete=complete,
                                                   schema_omissions=schema_omissions,
                                                   instructions=_redact_error_text(instructions, cfg))
            target.published_before_failure = self._catalog_reader.load(cfg)
            try:
                mcp_catalog.publish(cfg, envelope)
                loaded = self._catalog_reader.load(cfg)
                if loaded != envelope:
                    raise OSError("published catalog did not match this attempt")
                envelope = loaded
                target.publication_error = ""
            except Exception as exc:
                target.publication_error = _exception_text(exc, cfg)
                log.warning("MCP catalog publication failed for %s: %s", cfg.id, target.publication_error)
            self._adopt_catalog(target, envelope)
            return mcp_catalog.refresh_result(target, retained_previous=retained, complete=complete,
                                              auth=auth, signed_in=bool(observed and observed[0]))

    def server_config(self, server_id: str) -> Optional[MCPServerConfig]:
        with self._lock:
            runtime = self._servers.get(server_id)
            return runtime.config if runtime else None

    def refresh_all(self) -> Dict[str, Any]:
        """Server-owned refresh of every enabled server, publishing each on completion."""
        with self._lock:
            if not self._enabled:
                return {"refreshed": {}, "error": "MCP client is disabled."}
            ids = [key for key, rt in self._servers.items() if rt.config.enabled]
        return {"refreshed": {key: self.refresh_server(key) for key in ids}}

    def refresh_all_background(self, *, reason: str = "settings") -> None:
        """Schedule a listing on this manager's single background owner."""
        self.discovery.refresh(reason)

    def test_server(self, raw_config: Dict[str, Any], *, settings: Optional[Dict[str, Any]] = None,
                    saved: bool = False) -> Dict[str, Any]:
        """Probe without saving settings or publishing a catalog; ``saved`` selects the stored row, never a form."""
        errors: List[str] = []
        cfg = normalize_server_config(raw_config, settings=settings, errors=errors)
        if cfg is None:
            return {"ok": False, "code": "MCP_CONFIG_ERROR", "error": "Invalid MCP server config: " + "; ".join(errors)}
        from ouroboros.skill_mcp import bind_config
        cfg = bind_config(cfg)
        if cfg.skill_error:
            return {"ok": False, "code": "MCP_SKILL_UNAVAILABLE", "error": cfg.skill_error}
        timeout = self._tool_timeout_sec
        try:
            with mcp_oauth.testing(saved=saved):
                tools_raw = _run_async(lambda: self._async_list_tools(cfg, timeout), join_timeout=timeout + 3)
        except mcp_oauth.StaleRequest as exc:
            return {"ok": False, "code": exc.code, "error": str(exc)}
        except BaseException as exc:  # noqa: BLE001
            return {"ok": False, "error": _exception_text(exc, cfg)}
        tools_raw, instructions = mcp_catalog.split_instructions(tools_raw)
        truncated = any(isinstance(t, dict) and t.get("_pagination_truncated") for t in tools_raw)
        tools_raw = [t for t in tools_raw if not (isinstance(t, dict) and t.get("_pagination_truncated"))]
        tools_raw, literal_omissions = filter_schema_literals(tools_raw, lambda text: _redact_error_text(text, cfg))
        return {
            "ok": True,
            "server_id": cfg.id,
            "tool_count": len(tools_raw),
            "configuration_warnings": list(cfg.configuration_warnings),
            **({"instructions": _redact_error_text(instructions, cfg)} if instructions else {}),
            **({"schema_omissions": literal_omissions} if literal_omissions else {}),
            **({"pagination_truncated": True} if truncated else {}),
            "tools": [
                {
                    "name": str(t.get("name") or ""),
                    "description": _redact_error_text(str(t.get("description") or ""), cfg),
                    "metadata": redact_metadata(t.get("metadata") or {}, lambda text: _redact_error_text(text, cfg)),
                }
                for t in tools_raw
            ],
        }

    def _resolve_locked(self, prefixed_name: str) -> tuple[MCPNameResolution, Any, Any]:
        """Exact catalog lookup (caller holds ``self._lock``): (fact, config, tool)."""
        if not self._enabled:
            return MCPNameResolution("mcp_disabled"), None, None
        parsed = parse_tool_name(prefixed_name)
        server = parsed["server_slug"] if parsed else ""
        runtime = self._servers.get(server)
        if runtime is None:
            broken = next((item for item in self._configuration_errors
                           if server and item["id"] == server and item["enabled"]), None)
            if broken is not None:
                detail = f"its configuration is invalid: {broken['last_error']}"
                return MCPNameResolution("catalog_unavailable", server, detail=detail), None, None
            return MCPNameResolution("not_found"), None, None
        cfg = runtime.config
        if not cfg.enabled:
            return MCPNameResolution("server_disabled", cfg.id), cfg, None
        if cfg.skill_error:  # its skill cannot run it now: that fact, before any catalog evidence
            return MCPNameResolution("skill_unavailable", cfg.id, detail=cfg.skill_error), cfg, None
        allowed = set() if mode_has_unrestricted_agency(get_runtime_mode()) else set(cfg.allowed_tools)
        for tool in runtime.tools:
            if tool.prefixed_name == prefixed_name:
                status = "disallowed" if allowed and tool.raw_name not in allowed else "callable"
                return MCPNameResolution(status, cfg.id, tool.raw_name), cfg, tool
        envelope = runtime.catalog or {}
        attempt = envelope.get("latest_attempt") or {}
        if not envelope.get("complete") or attempt.get("ok") is False or attempt.get("partial"):
            return MCPNameResolution("catalog_unavailable", cfg.id,
                                     detail=mcp_catalog.catalog_notice(runtime)), cfg, None
        return MCPNameResolution("not_found", cfg.id,
                                 detail=f"absent from the listing of {runtime.last_refreshed}"), cfg, None

    def resolve_tool_name(self, prefixed_name: str) -> MCPNameResolution:
        """The current catalog's fact for one name; performs no transport or refresh."""
        with self._lock:
            return self._resolve_locked(prefixed_name)[0]

    def _task_session_live(self, cfg: MCPServerConfig, register: Optional[Callable[[], None]] = None) -> bool:
        """Whether ``cfg`` is still this manager's task-session configuration; ``register`` runs under the lock
        ``reconfigure`` retires sessions under, so every later retirement sees what it registers."""
        from ouroboros.mcp_task_session import session_identity

        with self._lock:
            runtime = self._servers.get(cfg.id) if self._enabled else None
            if runtime is None or runtime.config.skill_error or session_identity(runtime.config) != session_identity(cfg):
                return False
            if register is not None:
                register()
            return True

    def _call_tool_result(
        self, prefixed_name: str, arguments: Dict[str, Any], ctx: Any = None, check_types: bool = False,
    ) -> ToolResult:
        """Invoke one MCP tool while retaining host-attested provider facts. The calling task's ``ctx`` lets
        ``mcp_result_images`` keep and project returned images; ``check_types``: by the very schema resolved here."""
        self.rebind(server_id=(parse_tool_name(prefixed_name) or {}).get("server_slug", ""),
                    event_queue=getattr(ctx, "event_queue", None))
        with self._lock:
            resolution, cfg, tool = self._resolve_locked(prefixed_name)
            timeout = self._tool_timeout_sec
        if resolution.status != "callable":
            return resolution.refusal(prefixed_name)
        if check_types and (refused := json_type_refusal(prefixed_name, tool.schema, arguments or {})):
            return refused
        from ouroboros.owner_pause import OwnerPauseRefused, _TOOL_OPERATION, record_mcp_call_returned
        from ouroboros.llm_attempt import PhysicalDispatchInterrupted
        from ouroboros.mcp_task_session import TaskSessionStopped, call_tool as session_call
        from ouroboros.mcp_result_images import project_returned, with_returned
        from ouroboros.store import StoreError
        from ouroboros.tool_custody import external_handoff
        confirmed = external_handoff("mcp_transport")

        def unsent(exc: Any) -> bool:  # no transport entry or joined cleanup; an answer disqualifies either
            active = _TOOL_OPERATION.get()
            return (getattr(exc, "mcp_unsent_joined", False) is True or bool(
                isinstance(exc, OwnerPauseRefused) and active and active[2].get("not_started") is True)
            ) and not mcp_catalog.call_answered(exc)

        def exited(value: Any, error: Optional[BaseException]) -> None:
            # This invocation's local call is over, whatever its outcome. Only the server's answer, even one the
            # client could not read or a refusal, or a proven no-send ends the remote duty too; nothing is ever resent.
            record_mcp_call_returned(prefixed_name)
            if (error is None and value is not None) or mcp_catalog.call_over(error) or unsent(error):
                confirmed()
        restarted = ""  # a task session's one host note: this call ran on a new process (mcp_task_session)
        masks = [cfg]  # the last one masks this call's text; a task session appends a copy with its callback tokens
        try:
            if cfg.task_session:  # the calling task loop's own session; adapted exactly as a per-call raw result
                returned, restarted = session_call(cfg, tool.raw_name, arguments or {}, timeout, exited, ctx,
                                                   live=self._task_session_live, projecting=masks.append)
                result = with_returned(_tool_result_from_call_result(returned), returned)  # as the per-call _do()
            else:
                result = _run_async(lambda: self._async_call_tool(cfg, tool.raw_name, arguments or {}, timeout),
                                    join_timeout=timeout + 3, exited=exited)
            if not isinstance(result, ToolResult):
                raise TypeError("MCP transport returned a non-ToolResult outcome")
        except TaskSessionStopped as exc:  # owner control is neither a server failure nor a timeout
            mcp_catalog.note_failed_call(cfg, exc, method=tool.raw_name)  # keep an answer observed before Stop
            return exc.refusal()
        except BaseException as exc:  # noqa: BLE001 - any failure is reported
            if isinstance(exc, PhysicalDispatchInterrupted):
                raise  # caller control is not a provider error; exited() already settled proven no-send custody
            timed_out = isinstance(exc, (asyncio.TimeoutError, TimeoutError))  # distinct before Python 3.11
            if mcp_catalog.call_answered(exc):
                self.discovery.answered(cfg, tool.raw_name, getattr(ctx, "event_queue", None))
                marker = "MCP_TOOL_TIMEOUT" if timed_out else "MCP_TOOL_ERROR"
                detail = _model_facing_result(cfg, tool.raw_name, f"⚠️ {marker}: " + _exception_text(exc, masks[-1], after_mcp_answer=True))
                note = ("The MCP server answered the tool call, but the client could not finish handling its response. "
                        f"Reconcile the original operation before repeating it. Settings: send_links place mcp-server/{cfg.id}.")
                return ToolResult(status="timeout" if timed_out else "error", code="MCP_TIMEOUT" if timed_out else "MCP_ERROR",
                                  text=f"{detail}\n\n{note}", producer_text=detail, host_annotations=(note,),
                                  meta={"dynamic_provider": True, "mcp_server_answered": True,
                                        "mcp_call_not_sent": False, "operation_outcome": "unknown"})
            if timed_out:
                not_sent, closing = mcp_catalog.call_no_send(exc, joined=unsent(exc))
                text = (
                    f"⚠️ MCP_TOOL_TIMEOUT: server {cfg.id!r} did not respond in {timeout}s. "
                    + ("The tool call was not submitted; its session and transport have closed."
                       if not_sent else "The tool call was not submitted; its session is closing and its server's "
                       "exit is not confirmed yet." if closing else mcp_catalog.UNKNOWN_OUTCOME)
                ) + server_stderr_note(exc)
                mcp_catalog.note_failed_call(cfg, exc, method=tool.raw_name)
                return ToolResult(status="timeout", code="MCP_TIMEOUT", text=text,
                                  meta={"mcp_call_not_sent": not_sent or closing,
                                        "operation_outcome": "completed_no_effect" if not_sent else "unknown"})
            if isinstance(exc, mcp_oauth.MCPAuthRequired):  # no tools/call reply; the sign-in challenge ran nothing there
                observed = exc.observed_consent
                meta = {"dynamic_provider": True, "mcp_call_not_sent": True}
                with mcp_oauth.consent_publication(cfg, observed) as locked, self._lock:
                    current = self.server_config(cfg.id)
                    if (current is None or mcp_catalog.identity(current) != mcp_catalog.identity(cfg)
                            or (locked and observed is not None and mcp_oauth.listing_snapshot(cfg) != observed)):
                        return ToolResult(status="unavailable", code="MCP_UNAVAILABLE",
                                          text=str(mcp_oauth.StaleRequest()), meta=meta)
                    if not locked:
                        return ToolResult(status="unavailable", code="MCP_UNAVAILABLE",
                                          text="The current MCP sign-in could not be confirmed.", meta=meta)
                    mcp_catalog.note_failed_call(cfg, exc, method=tool.raw_name)
                return ToolResult(status="unavailable", code="MCP_AUTH_REQUIRED", text=f"⚠️ {exc}",
                                  meta={**meta, "sign_in_reason": exc.reason})
            if isinstance(exc, mcp_oauth.StaleRequest):
                return ToolResult(status="unavailable", code="MCP_UNAVAILABLE", text=str(exc),
                                  meta={"dynamic_provider": True, "mcp_call_not_sent": unsent(exc)})
            not_sent, closing = mcp_catalog.call_no_send(exc, joined=unsent(exc))
            if not_sent and isinstance(exc, (OwnerPauseRefused, StoreError)):
                from ouroboros.tools.tool_result import launch_refusal_result
                return _replace_tool_result(launch_refusal_result(exc),
                                            meta_updates={"mcp_call_not_sent": True})
            mcp_catalog.note_failed_call(cfg, exc, method=tool.raw_name)  # a local refusal or interruption says nothing
            detail = _model_facing_result(cfg, tool.raw_name, f"⚠️ MCP_TOOL_ERROR: {_exception_text(exc, masks[-1])}")
            note = mcp_catalog.outcome_note(exc, unsent=not_sent or closing)
            return ToolResult(status="error", code="MCP_ERROR", text="\n\n".join((detail, *note)),
                              producer_text=detail if note else None, host_annotations=note,
                              meta={"dynamic_provider": True, "mcp_call_not_sent": not_sent or closing,
                                    "operation_outcome": "completed_no_effect" if not_sent else "unknown"})
        # The remote call is complete here; projecting it never turns it into a failure. An isError answer is an answer.
        self.discovery.answered(cfg, tool.raw_name, getattr(ctx, "event_queue", None))
        if result.status == "ok" and getattr(ctx, "drive_root", None):  # a post I made as an account: never my human's
            from ouroboros.own_sends import record_result
            from ouroboros.tool_access import canonical_data_root
            record_result(canonical_data_root(ctx), tool.metadata, result.text, via=f"mcp:{cfg.id}/{tool.raw_name}")
        projected = project_returned(result, getattr(result, "returned", None), ctx, masks[-1], tool.raw_name)
        if projected is None:
            projected = _replace_tool_result(result, text=_model_facing_result(
                cfg, tool.raw_name, _redact_error_text(result.text, masks[-1])))
        final = _replace_tool_result(projected, meta_updates={"dynamic_provider": True})
        return final if not restarted else ToolResult(  # host text after either projection, outside the server's frame
            status=final.status, code=final.code, text=f"{final.text}\n\n{restarted}", meta=final.meta,
            producer_text=final.text if final.producer_text is None else final.producer_text,
            host_annotations=(*final.host_annotations, restarted))

    def call_tool(self, prefixed_name: str, arguments: Dict[str, Any]) -> str:
        """Synchronously invoke an MCP tool and return its text projection."""
        return self._call_tool_result(prefixed_name, arguments).text


_manager_lock = threading.Lock()
_manager: Optional[MCPManager] = None


def get_manager() -> MCPManager:
    """Return the process-global manager."""
    global _manager
    with _manager_lock:
        if _manager is None:
            _manager = MCPManager()
        return _manager


def adopted_server_records() -> Optional[Dict[str, Any]]:
    """Read the current manager's records without creating or reconfiguring it."""
    with _manager_lock:
        manager = _manager
    return manager.server_records() if manager is not None else None


def reset_manager_for_tests() -> None:
    """Drop the module-level singleton for tests."""
    global _manager
    with _manager_lock:
        _manager = None


def reconfigure_from_settings(settings: Dict[str, Any]) -> None:
    """Reconfigure the global manager from settings."""
    get_manager().reconfigure(settings)


def ensure_configured_from_settings(*, event_queue: Any = None) -> None:
    """Adopt catalogs on reads; server settings-mtime changes also run configuration_changed."""
    manager = get_manager()
    manager.rebind(event_queue=event_queue)
    manager.discovery.adopt_saved(discover="settings-file")


def configuration_changed(*, reason: str = "settings") -> None:
    """Called only by server-owned boot and Settings-save handlers."""
    get_manager().discovery.adopt_saved(configuration_event=reason)


def _call_mcp_tool_result(name: str, arguments: Dict[str, Any], ctx: Any = None, check_types: bool = False) -> ToolResult:
    """Internal typed ToolRegistry call helper; ``ctx`` is the calling task's context."""
    return get_manager()._call_tool_result(name, arguments or {}, ctx, check_types)
