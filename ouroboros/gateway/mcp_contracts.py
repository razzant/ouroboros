"""Saved MCP server status, listing and sign-in wire shapes."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

try:  # Python 3.11+
    from typing import NotRequired, Required, TypedDict  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - CI supports Python 3.10.
    from typing_extensions import NotRequired, Required, TypedDict  # type: ignore[assignment]


class McpListingAttempt(TypedDict):
    """The latest listing attempt, independent of any retained successful listing."""

    at: str
    ok: bool
    error: str
    partial: bool


class McpLatestCall(TypedDict, total=False):
    """The last change in whether the server answered, with no call or server prose."""

    ok: bool  # a tool-level isError answer still counts as an answer
    code: str  # the transport failure kind, else empty
    at: str  # when this state changed, not when it was last checked
    since: Optional[str]  # start of this unanswered series, if known


class McpSignIn(TypedDict, total=False):
    """A remote server's sign-in (``mcp_oauth.status``), present once it asked for one."""

    state: Required[str]  # signed_in | sign_in_required
    reason: str  # not_signed_in | refresh_rejected | token_rejected | expired | insufficient_scope | signed_out ...
    since: Optional[str]
    issuer: str
    pending: bool  # a sign-in was begun and not completed
    pending_id: str  # public label matching this pending sign-in to its Begin response
    required_scope: str  # with insufficient_scope: what a new sign-in asks for
    required_scope_since: Optional[str]  # when that gap opened; None when an old record kept none


class McpServerStatus(TypedDict, total=False):
    """One server identity. A rejected row reports its config error and zero tools."""

    id: Required[str]
    name: str
    enabled: Required[bool]
    configured_count: int  # MCP_ID_AMBIGUOUS groups all configured entries claiming this identity
    transport: str
    url: str  # credentials redacted
    auth_header: Any
    auth_configured: bool
    header_names: List[str]
    allowed_tools: List[str]
    cwd: str
    env_from_settings: Any
    configuration_warnings: List[str]
    schemas_at_start: bool  # the owner's pin: ask for call schemas from task start (Low/Max); grants and model limits apply
    task_session: bool  # stdio: one task loop's calls share one session (listings stay per call)
    browser_policy: bool  # that session's process may ask the host's browser policy per request
    skill: str  # owning skill name, or "" for a server configured directly
    skill_error: str  # why the skill-owned server is unavailable, or ""
    instructions: str  # the server's own usage text from initialize, untrusted
    map_tokens: int  # this server's part of the connections map (Main, Low/Max)
    schema_tokens: int  # all its call schemas, loaded or not
    tool_count: Required[int]
    tools: List[Dict[str, Any]]  # {name, prefixed_name, description}
    tool_name_collisions: List[Dict[str, Any]]
    last_error: Required[Optional[str]]
    last_refreshed: Any
    last_attempted: Any
    listed_at: Optional[str]
    latest_attempt: Optional[McpListingAttempt]
    latest_call: McpLatestCall
    complete: bool  # the effective catalog, possibly retained from an older attempt
    publication_error: str
    code: str
    sign_in_supported: bool  # whether this configuration can use the built-in sign-in
    sign_in: McpSignIn


class McpStatusResponse(TypedDict):
    """``GET /api/mcp/status``: configuration and the last listed tools; makes no network call."""

    enabled: bool
    sdk_available: bool
    sdk_error: Any
    tool_timeout_sec: Any
    servers: List[McpServerStatus]
    weights: Dict[str, int]  # {tools, map_tokens, schema_tokens_from_task_start}: catalog potential
    server_list_token: NotRequired[str]  # Settings' _meta.tokens.MCP_SERVERS for this snapshot; absent on older servers


class McpRefreshRequest(TypedDict, total=False):
    """``POST /api/mcp/refresh``: one server, or every server without ``server_id``. Safe to repeat."""

    server_id: str
    if_unchanged: Dict[str, str]  # MCP_SERVERS token of the editor's saved list; mismatch: 409 MCP_SETTINGS_CHANGED


class McpListingResult(TypedDict, total=False):
    """A single attempt. ``complete`` and ``partial`` describe this attempt. ``published`` can also describe
    a recorded failure. Count and date name the effective catalog, including a retained one or a proven
    empty listing; omitted without evidence. ``not_started`` is omitted when transport entry is unknown."""

    ok: bool
    complete: bool
    partial: bool
    retained_previous: bool
    listed_at: str
    tool_count: int
    published: bool
    publication_error: str
    error: str
    code: str
    reason: str  # only a current MCP_AUTH_REQUIRED refusal
    signed_in: bool  # true only when insufficient_scope leaves a grant
    not_started: bool


class McpRefreshResponse(McpListingResult, total=False):
    """One server: ``{server_id, ok, ...}``. Every server: ``{refreshed: {server_id: one-server answer}}``,
    plus ``error`` when MCP is disabled."""

    server_id: str
    configuration_warnings: List[str]
    tool_name_collisions: List[Dict[str, Any]]
    tools: List[Dict[str, Any]]
    refreshed: Dict[str, Any]


class McpSignInRequest(TypedDict, total=False):
    """``POST /api/mcp/sign-in``: ``begin`` (answers the provider page to open), ``complete`` (the provider's
    return: ``state`` with ``code`` or ``error``, or the address the browser stopped on as ``returned_url``) or
    ``sign_out``. ``client_id``/``client_secret``: the owner's own registration where a provider has no other.
    ``complete`` with ``server_id`` requires the returned state to name that server."""

    action: Required[str]
    server_id: str
    state: str
    code: str
    iss: str
    error: str
    error_description: str
    returned_url: str
    client_id: str
    client_secret: str
    if_unchanged: Dict[str, str]  # MCP_SERVERS token; omitted for the automatic provider return


class McpSignInResponse(TypedDict, total=False):
    """On completion, ``ok`` confirms the sign-in exchange; ``listing`` answers separately for reading tools.
    ``ok: false`` carries ``code`` (``MCP_AUTH_REQUIRED`` with its ``reason``, or ``MCP_UNAVAILABLE`` with reason
    ``not_sent``: stopped here before anything changed at the provider, its technical ``detail`` apart) and ``error``."""

    ok: Required[bool]
    server: str
    url: str
    redirect_uri: str
    pending_id: str  # begin only; never the OAuth state
    scope: str
    revoked: Optional[bool]
    listing: McpListingResult
    code: str
    reason: str
    error: str
    detail: str


class McpTestRequest(TypedDict, total=False):
    """``POST /api/mcp/test``: probe once without saving settings or publishing tools. ``server_id`` alone
    probes the saved row, which may record a sign-in challenge. ``server`` is a draft; include ``server_id``
    to fill masked values from the saved row."""

    server_id: str
    server: Dict[str, Any]
    if_unchanged: Dict[str, str]  # MCP_SERVERS token when server_id selects a saved row


class McpTestResponse(TypedDict, total=False):
    """A failed probe is 200 with ``ok: false``; a stale settings condition is refused before probing."""

    ok: Required[bool]
    server_id: str
    tool_count: int
    configuration_warnings: List[str]
    pagination_truncated: bool
    tools: List[Dict[str, Any]]  # {name, description}
    code: str
    error: str
