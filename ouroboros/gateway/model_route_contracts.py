"""Model-route Settings previews and the maximum-response acknowledgement: their own module beside ``contracts.py``.

Descriptive TypedDicts. The producers are
``ouroboros/search_routes.py`` (the built-in ``web_search`` Source/Model) and
``ouroboros/response_limits.py`` (an exact route's maximum response), served by ``GET /api/settings``
with ``websearch_preview=1`` / ``response_limit_preview=1`` and ``POST /api/owner/capability-ack``."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

try:  # Python 3.11+
    from typing import Literal, NotRequired, TypedDict  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - CI supports Python 3.10.
    from typing_extensions import Literal, NotRequired, TypedDict  # type: ignore[assignment]

__all__ = ["WebSearchLeg", "WebSearchSource", "WebSearchRoute", "ResponseLimit", "ResponseCeiling", "ResponseLimitRoute",
           "InheritedRoleWindow", "ResponseLimitPreview", "ResponseLimitAckResponse", "CapabilityAckRequest",
           "ContextWindowAck", "ContextWindowClear", "ContextWindowAckResponse"]


class WebSearchLeg(TypedDict):
    """One built-in search transport the resolver may try, in order."""

    source: str  # openai | openrouter | anthropic | ddgs | deepseek | plugin:<skill>
    backend: str
    model: str  # the wire model; empty for ddgs, deepseek and a skill
    model_source: Literal["selection", "provider_default"]  # provider_default: the source's recommended model
    connection: NotRequired[str]  # the named connection whose key this leg uses; absent: the built-in one
    query_max_chars: NotRequired[int]  # the longest query this transport accepts (deepseek)
    # Only on an ``unavailable`` leg: the locally known cause, never a provider probe.
    unavailable_reason: NotRequired[Literal["no_credentials", "package_missing", "legacy_openai_base_url",
                                            "needs_confirmation", "unavailable"]]  # the last two: a skill's status


class WebSearchSource(TypedDict):
    """A skill as the Source of built-in web_search (``search_sources``), for display: no key, no private address part."""

    id: str  # plugin:<skill>, the value of OUROBOROS_WEBSEARCH_BACKEND
    title: str
    recipient: str  # who gets a query: scheme, host and port, "(path hidden)" if there is more; empty while unavailable
    status: Literal["ready", "needs_confirmation", "unavailable"]
    reason: str  # unavailable: why and what to do; renewal: changed binding; ready or first confirmation: empty
    confirmation_token: NotRequired[str]  # owner preview only while confirmation is needed; Save repeats it


class WebSearchRoute(TypedDict):
    """``search_routes.resolve_web_search_route``: a skill's own tools, MCP and browser tools are not part of it."""

    scope: Literal["builtin_web_search"]
    source: str  # auto, or one strict source
    extension_source: NotRequired[WebSearchSource]  # under a skill Source
    model: str  # the selection as saved or drafted; empty follows each source's recommended model
    primary: str  # full model route for Processing, even when unavailable, or "" if none
    legs: List[WebSearchLeg]  # eligible, in order
    unavailable: List[WebSearchLeg]  # each names its unavailable_reason
    note: str
    error: NotRequired[str]  # the selection has no built-in transport
    ignored_legacy_model: NotRequired[str]  # a saved bare model the Anthropic source does not apply
    unapplied_model: NotRequired[str]  # a saved model Auto's transports, the DeepSeek source or a skill do not apply


class ResponseLimit(TypedDict):
    """``response_limits.ResponseLimit``: one exact route's maximum response, separate from its window."""

    max_output_tokens: int  # 0 = unknown, never a cap
    status: str
    source: str  # owner_ack, a metadata source, or none
    observed_at: str
    stale: bool
    route_fp: str


class ResponseCeiling(TypedDict):
    """``response_limits.saved_response_ceiling``: the number the owner saved for this route, apart from the
    effective ``ResponseLimit`` (a smaller fresh metadata maximum governs under a legacy shared ceiling)."""

    max_output_tokens: int  # 0 = none saved, or an explicit Auto when source is owner_ack
    source: str  # owner_ack, legacy_owner_ceiling (an older shared number to confirm or clear), or none
    route_fp: str


class ResponseLimitRoute(TypedDict):
    """The endpoint and account the previewed model's send reaches."""

    provider: str
    model: str
    base_url: str
    use_local: bool
    options: Optional[Dict[str, Any]]  # a subscription's exact account binding, else null


class InheritedRoleWindow(TypedDict):
    """The source setting before account evidence, separate from the effective window."""

    role: str
    tokens: int
    limited_by_account: bool


class ResponseLimitPreview(TypedDict):
    """``GET /api/settings?response_limit_preview=1``: stores nothing."""

    route: ResponseLimitRoute
    response_limit: ResponseLimit  # the effective maximum a send uses
    response_ceiling: ResponseCeiling  # what Settings shows in the field and Apply confirms or clears
    window: Dict[str, Any]  # context_view_facts.window_projection
    window_inheritance: Optional[InheritedRoleWindow]
    window_route: Dict[str, Any]  # the window acknowledgement's independent fingerprint
    window_ack: bool  # Whether a confirmation can be cleared.
    route_notes: List[Dict[str, Any]]  # what its server showed of its chat template (local_role_order.route_notes)


class ResponseLimitAckResponse(TypedDict):
    """``POST /api/owner/capability-ack`` with ``max_output_tokens`` (0 = Auto, explicit on OpenRouter)."""

    ok: Literal[True]
    ack: ResponseLimit


class CapabilityAckRequest(TypedDict):
    """``POST /api/owner/capability-ack``: the owner vouches for one exact route. With
    ``max_output_tokens`` present it records that route's maximum response (0 = Auto, explicit on OpenRouter);
    otherwise ``window_tokens`` records its context window (0 removes its matching acknowledgement).
    With no OpenRouter ``base_url``, ``route_fp`` must match the connection's current endpoint
    when supplied, or the request is refused (400; refresh the preview). An explicit URL names that endpoint directly.
    It writes acknowledgement evidence, never settings; repeating it overwrites the same record."""

    provider: str
    model: str
    base_url: NotRequired[str]
    options: NotRequired[Dict[str, Any]]  # a subscription's exact account binding
    headers: NotRequired[Dict[str, Any]]  # context window only
    route_fp: NotRequired[str]
    max_output_tokens: NotRequired[int]
    window_tokens: NotRequired[int]
    note: NotRequired[str]  # context window only


class ContextWindowAck(TypedDict):
    """``capability_evidence.record_owner_ack``: an owner-asserted context window for one route."""

    route_fp: str
    window_tokens: int
    owner: str
    ts: str
    note: str
    route: Dict[str, Any]  # {provider, base_url, model, headers: [[k, v]], options: [[k, v]]}
    binding_evidence: NotRequired[Dict[str, Any]]  # a subscription route's current account binding


class ContextWindowClear(TypedDict):
    """The receipt for a zero-window request, with no assertion fields."""

    route_fp: str
    window_tokens: Literal[0]
    removed: bool


class ContextWindowAckResponse(TypedDict):
    """``POST /api/owner/capability-ack`` with ``window_tokens``."""

    ok: Literal[True]
    ack: ContextWindowAck | ContextWindowClear
