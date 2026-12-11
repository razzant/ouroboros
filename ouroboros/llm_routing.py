"""Provider target resolution, client construction and route affinity.

Which provider a model id belongs to, which credentials and base url that route
uses, which client object serves it (cached, proxy-free, async or local), and
which affinity key keeps repeat calls on one warm upstream — all of it is the
same question: where does this call go. The probe entry points live here because
they answer that question about a route without being a chat turn; their
transport is ``llm_probe``'s, so a probe never touches the chat retry, fallback
or capability-learning paths.
"""


from __future__ import annotations

import copy
import contextlib
import functools
import contextvars
import hashlib
import json
import logging
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ouroboros.request_wire_recovery import request_wire_scoped
from ouroboros.model_wait import dispatch_deadline_remaining_sec
from ouroboros import opencode_go, qwencloud
from ouroboros.openrouter_attribution import (
    OPENROUTER_APP_HEADERS, is_openrouter_endpoint, is_public_openrouter_api, openrouter_capability_base_url,
    openrouter_connection_base_url,
)
from ouroboros.transport_custody import (  # noqa: F401 -- the names this module published before they moved
    ProviderNotDispatched, apply_processing_preference, attempt_pricing_fields, carries_add_on_charge,
    processing_transport_modes, provider_reported_cost_only, routing_admits_any_endpoint, sealed_provider_routing,
    single_physical_send_active, submitted_processing_mode,
)
from ouroboros.provider_connections import (
    connection_dispatch_account, connection_rows, connection_values, require_connection_credential, settings_snapshot,
)
from ouroboros.provider_models import (
    ACTIVE_MODEL_SETTING_KEYS,
    AIMLAPI_BASE_URL,
    CONNECTIONS_KEY,
    DEEPSEEK_BASE_URL,
    RouteParts,
    compatible_endpoint,
    compatible_endpoint_configured,
    resolve_zai_base_url,
    normalize_anthropic_model_id,
    normalize_model_identity,
    ollama_keep_alive,
    claudexor_route,
    openai_api_surface,
    parse_claudexor_model,
    parse_model_route,
    resolve_minimax_base_url,
)
from ouroboros.config import runtime_setting

# Asks OpenRouter to report its upstream attempts, so a router's final status
# cannot hide the cause an upstream returned (the attribution headers stay their own SSOT).
OPENROUTER_METADATA_HEADERS = {"X-OpenRouter-Metadata": "enabled"}

from ouroboros.openrouter_routing import OPENROUTER_PROVIDER_PRESETS as _OR_PROVIDER_PRESETS


_WORK_ROUTE_OPTIONS: contextvars.ContextVar = contextvars.ContextVar("llm_routing_work_route_options", default=None)


@contextlib.contextmanager
def with_work_route_options(
    route_options: Optional[Mapping[str, Any]],
    *,
    route: str = "",
    by: str = "mind",
    runtime_mode: str = "",
):
    """Bind work-local or per-child OpenRouter ``route_options`` (and optional authority/mode) for ``route``."""
    bound_opts = copy.deepcopy(dict(route_options)) if route_options is not None else None
    token = _WORK_ROUTE_OPTIONS.set((
        str(route or "").strip(),
        bound_opts,
        str(by or "mind").strip(),
        str(runtime_mode or "").strip(),
    ))
    try:
        yield
    finally:
        _WORK_ROUTE_OPTIONS.reset(token)


def current_work_route_binding(route: str = "") -> Tuple[Optional[Dict[str, Any]], str, str]:
    """Return ``(options_or_None, by, runtime_mode)`` matching ``route`` (empty route matches unbound work)."""
    bound = _WORK_ROUTE_OPTIONS.get()
    if not isinstance(bound, tuple) or len(bound) < 2:
        return None, "mind", ""
    bound_route = bound[0]
    opts = bound[1]
    by = str(bound[2] if len(bound) >= 3 else "mind") or "mind"
    rt_mode = str(bound[3] if len(bound) >= 4 else "") or ""
    if opts is None:
        return None, by, rt_mode
    if not bound_route:
        return copy.deepcopy(opts), by, rt_mode
    from ouroboros.serving_preferences import canonical_route_key

    if canonical_route_key(bound_route) == canonical_route_key(route):
        return copy.deepcopy(opts), by, rt_mode
    return None, "mind", rt_mode


def current_work_route_options(route: str = "") -> Optional[Dict[str, Any]]:
    """Return active work-local ``route_options`` matching ``route``, or ``None``."""
    opts, _by, _rt = current_work_route_binding(route)
    return opts


def openrouter_host_pins(model: str, messages: Optional[list] = None) -> Dict[str, Any]:
    """Protocol-level host pins for an OpenRouter call (shared by pre-checks and send dispatch)."""
    from ouroboros.reasoning_artifacts import sealed_reasoning_is_portable, transcript_has_sealed_reasoning

    norm = str(model or "").strip().lstrip("~")
    if "::" in norm:
        norm = norm.split("::", 1)[1].strip().lstrip("~")
    pins: Dict[str, Any] = {"require_parameters": True} if norm.startswith("anthropic/") else {}
    pin_fallbacks = (
        not sealed_reasoning_is_portable(norm)
        if messages is None
        else transcript_has_sealed_reasoning(messages, norm)
    )
    if pin_fallbacks:
        pins["allow_fallbacks"] = False
    return pins


def _or_provider_value(raw: Any) -> Dict[str, Any]:
    """One routing value: a preset name, raw JSON object text, or an object (copied)."""
    if isinstance(raw, dict):
        return copy.deepcopy(raw)
    raw = str(raw or "").strip()
    if not raw:
        return {}
    preset = _OR_PROVIDER_PRESETS.get(raw.lower())
    if preset is not None:
        return dict(preset)
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    return dict(parsed) if isinstance(parsed, dict) else {}


def _resolve_or_provider(connection_routing: Any = None) -> Dict[str, Any]:
    """Resolve ``OUROBOROS_OR_PROVIDER`` (a preset name or a raw JSON object) into an
    OpenRouter ``provider`` routing dict, with a connection's own ``provider_routing``
    (same vocabulary) merged over it for that connection's requests only.
    Empty/unset/invalid -> ``{}`` (no routing)."""
    return {**_or_provider_value(runtime_setting("OUROBOROS_OR_PROVIDER")),
            **_or_provider_value(connection_routing)}


def openrouter_chat_routing(target: Mapping[str, Any], messages: Optional[list], *, drive_root: Any = None,
                            tools: Any = None, reply_tokens: int = 0, parameters: frozenset = frozenset(),
                            mind: bool = True) -> Dict[str, Any]:
    """Chat provider filters composed through the single OpenRouter composer.

    Authority precedence:
    - Outside Cyber Pro: ``host protocol pins > owner Settings floor > owner_words > mind``
      (work-local replaces standing within mind authority).
    - Inside Cyber Pro: ``host protocol pins > owner_words > mind`` over inherited Settings defaults.
    - Fork 2B: standing preferences in ``state/serving_preferences.json`` apply to every call matching exact ``(connection, model)``.

    A pricing projection without a transcript (None) bounds both possible sends: a continuity
    pin can widen Flex's price pool unless this family can replay even sealed reasoning anywhere.
    The adapter supplies its send copy with its tools, sent ``parameters`` and reply allowance: a mind layer whose
    pool serves that request worse than the owner's route yields for it (``openrouter_serving_fit.serving_shortfall``,
    counted and bounded as the send counts and bounds them). ``mind=False``: the owner's route a budget is planned on.
    OpenRouter publishes the accepted fields per endpoint at ``/api/v1/models/{author}/{slug}/endpoints``.
    The ``anthropic/`` ``require_parameters`` pin rests on that list (undated; declared in
    ``tests/test_model_name_invariance.py``). If stale: excess filtering narrows failover; a
    missing filter lets an endpoint drop or refuse fields.
    """
    from ouroboros.config import get_runtime_mode
    from ouroboros.llm_helper_window import wire_input_tokens, wire_reply_ceiling
    from ouroboros.model_slots import resolve_processing_preference
    from ouroboros.openrouter_routing import compose_openrouter_routing_for_dispatch, merge_owner_words_layers
    from ouroboros.response_limits import response_limit_for_target
    from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency
    from ouroboros.serving_preferences import (
        attach_mind_layer_shed_context, canonical_route_key, prepare_dispatch_refusal_layers, stamp_refusal_drop_provenance,
    )

    model = str(target.get("resolved_model") or target.get("model") or "").strip().lstrip("~")
    route_model = str(target.get("usage_model") or (target.get("capability_route") or {}).get("model") or model)
    pins = openrouter_host_pins(model, messages)

    owner_floor = _resolve_or_provider(target.get("provider_routing"))
    route_key = canonical_route_key(route_model)
    ctx_work_opts, ctx_work_by, ctx_rt_mode = current_work_route_binding(route_key)
    if isinstance(target, Mapping) and "work_route_options" in target and target["work_route_options"] is not None:
        work_opts, work_by = copy.deepcopy(target["work_route_options"]), str(target.get("work_route_options_by") or "mind").strip() or "mind"
    else:
        work_opts, work_by = ctx_work_opts, ctx_work_by
    conn_rev, owner_words_opts, standing_opts, work_opts, standing_refused, work_refused = prepare_dispatch_refusal_layers(
        route_model, route_key, target, drive_root=drive_root, work_opts=work_opts, work_by=work_by)
    if not mind:  # the mind's layers may yield at the send: a planned budget never rests on them
        standing_opts, work_opts = None, work_opts if work_by == "owner_words" else None
    # Fast path preserving legacy owner-authored OpenRouter dicts byte-for-byte; its provenance is
    # the composer's (a Settings value the pin repeats keeps its name beside the pin).
    if not owner_words_opts and not standing_opts and work_opts is None:
        provenance = {key: "host_pin" for key in pins}
        for key, value in owner_floor.items():
            provenance[key] = "owner_settings+host_pin" if key in pins and pins[key] == value else provenance.get(key, "owner_settings")
            pins.setdefault(key, value)
        stamp_refusal_drop_provenance(provenance, standing_refused, work_refused)
        if isinstance(target, dict):
            target["_routing_provenance"] = provenance
            attach_mind_layer_shed_context(target, route_model=route_model, route_key=route_key, conn_rev=conn_rev,
                drive_root=drive_root, composed_provider=pins, owner_baseline_provider=pins, eff_work_mind=None, standing_opts=None)
        return pins

    # Work-scoped verified owner_words merge with non-conflicting standing owner_words (Fork 1A/2B)
    # and suppress mind standing ({} != None) so mind preferences cannot veto owner_words.
    eff_owner_words, eff_work_mind = (merge_owner_words_layers(owner_words_opts, work_opts), {}) if work_by == "owner_words" and work_opts is not None else (owner_words_opts, work_opts)
    effective_mode = str(target.get("effective_runtime_mode") or ctx_rt_mode or get_runtime_mode() or "").strip()
    proc_mode = str((target["processing_preference"] if isinstance(target, Mapping) and "processing_preference" in target else resolve_processing_preference()) or "").strip()
    limit = functools.cache(lambda: response_limit_for_target(target))
    common = dict(route_model=route_model, route_key=route_key, host_pins=pins, owner_floor=owner_floor,
                  owner_words_options=eff_owner_words, cyber_pro=mode_has_unrestricted_agency(effective_mode), processing_mode=proc_mode)
    composed = compose_openrouter_routing_for_dispatch(
        **common, standing_options=standing_opts, work_options=eff_work_mind,
        request_input=(lambda: wire_input_tokens(target, messages, tools)) if messages else None, reply_tokens=reply_tokens,
        request_parameters=parameters,
        reply_for=(lambda routing: wire_reply_ceiling(reply_tokens, limit(), target, routing)) if messages and reply_tokens else None)
    if isinstance(target, dict):
        prov = dict(composed.provenance)
        stamp_refusal_drop_provenance(prov, standing_refused, work_refused)
        target["_routing_provenance"] = prov
        base_prov = compose_openrouter_routing_for_dispatch(**common, standing_options=None, work_options=None).provider if (eff_work_mind or standing_opts) else composed.provider
        attach_mind_layer_shed_context(target, route_model=route_model, route_key=route_key, conn_rev=conn_rev,
            drive_root=drive_root, composed_provider=composed.provider, owner_baseline_provider=base_prov,
            eff_work_mind=eff_work_mind, standing_opts=standing_opts, provenance=prov)
    return composed.provider


def _resolver_route(model: str) -> RouteParts:
    """The route the resolver reads: always the network's, where a trailing `` (local)`` is part of the model id."""
    return parse_model_route(model, use_local=False)


def resolve_target(model: str, settings: Optional[Dict[str, Any]] = None, *,
                   api_key_override: Optional[str] = None, require_configured: bool = False) -> Dict[str, Any]:
    """The provider target for ``model``: provider, endpoint, credential and headers.

    The route names its connection (``provider_models.parse_model_route``); the
    built-in one reads its kind's flat settings, a named one its row, through the
    same per-kind branch (``provider_connections.connection_values``, which refuses
    an unknown, disabled or mismatched connection). ``require_configured`` also checks a built-in
    connection's configured credential or endpoint, using the same settings snapshot. ``settings`` is a request-local
    mapping; without it the runtime view is read. Building a target builds no client.
    A runtime read of one saved document, with no override, also names the saved
    connection it read when the settings writer's record names that document
    (``dispatch_account``: ``provider_connections.connection_dispatch_account``).
    Where no revision names it, the target carries the generation of the document
    its reads came from instead (``connection_document``: the file's identity, never a
    credential and never an accounted account); a read no single document proves
    carries a value no other read matches.
    """
    explicit_settings = settings is not None
    snapshot = {}

    def configured(key: str, default: Any = "") -> Any:
        if key not in snapshot:
            read = settings.get if explicit_settings else runtime_setting
            snapshot[key] = copy.deepcopy(read(key, default))
        return snapshot.get(key, default)

    route = _resolver_route(model)
    provider, resolved_model = route.kind, route.model.strip()
    if provider == "claudexor" and route.valid:
        if route.connection:  # a remote engine is refused here as an unknown or disabled API connection is
            from ouroboros.provider_connections import unavailable
            from ouroboros.remote_engines import engine_connection, engine_connection_rows

            if require_configured:
                engine_connection(route.connection, settings)
            else:
                row = next((item for item in engine_connection_rows(settings) if item.get("name") == route.connection), None)
                if row is None or row.get("enabled", True) is False:
                    raise unavailable(route, "missing" if row is None else "disabled")
        source, native_model = parse_claudexor_model(model)
        return {
            "capability_route": {"provider": provider, "model": model, "base_url": "",
                                 "dispatch_base_url": "http://127.0.0.1"},
            "provider": provider, "source": source, "resolved_model": native_model,
            "usage_model": claudexor_route(route.connection, source, native_model), "api_key": "", "default_headers": {},
            # The daemon's address as route identity only; discovery never uses it, and each
            # attempt states the model's real (remote) locality (llm_claudexor._accounted_request).
            # ``connection`` names the remote engine (``remote_engines``), "" the owned one.
            "base_url": "http://127.0.0.1", "supports_openrouter_extensions": False,
            "supports_generation_cost": False, "connection": route.connection,
        }
    # Only the runtime view of a saved document names a connection; a mapping or an override may hold any key.
    overridden = explicit_settings or api_key_override is not None
    from ouroboros.route_choice import witnessed_settings_snapshot

    witnessed = None if overridden else witnessed_settings_snapshot()
    if provider == "openrouter" and not route.connection and not explicit_settings and api_key_override is not None:
        snapshot["OPENROUTER_API_KEY"] = api_key_override
    get = connection_values(route, configured, connection_rows(configured(CONNECTIONS_KEY, None)))
    if provider == "anthropic":
        resolved_model = normalize_anthropic_model_id(resolved_model)
    usage_model = (f"{provider}@{route.connection}::{resolved_model}" if route.connection
                   else _ProviderRoutingMixin._qualified_model_name(provider, resolved_model))
    target = {"provider": provider, "resolved_model": resolved_model, "usage_model": usage_model,
            **_kind_target(provider, get, route.connection, configured),
            "connection": route.connection, **qwencloud.target_profile(provider, get, route.connection)}
    if overridden:
        target["_explicit_settings"] = True
    if require_configured and not route.connection:
        require_connection_credential(route, configured, ())
    from ouroboros.provider_models import capability_base_url

    # Preserve existing capability keys (including fixed-provider empty endpoints
    # and OpenAI's legacy alias), alongside the endpoint this target really sends to.
    if provider == "openai" and not route.connection:
        # Metadata's legacy alias is not a dispatch read (deployment policy tracks those).
        read = dict(settings).get if explicit_settings else runtime_setting
        snapshot["OPENAI_BASE_URL"] = copy.deepcopy(read("OPENAI_BASE_URL", ""))
    endpoint = target["base_url"]
    capability_endpoint = (openrouter_capability_base_url(endpoint) if provider == "openrouter"
                           else capability_base_url(model, snapshot, use_local=False))  # the route this target sends
    target["capability_route"] = {"provider": provider, "model": model,
        "base_url": capability_endpoint, "dispatch_base_url": endpoint}
    if witnessed is not None:
        proven = settings_snapshot() == witnessed  # every read above was of that one document
        if account := (connection_dispatch_account(route, witnessed) if proven else ""):
            target["dispatch_account"] = account
        elif proven:
            target["connection_document"] = "document:" + ":".join(str(part) for part in witnessed[1:])
        else:
            import uuid

            target["connection_document"] = f"unproven:{uuid.uuid4().hex}"  # two unproven reads never match
    return target


_EXPECTED_CONNECTION: contextvars.ContextVar = contextvars.ContextVar("llm_routing_expected_connection", default=None)


def target_connection_identity(target: Mapping[str, Any]) -> Tuple[str, str, str, str]:
    """The selected remote connection's identity ``(provider, connection, endpoint, dispatch account)``.

    The same tuple the naming call captures beside its route and the dispatch seam checks on the target it actually
    resolved: a credential is never part of it (no digest of one is kept). Without a revision on either side the last
    part is the generation of the document each read came from (``resolve_target``'s ``connection_document``), so two
    empty accounts never stand for one connection across a save; with no saved document (an operator's environment)
    it stays empty on both."""
    return (str(target.get("provider") or ""), str(target.get("connection") or ""), str(target.get("base_url") or ""),
            str(target.get("dispatch_account") or target.get("connection_document") or ""))


@contextlib.contextmanager
def expect_connection(model: str, identity: Tuple[str, str, str, str]):
    """Bind the connection a caller selected to the normal dispatch of ``model`` in this context.

    ``_resolve_remote_target`` checks the target it resolves for this send against ``identity`` and refuses a moved
    connection before anything is sent; the target it returns is the one checked, never a later third reading."""
    token = _EXPECTED_CONNECTION.set((str(model), tuple(identity)))
    try:
        yield
    finally:
        _EXPECTED_CONNECTION.reset(token)


_DIRECT_LANE = {"supports_openrouter_extensions": False, "supports_generation_cost": False}


def openrouter_transport(base_url: str, *, include_metadata: bool = True) -> Dict[str, Any]:
    """The OpenRouter wire contract can be relayed; only the public origin gets vendor headers."""
    public = is_openrouter_endpoint(base_url)
    headers = dict(OPENROUTER_APP_HEADERS) if public else {}
    if public and include_metadata:
        headers.update(OPENROUTER_METADATA_HEADERS)
    return {"base_url": base_url, "default_headers": headers, "follow_redirects": False,
            "supports_openrouter_extensions": True, "supports_generation_cost": is_public_openrouter_api(base_url)}


def _create_fn(client: Any, target: Dict[str, Any]) -> Any:
    """The SDK method this target's API takes: Responses for a connection on it, else Chat Completions."""
    from ouroboros.openai_responses import responses_route

    return client.responses.create if responses_route(target) else client.chat.completions.create


def _reply_dict(response: Any, target: Dict[str, Any]) -> Dict[str, Any]:
    """The reply body the normalizer reads; a Responses reply keeps exactly the fields its wire carried."""
    from ouroboros.openai_responses import response_body, responses_route

    if responses_route(target):
        return response_body(response)
    from ouroboros._usage_response import has_reported_service_tier

    body = response.model_dump()
    if not has_reported_service_tier(response, body):
        body.pop("service_tier", None)
    return body


class OriginalNotHeld(ProviderNotDispatched):
    """No client that refuses redirects could be built for a send carrying an attached original; nothing was sent
    (``LLMClient._client_holding_originals``)."""


def _remote_http_client(target: Dict[str, Any], *, async_client: bool = False) -> Tuple[Any, Dict[str, str]]:
    """The keepalive client and default headers for ``target``'s SDK client.

    Dedicated OpenRouter binds credentials and identity to its endpoint; OpenCode Go
    cannot omit its conversation header; a send carrying an attached original goes to the
    resolved address or nowhere. Only other routes keep the old unlabelled
    SDK fallback if a redirect-free transport cannot be built. A route to the person's own model takes a client whose
    sends can be cut (``net_transport.sdk_http_client``)."""
    from ouroboros.net_transport import sdk_http_client

    single_send = single_physical_send_active()
    refuses = single_send or target.get("follow_redirects") is False
    http_client = sdk_http_client(target, async_client=async_client, follow_redirects=not refuses)
    headers = dict(target.get("default_headers") or {})
    if http_client is None and refuses:
        if single_send:
            raise ProviderNotDispatched("the OpenAI SDK cannot build a redirect-free client for this single send")
        from ouroboros.tools.vision_media import INLINE_ORIGINAL_TARGET_KEY

        if target.get(INLINE_ORIGINAL_TARGET_KEY):  # an original reaches the resolved address or none
            raise OriginalNotHeld("the OpenAI SDK cannot build a redirect-free client for a send that carries "
                                  "an attached original; nothing was sent")
        if target.get("provider") == "openrouter":
            raise RuntimeError("the OpenAI SDK cannot build a redirect-free client for OpenRouter")
        if opencode_go.is_go_chat_route(target.get("provider"), target.get("base_url")):
            # Go requires the conversation headers, so the SDK's ordinary fallback
            # (which may follow redirects) cannot serve this route.
            raise RuntimeError("the OpenAI SDK cannot build a redirect-free client for OpenCode Go")
        logging.getLogger(__name__).warning(
            "openai SDK cannot build a client that refuses redirects; OpenRouter app attribution omitted")
        headers = {key: value for key, value in headers.items() if key not in OPENROUTER_APP_HEADERS}
    return http_client, headers


def _sdk_client(target: Dict[str, Any], *, async_client: bool = False) -> Any:
    """``target``'s SDK client, sync or async (``LLMClient`` caches each), on the keepalive transport, which keeps the
    SDK's pool limits and a proxy-routed install's mounts (``net_transport.keepalive_http_client``)."""
    from ouroboros.net_transport import new_openai_client

    http_client, headers = _remote_http_client(target, async_client=async_client)
    given = {"http_client": http_client, "base_url": target.get("base_url") or None, "default_headers": headers or None}
    return new_openai_client(target, async_client=async_client, api_key=str(target.get("api_key") or ""), max_retries=0,
                             **{key: value for key, value in given.items() if value is not None})


def _kind_target(provider: str, get: Any, connection: str, configured: Any) -> Dict[str, Any]:
    """One kind's transport facts from its connection's fields (``get``)."""
    if provider == "openai":
        # The connection's own API (``api_surface``): a never-chosen one keeps Chat Completions; an unreadable
        # value refuses before any send ($0), never guessed from the model and never retried on the other API.
        try:
            surface = openai_api_surface(get("api_surface", ""))
        except ValueError:
            from ouroboros.llm_attempt import ConnectionUnavailable

            raise ConnectionUnavailable(f"openai@{connection}" if connection else "openai", "invalid_api_surface")
        from ouroboros.net_transport import openai_sdk_account

        return {"api_key": get("api_key", ""), "base_url": "https://api.openai.com/v1", "default_headers": {},
                "api_surface": surface, "sdk_account": openai_sdk_account(), **_DIRECT_LANE}
    if provider == "anthropic":
        return {"api_key": get("api_key", ""), "base_url": "https://api.anthropic.com/v1", "default_headers": {},
                "contract_headers": {"anthropic-version": "2023-06-01"}, **_DIRECT_LANE}
    if provider == "minimax":
        # Request separate reasoning carriers and replay them unchanged
        # on this direct lane so interleaved thinking survives tool calls.
        return {"api_key": get("api_key", ""), "base_url": resolve_minimax_base_url(get("region", "")),
                "default_headers": {}, "reasoning_split": True, **_DIRECT_LANE}
    if provider == "deepseek":
        # One official endpoint; no owner-configurable base URL (proxy/mirror setups
        # belong to the openai-compatible slot). v4 thinks by default and carries
        # reasoning_effort; the canonical scale is projected onto its low/high/max enum
        # in _build_remote_kwargs. Tool-bearing requests MUST replay every previous
        # assistant turn's reasoning_content (v4-pro enforces with a 400; "" is
        # accepted for foreign turns — probed 2026-09-01).
        return {"api_key": get("api_key", ""), "base_url": DEEPSEEK_BASE_URL, "default_headers": {},
                "requires_reasoning_echo": True, **_DIRECT_LANE}
    if provider == "zai":
        # Plan-selected official endpoint (PAYG default; the Coding Plan endpoint is
        # intended for supported tools only).
        return {"api_key": get("api_key", ""), "base_url": resolve_zai_base_url(get("plan", "")),
                "default_headers": {}, **_DIRECT_LANE}
    if provider == "aimlapi":
        # One official endpoint, never owner-configurable: the key goes only to this host.
        return {"api_key": get("api_key", ""), "base_url": AIMLAPI_BASE_URL, "default_headers": {}, **_DIRECT_LANE}
    if provider == "cloudru":
        return {"api_key": get("api_key", ""),
                "base_url": (get("base_url", "") or "").strip() or "https://foundation-models.api.cloud.ru/v1",
                "default_headers": {}, **_DIRECT_LANE}
    if provider == "gigachat":
        # GigaChat is NOT OpenAI-compatible — the `gigachat` library owns the transport
        # and auth: `api_key` holds the authorization key (base64 client_id:secret) for
        # the OAuth flow, OR user/password for basic auth against an internal endpoint.
        # base_url/scope/verify are carried for the `_chat_gigachat` path.
        verify = get("verify_ssl_certs", "")
        verify_raw = ("" if verify is None else str(verify)).strip().lower()
        return {
            "api_key": get("credentials", ""), "user": (get("user", "") or "").strip(),
            "password": get("password", "") or "",
            "base_url": (get("base_url", "") or "").strip() or "https://api.giga.chat/v1",
            "scope": (get("scope", "") or "").strip() or "GIGACHAT_API_PERS",
            "verify_ssl_certs": verify_raw not in ("0", "false", "no", "off"), "default_headers": {}, **_DIRECT_LANE,
        }
    if provider == "openai-compatible":
        from ouroboros.llm_ollama_guard import consent_token
        chosen = {"continue_unconfirmed": consent_token(get("continue_unconfirmed", "")),  # an address's id, never its text
                  "ollama_keep_alive": ollama_keep_alive(get("ollama_keep_alive", ""))}  # one of its choices, or none
        if connection:
            api_key, base_url = str(get("api_key", "") or "").strip(), str(get("base_url", "") or "").strip()
            keyless = not api_key
        else:
            # One pair on every path (request-local mapping and ambient settings alike):
            # a dedicated endpoint never borrows the legacy OpenAI key.
            def setting(key: str) -> str:
                return str(configured(key, "") or "").strip()

            api_key, base_url = compatible_endpoint(setting)
            keyless = not api_key and compatible_endpoint_configured(setting)
        # A pair configured without a key is the endpoint's no-auth setting; its
        # transport sends no credential (net_transport.openai_client_class).
        # OpenRouter's own endpoint hears the app identity, and a private server is admitted as its own address
        # (``llm_ollama.limit_compatible_send``): a redirect is then an error, never a carrier of either elsewhere.
        from ouroboros.server_window import private_host
        attributed = is_openrouter_endpoint(base_url)
        return {"api_key": api_key, "base_url": base_url, "keyless": keyless, **{k: v for k, v in chosen.items() if v},
                "default_headers": dict(OPENROUTER_APP_HEADERS) if attributed else {},
                **({"follow_redirects": False}
                   if attributed or private_host(base_url) or opencode_go.is_go_chat_route(provider, base_url) else {}),
                **_DIRECT_LANE}
    return {
        "api_key": get("api_key", ""),
        **openrouter_transport(openrouter_connection_base_url(connection)),
        "provider_routing": get("provider_routing", None) if connection else None,
    }


def configured_window(target, settings=None):
    """Largest role window for this Ollama model on this connection and server."""
    from ouroboros.server_window import server_root
    from ouroboros.config import runtime_settings
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.model_slots import MODEL_CONTEXT_WINDOWS_KEY, MODEL_ROLE_SETTINGS, normalize_model_role_options
    from ouroboros.settings_defaults import SETTINGS_DEFAULTS
    from ouroboros.route_choice import following_route, box_checked

    if settings is None:
        from ouroboros.context_window import bound_target_scope
        from ouroboros.usage_accounting import current_physical_attempt_context
        if target.get("bound_load_window") is not None:
            return target["bound_load_window"]
        physical = current_physical_attempt_context()
        bound = getattr(physical, "requested_load_window", None)
        if bound is not None and physical.window_observation_fp == bound_target_scope(
                target, target.get("requested_model") or target["resolved_model"]):
            return bound
        settings = runtime_settings()
    options, _ = normalize_model_role_options(MODEL_CONTEXT_WINDOWS_KEY, settings.get(MODEL_CONTEXT_WINDOWS_KEY))
    windows = []
    for role, value in options.items():
        key = MODEL_ROLE_SETTINGS[role]
        if key not in ACTIVE_MODEL_SETTING_KEYS or role == "websearch":
            continue  # retired slots and search adapters do not share the chat runner
        read = lambda key: settings.get(key, SETTINGS_DEFAULTS.get(key, ""))
        if role == "fallback":
            if box_checked(read("USE_LOCAL_FALLBACK")):
                continue
            models = [m.strip() for m in str(read(key) or "").split(",") if m.strip()]
            pairs = zip(models, value)
        else:
            model, local = following_route(role, read=read)
            if local:
                continue
            pairs = [(model, value)]
        for model, window in pairs:
            if not model or not window:
                continue
            try:
                other = resolve_target(model, settings=settings)
            except ConnectionUnavailable:
                continue  # another role's missing/disabled connection is that role's refusal, not this runner's
            if (other.get("provider") == target.get("provider")
                    and other["connection"] == target.get("connection", "")
                    and server_root(other.get("base_url")) == server_root(target.get("base_url"))
                    and str(other.get("resolved_model", "")).removesuffix(":latest")
                    == str(target.get("resolved_model", "")).removesuffix(":latest")):
                windows.append(window)
    return max(windows, default=0)


class _ProviderRoutingMixin:
    """Provider targets, client factories, affinity keys and the window probe."""

    @staticmethod
    def claudexor_model_sources(engine: str = "") -> dict:
        from ouroboros.llm_claudexor import model_sources

        return model_sources(**({"engine": engine} if engine else {}))  # a local read keeps its old call

    @staticmethod
    def claudexor_model_catalog(source: str, credential_profile_id: str | None = None, *,
                               requested_model: str | None = None, engine: str = "") -> dict:
        """Read the model route's catalog on its engine (``engine``: a remote one, "" the owned one);
        evidence interpretation stays with its caller."""
        from ouroboros.llm_claudexor import model_catalog

        hint = {"requested_model": requested_model} if requested_model is not None else {}
        return model_catalog(source, credential_profile_id, **hint, **({"engine": engine} if engine else {}))

    @classmethod
    def supports_response_format(cls, model: str, *, use_local: bool = False) -> bool:
        """Whether this transport carries the caller's optional structured-output hint.

        This is a wire capability, not a claim that a particular upstream model
        accepts every format. Explicit unsupported Claudexor intent still refuses.
        """
        provider, _model = cls._parse_provider_model(model)
        return not use_local and provider not in {"claudexor", "anthropic", "gigachat"}

    @request_wire_scoped
    def _chat_remote(
        self,
        target: Dict[str, Any],
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        reasoning_effort: str,
        max_tokens: int,
        tool_choice: str,
        temperature: Optional[float] = None,
        no_proxy: bool = False,
        timeout: Optional[float] = None,
        allow_server_web_search: bool = False,
        response_format: Optional[Dict[str, Any]] = None,
        cache_affinity: str = "",
        bypass_response_cache: bool = False,
        model_role: str = "",
        model_poll_control: Any = None,
        model_operation_observer: Any = None,
        model_account_override: str | None = None,
        model_turn_state: Any = None,
        stream: bool = False,
        tools_optional: bool = False,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Send remote chat; no_proxy uses a one-shot client and skips OS proxy lookup.

        ``model_turn_state`` arrives route-resolved: only the subscription
        transport below ever receives a live active-turn slot."""
        if target.get("provider") == "claudexor":
            from ouroboros.llm_claudexor import chat_claudexor

            return chat_claudexor(
                target, messages, tools, reasoning_effort=reasoning_effort,
                max_tokens=max_tokens, tool_choice=tool_choice, temperature=temperature,
                timeout=timeout, allow_server_web_search=allow_server_web_search,
                response_format=response_format, cache_affinity=cache_affinity,
                bypass_response_cache=bypass_response_cache, model_role=model_role,
                model_poll_control=model_poll_control,
                model_operation_observer=model_operation_observer,
                model_account_override=model_account_override,
                model_turn_state=model_turn_state,
            )
        if target.get("provider") == "anthropic":
            return self._chat_anthropic(
                target, messages, tools, reasoning_effort, max_tokens, tool_choice, temperature,
                no_proxy=no_proxy,
                timeout=timeout,
                **({"stream": True} if stream else {}),
            )

        if target.get("provider") == "gigachat":
            return self._chat_gigachat(
                target, messages, tools, reasoning_effort, max_tokens, tool_choice, temperature,
                no_proxy=no_proxy,
                timeout=timeout,
            )

        from ouroboros.llm_ollama import OllamaProgramChanged, chat_ollama, is_ollama, route_notices
        if is_ollama(target, no_proxy=no_proxy, before_send=True):
            from ouroboros.tools.vision_media import omit_unmapped_originals, restore_unsent_notes

            try:  # an original this send's own read found no native form for stays a note, text and images intact
                return chat_ollama(target, omit_unmapped_originals(messages, "native Ollama chat", target), tools, reasoning_effort, max_tokens, tool_choice, temperature,
                                   no_proxy=no_proxy, timeout=timeout, stream=stream, response_format=response_format,
                                   model_role=model_role, window=configured_window(target),
                                   **({"tools_optional": tools_optional} if tools_optional else {}))
            except OllamaProgramChanged:  # the confirmed replacement serves this request on /v1 below, originals and all
                restore_unsent_notes(target)

        if no_proxy:
            _oa_client, _http_client = self._make_no_proxy_client(target, timeout=timeout)
            try:
                kwargs = self._build_remote_kwargs(
                    target, messages, reasoning_effort, max_tokens, tool_choice, temperature, tools,
                    skip_capability_fetch=True,
                    allow_server_web_search=allow_server_web_search,
                    response_format=response_format,
                    cache_affinity=cache_affinity,
                    bypass_response_cache=bypass_response_cache,
                    **({"stream": True} if stream else {}),
                )
                if dispatch_deadline_remaining_sec() is not None:
                    kwargs["timeout"] = self._no_proxy_timeout(timeout)
                prompt_cache_ttl = self._normalize_payload_cache_ttl(target, kwargs)
                resp = self._create_chat_completion_with_retries(
                    _create_fn(_oa_client, target),
                    kwargs,
                    target,
                )
                # Skip cost fetch here; it would re-enter OS proxy lookup.
                result = self._normalize_remote_response(
                    _reply_dict(resp, target),
                    target,
                    skip_cost_fetch=True,
                    prompt_cache_ttl=prompt_cache_ttl,
                    wire_completion=resp,
                )
                result[1].update(route_notices(target, tools))  # as the send's own last check left them
                return result
            finally:
                try:
                    from ouroboros._usage_wait import close_after_model_send
                    close_after_model_send(_http_client)
                except Exception:
                    pass

        client, messages, target = self._client_holding_originals(self._get_remote_client, target, messages)
        kwargs = self._build_remote_kwargs(
            target, messages, reasoning_effort, max_tokens, tool_choice, temperature, tools,
            allow_server_web_search=allow_server_web_search,
            response_format=response_format,
            cache_affinity=cache_affinity,
            bypass_response_cache=bypass_response_cache,
            **({"stream": True} if stream else {}),
        )
        if timeout and timeout > 0:
            # Cached clients are built without a timeout; honor the caller's
            # per-request timeout instead of silently using the SDK default.
            kwargs["timeout"] = float(timeout)
        elif dispatch_deadline_remaining_sec() is not None:
            kwargs["timeout"] = getattr(client, "timeout", None)
        prompt_cache_ttl = self._normalize_payload_cache_ttl(target, kwargs)
        resp = self._create_chat_completion_with_retries(
            _create_fn(client, target),
            kwargs,
            target,
        )
        result = self._normalize_remote_response(
            _reply_dict(resp, target),
            target,
            prompt_cache_ttl=prompt_cache_ttl,
            wire_completion=resp,
        )
        result[1].update(route_notices(target, tools))
        return result

    @staticmethod
    def _prompt_cache_identity(model_id: str, messages: List[Dict[str, Any]]) -> str:
        """Stable, credential-free affinity key for one policy prefix.

        Ouroboros' Main context places stable policy/governance in the first
        system text block and dynamic evidence last.  Hash only that stable
        prefix plus the normalized model identity, so changing task evidence
        does not fragment the provider cache while different policies cannot
        collide.  Routes without a leading system prefix simply opt out. For
        the OpenAI family this prefix is also the whole OpenRouter session
        identity (``_openrouter_session_identity``) and the block its send copy
        keeps in the leading system message.
        """
        if not messages or str(messages[0].get("role") or "") != "system":
            return ""
        content = messages[0].get("content")
        stable_prefix = ""
        if isinstance(content, str):
            stable_prefix = content
        elif isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                text = block.get("text")
                if isinstance(text, str) and text.strip():
                    stable_prefix = text
                    break
        if not stable_prefix.strip():
            return ""
        identity = normalize_model_identity(model_id) or str(model_id or "").strip()
        digest = hashlib.sha256(
            f"{identity}\0{stable_prefix}".encode("utf-8")
        ).hexdigest()[:32]
        return f"ouroboros-{digest}"

    @staticmethod
    def _explicit_cache_affinity_identity(model_id: str, cache_affinity: str) -> str:
        """Caller-declared session affinity: stable across rounds of one logical
        surface (e.g. ``plan_review:<task>``) so OpenRouter sticky routing keeps
        repeat calls on the same upstream and its prompt cache warm. The model
        identity is folded in so two models never share a session bucket; the
        caller key deliberately excludes slot ids so N same-model reviewer slots
        keep today's provider-concentration behavior."""
        affinity = str(cache_affinity or "").strip()
        if not affinity:
            return ""
        identity = normalize_model_identity(model_id) or str(model_id or "").strip()
        digest = hashlib.sha256(
            f"{identity}\0{affinity}".encode("utf-8")
        ).hexdigest()[:32]
        return f"ouroboros-session-{digest}"

    @classmethod
    def _openrouter_session_identity(
        cls,
        model_id: str,
        messages: List[Dict[str, Any]],
    ) -> str:
        """Sticky OpenRouter affinity, bounded well below 256 chars.

        Conversation-stable for every family but OpenAI's, whose public API reuses a
        prompt cache only under one routing key and only for the whole leading system
        section (measured 2026-09-25): there the session is one per model and governance
        prefix, so a new task, child or wake is served the prefix its predecessors cached.
        """
        from ouroboros.llm_attempt import openai_family_model

        prefix_identity = cls._prompt_cache_identity(model_id, messages)
        if not prefix_identity:
            return ""
        if openai_family_model(model_id):
            digest = hashlib.sha256(f"{prefix_identity}\0openai-family".encode("utf-8")).hexdigest()[:32]
            return f"ouroboros-session-{digest}"
        first_user: Any = ""
        for message in messages:
            if str(message.get("role") or "") == "user":
                # Cache boundaries migrate during a task. Their markers and
                # host-only block metadata must not rotate its routing key.
                first_user = cls._copy_messages_with_cache_policy(
                    [message], allow_message_cache_control=False,
                    flatten_tool_content_blocks=False,
                )[0].get("content")
                break
        serialized_user = json.dumps(
            first_user,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        digest = hashlib.sha256(
            f"{prefix_identity}\0{serialized_user}".encode("utf-8")
        ).hexdigest()[:32]
        return f"ouroboros-session-{digest}"

    @staticmethod
    def _parse_provider_model(model: str) -> Tuple[str, str]:
        route = _resolver_route(model)
        return route.kind, route.model.strip()

    @staticmethod
    def _qualified_model_name(provider: str, resolved_model: str) -> str:
        if provider == "openrouter":
            return resolved_model
        if provider == "claudexor":
            return f"claudexor::{resolved_model}"
        known = provider in {"openai", "anthropic", "cloudru", "gigachat", "minimax", "deepseek", "zai", "aimlapi"}
        return f"{provider if known else 'openai-compatible'}/{resolved_model}"

    def _resolve_remote_target(
        self,
        model: str,
        settings: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        target = resolve_target(model, settings, api_key_override=self._api_key_override)
        expected = _EXPECTED_CONNECTION.get()
        if (expected is not None and settings is None and self._api_key_override is None
                and expected[0] == str(model)):
            if target_connection_identity(target) != expected[1]:
                from ouroboros.llm_attempt import ConnectionUnavailable

                raise ConnectionUnavailable(expected[1][1] or expected[1][0], "changed")
        return target

    # Non-chat provider facets share the same route, credential and header owner.
    resolve_remote_target = _resolve_remote_target
    configured_window = staticmethod(configured_window)  # the Ollama load a probe asks, read like its target

    def _get_client(self):
        target = self._resolve_remote_target("openrouter::")
        return self._get_remote_client(target)

    @staticmethod
    def _new_remote_client(target: Dict[str, Any]):
        return _sdk_client(target)

    @staticmethod
    def _remote_client_key(target: Dict[str, Any]) -> tuple:
        """What one cached SDK client (sync or async) is built from: a QwenCloud profile row's client (its own class
        and redirect policy, ``qwencloud``) is never another row's at the same address and key, nor theirs its; nor
        is a client that refuses redirects (``follow_redirects`` False, as for an inline original) one that follows, nor
        one a send without an original built under the SDK's fallback one that carries an original."""
        from ouroboros.net_transport import extra_ca_bundle
        from ouroboros.tools.vision_media import INLINE_ORIGINAL_TARGET_KEY

        headers = tuple(sorted((str(k), str(v)) for k, v in dict(target.get("default_headers") or {}).items()))
        return (str(target.get("provider") or ""), str(target.get("base_url") or ""), str(target.get("api_key") or ""),
                headers, extra_ca_bundle(), bool(target.get("keyless")), single_physical_send_active(),
                tuple(sorted((target.get("sdk_account") or {}).items())), qwencloud.is_qwencloud_target(target),
                target.get("follow_redirects") is False, bool(target.get(INLINE_ORIGINAL_TARGET_KEY)))

    @staticmethod
    def _client_holding_originals(get: Any, target: Dict[str, Any], messages: List[Dict[str, Any]]):
        """``(get(target), messages, target)``: the SDK client a send takes and what it sends. Where that client is
        built, before anything is sent, a send whose original no redirect-free client can hold (``OriginalNotHeld``)
        goes on once as text on the route's ordinary client, each original a note naming why; a ``vlm_query`` original
        refuses instead (``vision_media.release_unheld_originals``)."""
        try:
            return get(target), messages, target
        except OriginalNotHeld:
            from ouroboros.tools.vision_media import release_unheld_originals

            messages, target = release_unheld_originals(messages, target)
            return get(target), messages, target

    def _get_remote_client(self, target: Dict[str, Any]):
        cache_key = self._remote_client_key(target)
        if cache_key not in self._remote_clients:
            self._remote_clients[cache_key] = self._new_remote_client(target)
        return self._remote_clients[cache_key]

    def probe_provider_readiness(
        self,
        model: str,
        *,
        settings: Dict[str, Any],
        timeout: float = 20.0,
    ) -> Dict[str, Any]:
        from ouroboros.llm_probe import probe_provider_readiness

        return probe_provider_readiness(self, model, settings=settings, timeout=timeout)

    def _get_local_client(self):
        from ouroboros.local_model import local_dispatch_port
        from ouroboros.local_model_server import LOCAL_WIRE_API_KEY

        port, strict = key = (local_dispatch_port(), single_physical_send_active())
        cached = self._local_clients.get(key)
        if cached is not None:
            return cached

        from openai import OpenAI
        from ouroboros.net_transport import local_http_client

        # Its sends can be cut (a background call gives the model to a turn the owner awaits). One strict send stops at
        # the first redirect, a received response that never authorizes a second model POST; an ordinary send follows
        # it, as the SDK's own client does. Plain http on loopback: the owner's extra CA bundle has nothing to do here.
        kwargs: Dict[str, Any] = {"base_url": f"http://127.0.0.1:{port}/v1", "api_key": LOCAL_WIRE_API_KEY,
                                  "max_retries": 0}
        http_client = local_http_client(follow_redirects=not strict, extra_ca=False)
        if http_client is not None:
            kwargs["http_client"] = http_client
        elif strict:
            raise ProviderNotDispatched("the OpenAI SDK cannot build a redirect-free local client for this single send")
        client = OpenAI(**kwargs)
        self._local_clients[key] = client
        return client

    def _get_async_remote_client(self, target: Dict[str, Any]):
        cache_key = self._remote_client_key(target)
        if cache_key not in self._async_remote_clients:
            self._async_remote_clients[cache_key] = _sdk_client(target, async_client=True)
        return self._async_remote_clients[cache_key]

    @staticmethod
    def _no_proxy_timeout(read_timeout: Optional[float] = None):
        import httpx
        from ouroboros.config import get_llm_transport_read_timeout_sec

        read_write = (
            float(read_timeout) if read_timeout and read_timeout > 0
            else get_llm_transport_read_timeout_sec()
        )
        return httpx.Timeout(connect=30.0, read=read_write, write=read_write, pool=30.0)

    @classmethod
    def _make_no_proxy_client(cls, target: Dict[str, Any], timeout: Optional[float] = None):
        from ouroboros.net_transport import make_no_proxy_client

        return make_no_proxy_client(target, cls._no_proxy_timeout(timeout))

    @classmethod
    def _make_no_proxy_async_client(cls, target: Dict[str, Any], timeout: Optional[float] = None):
        from ouroboros.net_transport import make_no_proxy_async_client

        return make_no_proxy_async_client(target, cls._no_proxy_timeout(timeout))
