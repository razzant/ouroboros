"""Provider-specific model ID helpers, direct-provider defaults, and the
provider registry (SSOT for prefix→provider→credentials knowledge that was
previously duplicated across llm.py, pricing.py, agent_task_pipeline.py and
deep_self_review.py)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from ouroboros.model_slots import ResolvedModelTarget, parse_fallback_chain
from ouroboros.settings_defaults import OPENROUTER_DEFAULTS, OPENROUTER_REVIEW_DEFAULTS, SETTINGS_DEFAULTS  # noqa: F401
from ouroboros.settings_integrity import runtime_setting

# MiniMax exposes the same OpenAI-compatible API on two regional hosts. Keep the
# mapping centralized so transport, capability evidence, and settings diagnostics
# fingerprint the exact endpoint selected by the owner.
MINIMAX_REGION_ENDPOINTS: dict[str, str] = {
    "global_en": "https://api.minimax.io/v1",
    "cn_zh": "https://api.minimaxi.com/v1",
}
MINIMAX_DEFAULT_REGION = "global_en"


def resolve_minimax_base_url(region: str = "") -> str:
    """Return the configured MiniMax OpenAI-compatible endpoint."""
    selected = str(region or "").strip().lower() or MINIMAX_DEFAULT_REGION
    return MINIMAX_REGION_ENDPOINTS.get(selected, MINIMAX_REGION_ENDPOINTS[MINIMAX_DEFAULT_REGION])


# DeepSeek serves one official OpenAI-compatible endpoint (no regions, no
# owner-configurable base URL — a proxy/mirror setup belongs to the generic
# openai-compatible slot). Kept as a module constant so transport and the
# provider test resolve the same host; the reviewer-window/base-url fingerprint
# maps deliberately have NO deepseek branch (both default to "" consistently —
# the fingerprint is already unique per provider+model).
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"

# AI/ML API serves one OpenAI-compatible endpoint (chat/completions, models) with a
# Bearer key. Fixed on purpose, like DeepSeek: the key only ever goes to this host;
# a proxy or mirror belongs to the generic openai-compatible slot.
AIMLAPI_BASE_URL = "https://api.aimlapi.com/v1"


def aimlapi_reply_meta(body: Any, provider: str, *path: str) -> Any:
    """A field of AI/ML API's own ``meta`` on one reply, error body or stream frame, read on that route only: no
    other route's nested claim names an upstream or an amount. Sources, read 2026-12-10, conditional on this route:
    the vendor's docs (docs.aimlapi.com/capabilities/request-tracing-and-cost.md: a stream's final SSE frame carries
    ``meta.usage``) and its OpenAPI schema for openai/chat-completions (``meta.usage.usd_spent``: the amount in USD);
    the PR #5240 contributor (2026-12-09) reports ``meta.provider`` on automatic and forced routes. That label is
    the gateway's own report of its upstream, not proof of the serving company or of its data handling; our tests'
    frames are synthetic, not a recorded reply."""
    value = body.get("meta") if provider == "aimlapi" and isinstance(body, dict) else None
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    return value


# Z.ai (Zhipu / GLM) serves one OpenAI-compatible API surface on two plans that
# share the same key: pay-as-you-go and the subscription Coding Plan. The plan
# selects the endpoint (analogous to MiniMax regions); the PAYG endpoint is the
# default because the Coding Plan endpoint is officially intended for supported
# coding tools only.
ZAI_PLAN_ENDPOINTS: dict[str, str] = {
    "payg": "https://api.z.ai/api/paas/v4",
    "coding": "https://api.z.ai/api/coding/paas/v4",
}
ZAI_DEFAULT_PLAN = "payg"
# An OpenAI connection's API (``api_surface``): its wire profile name per choice. A never-chosen one is
# Chat Completions, the API every saved and environment-only connection ran (``openai_api_surface``).
OPENAI_API_SURFACES: dict[str, str] = {"chat_completions": "chat.completions", "responses": "responses"}
# How long a connection may ask Ollama to keep its model loaded after a reply (``ollama_keep_alive``), as the native
# chat's ``keep_alive`` takes a duration: docs-only (``KeepAlive`` in Ollama's api/types.go, v0.40.19, read
# 2026-12-07). A longer time holds the model's memory, so it is the owner's choice and nothing is sent without one.
OLLAMA_KEEP_ALIVE: tuple[str, ...] = ("15m", "30m")


def resolve_zai_base_url(plan: str = "") -> str:
    """Return the configured Z.ai OpenAI-compatible endpoint for the plan."""
    selected = str(plan or "").strip().lower() or ZAI_DEFAULT_PLAN
    return ZAI_PLAN_ENDPOINTS.get(selected, ZAI_PLAN_ENDPOINTS[ZAI_DEFAULT_PLAN])


# DeepSeek's Chat Completions ``reasoning_effort`` enum is low/high/max
# (medium/xhigh are documented aliases of high) and thinking is switched off by
# ``thinking.type=disabled``, not by an effort value. This is the wire dialect
# of one provider, projected at the physical-send boundary; the canonical
# Ouroboros effort scale stays the SSOT everywhere else. Not a model or pricing
# table and never an admission gate.
DEEPSEEK_REASONING_EFFORT_ALIASES = {
    "minimal": "low",
    "medium": "high",
    "xhigh": "high",
    "ultra": "max",
}


def normalize_deepseek_reasoning_effort(value: str) -> str:
    """Project one canonical effort tier onto DeepSeek's Chat wire enum."""
    normalized = str(value or "").strip().lower()
    return DEEPSEEK_REASONING_EFFORT_ALIASES.get(normalized, normalized)


# Z.ai (GLM) serves the same Chat Completions ``reasoning_effort`` shape but a DIFFERENT enum mapping
# than DeepSeek — do not reuse the DeepSeek table. Measured live 2026-09-21 by a contributor's probe
# (PR #1207, Coding Plan key, glm-5.3): only low | high | max exist (``medium`` does not), thinking
# cannot be disabled (``thinking={"type":"disabled"}`` answers 400 code 1210 "please use low, high or
# max" on PAYG), forced tool_choice works with thinking on, and an ABSENT parameter is served at MAX —
# so a silently dropped tier means every call runs (and bills) at max. Projection of the canonical scale:
# none/minimal/low -> low, medium/high -> high, xhigh/ultra -> max. GLM-5.2 is recorded as accepting the
# wider scale, with no probe on record; this provider-keyed map still sends its medium as high, and
# whether 5.2 takes medium today is unknown (never sent). Re-probe the exact endpoint/model when Z.ai
# changes the enum or a GLM release changes semantics: a stale map rewrites tiers the provider accepts.
ZAI_REASONING_EFFORT_ALIASES = {
    "none": "low",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "max",
    "max": "max",
    "ultra": "max",
}


def normalize_zai_reasoning_effort(value: str) -> str:
    """Project a canonical tier onto Z.ai's wire enum; an unmapped one becomes low, never dropped (served at max)."""
    normalized = str(value or "").strip().lower()
    return ZAI_REASONING_EFFORT_ALIASES.get(normalized, "low")


def endpoint_identity(base_url: object) -> tuple:
    """Where requests built on a base URL go. The OpenAI SDK and httpx (the GigaChat library)
    append each path after one enforced trailing slash and catalog reads strip it, so one
    trailing slash, host case, a default port and dot segments change nothing. They append after
    a query too (the private compatible client composes before it, ``net_transport.openai_client_class``),
    and a catalog path lands inside a fragment, so a URL with either is the same endpoint only when
    spelled the same."""
    import httpx

    text = str(base_url or "").strip()
    try:
        url = httpx.URL(text)
    except Exception:
        return ("verbatim", text)
    if "?" in text or "#" in text:
        return ("verbatim", text)
    path = url.raw_path.decode("ascii", "replace")
    port = url.port or {"http": 80, "https": 443}.get(url.scheme)
    return (url.scheme, url.userinfo, url.host, port, path[:-1] if path.endswith("/") else path)


# Cloud.ru's guide (https://cloud.ru/docs/foundation-models/ug/topics/concepts__llm-reasoning, read 2026-12-27; no
# live send) lists low, high and max for this exact model and other sets for its others. Recheck it before widening:
# without this map our default medium goes out as a tier the model does not list; a stale one rewrites newer tiers.
CLOUDRU_GLM_53 = "zai-org/GLM-5.3"


def cloudru_uses_zai_effort(target: Mapping[str, Any]) -> bool:
    """Whether Z.ai's map fits this send: that model at Cloud.ru's own address, on any of its keys."""
    if target.get("provider") != "cloudru" or target.get("resolved_model") != CLOUDRU_GLM_53:
        return False
    public = SETTINGS_DEFAULTS["CLOUDRU_FOUNDATION_MODELS_BASE_URL"]
    return endpoint_identity(target.get("base_url")) == endpoint_identity(public)


# MiniMax's global/China OpenAI docs (https://platform.minimax.io/docs/api-reference/text-openai-api.md,
# read 2026-11-01; no live send) list five tiers for this exact model (low/medium/high/xhigh/max), default
# to max and reject none with a 400. Other models keep their requested tier. Recheck the docs before
# widening: without this map none fails; a stale one rewrites tiers added later.
MINIMAX_FLASH_MODEL = "MiniMax-M3.1-Flash"
MINIMAX_FLASH_EFFORT_ALIASES = {"none": "low", "minimal": "low", "ultra": "max"}


def normalize_minimax_reasoning_effort(model: str, value: str) -> str:
    """Project one canonical tier for one exact direct MiniMax model."""
    return MINIMAX_FLASH_EFFORT_ALIASES.get(value, value) if model == MINIMAX_FLASH_MODEL else value


# OpenRouter's public gateway validates ``reasoning.effort`` against a fixed enum
# (none | minimal | low | medium | high | xhigh | max — read 2026-12-08 at
# https://openrouter.ai/docs/guides/best-practices/reasoning-tokens; live HTTP 400
# ``Invalid input: expected "xhigh" | "high" | "medium" | "low" | "minimal" | "none" | "max"``
# observed on public openrouter.ai, including named public keys). Scoped strictly to the
# public OpenRouter API (``is_public_openrouter_api(base_url)``), never custom/private
# proxies. Recheck if OpenRouter adds ``ultra`` to its gateway enum: without this map
# every first send with ``ultra`` fails with HTTP 400 per wire shape; a stale map rewrites
# ``ultra`` to ``max`` after the gateway starts accepting ``ultra``.
OPENROUTER_REASONING_EFFORT_ALIASES = {"ultra": "max"}


def normalize_openrouter_reasoning_effort(value: str) -> str:
    """Project one canonical effort tier onto public OpenRouter's gateway wire enum."""
    normalized = str(value or "").strip().lower()
    return OPENROUTER_REASONING_EFFORT_ALIASES.get(normalized, normalized)


# Direct Anthropic models whose Messages API refuses thinking={"type": "disabled"} and names another off
# state. Sonnet 5.5 400s on "disabled"; "between_tools" turns off up-front thinking, and its progress notes
# between tool calls return as signed thinking blocks (read 2026-11-16 at
# https://platform.claude.com/docs/en/build-with-claude/thinking; a direct send the same day answered that
# 400). Other ids have no vouched alternate here: they keep "disabled" and their existing repair.
# request_wire_contract.payload_effort reads each value back as "none". Recheck before widening: without
# this map none fails; a stale one rewrites an off state the API would take as sent.
ANTHROPIC_THINKING_OFF_TYPES = {"claude-sonnet-5-5": "between_tools"}


def anthropic_thinking_off_type(model: str) -> str:
    """The native thinking type that carries a requested ``none`` for one exact direct model."""
    return ANTHROPIC_THINKING_OFF_TYPES.get(str(model or "").strip(), "disabled")


@dataclass(frozen=True)
class KindSpec:
    """One API connection kind: its label, its fields in order as ``(row_field,
    flat_setting_key, secret)``, and the field groups that make a connection of it
    usable (any ONE group whose every field is set)."""

    label: str
    fields: tuple[tuple[str, str, bool], ...]
    ready: tuple[tuple[str, ...], ...] = (("api_key",),)

    def flat_key(self, row_field: str) -> str:
        return next((flat for field, flat, _secret in self.fields if field == row_field), "")


# The kind table, SSOT for every credential table below. A kind's BUILT-IN connection
# reads these flat settings; a named connection (``OUROBOROS_CONNECTIONS``,
# ``provider_connections``) carries the same fields as one row. Order is the
# owner-facing order (OpenRouter first: an unprefixed model id routes through it).
PROVIDER_KINDS: dict[str, KindSpec] = {
    "openrouter": KindSpec("OpenRouter", (("api_key", "OPENROUTER_API_KEY", True),)),
    "openai": KindSpec("OpenAI", (("api_key", "OPENAI_API_KEY", True), ("api_surface", "OPENAI_API_SURFACE", False))),
    "anthropic": KindSpec("Anthropic", (("api_key", "ANTHROPIC_API_KEY", True),)),
    "deepseek": KindSpec("DeepSeek", (("api_key", "DEEPSEEK_API_KEY", True),)),
    "zai": KindSpec("Z.ai (GLM)", (("api_key", "ZAI_API_KEY", True), ("plan", "ZAI_PLAN", False))),
    "minimax": KindSpec("MiniMax", (("api_key", "MINIMAX_API_KEY", True), ("region", "MINIMAX_REGION", False))),
    "aimlapi": KindSpec("AI/ML API", (("api_key", "AIMLAPI_API_KEY", True),)),
    "cloudru": KindSpec("Cloud.ru Foundation Models", (
        ("api_key", "CLOUDRU_FOUNDATION_MODELS_API_KEY", True),
        ("base_url", "CLOUDRU_FOUNDATION_MODELS_BASE_URL", False))),
    "gigachat": KindSpec("GigaChat", (
        ("credentials", "GIGACHAT_CREDENTIALS", True), ("user", "GIGACHAT_USER", False),
        ("password", "GIGACHAT_PASSWORD", True), ("base_url", "GIGACHAT_BASE_URL", False),
        ("scope", "GIGACHAT_SCOPE", False), ("verify_ssl_certs", "GIGACHAT_VERIFY_SSL_CERTS", False)),
        ready=(("credentials",), ("user", "password"))),
    # An empty key is a keyless endpoint; the endpoint itself is what configures it.
    "openai-compatible": KindSpec("OpenAI-compatible endpoint", (
        ("api_key", "OPENAI_COMPATIBLE_API_KEY", True), ("base_url", "OPENAI_COMPATIBLE_BASE_URL", False),
        ("continue_unconfirmed", "OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED", False),
        ("ollama_keep_alive", "OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE", False)), ready=(("base_url",),)),
}
# The extra connections, one JSON list (secrets masked by row identity, never exported to env).
CONNECTIONS_KEY = "OUROBOROS_CONNECTIONS"
# Every name a provider key is read by, a row's field or a flat setting. A password is none: its spaces may be its own.
_KEY_NAMES: frozenset[str] = frozenset(
    name for spec in PROVIDER_KINDS.values() for field, flat, secret in spec.fields
    if secret and field != "password" for name in (field, flat))


def clean_key(name: str, value: Any) -> Any:
    """``value`` as it is sent and handed on when ``name`` is a provider key: without outer whitespace.
    A key of whitespace alone, a value of any other type and any other setting stay as they are."""
    return (value.strip() or value) if name in _KEY_NAMES and isinstance(value, str) else value


def clean_keys(values: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of ``values`` (settings, or one connection's row) with each provider key clean, added ones included."""
    return {name: [clean_keys(row) if isinstance(row, Mapping) else row for row in value]
            if name == CONNECTIONS_KEY and isinstance(value, list) else clean_key(name, value)
            for name, value in values.items()}


# The built-in OpenAI-compatible connection also honours the legacy pair (``compatible_endpoint``).
_LEGACY_COMPATIBLE_KEYS = ("OPENAI_API_KEY", "OPENAI_BASE_URL")
# Every kind a route head may name: the API kinds plus the owned subscription engine.
ROUTE_KINDS: tuple[str, ...] = ("claudexor", *PROVIDER_KINDS)

# Direct-provider prefix → canonical provider name. Un-prefixed models route
# through OpenRouter; prefixes are disjoint.
PROVIDER_PREFIXES: tuple[tuple[str, str], ...] = tuple((f"{kind}::", kind) for kind in ROUTE_KINDS)

# Primary credential setting per provider (single-key providers).
PROVIDER_ENV_KEYS: dict[str, str] = {
    kind: spec.fields[0][1] for kind, spec in PROVIDER_KINDS.items() if spec.ready == (("api_key",),)
}

# Settings whose content-bound grant lets an external skill bypass the core LLM
# transport and incur model spend.  This belongs with the provider/credential
# registry, not in the frozen PluginAPI contract.
MODEL_PROVIDER_CREDENTIAL_KEYS: frozenset[str] = frozenset({
    *(flat for spec in PROVIDER_KINDS.values() for _field, flat, secret in spec.fields if secret),
    CONNECTIONS_KEY,
})

# EVERY flat settings key the built-in connection of a kind reads, GROUPED so a credential
# and the fields it is useless without travel together or not at all (GigaChat needs
# CREDENTIALS *or* USER+PASSWORD plus its endpoint/scope; Cloud.ru's key is meaningless
# against the wrong base_url; the openai-compatible lane legitimately falls back to the
# legacy OPENAI_* pair).  Deriving a per-run credential set from anything but this table is
# guessing: `anthropic/claude-sonnet-4.6` is an OPENROUTER model id, only `anthropic::…` is direct.
PROVIDER_CREDENTIAL_GROUPS: dict[str, tuple[str, ...]] = {
    **{kind: tuple(flat for _field, flat, _secret in spec.fields)
       + (_LEGACY_COMPATIBLE_KEYS if kind == "openai-compatible" else ())
       for kind, spec in PROVIDER_KINDS.items()},
    "local": (),
    # The owned engine holds credentials; no control token reaches model settings/env.
    "claudexor": (),
}

# Active settings keys that hold a ROUTED model identity (prefix -> provider via
# provider_for_model). Heavy and the retired review scalars are migration/history
# inputs, not live route selectors; the active set keeps consumers (including
# Provider Test) from accidentally resurrecting them.
# Superset of the live slots; a key absent from settings still declares whatever
# ``config.SETTINGS_DEFAULTS`` will hand the runtime, which is why declared_model_settings()
# fills the defaults in rather than treating "unset" as "unused".
ACTIVE_MODEL_SETTING_KEYS: tuple[str, ...] = (
    "OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT",
    "OUROBOROS_MODEL_VISION", "OUROBOROS_MODEL_CONSCIOUSNESS",
    "OUROBOROS_MODEL_FALLBACKS", "OUROBOROS_MODEL_FALLBACK",
    "OUROBOROS_WEBSEARCH_MODEL", "OUROBOROS_MODEL_SAFETY", "OUROBOROS_MODEL_SAFETY_RECHECK",
)
LEGACY_MODEL_SETTING_KEYS: tuple[str, ...] = ("OUROBOROS_MODEL_HEAVY",)
# Compatibility import name. Its meaning is now explicitly the active set.
MODEL_SETTING_KEYS = ACTIVE_MODEL_SETTING_KEYS

# Settings keys whose value is a Claude Agent SDK / Claude Code model NAME (``opus[1m]``),
# NOT a routed model identity: they carry no provider prefix, so provider_for_model would
# mis-route them to OpenRouter.  Their transport is the Anthropic SDK subprocess, which
# authenticates with ANTHROPIC_API_KEY, so a non-empty value DECLARES the anthropic provider.


_CONNECTION_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}")
# Reserved for a kind's built-in connection: ``K@default::m`` is ``K::m``.
BUILTIN_CONNECTION = "default"


@dataclass(frozen=True)
class RouteParts:
    """One model route string read by the route grammar (``parse_model_route``)."""

    kind: str
    connection: str
    model: str
    local: bool = False
    valid: bool = True


def parse_model_route(value: Any, *, use_local: bool | None = None) -> RouteParts:
    """The ONE route grammar; pure, it reads no settings.

    A bare id is OpenRouter's, ``kind::model`` a kind's built-in connection,
    ``kind@name::model`` a named API connection (``@default`` is the built-in one),
    ``claudexor::source=model`` the owned subscription engine and ``claudexor@name::source=model``
    the named remote engine ``name`` (``remote_engines``: where it runs, never an account, which
    keeps its own axis), a trailing `` (local)`` the local lane. A malformed name is
    ``valid=False``; an unknown head stays an opaque OpenRouter id. The model part is returned
    as written. ``use_local`` is the lane the caller already knows, and then the text never
    decides it: ``True`` is the local runtime whatever the model says, ``False`` the network, where
    the label is part of the id, as a send resolves it. ``None`` (a row or a record that states no
    lane) reads the label."""
    text = str(value or "").strip()
    if use_local or (use_local is None and text.endswith(" (local)")):
        return RouteParts("local", "", text.removesuffix(" (local)"), local=True)
    head, separator, model = text.partition("::")
    kind, at, name = head.partition("@")
    if not separator or kind not in ROUTE_KINDS:
        return RouteParts("openrouter", "", text)
    if not at:
        return RouteParts(kind, "", model)
    if kind not in ROUTE_KINDS or not _CONNECTION_NAME.fullmatch(name):
        return RouteParts(kind, name, model, valid=False)
    return RouteParts(kind, "" if name == BUILTIN_CONNECTION else name, model)


def connection_id(kind: str, name: str = "") -> str:
    """The picker source id of a connection: ``kind`` for the built-in, ``kind@name`` otherwise."""
    return f"{kind}@{name}" if name else kind


def payment_source(model: Any = "", use_local: bool | None = None) -> tuple[str, ...]:
    """What a route is paid to: this computer's lane, one API connection, or one harness of one subscription engine.
    Never the model or the account: a change of either stays on the same source, and an agent row on its harness's
    default model (``claudexor::codex=``) names it as well. ``()`` for a route that names none."""
    if not isinstance(model, str) or (use_local is not None and not isinstance(use_local, bool)):
        return ()
    route = parse_model_route(model, use_local=use_local)
    if route.local:
        return ("local",)
    source, separator, _native = route.model.partition("=")
    if not route.valid or not source.strip() or (route.kind == "claudexor" and not separator):
        return ()
    return (route.kind, route.connection, source.strip()) if route.kind == "claudexor" else (route.kind, route.connection)


def same_payment_source(one: Any, other: Any) -> bool:
    """Whether two ``(model, use_local, ...)`` routes are proven to be paid to one source: a route naming none never is."""
    first, second = (payment_source(*route[:2]) if isinstance(route, (list, tuple)) else () for route in (one, other))
    return bool(first) and first == second


def provider_for_model(model: str, *, use_local: bool | None = None) -> str:
    """Return the execution provider for a model id (``local`` for local lanes; ``use_local``: ``parse_model_route``)."""
    return parse_model_route(model, use_local=use_local).kind


# Physical per-request ceilings on tool schemas, by execution provider; a provider absent here has no known
# ceiling. OpenAI's own API refuses a longer `tools` array (400 array_above_max_length); the same models through
# OpenRouter accepted 129 (provider canary, CI run 37204372307, 2026-10-04). Change a number only on a documented
# limit or one bounded send of ceiling + 1 schemas to the exact route (the provider canaries): too high refuses
# requests above it; too low or invented sends overflow schemas out of the request needlessly (still loadable).
PROVIDER_TOOL_SCHEMA_LIMITS: dict[str, int] = {"openai": 128}


def tool_schema_limit(model: str, *, use_local: bool = False) -> int | None:
    """The route's ceiling on tool schemas in one request, or None when none is known."""
    return PROVIDER_TOOL_SCHEMA_LIMITS.get(provider_for_model(model, use_local=use_local))


def parse_claudexor_model(model: str) -> tuple[str, str]:
    """Split the model transport's opaque source and model, never an account pin; the engine
    (``claudexor_engine``) is the route head's, so a remote engine's model splits the same way."""
    head, sep, rest = str(model).partition("::")
    kind, at, name = head.partition("@")
    if not sep or kind != "claudexor" or (at and not _CONNECTION_NAME.fullmatch(name)):
        raise ValueError("Not a Claudexor model identity")
    source, separator, native_model = rest.partition("=")
    if not separator or not source.strip() or not native_model.strip():
        raise ValueError("Claudexor models use claudexor::<source>=<model>")
    return source.strip(), native_model.strip()


def subscription_binding_mismatch(actual: RouteParts, owner: RouteParts) -> str:
    """Which subscription boundary separates two parsed routes; the native model may differ."""
    source, _, native = actual.model.partition("=")
    if not actual.valid or actual.kind != "claudexor" or not source.strip() or not native.strip():
        return "account_pin_binding_unconfirmed"
    if owner.kind != "claudexor":
        if actual.connection:
            return "account_pinned_on_another_engine"
        return "account_pinned_on_another_source" if source.strip() == "claude" else ""
    owner_source, _, owner_native = owner.model.partition("=")
    if not owner.valid or not owner_source.strip() or not owner_native.strip():
        return "account_pin_binding_unconfirmed"
    if actual.connection != owner.connection:
        return "account_pinned_on_another_engine"
    return "account_pinned_on_another_source" if source.strip() != owner_source.strip() else ""


def claudexor_engine(model: str, *, use_local: bool | None = None) -> str:
    """The named remote engine a Claudexor route runs on ("" for the owned engine or another kind)."""
    route = parse_model_route(model, use_local=use_local)
    return route.connection if route.kind == "claudexor" and route.valid else ""


def claudexor_engine_kwargs(model: str) -> dict:
    """``{"engine": name}`` for a remote engine's route, ``{}`` otherwise: a catalog read's keyword. Only a network
    route has a catalog to read, so its id is read as its send resolves it."""
    engine = claudexor_engine(model, use_local=False)
    return {"engine": engine} if engine else {}


def claudexor_route(engine: str, source: str, model: str) -> str:
    """The route id of ``source=model`` on ``engine`` ("" = the owned engine): the inverse of the two readers."""
    return f"claudexor{'@' + engine if engine else ''}::{source}={model}"


def resolve_model_target(
    model: str,
    *,
    effort: str = "",
    credential_ref: str = "",
    context_window: int = 0,
) -> ResolvedModelTarget:
    """Construct the ABI-4 typed target at an EXISTING resolution seam.

    Wraps what the resolution already computed (reuse-first): the transport
    lane comes from ``provider_for_model``, and the optional facts keep their
    typed sentinels unless the calling seam genuinely resolved them. No
    parallel resolver, no pricing, no window probing — a context window is
    Capability Evidence's fact (0 = unknown, fail-open).
    """
    model_id = str(model or "").strip()
    return ResolvedModelTarget(
        model_id=model_id,
        provider_route=provider_for_model(model_id),
        credential_ref=str(credential_ref or "").strip(),
        effort=str(effort or "").strip(),
        context_window=max(0, int(context_window or 0)),
    )


def fallback_candidate_targets(active_model: str = "", *, preserve_slots: bool = False) -> tuple[ResolvedModelTarget, ...]:
    """The cross-model fallback candidate ladder as typed targets (ABI-4).

    Same membership and order as ``model_slots.get_fallback_models`` — a typed
    view over the ONE chain SSOT, not a second resolver. ``preserve_slots`` keeps
    repeated model ids so callers can compare their distinct configured account bindings.
    Effort stays the ""
    sentinel: the ladder resolves destinations, the dispatching round owns the
    active effort. ``provider_route`` stays the ``""`` sentinel DELIBERATELY:
    the chain's local-vs-remote dispatch lane is the loop's single global
    ``USE_LOCAL_FALLBACK`` flag (the pre-existing contract, byte-identical
    through the ABI-4 sweep), so a per-candidate route here would be a
    fabricated fact no dispatcher consumes.
    """
    from ouroboros.model_slots import get_fallback_models, parse_fallback_chain

    return tuple(
        ResolvedModelTarget(model_id=model, provider_route="")
        for model in (parse_fallback_chain() if preserve_slots else get_fallback_models(active_model))
    )


# The dedicated compatible pair and the legacy pair the built-in connection falls back to.
COMPATIBLE_LEGACY_PAIR = {"OPENAI_COMPATIBLE_API_KEY": "OPENAI_API_KEY", "OPENAI_COMPATIBLE_BASE_URL": "OPENAI_BASE_URL"}


def compatible_endpoint(value: Callable[[str], str]) -> tuple[str, str]:
    """``(api_key, base_url)`` of the OpenAI-compatible lane, one pair on every path.

    A dedicated ``OPENAI_COMPATIBLE_BASE_URL`` travels only with its own key (blank = an
    endpoint without auth); without it the legacy ``OPENAI_BASE_URL`` travels only with
    ``OPENAI_API_KEY``. Neither pair borrows the other's key. ``value`` reads one stripped setting."""
    if base := value("OPENAI_COMPATIBLE_BASE_URL"):
        return value("OPENAI_COMPATIBLE_API_KEY"), base
    return value("OPENAI_API_KEY"), value("OPENAI_BASE_URL")


def compatible_endpoint_configured(value: Callable[[str], str]) -> bool:
    """Readiness of that pair: the dedicated endpoint (its key optional), or the legacy endpoint
    with its key. A dedicated key without its endpoint configures nothing."""
    key, base = compatible_endpoint(value)
    return bool(base and (key or value("OPENAI_COMPATIBLE_BASE_URL")))


def _route_has_credentials(route: RouteParts, settings: Mapping[str, Any] | None) -> bool:
    """Whether ``route``'s connection can serve: enabled, with its credential/endpoint."""
    if route.kind == "claudexor":  # A selected engine route needs no API key in Ouroboros; a remote one its row.
        if not route.valid or not route.connection:
            return route.valid
        from ouroboros.remote_engines import engine_connection_rows

        return any(row.get("name") == route.connection and row.get("enabled", True) is not False
                   for row in engine_connection_rows(settings))
    if route.kind == "local":
        return settings is None or bool(str(settings.get("LOCAL_MODEL_SOURCE") or "").strip())
    from ouroboros.provider_connections import connection_configured, settings_view

    return connection_configured(route, *settings_view(settings))


def provider_has_credentials(provider: str) -> bool:
    """Whether a kind's built-in connection is configured (unknown kinds read OpenRouter's);
    a managed engine's live readiness is separate."""
    kind = provider if provider in ROUTE_KINDS or provider == "local" else "openrouter"
    return _route_has_credentials(RouteParts(kind, "", ""), None)


def provider_has_credentials_in_settings(provider: str, settings: dict) -> bool:
    """Mapping-based twin used by pure config/default compilers (no ambient env but GigaChat's launch token)."""
    kind = provider if provider in ROUTE_KINDS or provider == "local" else "openrouter"
    return _route_has_credentials(RouteParts(kind, "", ""), settings or {})


def model_has_credentials_in_settings(model: str, settings: dict, *, use_local: bool | None = None) -> bool:
    return _route_has_credentials(parse_model_route(model, use_local=use_local), settings or {})


def model_has_credentials(model: str, *, use_local: bool | None = None) -> bool:
    """Return True when the connection the model names has usable credentials configured."""
    return _route_has_credentials(parse_model_route(model, use_local=use_local), None)


def any_api_connection_configured(settings: Mapping[str, Any] | None = None) -> bool:
    """Whether any API connection, built-in or named, is enabled with its credential/endpoint."""
    from ouroboros.provider_connections import configured_connections

    return bool(configured_connections(settings))


def local_only_review_route_env(settings: Mapping[str, Any] | None = None) -> bool:
    """Whether review slots must inherit the configured local Main route."""
    value = runtime_setting("USE_LOCAL_MAIN", "") if settings is None else settings.get("USE_LOCAL_MAIN")
    local_main = str(value or "").strip().lower()
    if local_main not in {"1", "true", "yes", "on"}:
        return False
    return not any_api_connection_configured(settings)


def review_model_uses_local(model: str, *, settings: Mapping[str, Any] | None = None) -> bool:
    """Return the transport route for a resolved review slot."""
    return local_only_review_route_env(settings) or provider_for_model(str(model or "").strip()) == "local"


def credentialed_slot(model: str, role: str = "") -> tuple[str, str]:
    """``(model, role)`` if ``model`` (a network route) is credentialed, else the first network model
    of a configured slot whose provider has credentials, with that slot's own role, whose account it
    runs on (light → ``fallback:<index>`` → main; a slot whose box runs it locally is none). Answers
    ``(model, role)`` when nothing is credentialed so callers surface the original provider error
    rather than a silent swap."""
    from ouroboros.route_choice import box_checked

    if model_has_credentials(model, use_local=False):
        return model, role
    # LIGHT/MAIN are single-model slots; FALLBACKS is a comma chain expanded via the
    # shared SSOT parser (the live Fallbacks slot, route_choice)
    # instead of testing the whole comma-string as one broken model id. Empty Light
    # (default -> Main) simply contributes nothing here.
    slots = (("LIGHT", {"light": runtime_setting("OUROBOROS_MODEL_LIGHT", "")}),
             ("FALLBACK", {f"fallback:{index}": entry for index, entry in enumerate(parse_fallback_chain())}),
             ("MAIN", {"main": runtime_setting("OUROBOROS_MODEL", "")}))
    for box, models in slots:
        for slot, candidate in {} if box_checked(runtime_setting(f"USE_LOCAL_{box}", ""), typed=True) else models.items():
            candidate = str(candidate or "").strip()
            if candidate and model_has_credentials(candidate, use_local=False):
                return candidate, slot
    return model, role


def resolve_credentialed_model(default_model: str) -> str:
    """The model ``credentialed_slot`` answers for ``default_model``."""
    return credentialed_slot(default_model)[0]


def declared_model_settings(
    settings: dict,
    *,
    include_claude_sdk_defaults: bool = True,
) -> dict[str, str]:
    """Declare configured slots, including shipped defaults for absent choices.

    Blank Main uses its default; blank optional roles follow another slot or disable a chain.
    ``include_claude_sdk_defaults`` is a retired no-op: those dedicated slots are gone."""
    settings = settings or {}
    declared: dict[str, str] = {}
    for key in MODEL_SETTING_KEYS:
        default = SETTINGS_DEFAULTS.get(key, "")
        value = str(settings.get(key, default) or "").strip()
        if not value and key == "OUROBOROS_MODEL":
            value = str(default).strip()
        if value:
            declared[key] = value
    return declared


def providers_for_declared_models(declared: dict) -> dict[str, list[str]]:
    """Map ``{settings key: model string}`` to ``{provider: sorted model strings}``.

    Comma chains (fallbacks, review triads) are expanded; the Claude-SDK slots resolve to
    ``anthropic`` by transport rather than by prefix."""
    found: dict[str, set] = {}
    for key, raw in (declared or {}).items():
        text = str(raw or "").strip()
        if not text:
            continue
        for part in text.split(","):
            model = part.strip()
            if model:
                found.setdefault(provider_for_model(model), set()).add(model)
    return {provider: sorted(models) for provider, models in sorted(found.items())}


def credential_keys_for_providers(providers) -> tuple[str, ...]:
    """Return the ordered, de-duplicated credential keys a provider set needs."""
    keys: list[str] = []
    for provider in providers:
        group = PROVIDER_CREDENTIAL_GROUPS.get(str(provider))
        if group is None:
            # Unknown provider: fail OPEN with its primary key rather than silently
            # handing a run no credential at all.
            group = tuple(filter(None, (PROVIDER_ENV_KEYS.get(str(provider), ""),)))
        for key in group:
            if key not in keys:
                keys.append(key)
    return tuple(keys)


ALL_PROVIDER_CREDENTIAL_KEYS: frozenset[str] = frozenset(
    key for group in PROVIDER_CREDENTIAL_GROUPS.values() for key in group
)
# Every setting a route's credential or endpoint is read from: the flat keys of the
# built-in connections (legacy compatible pair included) and the named connections.
ROUTE_CREDENTIAL_SETTING_KEYS: frozenset[str] = ALL_PROVIDER_CREDENTIAL_KEYS | {CONNECTIONS_KEY}


def _search_route_models(settings: dict) -> list[str]:
    """Routed spellings, in route order, of the legs the configured built-in search of ``settings``
    sends its choice on, whatever their local readiness: every leg of the saved model (its named
    connection kept); where the Source's recommendations are the choice instead (blank or unapplied
    Model, or a saved one no transport serves, which a call naming its own model meets), every
    recommended leg. Auto's other-model fallback behind a saved model is no part of that choice, and a
    skill Source sends on none of these routes."""
    from ouroboros.search_routes import resolve_web_search_route

    route = resolve_web_search_route(settings=settings)
    if route.get("error"):
        route = resolve_web_search_route(settings=settings, model="")
    legs = [leg for leg in route["legs"] + route["unavailable"] if leg["source"] != "ddgs" and "extension_source" not in route]
    chosen = [leg for leg in legs if leg["model_source"] == "selection"] or legs
    return [f"{connection_id(leg['source'], leg.get('connection', ''))}::{leg['model']}" for leg in chosen]


def provider_credential_plan(
    settings: dict,
    *,
    include_claude_sdk_defaults: bool = True,
) -> dict:
    """Derive WHICH provider credentials a settings mapping's declared models actually need.

    Returns ``{declared_model_slots, providers, planned_keys, fail_open}``.  ``fail_open`` is
    the disclosed legacy escape hatch: when nothing resolves the plan carries the full credential
    universe, except when an authored blank displaces a network default. The optional
    ``include_claude_sdk_defaults`` switch is RETIRED (no-op): the Claude-SDK transport and
    its dedicated model slots are gone, so both values produce the same plan. The web search
    Model is planned as the routes its configured search sends (``_search_route_models``),
    never by reading its value as a chat route."""
    from ouroboros.model_slots import MODEL_ROLE_SETTINGS

    settings = settings or {}
    declared = declared_model_settings(settings)
    search_key = MODEL_ROLE_SETTINGS["websearch"]
    chat = {key: value for key, value in declared.items() if key != search_key}
    providers = providers_for_declared_models({**chat, search_key: ",".join(_search_route_models(settings))})
    planned = credential_keys_for_providers(providers)
    if any(parse_model_route(model).connection for models in providers.values() for model in models):
        planned += (CONNECTIONS_KEY,)  # a named connection travels as its row, not as flat keys
    # Respecting an authored blank must never increase the grant over filling that blank with the default.
    fail_open = not planned and not any(
        key in settings and key not in declared and SETTINGS_DEFAULTS.get(key) for key in MODEL_SETTING_KEYS
    )
    if fail_open:
        planned = tuple(sorted(ALL_PROVIDER_CREDENTIAL_KEYS))
    return {
        "declared_model_slots": declared,
        "providers": providers,
        "planned_keys": sorted(planned),
        "fail_open": fail_open,
    }


OPENAI_DIRECT_DEFAULTS = {
    "main": "openai::gpt-5.6-terra",
    "heavy": "",
    "light": "openai::gpt-5.6-luna",
    "fallback": "openai::gpt-5.6-sol",
    # Deep self-review is a real slot with a SHIPPED default; without a
    # per-provider value a direct-only install keeps an unreachable
    # OpenRouter-form id it has no credential for (v6.82.0). Only providers whose
    # model genuinely carries the >=1M window this review sizes against get one —
    # Cloud.ru and GigaChat are documented BELOW that floor, so filling their slot
    # would advertise a deep review that is doomed to overflow its real route.
    #
    # Plain Sol, the same model the OpenRouter default names. A `-pro` suffix is an
    # OpenRouter routing slug, not an OpenAI model id: live-probed 2026-07-29 against
    # api.openai.com, `gpt-5.6-sol-pro` on /v1/chat/completions -> 404; the pro
    # reasoning mode exists only on /v1/responses as `reasoning.mode="pro"` (200),
    # and passing `reasoning` to /v1/chat/completions -> 400 "Unknown parameter".
    # No send of ours carries `reasoning.mode`, so an owner's pinned `-pro` slug
    # lands here too (deep_self_review.deep_review_route).
    "deep_self_review": "openai::gpt-5.6-sol",
}
# An OpenAI connection explicitly on Responses (``api_surface``; a never-chosen one runs Chat and keeps the
# table above): GPT-6.1 tools work only there (reasoning guide and model pages, 16.11.2026). Deep review takes
# plain Sol 6.1, whose official page states the 1,050,000-token window that review sizes against.
OPENAI_RESPONSES_DIRECT_DEFAULTS = {**OPENAI_DIRECT_DEFAULTS, "main": "openai::gpt-6.1-terra",
                                    "light": "openai::gpt-6-luna", "fallback": "openai::gpt-6.1-sol",
                                    "deep_self_review": "openai::gpt-6.1-sol"}

CLOUDRU_DIRECT_DEFAULTS = {
    # Listed in Cloud.ru's public catalog (GET https://foundation-models.api.cloud.ru/v1/models, read 2026-12-27; no
    # live send). The same id tests a new key: once the catalog drops it, a good key looks broken.
    "main": f"cloudru::{CLOUDRU_GLM_53}",
    "heavy": "",
    "light": f"cloudru::{CLOUDRU_GLM_53}",
    "fallback": f"cloudru::{CLOUDRU_GLM_53}",
}

GIGACHAT_DIRECT_DEFAULTS = {
    # Ultra is available only to individuals in Freemium. GigaChat 2 Max is
    # available to personal and legal-entity paid plans as well, so it is the
    # strongest current default that does not strand B2B/CORP installs.
    "main": "gigachat::GigaChat-2-Max",
    "heavy": "gigachat::GigaChat-2-Max",
    "light": "gigachat::GigaChat-2-Max",
    "fallback": "gigachat::GigaChat-2-Max",
}

MINIMAX_DIRECT_DEFAULTS = {
    "main": "minimax::MiniMax-M3",
    "heavy": "minimax::MiniMax-M3",
    "light": "minimax::MiniMax-M3.1-Flash",
    "fallback": "minimax::MiniMax-M3.1-Flash",
    # NO deep_self_review default: MiniMax documents M3 as "up to 1M tokens" with a
    # GUARANTEED minimum of 512K (platform.minimax.io, 2026-08). Deep review sizes
    # against a firm 1M window, so the guaranteed floor decides — the slot follows
    # the Cloud.ru/GigaChat clear-instead-of-fill path; owners can opt in manually.
}

ZAI_DIRECT_DEFAULTS = {
    "main": "zai::glm-5.3",
    "heavy": "",
    "light": "zai::glm-5.3-flash",
    # Image input per docs.z.ai/guides/vlm/glm-5.3-flash.md (read 2026-10-08; glm-5.3
    # is text-only). A contributor probe (2026-10-06) covered the Coding Plan endpoint
    # only; pay-as-you-go rests on the docs. A new install's wizard proposes it; a
    # saved Vision choice, empty included, stays as saved.
    "vision": "zai::glm-5.3-flash",
    "fallback": "zai::glm-5.3-flash",
    # No deep_review default: the route publishes no window metadata and no live
    # measurement exists, so the slot follows the MiniMax clear-instead-of-fill path.
}

DEEPSEEK_DIRECT_DEFAULTS = {
    "main": "deepseek::deepseek-v4-pro",
    "heavy": "",
    # The official current Flash alias (api-docs.deepseek.com/quick_start/pricing, read 2026-11-16: serves
    # DeepSeek-V4.1-Flash-1017); a saved deepseek-v4-flash stays as written and keeps being accepted.
    "light": "deepseek::deepseek-flash",
    "fallback": "deepseek::deepseek-flash",
    # DeepSeek documents a FIRM 1M context on every v4 model (api-docs
    # 2026-08: "1M context, 384K max output" with no guaranteed-minimum
    # caveat), so the slot follows the OpenAI/Anthropic fill pattern rather
    # than the MiniMax clear-instead-of-fill path (whose guaranteed floor was
    # 512K). The route's /models endpoint publishes NO window metadata, so the
    # sizing remains evidence-driven; a missing window measurement does not
    # remove review authority (see ARCHITECTURE §7).
    "deep_self_review": "deepseek::deepseek-v4-pro",
    # No vision default: deepseek-v4-flash-vision-exp is experimental and is
    # for explicit owner selection only.
}

AIMLAPI_DIRECT_DEFAULTS = {
    # Ids from the live catalog (GET https://api.aimlapi.com/v1/models?include=all, read 2026-12-07), rows of
    # type openai/chat-completions. Both list tools, streaming and image input; the light model is the cheap one.
    "main": "aimlapi::anthropic/claude-sonnet-5.5",
    "heavy": "",
    "light": "aimlapi::google/gemini-3.8-flash",
    "fallback": "aimlapi::google/gemini-3.8-flash",
    # No vision default: an empty Vision follows Main as usual (an image goes to Main), and only a model the owner
    # chooses there receives a video, audio or PDF original (tools/vision.py); a saved choice, empty too, stays.
    # No deep_self_review default: no window measurement of this route exists yet, so the slot follows the
    # MiniMax/Z.ai clear-instead-of-fill path; owners can opt in manually.
}

ANTHROPIC_DIRECT_DEFAULTS = {
    "main": "anthropic::claude-opus-5-5",
    "heavy": "",
    "light": "anthropic::claude-sonnet-5-5",
    "fallback": "anthropic::claude-sonnet-5-5",
    # Deep self-review is a real slot with a SHIPPED default; without a
    # per-provider value a direct-only install keeps an unreachable
    # OpenRouter-form id it has no credential for (v6.82.0).
    "deep_self_review": "anthropic::claude-opus-5-5",
}

DIRECT_PROVIDER_DEFAULTS = {
    "openai": OPENAI_DIRECT_DEFAULTS,
    "anthropic": ANTHROPIC_DIRECT_DEFAULTS,
    "cloudru": CLOUDRU_DIRECT_DEFAULTS,
    "gigachat": GIGACHAT_DIRECT_DEFAULTS,
    "minimax": MINIMAX_DIRECT_DEFAULTS,
    "deepseek": DEEPSEEK_DIRECT_DEFAULTS,
    "zai": ZAI_DIRECT_DEFAULTS,
    "aimlapi": AIMLAPI_DIRECT_DEFAULTS,
}

# Review panels are declared as provider ROLE sequences, one seat per role, then
# compiled against the owner's current provider-prefixed Main/Light values. This
# keeps explicit custom models useful while making the shipped single-provider
# policy obvious: a provider reviews on its strongest Main ONCE (owner Q5=A —
# copies of one model would each pay a run and add no second opinion), and
# MiniMax keeps its mixed panel of two models.
DIRECT_PROVIDER_REVIEW_ROLES = {
    "openai": ("main",),
    "anthropic": ("main",),
    "cloudru": ("main",),
    "gigachat": ("main",),
    "minimax": ("main", "light", "light"),
    "deepseek": ("main",),
    "zai": ("main",),
    "aimlapi": ("main",),
}

def normalize_anthropic_model_id(model_id: str) -> str:
    """Anthropic's own spelling of a model: routers write a generation with a dot (``claude-opus-5.5``), its API with a
    dash. The older order (``claude-3.7-sonnet``) and dated or suffixed ids are not respelled: those differ in more."""
    return re.sub(r"\A(claude-[a-z]+-\d+)\.(\d+)\Z", r"\1-\2", str(model_id or "").strip())


def migrate_model_value(provider: str, value: str) -> str:
    text = str(value or "").strip()
    if provider == "openai":
        if text.startswith("openai/"):
            return f"openai::{text[len('openai/'):]}"
        return text
    if provider == "anthropic":
        if text.startswith("anthropic::"):
            return f"anthropic::{normalize_anthropic_model_id(text[len('anthropic::'):])}"
        if text.startswith("anthropic/"):
            return f"anthropic::{normalize_anthropic_model_id(text[len('anthropic/'):])}"
        return text
    if provider == "cloudru":
        if text.startswith("cloudru::"):
            return text
        if text.startswith("cloudru/"):
            return f"cloudru::{text[len('cloudru/'):]}"
        return text
    if provider == "minimax":
        if text.startswith("minimax::"):
            return text
        if text.startswith("minimax/"):
            return f"minimax::{text[len('minimax/'):]}"
        return text
    if provider == "deepseek":
        if text.startswith("deepseek::"):
            return text
        if text.startswith("deepseek/"):
            return f"deepseek::{text[len('deepseek/'):]}"
        return text
    if provider == "zai":
        for vendor in ("zai/", "z-ai/"):  # OpenRouter lists this vendor as ``z-ai``
            if text.startswith(vendor):
                return f"zai::{text[len(vendor):]}"
        return text
    return text


def legacy_openai_base_url(settings: Mapping[str, Any] | None = None) -> str:
    """The legacy base URL ('' when unset); the built-in OpenAI key then serves that endpoint, not OpenAI."""
    read = runtime_setting if settings is None else settings.get
    return str(read("OPENAI_BASE_URL", "") or "").strip()


def legacy_openai_base(settings: Mapping[str, Any] | None = None) -> bool:
    """Whether the legacy base URL is set; the built-in OpenAI key then serves that endpoint, not OpenAI."""
    return bool(legacy_openai_base_url(settings))


def configured_kinds(settings: Mapping[str, Any] | None = None) -> set[str]:
    """API kinds with at least one enabled connection, built-in or named, that can serve."""
    from ouroboros.provider_connections import configured_connections

    return {kind for kind, _name in configured_connections(settings)}


def direct_only_kinds(settings: Mapping[str, Any] | None = None, *, kinds: set[str] | None = None) -> tuple[str, ...]:
    """Direct API kinds that serve, in order; none when OpenRouter or a compatible endpoint (the legacy pair too) does.
    ``kinds`` reuses an already computed ``configured_kinds`` so a caller that has it does not enumerate the
    connections a second time (the proposal path reads them once)."""
    kinds = configured_kinds(settings) if kinds is None else kinds
    if {"openrouter", "openai-compatible"} & kinds:
        return ()
    return tuple(kind for kind in PROVIDER_KINDS if kind in kinds and kind in DIRECT_PROVIDER_DEFAULTS)


def exclusive_direct_kind(settings: Mapping[str, Any] | None = None) -> str:
    """The one direct-only kind, else ''. The legacy pair (``OPENAI_BASE_URL`` with ``OPENAI_API_KEY``) leaves none even
    with the compatible connection switched off: its key belongs to that address. The address alone decides nothing.

    A profiled compatible key (``compatible_profiles``) never counts here:
    adding one beside a direct provider, and choosing it for a role, leaves that provider's proposals for the other
    roles as they were. Every other compatible key counts as it always did."""
    from ouroboros.provider_connections import configured_connections, find_row, settings_view
    from ouroboros.compatible_profiles import profile_of

    read, rows = settings_view(settings)
    if all(str(read(key, "") or "").strip() for key in _LEGACY_COMPATIBLE_KEYS):
        return ""
    kinds = {kind for kind, name in configured_connections(settings)
             if not (name and profile_of(find_row(rows, kind, name)))}
    direct = direct_only_kinds(settings, kinds=kinds)
    return direct[0] if len(direct) == 1 else ""


def proposal_connection(kind: str, settings: Mapping[str, Any] | None = None) -> str | None:
    """The connection of ``kind`` an automatic proposal names (#2969): '' — the built-in one —
    when it serves or none of the kind does, else the only named one that serves; None when
    several named ones serve and the built-in does not: the owner chooses, nothing is guessed."""
    from ouroboros.provider_connections import configured_connections

    names = [name for served, name in configured_connections(settings) if served == kind]
    if not names or "" in names:
        return ""
    return names[0] if len(names) == 1 else None


def route_on_connection(model: str, kind: str, name: str) -> str:
    """A route of ``kind``'s built-in connection (``openai::m``, a bare OpenRouter id) spelled on
    its named connection ``name`` (``openai@name::m``); any other route, or ``name`` '', as written."""
    route = parse_model_route(model)
    if not name or route.kind != kind or route.connection or not route.valid:
        return model
    return f"{connection_id(kind, name)}::{route.model}"


# The settings whose presence decides whether a built-in connection is configured (and
# the named connections): credentials by presence only, never their values.
READINESS_SETTING_KEYS: frozenset[str] = frozenset({
    *(spec.flat_key(field) for spec in PROVIDER_KINDS.values() for group in spec.ready for field in group),
    *_LEGACY_COMPATIBLE_KEYS,
})


def compatible_only_main_model(settings: Mapping[str, Any]) -> str:
    """Main's exact OpenAI-compatible route when such endpoints are the install's ONLY
    remote access, else ''.

    #1116: the shipped reviewer defaults are OpenRouter ids such an install cannot
    reach, and the direct-provider remap deliberately excludes the compatible
    endpoint. Review defaults then use the one model this install demonstrably
    pays for — never a guessed id from another provider (less diversity, disclosed).
    """
    if configured_kinds(settings) != {"openai-compatible"} or legacy_openai_base(settings):
        return ""
    main = str(settings.get("OUROBOROS_MODEL") or "").strip()
    return main if parse_model_route(main).kind == "openai-compatible" else ""


# A built-in connection's endpoint as Capability Evidence fingerprints it, byte for byte
# what stored window evidence and owner acknowledgements were filed under: none for the
# fixed-endpoint kinds, the saved endpoint for these, the region/plan endpoint for MiniMax/Z.ai.
_FINGERPRINT_ENDPOINT_FIELD = {"openai-compatible": "base_url", "cloudru": "base_url", "gigachat": "base_url"}


def capability_base_url(model: str, settings: Mapping[str, Any] | None = None, *,
                        use_local: bool | None = None) -> str:
    """Capability fingerprint endpoint; legacy OpenAI and public fixed routes keep their keys."""
    from ouroboros.openrouter_attribution import openrouter_capability_base_url, openrouter_connection_base_url
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.provider_connections import connection_values, settings_view

    route = parse_model_route(model, use_local=use_local)
    if route.kind not in PROVIDER_KINDS:
        return ""
    read, rows = settings_view(settings)
    try:
        get = connection_values(route, read, rows)
    except ConnectionUnavailable:
        return ""
    if route.kind == "minimax":
        return resolve_minimax_base_url(get("region") or "")
    if route.kind == "zai":
        return resolve_zai_base_url(get("plan") or "")
    if route.kind == "openai":
        return "" if route.connection else str(read("OPENAI_BASE_URL", "") or "")
    if route.kind == "openrouter":
        return openrouter_capability_base_url(openrouter_connection_base_url(route.connection))
    field = _FINGERPRINT_ENDPOINT_FIELD.get(route.kind)
    return str(get(field) or "") if field else ""


_KIND_CHOICES = {("minimax", "region"): (MINIMAX_REGION_ENDPOINTS, "global_en or cn_zh"),
                 ("zai", "plan"): (ZAI_PLAN_ENDPOINTS, "payg or coding"),
                 ("openai", "api_surface"): (OPENAI_API_SURFACES, "chat_completions or responses"),
                 ("openai-compatible", "ollama_keep_alive"): (OLLAMA_KEEP_ALIVE, "15m or 30m")}


def openai_api_surface(value: Any) -> str:
    """An OpenAI connection's API: '' (never chosen) is the Chat Completions it always ran; a closed choice
    as written; anything else raises ``ValueError``, never a surface guessed from a model or a fallback."""
    text = str(value or "").strip().lower() or "chat_completions"
    if text not in OPENAI_API_SURFACES:
        raise ValueError(f"OpenAI API surface must be chat_completions or responses, not {str(value)!r}")
    return text


def ollama_keep_alive(value: Any) -> str:
    """A connection's stored choice as the ``keep_alive`` its native Ollama chats carry; '' for none and for a word that
    is no choice: nothing is sent, and the server's own setting decides."""
    text = str(value or "").strip().lower()
    return text if text in OLLAMA_KEEP_ALIVE else ""


def choice_error(kind: str, field: str, value: Any) -> str:
    """Why ``value`` is not one of a kind field's closed choices (``_KIND_CHOICES``), or ''."""
    choices = _KIND_CHOICES.get((kind, field))
    text = str(value or "").strip().lower()
    return f"must be {choices[1]}" if choices and text and text not in choices[0] else ""


def normalize_builtin_choices(settings: dict, keys=None) -> str:
    """Lower-case the built-in connections' closed choices in place, of ``keys`` only where given (what a save chose:
    another value it carries stays as its author wrote it); the first invalid one's message, else ''."""
    for kind, field in _KIND_CHOICES:
        key = PROVIDER_KINDS[kind].flat_key(field)
        if keys is not None and key not in keys:
            continue
        if error := choice_error(kind, field, settings.get(key)):
            return f"{key} {error}."
        settings[key] = str(settings.get(key) or "").strip().lower()
    return ""


def compute_direct_review_seats(
    provider: str,
    main_model: str,
    light_model: str = "",
) -> list[tuple[str, str]]:
    """A direct provider's review panel as ``(role, model)`` seats, one per declared role: ``role`` is the owner slot a
    seat runs (``main``, or ``light`` for a Light of this provider), '' where the provider's shipped
    Light stands in, on Main's connection (a named Main's key pays for its whole panel)."""
    if provider not in DIRECT_PROVIDER_DEFAULTS:
        return []

    def of_provider(model: str) -> bool:
        route = parse_model_route(model)
        return route.valid and route.kind == provider

    main = migrate_model_value(provider, main_model)
    if not of_provider(main):
        return []
    light = migrate_model_value(provider, light_model) if light_model else ""
    default_light = route_on_connection(migrate_model_value(provider, DIRECT_PROVIDER_DEFAULTS[provider].get(
        "light", "")), provider, parse_model_route(main).connection)
    seats = {"main": ("main", main), "light": ("light", light) if of_provider(light)
             else ("", default_light) if default_light else ("main", main)}
    roles = DIRECT_PROVIDER_REVIEW_ROLES.get(provider, ("main", "light", "light"))
    return [seats.get(role, seats["main"]) for role in roles]


def catalog_response_data(payload: object) -> Any:
    """Return ``payload['data']`` when a JSON /models object carries no non-empty error field."""
    if isinstance(payload, dict):
        error = payload.get("error")
        if error is not None and error is not False and error != "":
            # An upstream error message may echo the Authorization header.
            raise ValueError("Provider returned an error or invalid model catalog")
        return payload.get("data")
    return None


def catalog_row_model_id(row: object, *, allow_name: bool = False) -> str:
    """Canonical bare model identifier from one /models row, stripping outer whitespace."""
    if not isinstance(row, dict):
        return ""
    raw_id = row.get("id")
    if isinstance(raw_id, str):
        stripped = raw_id.strip()
        if stripped or not allow_name:
            return stripped
    elif raw_id is not None:
        return ""
    if allow_name:
        raw_name = row.get("name")
        return raw_name.strip() if isinstance(raw_name, str) else ""
    return ""


def model_catalog_rows(payload: object, *, server_metadata: bool = False) -> list[dict]:
    """Only a successful /models listing can replace a route's evidence, including with an empty list.

    Local server metadata also accepts a bare list and models identified by name.
    """
    data = catalog_response_data(payload) if isinstance(payload, dict) else (payload if server_metadata else None)
    if not isinstance(data, list):
        # An upstream error message may echo the Authorization header.
        raise ValueError("Provider returned an error or invalid model catalog")
    rows = []
    for row in data:
        model = catalog_row_model_id(row, allow_name=server_metadata)
        if model:
            normalized = dict(row)
            if isinstance(row.get("id"), str) and row["id"].strip():
                normalized["id"] = model
            elif server_metadata and isinstance(row.get("name"), str):
                normalized["name"] = model
                if "id" in normalized:
                    normalized["id"] = model
            rows.append(normalized)
    if data and not rows:
        raise ValueError("Provider returned no usable model IDs")
    return rows


def image_input_from_modalities(value: Any) -> bool | None:
    """Image input stated by one input-modality list: True/False, or None when it says nothing.

    Only a non-empty list of non-blank strings is a statement. A missing, null or empty
    list, another shape, or one item that is not a non-blank string leaves it unknown:
    the valid remainder of ``["text", 42]`` or ``["text", ""]`` is not a complete list
    that omits images.
    """
    if isinstance(value, list) and value and all(isinstance(item, str) and item.strip() for item in value):
        return "image" in {item.strip().lower() for item in value}
    return None


def supports_vision(model_id: str, *, model_role: str = "", model_account_override: str | None = None,
                    use_local: bool | None = None) -> bool | None:
    """Image input of the exact route: True, False, or None when nothing sourced says.

    A Claudexor route answers from the input modalities in the catalog of this
    call's role/account (``image_input_from_modalities``), never
    a global overlay; an API route answers from the fresh route-scoped catalog
    record (``vision_routing.route_image_input``). A model's name is not
    evidence, so every other case is None: image senders preserve input when the
    fact is unknown and the actual call returns the route's own answer. Our own
    lanes that cannot carry bytes (local, GigaChat) are the send policy's
    transport fact, decided by lane, not a model fact. Metadata discovery never
    starts an engine or buys a model generation.
    """
    provider = provider_for_model(model_id, use_local=use_local)
    if provider == "local":
        return None
    if provider == "claudexor":
        from ouroboros.gateways.claudexor import ClaudexorUnavailable
        from ouroboros.llm import LLMClient
        from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, model_role_option
        from ouroboros.model_wait import current_model_wait

        source, native_model = parse_claudexor_model(model_id)
        wait = current_model_wait()
        if model_account_override is None and wait is not None:
            model_account_override = wait.overrides.get(model_role, {}).get("model_account_override")
        account = (model_account_override if model_account_override is not None
                   else model_role_option(MODEL_ACCOUNTS_KEY, model_role, model=model_id, use_local=False))
        try:
            catalog = LLMClient.claudexor_model_catalog(
                source, account or None, requested_model=native_model, **claudexor_engine_kwargs(model_id))
        except ClaudexorUnavailable:
            return None
        if catalog.get("source") != source or (account and catalog.get("credentialProfileId") != account):
            return None
        item = next((row for row in catalog.get("models", []) if row.get("id") == native_model), {})
        return image_input_from_modalities(item.get("inputModalities"))
    from ouroboros.vision_routing import route_image_input

    return route_image_input(model_id).verdict


# NOTE (v6.33.0): the static per-model context-window table was REMOVED. It
# perpetually went stale (1M-beta models hard-coded to 200K, [1m] ignored). The
# agent's OWN operating window is the owner low/max context MODE (the SSOT — see
# context_budget.py / loop.py), and external-model windows are resolved by
# Capability Evidence (ouroboros.capability_evidence: confirmed provider metadata
# / local health, or route-fingerprinted owner-ack), fail-closed when unknown.


def normalize_model_identity(model: str) -> str:
    """One model identity across route spellings: ``kind[@name]::m`` -> ``kind/m``, an
    OpenRouter id as itself (``openrouter::`` folded). A connection name says which key
    pays, not which model answers, so it is dropped — except for OpenAI-compatible
    connections, which are different servers that must never share learned facts."""
    text = str(model or "").strip()
    if text.endswith(" (local)"):
        text = text[:-8]
    route = parse_model_route(text)
    if not route.valid or route.kind == "claudexor":
        return text
    native = route.model
    if route.kind == "openrouter":
        if not native.startswith("anthropic/"):
            return native
        route, native = RouteParts("anthropic", "", ""), native[len("anthropic/"):]
    if route.kind == "anthropic":
        native = normalize_anthropic_model_id(native)
    keep_name = route.kind == "openai-compatible" and route.connection
    return f"{connection_id(route.kind, route.connection) if keep_name else route.kind}/{native}"
