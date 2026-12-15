"""
Ouroboros — the owner's own tariffs for routes no provider catalog prices.

``OUROBOROS_MANUAL_PRICING`` is the one manual price table the body allows
(``docs/development/02-naming-and-boundaries.md``): a JSON object the owner writes, each entry
``{"input", "cache_read", "output"}`` with an optional ``cache_write`` in USD per 1M tokens, one flat write rate
whatever the write's lifetime. A key is a route with its connection (``kind@name::model``; ``@default`` names the
built-in one), a kind's route (``kind::model``, any connection of that kind) or, with no route kind before ``::``, a
literal full model id (``openai/gpt-x`` is the model a proxy serves under exactly that name, never the direct OpenAI
route ``openai::gpt-x``); the most specific key that names the route is the selected one, and an invalid selected entry
prices nothing (unknown, never zero, never a cheaper fallback). A key scoped to a kind or a connection never prices
another kind's or connection's route. The table is read live
(``route_choice.ROUTE_SETTING_KEYS``): a cleared or changed table reaches the next candidate a running task builds.

The tariff is pinned to one physical candidate as it is built (``attempt_fields``, in the request's
``cost_evidence``; its attempt row and reservation keep it as ``manual_tariff``): reservation, admission, settlement,
the reply's own amount and the Costs split read that pin, never a later table, and a call without one is never
repriced. A catalog that prices the call wins over it.
"""

from __future__ import annotations

import functools
import json
import math
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from ouroboros.provider_models import (
    ROUTE_KINDS,
    ZAI_PLAN_ENDPOINTS,
    aimlapi_reply_meta,
    normalize_anthropic_model_id,
    parse_model_route,
)

SETTING_KEY = "OUROBOROS_MANUAL_PRICING"
# Routes whose price source is never the owner's table: the local lane, the subscription engine, the pinned catalogs
# and AI/ML API, whose calls count only by the price their own replies state (``pricing.price_source``).
PINNED_ROUTES = ("local", "claudexor", "cloudru", "deepseek", "aimlapi")
RATES = ("input", "cache_read", "cache_write", "output")
# Processing modes a flat ordinary tariff may price; an explicit special tier (priority, flex, fast...) bills otherwise.
SERVED_ORDINARY = ("", "default", "standard", "auto")
# The host may not have a submitted mode. A provider explicitly reporting "unknown" is different.
ORDINARY_MODES = (*SERVED_ORDINARY, "unknown")
_SLASH_KINDS = frozenset(kind for kind in ROUTE_KINDS if kind not in ("openrouter", "claudexor"))


class ManualTariff(tuple):
    """``(input, cache_read, cache_write, output)`` in USD per 1M tokens, the catalog rows' order. One flat write rate
    whatever the write's lifetime, so its ``cache_write_1h`` is that rate; an absent write rate stays unknown (None)."""

    __slots__ = ()

    @property
    def cache_write_1h(self) -> Optional[float]:
        return self[2]


def _names_route(text: str) -> bool:
    """Whether ``text`` is route syntax: ``::`` right after a route kind (and connection); ``vendor@x::m`` and
    ``kind/vendor@x::m`` (a usage spelling) are a model id."""
    head, separator, _ = text.partition("::")
    return bool(separator) and "/" not in head and head.partition("@")[0] in ROUTE_KINDS


def _parts(text: Any, provider: str = "", *, key: bool = False) -> Optional[Tuple[str, Optional[str], str]]:
    """``(kind, connection, model)`` one spelling names, by the route grammar (``parse_model_route``). A recorded
    route's usage spelling ``kind/model`` reads as ``kind::model`` and ``kind@name/model`` as ``kind@name::model``;
    its ``provider`` is the kind it was recorded under (an OpenRouter id keeps its slash, a bare id with no kind is
    OpenRouter's, so ``openrouter/auto`` stays one; only ``openrouter@name/`` names its connection). Only route syntax
    (``_names_route``) names a kind: otherwise (``vendor@x::m`` too) a key is a literal model id (kind ''), never a
    kind's or a connection's key, and a recorded text is that model under its ``provider``. A route's connection is ''
    for the built-in one; a key's is None when it names the kind alone, '' when it names ``@default`` (the built-in)."""
    text = str(text or "").strip()
    head, slash, rest = text.partition("/")
    kind, named_kind = str(provider or "").strip().lower() or ("" if key else "openrouter"), head.partition("@")[0]
    kinds = ROUTE_KINDS if "@" in head else _SLASH_KINDS
    if not key and not _names_route(text) and slash and named_kind in kinds and named_kind == (kind or named_kind):
        text = f"{head}::{rest}"  # the usage spelling of a kind's (or a named connection's) route
    if _names_route(text):
        route = parse_model_route(text, use_local=False)
        if not route.valid:
            return None
        named = key and "@" not in text.partition("::")[0]
        kind, connection, model = route.kind, None if named else route.connection, route.model.strip()
    else:
        connection, model = None if key else "", text
    if kind == "anthropic":
        model = normalize_anthropic_model_id(model)
    return (kind, connection, model) if model else None


def _rank(key: Tuple[str, Optional[str], str], route: Tuple[str, Optional[str], str]) -> Optional[int]:
    """0 a key naming the route's own connection, 1 its kind's route, 2 its bare model id; None: not this route."""
    if key[2] != route[2]:
        return None
    if not key[0]:
        return 2
    if key[0] != route[0] or key[1] not in (None, route[1]):
        return None
    return 1 if key[1] is None else 0


@functools.lru_cache(maxsize=8)
def _parsed(text: str) -> Any:
    """One JSON text read once (a Costs period meets the same table on every row); None when it is not JSON."""
    try:
        return json.loads(text or "{}")
    except (TypeError, ValueError, RecursionError):
        return None


def _table(settings: Optional[Mapping[str, Any]], read_setting: Optional[Callable[..., Any]]) -> Any:
    if settings is not None:
        table = settings.get(SETTING_KEY)
    else:
        if read_setting is None:
            from ouroboros.config import runtime_setting as read_setting
        table = read_setting(SETTING_KEY, "")
    return _parsed(table) if isinstance(table, str) else table


def has_configured_tariffs(settings: Mapping[str, Any]) -> bool:
    """Whether manual pricing is in use anywhere in this settings document, independent of one route's match."""
    table = _table(settings, None)
    return isinstance(table, Mapping) and any(_parts(k, key=True) and _rates(v) is not None for k, v in table.items())


def _select(table: Any, route: str, provider: str = "") -> Optional[Tuple[str, Any]]:
    """``(key, entry)`` of the most specific key naming the route, ties broken by key text (never the table's order),
    whatever that entry holds: a malformed one still shadows every less specific key."""
    return _select_route(table, _parts(route, provider))


def _select_route(table: Any, want: Optional[Tuple[str, Optional[str], str]]) -> Optional[Tuple[str, Any]]:
    """``_select`` for one route already read as ``(kind, connection, model)``."""
    if not isinstance(table, Mapping) or want is None:
        return None
    best: Optional[tuple] = None
    for key, value in table.items():
        name = str(key).strip()
        have = _parts(name, key=True)
        rank = _rank(have, want) if have else None
        if rank is not None and (best is None or (rank, name) < best[:2]):
            best = (rank, name, value)
    return (best[1], best[2]) if best else None


def _rate(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _rates(entry: Any) -> Optional[ManualTariff]:
    """A complete tariff: ``input``, ``cache_read`` and ``output`` finite, non-negative, non-boolean numbers; a
    present but malformed ``cache_write`` invalidates the entry, an absent one stays unknown."""
    if not isinstance(entry, Mapping):
        return None
    rates = ManualTariff(_rate(entry.get(name)) for name in RATES)
    if None in (rates[0], rates[1], rates[3]) or ("cache_write" in entry and rates[2] is None):
        return None
    return rates


def manual_pricing(route: str, settings: Optional[Mapping[str, Any]] = None, *, provider: str = "",
                   read_setting: Optional[Callable[..., Any]] = None) -> Optional[ManualTariff]:
    """The owner's selected tariff for one route (``provider``: the kind its text was recorded under), or None. Read
    from an explicit ``settings`` mapping when given, else through ``read_setting`` (the ambient runtime settings)."""
    selected = _select(_table(settings, read_setting), route, provider)
    return _rates(selected[1]) if selected else None


def _selected(target: Mapping[str, Any], table: Any) -> Optional[Tuple[str, Any]]:
    """The table's selected key and entry for a resolved endpoint, by the route it physically is: its provider, its
    connection and its resolved model. The usage name its calls are recorded under (``usage_model``) is read only for
    a target that states no resolved model; a model id that itself contains ``::`` or ``/`` must not turn the
    endpoint into another kind's route."""
    provider, model = str(target.get("provider") or "").strip().lower(), target.get("resolved_model")
    if not provider or model is None:
        return _select(table, str(target.get("usage_model") or model or ""), str(target.get("provider") or ""))
    model = str(model).strip()
    if provider == "anthropic":
        model = normalize_anthropic_model_id(model)
    return _select_route(table, (provider, str(target.get("connection") or ""), model)) if model else None


def owner_prices(target: Mapping[str, Any]) -> bool:
    """Whether the owner's table may price this resolved endpoint at all: never the local lane, the subscription
    engine, a pinned catalog's route (Cloud.ru, DeepSeek, relocated or not), AI/ML API (its replies' own price only:
    no zero tariff, explicit or bare, admits its paid call at a reached limit), the public OpenRouter API (its catalog
    prices it), the exact OpenCode Go Chat route (its own ``usage.cost``), Z.ai Coding Plan or Kimi Code membership."""
    from ouroboros.kimi_code import is_kimi_code
    from ouroboros.opencode_go import is_go_chat_route
    from ouroboros.openrouter_attribution import is_public_openrouter_api

    provider, base_url = str(target.get("provider") or "").strip().lower(), target.get("base_url")
    if provider in PINNED_ROUTES or is_kimi_code(target):
        return False
    if provider == "openrouter":
        return not is_public_openrouter_api(base_url)
    if provider == "zai":
        return str(base_url or "").rstrip("/") != ZAI_PLAN_ENDPOINTS["coding"]
    return not is_go_chat_route(provider, base_url)


def _billed_tool(payload: Mapping[str, Any]) -> bool:
    """Whether the candidate asks a tool its provider runs and bills beside tokens: any tool that is not a host-run
    function (OpenAI Responses ``web_search``, Anthropic ``web_search_20250305``)."""
    extra = payload.get("extra_body") if isinstance(payload.get("extra_body"), Mapping) else {}
    tools = [tool for carrier in (payload, extra) if isinstance(carrier.get("tools"), list) for tool in carrier["tools"]]
    return any(isinstance(tool, Mapping) and str(tool.get("type") or "function") not in ("function", "custom")
               for tool in tools)


def attempt_fields(target: Mapping[str, Any], payload: Mapping[str, Any]) -> Dict[str, Any]:
    """The owner's tariff pinned to one physical candidate (``cost_evidence.manual_tariff``, which the attempt row and
    its reservation carry as ``manual_tariff``), read once from the settings as it is built; {} when the table does
    not price it or the candidate asks an explicit special processing mode (no flat ordinary tariff prices a
    priority, flex or fast call). A candidate whose bill tokens alone cannot carry
    keeps its pin marked ``unpriced``: a provider-run tool or add-on (native search included) or non-text input or
    output, so a reported bill still settles it and nothing estimates it as text."""
    from ouroboros.transport_custody import carries_add_on_charge, carries_nontext_modality, submitted_processing_mode

    if not owner_prices(target) or submitted_processing_mode(dict(target), dict(payload)) not in ORDINARY_MODES:
        return {}
    selected = _selected(target, _table(None, None))
    rates = _rates(selected[1]) if selected else None
    if rates is None:
        return {}
    pin: Dict[str, Any] = {"key": selected[0], **{name: rate for name, rate in zip(RATES, rates) if rate is not None}}
    if carries_add_on_charge(payload) or _billed_tool(payload):
        pin["unpriced"] = "add_on"
    elif carries_nontext_modality(payload):
        pin["unpriced"] = "nontext"
    return {"cost_evidence": {"manual_tariff": pin}}


def served_ordinary(usage: Mapping[str, Any]) -> bool:
    """Whether every processing word a reply states names an ordinary mode: its ``service_tier`` (Messages' too),
    ``speed`` and its receipt's native observation; an absent word says nothing. A word the receipt cannot map
    (Messages' ``priority``, an unexpected OpenAI tier) is no ordinary one. Tiers observed to disagree
    (``tier_reports``, the receipt's ``mixed``) name no single tariff, however ordinary each label."""
    receipt = usage.get("processing") if isinstance(usage.get("processing"), Mapping) else {}
    if tier_reports(usage) or receipt.get("observed") == "mixed":
        return False
    words = [*(receipt.get("observedNative") or ()), usage.get("service_tier"), usage.get("speed")]
    return all(word is None or word in SERVED_ORDINARY for word in words)


def tier_reports(usage: Mapping[str, Any]) -> Tuple[str, ...]:
    """The disagreeing tiers ``stream_tier`` observed on one send. Only the host's own tuple counts: parsed
    provider JSON never makes one, so a same-named provider extension neither forges a conflict nor breaks a reader."""
    reports = usage.get("service_tier_reports")
    return tuple(word for word in reports if isinstance(word, str) and word) if isinstance(reports, tuple) else ()


def stream_tier(target: Dict[str, Any], stream: Any, stated: Tuple[str, ...] = ()) -> Dict[str, Any]:
    """``target`` (a failed or finished send's usage) with the tier its stream reported (``stream``: that usage or the
    envelope; ``stated``: what its frames said, ``StreamTiers``). One tier between them is the row's; tiers that disagree stay
    observations (``tier_reports``; the receipt reads them as ``mixed``) and none is the row's, so neither reads as
    served or as ordinary."""
    stream = stream if isinstance(stream, Mapping) else {}
    reported = [word for source in (target, stream) for word in (*tier_reports(source), source.get("service_tier"))]
    words = tuple(dict.fromkeys(word for word in (*reported, *stated) if isinstance(word, str) and word))
    if len(words) > 1:
        target.update(service_tier=None, service_tier_reports=words)
    elif words:
        target["service_tier"] = words[0]
    return target


class StreamTiers:
    """Tier evidence on the host's ChatUsageReceipt. A failed send uses all of it, whether its stream raised or
    returned an error finish (``_usage_response.failed_chat_completion``). A completed reply needs it only under a
    priced pin (``pinned``; an ``unpriced`` one is none): conflicting modes rule out the flat rate. Otherwise the
    last top-level service_tier is authoritative, including an explicit null. A tier on a frame with usage or money
    (including error.usage, and AI/ML API's own ``meta.usage`` on that route) stays with that bill; a later null
    withdraws only earlier statements from frames carrying neither."""

    def __init__(self, provider: str = "") -> None:
        self._billed: Dict[str, None] = {}  # both are ordered sets
        self._bare: Dict[str, None] = {}
        self.every_frame = False  # set by _account_response before either reader sees the completed reply
        self.provider = provider

    def observe(self, frame: Mapping[str, Any]) -> None:
        error = frame.get("error") if isinstance(frame.get("error"), Mapping) else {}
        usages = (frame.get("usage"), error.get("usage"))
        words = [frame.get("service_tier"), error.get("service_tier"),
                 *(usage.get("service_tier") for usage in usages if isinstance(usage, Mapping))]
        if frame.get("service_tier") is None and "service_tier" in frame:
            self._bare.clear()
        words = [word for word in words if isinstance(word, str) and word]
        if not words:
            return  # the ordinary frame says nothing about a tier
        billed = (any(usage is not None for usage in usages) or frame.get("total_cost_usd") is not None
                  or aimlapi_reply_meta(frame, self.provider, "usage") is not None)
        (self._billed if billed else self._bare).update(dict.fromkeys(words))

    def words(self) -> Tuple[str, ...]:
        return (*self._billed, *self._bare)

    def for_reply(self) -> Tuple[str, ...]:
        """Extra observations for both settlement and the returned receipt of a completed stream."""
        return self.words() if self.every_frame else ()


def pinned(value: Any) -> Optional[ManualTariff]:
    """The tariff an attempt pinned (``attempt_fields``; a stored row's JSON text too), validated again; None when it
    has none, it is malformed or its candidate's bill is not tokens alone (``unpriced``)."""
    if isinstance(value, str):
        value = _parsed(value)
    return None if not isinstance(value, Mapping) or value.get("unpriced") else _rates(value)


def _evidence_pin(evidence: Any) -> Optional[ManualTariff]:
    return pinned(evidence.get("manual_tariff")) if isinstance(evidence, Mapping) else None


def pinned_bound(evidence: Any, prompt_tokens: int, completion_tokens: int) -> Optional[float]:
    """One call's upper bound under the tariff its candidate pinned (``cost_evidence``), None without one: every prompt
    token at the dearest input class it prices (a route may serve a prompt as cache reads or writes with no hint
    before it is sent), output at its own; None, an unknown bound, while that class's rate is unknown or the amount is
    not a finite number."""
    if (pin := _evidence_pin(evidence)) is None or (pin[2] is None and prompt_tokens > 0):
        return None  # an unknown write rate leaves a prompt's dearest class unknown
    bound = (max(0, prompt_tokens) * max(rate for rate in pin[:3] if rate is not None)
             + max(0, completion_tokens) * pin[3]) / 1_000_000
    return bound if math.isfinite(bound) else None


def pinned_zero(evidence: Any) -> Optional[bool]:
    """Whether the tariff a candidate pinned (``cost_evidence``) bills its call $0 in every class a call may incur:
    False once any rate is positive, None without a usable pin or while a rate (an absent write rate) is unknown."""
    if (pin := _evidence_pin(evidence)) is None or any(rate is not None and rate > 0 for rate in pin):
        return None if pin is None else False
    return None if None in pin else True


def route_price_source(kind: str, route: str, settings: Optional[Mapping[str, Any]] = None, *, search: bool = False,
                       read_setting: Optional[Callable[..., Any]] = None) -> str:
    """How a route ``pricing.price_source`` leaves here is priced: ``catalog`` (OpenRouter's), ``manual`` (the
    owner's tariff prices the endpoint ``route`` resolves to, selected as its calls pin it) or ``unknown``. A search
    leg is answered by its provider's catalog alone, never by the owner's token table."""
    table = None if search else _table(settings, read_setting)
    if isinstance(table, Mapping) and table:
        from ouroboros.llm_routing import resolve_target

        full = route if _names_route(route) or (not kind and "::" in route) else f"{kind}::{route}"
        try:
            target = resolve_target(full, dict(settings)) if settings is not None else resolve_target(full)
        except Exception:
            target = None
        selected = _selected(target, table) if target is not None and owner_prices(target) else None
        if selected is not None and _rates(selected[1]) is not None:
            return "manual"
    return "catalog" if kind == "openrouter" else "unknown"
