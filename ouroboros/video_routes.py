"""Exact connected routes and public capability evidence for text-to-video generation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

from ouroboros.config import get_runtime_mode
from ouroboros.consciousness_authority import effective_runtime_mode
from ouroboros.deadline_utils import deadline_clamped_timeout_sec
from ouroboros.gateways import video_api
from ouroboros.llm_attempt import ConnectionUnavailable
from ouroboros.llm_route_options import _resolve_or_provider, current_work_route_binding, unusable_owner_rule
from ouroboros.llm_routing import resolve_target, target_connection_identity
from ouroboros.openrouter_routing import compose_openrouter_routing, merge_owner_words_layers
from ouroboros.pricing import PartialEndpointCatalog, read_openrouter_endpoint_catalog
from ouroboros.provider_connections import configured_connections
from ouroboros.provider_models import BUILTIN_CONNECTION, RouteParts, connection_id, parse_model_route
from ouroboros.route_choice import live_route_scope
from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency
from ouroboros.serving_preferences import resolve_standing_layers, work_route_state

_BACKENDS = {"openrouter": "openrouter", "openai-compatible": "gemini"}
# Selectors go into a JSON model field, never a network address. Keep exact IDs, including unknown ones.
_SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)*(?::[A-Za-z0-9][A-Za-z0-9._-]*)?")
_SKU = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,95}")
_DECIMAL = re.compile(r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]{1,3})?")
_CATALOG_TIMEOUT_SEC = 10
_GEMINI_MODEL = "gemini-omni-1.2-flash"
_GEMINI_DOC = "https://aistudio.google.com/docs/omni"
_GEMINI_PRICING = "https://aistudio.google.com/docs/pricing"
_GEMINI_RETENTION = (
    "The generation request stores the interaction at Google for recovery. Google documents a configurable "
    "paid-account default of 55 days for stored interactions; video availability can end earlier."
)
_OPENROUTER_RETENTION = (
    "OpenRouter temporarily stores generated media for retrieval. Availability depends on the job and provider; "
    "a deny-data-collection preference is not a zero-retention setting."
)
_LIMITATIONS = (
    "Results apply to text-to-video. Model evidence does not check account access, tier, quota or the provider "
    "actually selected. Prices are catalog hints, not quotes, bounds or charges. An explicit unlisted model "
    "can be asked on a connected supported transport; the provider validates it."
)


@dataclass(frozen=True)
class VideoRoute:
    model: str  # source- and connection-qualified host route name
    wire_model: str
    backend: str
    target: dict = field(repr=False)
    recipient: str = field(repr=False)
    policy: dict = field(default_factory=dict, repr=False)

    @property
    def identity(self) -> tuple[str, str, str, str]:
        return target_connection_identity(self.target)

    @property
    def payer(self) -> tuple[str, str, str, str]:
        """Capture the dispatch account stamp for the ledger, when available.

        Recovery compares the first three coordinates and the separate credential witness.
        A settings writer can mint a different stamp for the same effective payer.
        """
        return (*self.identity[:3], str(self.target.get("dispatch_account") or ""))


def _selector(model: str) -> tuple[RouteParts, str]:
    if not isinstance(model, str):
        raise ValueError("A video model must be a source-qualified string.")
    parts = parse_model_route(model, use_local=False)
    source = connection_id(parts.kind, parts.connection)
    heads = (source,) if parts.connection else (source, f"{source}@{BUILTIN_CONNECTION}")
    head, separator, _ = model.partition("::")
    if (not separator or not parts.valid or head not in heads
            or model != model.strip() or len(parts.model) > 256 or not _SLUG.fullmatch(parts.model)):
        raise ValueError("Use a source-qualified video model, for example openrouter::provider/model or "
                         "openai-compatible@name::model. Use list_video_models() to see connected options.")
    return parts, f"{source}::{parts.model}"


def _openrouter_owner_policy(model: str, target: dict, drive_root, *, ctx=None) -> dict:
    """Compose the exact route's preferences, without Chat pins, fit checks or retry degradation."""
    from ouroboros.llm_pricing import openrouter_pool_sort

    if openrouter_pool_sort(model):
        raise video_api.VideoAPIError("VIDEO_POLICY_UNSUPPORTED", "Video generation cannot honor this sort suffix.")
    if unusable := unusable_owner_rule(target.get("provider_routing")):
        raise video_api.VideoAPIError("VIDEO_POLICY_UNSUPPORTED", unusable)
    floor = _resolve_or_provider(target.get("provider_routing"))
    if ctx is None:
        work, author, mode = current_work_route_binding(model)
        mode = mode or get_runtime_mode()
    else:
        choice = work_route_state(ctx).choice(model)
        work, author = (choice.options, choice.by) if choice else (None, "mind")
        mode = effective_runtime_mode(get_runtime_mode(), getattr(ctx, "task_metadata", None))
    # A Chat refusal does not show that a video POST must shed a preference on this connection.
    owner, standing = resolve_standing_layers(model, drive_root=drive_root)
    if work is not None and author == "owner_words":
        owner, work = merge_owner_words_layers(owner, work), {}
    mind = standing if work is None else work
    # Cached chat endpoint names can relate selectors but cannot admit a video pool.
    names_needed = sum(bool(layer and layer.get("only")) for layer in (floor, owner, mind)) > 1
    cached, _ = read_openrouter_endpoint_catalog(model, allow_live_fetch=False) if names_needed else ({}, "")
    composed = compose_openrouter_routing(
        model=model, owner_floor=floor, owner_words_options=owner, standing_options=standing, work_options=work,
        cyber_pro=mode_has_unrestricted_agency(mode),
        names=cached.rows if isinstance(cached, PartialEndpointCatalog) else cached,
    )
    return video_api.openrouter_video_policy(composed.provider)


def _connection(parts: RouteParts, model: str) -> tuple[str, dict, str]:
    """An enabled, credentialed first-party video API; resolve_target does no network I/O."""
    backend = _BACKENDS.get(parts.kind)
    if backend is None:
        raise ConnectionUnavailable(connection_id(parts.kind, parts.connection), "video_transport_unsupported")
    target = resolve_target(model, require_configured=True)
    base = video_api.video_endpoint(backend, target.get("base_url"))
    if not base:
        raise ConnectionUnavailable(connection_id(parts.kind, parts.connection), "video_endpoint_unsupported")
    if not isinstance(key := target.get("api_key"), str) or not key.strip():
        raise ConnectionUnavailable(connection_id(parts.kind, parts.connection), "missing_credential")
    if (str(target.get("connection_document", "")).startswith("unproven:")
            or target.get("resolved_model") != parts.model):
        raise ConnectionUnavailable(connection_id(parts.kind, parts.connection), "changed")
    return backend, {**target, "video_backend": backend}, base


def resolve_video_route(model: str, drive_root, *, ctx=None, for_recovery: bool = False) -> VideoRoute | None:
    """Resolve one explicit route without catalog lookup, account probe or fallback.

    Recovery only reads a prior job; the caller must match its exact retained payer and recipient.
    Today's new-generation provider constraints do not select an upstream for a job already submitted.
    """
    from ouroboros.context_window import bound_target_scope

    try:
        parts, model = _selector(model)
        with live_route_scope():
            backend, target, _ = _connection(parts, model)
            policy = (_openrouter_owner_policy(model, target, drive_root, ctx=ctx)
                      if backend == "openrouter" and not for_recovery else {})
            # Reuse the credential-bound route scope. Document/revision and chat provider preferences
            # do not change the effective credential; key rotations do, including for env-only installs.
            if recipient := bound_target_scope(target, model):
                return VideoRoute(model, parts.model, backend, target, recipient, policy)
    except (ConnectionUnavailable, video_api.VideoAPIError, ValueError):
        return None
    return None


def _option_list(raw, accepts):
    """A whole typed descriptor, or unknown; never infer from a partially usable list."""
    return list(dict.fromkeys(raw)) if isinstance(raw, list) and all(map(accepts, raw)) else None


def _audio_toggle(item: dict) -> bool | None:
    outputs = item.get("output_modalities")
    if not isinstance(outputs, list) or not outputs or any(not isinstance(row, dict) for row in outputs):
        return None
    descriptors = [row.get("supported_parameters") for row in outputs]
    if any(isinstance(params, dict) and isinstance(schema := params.get("generate_audio"), dict)
           and schema.get("type") == "boolean" for params in descriptors):
        return True
    return False if all(isinstance(params, dict) and ("generate_audio" not in params
                        or params["generate_audio"] is False) for params in descriptors) else None


def _openrouter_catalog_item(item: dict) -> dict:
    modalities = _option_list(item.get("required_input_modalities"), lambda value: value in (
        "text", "image", "audio", "video", "file"))
    tasks = _option_list(item.get("supported_tasks"), lambda value: value in ("generate", "edit", "extend", "upscale"))
    if (modalities is not None and set(modalities) - {"text"}) or (tasks and "generate" not in tasks):
        generation = False
    else:
        generation = True if modalities is not None else None
    audio_default = item.get("generate_audio")
    durations = _option_list(item.get("supported_durations"), lambda value: type(value) is int and (
        value == -1 or 0 < value < 2**53))
    params = {
        "duration_seconds": [seconds for seconds in durations if seconds > 0] if durations is not None else None,
        "resolutions": _option_list(item.get("supported_resolutions"), lambda value: isinstance(value, str)
                                    and bool(re.fullmatch(r"[1-9][0-9]{0,4}[pPkK]", value))),
        "aspect_ratios": _option_list(item.get("supported_aspect_ratios"), lambda value: isinstance(value, str)
                                      and bool(re.fullmatch(r"[1-9][0-9]{0,3}:[1-9][0-9]{0,3}", value))),
        "generate_audio_default": audio_default if type(audio_default) is bool else None,
        "generate_audio_toggle": _audio_toggle(item),
    }
    raw = item.get("pricing_skus")
    skus = {sku: amount for sku, amount in raw.items() if isinstance(sku, str) and _SKU.fullmatch(sku)
            and isinstance(amount, str) and len(amount) <= 40 and _DECIMAL.fullmatch(amount)} if isinstance(raw, dict) else {}
    pricing = {"kind": "catalog_skus", "skus": skus, "currency": "USD",
               "cents_keys": [key for key in skus if "cents" in key.lower()]} if skus else None
    return {"generation": generation, "parameters": params, "pricing": pricing}


def _read_openrouter_catalog(ctx, base: str) -> tuple[dict, dict]:
    from ouroboros.owner_pause import admit_tool_dispatch

    url = f"{base}/videos/models"
    # `base` was supplied by video_endpoint, not a model or a provider response. Send neither key nor account headers.
    admit_tool_dispatch(ctx)
    data = video_api.request_json("GET", url, {}, timeout_sec=deadline_clamped_timeout_sec(ctx, _CATALOG_TIMEOUT_SEC))
    if not isinstance(rows := data.get("data"), list):
        raise video_api.VideoAPIError("VIDEO_CATALOG_UNAVAILABLE", "Invalid public video catalog.")
    evidence = {"kind": "public_catalog", "source": url, "observed_at": datetime.now(timezone.utc).isoformat()}
    items = {}
    for row in rows:
        name = row.get("id") if isinstance(row, dict) else None
        if isinstance(name, str) and len(name) <= 256 and _SLUG.fullmatch(name):
            projected = _openrouter_catalog_item(row)
            items[name] = None if name in items and items[name] != projected else projected
    return items, evidence


def _connected_targets(requested: str, parts: RouteParts | None) -> tuple[list, list]:
    targets, errors = [], []
    candidates = [(parts.kind, parts.connection)] if parts is not None else configured_connections()
    for kind, name in candidates:
        if parts is None and kind not in _BACKENDS:
            continue
        source = connection_id(kind, name)
        probe = parts if parts is not None else RouteParts(kind, name, _GEMINI_MODEL if kind == "openai-compatible"
                                                           else "catalog")
        try:
            backend, target, base = _connection(probe, f"{source}::{probe.model}")
        except ConnectionUnavailable as exc:
            # In an unfiltered listing ordinary compatible connections elsewhere need no video diagnostics.
            if requested or kind == "openrouter":
                errors.append({"source": source, "code": "VIDEO_ROUTE_UNAVAILABLE", "reason": exc.reason})
            continue
        except ValueError:
            errors.append({"source": source, "code": "VIDEO_ROUTE_UNAVAILABLE", "reason": "invalid_connection"})
            continue
        targets.append((source, backend, target, base))
    return targets, errors


def _model_row(model: str, backend: str | None, capability: dict | None, *, evidence=None, reason=None) -> dict:
    capability = capability or {"generation": None, "parameters": None, "pricing": None}
    return {"model": model, "provider": backend, **capability,
            "availability": "unavailable" if reason else "unverified",
            **({"reason": reason} if reason else {}),
            "actual_cost_usd": None, "evidence": evidence,
            "retention": {"openrouter": _OPENROUTER_RETENTION, "gemini": _GEMINI_RETENTION}.get(backend)}


def _google_model(name: str) -> dict | None:
    if name != _GEMINI_MODEL:
        return None  # Docs prove this model only. The selector does not enforce the documented list.
    return {"generation": True,
            "parameters": {"duration_seconds": list(range(3, 16)), "resolutions": ["360p", "720p", "1080p", "4k"],
                           "aspect_ratios": ["16:9", "9:16"], "generate_audio_default": True,
                           "generate_audio_toggle": False},
            "pricing": {"kind": "published_token_tariff", "source": _GEMINI_PRICING, "actual_amount": None}}


def discover_video_models(ctx, model: str = "") -> dict:
    """Return connected text-to-video evidence; only public OpenRouter catalog reads can leave the host."""
    parts, requested = (None, "") if model == "" else _selector(model)
    offers, catalogs = [], {}
    with live_route_scope():
        targets, errors = _connected_targets(requested, parts)
        drive_root = getattr(ctx, "budget_drive_root", None) or ctx.drive_root
        for source, backend, target, base in targets:
            if backend == "openrouter":
                if base not in catalogs:
                    try:
                        catalogs[base] = _read_openrouter_catalog(ctx, base)
                    except video_api.VideoAPIError as exc:
                        catalogs[base] = ({}, {"kind": "catalog_unavailable", "source": f"{base}/videos/models",
                                               "http_status": exc.status_code})
                items, evidence = catalogs[base]
                if evidence["kind"] == "catalog_unavailable":
                    errors.append({"source": source, "code": "VIDEO_CATALOG_UNAVAILABLE", "evidence": evidence})
            else:
                items = {_GEMINI_MODEL: _google_model(_GEMINI_MODEL)}
                evidence = {"kind": "documentation", "source": _GEMINI_DOC, "checked_on": "2026-12-20"}
            names = [parts.model] if parts is not None else (name for name, item in items.items()
                                                            if item and item["generation"] is True)
            for name in names:
                qualified, item = f"{source}::{name}", items.get(name)
                reason = "text_to_video_not_advertised" if item and item["generation"] is False else None
                if backend == "openrouter":
                    try:
                        _openrouter_owner_policy(qualified, target, drive_root, ctx=ctx)
                    except (video_api.VideoAPIError, ValueError):
                        reason = "provider_policy_unsupported"
                offers.append(_model_row(qualified, backend, item, evidence=evidence, reason=reason))
    if requested and not offers:
        offers.append(_model_row(requested, _BACKENDS.get(parts.kind), None, reason=errors[0]["reason"]))
    return {"models": offers,
            "errors": errors, "max_collection_bytes": video_api.MAX_VIDEO_BYTES,
            "limitations": _LIMITATIONS + " Direct Gemini generates in the foreground and can time out before "
            "returning a recoverable job ID. Collection is limited to "
            f"{video_api.MAX_VIDEO_BYTES / (1024 * 1024):g} MiB."}
