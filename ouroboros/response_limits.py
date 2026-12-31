"""Independent, exact-route maximum-response evidence and allowance clamping.

Shares capability_evidence's store and owner-ack boundary, not window timestamps.
Metadata adapters publish only fields meaning a maximum; no error-number learning.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

_UNREAD = object()


@dataclass(frozen=True)
class ResponseLimit:
    max_output_tokens: int = 0
    status: str = "unprobeable"
    source: str = "none"
    observed_at: str = ""
    stale: bool = False
    route_fp: str = ""

    def ceiling(self, requested: int) -> int:
        return min(requested, self.max_output_tokens) if self.max_output_tokens > 0 and not self.stale else requested

    def route_ceiling(self, requested: int, target: dict | None = None, routing: Any = None) -> int:
        if target and target.get("provider") == "openrouter" and self.source not in {"owner_ack", "legacy_owner_ceiling"}:
            pinned = _pinned_openrouter_endpoint_limits(target, routing)
            if pinned is not None:
                return min(requested, pinned[1])
        return self.ceiling(requested)

    def main_owner_maximum(self, target: dict | None = None, routing: Any = None, *, processing_mode=None,
                           parameters=frozenset(), catalog=_UNREAD) -> int:
        """The owner's own maximum where a Main reply may ask past ``MAIN_REPLY_CEILING_TOKENS`` (#4392): stated fresh
        for this API route above that ceiling, else 0. A fresh complete OpenRouter catalog, including the ordinary
        unfiltered pool, may lower the static figure at zero input. R3 passes its existing catalog; a live
        send passes ``catalog=None`` here for the acknowledgement alone and sizes its own pool against its input."""
        from ouroboros.context_budget import MAIN_REPLY_CEILING_TOKENS, NATIVE_REPLY_PROVIDERS, reply_allowance_tokens

        provider = (target or {}).get("provider")
        if (self.source != "owner_ack" or self.max_output_tokens <= MAIN_REPLY_CEILING_TOKENS or provider in NATIVE_REPLY_PROVIDERS
                or not self.proven_output_tokens(target, routing)):
            return 0
        if catalog is not None and provider == "openrouter" and _public_openrouter_target(target):
            from ouroboros.openrouter_serving_fit import reply_offer

            endpoints = _openrouter_offer_endpoints(target, routing, processing_mode, parameters, catalog)
            if endpoints is not None:
                offer = reply_offer(endpoints, 0, self.max_output_tokens, room=lambda cap, total: reply_allowance_tokens(
                    caller_max_tokens=cap, nano=False, owner_nano=False, input_tokens=0, window_tokens=total)).fitted
                # No reply fits a known pool: keep the existing refusal path without buying the raised reserve.
                return offer if offer > 0 else MAIN_REPLY_CEILING_TOKENS
        return self.max_output_tokens

    def proven_output_tokens(self, target: dict | None = None, routing: Any = None, *, catalog=_UNREAD) -> int:
        from types import SimpleNamespace

        from ouroboros.capability_evidence import is_known

        if self.source == "owner_ack":
            ok = is_known(SimpleNamespace(status=self.status, window_tokens=self.max_output_tokens, stale=self.stale),
                          require_fresh=True)
            return self.max_output_tokens if ok else 0
        if target and target.get("provider") == "openrouter" and self.source != "legacy_owner_ceiling":
            pinned = _pinned_openrouter_endpoint_limits(target, routing, catalog=catalog)
            if pinned is not None:
                return pinned[0]
        return self.max_output_tokens if self._proven_unpinned(target, routing) else 0

    def proven(self, target: dict | None = None, routing: Any = None) -> bool:
        """A fresh maximum the route's metadata or its owner stated: the evidence a Main request needs to ask for more
        than every route was sent (``context_budget.main_reply_ceiling``). A legacy ceiling only lowers. OpenRouter's
        catalog states its top provider (``record_catalog_limits``), which OpenRouter's default routing honours; for
        pinned ``only`` routing with ``allow_fallbacks: false``, the pinned endpoints' own catalog limits prove the
        intersection."""
        if target and target.get("provider") == "openrouter" and self.source not in {"owner_ack", "legacy_owner_ceiling"}:
            if _pinned_openrouter_endpoint_limits(target, routing) is not None:
                return True
        return self._proven_unpinned(target, routing)

    def _proven_unpinned(self, target, routing) -> bool:
        from types import SimpleNamespace

        from ouroboros.capability_evidence import is_known

        # The one predicate of current, sourced evidence (``is_known``), the output maximum as its magnitude.
        if not is_known(SimpleNamespace(status=self.status, window_tokens=self.max_output_tokens, stale=self.stale),
                        require_fresh=True):
            return False
        if not target or self.status != "confirmed" or target.get("provider") != "openrouter":
            return True
        from ouroboros.llm_routing import routing_admits_any_endpoint

        routing = _target_or_provider(target, routing)
        return not routing_admits_any_endpoint({key: value for key, value in routing.items() if value not in ([], {}, "")}
                                               if isinstance(routing, dict) else routing)  # an empty list excludes nothing


def _target_or_provider(target: dict, routing: Any = None, *, drive_root: Any = None, mind: bool = False) -> Any:
    """The routing a ceiling is read for: a send's own, else the owner's route without the mind's layers, which may
    yield at the send (``openrouter_chat_routing(mind=False)``); ``mind``: the whole composition (a catalog warm-up)."""
    if routing is not None:
        return routing
    from collections.abc import Mapping
    from ouroboros.config import runtime_setting
    from ouroboros.llm_routing import _resolve_or_provider, current_work_route_options, openrouter_chat_routing

    model = str((target.get("capability_route") or {}).get("model") or target.get("model")
                or target.get("resolved_model") or "")
    work_opts = (
        target.get("work_route_options")
        if isinstance(target.get("work_route_options"), Mapping)
        else current_work_route_options(model)
    )
    has_work = bool(work_opts)
    has_setting = bool(str(runtime_setting("OUROBOROS_OR_PROVIDER", "") or "").strip())
    if "capability_route" in target and target.get("provider_routing") is None and not has_setting and not has_work:
        if not model:
            return {}
        from ouroboros.openrouter_routing import RouteOptionsError
        from ouroboros.serving_preferences import get_serving_preference

        try:
            if not get_serving_preference(model, drive_root=drive_root):
                return {}
        except RouteOptionsError:
            pass  # nobody could read what is saved: composed below, where the send itself is refused
    if target.get("provider") == "openrouter" and model:
        # A copy: this read describes no send, and a send's own ``_routing_provenance`` (its drop, the pin a retry
        # may relax) is read from its target after this runs inside that send (a helper's window probe).
        composed = openrouter_chat_routing(dict(target), [], drive_root=drive_root, mind=mind)
        if composed:
            return composed
    return _resolve_or_provider(target.get("provider_routing"))


def _public_openrouter_target(target) -> bool:
    from ouroboros.openrouter_attribution import is_public_openrouter_api

    base = (target.get("capability_route") or {}).get("dispatch_base_url") or target.get("base_url")
    return not base or is_public_openrouter_api(base)


def _openrouter_offer_endpoints(target, routing, processing_mode, parameters, catalog=_UNREAD, *, prompt_tokens=0):
    from ouroboros.openrouter_serving_fit import offer_endpoints
    from ouroboros.pricing import _POOL_MODES, _read_endpoint_catalog

    route = target.get("capability_route") or {}
    mode = str((target.get("processing_preference") if processing_mode is None else processing_mode) or "").strip().lower()
    if mode and mode not in _POOL_MODES:
        return None
    model = str(route.get("model") or target.get("model") or target.get("resolved_model") or "")
    if catalog is _UNREAD:
        catalog = _read_endpoint_catalog(model, allow_live_fetch=False)
    pool = offer_endpoints(catalog, _target_or_provider(target, routing), processing_mode=mode, model=model,
                           parameters=parameters, unproven=True, prompt_tokens=prompt_tokens)
    return None if pool is None else pool[0]


def _pinned_openrouter_endpoint_limits(target: dict, routing: Any = None, *, drive_root: Any = None,
                                       processing_mode=None, catalog=_UNREAD) -> tuple[int, int] | None:
    """``(proven_min, ceiling_max)`` across admitted OpenRouter endpoints, or ``None``.

    Grounded in Probe P-R3 (2026-12-05): OpenRouter runs ``Tier Endpoint Rows -> Filter by Context
    Length -> order / Filter by Fallback``.
    - Filter-only dicts (e.g. bare ``{"allow_fallbacks": False}`` / ``repro`` or
      ``{"require_parameters": True}``) do not narrow the endpoint pool beyond OpenRouter's
      top-provider guarantee, so they return ``None`` and keep the model's proven top-provider ceiling.
    - Hard-pinned subsets (``allow_fallbacks is False`` with explicit ``only`` or ``order``) prove
      ``(min(limits), max(limits))`` only when every admitted endpoint declares a positive limit.
    - Soft routing (``allow_fallbacks`` not ``False``) lets OpenRouter skip under-sized endpoints
      before ranking, so known positive limits prove ``(max(known), max(known))``.
    """
    from ouroboros.llm_routing import routing_admits_any_endpoint
    from ouroboros.model_slots import resolve_processing_preference
    from ouroboros.openrouter_routing import admitted_endpoints
    from ouroboros.pricing import _read_endpoint_catalog

    if not _public_openrouter_target(target):
        return None
    effective = _target_or_provider(target, routing, drive_root=drive_root)
    if not isinstance(effective, dict):
        return None
    cleaned = {k: v for k, v in effective.items() if v not in ([], {}, "", None)}
    if not routing_admits_any_endpoint(cleaned):
        return None
    hard_order = cleaned.get("allow_fallbacks") is False and cleaned.get("order")
    proc_mode = processing_mode
    if proc_mode is None:
        proc_mode = target["processing_preference"] if "processing_preference" in target else resolve_processing_preference()
    proc_mode = str(proc_mode or "").strip().lower()
    model = str((target.get("capability_route") or {}).get("model") or target.get("model")
                or target.get("resolved_model") or "")
    if catalog is _UNREAD:
        catalog = _read_endpoint_catalog(model, allow_live_fetch=False) if model else {}
    matched = admitted_endpoints(catalog, cleaned, processing_mode=proc_mode, model=model)
    if not matched:
        return None
    limits = [positive_limit(getattr(row, "source", {}).get("max_completion_tokens")) for row in matched.values()]
    if hard_order or (cleaned.get("allow_fallbacks") is False and cleaned.get("only")):
        if not limits or not all(limits):
            return None
        return min(limits), max(limits)
    known = [x for x in limits if x > 0]
    if not known:
        return None
    top = max(known)
    return top, top


# These providers derive the endpoint from dispatch, not a preview's URL: a fixed one (DeepSeek's, AI/ML API's) is the
# same with or without its key. Only OpenRouter can dispatch its built-in and named routes to different endpoints.
SINGLE_ENDPOINT_PROVIDERS = frozenset({"openai", "anthropic", "deepseek", "aimlapi", "openrouter", "claudexor"})
# The source suffix of a record a failed metadata read wrote: no statement (``capability_evidence._later_statement``).
FAILED_READ = "metadata read failed"


def positive_limit(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _response_fingerprint(*, provider, model, base_url="", options=None):
    from ouroboros.capability_evidence import route_fingerprint

    if provider == "local":
        # llama.cpp's wire name is always local-model; bind the artifact and loopback endpoint
        # the live server was launched with (saved settings stay pending until Stop/Start),
        # and the saved ones only while no server runs, never the unused remote slot label.
        # One key for both (``local_artifact_key``), so a maximum set while stopped survives Start.
        from ouroboros.local_model import get_manager, local_artifact_key
        serving = getattr(get_manager(), "serving_artifact", dict)()
        if serving:
            model, port = local_artifact_key(model_path=serving["model_path"]), serving["port"]
        else:
            from ouroboros.config import runtime_settings
            settings = runtime_settings()
            model = local_artifact_key(settings.get("LOCAL_MODEL_SOURCE"), settings.get("LOCAL_MODEL_FILENAME"))
            port = settings.get("LOCAL_MODEL_PORT") or 8766
        base_url = f"http://127.0.0.1:{int(port)}/v1"
    if provider == "openrouter":
        from ouroboros.openrouter_attribution import is_public_openrouter_api

        if is_public_openrouter_api(base_url):
            base_url = ""  # Preserve existing public catalog and acknowledgement identities.
    elif provider in SINGLE_ENDPOINT_PROVIDERS:
        base_url = ""  # Never reaches a send; Claudexor's account options bind its route.
    # Route spellings (``kind[@name]::`` selection, ``kind/`` usage label) identify the same
    # endpoint/model: a connection's key changes no maximum, its endpoint stays in base_url.
    # Never fold a vendor/model OpenRouter id into a direct route.
    from ouroboros.provider_models import parse_model_route

    route = parse_model_route(model, use_local=provider == "local")
    if route.valid and route.kind == provider and provider not in {"local", "claudexor"}:
        model = route.model
    elif provider not in {"openrouter", "local", "claudexor"} and model.startswith(provider + "/"):
        model = model[len(provider) + 1:]
    if provider not in {"openrouter", "local", "claudexor"}:
        if provider == "anthropic":
            # Direct dispatch sends the canonical id (llm_routing); a dotted alias names the same model.
            from ouroboros.provider_models import normalize_anthropic_model_id
            model = normalize_anthropic_model_id(model)
        model = provider + "::" + model
    return route_fingerprint(provider=provider, model=model, base_url=base_url, options=options)


def _owner_record(acks, *, provider, model, base_url="", options=None) -> tuple:
    """``(fp, the owner's own record for this route or None, a legacy ceiling to reconfirm or 0)``.

    A legacy ceiling is the older owner number a split installation's public route and built-in gateway
    shared under the public key: it only ever lowers an allowance and is never either route's acknowledgement."""
    from ouroboros.openrouter_attribution import is_public_openrouter_api, openrouter_base_url

    fp = _response_fingerprint(provider=provider, model=model, base_url=base_url, options=options)
    ack = acks.get(fp)
    legacy = 0
    if provider == "openrouter":
        builtin_url = openrouter_base_url()
        split = not is_public_openrouter_api(builtin_url)
        if not base_url or is_public_openrouter_api(base_url):
            ack = acks.get(f"openrouter-public:{fp}", None if split else ack)
        if split and ack is None:
            # Only the public route and the dispatched built-in gateway shared the old key.
            legacy_fp = _response_fingerprint(provider=provider, model=model, options=options)
            if fp == legacy_fp or fp == _response_fingerprint(provider=provider, model=model,
                                                              base_url=builtin_url, options=options):
                legacy = positive_limit((acks.get(legacy_fp) or {}).get("max_output_tokens"))
    return fp, ack, legacy


def saved_response_ceiling(drive_root, *, provider, model, base_url="", options=None) -> dict:
    """The owner's saved maximum for this route, apart from the effective one a send uses.

    ``owner_ack`` (0 is an explicit Auto), ``legacy_owner_ceiling`` (kept until confirmed or cleared
    for this server) or ``none``; never metadata, which is not a number the owner chose."""
    from ouroboros.capability_evidence import _read

    fp, ack, legacy = _owner_record(_read(drive_root).get("response_acks", {}), provider=provider,
                                    model=model, base_url=base_url, options=options)
    if ack is not None:
        return {"max_output_tokens": positive_limit(ack.get("max_output_tokens")), "source": "owner_ack", "route_fp": fp}
    return {"max_output_tokens": legacy, "source": "legacy_owner_ceiling" if legacy else "none", "route_fp": fp}


def metadata_limit(*, provider, model, base_url="", options=None, maximum=0,
                   source="provider_metadata", observed_at="") -> ResponseLimit:
    from ouroboros.utils import utc_now_iso

    fp = _response_fingerprint(provider=provider, model=model, base_url=base_url, options=options)
    value = positive_limit(maximum)
    return ResponseLimit(value, "confirmed" if value else "unprobeable", source,
                         observed_at or utc_now_iso(), route_fp=fp)


def record_metadata_limit(drive_root, *, target=None, **observation) -> ResponseLimit:
    from ouroboros.capability_evidence import _store_evidence
    from ouroboros.kimi_code import metadata_cache_key

    record = metadata_limit(**observation)
    cache_key = metadata_cache_key(record.route_fp, target, observation["model"])
    _store_evidence(drive_root, "response_limits", cache_key, asdict(record))
    return record


def record_catalog_limits(drive_root, rows, *, provider, base_url, field, source):
    """Persist one catalog observation atomically, without one file write per model.

    Best-effort: a busy or unwritable store (``OSError``, the lock's ``TimeoutError`` included)
    skips this write and keeps its previous records, so the catalog read it observed stands."""
    from ouroboros.capability_evidence import _load, _save, _store_transaction
    from ouroboros.utils import utc_now_iso

    stamp = utc_now_iso()
    try:
        with _store_transaction(drive_root):
            data = _load(drive_root)
            records = data.setdefault("response_limits", {})
            for model, maximum in rows:
                if not model:
                    continue
                fp = _response_fingerprint(provider=provider, model=model, base_url=base_url)
                value = positive_limit(maximum)
                records[fp] = asdict(ResponseLimit(value, "confirmed" if value else "unprobeable",
                                                   source + " " + field, stamp, route_fp=fp))
            _save(drive_root, data)
    except OSError:
        import logging
        logging.getLogger(__name__).debug("catalog response limits not recorded", exc_info=True)


def record_response_ack(drive_root, *, provider, model, base_url="", options=None,
                        max_output_tokens=0, expected_route_fp=""):
    from ouroboros.capability_evidence import (_load, _save, _store_transaction,
                                              _claudexor_metadata_evidence)
    from ouroboros.utils import utc_now_iso
    from ouroboros.openrouter_attribution import is_public_openrouter_api, openrouter_base_url

    maximum = positive_limit(max_output_tokens)
    if not isinstance(max_output_tokens, int) or maximum != max_output_tokens or isinstance(max_output_tokens, bool):
        raise ValueError("Maximum response must be Auto (0) or a positive integer")
    if provider == "openrouter" and not base_url:
        base_url = openrouter_base_url()
    fp = _response_fingerprint(provider=provider, model=model, base_url=base_url, options=options)
    if expected_route_fp and fp != expected_route_fp:
        raise ValueError("Response acknowledgement route changed; refresh it")
    if provider == "claudexor":
        # The catalog read refuses a different source, profile or account identity.
        exact = all((options or {}).get(key) for key in ("source_id", "credential_profile_id", "account_fingerprint"))
        ev = _claudexor_metadata_evidence(model, base_url, None, options, evidence_root=drive_root) if exact else None
        if ev is None or ev.stale or not ev.account_fingerprint:
            raise ValueError("Refresh the exact subscription account before acknowledging its maximum")
    record = asdict(ResponseLimit(maximum, "asserted", "owner_ack", utc_now_iso(), route_fp=fp))
    with _store_transaction(drive_root):  # a busy store raises TimeoutError: never reported as saved
        data = _load(drive_root)
        acks = data.setdefault("response_acks", {})
        if provider == "openrouter" and is_public_openrouter_api(base_url):
            # Keep the old record readable after rollback. Explicit Auto is a public assertion
            # of no override, not an invitation to read that old record again.
            acks[f"openrouter-public:{fp}"] = record
        elif maximum or provider == "openrouter":
            # An explicit gateway Auto must not fall back to the old shared cap.
            acks[fp] = record
        else:
            acks.pop(fp, None)
        if not _save(drive_root, data):
            raise OSError("Could not persist response acknowledgement")
    return record


def resolve_response_limit(drive_root, *, provider, model, base_url="", options=None,
                           allow_fetch=False, api_key=None, read_failed=False, observed=None,
                           target=None, snapshot=None) -> ResponseLimit:
    """Resolve the owner's limit or metadata. An inspection snapshot never triggers discovery."""
    from ouroboros.capability_evidence import _read

    data = _read(drive_root) if snapshot is None else snapshot
    # A legacy number is still an owner ceiling, but says nothing about this endpoint's capacity.
    fp, ack, legacy_ceiling = _owner_record(data.get("response_acks", {}), provider=provider, model=model,
                                            base_url=base_url, options=options)
    if ack and ack.get("max_output_tokens"):
        return ResponseLimit(**ack)
    limit = _resolve_metadata_limit(drive_root, data, fp, provider=provider, model=model, base_url=base_url,
                                    options=options, allow_fetch=allow_fetch and snapshot is None, api_key=api_key,
                                    read_failed=read_failed, observed=observed, target=target)
    if legacy_ceiling and (limit.stale or not limit.max_output_tokens or legacy_ceiling <= limit.max_output_tokens):
        return ResponseLimit(legacy_ceiling, "reconfirmation_required", "legacy_owner_ceiling", route_fp=fp)
    return limit


def _resolve_metadata_limit(drive_root, data, fp, *, provider, model, base_url, options,
                            allow_fetch, api_key, read_failed, observed, target) -> ResponseLimit:
    from ouroboros.capability_evidence import (_read, _age_seconds,
        _CONFIRMED_TTL_SEC, _FAILED_TTL_SEC, _openai_compatible_metadata_window, _claudexor_metadata_evidence)
    from ouroboros.openrouter_attribution import is_public_openrouter_api
    from ouroboros.kimi_code import is_kimi_profile, metadata_cache_key

    if observed:
        ttl = _CONFIRMED_TTL_SEC if observed.get("max_output_tokens") else _FAILED_TTL_SEC
        return ResponseLimit(**{**observed, "stale": _age_seconds(observed.get("observed_at", "")) > ttl})
    cache_key = metadata_cache_key(fp, target, model)
    cached = data.get("response_limits", {}).get(cache_key)
    if cached:
        ttl = _CONFIRMED_TTL_SEC if cached.get("max_output_tokens") else _FAILED_TTL_SEC
        if _age_seconds(cached.get("observed_at", "")) <= ttl:
            return ResponseLimit(**cached)
    failed_refresh = data.get("response_limit_refresh_failures", {}).get(cache_key, {})
    if allow_fetch and _age_seconds(failed_refresh.get("observed_at", "")) > _FAILED_TTL_SEC:
        read = "no maximum observed for this route"
        try:
            if read_failed:  # this probe's own catalog read failed: it answers here too, never read a second time
                read = FAILED_READ
            elif is_kimi_profile(target):
                from ouroboros.server_window import read_bound_metadata_window

                read_bound_metadata_window(model, target, evidence_root=drive_root)
            elif provider in {"openai-compatible", "minimax"}:
                _openai_compatible_metadata_window(model, base_url, True, api_key, provider=provider,
                                                  evidence_root=drive_root)
            elif provider == "openrouter" and (not base_url or is_public_openrouter_api(base_url)):
                from ouroboros.llm import LLMClient
                # The process window cache answers a listed model without reading; an absent or
                # expired output record needs the catalog itself, observed now (one bounded GET),
                # unless the process's read of it just failed: that failure answers this reader too.
                LLMClient._fetch_openrouter_capabilities()
                if LLMClient.metadata_fetch_attempted_and_failed():
                    read = FAILED_READ
            elif provider == "claudexor":
                ev = _claudexor_metadata_evidence(model, base_url, None, options, evidence_root=drive_root)
                if ev.account_fingerprint:
                    bound = {**(options or {}), "source_id": ev.source_id,
                             "credential_profile_id": ev.credential_profile_id, "account_fingerprint": ev.account_fingerprint}
                    return resolve_response_limit(drive_root, provider=provider, model=model, base_url=base_url, options=bound)
            else:
                read = ""  # No metadata source for this provider: nothing was read.
        except Exception:
            read = FAILED_READ  # No inferred maximum after a failed metadata read.
        cached = _read(drive_root).get("response_limits", {}).get(cache_key)
        absent = not cached or (not cached.get("max_output_tokens")
                                and _age_seconds(cached.get("observed_at", "")) > _FAILED_TTL_SEC)
        if read and absent:
            # Like an unprobeable window: the observed absence holds for the failed-evidence TTL,
            # so a route its catalog omits never re-reads that catalog per call. An absence never
            # erases a prior maximum; that one stays and reads stale.
            return record_metadata_limit(drive_root, provider=provider, model=model, base_url=base_url,
                                         options=options, source=f"{provider} metadata: {read}", target=target)
        if read and cached and _age_seconds(cached.get("observed_at", "")) > _CONFIRMED_TTL_SEC:
            # A failed refresh (including a catalog omitting this route) must cool down
            # without renewing or erasing the prior maximum's independent observation.
            from ouroboros.capability_evidence import _store_evidence
            from ouroboros.utils import utc_now_iso
            _store_evidence(drive_root, "response_limit_refresh_failures", cache_key, {"observed_at": utc_now_iso()})
    if cached:
        ttl = _CONFIRMED_TTL_SEC if cached.get("max_output_tokens") else _FAILED_TTL_SEC
        return ResponseLimit(**{**cached, "stale": _age_seconds(cached.get("observed_at", "")) > ttl})
    return ResponseLimit(route_fp=fp)


def response_limit_for_target(target: dict) -> ResponseLimit:
    from ouroboros.capability_evidence import canonical_evidence_root

    identity = target.get("capability_route") or {}
    return resolve_response_limit(canonical_evidence_root(), provider=identity.get("provider", target.get("provider", "")),
        model=identity.get("model") or target.get("requested_model") or target.get("usage_model") or target.get("model") or target.get("resolved_model", ""),
        base_url=identity.get("dispatch_base_url", target.get("base_url", "")), options=target.get("capability_options"),
        target=target)


def dispatch_target(model: str, settings: Any = None) -> dict:
    """The provider target dispatch resolves for ``model``; resolving it builds no model client."""
    from ouroboros.llm_routing import resolve_target

    return resolve_target(model, settings)


def bind_context_route(route: dict, settings: dict, *, target: dict | None = None) -> None:
    """Use Main's executable target, resolving it only if the caller did not already bind it."""
    from ouroboros.context_window import route_observation_scope
    from ouroboros.llm_attempt import ConnectionUnavailable

    try:
        if target is None and not route["use_local"]:
            target = dispatch_target(route["model"], settings)
    except ConnectionUnavailable:
        target = None  # no executable route; retain its unknown observation scope
    route["_resolved_target"] = target
    if target is not None:
        route["base_url"] = target["capability_route"]["base_url"]
    route["window_observation_fp"] = route_observation_scope(route, settings, target=target)


def probe_context_route(drive_root, route: dict, *, task: dict, **options):
    """Read Main's window and response ceiling on the target captured for this plan."""
    from ouroboros.capability_evidence import probe
    from ouroboros.model_wait import current_model_wait
    from ouroboros.route_choice import primary_wait_holds
    from ouroboros.server_window import private_host

    target = route.get("_resolved_target")
    refresh_server = bool(task.get("route_start_read")) and (
        route["use_local"] or route["provider"] == "openai-compatible" and private_host(route["base_url"]))
    return probe(drive_root, **{key: route[key] for key in ("provider", "model", "base_url", "use_local")},
        options=route["options"] or None, target=target,
        for_dispatch=not primary_wait_holds(getattr(current_model_wait(), "tool_context", None), route.get("model_role", "")),
        force=refresh_server or bool(task.get("route_read_again")),  # the horizon guard's repeat of its own failed early read
        **({"api_key": target.get("api_key", "")} if target is not None else {}), **options)


def apply_context_role_window(evidence, route: dict, settings: dict):
    """Apply Main fitting's role/route override after the server's own read and any acknowledgement."""
    target = route.get("_resolved_target") or {}
    window = route.get("bound_role_window") if target.get("requested_load_window") is not None else None
    return resolve_role_window(evidence, model=route["model"], role=route["model_role"], settings=settings,
                               use_local=bool(route.get("use_local")), window=window, account_pin=route.get("account_pin"))[0]


# What a request to Claude Code is prepared within while nothing states its window: no owner's size, no catalog number, no
# refusal's. Claude Code documents the line's default: "Fable models, Sonnet 5 and later, Haiku 5.5, and Opus 4.7 and later
# run with the 1M window by default, with no [1m] suffix needed" (https://code.claude.com/docs/en/model-config#extended-context,
# read 25 Dec 2026), and the provider names no larger one ("up to 1M tokens, depending on the model",
# https://platform.claude.com/docs/en/build-with-claude/context-windows). This is a preparation bound, never the
# login's capacity. Before a refusal it stops nothing; after one it holds back what is far above it for the rest of the
# round (``context_anchor.refused_limit``). It is reported separately and gives way to any stated size. Some logins have
# 200K: a typed size refusal then costs a smaller attempt. Recheck when the documented maximum changes.
CLAUDE_CODE_MAXIMUM = 1_000_000


def preparation_limit(model, use_local=None) -> int:
    """The bound of a start on ``model`` while its route states no window; 0 where no maximum is on record."""
    return CLAUDE_CODE_MAXIMUM if claude_code_route(model, use_local) else 0


def claude_code_route(model, use_local=None) -> bool:
    """Whether Claude Code answers ``model``, on any engine: a source that states no window before its first reply."""
    from ouroboros.claudexor_model_source import SOURCE_ID
    from ouroboros.provider_models import parse_model_route

    route = parse_model_route(model, use_local=use_local)
    return route.valid and route.kind == "claudexor" and route.model.partition("=")[0].strip() == SOURCE_ID


def _mains_window_for_lead(model, *, use_local, settings) -> int:
    """Main's saved size for a model chosen apart from Main that is Main's own Claude Code route (engine and requested
    model), Main on Auto; else 0. A blank Main cannot identify the same selector."""
    from ouroboros.model_slots import (MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY, _configured_option_route,
                                      _same_physical_route, model_role_option)

    if (not claude_code_route(model, use_local) or not _configured_option_route("main", settings)[0]
            or not _same_physical_route("main", model, use_local, settings)):
        return 0
    mains = dict(settings=settings, model=model, use_local=use_local)
    return 0 if model_role_option(MODEL_ACCOUNTS_KEY, "main", **mains) else int(
        model_role_option(MODEL_CONTEXT_WINDOWS_KEY, "main", **mains) or 0)


def role_window_declaration(model, role, *, use_local, settings):
    """The saved size, its authoring role and that role's pin, before any account evidence."""
    from ouroboros.model_slots import (MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY,
                                      model_role_option, model_role_option_with_owner)
    from ouroboros.route_choice import LEAD_ROLE

    window, owner = model_role_option_with_owner(MODEL_CONTEXT_WINDOWS_KEY, role, settings=settings,
                                                 model=model, use_local=use_local)
    if role == LEAD_ROLE and (mains := _mains_window_for_lead(model, use_local=use_local, settings=settings)):
        return mains, "main", ""  # its size alone, both on Auto: no account, tier or policy of Main's comes with it
    pin = model_role_option(MODEL_ACCOUNTS_KEY, owner, settings=settings, model=model, use_local=use_local) if (
        window and owner != role) else ""
    return int(window or 0), owner, pin


def resolve_role_window(evidence, *, model, role, use_local, settings=None,
                        window=None, window_from="", window_account="", account_pin=None):
    """A role's own number wins. For inheritance, compare the declaring role's pin with the recipient's exact
    evidence, using an acknowledgement before catalog capacity. A pinned recipient also bounds inheritance from
    Auto; two Auto roles do not establish different accounts from one read. No sizing choice pins a send.
    """
    from ouroboros import capability_evidence as ce
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, ROLE_FOLLOWS, model_role_option
    from ouroboros.route_choice import LEAD_ROLE

    if window is None:
        window, owner, window_account = role_window_declaration(model, role, use_local=use_local, settings=settings)
    else:
        parent = ROLE_FOLLOWS.get(role)
        if window_from and window_from not in (parent, ROLE_FOLLOWS.get(parent)):
            raise ValueError("Unknown source role for the inherited window")
        owner = window_from or role
        window = int(window or 0)
    if not window or owner == role:
        return ce.with_role_window(evidence, window), None
    if role == LEAD_ROLE and (account_pin or (ce.is_known(evidence, require_fresh=True)
                                              and evidence.window_tokens < window)):
        return evidence, None  # Main's size is no fact of an account this work chose; a smaller stated window stands

    limited = False
    if (evidence.provider == "claudexor" and evidence.account_fingerprint and evidence.source_id
            and (profile := evidence.credential_profile_id) and evidence.window_kind == "total"
            and ce.is_known(evidence, require_fresh=True) and evidence.window_tokens < window):
        if account_pin is None and not window_account:
            account_pin = model_role_option(MODEL_ACCOUNTS_KEY, role, settings=settings, model=model, use_local=use_local)
        limited = window_account != profile if window_account else account_pin == profile
    sized = evidence if limited else ce.with_role_window(evidence, window)
    if not limited:
        sized.detail = f"Window inherited from {owner}"
    return sized, {"role": owner, "tokens": window, "limited_by_account": limited}


def _dispatch_route(route: dict, *, target: dict | None = None) -> tuple:
    """Provider, endpoint and key of the send a window route plans for.

    A configured endpoint is the one its send uses; an unset one (a legacy or default
    endpoint) and a single-endpoint provider take the endpoint dispatch resolves.
    """
    from ouroboros.llm_attempt import ConnectionUnavailable

    provider, base_url, key = route["provider"], str(route.get("base_url") or ""), route.get("api_key")
    if provider == "local" or route.get("use_local"):
        return "local", "", key
    if target is not None:
        identity = target.get("capability_route") or {}
        return (identity.get("provider", target.get("provider", provider)),
                identity.get("dispatch_base_url", target.get("base_url", "")), target.get("api_key"))
    try:
        target = dispatch_target(route["model"])
    except (ValueError, ConnectionUnavailable):
        target = {}  # A malformed identity or a refused connection reaches no send; the route keeps its own facts.
    if not base_url or provider in SINGLE_ENDPOINT_PROVIDERS - {"openrouter"}:
        base_url = str(target.get("base_url") or "")
    return provider, base_url, key if key is not None else target.get("api_key")


def probe_response_limit(drive_root, evidence, route: dict, *, read_failed: bool = False,
                         read: dict | None = None, target: dict | None = None, snapshot=None) -> ResponseLimit:
    """The output fact beside a window probe, bound to the endpoint its send reaches: that probe's own catalog read
    answers it (``read``), or is named as failed (``read_failed``), instead of a second read."""
    from ouroboros.utils import utc_now_iso

    provider, base_url, api_key = _dispatch_route(route, target=target)
    options = dict(route.get("options") or {})
    if provider == "claudexor" and evidence.account_fingerprint:
        options.update(source_id=evidence.source_id, credential_profile_id=evidence.credential_profile_id,
                       account_fingerprint=evidence.account_fingerprint)
    allow_fetch = snapshot is None and route.get("allow_fetch", True)
    eff_target = target or {"provider": provider, "model": route["model"], "base_url": base_url}
    if provider == "openrouter" and allow_fetch:
        from ouroboros.llm_routing import routing_admits_any_endpoint
        from ouroboros.openrouter_attribution import is_public_openrouter_api

        eff_base = str((eff_target.get("capability_route") or {}).get("dispatch_base_url") or base_url or "")
        eff_or = _target_or_provider(eff_target, drive_root=drive_root, mind=True)  # a send's check reads this catalog
        if (not eff_base or is_public_openrouter_api(eff_base)) and isinstance(eff_or, dict) and routing_admits_any_endpoint(eff_or):
            from ouroboros.pricing import _read_endpoint_catalog

            _read_endpoint_catalog(route["model"], allow_live_fetch=True)
    res = resolve_response_limit(drive_root, provider=provider, model=route["model"], base_url=base_url,
        options=options or None, allow_fetch=allow_fetch, api_key=api_key, read_failed=read_failed,
        observed=read or None, target=target, snapshot=snapshot)
    if provider == "openrouter" and res.source not in {"owner_ack", "legacy_owner_ceiling"}:
        pinned = _pinned_openrouter_endpoint_limits(eff_target, drive_root=drive_root)
        if pinned is not None:
            res = replace(res, max_output_tokens=pinned[0], status="confirmed",
                          source="openrouter_endpoints", observed_at=utc_now_iso(), stale=False)
    return res


def preview_reserve(evidence, role, *, use_local, serving_window=None):
    """Role's reply allowance. A passive reader supplies zero for an unknown local buffer."""
    from ouroboros.context_fit import main_output_reserve_tokens

    if role not in {"light", "deep_review"}:
        return main_output_reserve_tokens(use_local=use_local, evidence=evidence, serving_window=serving_window)
    from ouroboros.consolidator import LIGHT_ANSWER_CEILING_TOKENS
    from ouroboros.deep_self_review import _DEEP_MAX_OUTPUT_TOKENS
    reserve = LIGHT_ANSWER_CEILING_TOKENS if role == "light" else _DEEP_MAX_OUTPUT_TOKENS
    if use_local:
        from ouroboros.llm_local import local_context_limits
        window = None if serving_window is None else {"confirmed": True, "context_window": serving_window}
        reserve = local_context_limits(reserve, window)[1]
    return ResponseLimit(**evidence.response_limit).ceiling(reserve)


def response_limit_preview(drive_root, route: dict, *, account="", settings=None, role="main", window=None,
                           window_from="", window_account="") -> dict:
    """Owner projection: stored API evidence and a live local subscription catalog, without writes; ``route_notes``:
    what the route's server showed of its chat template (``local_role_order.route_notes``)."""
    from ouroboros import capability_evidence as ce
    from ouroboros.context_view_facts import window_projection
    from ouroboros.context_window import resolve_window, route_observation_scope
    from ouroboros.local_role_order import route_notes

    model = route["model"]
    target = None
    from ouroboros import kimi_code, kimi_payg
    from ouroboros.provider_connections import model_connection_profile

    if route["provider"] == "openrouter" and not route.get("use_local"):
        from ouroboros.llm_attempt import ConnectionUnavailable
        from ouroboros.openrouter_attribution import normalized_openrouter_api_base

        try:
            target = dispatch_target(model, settings)
        except ConnectionUnavailable as exc:
            reason = exc.reason.replace("_", " ")
            raise ValueError(f"The selected OpenRouter connection is {reason}; refresh the selected route") from exc
        if not normalized_openrouter_api_base(target.get("base_url", "")):
            raise ValueError("The selected OpenRouter connection has no valid API endpoint")
    elif not route.get("use_local") and (profile := model_connection_profile(model, settings, use_local=False)) in {kimi_code.PROFILE, kimi_payg.PROFILE}:
        from ouroboros.llm_attempt import ConnectionUnavailable

        try:
            target = dispatch_target(model, settings)
        except ConnectionUnavailable as exc:
            service = "Kimi Code" if profile == kimi_code.PROFILE else "Kimi Open Platform"
            raise ValueError(f"The selected {service} connection is {exc.reason.replace('_', ' ')}") from exc
    provider, base_url, _key = _dispatch_route(route, target=target)
    options = ce.model_account_options(model, credential_profile_id=account, settings=settings) if provider == "claudexor" else {}
    data = ce._read(drive_root)
    window_route = {key: route[key] for key in ("provider", "model", "base_url", "use_local") if key in route}
    window_route.update(provider=provider, options=options)
    if target is not None:
        window_route["base_url"] = target["capability_route"]["base_url"]
    catalog_window, from_reply, reply_limit = None, False, {}
    if provider == "claudexor":
        try:
            bound = ce._claudexor_metadata_evidence(model, window_route.get("base_url", ""), None, options, record=False)
            if not bound.stale and all((bound.credential_profile_id, bound.account_fingerprint, bound.provenance)):
                options.update(credential_profile_id=bound.credential_profile_id, account_fingerprint=bound.account_fingerprint)
                catalog_window = bound
            elif not bound.stale and bound.window_tokens:
                # Accepted by the evidence with no account (a sign-in's last reply): it sizes this reading, while the
                # route, its saved numbers and its output fact stay as asked. Its reply maximum sizes only the reserve below.
                fp = ce.route_fingerprint(provider=provider, model=model,
                                          base_url=window_route.get("base_url", ""), options=options)
                catalog_window = replace(bound, route_fp=fp, source_id="", credential_profile_id="", response_limit={})
                from_reply, reply_limit = True, bound.response_limit
        except Exception:
            pass  # No capacity or output fact from a failed/mismatched catalog read.
    evidence = ce.probe(drive_root, **window_route, allow_fetch=False, target=target, catalog_window=catalog_window)
    response = evidence.response_limit
    ceiling = saved_response_ceiling(drive_root, provider=provider, model=model, base_url=base_url,
                                     options={**options, **{key: getattr(evidence, key) for key in (
                                         "source_id", "credential_profile_id", "account_fingerprint")
                                         if getattr(evidence, key)}} if provider == "claudexor" else None)
    if ceiling["route_fp"] != response.get("route_fp"):
        # Another binding answered the effective read: say only an owner number that read itself returned.
        owner = response.get("source") in {"owner_ack", "legacy_owner_ceiling"}
        ceiling = {"max_output_tokens": int(response.get("max_output_tokens") or 0) if owner else 0,
                   "source": response.get("source") if owner else "none", "route_fp": response.get("route_fp", "")}
    evidence, inheritance = resolve_role_window(evidence, model=model, role=role, settings=settings,
        use_local=bool(route.get("use_local", route["provider"] == "local")),
        window=window, window_from=window_from, window_account=window_account, account_pin=account)
    limit = response if int(response.get("max_output_tokens") or 0) else reply_limit or response
    reserve = preview_reserve(replace(evidence, response_limit=limit), role, use_local=bool(route.get("use_local")))
    scope = route_observation_scope({**window_route, "use_local": bool(route.get("use_local"))}, settings, target=target)
    record = resolve_window(evidence, reserve, root=drive_root, observation_fp=scope, publish=False,
                            load=(target or {}).get("requested_load_window"))
    window_route.pop("use_local", None)
    window_ack = ce.stored_window_ack(data, evidence.route_fp, **window_route)
    shown = window_projection(record, under_way=role == "main")
    if from_reply and shown["source"] == ce.SOURCE_PROVIDER_METADATA:
        shown["from_reply"] = True  # Settings names that reply's day beside the number
    return {"route": {**route, "provider": provider, "base_url": base_url, "options": options or None},
            "response_limit": response, "response_ceiling": ceiling, "window": shown,
            "window_inheritance": inheritance,
            "window_route": {**window_route, "route_fp": evidence.route_fp},
            "window_ack": bool(window_ack), "route_notes": route_notes(
                {**route, "provider": provider, "base_url": window_route.get("base_url", "")},
                drive_root=drive_root, settings=settings,
                native=(data.get("native_protocols") or {}).get("ollama:" + scope) if scope else None)}


def response_allowance(model: str, requested: int, *, use_local=False, model_role="", credential_profile_id=None,
                       model_route=None, allow_fetch=False, capability_route=None, raise_proven: bool = False) -> int:
    from ouroboros.capability_evidence import canonical_evidence_root, model_account_options
    from ouroboros.context_budget import MAIN_REPLY_CEILING_TOKENS

    if use_local is None and capability_route:
        use_local = False  # the carried reviewer target was resolved on the remote lane
    if use_local is None:
        from ouroboros.provider_models import review_model_uses_local
        use_local = review_model_uses_local(model)
    from ouroboros.llm_attempt import ConnectionUnavailable

    try:
        if capability_route and not use_local:
            model = capability_route["model"]
            if capability_route.get("profile"):
                # This public identity carries no key. Read the current matching target, cache-only.
                allow_fetch, target = False, dispatch_target(model)
                if target.get("capability_route") != capability_route:
                    return requested
            else:
                target = {"provider": capability_route["provider"], "model": model,
                          "base_url": capability_route["dispatch_base_url"]}
        else:
            target = {"provider": "local", "model": model, "base_url": ""} if use_local else dispatch_target(model)
    except (ValueError, ConnectionUnavailable):
        return requested  # A malformed identity or a refused connection has no known maximum.
    provider = target.get("provider", "")
    pinned_routing = {} if capability_route else None
    if provider == "openrouter" and allow_fetch:
        from ouroboros.llm_routing import routing_admits_any_endpoint
        from ouroboros.openrouter_attribution import is_public_openrouter_api

        eff_base = str((target.get("capability_route") or {}).get("dispatch_base_url") or target.get("base_url") or "")
        eff_or = _target_or_provider(target, pinned_routing, mind=True)
        if (not eff_base or is_public_openrouter_api(eff_base)) and isinstance(eff_or, dict) and routing_admits_any_endpoint(eff_or):
            from ouroboros.pricing import _read_endpoint_catalog

            _read_endpoint_catalog(model, allow_live_fetch=True)
    options = model_account_options(model, role=model_role, credential_profile_id=credential_profile_id,
        model_route=model_route) if provider == "claudexor" else None
    limit = resolve_response_limit(canonical_evidence_root(), provider=provider, model=model,
        base_url=target.get("base_url", ""), options=options, allow_fetch=allow_fetch,
        api_key=target.get("api_key"), target=target)
    capped = limit.route_ceiling(requested, target, pinned_routing)
    if not raise_proven or use_local or capped < requested:
        return capped
    proven_max = limit.proven_output_tokens(target, pinned_routing)
    if proven_max <= requested:
        return capped
    from ouroboros.reviewer_window import resolve_reviewer_window

    rw = resolve_reviewer_window(model, use_local=False, model_role=model_role,
                                 credential_profile_id=credential_profile_id, model_route=model_route,
                                 allow_fetch=allow_fetch)
    total = getattr(getattr(rw, "window_record", None), "total", None)
    if total is not None and int(getattr(total, "tokens", 0) or 0) >= 262_144:
        return min(MAIN_REPLY_CEILING_TOKENS, proven_max)
    return capped
