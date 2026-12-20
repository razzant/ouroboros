"""Provider catalog discovery, shared by saved pickers and request-local drafts.

Only saved discovery opts into image evidence for compatible, Anthropic and
DeepSeek catalogs. Record their already-fetched rows off the event loop through
the existing evidence owner, before reducing them to the public picker shape.
Draft onboarding and Provider Test never opt in, even with saved credentials.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from typing import TYPE_CHECKING, Awaitable, Callable

import httpx
from starlette.requests import Request
from starlette.responses import JSONResponse

from ouroboros.config import load_settings
from ouroboros.llm_pricing import classify_openrouter_tariff, openrouter_catalog_price
from ouroboros.net_transport import ExtraCaBundleError, extra_ca_bundle, verify_kwargs
from ouroboros.gateway._helpers import json_error, json_exception, request_json_or, run_sync_to_completion
from ouroboros.observability import redact_projection
from ouroboros.openrouter_attribution import is_public_openrouter_api, normalized_openrouter_api_base
from ouroboros.provider_connections import (
    connection_configured, connection_display, connection_routes, connection_rows, direct_provider_defaults, find_row,
    seed_new_api_surfaces,
)
from ouroboros.provider_models import (
    ACTIVE_MODEL_SETTING_KEYS,
    BUILTIN_CONNECTION,
    COMPATIBLE_LEGACY_PAIR,
    CONNECTIONS_KEY,
    DIRECT_PROVIDER_DEFAULTS,
    OPENROUTER_DEFAULTS,
    PROVIDER_KINDS,
    choice_error,
    compatible_endpoint_configured,
    connection_id,
    parse_model_route,
)
from ouroboros import kimi_code, kimi_payg, qwencloud
from ouroboros.compatible_profiles import key_move_profile, profile_address, profile_error, profile_of, row_error
from ouroboros.settings_integrity import skill_settings

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ouroboros.gateway.management_contracts import ModelCatalogApiSource

_CATALOG_HTTP_TIMEOUT_SEC = 20.0


def _provider_label_from_model_id(model_id: str) -> str:
    prefix = str(model_id or "").split("/", 1)[0].strip().lower()
    return {
        "anthropic": "Anthropic",
        "openai": "OpenAI",
        "google": "Google",
        "meta-llama": "Meta",
        "x-ai": "xAI",
        "qwen": "Qwen",
        "mistralai": "Mistral",
        "deepseek": "DeepSeek",
        "z-ai": "Z.ai (GLM)",
        "perplexity": "Perplexity",
    }.get(prefix, prefix.title() if prefix else "Other")


def _api_model_value(provider_id: str, native: str, *, qualify_openrouter: bool = False) -> str:
    """Persist a known pair, not a user-entered route. Keep unambiguous OpenRouter slugs bare."""
    if not native:
        return ""
    if provider_id == "openrouter" and not (qualify_openrouter and "/" not in native):
        route = parse_model_route(native)
        if route.kind == "openrouter" and route.valid and not route.connection and route.model == native:
            return native
    return f"{provider_id}::{native}"


def _build_model_catalog_entry(
    provider_id: str,
    provider_label: str,
    model_id: str,
    display_name: str,
    source: str | None = None,
    *, qualify_openrouter: bool = False,
) -> dict[str, str]:
    raw_id = str(model_id or "").strip()
    name = str(display_name or "").strip() or raw_id
    source_label = source or provider_label
    return {
        "provider_id": provider_id,
        "provider": provider_label,
        "source": source_label,
        "id": raw_id,
        "name": name,
        "value": _api_model_value(provider_id, raw_id, qualify_openrouter=qualify_openrouter),
        "label": f"{source_label} · {name}",
    }


async def _fetch_openrouter_model_catalog(
    client: httpx.AsyncClient,
    api_key: str, base_url: str,
    cache_ttl: str = "",
    record_image_input: bool = False,
) -> list[dict]:
    base = normalized_openrouter_api_base(base_url)
    if not base:
        raise ValueError("OpenRouter catalog requires an absolute API base without user info, query or fragment")
    public = is_public_openrouter_api(base_url)
    response = await client.get(base + "models",
                                headers={"Authorization": f"Bearer {api_key}"}, follow_redirects=False)
    response.raise_for_status()
    data = response.json()
    raw_models = data.get("data", []) or []

    if record_image_input:  # a saved connection's read states its route's image, video, audio and file inputs
        from ouroboros.vision_routing import record_catalog_image_input

        # The scope is the reader's: one record for every key of OpenRouter's public API, the key's own of a
        # private endpoint of that kind. The record keeps a digest of the key, never the key.
        await asyncio.to_thread(record_catalog_image_input, "openrouter", base, raw_models,
                                source="the OpenRouter /models catalog", api_key=api_key)

    models: list[dict] = []
    for item in raw_models:
        model_id = str(item.get("id", "") or "").strip()
        if not model_id or (public and "/" not in model_id):
            continue
        entry = _build_model_catalog_entry(
            "openrouter",
            _provider_label_from_model_id(model_id) if "/" in model_id else "OpenRouter",
            model_id,
            str(item.get("name", "") or "").strip() or model_id.partition("/")[2] or model_id,
            source="OpenRouter",
            qualify_openrouter=not public,
        )
        price = openrouter_catalog_price(item, cache_ttl)  # only this source's rows: a direct key's same id stays unpriced
        # The provider's published window, for display beside the price: sizing reads its own evidence.
        window = item.get("context_length")
        if type(window) is int and window > 0:
            entry["context_window"] = window
        if price is not None:
            entry = {**entry, "price": price}
            if conditional := classify_openrouter_tariff(item.get("pricing"), allow_unreadable_cache_rates=True)[1]:
                entry["conditional_charges"] = list(conditional)
        models.append(entry)
    return models


async def _fetch_openai_compatible_model_catalog(
    client: httpx.AsyncClient,
    provider_id: str,
    provider_label: str,
    api_key: str,
    base_url: str,
    *,
    record_image_input: bool = False,
    target: dict | None = None,
) -> list[dict[str, str]]:
    from ouroboros.opencode_go import compatible_models_url, go_client_headers

    api_root = str(base_url or "").rstrip("/")
    if not api_root:
        return []

    headers = dict((target or {}).get("default_headers") or go_client_headers(provider_id, base_url))
    if str(api_key or "").strip():
        headers["Authorization"] = f"Bearer {api_key}"
    response = await client.get(
        compatible_models_url(provider_id, base_url),
        headers=headers or None,
        **({"follow_redirects": False} if (target or {}).get("follow_redirects") is False else {}),
    )
    response.raise_for_status()
    data = response.json()
    raw_models = data.get("data", []) or []

    if record_image_input:
        from ouroboros.vision_routing import record_catalog_image_input

        await asyncio.to_thread(record_catalog_image_input, provider_id, api_root, raw_models,
                                source=f"the {provider_label} /models catalog", api_key=api_key if "Authorization" in headers else "")

    models: list[dict[str, str]] = []
    for item in raw_models:
        model_id = str(item.get("id", "") or "").strip()
        if not model_id:
            continue
        # AI/ML API lists every surface in one /models, each row typed. Checked 2026-12-12 (public GET, no key; both
        # /v1/models and /v1/models?include=all): 1504 rows, all typed, 357 ``openai/chat-completions``, among them
        # the default ids. Re-check with those two reads. The chat lane sends to /chat/completions, so the picker
        # recommends only rows typed for it, judged per row (a same-id row of another type changes nothing). A row
        # with no ``type`` proves nothing either way: it is left out of the picker, not called non-chat, and its
        # exact id typed by hand still goes wherever that surface accepts it.
        if provider_id == "aimlapi" and item.get("type") != "openai/chat-completions":
            continue
        models.append(
            _build_model_catalog_entry(
                provider_id,
                provider_label,
                model_id,
                str(item.get("name", "") or "").strip() or model_id,
            )
        )
    if provider_id == "deepseek":  # what its published entry prices only under a condition, never a figure
        from ouroboros.pricing_catalog import price_condition

        conditions = await asyncio.to_thread(lambda: [price_condition(entry["id"]) for entry in models])
        models = [{**entry, "price_condition": said} if said else entry for entry, said in zip(models, conditions)]
    return models


async def _fetch_anthropic_model_catalog(
    client: httpx.AsyncClient,
    api_key: str,
    *,
    record_image_input: bool = False,
) -> list[dict[str, str]]:
    response = await client.get(
        "https://api.anthropic.com/v1/models",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
    )
    response.raise_for_status()
    data = response.json()
    raw_models = data.get("data", []) or []

    if record_image_input:
        from ouroboros.vision_routing import record_catalog_image_input

        await asyncio.to_thread(record_catalog_image_input, "anthropic", "https://api.anthropic.com/v1",
                                raw_models, source="the Anthropic /models catalog", api_key=api_key)

    models: list[dict[str, str]] = []
    for item in raw_models:
        model_id = str(item.get("id", "") or "").strip()
        if not model_id:
            continue
        models.append(
            _build_model_catalog_entry(
                "anthropic",
                "Anthropic",
                model_id,
                str(item.get("display_name", "") or item.get("name", "") or "").strip() or model_id,
            )
        )
    return models


async def _fetch_gigachat_model_catalog(
    credentials: str,
    scope: str,
    base_url: str,
    verify_ssl_certs: bool,
    user: str = "",
    password: str = "",
) -> list[dict[str, str]]:
    """List GigaChat models via the `gigachat` library (not OpenAI-compatible).

    Auth is either an authorization key (OAuth) or user/password. Uses the
    library's native async client so no blocking call / thread offload is needed
    (the catalog loader stays fully async and fork-safe). Failures propagate to
    the loader, which degrades gracefully per-provider.
    """
    from gigachat import GigaChatAsyncClient

    kwargs: dict = {"scope": scope or "GIGACHAT_API_PERS", "verify_ssl_certs": verify_ssl_certs}
    bundle = extra_ca_bundle()
    if bundle:
        kwargs["ca_bundle_file"] = bundle
    if credentials:
        kwargs["credentials"] = credentials
    if user:
        kwargs["user"] = user
    if password:
        kwargs["password"] = password
    if base_url:
        kwargs["base_url"] = base_url

    async with GigaChatAsyncClient(**kwargs) as client:
        result = await client.aget_models()

    entries: list[dict[str, str]] = []
    for model in getattr(result, "data", None) or []:
        model_id = str(getattr(model, "id_", "") or "").strip()
        if not model_id:
            continue
        entries.append(
            _build_model_catalog_entry("gigachat", "GigaChat", model_id, model_id)
        )
    return entries


# The catalog label of each kind's built-in items (OpenRouter items carry their vendor).
_CATALOG_LABELS = {"openai": "OpenAI", "minimax": "MiniMax", "deepseek": "DeepSeek", "zai": "Z.ai (GLM)",
                   "aimlapi": "AI/ML API", "openai-compatible": "OpenAI Compatible", "cloudru": "Cloud.ru"}


async def _no_listed_models(_client) -> list[dict]:
    return []


def _connection_loader(kind: str, target: dict, record_image_input: bool, cache_ttl: str = ""):
    """Read ``/models`` using one resolved key and endpoint."""
    key, base = str(target.get("api_key") or "").strip(), str(target.get("base_url") or "")
    if kind == "openrouter":
        # Public OpenRouter answers every key alike (one record, as the boot read writes it); a private
        # endpoint of that kind is read with its key and records under that key.
        return lambda client: _fetch_openrouter_model_catalog(client, key, base, cache_ttl, record_image_input=record_image_input)
    if kind == "anthropic":
        return lambda client: _fetch_anthropic_model_catalog(client, key, record_image_input=record_image_input)
    if kind == "gigachat":
        # GigaChat isn't OpenAI-compatible; the loader ignores the shared httpx
        # client and uses the gigachat library directly (auth via key or basic).
        return lambda _client: _fetch_gigachat_model_catalog(
            key, target["scope"], base, target["verify_ssl_certs"], target["user"], target["password"])
    if qwencloud.is_qwencloud_target(target):
        return _no_listed_models  # QwenCloud serves no /models: its model is typed in by hand (``ouroboros.qwencloud``)
    # These routes share the OpenAI list shape.
    record = {"record_image_input": True} if record_image_input and kind in {"deepseek", "openai-compatible"} else {}
    if kimi_code.is_kimi_profile(target):
        record["target"] = target
    return lambda client: _fetch_openai_compatible_model_catalog(client, kind, _CATALOG_LABELS[kind], key, base, **record)


def _labelled_loader(loader, source: ModelCatalogApiSource, *, named: bool):
    """Items of a named connection carry its route spelling and label, so the same model
    on two keys stays two entries; built-in items keep their values (all: ``transport``)."""
    async def load(client):
        items = await loader(client)
        if "processing_transport" in source:  # Compatibility for clients that only know item rows.
            items = [{**item, "processing_transport": source["processing_transport"]} for item in items]
        if not named:
            return items
        source_id, display = source["id"], source["label"]
        return [{**item, "provider_id": source_id, "provider": source_id, "provider_label": display, "source": display,
                 "value": _api_model_value(source_id, item["id"]), "label": f"{display} · {item['name']}"} for item in items]
    return load


def _provider_specs(
    settings: dict,
    *,
    record_image_input: bool = False,
    provider_id: str | None = None,
) -> list[tuple[ModelCatalogApiSource, Callable[[httpx.AsyncClient], Awaitable[list[dict]]]]]:
    """One loader per configured connection, with the resolved host transport alongside, not inside its read."""
    from ouroboros.llm_attempt import ConnectionUnavailable, processing_transport_modes
    from ouroboros.llm_routing import resolve_target

    rows = connection_rows(settings.get(CONNECTIONS_KEY))
    from ouroboros.settings_scales import resolve_prompt_cache_ttl

    cache_ttl = resolve_prompt_cache_ttl(settings.get("OUROBOROS_PROMPT_CACHE_TTL") or "")  # the tier a row's cache-write figure is of
    specs = []
    for route in connection_routes(rows):
        kind, name = route.kind, route.connection
        source = connection_id(kind, name)
        if provider_id is not None and provider_id != source:
            continue
        try:
            target = resolve_target(f"{source}::catalog", settings)
        except ConnectionUnavailable:
            continue
        # A compatible endpoint lists its models with or without a key (the legacy base too).
        if target.get("base_url") if kind == "openai-compatible" else connection_configured(route, settings.get, rows):
            modes = processing_transport_modes(target)
            descriptor: ModelCatalogApiSource = {"id": source, "label": connection_display(kind, name, rows)}
            if modes is not None:
                descriptor["processing_transport"] = list(modes)
            specs.append((descriptor, _labelled_loader(_connection_loader(kind, target, record_image_input, cache_ttl),
                                                  descriptor, named=bool(name))))
    return specs


def _local_model_entry(settings: dict) -> dict | None:
    """The configured local model as one row with ``use_local``, or None when none is configured.

    A local model has no route prefix (a "use local" flag reaches it), so ``id`` names the artifact and
    ``value`` is a label no API source claims, never a route to store."""
    source = str(settings.get("LOCAL_MODEL_SOURCE") or "").strip()
    if not source:
        return None
    filename = str(settings.get("LOCAL_MODEL_FILENAME") or "").strip()
    name = (filename or source).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1] or source
    window = settings.get("LOCAL_MODEL_CONTEXT_LENGTH")
    known = {"context_window": window} if type(window) is int and window > 0 else {}
    from ouroboros.llm_attempt import processing_transport_modes
    return {**_build_model_catalog_entry("local", "Local", name, name), "use_local": True,
            "processing_transport": list(processing_transport_modes({"provider": "local"})), **known}


def _catalog_error_stage(exc: Exception) -> str:
    if isinstance(exc, (httpx.TimeoutException, asyncio.TimeoutError)):
        return "timeout"
    if isinstance(exc, httpx.ConnectError):
        return "connect"
    if isinstance(exc, httpx.HTTPStatusError):
        return "http"
    if isinstance(exc, httpx.TransportError):
        return "transport"
    if isinstance(exc, ValueError):
        return "parse"
    return "error"


async def _load_provider(
    client: httpx.AsyncClient,
    provider_id: str,
    loader: Callable[[httpx.AsyncClient], Awaitable[list[dict[str, str]]]],
) -> tuple[list[dict[str, str]], dict | None]:
    """One connection's rows, or its error row for the catalog's ``errors``."""
    started = time.perf_counter()
    log.info("model_catalog provider=%s stage=start", provider_id)
    try:
        items = await asyncio.wait_for(loader(client), timeout=_CATALOG_HTTP_TIMEOUT_SEC)
        duration_ms = int((time.perf_counter() - started) * 1000)
        log.info(
            "model_catalog provider=%s stage=success duration_ms=%s item_count=%s",
            provider_id,
            duration_ms,
            len(items),
        )
        return items, None
    except Exception as exc:
        duration_ms = int((time.perf_counter() - started) * 1000)
        stage = _catalog_error_stage(exc)
        message = str(exc) or (f"Catalog read exceeded {_CATALOG_HTTP_TIMEOUT_SEC:g}s" if stage == "timeout" else type(exc).__name__)
        log.warning(
            "model_catalog provider=%s stage=%s duration_ms=%s error=%s",
            provider_id,
            stage,
            duration_ms,
            message,
        )
        return [], {"provider_id": provider_id, "error": message, "stage": stage, "duration_ms": duration_ms}


def account_catalog_supported(operations: list[dict], path: str) -> bool:
    """Opt in only when this exact operation declares the accounts query view."""
    return any(
        operation.get("method") == "GET" and operation.get("path") == path
        and any(parameter.get("name") == "view" and parameter.get("location") == "query"
                and "accounts" in (parameter.get("enum") or [])
                for parameter in operation.get("parameters", []) if isinstance(parameter, dict))
        for operation in operations if isinstance(operation, dict)
    )


def account_catalog_models(envelope: dict):
    """Keep each model attached to the account and original catalog that reported it."""
    for account in envelope.get("accounts", []):
        catalog = account.get("catalog")
        if isinstance(catalog, dict):
            for model in catalog.get("models", []):
                if isinstance(model, dict):
                    yield account, catalog, model


# The latest catalog observation of a selected profile. A save may compare it and the
# current engine store without fetching provider models or generating a request.
_profile_lock = threading.Lock()
_profile_reads: dict[str, tuple[int, dict]] = {}


def _remember_profiles(source: str, pin: str, catalog: dict, store: str, revision: int, started: int):
    rows = [catalog]
    if "accounts" in catalog:
        rows = [row["catalog"] for row in catalog.get("accounts") or [] if isinstance(row, dict)
                and isinstance(row.get("catalog"), dict)
                and row["catalog"].get("credentialProfileId") == row.get("credentialProfileId")]
    identities = {row["credentialProfileId"]: (store, row["accountFingerprint"], revision) for row in rows
                  if store and row.get("source") == source and isinstance(row.get("credentialProfileId"), str)
                  and isinstance(row.get("accountFingerprint"), str) and row["accountFingerprint"]}
    with _profile_lock:
        full_read, profiles = _profile_reads.get(source, (0, {}))
        if started < full_read:
            return
        if pin:
            if started >= profiles.get(pin, (0, None))[0]:
                profiles[pin] = started, identities.get(pin)
        else:
            # A slower full listing replaces only observations that preceded it.
            profiles = {**{key: (started, identity) for key, identity in identities.items()},
                        **{key: read for key, read in profiles.items() if read[0] > started}}
            full_read = started
        _profile_reads[source] = full_read, profiles


def observed_profile(source: str, pin: str) -> tuple | None:
    from ouroboros.claudexor_daemon import read_owned_gateway
    from ouroboros.gateway.claudexor_accounts import account_read_revision

    try:
        with read_owned_gateway(timeout_sec=2) as gateway:
            store = gateway.store_identity
    except Exception:
        return None
    with _profile_lock:
        _, observed = _profile_reads.get(source, (0, {}))[1].get(pin, (0, None))
        if observed and store and observed[0] == store and observed[2] == account_read_revision():
            return observed[:2]
    return None


def _one_subscription_catalog(gateway, source: dict, account_view: bool, profile_id: str, *,
                              observe: Callable[[dict], None]) -> dict:
    identifier = source["id"]
    result = {"items": [], "errors": []}
    if account_view:
        result.update(account_catalogs=[], partial=False)
    catalog = gateway.list_source_models(identifier, credential_profile_id=profile_id or None,
                                         **({"view": "accounts"} if account_view else {}))
    observe(catalog if catalog.get("source") == identifier else {})
    if account_view:
        result["account_catalogs"].append(catalog)
        result["partial"] = catalog.get("partial", False)
        for account in catalog.get("accounts", []):
            # A readable account carrying a problem (spent window, cooldown) is account state,
            # already on its items and account_catalogs; only a missing catalog is a read failure.
            if account.get("catalog") is None:
                problem = account.get("problem") or {}
                result["errors"].append({"provider_id": "claudexor", "source_id": identifier,
                    "credential_profile_id": account.get("credentialProfileId"),
                    "code": problem.get("code", "catalog_unavailable"),
                    "error": problem.get("message", "This account catalog could not be read."),
                    "availability": account.get("availability"), "problem": account.get("problem")})
        records = account_catalog_models(catalog)
    else:
        records = ((None, catalog, model) for model in catalog.get("models", []))
    for account, catalog, model in records:
        model_id = str(model.get("id") or "")
        if not model_id:
            continue
        entry = _build_model_catalog_entry("claudexor", str(source.get("label") or identifier),
            model_id, str(model.get("label") or model_id), source="Claudexor")
        entry.update({
            "source_id": identifier,
            **({"sourceProgram": catalog.get("sourceProgram")} if not account_view else {}),
            "value": f"claudexor::{identifier}={model_id}",
            "credential_profile_id": catalog.get("credentialProfileId"),
            "account_fingerprint": catalog.get("accountFingerprint"),
            "context_window": model.get("contextWindow"),
            "max_context_window": model.get("maxContextWindow"),
            "max_output_tokens": model.get("maxOutputTokens"),
            "is_default": model.get("isDefault", False),
            "supported_options": model.get("supportedOptions", []),
            "reasoning_efforts": model.get("reasoningEfforts", []),
            "default_reasoning_effort": model.get("defaultReasoningEffort"),
            "input_modalities": model.get("inputModalities", []),
            "provenance": catalog.get("provenance"),
            "observed_at": catalog.get("observedAt"),
        })
        if account is not None:
            entry.update(availability=account.get("availability"), problem=account.get("problem"),
                         processing=model.get("processing"))
        elif "processing" in model:  # Older catalogs also report per-model tiers, without account proof.
            entry["processing"] = model["processing"]
        result["items"].append(entry)
    return result


def _join_subscription_catalogs(discovery: dict, parts) -> dict:
    result = {**discovery, "items": [], "errors": list(discovery["errors"])}
    if "account_catalogs" in discovery:
        result["account_catalogs"] = []
    for part in parts:
        result["items"].extend(part["items"])
        result["errors"].extend(part["errors"])
        if "account_catalogs" in result:
            result["account_catalogs"].extend(part.get("account_catalogs", []))
        if part.get("partial"):
            result["partial"] = True
    return result


def _subscription_timeout(source=None):
    error = {"provider_id": "claudexor", "stage": "timeout", "error": "Subscription catalogs did not answer in time."}
    if source is not None:
        error["source_id"] = source
    return {"items": [], "errors": [error], "partial": True}


class _SubscriptionBatch:
    """A response samples finished sources at one deadline. The worker owns the gateway
    until its last read finishes, including reads that outlive the HTTP response."""

    def __init__(self):
        self.deadline = time.monotonic() + _CATALOG_HTTP_TIMEOUT_SEC
        self.started = Future()

    def read(self, discovery, sources, read):
        # Discovery itself may have outlived the batch. Do not start new catalog calls for it.
        if not sources:
            return discovery
        if time.monotonic() >= self.deadline:
            return _join_subscription_catalogs(discovery, (_subscription_timeout(s["id"]) for s in sources))
        with ThreadPoolExecutor(max_workers=len(sources)) as pool:
            jobs = {source["id"]: pool.submit(copy_context().run, read, source) for source in sources}
            self.started.set_result((discovery, jobs))
        return self.snapshot()

    def snapshot(self):
        if not self.started.done():
            return {"model_sources": [], **_subscription_timeout()}
        discovery, jobs = self.started.result()
        return _join_subscription_catalogs(discovery, (
            job.result() if job.done() else _subscription_timeout(source) for source, job in jobs.items()))


def _subscription_model_catalog(source_id: str = "", profile_id: str = "", batch: _SubscriptionBatch | None = None, *, sources_only: bool = False) -> dict:
    """Read raw transport catalogs from the owned engine, never CLI model inventory.

    Account-view engines enumerate every enabled account, retaining independent
    capabilities and failures. Older engines keep selected-account discovery.
    API-only installs do not provision a daemon while browsing model settings.
    """
    from ouroboros.claudexor_daemon import read_owned_gateway, owned_daemon_provisioned

    from ouroboros.gateway.claudexor_accounts import account_read_revision

    revision, started = account_read_revision(), time.monotonic_ns()
    result = {"items": [], "errors": [], "model_sources": []}
    def forget_missing_sources(available):
        with _profile_lock:
            missing = ({source_id} if source_id else set(_profile_reads)) - available
        for source in missing:
            _remember_profiles(source, profile_id, {}, "", revision, started)

    if not source_id and not owned_daemon_provisioned():
        forget_missing_sources(set())
        return result
    try:
        with read_owned_gateway() as gateway:
            try:
                operations = gateway.operations()
            except Exception:
                operations = []  # Discovery compatibility never invents new query support.
            account_view = account_catalog_supported(operations, "/v2/model-sources/:id/models")
            source_view = account_catalog_supported(operations, "/v2/model-sources")
            if isinstance(store := getattr(gateway, "store_identity", ""), str) and store.strip():
                result["store_id"] = store.strip()  # this handshake's store, for this endpoint generation only
            sources = gateway.list_model_sources(**({"view": "accounts"} if source_view else {})).get("sources", [])
            result["model_sources"] = sources
            if sources_only:
                return result
            if account_view:
                result.update(account_catalogs=[], partial=False)
            forget_missing_sources({row.get("id") for row in sources})

            def read(source):
                identifier = source["id"]
                try:
                    return _one_subscription_catalog(
                        gateway, source, account_view, profile_id,
                        observe=lambda catalog: _remember_profiles(
                            identifier, profile_id, catalog, result.get("store_id", ""), revision, started),
                    )
                except Exception as exc:
                    _remember_profiles(identifier, profile_id, {}, "", revision, started)
                    return {"items": [], "partial": account_view, "errors": [{
                        "provider_id": "claudexor", "source_id": source["id"],
                        "code": str(getattr(exc, "code", "catalog_unavailable")), "error": str(exc)}]}

            if batch is not None:
                return batch.read(result, sources, read)
            selected = [s for s in sources if s.get("id") == source_id] if source_id else sources
            if source_id and not selected:
                result["errors"].append({"provider_id": "claudexor", "source_id": source_id,
                    "code": "model_source_unavailable", "error": "This engine does not provide the selected model transport."})
            return _join_subscription_catalogs(result, map(read, selected))
    except Exception as exc:
        forget_missing_sources(set())
        result["errors"].append({"provider_id": "claudexor", "source_id": source_id,
            "code": str(getattr(exc, "code", "catalog_unavailable")), "error": str(exc)})
    return result


async def api_model_catalog(_request: Request) -> JSONResponse:
    query = _request.query_params if _request is not None else {}
    if "contexts" in query:
        # The one row's explicit read of Cursor's window offers (CLIENT_CONTRACT §14): it travels with
        # harness_id=cursor and nothing else, so the combination is refused before any branch dispatches —
        # never a bare contexts=1 through the whole-catalog read, never one riding a source or provider selector.
        if (query["contexts"] != "1" or str(query.get("harness_id") or "").strip() != "cursor"
                or any(key in query for key in ("view", "provider_id", "source_id", "processing_model"))):
            return json_error("contexts=1 reads the context offers of harness_id=cursor only", 400)
    if "processing_model" in query:  # one route's tiers (``pricing.route_processing``), never the catalogs
        if "source_id" in query or "credential_profile_id" in query:
            return json_error("processing_model takes no source_id or credential_profile_id", 400)
        if any(key in query for key in ("view", "provider_id", "harness_id")):
            return json_error("processing_model takes no view, provider_id or harness_id", 400)
        from ouroboros.pricing import route_processing

        return JSONResponse(await asyncio.to_thread(route_processing, str(query["processing_model"]), load_settings))
    source_id = str(query.get("source_id") or "").strip()
    profile_id = str(query.get("credential_profile_id") or "").strip()
    if query.get("view") == "sources":
        if source_id or profile_id or "provider_id" in query or "harness_id" in query:
            return json_error("view=sources cannot be combined with a source, profile or provider selector", 400)
        return JSONResponse(await asyncio.to_thread(_subscription_model_catalog, sources_only=True))
    if "provider_id" in query:
        provider_id = query["provider_id"].strip()
        if not provider_id or source_id or profile_id or "harness_id" in query:
            return json_error("provider_id must name one connection without a subscription selector", 400)
        return JSONResponse(await catalog_payload(load_settings(), provider_id=provider_id))
    if "harness_id" in query:
        from ouroboros.gateway.claudexor_accounts import session_model_catalog

        harness_id = query["harness_id"].strip()
        if not harness_id or source_id:
            return json_error("harness_id must name one agent session without a subscription source", 400)
        # A row's explicit read of Cursor's window offers rides here; the combination was validated above
        # and the passive status pass never asks for it.
        return JSONResponse(await asyncio.to_thread(session_model_catalog, harness_id, profile_id, "contexts" in query))
    if profile_id and not source_id:
        return json_error("credential_profile_id requires source_id or harness_id", 400)
    if source_id:
        return JSONResponse(await asyncio.to_thread(_subscription_model_catalog, source_id, profile_id))
    return JSONResponse(await catalog_payload(load_settings()))


async def draft_catalog(saved: dict, draft: dict, typed: set, *, provider_id: str | None = None) -> dict:
    """The catalog of an unsaved settings draft (the setup wizard's): ``catalog_payload`` over ``draft``, recording
    no capability evidence. A connection whose kept secret the draft would send somewhere it was not saved for is
    not asked: its reason is its error row (``_saved_secret_moved``; ``typed`` is what the draft's author typed)."""
    return await catalog_payload(draft, provider_id=provider_id, refused=lambda source_id: _saved_secret_moved(
        source_id, *_kept_binding(source_id, saved, draft), typed))


def _kept_binding(source_id: str, saved: dict, draft: dict) -> tuple[dict, dict]:
    """The saved and draft settings ``_saved_secret_moved`` compares for one connection of a draft, prepared as
    Provider Test prepares them: the kept key's binding is its own saved row or pair, whatever serves today. A saved
    row counts as switched on (a draft may only switch it on), and the built-in compatible connection is read as
    the one pair the draft reaches, so the other pair's saved address is never taken for this key's."""
    from ouroboros.llm_routing import resolve_target

    route = parse_model_route(f"{source_id}::")
    own = (route.kind, route.connection or BUILTIN_CONNECTION)
    saved = {**saved, CONNECTIONS_KEY: [{**row, "enabled": True} if (row.get("kind"), row.get("name")) == own else row
                                        for row in connection_rows(saved.get(CONNECTIONS_KEY))]}
    if own != ("openai-compatible", BUILTIN_CONNECTION):
        return saved, draft

    def reached(settings: dict) -> tuple:
        try:
            target = resolve_target(f"{source_id}::probe", settings)
        except Exception:
            return ()
        return str(target.get("api_key") or ""), str(target.get("base_url") or "")

    pairs = [(_pair_test_settings(saved, {}, key), _pair_test_settings(draft, {}, key)) for key in _COMPATIBLE_PAIRS]
    return next((pair for pair in pairs if reached(pair[1]) and reached(pair[1]) == reached(draft)), (saved, draft))


async def catalog_payload(settings: dict, *, provider_id: str | None = None,
                          refused: Callable[[str], str] | None = None) -> dict:
    """Read independent inventories together. A selected API connection needs no subscription read.
    A draft names refused connections and records no capability evidence."""
    if provider_id is not None:
        return await _api_catalog(settings, provider_id, refused)
    # A whole-list client has one response budget. Slow subscription discovery must not consume
    # the API connections' time before they even start, or discard their already returned models.
    async def subscriptions():
        batch = _SubscriptionBatch()
        try:
            return await asyncio.wait_for(asyncio.to_thread(_subscription_model_catalog, "", "", batch), _CATALOG_HTTP_TIMEOUT_SEC)
        except asyncio.TimeoutError:
            return batch.snapshot()
    engine, api = await asyncio.gather(subscriptions(), _api_catalog(settings, None, refused))
    items = sorted(engine["items"] + api["items"], key=lambda item: (item.get("provider", "").lower(), item.get("name", "").lower()))
    return {**engine, "items": items, "errors": engine["errors"] + api["errors"], "api_sources": api["api_sources"]}


async def _api_catalog(settings, provider_id, refused):
    result = {"items": [], "errors": [], "model_sources": [], "api_sources": []}
    if provider_id == "local":
        return {**result, "items": list(filter(None, [_local_model_entry(settings)]))}
    items = result["items"]
    errors = result["errors"]
    kept_at: dict[str, int] = {}
    configured = _provider_specs(settings, record_image_input=refused is None, provider_id=provider_id)
    if provider_id is not None and not configured:
        return {**result, "errors": [{"provider_id": provider_id, "stage": "configuration",
                                      "error": "This connection has no configured model catalog."}]}
    specs = []
    for source, loader in configured:
        if refused and (reason := refused(source["id"])):
            errors.append({"provider_id": source["id"], "error": reason, "stage": "kept_key", "duration_ms": 0})
        else:
            specs.append((source, loader))

    timeout = httpx.Timeout(_CATALOG_HTTP_TIMEOUT_SEC)
    try:
        verify = verify_kwargs()
    except ExtraCaBundleError as exc:
        # A misconfigured trust bundle is a fact for the owner to read, not a bare 500:
        # keep the engine catalog, name the setting, skip the API providers this turn.
        errors.append({"provider_id": provider_id or "extra_ca_bundle", "error": str(exc), "stage": "trust", "duration_ms": 0})
        results = []
    else:
        async with httpx.AsyncClient(timeout=timeout, **verify) as client:
            results = await asyncio.gather(*[
                _load_provider(client, source["id"], loader)
                for source, loader in specs
            ])

    for provider_items, error in results:
        if error:
            errors.append(error)
            continue
        for item in provider_items:
            value = str(item.get("value", "") or "")
            if value in kept_at:
                kept = items[kept_at[value]]
                # Records that disagree on a price or its condition show none of either.
                if any(key in kept and kept[key] != item.get(key) for key in ("price", "price_condition")):
                    items[kept_at[value]] = {key: field for key, field in kept.items()
                                             if key not in ("price", "price_condition")}
                continue
            if value:
                kept_at[value] = len(items)
                items.append(item)

    if provider_id is None:
        items.extend(filter(None, [_local_model_entry(settings)]))
    items.sort(key=lambda item: (item.get("provider", "").lower(), item.get("name", "").lower()))
    return {**result, "items": items, "errors": errors, "api_sources": [source for source, _ in specs]}


def _local_start_fields(body: dict) -> dict:
    if not isinstance(body, dict) or "source" not in body:
        raise ValueError("source is required")

    def text(key: str) -> str:
        value = body.get(key, "")
        if not isinstance(value, str):
            raise ValueError(f"{key} must be text")
        return value.strip()

    def number(key: str, default: int, *, plain: bool = False) -> int:
        value = body.get(key)
        if value in (None, ""):
            return default
        if type(value) not in (int, str):
            raise ValueError(f"{key} must be a whole number")
        # ``plain`` text is ASCII digits after a sign, never what only Python's int() reads (``8_888``, other scripts'
        # digits): the Port row sends each number it accepts as a JSON number, other text for this 400 (``launchPort``).
        digits = value.strip().removeprefix("+").removeprefix("-") if plain and isinstance(value, str) else "0"
        if not (digits.isascii() and digits.isdigit()):
            raise ValueError(f"{key} must be a whole number")
        try:
            return int(value)
        except ValueError:
            raise ValueError(f"{key} must be a whole number") from None

    port = number("port", 8766, plain=True)
    if not 1 <= port <= 65535:  # as Settings' row allows: no installer or start runs for a port nothing can bind
        raise ValueError("port must be between 1 and 65535")
    return {
        "source": text("source"), "filename": text("filename"), "chat_format": text("chat_format"),
        "port": port, "n_gpu_layers": number("n_gpu_layers", -1), "n_ctx": number("n_ctx", 0),
    }


async def api_local_model_start(request: Request) -> JSONResponse:
    try:
        try:
            fields = _local_start_fields(await request.json())
        except ValueError as exc:
            return json_error(f"Invalid local model settings: {exc}", 400)
        if not fields["source"]:
            return JSONResponse({"error": "source is required"}, status_code=400)
        from ouroboros.local_model_launch import launch_checked_model
        from ouroboros.deployment_policy import local_launch_refusal
        from ouroboros.gateway.owner_settings import MANAGED_BY_DEPLOYMENT

        # The deployment judges the launch before any probe, download or start; Stop stays free.
        if refusal := local_launch_refusal(**{k: fields[k] for k in ("source", "filename", "port", "chat_format")}):
            return json_error(refusal, 403, code=MANAGED_BY_DEPLOYMENT)

        from ouroboros.local_model import get_manager
        mgr = get_manager()

        # One launch at a time, from here until its start has returned: also while it checks the runtime and lists or
        # downloads its files, before its status says so (Astra r6/r7 A5).
        if not mgr.claim_launch():
            status = mgr.get_status()
            refusal = ("The local runtime is being installed. Start the model when it ends."
                       if mgr._runtime_status == "installing"
                       else "Local model server is already running" if status == "ready"
                       else "The local model is stopping. Start it when it has stopped." if status == "stopping"
                       else "The local model is already starting. Wait for it, or Stop it first.")
            return JSONResponse({"error": refusal}, status_code=409)

        # The claim is the worker's once it runs. A worker never handed over (a thread that could not start) leaves it
        # to this handler, and the pool's late run of that work then launches nothing (Astra r8 A5).
        handover, phase, unusable = threading.Lock(), ["queued"], [{}]

        def launch() -> str | None:
            """The claimed launch in one worker, which frees the claim when it ends: a request that goes away neither
            stops it nor frees its claim early. None: llama-cpp-python is missing, does not load or could
            not be checked."""
            with handover:
                if phase[0] == "given back":
                    return None  # its Start already answered an error and gave the claim back
                phase[0] = "running"
            try:
                # Preflight: check llama-cpp-python is installed BEFORE downloading the model.
                # This prevents users from waiting through a large download only to hit an
                # install error at the end.
                if not mgr.check_runtime():  # the manager's one record, as autostart's: none of the last start's stays
                    unusable[0] = mgr.runtime_unusable()
                    return None
                return launch_checked_model(mgr, fields)
            finally:
                mgr.release_launch()

        # The runtime check (subprocess.run, 15 s), a slow download and the GPU check (a process of its own, up to
        # 15 s): never on the event loop.
        try:
            model_path = await run_sync_to_completion(launch)
        except BaseException:
            with handover:
                if phase[0] == "queued":
                    phase[0] = "given back"
                    mgr.release_launch()
            raise
        if model_path is None:  # the manager's record, as Settings and setup say it (``runtime_unusable``)
            facts = unusable[0]
            answer = {"error": "runtime_missing", "message": facts.get("message", ""), "hint": facts.get("hint", "")}
            # Who installs it ("" while the policy cannot be read), and for Details what a failed import said or why
            # the check did not run or finish: each only when there is one.
            answer.update({key: facts[key] for key in ("runtime_install", "runtime_load_error", "runtime_check_error")
                           if facts.get(key)})
            return JSONResponse(answer, status_code=412)
        return JSONResponse({"status": "starting", "model_path": model_path})
    except Exception as e:
        return json_exception(e)


async def api_local_model_stop(request: Request) -> JSONResponse:
    try:
        from ouroboros.local_model import get_manager
        # A loading server can take its whole grace to exit (10 s, then a kill and 5 s): never on the event loop.
        if failure := await asyncio.to_thread(get_manager().stop_server):  # it outlived its kill (Astra r7)
            return json_error(failure, 500)
        return JSONResponse({"status": "stopped"})
    except Exception as e:
        return json_exception(e)


async def api_local_model_status(request: Request) -> JSONResponse:
    try:
        from ouroboros.local_model import get_manager
        from ouroboros.local_model_launch import runtime_install_offer
        mgr = get_manager()
        # If runtime status is still unknown and no operation is running,
        # run a quick probe so the Settings page can surface the Install button
        # on the very first poll — before the user clicks Start.
        if mgr._runtime_status == "unknown" and mgr.get_status() == "offline":
            await asyncio.to_thread(mgr.check_runtime, only_if_unknown=True)
        offer = runtime_install_offer()  # absent while the policy cannot be read
        return JSONResponse({**mgr.status_dict(), **({"runtime_install": offer} if offer else {}),
                             "settings_application": mgr.settings_application(load_settings())})
    except Exception as e:
        return JSONResponse({"status": "error", "error": str(e)})


async def api_local_model_test(request: Request) -> JSONResponse:
    try:
        from ouroboros.local_model import get_manager
        mgr = get_manager()
        if not mgr.is_running:
            return json_error("Local model server is not running", 400)
        # Queueing and the owned probe must not hold the control loop or leave with the HTTP waiter.
        result = await run_sync_to_completion(mgr.test_tool_calling)
        return JSONResponse(result)
    except Exception as e:
        return json_exception(e)


_DEDICATED_KEY, _DEDICATED_URL, *_COMPATIBLE_CHOICES = (PROVIDER_KINDS["openai-compatible"].flat_key(field) for field in (
    "api_key", "base_url", "continue_unconfirmed", "ollama_keep_alive"))
# The built-in compatible connection's two pairs, key setting → address setting (``compatible_endpoint``).
# Discovery and Test name the pair a draft reaches, since both may be saved, even for one address: a kept
# key is read from the named pair and never guessed from an address.
_COMPATIBLE_PAIRS = {_DEDICATED_KEY: _DEDICATED_URL,
                     COMPATIBLE_LEGACY_PAIR[_DEDICATED_KEY]: COMPATIBLE_LEGACY_PAIR[_DEDICATED_URL]}


async def api_openai_compatible_models(request: Request) -> JSONResponse:
    """Proxy the connection's model list so the onboarding wizard avoids browser CORS limits."""
    try:
        body = await request.json()
        base_url = str(body.get("baseUrl", "") or "").strip()
        api_key = str(body.get("apiKey", "") or "").strip()
        if not base_url:
            return json_error("baseUrl is required", 400)
        name = str(body.get("connection") or "").strip()
        key_setting = str(body.get("apiKeySetting") or "").strip()
        if key_setting and (name or key_setting not in _COMPATIBLE_PAIRS):
            return json_error(f"apiKeySetting must be {' or '.join(_COMPATIBLE_PAIRS)}, for the built-in pair only", 400)
        saved_rows = connection_rows(skill_settings(load_settings).get(CONNECTIONS_KEY)) if name else ()
        row = find_row(saved_rows, "openai-compatible", name) if name else None
        if profile_of(row) == qwencloud.PROFILE:
            return JSONResponse({"models": []})  # a QwenCloud key lists nothing (``ouroboros.qwencloud``): nothing is read
        # A wizard reopening an install holds a masked key, just as Settings does.
        # Resolve only the selected identity, for the address it was saved with: any page can post
        # here, so a placeholder never carries a key elsewhere. An explicit blank still means no auth.
        from ouroboros.secret_masking import looks_masked_settings_secret
        masked = looks_masked_settings_secret(key_setting or _DEDICATED_KEY, api_key)
        target = None
        if (profile := profile_of(row)) in {kimi_code.PROFILE, kimi_payg.PROFILE}:
            from ouroboros.compatible_profiles import target_profile

            saved_address = profile_address(profile, row.get("base_url"))
            address = profile_address(profile, base_url)
            if not address or (masked and address != saved_address):
                if masked and saved_address and row.get("api_key"):
                    return json_error("This server's address changed since its key was saved. Enter its key again "
                                      "to list its models.", 400, code="masked_key_endpoint_changed")
                return json_error(row_error({**row, "base_url": base_url}) or "Enter the key for this Base URL", 400)
            if masked:
                api_key = str(row.get("api_key") or "").strip()
            if not api_key:
                return json_error("This Kimi connection needs its own key to list models", 400)
            base_url = address
            target = target_profile("openai-compatible", {"profile": profile, "base_url": base_url}.get, name)
        elif masked:
            from ouroboros.gateway.secret_rows import rehydrate_connections
            settings = skill_settings(load_settings)  # saved values as setup reads them, never our old mirrors
            if name:
                draft = {"kind": "openai-compatible", "name": name, "api_key": api_key}
                api_key = rehydrate_connections([draft], settings.get(CONNECTIONS_KEY))[0]["api_key"]
                saved_url = (find_row(connection_rows(settings.get(CONNECTIONS_KEY)), "openai-compatible", name) or {}).get("base_url")
            elif key_setting:
                api_key = str(settings.get(key_setting) or "").strip()
                saved_url = settings.get(_COMPATIBLE_PAIRS[key_setting])
            else:
                from ouroboros.llm_routing import resolve_target
                # Explicit discovery also works while the built-in source is off.
                settings[CONNECTIONS_KEY] = [row for row in connection_rows(settings.get(CONNECTIONS_KEY))
                                             if (row.get("kind"), row.get("name")) != ("openai-compatible", BUILTIN_CONNECTION)]
                builtin = resolve_target("openai-compatible::catalog", settings)  # its key and address only
                api_key, saved_url = builtin["api_key"], builtin.get("base_url")
            # Provider Test's endpoint identity (``_saved_secret_moved``): one key-to-address binding for both.
            if api_key and _endpoint_identity(saved_url) != _endpoint_identity(base_url):
                return json_error("This server's address changed since its key was saved. Enter its key again "
                                  "to list its models.", 400, code="masked_key_endpoint_changed")
        async with httpx.AsyncClient(timeout=10.0, **verify_kwargs()) as client:
            models = await _fetch_openai_compatible_model_catalog(
                client, "openai-compatible", "OpenAI-compatible", api_key, base_url, **({"target": target} if target else {})
            )
        model_ids = [parse_model_route(m["value"]).model for m in models if m.get("value")]
        return JSONResponse({"models": model_ids})
    except httpx.HTTPStatusError as e:
        return JSONResponse({"error": f"HTTP {e.response.status_code}"}, status_code=502)
    except Exception as e:
        return json_exception(e)


_PROVIDER_TEST_KNOWN_IDS: frozenset[str] = frozenset({
    "openrouter", "openai-compatible", *DIRECT_PROVIDER_DEFAULTS,
})


def _provider_test_model(provider_id: str, settings: dict, connection: str = "") -> str:
    """One deterministic runtime/default model of the kind, without catalog I/O, spelled
    on the connection under test (``connection`` '' = the built-in one). A route on that
    connection wins; a fixed provider serves the same ids on every key, while another
    compatible connection is another server with its own models (catalog discovery). The web search
    Model is no chat route: in its own grammar a bare id is OpenAI-native (``search_routes``)."""
    from ouroboros.composer_cognition import MAIN_CHAT_MODEL_KEY
    from ouroboros.model_slots import MODEL_ROLE_SETTINGS
    from ouroboros.route_choice import box_checked
    from ouroboros.settings_defaults import SETTINGS_DEFAULTS

    row = find_row(connection_rows(settings.get(CONNECTIONS_KEY)), provider_id, connection) if connection else None
    kimi = profile_of(row) in {kimi_code.PROFILE, kimi_payg.PROFILE}
    keys = (MAIN_CHAT_MODEL_KEY, *ACTIVE_MODEL_SETTING_KEYS) if kimi else ACTIVE_MODEL_SETTING_KEYS
    # A Kimi role with a local box is read on the lane its send takes (``route_choice.following_route``, the chain's one
    # box): checked is this computer's runtime, never this key; unchecked the network, where a `` (local)`` label is part
    # of the ID. The composer, Vision and Safety have no box: their label is their lane.
    pairs = (*MODEL_ROLE_SETTINGS.items(), ("fallback", "OUROBOROS_MODEL_FALLBACK"))  # the legacy chain shares its box
    boxes = {key: f"USE_LOCAL_{role.upper()}" for role, key in pairs if kimi}
    lanes = {key: box_checked(settings.get(box)) for key, box in boxes.items() if box in SETTINGS_DEFAULTS}
    # Only the fallback chains hold several IDs; the composer and each single role hold one complete ID, whose
    # printable characters (a comma too) are its own (``composer_cognition.normalize_model_choice``).
    chains = {MODEL_ROLE_SETTINGS["fallback"], "OUROBOROS_MODEL_FALLBACK"}
    routes = [route for key in keys if key != MODEL_ROLE_SETTINGS["websearch"]
              for route in (parse_model_route(text, use_local=lanes.get(key))
                            for text in ((str(settings.get(key, "") or "").split(",") if key in chains or not kimi
                                          else [str(settings.get(key, "") or "")])))
              if route.kind == provider_id and route.valid and route.model.strip()]
    own = [route for route in routes if route.connection == connection] or (
        _agent_test_routes(provider_id, settings, connection) if kimi else [])
    # Another key's route only where it proposes the same profile as the key under test: an OpenAI key on
    # Chat Completions never borrows a model its peer runs on Responses (``direct_provider_defaults``).
    profile = direct_provider_defaults(provider_id, settings, connection)
    shared = [] if provider_id == "openai-compatible" else [
        route for route in routes if direct_provider_defaults(provider_id, settings, route.connection) == profile]
    native = next((route.model.strip() for route in own or shared), "")
    if not native:
        default = OPENROUTER_DEFAULTS if provider_id == "openrouter" else profile  # its connection's own profile
        native = parse_model_route(str(default.get("main") or "").strip()).model.strip()
    return _api_model_value(connection_id(provider_id, connection), native)


def _agent_test_routes(provider_id: str, settings: dict, connection: str) -> list:
    """The first switched-on API Agent of a saved, switched-on list on this very key, read as dispatch reads it
    (``subagent_runtime.model_visible_subagent_catalog``, ``configured_actor_route``): a `` (local)`` target runs on
    this computer, never on the key; its target is one complete ID, commas included."""
    from ouroboros.configured_subagents import SOURCE_UNDECIDED, resolve_configured_subagents
    from ouroboros.route_spec import ROUTE_KIND_API_MODEL
    from ouroboros.subagent_runtime import configured_actor_route

    resolution = resolve_configured_subagents(settings)
    config = resolution.config if resolution.source != SOURCE_UNDECIDED else None
    for row in config.items if config is not None and config.enabled else ():
        if not row.enabled or row.route.kind != ROUTE_KIND_API_MODEL:
            continue
        model, local = configured_actor_route({"route": {"kind": row.route.kind, "target_id": row.route.target_id}}, {})
        route = parse_model_route(model, use_local=False)
        if not local and route.kind == provider_id and route.valid and route.model.strip() and route.connection == connection:
            return [route]
    return []


def _discover_provider_test_model(source_id: str, settings: dict) -> str:
    """Catalog discovery for the sole kind without a maintained default (a compatible connection)."""
    if parse_model_route(f"{source_id}::").kind != "openai-compatible":
        return ""

    from ouroboros.llm_probe import _target_is_configured
    from ouroboros.llm_routing import resolve_target
    if not _target_is_configured(resolve_target(f"{source_id}::catalog", settings=settings)):
        return ""

    async def load_first() -> str:
        loader = next((loader for source, loader in _provider_specs(settings) if source["id"] == source_id), None)
        if loader is None:
            return ""
        async with httpx.AsyncClient(timeout=httpx.Timeout(_CATALOG_HTTP_TIMEOUT_SEC), **verify_kwargs()) as client:
            items = await loader(client)
        return str((items[0] if items else {}).get("value") or "").strip()

    return asyncio.run(load_first())


QWENCLOUD_NO_MODEL = ("No model chosen: QwenCloud publishes no model list. In Models, choose this key and enter "
                      "a model ID such as qwen3.8-flash, then Test again")
# Test reads the saved Models, then the saved API Agents (``_provider_test_model``); the card states the charges.
KIMI_NO_MODEL = ("No model chosen: in Models or Agents, choose this {key} with a model ID such as {model}, then Test "
                 "again once that is saved (in setup: after Start Ouroboros)")


def _profile_test_refusal(provider_id: str, connection: str, settings: dict, model: str) -> dict | None:
    """Profiled Test needs a bound key and an explicit model on that row: never guess one from discovery."""
    row = find_row(connection_rows(settings.get(CONNECTIONS_KEY)), provider_id, connection) if connection else None
    if not (profile := profile_of(row)):
        return None
    if problem := row_error(row):
        return {"ok": False, "error": problem, "exception_type": "ProviderNotConfigured"}
    if not str(row.get("api_key") or "").strip():
        return {"ok": False, "error": "Provider is not configured", "exception_type": "ProviderNotConfigured"}
    reason = {
        qwencloud.PROFILE: QWENCLOUD_NO_MODEL,
        kimi_code.PROFILE: KIMI_NO_MODEL.format(key="Kimi Code membership key", model="k3.1-pro"),
        kimi_payg.PROFILE: KIMI_NO_MODEL.format(key="Kimi Open Platform key", model="kimi-k3.1-pro"),
    }[profile]
    return None if model else {"ok": False, "error": reason, "exception_type": "ModelNotChosen"}


def _provider_test_log(provider_id: str, model: str, result: dict, duration_ms: int) -> None:
    facts = redact_projection({
        "provider_id": provider_id,
        "model": model,
        "ok": bool(result.get("ok")),
        "error_category": str(result.get("error") or ""),
        "status_code": result.get("status_code"),
        "exception_type": str(result.get("exception_type") or ""),
        "duration_ms": duration_ms,
        **{key: result[key] for key in ("requested", "applied") if key in result},  # the tool test's forms
    }).value
    logger = log.info if facts.get("ok") else log.warning
    logger("provider_test result=%s", facts)


def _run_provider_test_with_settings(provider_id: str, settings: dict, connection: str = "") -> dict:
    """Run selection, optional discovery, client construction and one send."""
    from typing import get_args, get_type_hints
    from ouroboros.gateway.contracts import ProviderTestResponse
    from ouroboros.llm import LLMClient
    from ouroboros.llm_probe import controlled_probe_error

    started = time.perf_counter()
    model = ""
    try:
        model = _provider_test_model(provider_id, settings, connection)
        refused = _profile_test_refusal(provider_id, connection, settings, model)
        if not model and not refused:
            model = _discover_provider_test_model(connection_id(provider_id, connection), settings)
        if refused:
            result = {**refused, "status_code": None}
        elif not model:
            result = {
                "ok": False,
                "error": "Provider is not configured",
                "status_code": None,
                "exception_type": "ProviderNotConfigured",
            }
        else:
            result = LLMClient().probe_provider_readiness(model, settings=settings)
    except Exception as exc:
        result = controlled_probe_error(exc)
    duration_ms = int((time.perf_counter() - started) * 1000)
    _provider_test_log(provider_id, model, result, duration_ms)
    public = {"ok": bool(result.get("ok"))}
    if not public["ok"]:
        public["error"] = str(result.get("error") or "Model request failed")
    if result.get("caution"):  # the request went to a server that named no program: said whatever the outcome
        public["caution"] = str(result["caution"])
    if result.get("model"):  # a Kimi Test: the model ID its request named (llm_probe._tested_model)
        public["model"] = str(result["model"])
    withheld = get_args(get_args(get_type_hints(ProviderTestResponse, include_extras=True)["code"])[0])
    if not public["ok"] and result.get("code") in withheld:  # what kept a compatible send back
        public["code"] = result["code"]
    return public


def _run_provider_test(provider_id: str, overrides: dict[str, str], connection: str = "", key_setting: str = "",
                       *, connection_edit: str = "", draft_only: bool = False) -> dict:
    """Load and merge the request-local draft inside the worker thread.

    Test is the owner's explicit request, so a switched-off connection is tested too.
    A named edit overlays its saved row; an Add draft cannot use an occupied name.
    A new row tests the API a save would seed. A placeholder keeps the saved secret
    on existing rows, including built-ins. ``key_setting`` names the built-in compatible pair
    under test (``_pair_test_settings``). A kept secret reaches only its saved endpoint
    (``_saved_secret_moved``): before discovery and the probe, so nothing is sent."""
    from ouroboros.secret_masking import looks_masked_settings_secret

    if connection_edit or draft_only:
        from ouroboros.gateway.owner_settings import SettingsDocumentUnreadable, connection_edit_revision, settings_read_view
        from ouroboros.settings_integrity import settings_read_environ, skill_environ

        # Judge the shown binding on the same unmasked read that supplies the request-local draft.
        with settings_read_environ(skill_environ()):
            try:
                settings, document = settings_read_view(strict=True)
            except SettingsDocumentUnreadable:
                return {"error": "The current key could not be read. Read Settings again before testing.",
                        "code": "settings_unreadable", "_http_status": 409}
        if connection_edit and connection_edit != connection_edit_revision(document, connection_id(provider_id, connection), effective=settings):
            return {"error": "The key changed on another device. Read Settings again before testing.",
                    "code": "settings_changed_elsewhere", "_http_status": 409}
    else:
        settings = skill_settings(load_settings)  # Setup and earlier API clients use the current saved values
    before = dict(settings)  # the read a save of this draft would start from
    saved_rows = connection_rows(settings.get(CONNECTIONS_KEY))
    saved_row = find_row(saved_rows, provider_id, connection) if connection else None
    if draft_only and saved_row is not None:
        return {"error": "This test name is now in use. Enter a different name or reopen Add key.",
                "code": "draft_connection_occupied", "_http_status": 409}
    under_test = (provider_id, connection or BUILTIN_CONNECTION)
    rows = [row for row in saved_rows if not find_row((row,), *under_test)]  # the identity the readers match
    secrets = {field if connection else flat: flat for field, flat, secret in PROVIDER_KINDS[provider_id].fields if secret}
    if key_setting:  # the legacy pair's OPENAI_API_KEY is no field of this kind
        secrets[key_setting] = key_setting
    fresh = {value.strip() for key, value in overrides.items() if key in secrets and value.strip()
             and not looks_masked_settings_secret(secrets[key], value)}
    draft = {key: value.strip() for key, value in overrides.items()
             if not (key in secrets and looks_masked_settings_secret(secrets[key], value))}
    saved = {**settings, CONNECTIONS_KEY: [*rows, *([{**saved_row, "enabled": True}] if saved_row else [])]}
    if connection:
        row = {**(saved_row or {"kind": provider_id, "name": connection}), **draft, "enabled": True}
        rows.append(row)
        read = row.get
    else:
        if key_setting:  # the kept key's binding is the named pair's saved address, too
            saved, settings = _pair_test_settings(saved, {}, key_setting), _pair_test_settings(settings, draft, key_setting)
        else:
            settings = _builtin_test_settings(provider_id, settings, draft)
        read = lambda field: settings.get(PROVIDER_KINDS[provider_id].flat_key(field))  # noqa: E731
    unknown = {"region": "unknown MiniMax region", "plan": "unknown Z.ai plan", "api_surface": "unknown OpenAI API",
               "ollama_keep_alive": "unknown time to keep the model loaded"}
    problem = next((field for field in unknown if choice_error(provider_id, field, read(field))), "")
    if problem:
        return {"error": unknown[problem], "_http_status": 400}
    if connection and (wrong := profile_error(row.get("profile", ""))):  # its address: ``_profile_test_refusal``
        return {"error": wrong, "_http_status": 400}
    settings[CONNECTIONS_KEY] = rows
    seed_new_api_surfaces(settings, before)  # a draft not saved yet is tested on the API its save would store
    # A named pair is as ready as the runtime reads it: a legacy address without its key sends nothing.
    if key_setting and not compatible_endpoint_configured(lambda key: str(settings.get(key) or "").strip()):
        return {"ok": False, "error": "Provider is not configured"}
    moved = _saved_secret_moved(connection_id(provider_id, connection), saved, settings, fresh)
    profile = profile_of(saved_row)  # QwenCloud or Kimi (``compatible_profiles``): one rule for both
    if (not moved and profile and saved_row.get("api_key") and row.get("api_key") == saved_row["api_key"]
            and row["api_key"] not in fresh and profile_address(profile, saved_row.get("base_url"))
            and not profile_address(profile, row.get("base_url"))):
        # An address its profile refuses leaves resolve_target no draft binding to compare: the kept key stays put.
        moved = "This server's address changed since its key was saved. Enter its key again to test the new address."
    if moved:
        return {"error": moved, "code": "masked_key_endpoint_changed", "_http_status": 400}
    return _run_provider_test_with_settings(provider_id, settings, *((connection,) if connection else ()))


# Kinds whose endpoint the owner types; the others' endpoints are the vendor's own
# (a MiniMax region, Z.ai plan or OpenAI API picks among its closed set, ``choice_error``).
_ADDRESSED_KINDS = frozenset(kind for kind, spec in PROVIDER_KINDS.items() if spec.flat_key("base_url"))


def _endpoint_identity(base_url: object) -> tuple:
    """Where requests built on a base URL go. The OpenAI SDK and httpx (the GigaChat library)
    append each path after one enforced trailing slash and catalog reads strip it, so one
    trailing slash, case, a default port and dot segments change nothing. They append after
    a query too (the private compatible client composes before it, ``net_transport.openai_client_class``),
    and a catalog path lands inside a fragment, so a URL with either is the same endpoint only when
    spelled the same."""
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


def _sent_secrets(target: dict) -> list[str]:
    """The secrets a target's transport sends: its key, except that the GigaChat library
    refreshes its token with the authorization key whenever one is set, and only otherwise
    with ``user`` and ``password`` (``GigaChat._update_token``)."""
    def text(field: str) -> str:
        return str(target.get(field) or "").strip()

    if target.get("provider") == "gigachat" and not text("api_key"):
        return [text("password")] if text("user") and text("password") else []
    return [text("api_key")] if text("api_key") else []


def _same_endpoint(before: dict, target: dict) -> bool:
    """Where a kept key may go: the same endpoint, and for a profiled key also the same profile."""
    return (_endpoint_identity(before.get("base_url")) == _endpoint_identity(target.get("base_url"))
            and not key_move_profile(before, target))


def _saved_secret_moved(source_id: str, saved: dict, draft: dict, fresh: set[str]) -> str:
    """Why the draft would send a saved secret somewhere it was not saved for, or ''.

    Both sides resolve through the real route (``resolve_target``). A secret typed in
    this request may go anywhere; a kept one (omitted or masked) that the transport
    would send goes only to the same scheme, host, port and path with no weaker TLS
    check. Saving the new address remains the owner's way to move a saved key."""
    from ouroboros.llm_routing import resolve_target

    if parse_model_route(f"{source_id}::").kind not in _ADDRESSED_KINDS:
        return ""
    try:
        target = resolve_target(f"{source_id}::probe", draft)
    except Exception:
        return ""  # nothing can be sent without a target
    kept = [secret for secret in _sent_secrets(target) if secret not in fresh]
    if not kept or not str(target.get("base_url") or "").strip():
        return ""
    try:
        before = resolve_target(f"{source_id}::probe", saved)
    except Exception:
        before = {}
    if not _same_endpoint(before, target):
        return "This server's address changed since its key was saved. Enter its key again to test the new address."
    if before.get("verify_ssl_certs", True) and not target.get("verify_ssl_certs", True):
        return "Certificate checking was turned off since this key was saved. Enter its key again to test without it."
    return ""


def _pair_test_settings(settings: dict, overrides: dict[str, str], key_setting: str) -> dict:
    """Exactly the built-in compatible pair ``key_setting`` names, under the request's edits, the other pair
    blanked: the probe and the kept key's binding read that pair alone, as the runtime reads the pair a
    draft reaches (``compatible_endpoint``), with no historical fallback and no key from the other pair."""
    pair = (key_setting, _COMPATIBLE_PAIRS[key_setting])
    other = [key for item in _COMPATIBLE_PAIRS.items() if item != pair for key in item]
    carried = (*pair, *_COMPATIBLE_CHOICES)  # the key's own choices (its consent, Ollama's keep-alive) belong to either pair
    return {**settings, **{key: value for key, value in overrides.items() if key in carried}, **dict.fromkeys(other, "")}


def _builtin_test_settings(provider_id: str, settings: dict, overrides: dict[str, str]) -> dict:
    """The built-in connection's draft: flat-key overrides over the saved settings. A request
    without ``api_key_setting`` keeps this historical compatible resolution."""
    if provider_id == "openai-compatible":
        # No-edit requests retain the historical OPENAI_* fallback. An explicit
        # Clear on the dedicated card must not silently restore the corresponding
        # legacy value for this request-local probe.
        legacy_fallbacks = COMPATIBLE_LEGACY_PAIR
        if legacy_fallbacks.keys() & overrides.keys() and not any(
                str(settings.get(key, "") or "").strip() for key in legacy_fallbacks):
            # A legacy install has no dedicated compatible pair yet. Preserve the
            # saved half the owner did not edit while the other half is a draft.
            for dedicated_key, legacy_key in legacy_fallbacks.items():
                if dedicated_key not in overrides:
                    settings[dedicated_key] = str(settings.get(legacy_key, "") or "").strip()
        for dedicated_key, legacy_key in legacy_fallbacks.items():
            if dedicated_key in overrides and not overrides[dedicated_key].strip():
                settings[legacy_key] = ""
    settings.update({key: value.strip() for key, value in overrides.items()})
    return settings


async def api_provider_test(request: Request) -> JSONResponse:
    """Run one request-local, physically accounted completion probe."""
    try:
        body = await request.json()
    except Exception:
        return json_error("request body must be a JSON object", 400)
    if not isinstance(body, dict):
        return json_error("request body must be a JSON object", 400)
    # Executable gateway ABI (ABI-3, Q7=A): ProviderTestRequest schema gate.
    from ouroboros.gateway.contracts import ProviderTestRequest
    from ouroboros.gateway.schema import validate_ingress

    schema_errors = validate_ingress(body, ProviderTestRequest)
    if schema_errors:
        return json_error(
            f"invalid request body: {schema_errors[0]}", 400,
            schema_errors=schema_errors[:8],
        )
    provider_id = str(body.get("provider_id", "") or "").strip()
    if not provider_id:
        return json_error("provider_id is required", 400)
    if provider_id not in _PROVIDER_TEST_KNOWN_IDS:
        return json_error("unknown provider id", 400)
    # A named connection is tested with its row's draft fields; the built-in one with flat keys.
    connection = str(body.get("connection") or "").strip()
    connection = "" if connection == BUILTIN_CONNECTION else connection
    if connection and not parse_model_route(f"{provider_id}@{connection}::").valid:
        return json_error("connection must be a name of 1-32 lowercase letters, digits, '-' or '_'", 400)
    revision = body.get("connection_edit", "")
    draft_only = body.get("draft_only", False)
    if draft_only and (not connection or "connection_edit" in body):
        return json_error("draft_only needs an unsaved named connection, without connection_edit", 400)
    if "connection_edit" in body:
        from ouroboros.gateway.owner_settings import connection_condition_valid

        if not connection_condition_valid(revision) or revision.partition("#")[0] != connection_id(provider_id, connection):
            return json_error("connection_edit must name the connection being tested", 400)

    # The built-in compatible pair a draft reaches, named by its key setting; absent = the historical resolution.
    key_setting = str(body.get("api_key_setting") or "")
    if key_setting and (provider_id != "openai-compatible" or connection or key_setting not in _COMPATIBLE_PAIRS):
        return json_error(f"api_key_setting must be {' or '.join(_COMPATIBLE_PAIRS)}, for the built-in "
                          "OpenAI-compatible pair only", 400)

    overrides = body.get("overrides")
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, dict):
        return json_error("overrides must be an object", 400)
    # Only the tested connection's own fields (and its named pair's): another kind's key never rides this probe.
    allowed = {field if connection else flat for field, flat, _secret in PROVIDER_KINDS[provider_id].fields}
    allowed.update(("profile",) if connection and provider_id == "openai-compatible" else ())  # a QwenCloud draft's
    allowed.update((key_setting, _COMPATIBLE_PAIRS[key_setting]) if key_setting else ())
    unknown = sorted(str(key) for key in overrides if str(key) not in allowed)
    if unknown:
        return json_error(f"unsupported override keys: {', '.join(unknown)}", 400)
    if any(not isinstance(value, str) for value in overrides.values()):
        return json_error("override values must be strings", 400)
    # A dedicated address selects the dedicated pair, a blank one the legacy pair: the request names that one.
    if key_setting and _DEDICATED_URL in overrides and bool(overrides[_DEDICATED_URL].strip()) != (key_setting == _DEDICATED_KEY):
        return json_error(f"api_key_setting names the pair this draft reaches: {_DEDICATED_KEY} with a "
                          f"{_DEDICATED_URL}, else {COMPATIBLE_LEGACY_PAIR[_DEDICATED_KEY]}", 400)

    result = await asyncio.to_thread(
        _run_provider_test,
        provider_id,
        {str(key): value for key, value in overrides.items()},
        *((connection,) if connection else ("", key_setting) if key_setting else ()),
        **({"connection_edit": revision} if revision else {}),
        **({"draft_only": True} if draft_only else {}),
    )
    status_code = int(result.pop("_http_status", 200))
    return JSONResponse(result, status_code=status_code)


async def api_local_model_install_runtime(request: Request) -> JSONResponse:
    """Install in the background, optionally starting the model this request named after a verified install."""
    try:
        from ouroboros.deployment_policy import body_replacement_refusal
        from ouroboros.gateway.owner_settings import MANAGED_BY_DEPLOYMENT
        from ouroboros.local_model import LaunchUnderway, get_manager, missing_repo_filename

        # pip writes into the interpreter this server runs: a managed deployment's administrator provisions it.
        if refusal := body_replacement_refusal():
            return json_error(refusal, 403, code=MANAGED_BY_DEPLOYMENT)
        body = await request_json_or(request, {})  # an empty body installs only
        if body is None:
            return json_error("Invalid local model settings: expected an object", 400)
        try:
            launch = _local_start_fields(body["start_after_install"]) if "start_after_install" in body else None
        except ValueError as exc:
            return json_error(f"Invalid local model settings: {exc}", 400)
        if launch and not launch["source"]:
            launch = None
        # A start it could never make is refused before pip runs, as its own Start would refuse it after.
        if launch and (refusal := missing_repo_filename(launch["source"], launch["filename"])):
            return json_error(f"Invalid local model settings: {refusal}", 400)
        try:
            taken = get_manager().install_runtime(launch)
        except LaunchUnderway as underway:
            return json_error(str(underway), 409)
        return JSONResponse({"status": "installing" if taken else "already_installing"})
    except Exception as e:
        return json_exception(e)
