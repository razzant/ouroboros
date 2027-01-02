"""Asks the catalogs of OpenRouter and the engine what a route accepts, such as which effort.

Route capability metadata and the per-call effort disclosure slot.

A route's capabilities are discovered, not declared: OpenRouter model metadata
answers what a model accepts, and an exact route's own rejections are adapted by
request-wire recovery (``request_wire_recovery``), never by model-global learning.
This module owns the catalogue caches and the per-call effort disclosure slot.
Claudexor metadata discovery and requested-model admission use the engine's
negotiated declaration, without inventing a model row or a capability claim.
"""


from __future__ import annotations

import contextvars
import json
import logging
import pathlib
import threading
import time
from typing import Any, Dict, Optional

from ouroboros.claudexor_daemon import read_owned_gateway
from ouroboros.gateways.claudexor import ClaudexorUnavailable, operation_query_supported


# The moved warnings keep the logger identity they were emitted under.
log = logging.getLogger("ouroboros.llm")

# Effort clamp/projection disclosure slot: a ContextVar isolates concurrent calls
# (same isolation contract as the reasoning pin note).
_EFFORT_CLAMP_CVAR = contextvars.ContextVar("ouroboros_effort_clamp_note", default=None)


_OPTIONAL_SAMPLING_PARAMS = ("temperature", "top_p", "top_k")


# Optional intent catalogue metadata may report unsupported (``_build_remote_kwargs``).
_OPTIONAL_DROPPABLE_PARAMS = _OPTIONAL_SAMPLING_PARAMS + (
    "response_format", "reasoning_effort", "output_config", "thinking",
)


def _catalog_path(drive_root: Any) -> pathlib.Path:
    """The catalogue one clean OpenRouter /models answer recorded for every process of the install."""
    return pathlib.Path(drive_root) / "state" / "openrouter_models.json"


def _records_prices() -> bool:
    try:
        return any(isinstance(row, dict) and isinstance(row.get("pricing"), dict)
                   for row in recorded_openrouter_catalog()[0].values())
    except Exception:
        return False


def _records_media() -> bool:
    """Whether a live read of this version left the public catalog's fresh video, audio and file input statements."""
    from ouroboros.vision_routing import catalog_states_media

    try:
        return catalog_states_media("openrouter", "https://openrouter.ai/api/v1")
    except Exception:
        return False


def recorded_openrouter_catalog() -> tuple[dict, str]:
    """Read the host's dated catalogue without fetching or asserting freshness.

    Suggestions can name old observations; capability adoption still checks its TTL.
    Both readers share this parser and the canonical installation root.
    """
    from ouroboros.capability_evidence import canonical_evidence_root
    from ouroboros.utils import json_snapshot

    try:
        record = json_snapshot(_catalog_path(canonical_evidence_root())) or {}
        models, observed = record.get("models"), str(record.get("observed_at") or "")
        if isinstance(models, dict):
            return {str(mid): row for mid, row in models.items() if isinstance(row, dict)}, observed
    except Exception:
        log.debug("The recorded OpenRouter catalogue is unreadable", exc_info=True)
    return {}, ""


def read_optional_operations(read) -> list:
    """An unreadable successful catalog supplies no optional flags. Propagate HTTP and transport failures."""
    try:
        return read()
    except ClaudexorUnavailable as exc:
        if exc.code != "malformed_response" or not 200 <= exc.status_code < 300:
            raise
        return []


def metadata_gateway(engine: str = "", *, timeout_sec: float | None = None):
    """The engine a metadata read asks: the named remote engine (attached when needed), else the owned one."""
    if engine:
        from ouroboros import remote_engines

        return remote_engines.gateway(engine, timeout_sec=timeout_sec)
    return read_owned_gateway(**({} if timeout_sec is None else {"timeout_sec": timeout_sec}))


def turn_engine_identity(gateway) -> str:
    """The engine identity shared by live-turn and inline-input proofs; empty for the owned engine."""
    ref = getattr(gateway, "engine_ref", None)
    if not (isinstance(ref, dict) and ref.get("kind") == "remote"):
        return ""
    keys = ("connection", "ssh_host", "engine_home", "store", "principal")
    return json.dumps([str(ref.get(key) or "") for key in keys])


def model_catalog(source: str, credential_profile_id: str | None = None, *,
                  requested_model: str | None = None, timeout_sec: float | None = None, engine: str = "",
                  for_dispatch: bool = False) -> dict:
    """Metadata-only transport under one connect, negotiation and read budget; the capability
    evidence owner interprets the envelope. An elapsed budget reads nothing more. ``engine`` names
    the remote engine whose catalog answers (``remote_engines``), "" the owned one. An operation catalog
    the engine answered unreadably (``malformed_response``) declares no ``includeAdmission``: the exact
    model is read by membership as from an engine without it; every other negotiation failure propagates.
    ``includeModelLimits``, declared apart from it, lets the rows state the limits an earlier answer gave."""
    started = time.monotonic()
    gateway = metadata_gateway(engine, timeout_sec=timeout_sec)

    def budget() -> dict:
        if timeout_sec is None:
            return {}
        remaining = timeout_sec - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError("Model metadata observation deadline elapsed")
        return {"timeout_sec": remaining}

    try:
        hint = {"requested_model": requested_model} if requested_model is not None else {}
        if requested_model is not None:
            operations = read_optional_operations(lambda: gateway.operations(**budget()))
            if operation_query_supported(operations, method="GET", path="/v2/model-sources/:id/models",
                                         name="includeAdmission", value="true"):
                hint["include_admission"] = True
                if for_dispatch and not engine:
                    from ouroboros.claudexor_credit_dispatch import approval_for_send

                    approval = approval_for_send(gateway, source, requested_model, credential_profile_id or "",
                        operations=operations, require_eligible=True, timeout_sec=budget().get("timeout_sec", 3.0))
                    if approval is not None:
                        hint["credit_client"] = approval["client"]
            if operation_query_supported(operations, method="GET", path="/v2/model-sources/:id/models",
                                         name="includeModelLimits", value="true"):
                hint["include_model_limits"] = True
        from ouroboros import claudexor_model_source as claude

        def read_catalog():
            return gateway.list_source_models(source, credential_profile_id, **hint, **budget())

        return claude.catalog_with_cache_options(engine, gateway, read_catalog) if source == claude.SOURCE_ID else read_catalog()
    finally:
        gateway.close()


def catalog_admits_model(catalog: dict, model: str) -> bool:
    """An exact engine admission permits an attempt, without inventing a model row.

    Older engines retain membership semantics. Source/account/freshness binding
    belongs to the caller; this is neither entitlement nor generation evidence.
    """
    admission = catalog.get("admission")
    return (any(isinstance(row, dict) and row.get("id") == model for row in catalog.get("models", []))
            or (isinstance(admission, dict) and admission.get("requestedModel") == model
                and admission.get("inventoryAbsence") == "advisory"))


def normalize_reasoning_effort(value: str, default: str = "medium") -> str:
    # v6.57.0: the accepted set is the EFFORT_SCALE SSOT (config.py), so adding a
    # tier (e.g. `max`) happens in one place. Imported lazily to avoid a config
    # import cycle at module load.
    try:
        from ouroboros.config import EFFORT_SCALE as _SCALE
        allowed = set(_SCALE)
    except Exception:
        allowed = {"none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"}
    v = str(value or "").strip().lower()
    return v if v in allowed else default


class _CapabilityPolicyMixin:
    """Capability metadata and the per-call disclosure slots."""

    # Missing capabilities mean "unknown": keep kwargs instead of stripping them.
    _SUPPORTED_PARAMS_CACHE: Dict[str, set] = {}

    _SUPPORTED_PARAMS_FETCHED: bool = False

    # Did the one-shot /models fetch actually reach OpenRouter (HTTP 200 + parse)?
    # Distinguishes a provider OUTAGE from a route with no metadata, so Capability
    # Evidence can mark STATUS_FAILED (transient) vs STATUS_UNPROBEABLE (v6.33.0 P4).
    _CAPABILITIES_FETCH_OK: bool = False

    # OpenRouter-reported context window per model id (provider_metadata evidence).
    _CONTEXT_LENGTH_CACHE: Dict[str, int] = {}
    _CONTEXT_LENGTH_OBSERVED_AT: str = ""
    # When this process's last /models read failed: for the failed-evidence TTL that one failure
    # answers every reader (the window, the output limit, every route) instead of another read.
    _CAPABILITIES_FAILED_AT: str = ""
    # One /models read at a time in a process; a reader that waited takes the answer of the read it waited for.
    _CATALOGUE_READ = threading.Lock()
    _CATALOGUE_READS: int = 0

    @classmethod
    def _fetch_openrouter_capabilities(cls) -> None:
        """Populate the catalogue caches from OpenRouter /models; a clean answer is recorded for
        every process (``state/openrouter_models.json``). A read that failed within the
        failed-evidence TTL answers instead: one attempt per process, not one per reader. Reads run one
        at a time and only a finished read sets these flags: a reader that arrives while one is in flight
        waits for it and takes its answer, never a failure that has not happened nor a second GET."""
        from ouroboros.capability_evidence import _FAILED_TTL_SEC, _age_seconds

        finished = cls._CATALOGUE_READS
        with cls._CATALOGUE_READ:
            if cls._CATALOGUE_READS != finished:
                return
            if cls._CAPABILITIES_FAILED_AT and _age_seconds(cls._CAPABILITIES_FAILED_AT) <= _FAILED_TTL_SEC:
                cls._SUPPORTED_PARAMS_FETCHED, cls._CAPABILITIES_FETCH_OK = True, False  # that failure answers this reader
                return
            try:
                cls._read_openrouter_catalogue()
            finally:
                cls._CATALOGUE_READS += 1

    @classmethod
    def _read_openrouter_catalogue(cls) -> None:
        """One GET of OpenRouter /models, under ``_CATALOGUE_READ``: the caches, the evidence and the record."""
        from ouroboros.utils import utc_now_iso

        def failed() -> None:  # non-200 or transport: this failure answers every reader for the TTL
            cls._SUPPORTED_PARAMS_FETCHED, cls._CAPABILITIES_FETCH_OK = True, False
            cls._CAPABILITIES_FAILED_AT = utc_now_iso()

        try:
            import requests
            # 5s, not 15s: this fetch sits on the synchronous capability-probe path
            # behind the max-context-mode gate (settings save / max toggle); a slow
            # probe must fail-closed quickly, never hang the save (v6.33.0 WS4).
            from ouroboros.net_transport import requests_verify_kwargs
            resp = requests.get(
                "https://openrouter.ai/api/v1/models",
                timeout=5,
                **requests_verify_kwargs(),
            )
            if resp.status_code != 200:
                log.debug(
                    "OpenRouter /models returned %d; supported_parameters cache empty",
                    resp.status_code,
                )
                failed()
                return
            from ouroboros.provider_models import catalog_row_model_id, model_catalog_rows
            rows = model_catalog_rows(resp.json())
            from ouroboros.response_limits import record_catalog_limits
            from ouroboros.capability_evidence import canonical_evidence_root
            # Finish parsing every row before replacing evidence from the last successful read.
            parameters, context_lengths, recorded, limits = {}, {}, {}, []
            for m in rows:
                mid = catalog_row_model_id(m)
                sp = m.get("supported_parameters")
                if mid and isinstance(sp, list) and sp:
                    parameters[mid] = set(sp)
                    recorded.setdefault(mid, {})["supported_parameters"] = sorted(str(name) for name in sp)
                # Context window (provider_metadata Capability Evidence source).
                cl = m.get("context_length")
                if mid and not isinstance(cl, bool) and isinstance(cl, (int, float)) and cl > 0:
                    context_lengths[mid] = recorded.setdefault(mid, {})["context_length"] = int(cl)
                if mid and isinstance(m.get("pricing"), dict):  # the tariff a display reads without a fetch (``llm_pricing``)
                    recorded.setdefault(mid, {})["pricing"] = m["pricing"]
                tp = m.get("top_provider")
                if tp is None or isinstance(tp, dict):  # a malformed value keeps the maximum recorded before
                    limits.append((mid, (tp or {}).get("max_completion_tokens")))
            record_catalog_limits(canonical_evidence_root(), limits, provider="openrouter",
                base_url="https://openrouter.ai/api/v1", field="top_provider.max_completion_tokens", source="OpenRouter")
            cls._SUPPORTED_PARAMS_CACHE.update(parameters)
            cls._CONTEXT_LENGTH_CACHE, cls._CONTEXT_LENGTH_OBSERVED_AT = context_lengths, utc_now_iso()
            # Image input is a fact about this exact route: one parser, stored
            # under the OpenRouter route scope with this response's time, so any
            # process (a worker, a cold VLM child) reads it without a fetch.
            from ouroboros.vision_routing import record_catalog_image_input

            record_catalog_image_input("openrouter", "https://openrouter.ai/api/v1", rows,
                                       source="OpenRouter /models")
            cls._SUPPORTED_PARAMS_FETCHED = cls._CAPABILITIES_FETCH_OK = True  # reached the provider, parsed it
            cls._CAPABILITIES_FAILED_AT = ""
        except Exception:
            log.debug("Failed to fetch OpenRouter model capabilities", exc_info=True)
            failed()
            return
        try:  # the record is a cache of this answer: its loss costs another process one GET
            from ouroboros.capability_evidence import canonical_evidence_root
            from ouroboros.utils import atomic_write_json

            atomic_write_json(_catalog_path(canonical_evidence_root()),
                              {"observed_at": cls._CONTEXT_LENGTH_OBSERVED_AT, "models": recorded})
        except OSError:
            log.debug("Failed to record the OpenRouter catalogue", exc_info=True)

    @classmethod
    def _adopt_recorded_catalog(cls) -> bool:
        """Adopt the catalogue a process recorded while it is within the confirmed-evidence TTL:
        the caches, date and success its fetch left, without a GET. A model it lacks stays unknown."""
        from ouroboros.capability_evidence import _CONFIRMED_TTL_SEC, _age_seconds

        try:
            models, observed = recorded_openrouter_catalog()
            if not observed or _age_seconds(observed) > _CONFIRMED_TTL_SEC:
                return False
            params = {mid: {str(name) for name in row["supported_parameters"]} for mid, row in models.items()
                      if isinstance(row.get("supported_parameters"), list) and row["supported_parameters"]}
            lengths = {mid: row["context_length"] for mid, row in models.items()
                       if type(row.get("context_length")) is int and row["context_length"] > 0}
        except Exception:
            log.debug("The recorded OpenRouter catalogue is unreadable", exc_info=True)
            return False
        cls._SUPPORTED_PARAMS_CACHE.update(params)
        cls._CONTEXT_LENGTH_CACHE, cls._CONTEXT_LENGTH_OBSERVED_AT = lengths, observed
        cls._SUPPORTED_PARAMS_FETCHED = cls._CAPABILITIES_FETCH_OK = True
        return True

    @classmethod
    def prefetch_openrouter_catalog(cls) -> None:
        """At boot, off every turn: observe the catalogue unless a process recorded a current one with its prices and
        this version's input-modality statements (a record from before prices were kept, or one whose read predates
        the video, audio and file input evidence, is observed once more)."""
        adopted = cls._adopt_recorded_catalog()
        if not adopted or not _records_prices() or not _records_media():
            cls._fetch_openrouter_capabilities()
            if adopted and not cls._CAPABILITIES_FETCH_OK:
                cls._adopt_recorded_catalog()  # a failed extra read keeps the record it had adopted

    @classmethod
    def metadata_fetch_attempted_and_failed(cls) -> bool:
        """True when the one-shot OpenRouter /models fetch RAN but did not succeed
        (non-200 or transport error) — i.e. the provider was unreachable, distinct
        from 'not fetched yet'. Capability Evidence uses this to record STATUS_FAILED
        (a transient outage) instead of STATUS_UNPROBEABLE (no metadata source)."""
        return bool(cls._SUPPORTED_PARAMS_FETCHED and not cls._CAPABILITIES_FETCH_OK)

    @classmethod
    def _get_supported_parameters(cls, model_id: str) -> Optional[set]:
        """Supported parameter names, or None when unknown (no stripping): what this process or
        the recorded catalogue holds. A request never waits for the network (unknown, not denied)."""
        if not cls._SUPPORTED_PARAMS_FETCHED:
            cls._adopt_recorded_catalog()
        return cls._SUPPORTED_PARAMS_CACHE.get(model_id)

    @classmethod
    def openrouter_context_length(cls, model_id: str, *, allow_fetch: bool = True) -> int:
        """Read the catalog (a recorded one first); with fetching allowed, observe an absent model or
        refresh expired evidence."""
        from ouroboros.capability_evidence import _age_seconds, _CONFIRMED_TTL_SEC

        mid = str(model_id or "")
        if not cls._SUPPORTED_PARAMS_FETCHED or _age_seconds(cls._CONTEXT_LENGTH_OBSERVED_AT) > _CONFIRMED_TTL_SEC:
            cls._adopt_recorded_catalog()
        needs_fetch = (not cls._SUPPORTED_PARAMS_FETCHED) or (
            allow_fetch and (not cls._CAPABILITIES_FETCH_OK or mid not in cls._CONTEXT_LENGTH_CACHE
                            or _age_seconds(cls._CONTEXT_LENGTH_OBSERVED_AT) > _CONFIRMED_TTL_SEC)
        )
        if allow_fetch and needs_fetch:
            cls._fetch_openrouter_capabilities()
        return int(cls._CONTEXT_LENGTH_CACHE.get(mid, 0) or 0)

    def _pop_thread_disclosure(self, slot: str) -> Optional[Dict[str, Any]]:
        """Take and clear the disclosure staged in thread-local ``slot`` for THIS
        thread's call; these slots stage before or at send (pin and effort
        notes: ContextVar)."""
        tls = getattr(self, slot, None)
        pending = getattr(tls, "pending", None) if tls is not None else None
        if tls is not None:
            tls.pending = None
        return pending if isinstance(pending, dict) else None

    def _pop_effort_clamp_disclosure(self) -> Optional[Dict[str, Any]]:
        """The pending clamp record for THIS call's context."""
        pending = _EFFORT_CLAMP_CVAR.get()
        _EFFORT_CLAMP_CVAR.set(None)
        return pending if isinstance(pending, dict) else None
