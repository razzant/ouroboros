"""Settings reads and writes, owner controls, model previews and review pool."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import pathlib
import socket
import sys
from typing import Any, Dict, List, Optional

from starlette.requests import Request
from starlette.responses import JSONResponse

from ouroboros import search_sources
from ouroboros.config import (
    DATA_DIR,
    SAVED_CHOICE_SETTINGS,
    SETTINGS_DEFAULTS as _SETTINGS_DEFAULTS,
    apply_settings_to_env as _apply_settings_to_env,
    coerce_settings_raw, resolve_port_file,
)
from ouroboros.config import ENDPOINT_AUTHORED_SETTINGS as _ENDPOINT_AUTHORED_SETTINGS
from ouroboros.config import ENDPOINT_WRITTEN_SETTINGS as _ENDPOINT_WRITTEN_SETTINGS, ENDPOINT_WRITERS as _ENDPOINT_WRITERS
from ouroboros.deployment_policy import choice_refusal
from ouroboros.gateway._helpers import json_error, json_exception, request_drive_root, request_json_or
from ouroboros.gateway.owner_settings import (
    MANAGED_BY_DEPLOYMENT,
    UNDO_FIELD,
    CommitBoundary, DecidedSettings,
    SettingsDocumentBusy,
    SettingsPreconditionFailed, settings_write_refusal, read_retained_tiers,
    OWNER_SETTING_WRITERS,
    settings_receipt, settings_read_view, settings_in_place_of, setting_tokens, settings_unset_keys,
    connection_revisions, normalize_budget_patch, settings_roster_error, settings_writer_fields, undo_shape_error, month_refusal, settle_month,
    _CONTEXT_MODE_KEYS,
    _owner_audit,
    _owner_read_settings_raw,
    _owner_update_settings,
    _owner_write_settings,
    settings_document_mutation,
    owner_write_guard,
    post_commit_failure_response,
    record_context_mode_change, record_settings_change,
    settings_document_digest,
    unsaved_error,
)
from ouroboros.platform_layer import is_container_env
from ouroboros.provider_connections import (
    canonical_builtin_consent, connection_references, connections_meta, launch_connection_ids,
    routing_rule_error, seed_new_api_surfaces,
)
from ouroboros.remote_placement import (
    AGENT_FAST, AGENT_REVISIONS, COMPUTERS_KEY, PLACEMENT_KEYS, agent_catalog_view, agent_fast_status,
    agent_processing_revisions, carry_legacy_computers, placement_save_error,
)
from ouroboros.provider_models import CONNECTIONS_KEY, clean_key, normalize_builtin_choices
from ouroboros.gateway.secret_rows import (
    ConnectionSecretIdentityAmbiguous, MCPSecretIdentityAmbiguous, InvalidSettingsList, LaunchRowsChanged,
    mask_connections, persist_list_edits, read_list_edits,
    mask_mcp_servers as _mask_mcp_servers_payload,
    rehydrate_mcp_servers as _rehydrate_mcp_servers_payload,  # noqa: F401 — compatibility facade
)
from ouroboros.secret_masking import is_custom_secret_setting_key, looks_masked_settings_secret, mask_settings_secret
from ouroboros.server_runtime import (
    MODEL_SLOT_KEYS, apply_runtime_provider_defaults, automatic_catalog, has_startup_ready_provider,
    main_connection_choice, repropose_unedited_catalog, repropose_unedited_slots, settings_read_catalog,
)
from ouroboros.settings_launch_inputs import without_unset
from ouroboros.settings_setup_contract import SECRET_SETTING_KEYS, build_setup_contract
log = logging.getLogger(__name__)
DEFAULT_PORT = int(os.environ.get("OUROBOROS_SERVER_PORT", "8765"))


def _trust_nonlocal_bind_without_password_enabled() -> bool:
    raw = os.environ.get("OUROBOROS_TRUST_NONLOCAL_BIND_WITHOUT_PASSWORD", "")
    return str(raw or "").strip().lower() in {"1", "true", "yes", "on"}


def _build_network_meta(bind_host: str, bind_port: int) -> dict:
    """Build /api/settings network metadata."""
    from ouroboros.server_auth import get_network_auth_startup_warning, is_loopback_host
    # Strip IPv6 brackets before loopback classification.
    unbracketed = bind_host[1:-1] if bind_host.startswith("[") and bind_host.endswith("]") else bind_host
    loopback = is_loopback_host(unbracketed)
    if loopback:
        return {
            "bind_host": bind_host,
            "bind_port": bind_port,
            "lan_ip": "",
            "reachability": "loopback_only",
            "recommended_url": "",
            "warning": "Server is bound to localhost — not accessible from other devices.",
        }
    wildcard = bind_host in ("0.0.0.0", "")
    if wildcard:
        lan_ip = ""
        if not is_container_env():
            # The LAN IP via the UDP socket trick; no packet is sent.
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                    s.connect(("192.0.2.1", 80))  # RFC 5737 TEST-NET-1, no packet sent
                    lan_ip = s.getsockname()[0]
            except OSError:
                lan_ip = ""
    elif bind_host in ("::", "[::]"):
        # AF_INET startup cannot advertise an IPv6 wildcard LAN IP reliably.
        lan_ip = ""
    else:
        # Use unbracketed form so URL construction can re-bracket IPv6 uniformly.
        lan_ip = unbracketed

    auth_warning = get_network_auth_startup_warning(bind_host, shown=True) or ""
    if lan_ip:
        host_in_url = f"[{lan_ip}]" if ":" in lan_ip else lan_ip
        reachability = "lan_reachable"
        recommended_url = f"http://{host_in_url}:{bind_port}"
        warning = auth_warning
    else:
        reachability = "host_ip_unknown"
        recommended_url = f"http://your-host-ip:{bind_port}"
        warning = " ".join(
            part for part in [
                "Could not detect LAN IP automatically." if wildcard else "",
                auth_warning,
            ]
            if part
        )
    return {
        "bind_host": bind_host,
        "bind_port": bind_port,
        "lan_ip": lan_ip,
        "reachability": reachability,
        "recommended_url": recommended_url,
        "warning": warning,
    }


def _build_policy_state(settings: Dict[str, Any], *, raw: dict | None, unreadable: bool,
                        environ: dict | None = None) -> dict:
    """Project configured versus process-effective owner policy for Settings UI.

    Persisted values are the pending choices.  Runtime access is boot-bound; Supervisor is hot-reloaded for the
    next task through the existing settings path.  The projection deliberately carries no authority and writes no
    second state record.  A managed deployment adds what its policy file fixes (``deployment``; the values above
    already read under it). A package reports who updates it, including under a deployment policy.
    """
    from ouroboros import config as _config
    from ouroboros.deployment_policy import PACKAGED_BODY, body_status, policy_state
    from ouroboros.launch_roots import packaged_body
    from ouroboros.safety_config import supervisor_settings_view

    configured_access = _config.normalize_runtime_mode(
        settings.get("OUROBOROS_RUNTIME_MODE"))
    effective_access = _config.get_runtime_mode()
    running_task_snapshot = bool(_has_started_agent_tasks())
    return {
        "access": {
            "configured": configured_access,
            "effective": effective_access,
            "current_process": effective_access,
            "next_task": configured_access,
            "restart_required": configured_access != effective_access,
            "applies": "restart",
        },
        **supervisor_settings_view(settings, raw=raw, unreadable=unreadable,
                                  running=running_task_snapshot, environ=environ),
        "running_task_snapshot": running_task_snapshot,
        **({"deployment": _with_requirement_states(deployment)} if (deployment := policy_state()) is not None else {}),
        **({PACKAGED_BODY: body_status()} if packaged_body() else {}),
    }


def _with_requirement_states(deployment: dict) -> dict:
    """The required extensions as this server process observes them (``deployment_extensions.state_rows``)."""
    if deployment.get("extensions"):
        from ouroboros.config import DATA_DIR
        from ouroboros.deployment_extensions import state_rows

        deployment["extensions"] = {**deployment["extensions"], "required": state_rows(DATA_DIR)}
    return deployment


def _build_restart_state(settings: Dict[str, Any]) -> dict:
    """Compare saved intent with component-owned inputs, never os.environ."""
    from ouroboros.config import get_runtime_mode, normalize_runtime_mode
    from ouroboros.local_model import get_manager, local_model_settings
    from ouroboros.server_process import applied_restart_settings, applied_server_host_source

    applied = applied_restart_settings()
    desired = {key: settings.get(key, _SETTINGS_DEFAULTS.get(key, ""))
               for key in _RESTART_REQUIRED_KEYS if key not in local_model_settings({})}
    from ouroboros.deployment_policy import effective_value

    applied["OUROBOROS_RUNTIME_MODE"] = get_runtime_mode()  # a shadowed raw choice the policy caps restarts nothing
    desired["OUROBOROS_RUNTIME_MODE"] = effective_value("OUROBOROS_RUNTIME_MODE", normalize_runtime_mode(settings.get("OUROBOROS_RUNTIME_MODE")))
    pending = []
    for key, value in desired.items():
        if key not in applied:
            continue
        actual = applied[key]
        if key == "OUROBOROS_SKILLS_REPO_PATH":
            value = str(pathlib.Path(str(value).strip()).expanduser()) if str(value).strip() else ""
            actual = str(pathlib.Path(str(actual).strip()).expanduser()) if str(actual).strip() else ""
        if str(value).strip() != str(actual).strip():
            pending.append(key)
    unknown = sorted(set(desired) - set(applied))
    host_key = "OUROBOROS_SERVER_HOST"
    host_source = applied_server_host_source(DATA_DIR)
    source_unknown = []
    host_summary = ""
    if host_key in pending and host_source != "settings":
        pending.remove(host_key)
        if host_source in {"environment", "cli"}:
            host_summary = " Saved server host differs from the running listener; launch configuration overrides this setting."
        else:
            source_unknown.append(host_key)
            host_summary = (" Saved server host differs from the running listener. This launcher did not report "
                            "whether a launch override controls the next start; Restart may apply the saved host.")
    local = get_manager().settings_application(settings)
    summary = f"Restart Ouroboros to apply {len(pending)} saved setting(s)." if pending else ""
    if unknown:
        summary += f" Application state is not reported for {len(unknown)} runtime setting(s)."
    summary += host_summary
    return {"restart_required": bool(pending), "restart_keys": sorted(pending),
            "restart_source_unknown_keys": source_unknown, "unknown_keys": unknown,
            "local_model": local, "summary": summary.strip(),
            "running": {key: applied[key] for key in pending}}


from ouroboros.settings_scales import (
    LOCAL_FALLBACK_ONLY_KEY, RESTART_REQUIRED_SETTINGS as _RESTART_REQUIRED_KEYS, setting_effect,
)


def _effect_buckets(all_changed: list) -> tuple:
    """Keep the legacy live/later flags; per-row timing comes from the same label function."""
    return ([key for key in all_changed if setting_effect(key) in {"now", "next_call"}],
            [key for key in all_changed if setting_effect(key) in {"next_task", "next_task_engine", "next_wake"}])


def _merge_settings_payload(current: Dict[str, Any], body: Dict[str, Any],
                            authored: Optional[set] = None, masked: Optional[set] = None) -> Dict[str, Any]:
    """Apply the request's choices and record which keys they actually author (#5044)."""
    from ouroboros.config import get_runtime_mode, normalize_context_mode
    from ouroboros.gateway.owner_authorship import EXPLICIT_EMPTY_CHOICES
    from ouroboros.runtime_mode_policy import runtime_mode_at_least
    from ouroboros.settings_defaults import EXPLICIT_BLANK_KEYS

    skipped = {"if_unchanged", "unset", "OUROBOROS_CONTEXT_MODE_AUTO_LOW"} | _ENDPOINT_AUTHORED_SETTINGS | _ENDPOINT_WRITTEN_SETTINGS
    if not runtime_mode_at_least(get_runtime_mode(), "cyber_pro"):
        skipped |= OWNER_SETTING_WRITERS.keys()
    choices = {}
    for key, value in body.items():
        if key in skipped:
            continue
        custom = key not in _SETTINGS_DEFAULTS
        if custom:
            key = str(key or "").strip().upper()
            if not is_custom_secret_setting_key(key, known_setting_keys=_SETTINGS_DEFAULTS):
                continue  # even a wrong-case spelling of a built-in key is not a custom key
        if (custom or key in SECRET_SETTING_KEYS) and looks_masked_settings_secret(key, value, current=current.get(key)):
            if masked is not None and value != current.get(key):
                masked.add(key)  # a replacement the server would keep as an echo, even if the page shows another mask
            continue
        # Keep legacy blanks on disk; a newly chosen local/default mode must actually override the launch mode.
        if value is None or isinstance(value, str) and not value.strip():
            value = EXPLICIT_EMPTY_CHOICES.get(key, "" if key in EXPLICIT_BLANK_KEYS else value)
        elif key == search_sources.SOURCE_KEY and isinstance(value, str) and search_sources.is_skill_source(source := value.strip()):
            value = source
        choices[key] = clean_key(key, value)
    if "OUROBOROS_CONTEXT_MODE" in choices:
        choices["OUROBOROS_CONTEXT_MODE"] = normalize_context_mode(choices["OUROBOROS_CONTEXT_MODE"])
        choices["OUROBOROS_CONTEXT_MODE_AUTO_LOW"] = "false"
    merged = {**current, **choices}
    canonical_builtin_consent(merged, choices)
    if authored is not None:
        authored.update(choices)
        authored.update(key for key, value in merged.items() if key not in current or current[key] != value)
    return merged


def _current_bind_host(request: Request) -> str:
    return str(getattr(getattr(request.app, "state", None), "bind_host", "") or "")


def _port_file(request: Request) -> pathlib.Path:
    configured = getattr(getattr(request.app, "state", None), "port_file", None)
    return pathlib.Path(configured) if configured is not None else resolve_port_file(DATA_DIR)


def _default_port(request: Request) -> int:
    return int(getattr(getattr(request.app, "state", None), "default_port", DEFAULT_PORT) or DEFAULT_PORT)


def _start_supervisor_if_needed_for_request(request: Request, settings: dict) -> bool:
    callback = getattr(getattr(request.app, "state", None), "start_supervisor_if_needed", None)
    return bool(callback(settings)) if callable(callback) else False


def _has_running_agent_tasks() -> bool:
    # Known pre-existing residual: PENDING/RUNNING are read without the queue
    # lock, so a task mid-handoff (removed from PENDING, not yet in RUNNING)
    # can be invisible to one snapshot. The context-mode guard tolerates it —
    # the read races the supervisor thread with or without any settings lock.
    try:
        from supervisor.workers import PENDING

        return bool(PENDING) or _has_started_agent_tasks()
    except Exception:
        return False


def _has_started_agent_tasks() -> bool:
    """STARTED tasks only — the ones the snapshot boundary actually binds.

    A queued-but-unstarted task re-reads settings in ``handle_task``, so warning
    that it "keeps the previous configuration" would be false; ``PENDING`` is
    deliberately excluded (unlike ``_has_running_agent_tasks``, whose callers
    gate on any outstanding work). Registry inspection includes native turns
    without constructing an actor merely to answer a status question."""
    try:
        import supervisor.workers as _workers
        if _workers.RUNNING:
            return True
        from supervisor.active_activity import get_direct_activity_registry

        return bool(get_direct_activity_registry().snapshot())
    except Exception:
        return False


async def _run_settings_writer(fn: Any, context: Any, body: Any) -> JSONResponse:
    """Run one settings WRITER endpoint body off the event loop, bounded.

    All writers, including onboarding, share the bounded ``settings_document_mutation`` lock.
    Allow one wait and one held episode. A timeout leaves the uncancellable worker to finish
    (even post-commit effects) and returns 503 ``settings_save_timeout`` with ``saved: null``.
    Other writers still waiting for the lock report 503 ``settings_busy`` on their own timeout.
    """
    from ouroboros import remote_recipients
    from ouroboros.config import get_settings_document_lock_timeout_sec
    from ouroboros.gateway.onboarding_host import _reset_interrupted_response
    from ouroboros.gateway.owner_authorship import fast_bind_error

    if (refusal := _reset_interrupted_response(context, settings_write=True)) is not None:
        return refusal
    if error := fast_bind_error(body):
        return unsaved_error(error, 400)

    bound_sec = get_settings_document_lock_timeout_sec()
    field = remote_recipients.CONFIRMATION_FIELD  # the owner's answer about a server engine, beside any writer door
    try:
        answer = remote_recipients.normalize_answer(body.get(field) if isinstance(body, dict) else None)
    except ValueError as exc:
        return unsaved_error(str(exc), 400, code="recipient_confirmation_invalid")
    body = settings_writer_fields(body)
    # The body runs in its own task so a timeout of the WAIT can be told apart from a
    # TimeoutError raised BY the body (asyncio.TimeoutError is the builtin on 3.11+).
    with remote_recipients.owner_answer(answer):  # the task copies it: the writer's thread judges with it
        episode = asyncio.ensure_future(asyncio.to_thread(fn, context, body))
    try:
        return await asyncio.wait_for(asyncio.shield(episode), timeout=2 * bound_sec)
    except SettingsDocumentBusy as exc:
        return unsaved_error(str(exc), 503, code="settings_busy")
    except (asyncio.TimeoutError, TimeoutError):
        if episode.done():
            # The body FINISHED: it raised (re-raised here as an ordinary failure), or its
            # result landed in the tick the timer fired — ``wait_for`` abandons the shield one
            # tick before reading it — and a finished save is answered, not thrown away.
            return episode.result()
        log.warning(
            "Settings writer %s did not answer within %ss; its thread keeps running",
            getattr(fn, "__name__", fn), 2 * bound_sec,
        )
        return json_error(
            f"the settings save is still running in the server after {2 * bound_sec}s "
            "and was left to finish on its own; open Settings again to see what landed",
            503, code="settings_save_timeout", saved=None,
        )


@owner_write_guard
async def api_owner_runtime_mode(request: Request) -> JSONResponse:
    """Persist the owner-selected runtime mode for the next boot."""
    body = await request_json_or(request, {})
    # Off the event loop, under the document lock (held inside): a slow
    # generic save must not be able to freeze the loop THROUGH this
    # endpoint's synchronous lock acquisition.
    return await _run_settings_writer(_api_owner_runtime_mode_sync, request, body)


def _api_owner_runtime_mode_sync(request: Request, body: Any) -> JSONResponse:
    from ouroboros import config as _config

    raw_mode = str((body or {}).get("mode") or "").strip().lower()
    if raw_mode not in set(_config.VALID_RUNTIME_MODES):
        return unsaved_error("'mode' must be one of: light, advanced, pro, cyber_pro", 400)
    if refusal := choice_refusal("OUROBOROS_RUNTIME_MODE", raw_mode):  # even when the document already says so
        return unsaved_error(refusal, 403, code=MANAGED_BY_DEPLOYMENT)
    # The digest is taken BEFORE the read that decides, so a write landing between the two is refused rather than
    # silently reverted by this request's write; it decides on the mode the next boot reads, never the bare default.
    digest = settings_document_digest()
    _owner_read_settings_raw(document_out=(document := {}))
    previous_mode = _config.normalize_runtime_mode(settings_in_place_of(document).get("OUROBOROS_RUNTIME_MODE"))
    active_mode = _config.get_runtime_mode()
    next_mode = _config.normalize_runtime_mode(raw_mode)
    restart_required = active_mode != next_mode
    request.app.state.first_restart = ""  # Access is chosen again: setup's own restart is no longer offered
    changes = {}
    if next_mode != previous_mode:
        # A no-change POST must not rewrite settings.json: the rewrite raced a
        # concurrent generic save (last-writer-wins over a stale read) for zero
        # information gain. The audit and the response stay identical either way.
        def _set_runtime_mode(current: Dict[str, Any]) -> Dict[str, Any]:
            current["OUROBOROS_RUNTIME_MODE"] = next_mode
            return current

        # Under the seam-wide document lock, because a threaded generic save may
        # be mid read-merge-write on the same document. The transform's own read
        # happens inside the settings lock, so there is no second stale read to
        # refresh here; the digest keeps this request's PRE-lock decision bound to
        # the document that decision was taken from.
        with settings_document_mutation():
            changes = _owner_update_settings(_set_runtime_mode, digest)
    _owner_audit(
        request,
        "runtime_mode",
        {
            "runtime_mode": next_mode,
            "previous_runtime_mode": previous_mode,
            "active_runtime_mode": active_mode,
            "restart_required": restart_required,
        },
    )
    return JSONResponse({
        "ok": True,
        "runtime_mode": next_mode,
        "restart_required": restart_required,
        **settings_receipt(changes),
    })


@owner_write_guard
async def api_owner_auto_grant(request: Request) -> JSONResponse:
    """Persist the owner auto-grant toggle outside generic settings writes."""
    body = await request_json_or(request, {})
    # Off the event loop, under the document lock (held inside): a slow
    # generic save must not be able to freeze the loop THROUGH this
    # endpoint's synchronous lock acquisition.
    return await _run_settings_writer(_api_owner_auto_grant_sync, request, body)


def _api_owner_auto_grant_sync(request: Request, body: Any) -> JSONResponse:
    from ouroboros.config import apply_settings_to_env

    if not isinstance(body, dict) or not isinstance(body.get("enabled"), bool):
        return unsaved_error("'enabled' must be a boolean", 400)
    enabled = bool(body.get("enabled"))
    fields = {"OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS": "true" if enabled else "false"}

    # No digest: this endpoint decides nothing from the stored document — the body
    # carries the whole decision — so refusing a concurrent unrelated write would
    # cost the owner a retry and buy nothing.
    def _set_auto_grant(current: Dict[str, Any]) -> Dict[str, Any]:
        current.update(fields)
        return current

    with settings_document_mutation():
        changes = _owner_update_settings(_set_auto_grant)
        # Projected under the SAME lock as the commit: released first, two
        # writers can commit A->B and project B->A, stranding the live
        # environment on the loser's value.
        apply_settings_to_env(fields, keys=fields)
    _owner_audit(request, "auto_grant", {"enabled": enabled})
    return JSONResponse({"ok": True, "enabled": enabled, **settings_receipt(changes)})


def _active_main_route(
    settings: Dict[str, Any],
    *,
    model_override: str = "",
    use_local_override: Optional[bool] = None,
) -> Dict[str, Any]:
    """(provider, model, base_url, use_local) for the active main model route.

    ``model_override`` / ``use_local_override`` let the task loop probe the ACTUAL
    active route at point-of-use (CW2) — a per-task ``switch_model`` / model override
    or a mid-loop local-route change — rather than only the settings-derived route."""
    from ouroboros import config as _config
    from ouroboros.provider_models import capability_base_url, provider_for_model

    model = str(model_override or settings.get("OUROBOROS_MODEL") or _config.SETTINGS_DEFAULTS.get("OUROBOROS_MODEL") or "").strip()
    # CW7 (v6.34.0): honour the USE_LOCAL_MAIN routing setting — a local-routed main
    # lane must report provider='local' so the Max gate consults the local n_ctx
    # (Capability Evidence local-health) instead of the remote OUROBOROS_MODEL metadata.
    use_local_main = str(settings.get("USE_LOCAL_MAIN") or "").strip().lower() in ("1", "true", "yes", "on")
    use_local = use_local_main or model.endswith(" (local)")  # without a stated lane a legacy label still means local
    if use_local_override is not None:
        use_local = bool(use_local_override)
    if use_local:
        return {"provider": "local", "model": model, "base_url": capability_base_url(model, settings), "use_local": True}
    # A network lane reads the id as its send does: a trailing label is model text there, the endpoint the send's.
    return {"provider": provider_for_model(model, use_local=False), "model": model,
            "base_url": capability_base_url(model, settings, use_local=False), "use_local": False}


def _unrecognised_review_models(models: Any) -> list:
    """Review-slot model ids the provider catalog does not know (evidence-based).

    An OpenRouter-routed id that is ABSENT from a SUCCESSFULLY fetched OpenRouter
    catalog is reported loudly: a truncated slot value (e.g. ``-5``) otherwise looks
    valid on save and only surfaces later as three waves of ``400 <id> is not a valid
    model ID``, which destroys the review quorum. Nothing is rejected or rewritten —
    the fetch may be unavailable, so this is a WARNING, never a save gate.

    Only an id the public catalog speaks for is judged: a named connection's, and the built-in
    connection's while it sends to the public API. A gateway there may serve ids the catalog omits."""
    try:
        from ouroboros.llm import LLMClient
        from ouroboros.openrouter_attribution import is_public_openrouter_api, openrouter_connection_base_url
        from ouroboros.provider_models import parse_model_route

        candidates = [str(m or "").strip() for m in (models or []) if str(m or "").strip()]
        routes = {m: parse_model_route(m) for m in candidates}
        # The catalog lists native ids; ``openrouter[@name]::`` spells the same model on a key.
        openrouter = {m: route.model for m, route in routes.items() if route.kind == "openrouter"
                      and is_public_openrouter_api(openrouter_connection_base_url(route.connection))}
        if not openrouter:
            return []
        LLMClient.openrouter_context_length(next(iter(openrouter.values())), allow_fetch=True)
        if not getattr(LLMClient, "_CAPABILITIES_FETCH_OK", False):
            return []  # no authoritative catalog -> cannot claim anything is unknown
        known = getattr(LLMClient, "_CONTEXT_LENGTH_CACHE", {}) or {}
        return [m for m, native in openrouter.items() if native not in known]
    except Exception:
        return []


REVIEW_LANES_KEY = "OUROBOROS_REVIEWER_SLOTS"
ALLOW_EMPTY_REVIEW_POOL = "allow_empty_review_pool"


def _catalog_document(raw: Any) -> Dict[str, Any]:
    """The stored catalog as a plain object for display and price facts ({} when
    unreadable); whether it is VALID is package A's judgement (``review_pool_state``)."""
    try:
        payload = json.loads(raw) if isinstance(raw, str) and raw.strip() else raw
    except ValueError:
        payload = None
    payload = payload if isinstance(payload, dict) else {}
    items = payload.get("items") if isinstance(payload.get("items"), list) else []
    return {**payload, "items": [item for item in items if isinstance(item, dict)]}


def _candidate_pool_api_models(settings: Dict[str, Any]) -> list:
    """Provider model ids of the API rows marked Reviewer (a session target is a route spec)."""
    rows = _catalog_document(settings.get("OUROBOROS_SUBAGENTS"))["items"]
    return [str(row["route"].get("target_id") or "") for row in rows
            if row.get("review_eligible") is True and isinstance(row.get("route"), dict)
            and row["route"].get("kind") == "api_model"]


def review_pool_save_judgement(raw: Any, stored: Dict[str, Any], *, allow_empty: bool) -> str:
    """The empty-pool rule of a catalog save ('' = acceptable). It judges only a save that
    CHANGES the catalog a Settings read showed (``settings_read_catalog``: the stored one, else
    the unsaved candidate, whose pool was already the install's) or retires stored review
    lanes, so no pool empties silently; ``allow_empty_review_pool`` confirms one."""
    from ouroboros.configured_subagents import canonical_subagents

    posted = canonical_subagents(raw)
    if allow_empty or (posted == canonical_subagents(settings_read_catalog(agent_catalog_view(stored)))
                       and not str(stored.get(REVIEW_LANES_KEY) or "").strip()):
        return ""
    from ouroboros.reviewer_slot_config import review_pool_save_error

    return review_pool_save_error(posted, allow_empty=False)


def _review_pool_costs(items: list) -> Dict[str, Dict[str, Any]]:
    """The price of every catalog row. A session, or a model call through a subscription,
    uses a seat and time; an API row's price is what one review by that row actually cost
    (``review_price_reader``: the median of its recent reviews on its model, with their count and
    range), the number ``## Review`` shows for its seat; a row without history stays unknown."""
    from ouroboros.provider_models import provider_for_model, review_model_uses_local
    from ouroboros.review_price import SKILL_USAGE_CATEGORY, review_price_reader

    costs, price_of = {}, review_price_reader(DATA_DIR, publish=False)
    for item in items:
        row_id, route = str(item.get("subagent_id") or ""), item.get("route") or {}
        target = str(route.get("target_id") or "")
        seat = route.get("kind") == "agent_session" or provider_for_model(target) == "claudexor"
        if seat or not target:
            costs[row_id] = {"usd_per_review": None, "basis": "subscription_seat" if seat else "unknown"}
            continue
        if review_model_uses_local(target):
            costs[row_id] = {"usd_per_review": 0.0, "basis": "local_route"}
            continue
        price, skill_price = price_of(row_id, target), price_of(row_id, target, SKILL_USAGE_CATEGORY)
        unknown = {"usd_per_review": None, "basis": "unknown"}
        costs[row_id] = price.as_cost() if price else unknown.copy()
        if price or skill_price:
            costs[row_id]["skill_review"] = skill_price.as_cost() if skill_price else unknown
    return costs


def review_pool_rows(items: list, slots: list, handles: Dict[str, str],
                     last_executions: Dict[str, Any], costs: Dict[str, Dict[str, Any]]) -> tuple:
    """(pool, excluded) of ``GET /api/review-pool``: pool slots in catalog order, each joined with its row's facts."""
    from ouroboros.route_spec import ROUTE_KIND_AGENT_SESSION, ROUTE_KIND_API_MODEL, RouteSpec, model_named_effort

    by_id = {str(item.get("subagent_id") or ""): item for item in items}
    pool = []
    for slot in slots:
        row_id = str(getattr(slot, "subagent_id", "") or getattr(slot, "slot_id", "") or "")
        item = by_id.get(row_id, {})
        route = item.get("route") or {}
        target = str(route.get("target_id") or "")
        session = route.get("kind") == ROUTE_KIND_AGENT_SESSION
        named = model_named_effort(RouteSpec(ROUTE_KIND_AGENT_SESSION if session else ROUTE_KIND_API_MODEL, target))
        pool.append({
            "subagent_id": row_id, "handle": handles.get(row_id, row_id),
            "route": {"kind": str(route.get("kind") or ""), "target_id": target,
                      "credential_profile_id": str(route.get("credential_profile_id") or "")},
            "effort": str(getattr(slot, "effort", "") or ""),
            # Who decides the level with no order: the model name, the owner's pin, or Auto (the range's top).
            "effort_source": "model_name" if named else ("pin" if item.get("effort") else "auto"),
            "delivery": "session" if session else ("packet" if item.get("delivery") == "packet" else "native"),
            "processing_preference": str(item.get("processing_preference") or ""),
            "access": str(item.get("access") or ("full" if session else "")),
            "enabled": item.get("enabled") is not False, "review_eligible": True,
            "minted_from": str(item.get("minted_from") or ""),
            "cost": costs.get(row_id) or {"usd_per_review": None, "basis": "unknown"}, "last_execution": last_executions.get(row_id),
        })
    pooled = {row["subagent_id"] for row in pool}
    excluded = [{"subagent_id": row_id, "reason": "row_disabled"} for row_id, item in by_id.items()
                if item.get("review_eligible") is True and item.get("enabled") is False and row_id not in pooled]
    return pool, excluded


def review_pool_payload(snapshot: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The body of ``GET /api/review-pool`` (contract §1.4) for one settings snapshot; ``row_costs`` prices
    every catalog row (an unmarked row shows its price too); ``migration`` is the lanes-to-pool receipt deciding
    THIS document: ``{snapshot, reported, trigger, outcome: converted|factory|error, error, source: document|
    environment|error|history}``; ``pool_without_credentials``: pool rows whose model has no credentials here."""
    from ouroboros import config as _config
    from ouroboros.configured_subagents import MAX_CONFIGURED_SUBAGENTS, SUBAGENTS_SETTING, parse_configured_subagents, roster_handles
    from ouroboros.provider_models import model_has_credentials_in_settings
    from ouroboros.review_pool_receipts import document_as_read
    from ouroboros.reviewer_slot_config import public_slot_executions, review_pool_slots, review_pool_state, reviewer_slot_last_executions
    from ouroboros.server_maintenance import review_pool_migration_payload
    from ouroboros.settings_integrity import SettingsDocumentUnknown, runtime_catalog_settings

    try:
        env, unknown = dict(runtime_catalog_settings() if snapshot is None else snapshot), ""
    except SettingsDocumentUnknown as exc:  # the pool is unknown, never the defaults' empty or factory one
        env, unknown = {}, f"{SUBAGENTS_SETTING} is unknown: {exc}"
    # The receipt is judged against the settings DOCUMENT as the read seam leaves it, not the settings the pool
    # runs from: those merge the environment, which decides only whether its own catalog runs in place of the
    # minted rows (VD3-06). The retained lanes never return to the runtime configuration here.
    settings_document = env if snapshot is not None else document_as_read(_config.SETTINGS_PATH, env)
    raw = str(agent_catalog_view(env).get(SUBAGENTS_SETTING) or "")
    document = _catalog_document(raw)
    items = document["items"]
    payload: Dict[str, Any] = {
        "limits": {"rows": MAX_CONFIGURED_SUBAGENTS},
        "catalog": {"present": bool(raw.strip()), "enabled": bool(raw.strip()) and document.get("enabled") is not False,
                    "rows": len(items), "eligible": sum(1 for item in items if item.get("review_eligible") is True)},
        "pool": [], "excluded": [], "last_executions": public_slot_executions(reviewer_slot_last_executions()), "row_costs": {},
        "config_error": "", "migration": review_pool_migration_payload(env, document=settings_document),
        "pool_without_credentials": [],
    }
    state = review_pool_state(raw)
    try:
        if unknown or state.get("state") == "error":
            raise ValueError(unknown or str(state.get("error") or "the review pool could not be read"))
        # The catalog's pool rows: an empty pool's Main seat is no catalog row (Settings says it).
        slots = [slot for slot in review_pool_slots(env) if slot.subagent_id]
        handles = roster_handles(parse_configured_subagents(raw), env) if items else {}
    except ValueError as exc:
        payload["config_error"] = str(exc)
        return payload
    payload["row_costs"] = _review_pool_costs(items)
    payload["pool"], payload["excluded"] = review_pool_rows(
        items, slots, handles, payload["last_executions"], payload["row_costs"])
    payload["pool_without_credentials"] = [row["subagent_id"] for row in payload["pool"]  # seats log in themselves
                                           if row["cost"]["basis"] != "subscription_seat"
                                           and not model_has_credentials_in_settings(row["route"]["target_id"], env)]
    return payload


@owner_write_guard
async def api_owner_context_mode(request: Request) -> JSONResponse:
    """Persist the owner-selected working context mode.

    Ordinary modes use this owner path; Cyber can also author a generic save.
    The choice applies to subsequent tasks, so no restart is required.
    """
    body = await request_json_or(request, {})
    # Off the event loop, under the document lock (held inside): a slow
    # generic save must not be able to freeze the loop THROUGH this
    # endpoint's synchronous lock acquisition.
    return await _run_settings_writer(_api_owner_context_mode_sync, request, body)


def _api_owner_context_mode_sync(request: Request, body: Any) -> JSONResponse:
    from ouroboros import config as _config
    from ouroboros.composer_cognition import main_cognition, request_project_id, update_project_cognition
    from ouroboros.utils import utc_now_iso

    if not isinstance(body, dict):
        return unsaved_error("JSON body must be an object.", 400)
    raw_mode = str((body or {}).get("mode") or "").strip().lower()
    from ouroboros.context_mode_compat import VALID_CONTEXT_MODES

    if raw_mode not in set(VALID_CONTEXT_MODES):
        return unsaved_error("'mode' must be one of: " + ", ".join(VALID_CONTEXT_MODES), 400)
    next_mode = _config.normalize_context_mode(raw_mode)
    try:
        project_id = request_project_id(body)
    except ValueError as exc:
        return unsaved_error(str(exc), 400)

    def _set_context_mode(current: Dict[str, Any]) -> Dict[str, Any]:
        current["OUROBOROS_CONTEXT_MODE"] = next_mode
        # The retired marker survives one compatibility window only as explicit false
        # provenance, so a stored Low carries owner intent while a bare forwarded env
        # Low remains owner Max for the owner's own working window.
        current["OUROBOROS_CONTEXT_MODE_AUTO_LOW"] = "false"
        return current

    with settings_document_mutation():
        if project_id:
            try:
                old, cognition = update_project_cognition(request_drive_root(request), project_id, context_mode=next_mode)
            except ValueError as exc:
                return unsaved_error(str(exc), 404, code="project_unavailable")
            previous_mode = old["context_mode"]
            receipt = {"changes": {"OUROBOROS_CONTEXT_MODE": {"old": previous_mode, "new": cognition["context_mode"]}}}
        else:
            previous_mode = main_cognition()["context_mode"]
            digest = settings_document_digest()
            changes = _owner_update_settings(_set_context_mode, digest,
                                   authored_keys=_CONTEXT_MODE_KEYS, allow_context_lowering=True)
            receipt = settings_receipt(changes)
            _config.apply_settings_to_env(_set_context_mode({}), keys=_CONTEXT_MODE_KEYS)
            cognition = main_cognition()
        committed_at = utc_now_iso()  # the receipt is dated by its commit, inside the lock, not by its later send
    record_context_mode_change(request, project_id, next_mode, previous_mode, cognition["context_mode"], at=committed_at)
    return JSONResponse({"ok": True, "project_id": project_id, "context_mode": next_mode, "cognition": cognition, **receipt})


def _capability_ack_base_url(provider: str, model: str, body: dict, *, output: bool) -> str:
    """If no OpenRouter URL is named, resolve the connection's current dispatch endpoint."""
    base_url = str(body.get("base_url") or "").strip()
    if provider.strip().lower() != "openrouter":
        return base_url
    from ouroboros.openrouter_attribution import normalized_openrouter_api_base, openrouter_capability_base_url

    if not base_url:
        from ouroboros.llm_attempt import ConnectionUnavailable
        from ouroboros.llm_routing import resolve_target

        try:
            target = resolve_target(model)
        except ConnectionUnavailable as exc:
            raise ValueError("OpenRouter connection is unavailable; refresh the selected route") from exc
        if target.get("provider") != "openrouter":
            raise ValueError("OpenRouter acknowledgement must name an OpenRouter model")
        base_url = target["capability_route"]["dispatch_base_url"]
    if not normalized_openrouter_api_base(base_url):
        raise ValueError("OpenRouter acknowledgement requires a valid API endpoint")
    return base_url if output else openrouter_capability_base_url(base_url)


async def api_acknowledge_capability(request: Request) -> JSONResponse:
    """Acknowledge a context window or response maximum for an exact route.
    Provider, model, endpoint and applicable headers/options bind the assertion;
    headless acknowledgements need the same fingerprint, never repo-wide trust.

    Context and output acknowledgements have independent records and timestamps.
    They write the evidence store, never settings.json, so this endpoint deliberately
    has no ``owner_write_guard`` or settings lock and cannot answer ``settings_locked``."""
    body = await request_json_or(request, {})
    provider = str((body or {}).get("provider") or "").strip()
    model = str((body or {}).get("model") or "").strip()
    if not provider or not model:
        return json_error("'provider' and 'model' are required", 400)
    if "max_output_tokens" in (body or {}):
        from ouroboros.response_limits import record_response_ack
        try:
            base_url = _capability_ack_base_url(provider, model, body, output=True)
            record = await asyncio.to_thread(record_response_ack, request_drive_root(request),
                provider=provider, model=model, base_url=base_url,
                options=body.get("options"), max_output_tokens=body["max_output_tokens"],
                expected_route_fp=str(body.get("route_fp") or ""))
            _owner_audit(request, "response_cap_ack", record)
            return JSONResponse({"ok": True, "ack": record})
        except OSError as exc:  # a store that is busy, not read or not written: nothing saved or audited, said as JSON
            return json_exception(exc)
        except (ValueError, TypeError) as exc:
            return json_error(str(exc), 400)
    try:
        window_tokens = int(body.get("window_tokens", -1))
    except (TypeError, ValueError):
        window_tokens = -1
    if window_tokens < 0:
        return json_error("'window_tokens' must be a non-negative integer", 400)
    try:
        from ouroboros.capability_evidence import record_owner_ack, revoke_owner_ack, route_fingerprint
        route = dict(provider=provider, model=model, base_url=_capability_ack_base_url(provider, model, body, output=False),
                     headers=body.get("headers") if isinstance(body.get("headers"), dict) else None,
                     options=body.get("options") if isinstance(body.get("options"), dict) else None)
        fp = route_fingerprint(**route)
        if body.get("route_fp") and body["route_fp"] != fp:
            raise ValueError("Capability acknowledgement route changed; refresh it")
        if window_tokens == 0:
            removed = await asyncio.to_thread(revoke_owner_ack, request_drive_root(request), fp, **route)
            record = {"route_fp": fp, "window_tokens": 0, "removed": removed}
        else:
            record = await asyncio.to_thread(record_owner_ack, request_drive_root(request), **route,
                window_tokens=window_tokens, note=str(body.get("note") or ""), expected_route_fp=fp)
        _owner_audit(request, "capability_ack", {"route_fp": record.get("route_fp"), "window_tokens": window_tokens, "model": model})
        return JSONResponse({"ok": True, "ack": record})
    except Exception as exc:  # the store's own refusal is an ``OSError`` before it is a ``ValueError``
        return json_error(str(exc), 400) if isinstance(exc, ValueError) and not isinstance(exc, OSError) else json_exception(exc)


async def api_review_pool(request: Request) -> JSONResponse:
    """GET /api/review-pool — the review pool as Settings → Agents shows it.

    The pool is the enabled catalog rows marked Reviewer, in catalog order, each
    with its effective effort and delivery, its per-review price, and what it
    REALLY ran as last time. A catalog that cannot be read comes back as a typed
    ``config_error`` with an empty pool instead of a 500: the page renders the
    error beside the editor that can fix it. A cold price lookup can scan the
    local usage ledger, so the read runs off the event loop.
    """
    try:
        return JSONResponse(await asyncio.to_thread(review_pool_payload))
    except Exception as exc:
        return json_exception(exc)


_NO_STORE = {"Cache-Control": "no-store"}


def _main_memory_budget_response(drive_root) -> JSONResponse:
    from ouroboros.memory_budget import measure_main_memory_budget
    from ouroboros.provider_connections import recorded_role_fast
    from ouroboros.safety_config import SUPERVISOR_AXES

    before = {}
    settings, document = settings_read_view(snapshot_out=before)
    if before.get("unreadable"):
        return JSONResponse({"status": "unavailable", "reason": "settings_unavailable"}, headers=_NO_STORE)
    settings, _, _ = apply_runtime_provider_defaults(settings)
    # The page matches these with ``_meta.tokens`` of the settings it shows: a figure never names another revision.
    tokens = setting_tokens(document, tuple(key for key in settings if key not in SUPERVISOR_AXES),
                            raw=before.get("raw"), effective=settings, fast=recorded_role_fast(before.get("stamp")))
    result = measure_main_memory_budget(settings, drive_root)
    after = {}
    settings_read_view(snapshot_out=after)
    if before != after:
        result = {"status": "unavailable", "reason": "settings_changed"}
    return JSONResponse({**result, "settings_tokens": tokens}, headers=_NO_STORE)


async def api_settings_get(request: Request) -> JSONResponse:
    """The whole response — read, projections, both preview starts — is built in a worker thread, as the
    save body is: a slow read behind a file writer must not hold the loop. A pure read: nothing to unwind."""
    if request.query_params.get("main_memory_budget") == "1":
        return await asyncio.to_thread(_main_memory_budget_response, request_drive_root(request))
    return await asyncio.to_thread(_settings_get_response, request)


def _settings_get_response(request: Request) -> JSONResponse:
    from ouroboros.safety_config import SUPERVISOR_AXES, supervisor_process_inputs
    from ouroboros.provider_connections import recorded_revisions, recorded_role_fast

    preview = any(request.query_params.get(name) == "1" for name in ("websearch_preview", "response_limit_preview"))
    snapshot = {}
    coverage_inputs, coverage_stable = {}, False
    if preview:
        settings, document = settings_read_view()
    else:
        # Only a change to Safety's process inputs needs a retry. The descriptor names the document we read.
        coverage_inputs = supervisor_process_inputs()
        for _ in range(2):
            settings, document = settings_read_view(snapshot_out=snapshot)
            observed = supervisor_process_inputs()
            coverage_stable = observed == coverage_inputs
            coverage_inputs = observed
            if coverage_stable:
                break
    settings, _, _ = apply_runtime_provider_defaults(settings)
    if request.query_params.get("websearch_preview") == "1":
        from ouroboros.search_routes import resolve_web_search_route
        return JSONResponse(resolve_web_search_route(settings=settings, preview=True,
            backend=request.query_params.get("backend"), model=request.query_params.get("model")))
    if request.query_params.get("response_limit_preview") == "1":
        from ouroboros.response_limits import response_limit_preview
        try:
            window = int(request.query_params["window"]) if "window" in request.query_params else None
            if window is not None and window < 0:
                raise ValueError
        except ValueError:
            return json_error("'window' must be a non-negative integer", 400)
        route = _active_main_route(settings, model_override=request.query_params.get("model", ""),
            use_local_override=request.query_params.get("local") == "true")
        try:
            return JSONResponse(response_limit_preview(request_drive_root(request), route,
                account=request.query_params.get("account", ""), settings=settings,
                role=request.query_params.get("role", "main"), window=window,
                window_from=request.query_params.get("window_from", ""), window_account=request.query_params.get("window_account", "")))
        except ValueError as exc:
            return json_error(str(exc), 400)
    safe = {k: v for k, v in agent_catalog_view(settings).items()
            if k not in ("OUROBOROS_MODEL_ROUTING", search_sources.APPROVAL_KEY, AGENT_FAST)}
    safe["websearch_sources"] = search_sources.catalogue(settings.get("OUROBOROS_WEBSEARCH_BACKEND"))
    for key in SECRET_SETTING_KEYS:
        if safe.get(key):
            safe[key] = mask_settings_secret(key, safe[key])
    safe["MCP_SERVERS"] = _mask_mcp_servers_payload(safe.get("MCP_SERVERS") or [])
    safe[CONNECTIONS_KEY] = mask_connections(safe.get(CONNECTIONS_KEY) or [])
    from ouroboros.deployment_policy import fixed_settings
    from ouroboros.secret_masking import CONFIGURED_SECRET_PLACEHOLDER

    fixed = fixed_settings()
    own = [key for key in settings if key not in SECRET_SETTING_KEYS
           and is_custom_secret_setting_key(key, known_setting_keys=_SETTINGS_DEFAULTS)]
    for key in own:
        if key in fixed:  # the organization's value: not even a prefix of it is shown
            safe[key] = CONFIGURED_SECRET_PLACEHOLDER
        elif settings[key]:
            safe[key] = mask_settings_secret(key, settings[key])
        elif settings[key] == "":  # Remove leaves a blank in the file: the name is free to add again
            del safe[key]
    try:
        port = int(_port_file(request).read_text().strip()) if _port_file(request).exists() else _default_port(request)
    except (ValueError, OSError):
        port = _default_port(request)
    meta = _build_network_meta(_current_bind_host(request), port)
    if unreadable := snapshot.get("unreadable", False):
        meta["unreadable"] = True
    coverage_unknown = unreadable or not coverage_stable
    try:
        meta["policy_state"] = _build_policy_state(settings, raw=snapshot.get("raw"),
                                                   unreadable=coverage_unknown, environ=coverage_inputs)
        meta["restart_state"] = _build_restart_state(settings)
    except Exception:
        # A failed projection leaves the ordinary fields readable but supplies no claim about new-work coverage.
        log.debug("Could not build settings policy-state projection", exc_info=True)
    for key, name in SUPERVISOR_AXES.items():
        if level := meta.get("policy_state", {}).get(name, {}).get("next_task"):
            safe[key] = level
        else:
            safe.pop(key, None)
    from supervisor.git_ops_remotes import removal_warnings
    if left := removal_warnings():
        meta["removal_warnings"] = left
    meta["custom_secret_keys"] = sorted(key for key in own if settings[key])
    meta["effects"] = {key: setting_effect(key) for key in (*settings, LOCAL_FALLBACK_ONLY_KEY) if key != AGENT_FAST}
    token_keys = tuple(key for key in settings if key != AGENT_FAST and not (coverage_unknown and key in SUPERVISOR_AXES))
    from ouroboros.config import retained_tier_fact
    from ouroboros.model_slots import (MODEL_PROCESSING_PREFERENCES_KEY as tiers, PROCESSING_PREFERENCE_KEY,
                                       ProfileUltrafast, fast_roles, launch_fast_roles, model_role_option,
                                       normalize_model_role_options, withheld_role_fast)
    from ouroboros.gateway.owner_authorship import agent_fast_bind_ids, role_fast_bind_ids, saved_role_entries
    from ouroboros.settings_launch_inputs import has_role_map_layer, launch_seeded_flags

    raw, retained = snapshot.get("raw"), retained_tier_fact(document)
    stamp = snapshot.get("stamp")
    fast = recorded_role_fast(stamp) if stamp and not coverage_unknown else {}
    revisions = recorded_revisions(stamp)
    meta["tokens"] = setting_tokens(document, token_keys, raw=raw, effective=settings, retained=retained, fast=fast, revisions=revisions or {})
    meta["role_fast_withheld"] = sorted(fast_roles(settings)) if unreadable else withheld_role_fast(settings, raw or {}, stamp, fast)
    if model_role_option(tiers, "main", settings=settings) == "ultrafast":
        proof = [] if unreadable else ProfileUltrafast.proof(settings, revisions=revisions or {}, document=raw or {})
        meta["main_ultrafast_withheld"] = not proof or (not launch_fast_roles(raw or {}, tier="ultrafast") and proof != fast.get("main"))
    agents = agent_fast_status(settings, revisions=revisions, document=raw or {})
    meta["fast_bind_ids"] = {
        "roles": role_fast_bind_ids(raw or {}, settings, fast, meta["role_fast_withheld"]),
        "agents": agent_fast_bind_ids(raw or {}, settings, agents) if coverage_stable and not unreadable else {},
    }
    if retained:
        meta["retained_tier"] = retained  # editor fills it on the draft's route
    if (raw is not None and raw.get(tiers) not in (None, "") and PROCESSING_PREFERENCE_KEY not in raw
            and not has_role_map_layer(raw, tiers)
            and normalize_model_role_options(tiers, raw[tiers])[1] == settings.get(tiers)):
        meta["role_tiers_saved"] = True  # the displayed map, not a launch, migrated or policy-projected substitute
    meta["role_options_saved"] = saved_role_entries(raw or {}, settings)
    if not unreadable and "role_models_authored" in snapshot:
        meta["role_models_authored"] = snapshot["role_models_authored"]
    meta["from_environment"] = [] if unreadable else launch_seeded_flags(raw)  # an operator's variable decides these
    meta["setup_contract"] = build_setup_contract("web")
    from ouroboros.configured_subagents import configured_subagents_dict, resolve_settings_subagent_candidate
    # Pure API/local defaults only; the editor enriches a still-clean draft
    # with connected sessions through the read-only preview endpoint.
    subagents, candidate_diagnostics = resolve_settings_subagent_candidate(settings)
    meta["available_subagents"] = {
        "fast": agents,
        **({"processing_revisions": agent_processing_revisions(raw or {})} if not unreadable else {}),
        "source": subagents.source,
        "diagnostic": subagents.diagnostic,
        "diagnostics": candidate_diagnostics,
        "candidate": configured_subagents_dict(subagents.config) if subagents.config is not None else None,
        "automatic": automatic_catalog(document),
    }
    from ouroboros.route_health import attach_connection_refusals

    meta["connections"] = attach_connection_refusals(
        connection_revisions(connections_meta(settings, document, launch_connection_ids()), document, shown=settings, revisions=revisions or {}),
        os.environ.get("OUROBOROS_DATA_DIR") or DATA_DIR,
    )  # each with its revision and active refusal episode if any
    meta["main_connection_choice"] = main_connection_choice(settings, document)  # Main waits for the owner's pick
    try:  # what the limits cannot count, said under them on Dashboard › Costs
        from ouroboros.pricing import spend_coverage
        # No valid catalog is no helper: the runtime refuses an invalid one whole.
        meta["known_spend_gaps"], meta["partly_counted_spend"] = spend_coverage(
            settings, meta["available_subagents"]["candidate"] or {}, live=True)  # this installation's own read
    except Exception:
        log.warning("Could not build the known-spend gaps; Costs says nothing of them", exc_info=True)
    from ouroboros.remote_session_policy import shown_silent_periods
    if (periods := shown_silent_periods(safe, None if unreadable else document, settings)) is not None:
        meta["engine_silent_periods"] = periods  # {name: seconds}; absent if unreadable
    return JSONResponse({**safe, "_meta": meta})


def _apply_settings_save_side_effects(
    request: Request,
    current: Dict[str, Any],
    old_effective_settings: Dict[str, Any],
    all_changed: list,
) -> list:
    """Post-save hot-reload side effects (MCP, extensions, the code copy's token, supervisor budgets/timeouts).

    Returns warning strings for side effects that FAILED: an immediate-classed
    key whose hot apply broke must not let the save report "took effect
    immediately" without saying so (#285).
    """
    side_effect_warnings: list = []
    try:
        from ouroboros.mcp_client import MCPManager, configuration_changed
        if MCPManager._fingerprint(current) != MCPManager._fingerprint(old_effective_settings):
            configuration_changed(reason="settings")
    except Exception as exc:
        log.warning("MCP reconfigure after settings change failed", exc_info=True)
        side_effect_warnings.append(
            "MCP reconfigure failed in the server process: "
            f"{type(exc).__name__}: {exc}. The saved values are on disk; "
            "server discovery setup retries on its next tool-schema read."
        )

    # Skills repo/runtime changes require extension loader reconciliation.
    try:
        from ouroboros.extension_loader import reload_all as _reload_extensions
        new_path = str(current.get("OUROBOROS_SKILLS_REPO_PATH") or "").strip()
        old_path = str(old_effective_settings.get("OUROBOROS_SKILLS_REPO_PATH") or "").strip()
        new_runtime_mode = str(current.get("OUROBOROS_RUNTIME_MODE") or "").strip()
        old_runtime_mode = str(old_effective_settings.get("OUROBOROS_RUNTIME_MODE") or "").strip()
        if new_path != old_path or new_runtime_mode != old_runtime_mode:
            # Use load_settings so extensions do not capture a stale snapshot.
            from ouroboros.config import load_settings as _load_settings
            reload_drive_root = pathlib.Path(
                request.app.state.drive_root
                if hasattr(request.app, "state") and hasattr(request.app.state, "drive_root")
                else request_drive_root(request)
            )
            if (
                (bool(os.environ.get("PYTEST_CURRENT_TEST")) or "pytest" in sys.modules)
                and reload_drive_root == pathlib.Path.home() / "Ouroboros" / "data"
                and not os.environ.get("OUROBOROS_DATA_DIR")
            ):
                log.info("Skipping extension reload_all against real DATA_DIR during pytest settings save")
            else:
                _reload_extensions(
                    reload_drive_root,
                    _load_settings,
                    repo_path=new_path or None,
                )
    except Exception as exc:
        log.error("Extension reload after settings change failed", exc_info=True)
        side_effect_warnings.append(
            "Skills repo reload failed in the server process: "
            f"{type(exc).__name__}: {exc}. The saved path is on disk and "
            "applies after a restart."
        )

    from supervisor.git_ops_remotes import follow_settings_save
    side_effect_warnings.extend(follow_settings_save(current, old_effective_settings, all_changed))

    # TOTAL_BUDGET needs no refresh: every process reads the saved document through
    # ``resolve_total_budget_usd`` (re-parsed when its stat stamp moves), and no copy is held.
    try:
        from supervisor.queue import refresh_timeouts_from_settings
        refresh_timeouts_from_settings(current)
    except Exception:
        pass
    return side_effect_warnings


async def api_settings_post(request: Request) -> JSONResponse:
    # Body parse stays on the loop (it is the only await); everything else runs
    # in a worker thread. The save body is synchronous work — validation, the
    # disk write, env projection, hot-reload side effects, and (when review
    # keys changed) NETWORK evidence fetches for the warning surface — and on
    # the event loop it froze every other request and WebSocket for the whole
    # save, which read as the entire app hanging on the Save button.
    try:
        body = await request.json()
    except Exception as exc:
        # Same answer the broad in-body handler used to give a parse failure.
        return unsaved_error(str(exc), 400)
    return await _run_settings_writer(_api_settings_post_sync, request, body)


def _api_settings_post_sync(request: Request, body: Any) -> JSONResponse:
    # The event loop used to serialize every settings writer for free (no
    # writer awaited mid read-merge-write); a worker thread does not inherit
    # that, so the whole body holds the seam-wide document lock — the
    # single-decision endpoints hold the same lock, and the loop itself stays
    # free to serve everything else.
    if (refusal := month_refusal(request, body)) is not None:  # a new zone counts the month's days, before the lock
        return refusal
    with settings_document_mutation():
        return _api_settings_post_locked(request, body)


_NETWORK_FIELDS = ("OUROBOROS_SERVER_HOST", "OUROBOROS_NETWORK_PASSWORD")


def _network_settings_error(request: Request, current: dict, old_settings: dict, *,
                            document: dict, proposed: dict) -> JSONResponse | None:
    """Validate changes to the saved bind and password, including the password of the running listener. The address
    rule judges only a bind this save newly writes to the document (``proposed``); a bind in effect from the operator's
    environment, such as the launch address an Undo of the saved one leaves, is not written and stays theirs."""
    try:
        from ouroboros.server_auth import is_loopback_host
        from ouroboros.config import get_runtime_mode
        from ouroboros.runtime_mode_policy import runtime_mode_at_least

        host_key, password_key = _NETWORK_FIELDS

        def has_password(values: dict) -> bool:
            return bool(str(values.get(password_key) or "").strip())

        trust_unauth = (_trust_nonlocal_bind_without_password_enabled()
                        or runtime_mode_at_least(get_runtime_mode(), "cyber_pro"))
        allowed_saved_hosts = {"", "127.0.0.1", "localhost", "0.0.0.0"}  # the main listener is IPv4: no other opens
        # A launch password can protect the running process without protecting a newly saved bind on a later boot.
        for before, after, written in ((document, proposed, True), (old_settings, current, False)):
            host = str(after.get(host_key) or "").strip()
            host_changed = host != str(before.get(host_key) or "").strip()
            if written and host_changed and host not in allowed_saved_hosts:
                return unsaved_error(
                    "Server Bind Host in Settings supports localhost or wildcard "
                    "binds only (127.0.0.1 or 0.0.0.0). Specific LAN IP binds "
                    "are manual/env-only: the desktop window opens Ouroboros at "
                    "127.0.0.1, so it can only show such an address to copy.",
                    400,
                )
            if (not trust_unauth and host and not is_loopback_host(host) and not has_password(after)
                    and (host_changed or has_password(before))):
                return unsaved_error(
                    "Setting a non-localhost Server Bind Host through the web UI "
                    "requires a Network Password in the same save. For manual "
                    "trusted-lab/Docker setups, stop Ouroboros and edit "
                    "settings.json or environment variables directly.",
                    400,
                )
        current_effective_host = (str(_current_bind_host(request) or "").strip()
                                  or str(os.environ.get("OUROBOROS_SERVER_HOST") or "").strip())
        if (current_effective_host and not is_loopback_host(current_effective_host)
                and has_password(old_settings) and not has_password(current) and not trust_unauth):
            return unsaved_error(
                "Cannot clear Network Password while the running server is "
                "still bound to a non-localhost interface. First save a "
                "loopback Server Bind Host and restart, then clear the password.",
                400,
            )
    except Exception:
        log.warning("Could not validate network bind settings", exc_info=True)
    return None


def _effort_range_tiers(body: Dict[str, Any]) -> tuple[Dict[str, Any], str]:
    """Lower-case each supplied effort-range key (benchmarks and Cyber write TASK here) and
    name the first non-tier; order is not judged on this path, the read is tolerant
    (`POST /api/owner/effort-range` is the strict writer)."""
    from ouroboros.settings_scales import EFFORT_RANGE_KEYS, EFFORT_SCALE

    for effort_key in (key for key in EFFORT_RANGE_KEYS if key in body):
        tier = str(body.get(effort_key) or "").strip().lower()
        if tier not in EFFORT_SCALE:
            return body, f"{effort_key} must be one of: {', '.join(EFFORT_SCALE)}."
        body = dict(body)
        body[effort_key] = tier
    return body, ""


def _network_exposure_warning(current: Dict[str, Any]) -> str:
    """Post-save notice only; validation and persistence stay with the settings writer."""
    try:
        from ouroboros.server_auth import is_loopback_host
        desired_host = str(current.get("OUROBOROS_SERVER_HOST") or "").strip()
        desired_password = str(current.get("OUROBOROS_NETWORK_PASSWORD") or "").strip()
        if desired_host and not is_loopback_host(desired_host) and not desired_password:
            if _trust_nonlocal_bind_without_password_enabled():
                return (
                    "OUROBOROS_TRUST_NONLOCAL_BIND_WITHOUT_PASSWORD=1 allows this "
                    "non-localhost bind without Ouroboros's internal Network Password. "
                    "Use only behind ingress auth, VPN, private networking, or an auth proxy."
                )
            return (
                "Server Bind Host is non-localhost and Network Password is empty; "
                "after restart the app will be reachable on the network without a password."
            )
    except Exception:
        pass
    return ""


def _retire_unsaved_engine_tunnels(before: Dict[str, Any], after: Dict[str, Any]) -> List[str]:
    """After a save removed a remote engine or re-pointed its address or home, this computer's tunnel to the old one
    closes (nothing on that host is touched). Work already recorded there continues there; it is reached again only
    through a row naming the same address and home. Returns the save's warnings."""
    from ouroboros import remote_engines

    old = {row["name"]: row for row in remote_engines.engine_connection_rows(before)}
    new = {row["name"]: row for row in remote_engines.engine_connection_rows(after)}
    warnings = []
    for name, row in old.items():
        kept = new.get(name)
        if kept is not None and all(kept.get(key) == row.get(key) for key in ("ssh_host", "engine_home")):
            continue
        try:
            closed = remote_engines.retire(name, reason="removed" if kept is None else "repointed")
        except Exception:
            log.warning("The tunnel to the remote engine %s did not close", name, exc_info=True)
            closed = None
        warnings.append(f"Remote engine {row.get('label') or name}: " + (
            "this computer's tunnel to it is closed" if closed is not None else
            "this computer could not confirm its tunnel to it stopped; its process stays in custody")
            + "; work already running there continues on that host.")
    return warnings


def _judged_as_saved(effective: Dict[str, Any], body: Dict[str, Any], document: dict,
                     restored: Dict[str, Any]) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """``(what the read showed, the role values a save's remote check judges)``: the unset keys as they fall back
    (``restored``) and each role whose model or local box the save posts and leaves to the proposal
    (``repropose_unedited_slots``), as the save puts it in force. Clearing the Fallback box under an untouched
    ``<Main> (local)`` judges the chain the box now leaves, never that label as a network id."""
    from ouroboros.model_slots import MODEL_ROLE_SETTINGS

    shown = apply_runtime_provider_defaults(dict(effective))[0]
    judged = {**_merge_settings_payload(effective, body), **restored}
    boxes = {key: f"USE_LOCAL_{role.upper()}" for role, key in MODEL_ROLE_SETTINGS.items()}
    left = repropose_unedited_slots(judged, document, body, shown)
    # A saved blank beside the local-only choice is authored, not in `left`. Closing its box
    # restores that blank before placement validates the destination, just as the write below does.
    fallback = _local_fallback_choice(judged, document, body, shown, tuple(restored))
    left.update(key for key in fallback if key in boxes)
    return shown, {**{key: judged[key] for key in left if key in body or boxes.get(key) in body}, **restored}


def _local_fallback_choice(current: Dict[str, Any], document: dict, body: Dict[str, Any], shown: Dict[str, Any],
                           unset: tuple[str, ...]) -> Dict[str, Any]:
    """The local runtime chosen alone as the fallback (``server_runtime.local_fallback_only``), as this save leaves it:
    the body makes the choice (Local ticked on the only, new fallback in Settings › Models), the document keeps it while
    the chain is left as shown, and a written or unset chain or a cleared box ends it. The chain the document holds is
    saved as it is, a blank never replaced by the label: ``current`` takes the chain in force (that label while the
    choice stands, the saved blank once it ends, so an operator's variable the blank kept off stays off) and the result
    is what the save writes beside ``current``. The choice is no setting and never enters ``current``. An absent chain
    stays absent and follows the box (``repropose_unedited_slots``)."""
    from ouroboros.server_runtime import local_fallback_only

    chain, only = "OUROBOROS_MODEL_FALLBACKS", LOCAL_FALLBACK_ONLY_KEY
    written = chain in unset or (chain in body and str(body[chain]) != str(shown.get(chain)))
    left = {} if chain in unset else {chain: current[chain]} if written else {chain: document[chain]} if chain in document else {}
    lane = local_fallback_only({**left, only: body.get(only) is True or (not written and document.get(only))}, current)
    current.pop(only, None)
    if not written and (lane or local_fallback_only(document, shown)):
        current[chain] = lane.get(chain, document[chain])
        return {chain: document[chain], **({only: True} if lane else {})}
    return {only: True} if lane else {}


def agent_choice_request(body: dict, fields: dict) -> dict:
    """Both Settings doors accept one explicit pick beside a guarded roster, never its evidence."""
    if {AGENT_FAST, AGENT_REVISIONS} & (fields.keys() | body.keys()):
        raise ValueError("The server records the agent's payment source.")
    selector = "agent_fast" if "agent_fast" in body else "agent_processing"
    if selector not in body:
        return {}
    key, row, condition = "OUROBOROS_SUBAGENTS", body[selector], body.get("if_unchanged")
    if (not isinstance(row, str) or not row or not fields.get(key) or ("agent_fast" in body and "agent_processing" in body)
            or fields.keys() - {key, COMPUTERS_KEY, selector, "fast_bind_id", "if_unchanged", ALLOW_EMPTY_REVIEW_POOL}
            or not isinstance(condition, dict) or not condition.get(key)
            or COMPUTERS_KEY in fields and not condition.get(COMPUTERS_KEY)):
        tier = "Fast" if selector == "agent_fast" else "processing"
        raise ValueError(f"Choose {tier} with the agent id, the roster and its read token.")
    return {"agent_fast": row} if selector == "agent_fast" else {"agent_processing": (row,)}


def _api_settings_post_locked(request: Request, body: Any, *, retry: bool = True) -> JSONResponse:
    """Merge a patch; the boundary separates its durable commit from subsequent projection."""
    from ouroboros.gateway.github_origin import (
        LocalCodeChoiceFailure, code_copy_credential_effect_keys, commit_local_code_choice,
        local_code_choice_refusal, local_code_fields, unconfirmed_code_copy_refusal,
    )
    from ouroboros.gateway.owner_authorship import (
        check_fallback_options, fallback_order, role_fast_request, role_map_request, role_maps_in_force)
    from ouroboros.repo_remotes import settings_keep_code_local
    from ouroboros.settings_tier_boot import RECOVERY_FIELD, RecoveryRequest

    boundary = CommitBoundary()
    original_body = body
    try:
        if not isinstance(body, dict):
            return unsaved_error("JSON body must be an object.", 400)
        digest = settings_document_digest()  # binds every validation/read below to the write
        unset = settings_unset_keys(body)
        agent_choice = agent_choice_request(body, body)
        body = {k: v for k, v in body.items() if k not in (*agent_choice, RECOVERY_FIELD)}  # normalize a copy
        allow_empty_pool = body.pop(ALLOW_EMPTY_REVIEW_POOL, None) is True
        search_answer = body.pop("websearch_confirmation_token", search_sources.NO_CONFIRMATION)
        undo = body.pop(UNDO_FIELD, None)
        if UNDO_FIELD in original_body and (undo_error := undo_shape_error(undo, body)):
            return unsaved_error(undo_error, 400)  # Undo's proof of the change it reverses (#5233), a request field
        order, fast_bind_id = fallback_order(body), body.pop("fast_bind_id", "")
        role_options = ""
        choices = role_fast_request(body.pop("role_fast"), body.get("role_options"), body) if "role_fast" in body else ()
        if "role_options" in body:
            role_options = role_map_request(body.pop("role_options"),
                {key: value for key, value in body.items() if key != "if_unchanged"}, body.get("if_unchanged"), fallback=True)
        channel_key = "OUROBOROS_UPDATE_CHANNEL"
        if channel_key in body:
            from ouroboros.update_channels import UPDATE_CHANNEL_BRANCHES

            raw_channel = str(body.get(channel_key) or "").strip().lower()
            if raw_channel not in UPDATE_CHANNEL_BRANCHES:
                return unsaved_error(f"{channel_key} must be one of: stable, qa, development.", 400)
            body[channel_key] = raw_channel
        # Direct clients need the same cadence validation as the UI. The read-time getter only normalizes.
        cadence_key = "OUROBOROS_POST_TASK_EVOLUTION_CADENCE"
        if cadence_key in body:
            from ouroboros import config as _config
            raw_cadence = str(body.get(cadence_key) or "").strip()
            if raw_cadence and not _config.is_valid_post_task_evolution_cadence(raw_cadence):
                return unsaved_error(f"{cadence_key} must be one of: off, llm, every_n:<positive int>.", 400)
        # Validate the review-cycle cap here too. The getter falls back to the default on invalid input.
        from ouroboros.review_cycles import (
            REVIEW_MAX_CYCLES_KEY, is_valid_review_max_cycles, normalize_review_max_cycles,
        )
        if REVIEW_MAX_CYCLES_KEY in body:
            raw_cycles = str(body.get(REVIEW_MAX_CYCLES_KEY) or "").strip()
            if raw_cycles and not is_valid_review_max_cycles(raw_cycles):
                return unsaved_error(
                    f"{REVIEW_MAX_CYCLES_KEY} must be a positive integer or 'unlimited'.", 400
                )
            if raw_cycles:
                body[REVIEW_MAX_CYCLES_KEY] = normalize_review_max_cycles(raw_cycles)
        # Optional task bounds require a positive integer or "unlimited", including on direct requests.
        from ouroboros.settings_scales import OPTIONAL_BOUND_LEGACY, UNLIMITED, parse_positive_or_unlimited
        for bound_key in (key for key in OPTIONAL_BOUND_LEGACY if key in body):
            try:
                bound = parse_positive_or_unlimited(body.get(bound_key))
            except (TypeError, ValueError):
                return unsaved_error(f"{bound_key} must be a positive integer or 'unlimited'.", 400)
            body[bound_key] = UNLIMITED if bound is None else bound
        body, effort_error = _effort_range_tiers(body)
        if refused := effort_error or routing_rule_error("OUROBOROS_OR_PROVIDER", body.get("OUROBOROS_OR_PROVIDER")):
            return unsaved_error(refused, 400)
        old_settings, document = settings_read_view(strict=True)
        if role_options:
            body = role_maps_in_force(old_settings, body, role_options)
        subagents_key = "OUROBOROS_SUBAGENTS"
        catalog_saved = subagents_key in body and body.get(subagents_key) not in (None, "")
        if catalog_saved:
            from ouroboros.configured_subagents import normalize_configured_subagents
            carry_legacy_computers(body, old_settings, keep_clear=True)  # this save's strict read: a PR-era row's route.engine moves beside the roster
            body[subagents_key] = canonical_subagents = normalize_configured_subagents(body[subagents_key])[1]
        if budget_error := normalize_budget_patch(body, undo):
            return unsaved_error(budget_error, 400)
        from ouroboros.config import get_runtime_mode, normalize_runtime_mode as _norm_runtime_mode

        mode_key = "OUROBOROS_RUNTIME_MODE"
        pending_runtime_mode = _norm_runtime_mode(document.get(mode_key, old_settings.get(mode_key)))
        current_runtime_mode = get_runtime_mode()
        old_effective_settings = {**old_settings, mode_key: current_runtime_mode}
        incoming_lists = read_list_edits(body, old_settings, masked := set())
        if body.get("GITHUB_REPO") is not None and not isinstance(body["GITHUB_REPO"], str):
            return unsaved_error("GITHUB_REPO must be a repository name or empty.", 400)
        code_local = settings_keep_code_local(original_body)
        if code_local:
            if (refusal := local_code_choice_refusal(request)) is not None:
                return refusal
            body["GITHUB_REPO"] = ""  # do not resurrect an operator environment value on the next boot
            unset = tuple(key for key in unset if key != "GITHUB_REPO")
        elif "GITHUB_REPO" in body and not str(body["GITHUB_REPO"] or "").strip():
            body.pop("GITHUB_REPO")  # incidental blank in a mixed save
        without = settings_in_place_of(without_unset(document, unset)) if unset else {}
        restored = {key: without[key] for key in unset}
        shown, judged = _judged_as_saved(old_effective_settings, body, document, restored)
        if (remote_error := placement_save_error(body, old_settings, restored=judged))[0]:
            return unsaved_error(remote_error[0], 400, code=remote_error[1])
        # A placement change can judge the saved roster; only a valid roster asks to save with an empty review pool.
        judged_roster = (canonical_subagents if catalog_saved else agent_catalog_view(old_settings).get(subagents_key)
                         if any(key in body for key in PLACEMENT_KEYS) else "")
        if judged_roster and (twin_error := settings_roster_error(judged_roster, old_settings, body)):
            return unsaved_error(twin_error, 400)
        if catalog_saved and (pool_error := review_pool_save_judgement(canonical_subagents, old_settings, allow_empty=allow_empty_pool)):
            return unsaved_error(pool_error, 400, code="empty_review_pool")
        current = _merge_settings_payload(old_effective_settings, body, authored := set(), masked)
        current.update(restored)
        if (refusal := unconfirmed_code_copy_refusal(current, old_settings)) is not None:
            return refusal
        from ouroboros.runtime_mode_policy import runtime_mode_at_least
        requested_runtime_mode = _norm_runtime_mode(current.get(mode_key))
        runtime_authored = mode_key in authored
        runtime_changed = runtime_authored and requested_runtime_mode != pending_runtime_mode
        if runtime_authored:
            pending_runtime_mode = requested_runtime_mode
        if choice_error := normalize_builtin_choices(current, authored):
            return unsaved_error(choice_error, 400)
        authored.update(key if key in _SETTINGS_DEFAULTS else CONNECTIONS_KEY  # a key new to this install starts on
                        for key in seed_new_api_surfaces(current, old_effective_settings))  # Responses, saved with it
        list_fields, dropped = persist_list_edits(incoming_lists, current, old_settings, document, body=body, unset=unset)
        # Project the running mode; save the pending mode only if this request chose it.
        current["OUROBOROS_RUNTIME_MODE"] = current_runtime_mode
        # Trim opaque path text so configured/empty state is deterministic.
        current["OUROBOROS_SKILLS_REPO_PATH"] = str(current.get("OUROBOROS_SKILLS_REPO_PATH") or "").strip()
        unauthored = repropose_unedited_slots(current, document, body, shown)
        current, _, normalized_keys = apply_runtime_provider_defaults(current)
        fallback = _local_fallback_choice(current, document, body, shown, unset)  # the chain in force; what lands beside
        if role_options == "fallback":
            check_fallback_options(current, shown, authored)
        # The old tier a document keeps fills on the routes this save puts in force: a consequence, never written.
        tiers_read = read_retained_tiers(current, document, unauthored=unauthored,
                                         chosen="OUROBOROS_MODEL_PROCESSING_PREFERENCES" in (*body, *unset))
        if "agent_processing" not in agent_choice:
            unauthored |= repropose_unedited_catalog(current, document, body, shown)
        from ouroboros.safety_config import SUPERVISOR_AXES, safety_configuration_requires_owner
        if not runtime_mode_at_least(current_runtime_mode, "cyber_pro") and safety_configuration_requires_owner(document, {k: v for k, v in current.items() if k not in unauthored}, before=old_effective_settings, after=current):
            raise PermissionError("The resolved Safety Supervisor is owner-controlled; use /api/owner/safety-model.")
        if str(current.get("LOCAL_MODEL_SOURCE", "") or "").strip() and not has_startup_ready_provider(current):
            return unsaved_error("Local-only setups must route at least one model to the local runtime.", 400)
        if catalog_saved:
            current.pop(REVIEW_LANES_KEY, None)  # the saved pool replaces the former review lanes
        # The fallback's saved chain may differ from what's shown; untouched fallback metadata remains untouched.
        fallback_edited = bool({"USE_LOCAL_FALLBACK", "OUROBOROS_MODEL_FALLBACKS", LOCAL_FALLBACK_ONLY_KEY} & (body.keys() | set(unset)))
        written = {key: fallback.get(key, current[key]) for key in authored - unauthored
                   if key in current and (key != "GITHUB_REPO" or code_local)}
        if fallback_edited:
            written.update({key: value for key, value in fallback.items() if document.get(key) != value})
        if runtime_authored:
            written[mode_key] = pending_runtime_mode
        written.update(list_fields)
        # Compare typed values. A saved choice's zero differs from a blank.
        typed = coerce_settings_raw(current)
        def said(values, key):
            value = values.get(key)
            return "" if value is None else str(value if key in SAVED_CHOICE_SETTINGS else value or "")
        # A fallback edit moves the chain in force even when it writes only the local-only choice beside it.
        moved = {*written, *unset, *unauthored, *(("OUROBOROS_MODEL_FALLBACKS",) if fallback_edited else ()),
                 *(("OUROBOROS_MODEL_PROCESSING_PREFERENCES",) if tiers_read else ())}
        all_changed = [k for k in current if k in moved and said(typed, k) != said(old_effective_settings, k)]
        if catalog_saved and str(old_effective_settings.get(REVIEW_LANES_KEY) or "").strip():
            all_changed.append(REVIEW_LANES_KEY)
        if runtime_changed:
            all_changed.append(mode_key)

        # Sample before the save so new readers are not told they kept the old settings.
        started_before_save = _has_started_agent_tasks()
        landing = {key: value for key, value in without_unset({**document, **written}, unset).items() if key not in dropped}
        if (network_error := _network_settings_error(request, current, old_settings, document=document, proposed=landing)) is not None:
            return network_error
        approved = search_sources.approval_for_save(old_settings, current, search_answer, lambda: settings_in_place_of(landing))
        code_fields = local_code_fields() if code_local else {}
        receipt_choices = tuple(key for key in SUPERVISOR_AXES if key in body) if current_runtime_mode == "cyber_pro" else ()
        if catalog_saved:
            dropped.add(REVIEW_LANES_KEY)
        if fallback_edited and LOCAL_FALLBACK_ONLY_KEY not in fallback:
            dropped.add(LOCAL_FALLBACK_ONLY_KEY)
        settle_month(document, body, written, unset, dropped)
        echoes = dict.fromkeys(sorted(masked - authored), "POST /api/settings")
        changes = _owner_write_settings(DecidedSettings({**written, **approved, **code_fields}, dropped), boundary=boundary,
                                        expected_digest=digest, if_unchanged=body.get("if_unchanged"), unset=unset,
                                        **agent_choice, recovery=RecoveryRequest("settings", original_body),
                                        **({"role_options": role_options} if role_options else {}),
                                        **({"role_fast": choices} if choices else {}),
                                        **({"fast_bind_id": fast_bind_id} if fast_bind_id else {}),
                                        **({"fallback_from": order} if order is not None else {}),
                                        **({"receipt_choices": receipt_choices} if receipt_choices else {}),
                                        **({"commit_if_current": commit_local_code_choice} if code_local else {}),
                                        **({"undo": undo} if undo else {}))
        record_settings_change(request, changes)
        if catalog_saved and (agent_choice or AGENT_FAST in document):
            all_changed = [k for k in all_changed if k != subagents_key]
            all_changed.extend(k for k in (changes or {}) if k == subagents_key)
        if code_local:
            _owner_audit(request, "github_origin", {"choice": "local_only"})
        from ouroboros.gateway.safety_settings import audit_safety_change
        audit_safety_change(request, old_effective_settings, current)
        carry_legacy_computers(current, old_settings)
        boundary.at("environment projection")
        if role_options or agent_choice or (catalog_saved and AGENT_FAST in document):
            current = settings_read_view()[0]
        _apply_settings_to_env(current)
        boundary.at("supervisor start")
        _start_supervisor_if_needed_for_request(request, current)

        boundary.at("hot-reload")
        side_effect_warnings = _apply_settings_save_side_effects(
            request, current, old_effective_settings, code_copy_credential_effect_keys(body, unset, current, all_changed))
        boundary.at("post-save notices")

        # Tolerate stubbed side effects returning None (test harnesses).
        warnings = list(side_effect_warnings or [])
        if set(normalized_keys) & set(MODEL_SLOT_KEYS):  # a route respelled, not the retired Heavy value cleared
            warnings.append(
                "Normalized direct-provider routing because OpenRouter is not configured for the active provider."
            )
        warnings.extend(filter(None, [_network_exposure_warning(current)]))
        warnings.extend(_retire_unsaved_engine_tunnels(old_effective_settings, current))  # a removed or re-pointed engine
        immediate_changed, next_task_changed = _effect_buckets(all_changed)
        # Reviewers, subagents, context and effort stay captured at task start (owner 2026-08-05).
        agent_task_running = bool(next_task_changed) and started_before_save
        if agent_task_running:
            warnings.append(
                "An agent task is running right now: it keeps the reviewers, subagents, context and "
                "effort it started with; those apply from the next task."
            )
        if started_before_save and any(setting_effect(key) == "next_call" for key in all_changed):  # a model, account or key moved
            warnings.append("Running work that follows a model setting moves at its next call; "
                            "a task that chose its own model keeps it.")
        resp: Dict[str, Any] = {"status": "saved", **settings_receipt(changes)}
        if "connection_edit" in boundary.receipt:
            resp["connection_edit"] = boundary.receipt["connection_edit"]
        ignored = sorted(k for k in body if k in _ENDPOINT_WRITTEN_SETTINGS)
        if not runtime_mode_at_least(current_runtime_mode, "cyber_pro"):  # Cyber Pro saves the owner controls here
            ignored = sorted({*ignored, *(k for k in body if k in OWNER_SETTING_WRITERS)})
        if ignored:
            resp["ignored_keys"] = {k: _ENDPOINT_WRITERS.get(k, OWNER_SETTING_WRITERS.get(k, "its own endpoint")) for k in ignored}
        if echoes:
            resp.setdefault("ignored_keys", {}).update(echoes)
        if agent_task_running:
            resp["agent_task_running"] = True
        if not (all_changed or code_local or approved or ((role_options or order is not None) and changes)):
            resp["no_changes"] = True
        restart_state = _build_restart_state({**current, mode_key: pending_runtime_mode})
        resp["restart_state"] = restart_state
        if restart_state["restart_required"]:
            resp["restart_required"] = True
            resp["restart_keys"] = restart_state["restart_keys"]
        if immediate_changed:
            resp["immediate_changed"] = True
        if next_task_changed:
            resp["next_task_changed"] = True
        if subagents_key in all_changed and subagents_key not in unauthored:  # only a saved edit carries a typo
            _unknown = _unrecognised_review_models(_candidate_pool_api_models(current))
            if _unknown:
                warnings.append(
                    "Unrecognised review model id(s) the provider catalog does not list: "
                    + ", ".join(sorted(set(_unknown)))
                    + ". Review calls to these reviewers will fail with 'not a valid model ID' "
                    "and can break the review quorum — check for a truncated value."
                )
        from ouroboros.subagent_runtime import review_pool_save_warning
        warnings.extend(filter(None, [review_pool_save_warning(current)]))
        if warnings:
            resp.setdefault("warnings", []).extend(warnings)
        if references := connection_references(current):  # they keep their value and refuse until changed
            resp["connection_references"] = references
        return JSONResponse(resp)
    except Exception as e:
        if boundary.committed:
            # The write landed, even on a later lock error. A masked field still did not change.
            if echoes:
                boundary.receipt["ignored_keys"] = echoes
            return post_commit_failure_response(e, boundary)
        if isinstance(e, LocalCodeChoiceFailure):
            return e.response()
        if type(e) is SettingsPreconditionFailed and retry:
            return _api_settings_post_locked(request, original_body, retry=False)
        from ouroboros.mcp_headers import MCPHeaderPlaceholderUnmatched
        if isinstance(e, (MCPSecretIdentityAmbiguous, MCPHeaderPlaceholderUnmatched, ConnectionSecretIdentityAmbiguous,
                          search_sources.SearchSourceRefused)):
            return unsaved_error(str(e), 409, code=e.code)
        if isinstance(e, InvalidSettingsList):
            return unsaved_error(str(e), 400, code=e.code)
        if isinstance(e, LaunchRowsChanged):
            return unsaved_error(str(e), 409, code="launch_rows_changed")
        return settings_write_refusal(e) or unsaved_error(str(e), 400)
